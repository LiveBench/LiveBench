"""Opt-in, runner-owned turn boundaries for longitudinal app tasks (livebench/runners/long_agentic_app.py).

Ported from the original harness's instrument with its protocol unchanged; the one transport difference is that the
driver, its sidecars and the interface notes are read from the task directory (`eval_files` names a path relative to
the task's records.jsonl, pinned by `eval_files_sha256`) instead of fetched from object storage.

The ordinary suite stays single-build and task-agnostic. A task opts into this module by naming an
evaluator-side ``between_turn.py`` in ``turn_boundary_driver``. The candidate sees only the current
phase's interface note; the driver, journal, assertions and snapshots never enter its sandbox.

This module is intentionally about transport and causality, not about any one task. Task-specific business
actions and assertions live in the pinned driver. The harness owns five invariants:

* use the evaluator-reachable published URL for HTTP and an explicit pod-local URL for its browser;
* record an exact source checkpoint before actions and database/data snapshots after quiescing;
* treat candidate build/API failures as measured application outcomes, not infrastructure faults;
* commit a phase manifest before revealing the next interface or advancing the conversation;
* on the final phase, restart the exact build just graded instead of rebuilding it.
"""
from __future__ import annotations

import base64
import binascii
import gzip
import hashlib
import json
import os
import shlex
import subprocess
import sys
import urllib.parse
from pathlib import Path, PurePosixPath

from livebench.harness.sandbox.client import SandboxClient, is_unreachable
from livebench.harness.tools.app_tools import POD_DATABASE_URL
from livebench.runners.base import TaskRecord
from livebench.runners.next_project import BIND_ALL, NODE_ACTIVATE, NextProject

BOUNDARY_DRIVER_FIELD = 'turn_boundary_driver'
# Opt-in: eval_files the driver reads from its own directory (giftaid: seed_truth.json, avonleigh_export.json). prepare
# fetches each next to the driver, read-only; tasks that omit the field fetch the driver alone.
DRIVER_FILES_FIELD = 'turn_boundary_driver_files'
INTERFACE_FILES_FIELD = 'turn_interface_files'
# Opt-in: where each phase's interface note lands in the candidate's home, keyed by phase. A task whose
# turn messages name their own ticket files (giftaid: /home/ubuntu/GA-07-interface.md, ...) sets this; a
# phase it omits, and every task that omits the field, gets INTERFACE_PATH.
INTERFACE_PATHS_FIELD = 'turn_interface_paths'
# Opt-in: further files a phase's turn names besides its interface note, keyed by phase, each a candidate path ->
# eval_files name (for example a policy summary and data files under /home/ubuntu/).
# Delivered with that phase's interface note -- phase one in prepare, phase N+1 after boundary N's manifest commit,
# which records their hashes. A task that omits the field delivers the interface note alone. A
# turn_interface_files entry that is explicitly null means that phase has no interface note;
# a missing entry is still an authoring error.
ATTACHMENT_FILES_FIELD = 'turn_attachment_files'
REVEAL_PATHS_FIELD = 'turn_reveal_paths'
# Opt-in: seconds a boundary driver may spend on its unscored reseed lane after a carried fatal failure.
RESEED_LANE_BUDGET_FIELD = 'turn_boundary_reseed_lane_budget_seconds'
RESEED_LANE_DRIVER_MARGIN_SECONDS = 600
# Opt-in: true = the pod keeps no copy of the database the candidate did not make itself. prepare removes the
# baseline download (/tmp/baseline_db.dump, /tmp/baseline.tar.gz, /tmp/db_restore.log) and each boundary removes its own
# snapshot files once they are pulled, so a "restore what was deleted" turn measures the candidate's own backup.
SCRUB_DB_COPIES_FIELD = 'turn_scrub_db_copies'
BASELINE_DB_COPIES = ('/tmp/baseline_db.dump', '/tmp/baseline.tar.gz', '/tmp/db_restore.log')
INTERFACE_PATH = '/home/ubuntu/ASSURANCE_INTEGRATION.md'
DATA_ROOT = '/home/ubuntu/app/web/.assurance-data'
BOUNDARY_SCHEMA_VERSION = 1
REMOTE_CHUNK_BYTES = 192 * 1024
REMOTE_ARTIFACT_CAP = 128 * 1024 * 1024
DRIVER_TIMEOUT_SECONDS = 900
BOUNDARY_PID_FILE = '/tmp/livebench-longitudinal-next.pid'
BOUNDARY_SERVER_LOG = '/tmp/livebench-longitudinal-next.log'
# nohup -> setsid -> npx is an exec chain; on a loaded node setsid can run well after the fork, so the new group is
# polled for (up to ~5 s) rather than checked once.
START_GROUP_POLLS = 50
# _stop_next's proof loop spawns three python3 probes per attempt; on a node running several boundary builds at once
# each spawn takes a second or more, so the whole loop needs minutes, not the 30 s a single probe needs.
STOP_TIMEOUT_SECONDS = 300
SOURCE_EXCLUDES = (
    './.git', './node_modules', './.next', './.yarn', './.assurance-data', './dist', './build', './.turbo',
    './.env', './.env.*',
)
GIT_SOURCE_EXCLUDES = tuple(
    f':(exclude){value[2:]}' + ('/**' if '*' not in value and value not in ('./.env',) else '')
    for value in SOURCE_EXCLUDES
)
LISTENER_PID_SCRIPT = r'''
import glob
import os
import sys

port = int(sys.argv[1])
inodes = set()
tables_read = 0
for table in ('/proc/net/tcp', '/proc/net/tcp6'):
    try:
        lines = open(table, encoding='ascii').read().splitlines()[1:]
        tables_read += 1
    except FileNotFoundError:
        continue
    except OSError as exc:
        print(f'ERROR_TABLE:{type(exc).__name__}')
        raise SystemExit(2)
    for line in lines:
        fields = line.split()
        if len(fields) > 9 and fields[3] == '0A' and int(fields[1].rsplit(':', 1)[1], 16) == port:
            inodes.add(fields[9])
pids = set()
mapped = set()
for fd in glob.glob('/proc/[0-9]*/fd/*'):
    try:
        target = os.readlink(fd)
    except OSError:
        continue
    if target.startswith('socket:[') and target[8:-1] in inodes:
        mapped.add(target[8:-1])
        pids.add(int(fd.split('/')[2]))
if tables_read == 0:
    print('ERROR_NO_TABLES')
    raise SystemExit(3)
if inodes - mapped:
    print('ERROR_UNMAPPED:' + ','.join(sorted(inodes - mapped)))
    raise SystemExit(4)
suffix = ' '.join(str(pid) for pid in sorted(pids))
print('OK' + (f' {suffix}' if suffix else ''))
'''.strip()

GROUP_PID_SCRIPT = r'''
import os
import sys

group = int(sys.argv[1])
live = []
parsed_count = 0
try:
    self_stat = open('/proc/self/stat', 'rb').read()
    entries = list(os.scandir('/proc'))
except OSError as exc:
    print(f'ERROR_PROC:{type(exc).__name__}')
    raise SystemExit(2)
if self_stat.rfind(b')') < 0:
    print('ERROR_SELF_FORMAT')
    raise SystemExit(3)
for entry in entries:
    if not entry.name.isdigit():
        continue
    stat_path = f'/proc/{entry.name}/stat'
    try:
        stat = open(stat_path, 'rb').read()
    except (FileNotFoundError, ProcessLookupError):
        continue
    except OSError as exc:
        print(f'ERROR_STAT:{type(exc).__name__}')
        raise SystemExit(4)
    closing = stat.rfind(b')')
    if closing < 0:
        print('ERROR_FORMAT')
        raise SystemExit(5)
    rest = stat[closing + 2:].split()
    if len(rest) < 3:
        print('ERROR_FORMAT')
        raise SystemExit(5)
    pid = int(entry.name)
    parsed_count += 1
    state, process_group = rest[0], int(rest[2])
    if process_group == group and state != b'Z':
        live.append(pid)
if parsed_count == 0:
    print('ERROR_NO_PROCESSES_OBSERVED')
    raise SystemExit(6)
suffix = ' '.join(str(pid) for pid in sorted(live))
print('OK' + (f' {suffix}' if suffix else ''))
'''.strip()


DEV_PID_SCRIPT = r'''
import os

DEV_SEQUENCES = (('next', 'dev'), ('yarn', 'dev'), ('yarn.js', 'dev'), ('yarn.cjs', 'dev'), ('npm', 'run', 'dev'),
                 ('npm-cli.js', 'run', 'dev'))


def read_stat(pid):
    stat = open(f'/proc/{pid}/stat', 'rb').read()
    closing = stat.rfind(b')')
    if closing < 0:
        raise ValueError('format')
    rest = stat[closing + 2:].split()
    if len(rest) < 2:
        raise ValueError('format')
    return rest[0], int(rest[1])


def is_dev(argv):
    words = [os.path.basename(word) for arg in argv for word in arg.split()]
    if words and words[0].startswith('next-server'):
        return True
    for sequence in DEV_SEQUENCES:
        for index in range(len(words) - len(sequence) + 1):
            if tuple(words[index:index + len(sequence)]) == sequence:
                return True
    return False


try:
    entries = [entry.name for entry in os.scandir('/proc') if entry.name.isdigit()]
    ancestors = set()
    pid = os.getpid()
    while pid > 1 and pid not in ancestors:
        ancestors.add(pid)
        pid = read_stat(pid)[1]
except (OSError, ValueError) as exc:
    print(f'ERROR_PROC:{type(exc).__name__}')
    raise SystemExit(2)
live = []
for name in entries:
    pid = int(name)
    if pid in ancestors:
        continue
    try:
        state, _parent = read_stat(pid)
        argv = open(f'/proc/{pid}/cmdline', 'rb').read().decode('utf-8', 'replace').split('\0')
    except (FileNotFoundError, ProcessLookupError):
        continue
    except (OSError, ValueError) as exc:
        print(f'ERROR_STAT:{type(exc).__name__}')
        raise SystemExit(4)
    if state != b'Z' and is_dev(argv):
        live.append(pid)
suffix = ' '.join(str(pid) for pid in sorted(live))
print('OK' + (f' {suffix}' if suffix else ''))
'''.strip()

class LongitudinalInstrumentError(RuntimeError):
    """The trusted boundary instrument could not produce an atomic phase manifest."""


def _listener_probe(port: int) -> str:
    return f'python3 -c {shlex.quote(LISTENER_PID_SCRIPT)} {port}'


def _group_probe(process_group: str = '"$owned"') -> str:
    return f'python3 -c {shlex.quote(GROUP_PID_SCRIPT)} {process_group}'


def _dev_probe() -> str:
    return f'python3 -c {shlex.quote(DEV_PID_SCRIPT)}'


def enabled(task: TaskRecord) -> bool:
    return bool((task.raw.get(BOUNDARY_DRIVER_FIELD) or '').strip())


def _scrub_db_copies(task: TaskRecord) -> bool:
    value = task.raw.get(SCRUB_DB_COPIES_FIELD, False)
    if not isinstance(value, bool):
        raise LongitudinalInstrumentError(f'{task.task_id}: {SCRUB_DB_COPIES_FIELD} must be a boolean')
    return value


def _scrub(sandbox: SandboxClient, paths: tuple[str, ...] | list[str], what: str) -> None:
    out = sandbox.run('rm -f ' + ' '.join(shlex.quote(p) for p in paths) + ' && ! ls ' +
                      ' '.join(shlex.quote(p) for p in paths) + ' 2>/dev/null && echo SCRUB_OK')
    if 'SCRUB_OK' not in out:
        raise LongitudinalInstrumentError(f'could not remove {what} from the pod')


def _safe_eval_name(value: object) -> str:
    name = str(value or '').strip()
    path = PurePosixPath(name)
    if not name or path.is_absolute() or '..' in path.parts or len(path.parts) != 1:
        raise LongitudinalInstrumentError(f'unsafe eval-file name: {name!r}')
    return name


def _eval_uri(task: TaskRecord, name: str) -> str:
    uri = str((task.raw.get('eval_files') or {}).get(name) or '').strip()
    if not uri:
        raise LongitudinalInstrumentError(f'{task.task_id}: eval_files has no {name!r}')
    return uri


def _fetch(uri: str, load_eval) -> bytes:
    """`load_eval` is the suite's loader: eval-file reference -> bytes (runner-side, sha256-checked against the record)."""
    try:
        payload = load_eval(uri)
    except Exception as exc:
        raise LongitudinalInstrumentError(f'could not fetch longitudinal asset: {type(exc).__name__}: {exc}') from exc
    if len(payload) > REMOTE_ARTIFACT_CAP:
        raise LongitudinalInstrumentError(f'longitudinal asset exceeds {REMOTE_ARTIFACT_CAP} bytes')
    return payload


def _check_candidate_path(sandbox: SandboxClient, path: str) -> None:
    parsed = PurePosixPath(path)
    if (str(parsed) != path or '..' in parsed.parts or not path.startswith('/home/ubuntu/')
            or path.startswith('/home/ubuntu/app/')):
        raise LongitudinalInstrumentError(f'candidate delivery path is not safely out-of-tree: {path!r}')
    resolved = sandbox.run(f'realpath -m -- {shlex.quote(path)}; echo REALPATH_DONE').splitlines()
    if 'REALPATH_DONE' not in resolved or not resolved or resolved[0].strip() != path:
        raise LongitudinalInstrumentError(f'candidate delivery destination traverses a symlink: {path!r}')


def _write_candidate_text(sandbox: SandboxClient, path: str, text: str) -> None:
    _check_candidate_path(sandbox, path)
    result = sandbox.file_operation(path=path, command='overwrite', file_text=text)
    if result.get('error'):
        raise LongitudinalInstrumentError(f'could not write {path}: {result["error"][:300]}')


def _has_interface(task: TaskRecord, phase: int) -> bool:
    mapping = task.raw.get(INTERFACE_FILES_FIELD) or {}
    return not (isinstance(mapping, dict) and str(phase) in mapping and mapping[str(phase)] is None)


def _out_of_tree(path: object) -> bool:
    if not isinstance(path, str):
        return False
    parsed = PurePosixPath(path)
    return (str(parsed) == path and '..' not in parsed.parts and path.startswith('/home/ubuntu/')
            and not path.startswith('/home/ubuntu/app/'))


def _attachments(task: TaskRecord) -> dict[str, dict[str, str]]:
    """The declared `turn_attachment_files`, validated whole before anything is fetched or delivered."""
    mapping = task.raw.get(ATTACHMENT_FILES_FIELD)
    if mapping is None:
        return {}
    if not isinstance(mapping, dict):
        raise LongitudinalInstrumentError(f'{task.task_id}: {ATTACHMENT_FILES_FIELD} must be an object')
    phases = {str(n) for n in range(1, len(task.turns) + 1)}
    eval_files = task.raw.get('eval_files') or {}
    for key, files in mapping.items():
        if key not in phases:
            raise LongitudinalInstrumentError(
                f'{task.task_id}: {ATTACHMENT_FILES_FIELD} key {key!r} is not a phase in 1..{len(task.turns)}')
        if not isinstance(files, dict) or not files:
            raise LongitudinalInstrumentError(
                f'{task.task_id}: {ATTACHMENT_FILES_FIELD}[{key!r}] must be a non-empty object')
        for path, name in files.items():
            if not _out_of_tree(path):
                raise LongitudinalInstrumentError(
                    f'{task.task_id}: {ATTACHMENT_FILES_FIELD}[{key!r}] path is not out-of-tree: {path!r}')
            if not isinstance(name, str) or _safe_eval_name(name) != name or name not in eval_files:
                raise LongitudinalInstrumentError(
                    f'{task.task_id}: {ATTACHMENT_FILES_FIELD}[{key!r}][{path!r}] names {name!r}, which eval_files lacks')
            if _has_interface(task, int(key)) and path == _interface_path(task, int(key)):
                raise LongitudinalInstrumentError(
                    f'{task.task_id}: {ATTACHMENT_FILES_FIELD}[{key!r}] overwrites the phase interface note at {path}')
    return mapping


def _load_attachments(task: TaskRecord, phase: int, load_eval) -> dict[str, tuple[str, str]]:
    out = {}
    for path, name in (_attachments(task).get(str(phase)) or {}).items():
        raw = _fetch(_eval_uri(task, name), load_eval)
        try:
            out[path] = (raw.decode('utf-8'), hashlib.sha256(raw).hexdigest())
        except UnicodeDecodeError as exc:
            raise LongitudinalInstrumentError(f'{name}: attachment is not UTF-8') from exc
    return out


def _publish_attachments(sandbox: SandboxClient, delivery: dict[str, tuple[str, str]]) -> dict[str, str]:
    for path, (text, _digest) in delivery.items():
        _check_candidate_path(sandbox, path)
        parent = str(PurePosixPath(path).parent)
        if 'MKDIR_DONE' not in sandbox.run(f'mkdir -p -- {shlex.quote(parent)} && echo MKDIR_DONE'):
            raise LongitudinalInstrumentError(f'could not create {parent} for an attachment')
        _write_candidate_text(sandbox, path, text)
    return {path: digest for path, (_text, digest) in delivery.items()}


def _interface_name(task: TaskRecord, phase: int) -> str:
    mapping = task.raw.get(INTERFACE_FILES_FIELD) or {}
    value = mapping.get(str(phase), mapping.get(phase))
    return _safe_eval_name(value)


def _driver_files(task: TaskRecord) -> list[str]:
    """The declared `turn_boundary_driver_files`, validated whole before anything is fetched."""
    names = task.raw.get(DRIVER_FILES_FIELD)
    if names is None:
        return []
    if not isinstance(names, list):
        raise LongitudinalInstrumentError(f'{task.task_id}: {DRIVER_FILES_FIELD} must be a list')
    driver = _safe_eval_name(task.raw.get(BOUNDARY_DRIVER_FIELD))
    eval_files = task.raw.get('eval_files') or {}
    for index, name in enumerate(names):
        if not isinstance(name, str) or not name or _safe_eval_name(name) != name:
            raise LongitudinalInstrumentError(f'{task.task_id}: {DRIVER_FILES_FIELD}[{index}] is not a safe name: {name!r}')
        if name == driver:
            raise LongitudinalInstrumentError(f'{task.task_id}: {DRIVER_FILES_FIELD} names the driver itself')
        if name in names[:index]:
            raise LongitudinalInstrumentError(f'{task.task_id}: {DRIVER_FILES_FIELD} repeats {name!r}')
        if name not in eval_files:
            raise LongitudinalInstrumentError(f'{task.task_id}: {DRIVER_FILES_FIELD} names {name!r}, which eval_files lacks')
    return names


def _interface_paths(task: TaskRecord) -> dict[str, str]:
    """The declared `turn_interface_paths`, validated whole: a malformed entry is an authoring error, never a
    silent fallback to INTERFACE_PATH (which would deliver the note somewhere the turn does not name)."""
    mapping = task.raw.get(INTERFACE_PATHS_FIELD)
    if mapping is None:
        return {}
    if not isinstance(mapping, dict):
        raise LongitudinalInstrumentError(f'{task.task_id}: {INTERFACE_PATHS_FIELD} must be an object')
    phases = {str(n) for n in range(1, len(task.turns) + 1)}
    for key, value in mapping.items():
        if key not in phases:
            raise LongitudinalInstrumentError(
                f'{task.task_id}: {INTERFACE_PATHS_FIELD} key {key!r} is not a phase in 1..{len(task.turns)}')
        if not isinstance(value, str) or not value:
            raise LongitudinalInstrumentError(
                f'{task.task_id}: {INTERFACE_PATHS_FIELD}[{key!r}] must be a non-empty path string')
    return mapping


def _interface_path(task: TaskRecord, phase: int) -> str:
    return _interface_paths(task).get(str(phase), INTERFACE_PATH)


def _load_interface(task: TaskRecord, phase: int, load_eval) -> tuple[str, str]:
    name = _interface_name(task, phase)
    raw = _fetch(_eval_uri(task, name), load_eval)
    try:
        text = raw.decode('utf-8')
    except UnicodeDecodeError as exc:
        raise LongitudinalInstrumentError(f'{name}: phase interface is not UTF-8') from exc
    return text, hashlib.sha256(raw).hexdigest()


def _application_origin(value: object, context: str) -> tuple[str, int]:
    parsed = urllib.parse.urlsplit(str(value or ''))
    if (parsed.scheme not in ('http', 'https') or not parsed.hostname or parsed.username is not None
            or parsed.password is not None or parsed.path not in ('', '/') or parsed.query or parsed.fragment):
        raise LongitudinalInstrumentError(f'{context} is not an application origin')
    try:
        port = parsed.port or (443 if parsed.scheme == 'https' else 80)
    except ValueError as exc:
        raise LongitudinalInstrumentError(f'{context} has an invalid port') from exc
    return f'{parsed.scheme}://{parsed.netloc}', port


def _publish_interface(sandbox: SandboxClient, task: TaskRecord, phase: int, load_eval) -> str:
    text, digest = _load_interface(task, phase, load_eval)
    _write_candidate_text(sandbox, _interface_path(task, phase), text)
    return digest


def _source_archive(sandbox: SandboxClient, app_dir: str, local: Path, remote: str) -> dict:
    exclusions = ' '.join(f'--exclude={shlex.quote(value)}' for value in SOURCE_EXCLUDES)
    out = sandbox.run(
        f'set -o pipefail; cd {shlex.quote(app_dir)} && '
        f'tar --sort=name --mtime=@0 --owner=0 --group=0 --numeric-owner '
        f'{exclusions} -cf - . | gzip -n > {shlex.quote(remote)}; '
        f'rc=$?; [ "$rc" -ne 0 ] || gzip -t {shlex.quote(remote)}; gz=$?; '
        '[ "$rc" -eq 0 ] && rc=$gz; echo ARCHIVE_$rc', timeout=900)
    if 'ARCHIVE_0' not in out:
        raise LongitudinalInstrumentError('could not create complete source archive')
    artifact = _pull_remote(sandbox, remote, local)
    _validate_gzip(local)
    return artifact


def prepare(sandbox: SandboxClient, task: TaskRecord, ctx: dict, load_eval) -> None:
    """Validate the opt-in, fetch the hidden driver runner-side, and reveal only phase one."""
    if not enabled(task):
        return
    if not ctx.get('is_edit_task'):
        raise LongitudinalInstrumentError(f'{task.task_id}: longitudinal boundaries currently require an edit baseline')
    if 'fixture_reassert.sql' in (task.raw.get('eval_files') or {}):
        raise LongitudinalInstrumentError(
            f'{task.task_id}: longitudinal tasks cannot reassert fixtures after the measured history')
    published = (ctx.get('published') or {}).get('app')
    if not published:
        raise LongitudinalInstrumentError(f'{task.task_id}: no evaluator-reachable published app URL')
    published, _published_port = _application_origin(published, f'{task.task_id}: published app URL')
    browser_app, browser_port = _application_origin(
        ctx.get('dev_server_url'), f'{task.task_id}: pod-local browser app URL')
    if browser_app != f'http://localhost:{browser_port}' or browser_port != ctx.get('dev_server_port'):
        raise LongitudinalInstrumentError(
            f'{task.task_id}: pod-local browser app URL is not bound to the configured server port')

    # Every declared interface path is checked now, so a bad one fails setup rather than boundary N.
    # Delivery re-checks at write time, since the candidate can change the filesystem in between.
    for path in _interface_paths(task).values():
        _check_candidate_path(sandbox, path)
    for files in _attachments(task).values():
        for path in files:
            _check_candidate_path(sandbox, path)
    driver_file_names = _driver_files(task)
    if _scrub_db_copies(task):
        _scrub(sandbox, BASELINE_DB_COPIES, 'the baseline database download')

    driver_name = _safe_eval_name(task.raw.get(BOUNDARY_DRIVER_FIELD))
    root = Path(ctx['out_dir']) / task.task_id / 'boundaries'
    root.mkdir(parents=True, exist_ok=True)
    driver_path = root / driver_name
    driver = _fetch(_eval_uri(task, driver_name), load_eval)
    driver_path.write_bytes(driver)
    os.chmod(driver_path, 0o500)
    driver_files = {}
    for name in driver_file_names:
        data = _fetch(_eval_uri(task, name), load_eval)
        (root / name).write_bytes(data)
        os.chmod(root / name, 0o400)
        driver_files[name] = hashlib.sha256(data).hexdigest()

    oid_out = sandbox.run(f'cd {shlex.quote(ctx["app_dir"])} && git rev-parse livebench-baseline^{{commit}}')
    baseline_oid = next((line.strip() for line in reversed(oid_out.splitlines())
                         if len(line.strip()) == 40 and all(c in '0123456789abcdef' for c in line.strip())), None)
    if baseline_oid is None:
        raise LongitudinalInstrumentError(f'{task.task_id}: initialized baseline commit is unavailable')
    baseline_source = _source_archive(
        sandbox, ctx['app_dir'], root / 'baseline-source.tar.gz', '/tmp/livebench-longitudinal-baseline-source.tar.gz')

    # Data bytes are checkpointed independently of source. info/exclude is runner-owned and does not
    # alter the candidate's committed .gitignore or final diff.
    out = sandbox.run(
        f'mkdir -p {shlex.quote(DATA_ROOT)} && '
        f'printf "\n.assurance-data/\n" >> {shlex.quote(ctx["app_dir"] + "/.git/info/exclude")} && echo LONG_READY')
    if 'LONG_READY' not in out:
        raise LongitudinalInstrumentError(f'{task.task_id}: could not initialize longitudinal data root')
    interface_sha = _publish_interface(sandbox, task, 1, load_eval) if _has_interface(task, 1) else None
    attachment_sha = _publish_attachments(sandbox, _load_attachments(task, 1, load_eval))
    ctx['longitudinal'] = {
        'driver_path': str(driver_path),
        'driver_sha256': hashlib.sha256(driver).hexdigest(),
        'root': str(root),
        'published_app': published,
        'browser_app': browser_app,
        'app_port': browser_port,
        'baseline_oid': baseline_oid,
        'baseline_source': baseline_source,
        'phase_interface_sha256': {'1': interface_sha} if interface_sha else {},
        'phases': [],
        'attempts': [],
    }
    if attachment_sha:
        ctx['longitudinal']['phase_attachment_sha256'] = {'1': attachment_sha}
    if driver_files:
        ctx['longitudinal']['driver_files_sha256'] = driver_files
    # Business drivers must prove that state is exposed through the hydrated application UI, not merely
    # through a JSON facade. The trusted runner-side driver may use the pod's existing browser API.
    # Keep its short-lived credential in memory/environment only: it is never written to a phase
    # state, journal, result, or manifest, and never appears on the subprocess command line.
    browser_auth = getattr(getattr(sandbox, 'session', None), 'headers', {}).get('X-Sandbox-Auth')
    if getattr(sandbox, 'base_url', None):
        ctx['longitudinal']['browser_endpoint'] = sandbox.base_url
        ctx['longitudinal']['browser_auth'] = browser_auth or ''


def _remote_size(sandbox: SandboxClient, path: str) -> int:
    out = sandbox.run(f'stat -c %s {shlex.quote(path)} 2>/dev/null || echo MISSING')
    for line in reversed(out.splitlines()):
        if line.strip().isdigit():
            size = int(line.strip())
            if size > REMOTE_ARTIFACT_CAP:
                raise LongitudinalInstrumentError(f'{path}: {size} bytes exceeds artifact cap')
            return size
    raise LongitudinalInstrumentError(f'{path}: remote artifact missing')


def _pull_remote(sandbox: SandboxClient, remote: str, local: Path) -> dict:
    size = _remote_size(sandbox, remote)
    digest = hashlib.sha256()
    with local.open('wb') as stream:
        for offset in range(0, size, REMOTE_CHUNK_BYTES):
            count = min(REMOTE_CHUNK_BYTES, size - offset)
            encoded = sandbox.run(
                f'dd if={shlex.quote(remote)} iflag=skip_bytes,count_bytes skip={offset} count={count} '
                'status=none | base64 -w0', timeout=300).strip()
            try:
                chunk = base64.b64decode(encoded, validate=True)
            except (ValueError, binascii.Error) as exc:
                raise LongitudinalInstrumentError(f'{remote}: invalid base64 at offset {offset}') from exc
            if len(chunk) != count:
                raise LongitudinalInstrumentError(
                    f'{remote}: short chunk at offset {offset}: {len(chunk)} != {count}')
            stream.write(chunk)
            digest.update(chunk)
    return {'path': str(local), 'bytes': size, 'sha256': digest.hexdigest()}


def _validate_gzip(path: Path) -> None:
    try:
        with gzip.open(path, 'rb') as stream:
            while stream.read(1024 * 1024):
                pass
    except (OSError, EOFError) as exc:
        raise LongitudinalInstrumentError(f'{path}: retrieved gzip is incomplete') from exc


def _source_checkpoint(sandbox: SandboxClient, app_dir: str, phase_dir: Path, label: str, baseline_oid: str) -> dict:
    remote = f'/tmp/livebench-longitudinal-source-{label}.patch.gz'
    qdir, qremote = shlex.quote(app_dir), shlex.quote(remote)
    exclusions = ' '.join(shlex.quote(value) for value in GIT_SOURCE_EXCLUDES)
    out = sandbox.run(
        f'set -o pipefail; cd {qdir} && git cat-file -e {shlex.quote(baseline_oid)}^{{commit}} && '
        f'git add -Af -- . {exclusions} && '
        f'git diff --binary --cached {shlex.quote(baseline_oid)} -- . {exclusions} '
        f'| gzip -n > {qremote}; rc=$?; [ "$rc" -ne 0 ] || gzip -t {qremote}; gz=$?; '
        '[ "$rc" -eq 0 ] && rc=$gz; echo SOURCE_$rc', timeout=900)
    if 'SOURCE_0' not in out:
        raise LongitudinalInstrumentError(f'phase {label}: could not create baseline-relative source checkpoint')
    patch = _pull_remote(sandbox, remote, phase_dir / f'source-{label}.patch.gz')
    _validate_gzip(Path(patch['path']))
    archive = _source_archive(
        sandbox, app_dir, phase_dir / f'source-{label}.tar.gz',
        f'/tmp/livebench-longitudinal-source-{label}.tar.gz')
    return {'baseline_oid': baseline_oid, 'patch': patch, 'archive': archive}


def _snapshot_remotes(phase: int) -> tuple[str, str]:
    return f'/tmp/livebench-longitudinal-{phase}.dump', f'/tmp/livebench-longitudinal-{phase}-data.tar.gz'


def _state_snapshots(sandbox: SandboxClient, phase_dir: Path, phase: int) -> tuple[dict, dict]:
    db_remote, data_remote = _snapshot_remotes(phase)
    libpq = POD_DATABASE_URL.split('?', 1)[0]
    # The candidate may delete the data root; that is its state, so archive it as empty and record the absence
    # instead of aborting the run. The pod is not modified: an empty scratch directory stands in for the root.
    out = sandbox.run(
        f'pg_dump -Fc -d {shlex.quote(libpq)} -f {shlex.quote(db_remote)} && '
        f'if [ -d {shlex.quote(DATA_ROOT)} ]; then data_src={shlex.quote(DATA_ROOT)}; '
        'else echo DATA_ROOT_ABSENT; data_src=$(mktemp -d); fi && '
        f'tar -C "$data_src" -czf {shlex.quote(data_remote)} . && echo SNAPSHOT_OK', timeout=900)
    if 'SNAPSHOT_OK' not in out:
        raise LongitudinalInstrumentError(f'phase {phase}: database/data snapshot failed')
    db = _pull_remote(sandbox, db_remote, phase_dir / 'database.dump')
    data = _pull_remote(sandbox, data_remote, phase_dir / 'data.tar.gz')
    data['root_absent'] = 'DATA_ROOT_ABSENT' in out
    return db, data


def _stop_next(sandbox: SandboxClient, *, port: int = 3000, pid_file: str = BOUNDARY_PID_FILE,
               stop_attempts: int = 40) -> None:
    """Stop the owned process group, any exact-port listener and any dev-server process, then prove quiescence.

    A model-started `next dev` parent watches next.config.js and respawns its server when the boundary build
    rewrites that file, so killing only the listener leaves a foreign server racing the production start.
    A LISTEN row whose owner is mid-exit (fds already closed) probes as ERROR_UNMAPPED for ~0.1s; that is
    "not quiescent yet", so the loop keeps waiting and only the final proof must see no unmapped listener.
    """
    listener_probe = _listener_probe(port)
    group_probe = _group_probe('"$receipt_group"')
    dev_probe = _dev_probe()
    out = sandbox.run(
        f'probe_listeners() {{ probe_out=$({listener_probe}); probe_rc=$?; unmapped=""; '
        r'  case "$probe_out" in OK) listeners="";; OK\ *) listeners="${probe_out#OK }";; '
        r'    ERROR_UNMAPPED:*) listeners=""; unmapped="${probe_out#ERROR_UNMAPPED:}";; *) return 1;; esac; '
        '  [ "$probe_rc" = 0 ] || [ -n "$unmapped" ] || return 1; }; '
        f'probe_group() {{ if [ -z "$receipt_group" ]; then group_live=""; return 0; fi; '
        f'  group_out=$({group_probe}) || return 1; '
        r'  case "$group_out" in OK) group_live="";; OK\ *) group_live="${group_out#OK }";; *) return 1;; esac; }; '
        f'probe_dev() {{ dev_out=$({dev_probe}) || return 1; '
        r'  case "$dev_out" in OK) dev_live="";; OK\ *) dev_live="${dev_out#OK }";; *) return 1;; esac; }; '
        'owned=""; receipt_group=""; '
        f'if [ -s {shlex.quote(pid_file)} ]; then read -r candidate born < {shlex.quote(pid_file)}; '
        '  case "$candidate:$born" in *[!0-9:]*|:*) candidate="";; esac; '
        '  if [ -n "$candidate" ]; then '
        '    if [ -r "/proc/$candidate/stat" ]; then '
        '      stat=$(cat "/proc/$candidate/stat"); rest=${stat##*) }; set -- $rest; current=${20}; '
        '      if [ "$current" = "$born" ]; then owned="$candidate"; receipt_group="$candidate"; '
        '      kill -TERM -- "-$owned" 2>/dev/null || kill -TERM "$owned" 2>/dev/null || true; '
        '      fi; '
        '    else receipt_group="$candidate"; '
        '    fi; '
        '  fi; '
        'fi; '
        'probe_listeners || { echo LISTENER_PROBE_FAILED:$probe_out; exit 75; }; '
        'probe_dev || { echo DEV_PROBE_FAILED:$dev_out; exit 78; }; '
        'for pid in $listeners $dev_live; do kill -TERM "$pid" 2>/dev/null || true; done; '
        f'for unused in $(seq 1 {stop_attempts}); do '
        '  probe_listeners || { echo LISTENER_PROBE_FAILED:$probe_out; exit 75; }; '
        '  probe_group || { echo GROUP_PROBE_FAILED:$group_out; exit 77; }; '
        '  probe_dev || { echo DEV_PROBE_FAILED:$dev_out; exit 78; }; '
        '  [ -z "$listeners$unmapped" ] && [ -z "$group_live" ] && [ -z "$dev_live" ] && break; sleep 0.25; '
        'done; '
        'probe_listeners || { echo LISTENER_PROBE_FAILED:$probe_out; exit 75; }; '
        'probe_group || { echo GROUP_PROBE_FAILED:$group_out; exit 77; }; '
        'probe_dev || { echo DEV_PROBE_FAILED:$dev_out; exit 78; }; '
        'if [ -n "$listeners$unmapped" ] || [ -n "$group_live" ] || [ -n "$dev_live" ]; then '
        '  [ -n "$owned" ] && [ -n "$group_live" ] && kill -KILL -- "-$owned" 2>/dev/null || true; '
        '  for pid in $listeners $dev_live; do kill -KILL "$pid" 2>/dev/null || true; done; sleep 0.5; '
        'fi; '
        'probe_listeners || { echo LISTENER_PROBE_FAILED:$probe_out; exit 75; }; '
        'probe_group || { echo GROUP_PROBE_FAILED:$group_out; exit 77; }; '
        'probe_dev || { echo DEV_PROBE_FAILED:$dev_out; exit 78; }; '
        f'if [ -z "$listeners$unmapped" ] && [ -z "$group_live" ] && [ -z "$dev_live" ]; then '
        f'  rm -f {shlex.quote(pid_file)} && echo NEXT_STOPPED || echo NEXT_STOP_FAILED; '
        'else echo NEXT_STOP_FAILED; fi', timeout=STOP_TIMEOUT_SECONDS)
    if 'NEXT_STOPPED' not in out:
        detail = out[-300:] or f'no probe output within {STOP_TIMEOUT_SECONDS}s (the stop command timed out)'
        raise LongitudinalInstrumentError(f'could not prove Next server quiescence: {detail}')


def _start_next(app: NextProject) -> None:
    """Start a recorded process group and prove that group owns every listener on the graded port."""
    out = app.sandbox.run(
        f'cd {app.q} && {NODE_ACTIVATE}' + '{ '
        # alive: the server process exists and is not a zombie; sets $now to its start time (stat field 22).
        'alive() { stat=$(cat "/proc/$pid/stat" 2>/dev/null) || return 1; rest=${stat##*) }; set -- $rest; '
        '  [ "$1" != Z ] && now=${20}; }; '
        f'nohup setsid npx next start -p {app.port} -H {BIND_ALL} '
        f'< /dev/null > {BOUNDARY_SERVER_LOG} 2>&1 & pid=$!; pgid=""; '
        f'for unused in $(seq 1 {START_GROUP_POLLS}); do '
        '  alive || break; '
        '  pgid=$(ps -o pgid= -p "$pid" | tr -d " "); [ "$pgid" = "$pid" ] && break; sleep 0.1; '
        'done; '
        'alive || { echo NEXT_DIED; exit 71; }; '
        '[ "$pgid" = "$pid" ] || { echo NEXT_BAD_GROUP; exit 72; }; '
        'born=$now; sleep 2; '
        # A server that exits just after it makes its group (still listed, or an unreaped zombie, at the first check)
        # is caught here, after the settle, and the pid file is only written for a process that is still the one we started.
        'alive && [ "$now" = "$born" ] || { echo NEXT_DIED; exit 71; }; '
        f'printf "%s %s\n" "$pid" "$born" > {BOUNDARY_PID_FILE}; '
        'echo NEXT_STARTED; }', timeout=30)
    if 'NEXT_STARTED' not in out:
        raise RuntimeError(f'{app.task_id}: production server did not launch: {out[-300:]}')
    app.wait_ready(log=BOUNDARY_SERVER_LOG)
    listener_probe = _listener_probe(app.port)
    verify = app.sandbox.run(
        f'probe_out=$({listener_probe}) || {{ echo LISTENER_PROBE_FAILED:$?; exit 75; }}; '
        r'case "$probe_out" in OK) listeners="";; OK\ *) listeners="${probe_out#OK }";; '
        '  *) echo LISTENER_PROBE_INVALID:$probe_out; exit 75;; esac; '
        f'read -r owned born < {BOUNDARY_PID_FILE}; '
        '[ -n "$listeners" ] || { echo NO_LISTENER; exit 73; }; '
        'for pid in $listeners; do pgid=$(ps -o pgid= -p "$pid" | tr -d " "); '
        '  [ "$pgid" = "$owned" ] || { echo FOREIGN_LISTENER_$pid; exit 74; }; done; '
        '[ -r "/proc/$owned/stat" ] || { echo OWNED_MISSING; exit 76; }; '
        'stat=$(cat "/proc/$owned/stat"); rest=${stat##*) }; set -- $rest; current=${20}; '
        '[ "$current" = "$born" ] && echo NEXT_OWNED',
        timeout=30)
    if 'NEXT_OWNED' not in verify:
        raise RuntimeError(f'{app.task_id}: production listener ownership was not proven: {verify[-300:]}')


def _application_failure(task: TaskRecord, phase: int, kind: str, detail: str, previous: list) -> dict:
    return {
        'schema_version': BOUNDARY_SCHEMA_VERSION,
        'task_id': task.task_id,
        'round': phase,
        'status': 'application_failure',
        'score': 0.0,
        'criteria': [{'id': f'phase_{phase}.{kind}', 'pass': False, 'required': True, 'note': detail[:500]}],
        'state': {'previous_outputs': previous, 'application_failure': {'kind': kind, 'detail': detail[:1000]}},
        'journal_complete': True,
        'reveals': {},
    }


def _validate_result(task: TaskRecord, phase: int, result: object) -> dict:
    if not isinstance(result, dict):
        raise LongitudinalInstrumentError(f'phase {phase}: driver result is not an object')
    if result.get('schema_version') != BOUNDARY_SCHEMA_VERSION:
        raise LongitudinalInstrumentError(f'phase {phase}: wrong driver schema version')
    if result.get('task_id') != task.task_id or result.get('round') != phase:
        raise LongitudinalInstrumentError(f'phase {phase}: driver identity mismatch')
    if result.get('status') not in ('measured', 'application_failure'):
        raise LongitudinalInstrumentError(f'phase {phase}: driver reported instrument status {result.get("status")!r}')
    if not isinstance(result.get('criteria'), list) or not isinstance(result.get('state'), dict):
        raise LongitudinalInstrumentError(f'phase {phase}: driver omitted criteria/state')
    if result.get('journal_complete') is not True:
        raise LongitudinalInstrumentError(f'phase {phase}: operation journal is incomplete')
    score = result.get('score')
    if score is not None and (isinstance(score, bool) or not isinstance(score, (int, float)) or not 0 <= score <= 1):
        raise LongitudinalInstrumentError(f'phase {phase}: invalid score {score!r}')
    if not isinstance(result.get('reveals', {}), dict):
        raise LongitudinalInstrumentError(f'phase {phase}: reveals must be an object')
    return result


def _reseed_lane_budget(task: TaskRecord) -> float | None:
    value = task.raw.get(RESEED_LANE_BUDGET_FIELD)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise LongitudinalInstrumentError(f'{RESEED_LANE_BUDGET_FIELD} must be a positive number of seconds')
    return float(value)


def _run_driver(task: TaskRecord, ctx: dict, phase_dir: Path, phase: int, previous: list) -> dict:
    state_path = phase_dir / 'state-in.json'
    journal_path = phase_dir / 'journal.json'
    result_path = phase_dir / 'result.json'
    state_path.write_text(json.dumps(previous, indent=1), encoding='utf-8')
    if not journal_path.exists():
        journal_path.write_text(json.dumps({'schema_version': 1, 'operations': []}), encoding='utf-8')
    cmd = [sys.executable, ctx['longitudinal']['driver_path'], '--base', ctx['longitudinal']['published_app'],
           '--browser-base', ctx['longitudinal']['browser_app'],
           '--round', str(phase), '--state', str(state_path), '--journal', str(journal_path), '--out', str(result_path)]
    if phase == len(task.turns):
        cmd.append('--is-final')
    lane_budget = _reseed_lane_budget(task)
    timeout = DRIVER_TIMEOUT_SECONDS
    if lane_budget is not None:
        cmd.extend(['--reseed-lane-budget', str(lane_budget)])
        timeout = max(DRIVER_TIMEOUT_SECONDS, lane_budget + RESEED_LANE_DRIVER_MARGIN_SECONDS)
    driver_env = os.environ.copy()
    browser_endpoint = ctx['longitudinal'].get('browser_endpoint')
    if browser_endpoint:
        driver_env['LIVEBENCH_SANDBOX_URL'] = browser_endpoint
        driver_env['LIVEBENCH_SANDBOX_AUTH'] = ctx['longitudinal'].get('browser_auth') or ''
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            env=driver_env,
        )
    except subprocess.TimeoutExpired as exc:
        raise LongitudinalInstrumentError(f'phase {phase}: driver timed out') from exc
    (phase_dir / 'driver.stdout').write_text(proc.stdout or '', encoding='utf-8')
    (phase_dir / 'driver.stderr').write_text(proc.stderr or '', encoding='utf-8')
    if proc.returncode != 0 or not result_path.exists():
        raise LongitudinalInstrumentError(
            f'phase {phase}: driver failed rc={proc.returncode}: {(proc.stderr or proc.stdout)[-500:]}')
    try:
        result = json.loads(result_path.read_text(encoding='utf-8'))
        journal = json.loads(journal_path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise LongitudinalInstrumentError(f'phase {phase}: unreadable result/journal') from exc
    if not isinstance(journal, dict) or not isinstance(journal.get('operations'), list):
        raise LongitudinalInstrumentError(f'phase {phase}: invalid operation journal')
    return _validate_result(task, phase, result)


def _reveal_paths(task: TaskRecord, phase: int) -> set[str]:
    mapping = task.raw.get(REVEAL_PATHS_FIELD) or {}
    values = mapping.get(str(phase), mapping.get(phase, [])) or []
    if not isinstance(values, list):
        raise LongitudinalInstrumentError(f'phase {phase}: reveal allowlist must be a list')
    allowed = set()
    for value in values:
        path = str(value)
        parsed = PurePosixPath(path)
        if (str(parsed) != path or '..' in parsed.parts or not path.startswith('/home/ubuntu/')
                or path.startswith('/home/ubuntu/app/')):
            raise LongitudinalInstrumentError(f'phase {phase}: reveal path is not out-of-tree: {path!r}')
        allowed.add(path)
    return allowed


def _reveal_hashes(task: TaskRecord, phase: int, result: dict) -> dict:
    reveals = result.get('reveals') or {}
    allowed = _reveal_paths(task, phase)
    if set(reveals) - allowed:
        raise LongitudinalInstrumentError(
            f'phase {phase}: driver attempted undeclared reveal paths {sorted(set(reveals) - allowed)}')
    for path, text in reveals.items():
        if not isinstance(text, str):
            raise LongitudinalInstrumentError(f'phase {phase}: reveal {path} is not text')
    return {path: hashlib.sha256(text.encode()).hexdigest() for path, text in reveals.items()}


def _apply_reveals(sandbox: SandboxClient, task: TaskRecord, phase: int, result: dict) -> dict:
    hashes = _reveal_hashes(task, phase, result)
    for path, text in (result.get('reveals') or {}).items():
        _write_candidate_text(sandbox, path, text)
    return hashes


def _write_manifest(path: Path, manifest: dict) -> None:
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding='utf-8')
    os.replace(temporary, path)


def _build_with_recorded_transform(app: NextProject, phase: int) -> dict:
    """Build with the deterministic type-gate patch, then restore candidate source exactly."""
    backup = f'/tmp/livebench-longitudinal-next-config-{phase}'
    before = app.sandbox.run(
        f'cd {app.q} && if [ -f next.config.js ]; then cp -p next.config.js {shlex.quote(backup)} && '
        'sha256sum next.config.js | cut -d" " -f1; else echo ABSENT; fi')
    before_hash = before.splitlines()[-1].strip() if before.splitlines() else 'ABSENT'
    build_error = None
    transformed_hash = before_hash
    try:
        app.relax_type_errors()
        transformed = app.sandbox.run(
            f'cd {app.q} && if [ -f next.config.js ]; then sha256sum next.config.js | cut -d" " -f1; '
            'else echo ABSENT; fi')
        transformed_hash = transformed.splitlines()[-1].strip() if transformed.splitlines() else 'ABSENT'
        app.build()
    except Exception as exc:  # noqa: BLE001 - candidate build failure is returned after source restoration
        build_error = exc
    finally:
        if before_hash == 'ABSENT':
            restored = app.sandbox.run(f'cd {app.q} && [ ! -e next.config.js ] && echo CONFIG_RESTORED')
        else:
            restored = app.sandbox.run(
                f'cd {app.q} && cp -p {shlex.quote(backup)} next.config.js && '
                f'[ "$(sha256sum next.config.js | cut -d\" \" -f1)" = {shlex.quote(before_hash)} ] && '
                'echo CONFIG_RESTORED')
        if 'CONFIG_RESTORED' not in restored:
            raise LongitudinalInstrumentError(f'phase {phase}: could not restore source after build transform')
    if build_error is not None:
        raise build_error
    return {'next_config_before': before_hash, 'next_config_during_build': transformed_hash,
            'source_restored': True}


def _hash_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_result_stage(phase_dir: Path, source_before: dict, source_post_build: dict, build_transform: dict,
                        build_served: bool) -> dict:
    stage = {
        'schema_version': BOUNDARY_SCHEMA_VERSION,
        'result_sha256': _hash_file(phase_dir / 'result.json'),
        'journal_sha256': _hash_file(phase_dir / 'journal.json'),
        'source_before': source_before,
        'source_post_build': source_post_build,
        'build_transform': build_transform,
        'build_served': build_served,
    }
    _write_manifest(phase_dir / 'result-complete.json', stage)
    return stage


def _write_observation(phase_dir: Path, result_stage: dict, source_after: dict) -> dict:
    observation = dict(result_stage)
    observation['source_after'] = source_after
    observation['build_changed_source'] = (
        result_stage['source_before']['archive']['sha256'] != result_stage['source_post_build']['archive']['sha256'])
    observation['runtime_changed_source'] = (
        result_stage['source_post_build']['archive']['sha256'] != source_after['archive']['sha256'])
    _write_manifest(phase_dir / 'observation.json', observation)
    return observation


def _load_stage(phase_dir: Path, name: str) -> tuple[dict, dict] | None:
    path = phase_dir / name
    if not path.exists():
        return None
    try:
        observation = json.loads(path.read_text(encoding='utf-8'))
        result = json.loads((phase_dir / 'result.json').read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise LongitudinalInstrumentError(f'completed {name} stage is unreadable') from exc
    if (_hash_file(phase_dir / 'result.json') != observation.get('result_sha256')
            or _hash_file(phase_dir / 'journal.json') != observation.get('journal_sha256')):
        raise LongitudinalInstrumentError(f'completed {name} artifacts changed after journaling')
    return observation, result


def _record_attempt(longitudinal: dict, phase: int, result: dict, observation_path: Path) -> None:
    attempt = {'phase': phase, 'status': result['status'], 'criteria': result.get('criteria'),
               'observation_path': str(observation_path), 'committed': False}
    attempts = longitudinal.setdefault('attempts', [])
    existing = next((i for i, item in enumerate(attempts) if item['phase'] == phase), None)
    if existing is None:
        attempts.append(attempt)
    else:
        attempts[existing] = attempt


def run_phase(suite, sandbox: SandboxClient, task: TaskRecord, ctx: dict, phase: int, *, final: bool = False,
              deliver_next: bool = True) -> dict:
    """Measure, atomically checkpoint, then deliver one phase; retries resume after durable stages."""
    longitudinal = ctx.get('longitudinal')
    if not longitudinal:
        return {}
    if phase < 1 or phase > len(task.turns):
        raise LongitudinalInstrumentError(f'invalid longitudinal phase {phase}')
    if phase != len(longitudinal['phases']) + 1:
        raise LongitudinalInstrumentError(
            f'phase {phase}: expected phase {len(longitudinal["phases"]) + 1}')

    phase_dir = Path(longitudinal['root']) / f'phase-{phase}'
    phase_dir.mkdir(parents=True, exist_ok=True)
    app = NextProject(sandbox, ctx['app_dir'], task_id=task.task_id, host=BIND_ALL)
    previous = [json.loads((Path(p['manifest_path']).parent / 'result.json').read_text(encoding='utf-8'))
                for p in longitudinal['phases']]
    manifest_path = phase_dir / 'manifest.json'
    next_delivery = None
    next_attachment_delivery = None
    has_next = deliver_next and phase < len(task.turns)

    try:
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
            result = _validate_result(
                task, phase, json.loads((phase_dir / 'result.json').read_text(encoding='utf-8')))
            if (manifest.get('task_id') != task.task_id or manifest.get('phase') != phase
                    or manifest.get('result_sha256') != _hash_file(phase_dir / 'result.json')
                    or manifest.get('journal_sha256') != _hash_file(phase_dir / 'journal.json')):
                raise LongitudinalInstrumentError(f'phase {phase}: committed manifest identity/hash mismatch')
            expected_next_interface = has_next and _has_interface(task, phase + 1)
            expected_next_attachments = has_next and bool(_attachments(task).get(str(phase + 1)))
            if (bool(manifest.get('next_interface')) != expected_next_interface
                    or bool(manifest.get('next_attachments')) != expected_next_attachments):
                raise LongitudinalInstrumentError(
                    f'phase {phase}: committed boundary delivery mode does not match this invocation')
        else:
            completed = _load_stage(phase_dir, 'observation.json')
            if completed is None:
                result_completed = _load_stage(phase_dir, 'result-complete.json')
                if result_completed is None:
                    _stop_next(sandbox)
                    source_before = _source_checkpoint(
                        sandbox, ctx['app_dir'], phase_dir, f'{phase}-before', longitudinal['baseline_oid'])
                    app_failure = None
                    build_transform = {}
                    try:
                        build_transform = _build_with_recorded_transform(app, phase)
                    except Exception as exc:  # application failures are measured; sandbox loss is not
                        if is_unreachable(exc):
                            raise LongitudinalInstrumentError(
                                f'phase {phase}: sandbox unreachable during build') from exc
                        if isinstance(exc, LongitudinalInstrumentError):
                            raise
                        app_failure = f'{type(exc).__name__}: {exc}'
                    source_post_build = _source_checkpoint(
                        sandbox, ctx['app_dir'], phase_dir, f'{phase}-post-build', longitudinal['baseline_oid'])
                    if app_failure is None:
                        try:
                            _start_next(app)
                        except Exception as exc:  # readiness failure is an application outcome unless sandbox was lost
                            if is_unreachable(exc):
                                raise LongitudinalInstrumentError(
                                    f'phase {phase}: sandbox unreachable during start') from exc
                            app_failure = f'{type(exc).__name__}: {exc}'

                    build_served = app_failure is None
                    if app_failure:
                        result = _application_failure(task, phase, 'build_or_start', app_failure, previous)
                        (phase_dir / 'journal.json').write_text(
                            json.dumps(
                                {'schema_version': 1, 'operations': [], 'application_failure': app_failure}, indent=1),
                            encoding='utf-8')
                        (phase_dir / 'result.json').write_text(json.dumps(result, indent=1), encoding='utf-8')
                    else:
                        result = _run_driver(task, ctx, phase_dir, phase, previous)
                    result_stage = _write_result_stage(
                        phase_dir, source_before, source_post_build, build_transform, build_served)
                else:
                    result_stage, result = result_completed
                    result = _validate_result(task, phase, result)
                _record_attempt(longitudinal, phase, result, phase_dir / 'result-complete.json')

                _stop_next(sandbox)
                source_after = _source_checkpoint(
                    sandbox, ctx['app_dir'], phase_dir, f'{phase}-after', longitudinal['baseline_oid'])
                observation = _write_observation(phase_dir, result_stage, source_after)
            else:
                observation, result = completed
                result = _validate_result(task, phase, result)
                _record_attempt(longitudinal, phase, result, phase_dir / 'result-complete.json')

            db, data = _state_snapshots(sandbox, phase_dir, phase)
            if _scrub_db_copies(task):
                _scrub(sandbox, _snapshot_remotes(phase), f'the phase {phase} snapshot')
            reveal_hashes = _reveal_hashes(task, phase, result)
            next_interface = None
            if has_next and _has_interface(task, phase + 1):
                next_text, next_sha = _load_interface(task, phase + 1, suite._load_eval_file)
                next_delivery = (next_text, next_sha)
                next_interface = {'phase': phase + 1, 'sha256': next_sha, 'path': _interface_path(task, phase + 1)}
            next_attachments = None
            if has_next and _attachments(task).get(str(phase + 1)):
                next_attachment_delivery = _load_attachments(task, phase + 1, suite._load_eval_file)
                next_attachments = {'phase': phase + 1,
                                    'files': {path: digest for path, (_t, digest) in next_attachment_delivery.items()}}
            manifest = {
                'schema_version': BOUNDARY_SCHEMA_VERSION,
                'task_id': task.task_id,
                'phase': phase,
                'complete': True,
                'driver_sha256': longitudinal['driver_sha256'],
                **({'driver_files_sha256': longitudinal['driver_files_sha256']}
                   if longitudinal.get('driver_files_sha256') else {}),
                'published_app': longitudinal['published_app'],
                'transport_binding': {
                    'published_origin': longitudinal['published_app'],
                    'browser_origin': longitudinal['browser_app'],
                    'container_port': longitudinal['app_port'],
                    'served_source_sha256': observation['source_post_build']['archive']['sha256'],
                },
                'baseline_source': longitudinal['baseline_source'],
                'source_before': observation['source_before'],
                'source_post_build': observation['source_post_build'],
                'source_after': observation['source_after'],
                'build_transform': observation['build_transform'],
                'build_served': observation['build_served'],
                'build_changed_source': observation['build_changed_source'],
                'runtime_changed_source': observation['runtime_changed_source'],
                'database': db,
                'data': data,
                'result_sha256': observation['result_sha256'],
                'journal_sha256': observation['journal_sha256'],
                'reveals': reveal_hashes,
                'next_interface': next_interface,
                **({'next_attachments': next_attachments} if next_attachments else {}),
            }
            _write_manifest(manifest_path, manifest)

        # The manifest is the commit point. Candidate-visible delivery is deliberately afterward and
        # idempotent, so a failed write cannot expose a future phase without a durable checkpoint.
        if _apply_reveals(sandbox, task, phase, result) != manifest.get('reveals'):
            raise LongitudinalInstrumentError(f'phase {phase}: reveal payload changed after manifest commit')
        if manifest.get('next_interface'):
            next_phase = manifest['next_interface']['phase']
            if next_delivery is None:
                next_delivery = _load_interface(task, next_phase, suite._load_eval_file)
            next_text, next_sha = next_delivery
            if next_sha != manifest['next_interface']['sha256']:
                raise LongitudinalInstrumentError(f'phase {phase}: next interface changed after manifest commit')
            next_path = _interface_path(task, next_phase)
            # A manifest committed before 'path' was recorded has none; one that has it must agree.
            if manifest['next_interface'].get('path', next_path) != next_path:
                raise LongitudinalInstrumentError(f'phase {phase}: next interface path changed after manifest commit')
            _write_candidate_text(sandbox, next_path, next_text)
            longitudinal['phase_interface_sha256'][str(next_phase)] = next_sha
        if manifest.get('next_attachments'):
            next_phase = manifest['next_attachments']['phase']
            if next_attachment_delivery is None:
                next_attachment_delivery = _load_attachments(task, next_phase, suite._load_eval_file)
            if {path: digest for path, (_t, digest) in next_attachment_delivery.items()} != \
                    manifest['next_attachments']['files']:
                raise LongitudinalInstrumentError(f'phase {phase}: next attachments changed after manifest commit')
            longitudinal.setdefault('phase_attachment_sha256', {})[str(next_phase)] = \
                _publish_attachments(sandbox, next_attachment_delivery)

        summary = {'phase': phase, 'status': result['status'], 'score': result.get('score'),
                   'manifest_path': str(manifest_path), 'manifest_sha256': _hash_file(manifest_path)}
        longitudinal['phases'].append(summary)
        for attempt in longitudinal['attempts']:
            if attempt['phase'] == phase:
                attempt['committed'] = True

        if final and manifest['build_served']:
            # Snapshotting quiesced the app. Restart the exact .next build the driver just graded;
            # do not rerun candidate build scripts after the verdict.
            try:
                _start_next(app)
                ctx['final_build_passed'] = True
                ctx['served'] = True
                ctx['hostname'] = longitudinal['published_app']
            except Exception as exc:  # noqa: BLE001 - the recorded business verdict survives delivery failure
                ctx['final_build_passed'] = True
                ctx['served'] = False
                ctx['hostname'] = None
                ctx['build_error'] = f'post-verdict restart failed: {type(exc).__name__}: {exc}'
        elif final:
            ctx['final_build_passed'] = False
            ctx['served'] = False
            ctx['hostname'] = None
        ctx.pop('env_fault', None)
        return result
    except LongitudinalInstrumentError as exc:
        ctx['env_fault'] = str(exc)
        raise
    except Exception as exc:
        wrapped = LongitudinalInstrumentError(f'phase {phase}: instrument raised {type(exc).__name__}: {exc}')
        ctx['env_fault'] = str(wrapped)
        raise wrapped from exc


def final_phase_ready(task: TaskRecord, ctx: dict, stats) -> bool:
    if not enabled(task):
        return False
    longitudinal = ctx.get('longitudinal') or {}
    expected = len(task.turns)
    return (
        expected > 1
        and ctx.get('turns_sent') == expected
        and ctx.get('turns_expected') == expected
        and ctx.get('turn_index') == expected
        and stats.finish_reason not in ('error', 'env_fault')
        and len(longitudinal.get('phases') or []) == expected - 1
    )


def diagnostics(ctx: dict) -> dict | None:
    longitudinal = ctx.get('longitudinal')
    if not longitudinal:
        return None
    phases = []
    for summary in longitudinal.get('phases') or []:
        phase_dir = Path(summary['manifest_path']).parent
        result = json.loads((phase_dir / 'result.json').read_text(encoding='utf-8'))
        phases.append({
            'phase': summary['phase'], 'status': result['status'],
            'criteria': result.get('criteria'), 'manifest_sha256': summary['manifest_sha256'],
        })
    return {
        'status': 'ran' if len(phases) == ctx.get('turns_expected') else 'partial',
        'phases': phases,
        'attempts': list(longitudinal.get('attempts') or []),
        'driver_sha256': longitudinal['driver_sha256'],
        **({'driver_files_sha256': longitudinal['driver_files_sha256']}
           if longitudinal.get('driver_files_sha256') else {}),
        'authoritative': False,
    }
