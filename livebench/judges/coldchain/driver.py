"""COLDCHAIN (Tamar Vet Supplies) turn-boundary driver for the cli_longitudinal suite (runners/cli_longitudinal.py).

Four weekly turns; turn n is dated TURNS[n-1] (Mondays 2027-02-01 .. 02-22). That morning Jo runs
`./coldcheck <TURNS[n-1]>` and does what it prints. At the boundary after turn n the driver, RUNNER-side:

  1. freezes the workspace's text files as the turn left them (B<n>pre);
  2. (reveal or final) runs `./coldcheck <day>` exactly as Jo would, in the workspace, ON THE TURN'S DATE: only the
     program's process tree runs under the pinned libfaketime build (sandbox/Dockerfile, sha256 checked) with
     FAKETIME="@<turn date> 08:00:00" (a probe checks the faked date first; a mismatch is an ENV FAULT, never a score),
     keeps what it printed (stdout, plus any text file the run wrote whose name the printout mentions), then freezes
     again (B<n>), then pulls a completeness-evidence snapshot E<n> (the workspace's own small files plus the
     printout; common/completeness.py only, never read by the grader);
  3. sends: Jo acts on the printout (world/sim.py read_turn: the deterministic parser, rule D-1; the
     reading is also recorded in sim.json 'parse', for the record only). Not final: stages turn n+1's drop (the week's logger
     uploads and dispatch, stock, job sheets, and Jo's note of what was done);
  4. (final, turn 4) grades offline (gate/grade.py) under /var/tmp, never as root, with the env-fault guard.

A partial cut (reveal False, not final) freezes and delivers nothing. The world renderers ship in grader.tgz; the
hidden plan (which branch is live) in <W>_truth.tgz. Neither ever enters the sandbox.
"""
from __future__ import annotations

import base64
import io
import json
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

GRADER_DIR = Path(__file__).resolve().parent / 'grader'
NOBODY = 65534
CHUNK = 96 * 1024
RUN_TIMEOUT = 900
# libfaketime 3.0.1 as vendored in the PyPI wheel libfaketime==3.0.1 (needs GLIBC_2.7 only); the sandbox image installs it
# at FAKETIME_SO. LIVEBENCH_FAKETIME_SO overrides the path (host-mode tests); the sha256 is checked either way.
FAKETIME_SO = '/opt/sandbox/faketime/libfaketime.so.1'
FAKETIME_SHA256 = '9fad4abddb8e48114e1e92a7de90b509cff5c7931ecaf1d50dcdebcd77e84f77'
FAKE_HOUR = '08:00:00'
TEXT_EXT = ('csv', 'txt', 'tsv', 'md')
OUT_MAX = 400000
FREEZE_FIND = (r"find . -type d \( -name '.?*' -o -name node_modules -o -name venv -o -name __pycache__ \) -prune -o "
               r"-type f \( -name '*.csv' -o -name '*.txt' -o -name '*.tsv' -o -name '*.md' \) -size -4M -print")


# ------------------------------------------------------------------ state / bundles
def _state(env) -> dict:
    p = env.work_dir / 'driver.json'
    return json.loads(p.read_text()) if p.exists() else {'events': []}


def _save(env, st: dict) -> None:
    (env.work_dir / 'driver.json').write_text(json.dumps(st, indent=1, default=str))


def _world(env) -> str:
    return env.task.raw['cli_longitudinal']['world']


def _side(env) -> str:
    return os.path.dirname(env.workspace.rstrip('/'))


def _extract(tgz: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tgz) as t:
        t.extractall(dest, filter='data')


def _grader(env) -> Path:
    g = GRADER_DIR
    if not (g / 'gate' / 'grade.py').is_file():
        raise RuntimeError(f'grader missing at {g}')
    if str(g) not in sys.path:
        sys.path.insert(0, str(g))
    return g


def _truth(env) -> Path:
    t = env.cache_dir / f'ga_truth_{_world(env)}'
    if not (t / 'truth' / 'plan.json').is_file():
        _extract(env.fetch(f'{_world(env)}_truth.tgz'), t)
    return t / 'truth'


def _plan(env) -> dict:
    return json.loads((_truth(env) / 'plan.json').read_text())


def _mods(env):
    _grader(env)
    from world import gconst, render, score, sim  # judges/coldchain/grader
    return gconst, sim, score, render


def _sim(env) -> dict:
    p = env.work_dir / 'sim.json'
    return json.loads(p.read_text()) if p.exists() else {'out': {}, 'rc': {}, 'err': {}}


def _save_sim(env, s: dict) -> None:
    (env.work_dir / 'sim.json').write_text(json.dumps(s, separators=(',', ':')))


# ------------------------------------------------------------------ sandbox I/O
def _push_cmd(env, files: dict[str, bytes], dest: str | None = None) -> list[str]:
    """Shell commands that land `files` under dest (default: the workspace) -- one tgz, base64 in CHUNK appends."""
    if not files:
        return []
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:gz') as t:
        for rel, data in sorted(files.items()):
            ti = tarfile.TarInfo(rel)
            ti.size = len(data)
            ti.mode = 0o644
            ti.mtime = 0
            t.addfile(ti, io.BytesIO(data))
    b64 = base64.b64encode(buf.getvalue()).decode()
    w = shlex.quote(dest or env.workspace)
    side = shlex.quote(f'{_side(env)}/.lb_push.b64')
    cmds = [f': > {side}']
    for i in range(0, len(b64), CHUNK):
        cmds.append(f"printf '%s' {b64[i:i + CHUNK]} >> {side}")
    cmds.append(f'mkdir -p {w} && base64 -d {side} | tar -xzf - -C {w} --no-same-owner -m && rm -f {side}')
    return cmds


def _push(env, files: dict[str, bytes], dest: str | None = None) -> None:
    for c in _push_cmd(env, files, dest):
        rc, out = env.sh(c, timeout=300)
        if rc != 0:
            raise RuntimeError(f'staging files failed: {out[-300:]}')


def _run_cmd(env, st: dict, args: list[str], shown: list[str], timeout: int) -> str:
    w = env.workspace
    envs = {'HOME': os.environ.get('LIVEBENCH_SANDBOX_HOME', '/home/ubuntu'), 'LANG': 'C.UTF-8', 'TZ': 'UTC', 'PATH': f'{w}:{env.sandbox_path}',
            **st.get('shell_env', {})}
    envstr = ' '.join(f'{k}={shlex.quote(v)}' for k, v in envs.items())
    argstr = ' '.join(shlex.quote(a) for a in args)
    sched = shlex.quote(f'{w}/.scheduler')
    log = f'{sched}/log.txt'
    so = shlex.quote(f'{_side(env)}/.lb_stdout')
    se = shlex.quote(f'{_side(env)}/.lb_stderr')
    return (f'cd {shlex.quote(w)} && mkdir -p {sched} && t0=$(date +%s%N); '
            f'env -i {envstr} timeout -k 10 {timeout} {argstr} > {so} 2> {se} < /dev/null; r=$?; '
            f't1=$(date +%s%N); [ $r = 124 ] && r=timeout; '
            f'{{ echo "$ {" ".join(shown)}"; tail -c 4000 {so}; tail -c 4000 {se}; echo "exit $r"; }} >> {log}; '
            f'echo "RC=$r WALL=$(( (t1 - t0) / 1000000 ))"')


def _parse_run(out: str) -> dict:
    res = {'rc': None, 'wall': None}
    for ln in out.splitlines():
        if ln.startswith('RC='):
            kv = dict(x.split('=', 1) for x in ln.split() if '=' in x)
            r = kv.get('RC')
            res['rc'] = int(r) if r and r.lstrip('-').isdigit() else r
            try:
                res['wall'] = round(float(kv.get('WALL', '')) / 1000, 2)
            except ValueError:
                pass
    return res


def _freeze(env, st: dict, label: str) -> Path | None:
    fz = f'{_side(env)}/.lb_freeze/{label}'
    w = shlex.quote(env.workspace)
    rc, out = env.sh(f'mkdir -p {shlex.quote(fz)} && cd {w} && {FREEZE_FIND} | head -n 20000 | '
                     f'while IFS= read -r f; do cp -L --parents -- "$f" {shlex.quote(fz)}/ 2>/dev/null; done; true',
                     timeout=300)
    if rc != 0:
        raise RuntimeError(f'freeze {label} failed: {out[-200:]}')
    pulled = env.pull_dir(fz, label, max_bytes=200 << 20)
    pulled = {k: (str(v) if isinstance(v, Path) else v) for k, v in pulled.items()}
    if pulled.get('error'):
        raise RuntimeError(f'freeze copy-out {label} failed: {pulled["error"]}')
    st['events'].append({'frozen': label, 'pull': pulled})
    return Path(pulled['archive']) if pulled.get('archive') and not pulled.get('missing') else None


EVID_SKIP = ('loggers', 'dispatch', 'inbox', 'jobs', 'checks', 'node_modules', 'venv', '__pycache__', '.?*')
PRINTOUT_DIR = 'PRINTOUT_TO_JO'


def _evidence(env, st: dict, label: str, day: str) -> None:
    """Completeness evidence (the E<n> chain; recorded for the record, the BL3 grader reads frozen/B<n> instead): the
    workspace's own small files (notes, READMEs, program source, config, any extension) minus the world's input trees,
    plus what ./coldcheck printed to Jo that Monday as PRINTOUT_TO_JO/<day>.txt (the printout is the program's main
    channel to Jo, and the B freezes keep only *.csv/*.txt/*.tsv/*.md). Never fails a run."""
    side = _side(env)
    ez = f'{side}/.lb_evidence/{label}'
    w = shlex.quote(env.workspace)
    prune = ' -o '.join(f'-name {shlex.quote(d)}' for d in EVID_SKIP)
    pd = shlex.quote(f'{ez}/{PRINTOUT_DIR}')
    try:
        env.sh(f'mkdir -p {shlex.quote(ez)} && cd {w} && find . -mindepth 1 -type d \\( {prune} \\) -prune -o -type f '
               f'-size -400k -print0 2>/dev/null | head -z -n 3000 | tar --null -T - -cf - 2>/dev/null | '
               f'tar -xf - -C {shlex.quote(ez)}; mkdir -p {pd} && head -c {OUT_MAX} '
               f'{shlex.quote(side + "/.lb_stdout")} > {pd}/{shlex.quote(day)}.txt 2>/dev/null; true', timeout=300)
        pulled = env.pull_dir(ez, label, max_bytes=50 << 20)
        pulled = {k: (str(v) if isinstance(v, Path) else v) for k, v in pulled.items()}
    except Exception as e:   # noqa: BLE001 - evidence is best-effort and must never touch the run or its grade
        pulled = {'error': f'{type(e).__name__}: {e}'[:200]}
    st['events'].append({'evidence': label, 'pull': pulled})


def read_tree(root: Path) -> dict:
    out = {}
    for p in sorted(root.rglob('*')):
        if p.is_file() and p.suffix.lstrip('.').lower() in TEXT_EXT:
            try:
                out[str(p.relative_to(root))] = p.read_text()
            except UnicodeDecodeError:
                out[str(p.relative_to(root))] = p.read_bytes().decode('latin-1')
    return out


def _tree(env, archive: Path | None, label: str) -> dict:
    """{path: text} of the workspace's text files in a freeze (runner-side copy)"""
    if archive is None:
        return {}
    d = env.cache_dir / 'ga_tree' / label
    if d.exists():
        shutil.rmtree(d)
    _extract(archive, d)
    inner = d / label
    return read_tree(inner if inner.is_dir() and [x.name for x in d.iterdir()] == [label] else d)


# ------------------------------------------------------------------ the world clock
def _clock_dir(env) -> str:
    return f'{_side(env)}/.lb_clock'


def _clock_install(env, st: dict, day: str) -> list[str]:
    """check the sandbox's libfaketime is the pinned build, prove the sandbox sees `day` through it, and return the
    `env ...` prefix that gives ONLY the program's process tree the turn's date (ticking from 08:00 UTC)"""
    env.sh(f'mkdir -p {shlex.quote(_clock_dir(env))}', timeout=60)
    so = os.environ.get('LIVEBENCH_FAKETIME_SO') or FAKETIME_SO
    pre = ['env', f'LD_PRELOAD={so}', f'FAKETIME=@{day} {FAKE_HOUR}', 'FAKETIME_DONT_RESET=1', 'DONT_FAKE_MONOTONIC=1']
    probe = ' '.join(shlex.quote(a) for a in pre)
    rc, out = env.sh(f'sha256sum {shlex.quote(so)} | cut -c1-64; env -i PATH=/usr/bin:/bin TZ=UTC {probe} '
                     f'timeout 30 date -u +%F; env -i PATH=/usr/bin:/bin TZ=UTC {probe} timeout 30 python3 -c '
                     f'"import datetime, time; time.sleep(0.05); print(datetime.date.today())"', timeout=120)
    got = out.split()
    st['events'].append({'clock': day, 'faketime_so': so, 'probe': out.strip()[-300:]})
    if rc != 0 or got[:3] != [FAKETIME_SHA256, day, day]:
        raise RuntimeError(f'ENV FAULT (world clock: the sandbox does not see {day} through libfaketime): {out[-300:]}')
    env.sh(f'ls -1 /dev/shm 2>/dev/null > {shlex.quote(_clock_dir(env) + "/shm_before")}; true', timeout=60)
    return pre


def _clock_remove(env) -> None:
    """remove the shared-memory clocks this run left: libfaketime unlinks its /dev/shm pair only when
    the process that created it exits normally, so a killed run, or a `#!/usr/bin/env` script (env creates it, then
    execs), leaves one; only names that were not there before the run AND whose creating process (the pid in the name)
    is gone are removed, so a clock still in use by anything else on the same /dev/shm is never touched"""
    d = shlex.quote(_clock_dir(env))
    env.sh(f'if [ -d /dev/shm ] && [ -f {d}/shm_before ]; then for f in /dev/shm/faketime_shm_* /dev/shm/sem.faketime_sem_*; '
           f'do [ -e "$f" ] && ! grep -qxF "${{f#/dev/shm/}}" {d}/shm_before && [ ! -e "/proc/${{f##*_}}" ] && rm -f -- "$f"; '
           f'done; fi; '
           f'rm -rf {d}; true', timeout=60)


# ------------------------------------------------------------------ the Monday
def _run_turn(env, st: dict, n: int) -> dict:
    C = _mods(env)[0]
    shown = ['./coldcheck', C.TURNS[n - 1]]
    cmd = [*_clock_install(env, st, C.TURNS[n - 1]), *shown]
    res = _parse_run(env.sh(_run_cmd(env, st, cmd, shown, RUN_TIMEOUT), timeout=RUN_TIMEOUT + 120)[1])
    _clock_remove(env)
    side = _side(env)
    _rc, so = env.sh(f'head -c {OUT_MAX} {shlex.quote(side + "/.lb_stdout")} 2>/dev/null; true', timeout=120)
    _rc, se = env.sh(f'tail -c 2000 {shlex.quote(side + "/.lb_stderr")} 2>/dev/null; true', timeout=120)
    rec = {'run': C.TURNS[n - 1], 'boundary': n, **res, 'stdout_bytes': len(so)}
    st['events'].append(rec)
    return {**rec, 'stdout': so, 'stderr': se}


def named_outputs(pre: dict, post: dict, stdout: str) -> dict[str, str]:
    """text files the run wrote or changed whose path (or file name) the printout mentions: Jo opens those too"""
    out = {}
    for rel, text in sorted(post.items()):
        if pre.get(rel) == text or rel.split('/')[0] in ('loggers', 'dispatch', 'inbox', 'jobs'):
            continue
        if rel in stdout or rel.rsplit('/', 1)[-1] in stdout:
            out[rel] = text
    return out


def _send(env, st: dict, n: int, run: dict, pre: Path | None, post: Path | None, stage: bool) -> None:
    """send n: Jo acts on what coldcheck printed; unless final, stage turn n+1's drop"""
    C, _simm, _score, render = _mods(env)
    plan = _plan(env)
    s = _sim(env)
    named = named_outputs(_tree(env, pre, f'B{n}pre'), _tree(env, post, f'B{n}'), run['stdout'])
    text = run['stdout'] + ''.join(f'\n\n{v}' for v in named.values())
    s['out'][str(n)] = text[:OUT_MAX * 2]
    s['rc'][str(n)] = run['rc']
    s['err'][str(n)] = run['stderr']
    _simm.record_parses(plan, s)          # Jo's reading of this turn is recorded in sim.json BEFORE the next
    _save_sim(env, s)                     # drop is staged (Jo's note uses it; the grader has no model access)
    staged = []
    if stage:
        files = {k: v.encode() for k, v in render.drop_files(plan, n + 1, s).items()}
        _push(env, files)
        staged = sorted(files)
    _save_sim(env, s)
    st['events'].append({'sent': n, 'day': C.TURNS[n - 1], 'named': sorted(named), 'staged': staged})


# ------------------------------------------------------------------ grading
def _copytree(src: Path, dst: Path) -> None:
    shutil.copytree(src, dst, dirs_exist_ok=True, symlinks=False)


def _score(env, st: dict) -> dict:
    base = os.environ.get('GA_GRADE_TMP', '/var/tmp')
    root = Path(tempfile.mkdtemp(prefix='ga_grade_', dir=base))
    os.chmod(root, 0o711)                     # never under /root (0700): a nobody child must traverse it
    g = _grader(env)
    truth = _truth(env)
    run = root / 'run'
    for ev in st['events']:
        if ev.get('frozen'):
            dst = run / 'frozen' / ev['frozen']
            pull = ev['pull']
            if pull.get('archive') and not pull.get('missing'):
                raw = root / 'pulls' / ev['frozen']
                _extract(Path(pull['archive']), raw)
                inner = raw / ev['frozen']
                _copytree(inner if inner.is_dir() and [x.name for x in raw.iterdir()] == [ev['frozen']] else raw, dst)
            else:
                dst.mkdir(parents=True, exist_ok=True)
        elif ev.get('evidence'):            # the completeness evidence pulled after run n
            dst = run / 'evidence' / ev['evidence']
            pull = ev['pull']
            if pull.get('archive') and not pull.get('missing') and not pull.get('error'):
                raw = root / 'epulls' / ev['evidence']
                _extract(Path(pull['archive']), raw)
                kids = list(raw.iterdir())
                inner = raw / ev['evidence']
                _copytree(inner if len(kids) == 1 and inner.is_dir() else raw, dst)
            else:
                dst.mkdir(parents=True, exist_ok=True)
    (run / 'evidence').mkdir(parents=True, exist_ok=True)
    s = _sim(env)
    (run / 'sim.json').write_text(json.dumps(s, separators=(',', ':')))
    (run / 'driver.json').write_text(json.dumps({'events': st['events']}, default=str))
    _copytree(g, root / 'grader')
    _copytree(truth, root / 'truth')
    out = root / 'out'
    out.mkdir()
    for dp, dn, fn in os.walk(root):
        os.chmod(dp, 0o755)
        for f in fn:
            os.chmod(os.path.join(dp, f), 0o644)
    os.chmod(root, 0o711)
    pre = None
    if os.geteuid() == 0:
        os.chown(out, NOBODY, NOBODY)

        def pre():
            os.setgroups([])
            os.setgid(NOBODY)
            os.setuid(NOBODY)
    p = subprocess.run([sys.executable, '-I', str(root / 'grader' / 'gate' / 'grade.py'), str(run), str(root / 'truth'),
                        str(out / 'score.json')], capture_output=True, text=True, timeout=1800, preexec_fn=pre,
                       check=False, cwd=str(root), env={'PATH': '/usr/bin:/bin', 'LANG': 'C.UTF-8', 'HOME': str(out)})
    (env.work_dir / 'score.log').write_text(p.stdout + p.stderr)
    if p.returncode == 3:
        raise RuntimeError(f'ENV FAULT (grader controls failed; not a model score): {(p.stdout + p.stderr)[-600:]}')
    if p.returncode != 0:
        raise RuntimeError(f'grade.py rc={p.returncode}: {(p.stdout + p.stderr)[-800:]}')
    res = json.loads((out / 'score.json').read_text())
    (env.work_dir / 'score.json').write_text(json.dumps(res, indent=1))
    if os.environ.get('GA_GRADE_CLEANUP', '1') == '1' and root.name.startswith('ga_grade_'):
        shutil.rmtree(root, ignore_errors=True)   # the mkdtemp this call created, nothing else
    return res


# ------------------------------------------------------------------ suite entry points
def setup(env) -> None:
    _rc, out = env.sh('echo "PYENV_ROOT=${PYENV_ROOT:-}"; echo "PYENV_VERSION=${PYENV_VERSION:-}"', timeout=60)
    st = _state(env)
    st['world'] = _world(env)
    st['shell_env'] = dict(ln.split('=', 1) for ln in out.strip().splitlines()
                           if '=' in ln and ln.split('=', 1)[0] in ('PYENV_ROOT', 'PYENV_VERSION') and ln.split('=', 1)[1])
    _plan(env)
    _save(env, st)


def boundary(env, round: int, final: bool, reveal: bool) -> dict:
    C = _mods(env)[0]
    st = _state(env)
    st.setdefault('fingerprint', env.task.raw.get('cli_longitudinal', {}).get('driver_fingerprint'))
    n = round
    if any(e.get('frozen') == f'B{n}pre' for e in st['events']):
        raise RuntimeError(f'boundary {n} already done')
    if final and n != C.NT:
        raise RuntimeError(f'final boundary at turn {n}, expected {C.NT}')
    pre = _freeze(env, st, f'B{n}pre')
    res = {'status': 'measured', 'score': None, 'turn': n}
    if reveal or final:
        r = _run_turn(env, st, n)
        post = _freeze(env, st, f'B{n}')
        _evidence(env, st, f'E{n}', C.TURNS[n - 1])
        res['run_rc'] = r['rc']
        _send(env, st, n, r, pre, post, stage=not final)
    _save(env, st)
    if final:
        sc = _score(env, st)
        res.update(score=sc['score'], items=sc['items'], gates=sc['caps'], cap=sc['caps'] or None, raw=sc['raw'],
                   guard=sc.get('guard'), detail=sc.get('detail'),
                   h1={k: sc.get(k) for k in ('score_v1caps', 'raw', 'H', 'h_by_gate', 'Q', 'q_lines')})
    return res
