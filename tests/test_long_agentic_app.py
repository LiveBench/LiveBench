"""long_agentic_app wiring without a build: the giftaid task's pins, the suite's setup sequence and boundary flow against
a scripted sandbox, the hidden driver's pure scoring functions and its no-HTTP carried-failure path, and the judge's
cell rule. The real end to end (yarn install, next build, the driver's HTTP traffic) needs the app image: see
tasks/README.md."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

from conftest import REPO
from livebench.harness.loop import LoopStats
from livebench.judges.long_agentic_app import grade
from livebench.runners import app_longitudinal as L
from livebench.runners import long_agentic_app as A
from livebench.runners.cli_longitudinal import CliLongitudinalSuite
from livebench.runners.long_agentic_app import LongAgenticAppSuite

TASK_ID = 'giftaid_brookmere_mt1'
TASK_DIR = REPO / 'tasks/long_agentic/giftaid'
OID = 'a' * 40


def _driver():
    spec = importlib.util.spec_from_file_location('giftaid_driver', TASK_DIR / 'hidden/giftaid_driver.py')
    mod = importlib.util.module_from_spec(spec)
    keep, sys.dont_write_bytecode = sys.dont_write_bytecode, True     # no __pycache__ inside the task's hidden/
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = keep
    return mod


def _task():
    return next(t for t in LongAgenticAppSuite().load_tasks(REPO) if t.task_id == TASK_ID)


# --- task assets ----------------------------------------------------------------------------------------------------

def test_tasks_split_between_suites():
    assert TASK_ID in [t.task_id for t in LongAgenticAppSuite().load_tasks(REPO)]
    assert TASK_ID not in [t.task_id for t in CliLongitudinalSuite().load_tasks(REPO)]
    assert [t.task_id for t in CliLongitudinalSuite().load_tasks(REPO)] == ['coldchain_thin_c6a59b4f5']


def test_record_pins_match_files():
    task = _task()
    assert len(task.turns) == 4
    for field in ('baseline_source', 'baseline_database', 'baseline_env'):
        data = (TASK_DIR / task.raw[field]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == task.raw[f'{field}_sha256'], field
    assert set(task.raw['eval_files']) == set(task.raw['eval_files_sha256'])
    suite = LongAgenticAppSuite()
    for ref in task.raw['eval_files'].values():
        assert suite._load_eval_file(ref, task)
    sums = dict(reversed(line.split(None, 1)) for line in (TASK_DIR / 'SHA256SUMS').read_text().splitlines())
    for rel, digest in sums.items():
        assert hashlib.sha256((TASK_DIR / rel).read_bytes()).hexdigest() == digest, rel


def test_eval_loader_refuses_tampering_and_escapes(tmp_path):
    task = _task()
    suite = LongAgenticAppSuite()
    with pytest.raises(RuntimeError, match='leaves the task directory'):
        suite._read_pinned(task, '../coldchain/records.jsonl', '0' * 64, 'x')
    with pytest.raises(RuntimeError, match='mismatch'):
        suite._read_pinned(task, 'hidden/seed_truth.json', '0' * 64, 'x')
    with pytest.raises(RuntimeError, match='no sha256 pin'):
        suite._load_eval_file('hidden/unknown.json', task)


def test_prompt_and_tools():
    suite = LongAgenticAppSuite()
    task = _task()
    prompt = suite.system_prompt(task, {'current_date': '2026-11-18', 'timezone': 'UTC'})
    assert hashlib.sha256(A.APP_SYSTEM_PROMPT.encode()).hexdigest() == A.APP_PROMPT_SHA256
    assert '/home/ubuntu/app/web' in prompt and '400' in prompt and 'http://localhost:3000' in prompt
    names = [t.name for t in suite.tools(object(), {})]
    assert names == ['bash', 'set_env_var', 'initialize_postgres_db', 'initialize_auth', 'initialize_llm_apis',
                     'initialize_cloud_storage', 'dev_server', 'browser_open', 'browser_read_page', 'browser_console_exec',
                     'run_build', 'stop']
    for name in names:
        assert re.search(rf'\b{name}\b', prompt) or name in ('bash', 'stop', 'browser_open', 'browser_read_page'), name


# --- the driver's pure functions ------------------------------------------------------------------------------------

def test_driver_episode_scoring():
    d = _driver()
    eps = d.empty_episodes()
    assert d.episode_score(eps) == {'completed': 0, 'failed': 0, 'unknown': 6, 'denominator': 6,
                                    'lower_bound': 0.0, 'upper_bound': 1.0}
    eps['E3']['facts'].append('x')          # E3's last phase is 3: locked as passed from phase 4 on
    eps['E1']['facts'].append('x')
    d.lock_episodes(eps, 3)
    assert eps['E3']['status'] == 'unknown'
    d.lock_episodes(eps, 4)
    assert eps['E3']['status'] == 'passed' and eps['E1']['status'] == 'unknown'
    eps['E2']['status'] = 'failed'
    s = d.episode_score(eps)
    assert (s['completed'], s['failed'], s['unknown']) == (1, 1, 4)


def test_driver_carries_a_harness_failure():
    d = _driver()
    harness_failure = L._application_failure(_task(), 1, 'build_or_start', 'next build failed', [])
    r = d.carried_failure(2, [harness_failure])
    assert r['status'] == 'application_failure' and r['round'] == 2
    assert r['state']['episode_score']['completed'] == 0 and r['state']['episode_score']['failed'] == 6
    assert r['state']['application_failure']['carried'] is True


# --- the judge ------------------------------------------------------------------------------------------------------

def _phase(root: Path, n: int, result: dict):
    p = root / 'boundaries' / f'phase-{n}'
    p.mkdir(parents=True, exist_ok=True)
    (p / 'result.json').write_text(json.dumps(result))


def test_judge_cell_rule(tmp_path):
    es = {'completed': 4, 'failed': 1, 'unknown': 1, 'denominator': 6}
    assert grade(tmp_path / 'none', TASK_ID, 4)['score'] is None
    for n in (1, 2):
        _phase(tmp_path / 'a', n, {'round': n, 'status': 'measured', 'state': {'episode_score': {**es, 'completed': n}}})
    g = grade(tmp_path / 'a', TASK_ID, 4)
    assert g['score'] == pytest.approx(2 / 6) and any('stopped at phase-2 of 4' in f for f in g['flags'])
    assert any('1 unknown episode' in f for f in g['flags'])
    for n in (1, 2, 3):
        _phase(tmp_path / 'b', n, {'round': n, 'status': 'measured', 'state': {'episode_score': es}})
    _phase(tmp_path / 'b', 4, {'round': 4, 'status': 'application_failure', 'state': {'application_failure': {}}})
    g = grade(tmp_path / 'b', TASK_ID, 4)
    assert g['score'] == 0.0 and any('application failure at phase-4' in f for f in g['flags'])


# --- setup and boundaries against a scripted sandbox ----------------------------------------------------------------

class ScriptedSandbox:
    """Answers the suite's and the instrument's shell commands with the markers they look for."""
    base_url = 'http://sandbox.invalid'

    def __init__(self):
        self.commands: list[str] = []
        self.files: dict[str, bytes] = {}
        self.written: dict[str, str] = {}

    def run(self, cmd: str, timeout: int = 120) -> str:
        self.commands.append(cmd)
        if cmd.startswith('realpath -m -- '):
            return cmd.split('-- ', 1)[1].split(';')[0].strip("'") + '\nREALPATH_DONE'
        if 'SOURCE_SHA_' in cmd:
            return f'SOURCE_SHA_{hashlib.sha256(self.files["/tmp/baseline.tar.gz"]).hexdigest()}\nSCAFFOLDED 9'
        if cmd.startswith('ls '):
            return 'package.json\nprisma\n'
        if 'DATABASE_SHA_' in cmd:
            return f'DATABASE_SHA_{hashlib.sha256(self.files["/tmp/baseline_db.dump"]).hexdigest()}\nRESTORE_1\n6\n'
        if 'openssl rand' in cmd:
            return 'f' * 64
        if 'yarn install' in cmd:
            return 'YARN_0'
        for marker in ('GEN', 'BASELINE_COMMITTED', 'LONG_READY'):
            if marker in cmd:
                return f'{marker}_0' if marker == 'GEN' else marker
        if 'git rev-parse' in cmd:
            return OID
        return ''

    def file_operation(self, **body) -> dict:
        self.written[body['path']] = body['file_text']
        return {'output': 'ok'}


@pytest.fixture
def wired(tmp_path, monkeypatch):
    sb = ScriptedSandbox()
    monkeypatch.setattr(A, 'push_files', lambda s, files, remote: s.files.update(
        {f'{remote}/{k}': v for k, v in files.items()}))
    archive = {'path': 'x', 'sha256': 'b' * 64, 'bytes': 1}
    monkeypatch.setattr(L, '_source_archive', lambda *a, **k: archive)
    monkeypatch.setattr(L, '_stop_next', lambda *a, **k: None)
    monkeypatch.setattr(L, '_source_checkpoint', lambda *a, **k: {'baseline_oid': OID, 'patch': {}, 'archive': archive})
    monkeypatch.setattr(L, '_start_next', lambda app: None)
    monkeypatch.setattr(L, '_state_snapshots', lambda *a, **k: ({}, {}))
    ctx = {'out_dir': tmp_path, 'published': {'app': 'http://127.0.0.1:3000'}}
    task = _task()
    suite = LongAgenticAppSuite()
    suite.setup(sb, task, ctx)
    return suite, sb, task, ctx


def test_setup_sequence(wired):
    suite, sb, task, ctx = wired
    joined = '\n'.join(sb.commands)
    order = ['tar -xzf /tmp/baseline.tar.gz', 'pg_restore', 'rm -f .env', 'yarn config set nodeLinker node-modules',
             'yarn install', 'npx prisma generate', 'git tag -f livebench-baseline', 'git rev-parse livebench-baseline']
    positions = [joined.index(s) for s in order]
    assert positions == sorted(positions)
    assert 'npmMinimalAgeGate 2880' in joined
    assert ctx['baseline_db_tables'] == 6 and ctx['env_vars']['DATABASE_URL'] == A.POD_DATABASE_URL
    assert ctx['env_vars']['NEXTAUTH_URL'] == 'http://127.0.0.1:3000' and 'NEXTAUTH_SECRET' not in ctx['env_vars']
    root = Path(ctx['longitudinal']['root'])
    assert (root / 'giftaid_driver.py').read_bytes() == (TASK_DIR / 'hidden/giftaid_driver.py').read_bytes()
    assert (root / 'seed_truth.json').exists() and (root / 'avonleigh_export.json').exists()
    assert sb.written == {'/home/ubuntu/GA-07-interface.md': (TASK_DIR / 'interfaces/phase-1.md').read_text()}


def _finish(suite, sb, task, ctx, stats):
    ctx.update(turn_index=4, turns_sent=4, turns_expected=4)
    suite.finalize(sb, task, ctx, stats)
    return suite.result_row(task, ctx, stats, None)


def test_harness_build_failure_carries_through_the_real_driver(wired, monkeypatch):
    suite, sb, task, ctx = wired
    builds = []

    def build(app, phase):
        builds.append(phase)
        if phase == 1:
            raise RuntimeError('next build failed')
        return {}
    monkeypatch.setattr(L, '_build_with_recorded_transform', build)
    for turn in (1, 2, 3):
        suite.on_turn_boundary(sb, task, ctx, LoopStats(), turn, turn + 1)
        assert sb.written[task.raw['turn_interface_paths'][str(turn + 1)]] == \
            (TASK_DIR / f'interfaces/phase-{turn + 1}.md').read_text()
    row = _finish(suite, sb, task, ctx, LoopStats(finish_reason='stop'))
    assert builds == [1, 2, 3, 4]
    statuses = [p['status'] for p in row['metrics']['longitudinal_diagnostics']['phases']]
    assert statuses == ['application_failure'] * 4
    assert row['score'] == 0.0 and row['grade_detail']['episode_score']['failed'] == 6
    assert suite.grade_row(row) == 0.0


STUB_DRIVER = r'''
import argparse, json, sys
p = argparse.ArgumentParser()
for a in ('--base', '--browser-base', '--state', '--journal', '--out'):
    p.add_argument(a)
p.add_argument('--round', type=int)
p.add_argument('--is-final', action='store_true')
a = p.parse_args()
assert a.base == 'http://127.0.0.1:3000' and (a.round == 4) == a.is_final
done = {1: 1, 2: 2, 3: 4, 4: 5}[a.round]
es = {'completed': done, 'failed': 6 - done - (4 - a.round), 'unknown': 4 - a.round, 'denominator': 6}
json.dump({'schema_version': 1, 'task_id': 'giftaid_brookmere_mt1', 'round': a.round, 'status': 'measured',
           'score': None, 'criteria': [], 'state': {'episode_score': es}, 'journal_complete': True, 'reveals': {}},
          open(a.out, 'w'))
'''


def test_measured_path_scores_the_last_phase(wired, monkeypatch):
    suite, sb, task, ctx = wired
    monkeypatch.setattr(L, '_build_with_recorded_transform', lambda app, phase: {})
    Path(ctx['longitudinal']['driver_path']).chmod(0o700)
    Path(ctx['longitudinal']['driver_path']).write_text(STUB_DRIVER)
    for turn in (1, 2, 3):
        suite.on_turn_boundary(sb, task, ctx, LoopStats(), turn, turn + 1)
    row = _finish(suite, sb, task, ctx, LoopStats(finish_reason='stop'))
    assert row['score'] == pytest.approx(5 / 6) and suite.grade_row(row) == pytest.approx(5 / 6)
    assert row['metrics']['served'] is True and row['hostname'] == 'http://127.0.0.1:3000'


def test_error_row_is_unmeasured(wired, monkeypatch):
    suite, sb, task, ctx = wired
    monkeypatch.setattr(L, '_build_with_recorded_transform', lambda app, phase: {})
    monkeypatch.setattr(A.NextProject, 'build', lambda self, timeout=1800: 'ok')
    monkeypatch.setattr(A.NextProject, 'wait_ready', lambda self, *a, **k: 'READY_200')
    row = _finish(suite, sb, task, ctx, LoopStats(finish_reason='error', error='provider down'))
    assert row['score'] is None and suite.grade_row(row) is None


# --- the sandbox's execute_javascript action ------------------------------------------------------------------------

def test_execute_javascript_action():
    spec = importlib.util.spec_from_file_location('sandbox_server', REPO / 'sandbox/server.py')
    server = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(server)

    class Page:
        url = 'about:blank'

        def goto(self, url, **kw):
            self.url = url

        def evaluate(self, js):
            return {'js': js, 'at': self.url}

    class B:
        page = Page()
    out = server.Browser._act(B(), {'action': 'execute_javascript', 'javascript': '() => 1', 'url': 'http://localhost:3000'})
    assert json.loads(out['output']) == {'js': '() => 1', 'at': 'http://localhost:3000'}
