"""browser: the c28 fixture's pins, the scored judge on c28 bundles, and the suite's setup -> evidence -> grade flow.

The fixture app needs a ~1 GB `yarn install` and a `next build`, so the flow test drives the real suite code against a
scripted sandbox that answers each step the way the app image does. The judge (livebench/judges/browser.py) is the scored one
and runs for real."""
from __future__ import annotations

import base64
import hashlib
import json
import re
import shlex
import tarfile
from unittest.mock import Mock

import pytest

from conftest import REPO
from scripts.scrub_check import PATTERN
from livebench.harness.llm.litellm_model import AssistantTurn, ToolCall
from livebench.harness.loop import AgentLoop, LoopStats
from livebench.judges.browser import grade_bundle
from livebench.runners.browser import FIXTURE_DATABASE_URL, BrowserSuite, app_dir_for

TASK = REPO / 'tasks/browser/c28_atlas_workload_rollup'
REC = json.loads((TASK / 'records.jsonl').read_text().splitlines()[0])
EXPECTED = REC['eval']['expected_answer']


def test_fixture_pin_and_scrub():
    fx = REC['fixture']
    data = (TASK / fx['archive']).read_bytes()
    assert hashlib.sha256(data).hexdigest() == fx['sha256']
    with tarfile.open(TASK / fx['archive']) as t:
        names = t.getnames()
        assert 'web/yarn.lock' in names and 'web/scripts/bench_seed.mjs' in names
        assert not [n for n in names if n.endswith('.env') or 'node_modules' in n or n.endswith('.tsbuildinfo')]
        text = b'\n'.join(t.extractfile(m).read() for m in t.getmembers() if m.isfile()).decode('utf-8', 'replace')
    # Nothing from the hosting platform the app was built on: the repo's own denylist over the fixture's files, less the
    # app's own /board/<id> route, which the denylist's path pattern also matches.
    hits = sorted({m.group(0) for m in PATTERN.finditer(text)} - {'board/'})
    assert not hits, hits


def bundle(answer, *, manifest=True, reset=True, actions=12, get_rows=40):
    return {
        'task_id': REC['task_id'], 'request': REC['request'], 'eval': REC['eval'],
        'manifest': REC['seed_manifest'] if manifest else None,
        'browser_answer': {'answer': answer} if answer is not None else None,
        'browser_run_marker': {'request_log_reset': reset, 'fixture_git_sha': None},
        'browser_evidence': {'rows': get_rows, 'get_rows': get_rows, 'non_get_rows': 0, 'paths': {}, 'oracle': {}},
        'browser_fixture_health': {'watched': True, 'heals': [], 'unreachable': None},
        'debug_info_metrics': {'num_browser_actions': actions, 'num_browser_opens': 3, 'num_page_reads': 3},
        'provenance': {'expected_fixture_git_sha': REC['fixture']['baseline_git_sha'], 'fixture_git_sha': None},
    }


@pytest.mark.parametrize('answer,score', [
    (EXPECTED, 100),
    ('Avery Chen - 39 / Alex Drummond, Jamie Santos, Sam Whitaker - 15 / 17.', 100),
    # A partial sweep finds only two of the three members tied on 15.
    ('Avery Chen - 39 / Alex Drummond, Jamie Santos - 15 / 17', 0),
    # The single-board leader instead of the cross-board one.
    ('Casey Kim - 41 / Alex Drummond, Jamie Santos, Sam Whitaker - 15 / 17', 0),
    # Done columns counted in the due-date total.
    ('Avery Chen - 39 / Alex Drummond, Jamie Santos, Sam Whitaker - 15 / 23', 0),
    (None, 0),
])
def test_grading(answer, score):
    r = grade_bundle(bundle(answer))
    assert r.get('score') == score, r


def test_bare_text_nudge_distinguishes_reporting_from_changes_only():
    suite, ctx = BrowserSuite(), {}
    model = Mock()
    model.chat.side_effect = [
        AssistantTurn(EXPECTED, [], None, {'role': 'assistant', 'content': EXPECTED}),
        AssistantTurn('', [ToolCall('1', 'submit_answer', {'answer': EXPECTED})], None, {'role': 'assistant'}),
    ]
    loop = AgentLoop(model, suite.tools(None, ctx), 'sys', suite.iteration_limit,
                     bare_text_reprompts=suite.bare_text_reprompts, bare_text_nudge=suite.bare_text_nudge)
    stats = loop.run(REC['request'])
    nudge = model.chat.call_args.args[0][-1]['content']
    assert 'submit_answer' in nudge and 'stop only' in nudge
    assert stats.finish_reason == 'tool:submit_answer' and ctx['answer'] == EXPECTED


def test_grading_abstains_without_a_signal():
    assert 'abstain' in grade_bundle(bundle(EXPECTED, manifest=False))
    # Neither a zeroed request log nor the loop's tool counters: nothing proves the run browsed.
    b = bundle(EXPECTED, reset=False)
    b['debug_info_metrics'] = {}
    assert 'no proof the run browsed' in grade_bundle(b)['abstain']
    b = bundle(EXPECTED)
    b['browser_fixture_health']['unreachable'] = 'ConnectionError'
    assert 'abstain' in grade_bundle(b)


class ScriptedSandbox:
    """Answers each command the way the app image does; records what the suite ran."""

    def __init__(self, evidence: dict):
        self.cmds, self.posts, self.scripts, self.evidence = [], [], [], evidence

    def run(self, cmd: str, timeout: int = 120) -> str:
        self.cmds.append(cmd)
        if m := re.search(r'echo (\w+)_\$rc', cmd):
            return f'ok\n{m.group(1)}_0'
        if 'EXTRACTED' in cmd:
            return 'EXTRACTED 18'
        if cmd.startswith('ls '):
            return 'app\npackage.json\nprisma\nscripts\nyarn.lock'
        if 'http_code' in cmd:
            return 'READY_200'
        if '| node' in cmd:
            script = base64.b64decode(re.search(r'echo (\S+) \| base64 -d \| node', cmd).group(1)).decode()
            self.scripts.append(script)
            if 'BENCH_LOG_RESET' in script:
                return 'BENCH_LOG_RESET ok'
            return 'BENCH_EVIDENCE_JSON ' + json.dumps(self.evidence)
        return ''

    def post(self, path: str, payload: dict) -> dict:
        self.posts.append((path, payload))
        return {}


def test_suite_flow(tmp_path):
    suite = BrowserSuite()
    task = next(t for t in suite.load_tasks(REPO) if t.task_id == REC['task_id'])
    sb = ScriptedSandbox({'rows': 31, 'get_rows': 31, 'non_get_rows': 0, 'paths': {'GET /api/boards': 4}, 'oracle': {}})
    ctx = {'current_date': '2026-11-18', 'timezone': 'UTC', 'model_name': 'scripted', 'out_dir': str(tmp_path)}
    suite.setup(sb, task, ctx)
    joined = '\n'.join(sb.cmds)
    app = app_dir_for(task)
    assert f'-C {app}' in joined and f'DATABASE_URL={shlex.quote(FIXTURE_DATABASE_URL)}' in joined
    order = [next(i for i, c in enumerate(sb.cmds) if s in c) for s in
             ('yarn install', 'prisma generate', 'prisma db push', 'bench_manifest.json && echo wrote',
              'node scripts/bench_seed.mjs bench_manifest.json', 'next build', 'next start')]
    assert order == sorted(order), order
    assert ctx['run_marker']['request_log_reset'] is True and ctx['manifest'] == {'seed_version': 1}
    assert sb.posts[-1][1]['url'] == 'http://localhost:3000'
    assert 'Current date: 2026-11-18' in suite.system_prompt(task, ctx)

    ctx.update(answer=EXPECTED, answer_submitted=True, num_browser_actions=20, num_page_reads=4)
    stats = LoopStats(iterations=25, finish_reason='answer')
    suite.finalize(sb, task, ctx, stats)
    assert ctx['score'] == 1.0, ctx['grade_detail']
    row = suite.result_row(task, ctx, stats, None)
    assert row['score'] == 1.0 and row['browser_evidence']['get_rows'] == 31 and row['env_fault'] is None

    # A failed evidence read abstains the row instead of scoring it 0.
    sb.evidence = None
    sb.run = lambda cmd, timeout=120: 'BENCH_EVIDENCE_ERR boom' if '| node' in cmd else ''
    suite.finalize(sb, task, ctx, stats)
    assert ctx['score'] is None and 'abstain' in ctx['grade_detail'] and ctx['env_fault']


def test_tampered_fixture_is_refused(tmp_path):
    suite = BrowserSuite()
    task = next(t for t in suite.load_tasks(REPO) if t.task_id == REC['task_id'])
    task.raw = {**task.raw, 'fixture': {**task.raw['fixture'], 'sha256': '0' * 64}}
    with pytest.raises(RuntimeError, match='sha256'):
        suite.setup(ScriptedSandbox({}), task, {'current_date': 'x', 'timezone': 'UTC'})
