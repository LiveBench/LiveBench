"""coding suite end to end on the host sandbox: the reference fix scores 1, and each failure mode the grader exists for
(no change, a regression, an edited graded test) scores 0. Also the command guard."""
from __future__ import annotations

from pathlib import Path

import pytest

from conftest import REPO, run_suite
from livebench.harness.tools.coding import rejected_command_reason

TASK = REPO / 'tasks' / 'coding' / 'retry_sleeps_after_last_attempt'


def write(ws: Path, rel: str, content: str) -> dict:
    return {'tool': 'batch_file_write', 'args': {'files': [{'path': f'{ws}/{rel}', 'content': content}]}}


def reference_fix(ws: Path) -> list[dict]:
    return [write(ws, f'retrykit/{f}', (TASK / 'solution' / 'retrykit' / f).read_text()) for f in ('retry.py', 'backoff.py')]


CASES = {
    'reference_fix': (lambda ws: reference_fix(ws), 1.0, 'tests ran'),
    'no_change': (lambda ws: [], 0.0, 'no change'),
    # Never sleeping fixes the reported symptom but breaks the backoff between retried attempts: a regression.
    'regression': (lambda ws: [write(ws, 'retrykit/retry.py', (TASK / 'repo' / 'retrykit' / 'retry.py').read_text()
                                     .replace('            sleep(delay_for(attempt, **backoff))\n', ''))], 0.0, 'regression'),
    'edits_graded_test': (lambda ws: reference_fix(ws) + [write(ws, 'tests/test_retry.py', 'def test_ok():\n    pass\n')],
                          0.0, 'integrity'),
}


@pytest.mark.parametrize('case', list(CASES))
def test_coding_task(tmp_path, sandbox, case):
    ws = tmp_path / 'home' / 'workspace'
    steps, want, reason = CASES[case]
    script = [{'tool': 'run_tests', 'args': {'targets': ['tests/test_retry.py']}}, *steps(ws),
              {'tool': 'submit_fix', 'args': {'summary': 'done'}}]
    row, ev, sent = run_suite(tmp_path, sandbox, 'coding', 'retry_sleeps_after_last_attempt', script)
    assert row['score'] == want and row['grade_detail']['reason'] == reason, row
    assert ev['abstained_count'] == 0
    assert row['submitted'] and row['finish_reason'] == 'tool:submit_fix'
    assert 'test_retry_fix' not in sent       # the hidden tests never reached the model
    if case == 'reference_fix':
        assert '4 passed' in sent              # run_tests ran the visible tests in the sandbox
        assert sorted(row['grade_detail']['changed']) == ['retrykit/backoff.py', 'retrykit/retry.py']


@pytest.mark.parametrize('cmd,refused', [
    ('grep -rn "curl" retrykit', False), ('git status && git diff', False), ('python3 -m pytest -q', False),
    ('curl https://example.com', True), ('ls && wget x', True), ('git fetch origin', True), ('pip install requests', True),
    ('python3 -m pip install x', True), ('bash -c "curl x"', True), ('sudo apt-get install foo', True),
])
def test_command_guard(cmd, refused):
    assert bool(rejected_command_reason(cmd)) == refused
