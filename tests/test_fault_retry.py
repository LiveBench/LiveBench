"""Fault retries and how the judge counts them, as on the LiveBench board: a task whose row ended in `error` or
`env_fault` is rerun on a fresh sandbox (the earlier attempt's files kept), the first attempt that did not fault
counts, and a task still unmeasured after the retries scores 0 and is listed."""
from __future__ import annotations

import json
import threading
from types import SimpleNamespace

from livebench.harness import judge as J
from livebench.harness import run as R
from livebench.runners.base import Suite, TaskRecord


class _Suite(Suite):
    task_type = 'stub'


def _stub_run_task(outcomes: dict[str, list[str]]):
    """run_task stand-in: each call writes the task dir and a row whose finish_reason is the next scripted outcome."""
    def run_task(cfg, suite, task, backend, lock, resume=None, attempt=1):
        reason = outcomes[task.task_id][attempt - 1]
        (cfg.out_dir / task.task_id).mkdir(parents=True, exist_ok=True)
        (cfg.out_dir / task.task_id / 'transcript.jsonl').write_text(f'attempt {attempt}\n')
        row = {'task_id': task.task_id, 'finish_reason': reason, 'attempt': attempt,
               'score': 1.0 if reason == 'tool:stop' else None}
        with lock, (cfg.out_dir / 'results.jsonl').open('a') as f:
            f.write(json.dumps(row) + '\n')
        return row
    return run_task


def test_faulted_task_is_retried_and_unmeasured_scores_zero(tmp_path, monkeypatch):
    # task -> finish_reason per attempt
    outcomes = {'recovers': ['env_fault', 'tool:stop'], 'clean': ['tool:stop'], 'faults_twice': ['error', 'error'],
                'abstains': ['tool:stop_no_score']}
    monkeypatch.setattr(R, 'run_task', _stub_run_task(outcomes))
    cfg = SimpleNamespace(out_dir=tmp_path, concurrency=2)
    tasks = [TaskRecord(task_id=t, task_type='stub', request='') for t in outcomes]
    lock = threading.Lock()
    rows = [R.run_task(cfg, None, t, None, lock) for t in tasks]

    rows, n_suspended = R.retry_faulted(cfg, None, tasks, rows, None, lock, retries=1)

    assert n_suspended == 0
    assert {r['task_id']: (r['attempt'], r['finish_reason']) for r in rows} == {
        'recovers': (2, 'tool:stop'), 'clean': (1, 'tool:stop'), 'faults_twice': (2, 'error'),
        'abstains': (1, 'tool:stop_no_score')}
    # The faulted attempt's files are kept beside the retry's.
    assert (tmp_path / 'recovers.attempt1' / 'transcript.jsonl').read_text() == 'attempt 1\n'
    assert (tmp_path / 'recovers' / 'transcript.jsonl').read_text() == 'attempt 2\n'
    assert not (tmp_path / 'clean.attempt1').exists()

    ev = J.judge_run(tmp_path, _Suite())
    assert ev['per_task'] == {'recovers': 1.0, 'clean': 1.0, 'faults_twice': None, 'abstains': None}
    assert ev['unmeasured'] == ['abstains', 'faults_twice'] and ev['abstained_count'] == 2
    assert ev['overall_score'] == 50.0   # the two unmeasured tasks count 0


def test_no_retries_when_disabled(tmp_path, monkeypatch):
    monkeypatch.setattr(R, 'run_task', _stub_run_task({'t': ['env_fault', 'tool:stop']}))
    cfg = SimpleNamespace(out_dir=tmp_path, concurrency=1)
    tasks = [TaskRecord(task_id='t', task_type='stub', request='')]
    lock = threading.Lock()
    rows = [R.run_task(cfg, None, tasks[0], None, lock)]
    rows, _ = R.retry_faulted(cfg, None, tasks, rows, None, lock, retries=0)
    assert rows[0]['finish_reason'] == 'env_fault' and J.judge_run(tmp_path, _Suite())['overall_score'] == 0.0


def test_unicode_line_separators_in_result_rows(tmp_path):
    # The harness writes model text with ensure_ascii=False.
    rows = [{'task_id': 'one', 'finish_reason': 'error', 'score': None, 'error': 'first\u2028second'},
            {'task_id': 'one', 'finish_reason': 'tool:stop', 'score': 1.0, 'answer': 'a\u0085b\u2029c'}]
    path = tmp_path / 'results.jsonl'
    path.write_text('\n\n'.join(json.dumps(row, ensure_ascii=False) for row in rows), encoding='utf-8')

    assert J.judge_run(tmp_path, _Suite())['per_task'] == {'one': 1.0}
