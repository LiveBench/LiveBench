"""Explicit task selections must not silently become partial runs."""
import json

import pytest

from livebench.harness import run


def _args(tmp_path, task_ids):
    return ['--suite', 'demo', '--model', '{"protocol":"openai","model":"fake"}',
            '--sandbox-url', 'http://127.0.0.1:1', '--out', str(tmp_path), '--label', 'selection',
            '--task-id', *task_ids]


def _fake_runner(monkeypatch):
    monkeypatch.setattr(run.litellm_pin, 'check', lambda *args, **kwargs: {'version': 'test', 'pinned': 'test'})
    calls = []

    def fake_run_task(cfg, suite, task, backend, lock, **kwargs):
        calls.append(task.task_id)
        return {'task_id': task.task_id, 'finish_reason': 'tool:stop'}

    monkeypatch.setattr(run, 'run_task', fake_run_task)
    return calls


@pytest.mark.parametrize('task_ids', [['missing'], ['log_triage', 'missing']])
def test_unknown_task_id_is_rejected_before_run(tmp_path, monkeypatch, capsys, task_ids):
    calls = _fake_runner(monkeypatch)
    with pytest.raises(SystemExit) as exc:
        run.main(_args(tmp_path, task_ids))
    assert exc.value.code == 2
    assert 'unknown --task-id(s) for demo: missing' in capsys.readouterr().err
    assert calls == []
    assert not (tmp_path / 'demo' / 'selection' / 'manifest.json').exists()


def test_known_task_id_runs_normally(tmp_path, monkeypatch):
    calls = _fake_runner(monkeypatch)
    assert run.main(_args(tmp_path, ['log_triage'])) == 0
    assert calls == ['log_triage']
    manifest = json.loads((tmp_path / 'demo' / 'selection' / 'manifest.json').read_text())
    assert manifest['tasks'] == ['log_triage']
