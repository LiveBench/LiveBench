"""Quiz runs keep one model and set of request parameters per output directory."""
import json
from types import SimpleNamespace

import pytest

from livebench.harness.config import ModelConfig
from livebench.harness.llm import litellm_model
from livebench.runners import quiz


@pytest.mark.parametrize('change', ['model', 'temperature', 'no_resume'])
def test_quiz_rejects_reusing_incompatible_run(tmp_path, monkeypatch, change):
    suite = quiz.QuizSuite('reasoning')
    task_file = tmp_path / 'spatial' / 'records.jsonl'
    task_file.parent.mkdir()
    task_file.write_text(
        '\n'.join(
            json.dumps({'question_id': str(i), 'turns': ['How many cuts?'],
                        'task': 'spatial', 'ground_truth': '2'})
            for i in range(2)
        ),
        encoding='utf-8',
    )
    tasks = suite.load_tasks(tmp_path, str(task_file))
    calls = []

    class FakeModel:
        total_usage = {}

        def __init__(self, config):
            self.config = config

        def chat(self, messages, tools):
            calls.append(self.config.model)
            return SimpleNamespace(content='**2**', reasoning=None, usage={}, finish_reason='stop', latency=0)

    monkeypatch.setattr(quiz.litellm_pin, 'check', lambda **kwargs: {})
    monkeypatch.setattr(litellm_model, 'LitellmModel', FakeModel)
    cfg = ModelConfig(protocol='openai', model='original', max_output_tokens=64)
    run_dir = tmp_path / 'run'
    quiz.run_quiz(cfg, suite, tasks[:1], run_dir, 'run')
    original = {p.relative_to(run_dir): p.read_bytes() for p in run_dir.rglob('*') if p.is_file()}

    if change == 'model':
        model = ModelConfig(protocol='openai', model='different', max_output_tokens=64)
        kwargs = {'resume': True}
    elif change == 'temperature':
        model = cfg
        kwargs = {'resume': True, 'temperature': 0.5}
    else:
        model = cfg
        kwargs = {}
    with pytest.raises(ValueError, match='use a different --label'):
        quiz.run_quiz(model, suite, tasks, run_dir, 'run', **kwargs)
    assert calls == ['original']
    assert {p.relative_to(run_dir): p.read_bytes() for p in run_dir.rglob('*') if p.is_file()} == original

    quiz.run_quiz(cfg, suite, tasks, run_dir, 'run', resume=True)
    rows = [json.loads(line) for line in (run_dir / 'results.jsonl').read_text(encoding='utf-8').splitlines()]
    assert [r['task_id'] for r in rows] == [t.task_id for t in tasks]
    assert calls == ['original', 'original']
