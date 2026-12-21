"""A regrade validates the entire saved run before updating artifacts."""
import json

import pytest

from livebench.runners import quiz


@pytest.mark.parametrize('invalid', ['unknown_task', 'invalid_artifact'])
def test_regrade_does_not_partially_update_saved_run(tmp_path, invalid):
    run_dir = tmp_path / 'run'
    artifacts = run_dir / 'spatial'
    artifacts.mkdir(parents=True)
    bank_dir = tmp_path / 'bank' / 'spatial'
    bank_dir.mkdir(parents=True)
    bank = bank_dir / 'records.jsonl'
    question = {'turns': ['How many cuts?'], 'ground_truth': '2', 'task': 'spatial'}
    bank.write_text(
        '\n'.join(json.dumps({**question, 'question_id': i}) for i in ('first', 'second')),
        encoding='utf-8',
    )

    def row(question_id):
        return {'task_id': f'spatial/{question_id}', 'task': 'spatial', 'score': 0.0, 'answer': '**2**'}

    rows = [row('first'), row('missing' if invalid == 'unknown_task' else 'second')]
    results = run_dir / 'results.jsonl'
    results.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
    (artifacts / 'first.json').write_text(json.dumps(rows[0]), encoding='utf-8')
    (artifacts / 'second.json').write_text('invalid JSON', encoding='utf-8')
    original = {p.relative_to(run_dir): p.read_bytes() for p in run_dir.rglob('*') if p.is_file()}
    args = ['--suite', 'reasoning', '--task-file', str(bank), '--regrade', str(run_dir)]

    with pytest.raises(ValueError):
        quiz.main(args)

    assert {p.relative_to(run_dir): p.read_bytes() for p in run_dir.rglob('*') if p.is_file()} == original

    rows[1] = row('second')
    results.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
    (artifacts / 'second.json').write_text(json.dumps(rows[1]), encoding='utf-8')
    assert quiz.main(args) == 0
    assert json.loads((run_dir / 'summary.json').read_text(encoding='utf-8'))['category_mean'] == 100.0
    for artifact in artifacts.glob('*.json'):
        assert json.loads(artifact.read_text(encoding='utf-8'))['score'] == 1.0
