import json

from livebench.harness.judge import main


def test_judge_writes_nonfinite_scores_as_unmeasured(tmp_path):
    (tmp_path / 'manifest.json').write_text(json.dumps({'suite': 'demo'}))
    rows = [
        {'task_id': 'finite', 'score': 0.8},
        {'task_id': 'nan', 'score': 'NaN'},
        {'task_id': 'infinite', 'score': 'Infinity'},
        {'task_id': 'negative_infinite', 'score': '-Infinity'},
    ]
    (tmp_path / 'results.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))

    main([str(tmp_path)])

    def reject_nonfinite(token):
        raise ValueError(f'Invalid JSON constant: {token}')

    result = json.loads((tmp_path / 'eval.json').read_text(), parse_constant=reject_nonfinite)
    assert result['overall_score'] == 20.0
    assert result['unmeasured'] == ['infinite', 'nan', 'negative_infinite']
    assert result['per_task'] == {'finite': 0.8, 'nan': None, 'infinite': None, 'negative_infinite': None}
