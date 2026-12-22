"""Quiz categories (data_analysis, reasoning) through the runners.quiz CLI with a scripted model: a right answer scores
1, a wrong one 0 (partial credit where the category's scorer gives it), and --regrade re-scores a finished run from its stored answers without calling the model."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import pytest

from conftest import REPO, fake_model
from livebench.runners.quiz import QuizSuite

TR = json.loads((REPO / 'tasks/data_analysis/tablereformat/records.jsonl').read_text())['ground_truth']
TR_ROWS = json.dumps(list(json.loads(TR).values()))                 # the same table as a list of records
TR_WRONG = TR.replace('0.40387', '0.40378')                           # one transposed digit
CASES = {('reasoning', 'Two vertical cuts, each cutting off one corner: **2**'): 1.0,
         ('reasoning', 'Only the top piece is a triangle: **1**'): 0.0,
         ('data_analysis', TR): 1.0,
         ('data_analysis', f'```json\n{TR_ROWS}\n```'): 1.0,
         ('data_analysis', TR_WRONG): 0.0,
         ('data_analysis', ''): 0.0}


def quiz(args, tmp_path):
    env = {**os.environ, 'PYTHONPATH': str(REPO)}
    res = subprocess.run([sys.executable, '-m', 'livebench.runners.quiz', *args, '--allow-unpinned-litellm', 'test'],
                         cwd=REPO, env=env, capture_output=True, text=True, timeout=300)
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]


def test_quiz_rejects_duplicate_enabled_question_ids(tmp_path):
    bank = tmp_path / 'bank'
    bank.mkdir()
    records = bank / 'records.jsonl'
    rows = [
        {'question_id': 7, 'turns': ['first question']},
        {'question_id': 7, 'turns': ['disabled question'], 'enabled': False},
        {'question_id': 7, 'turns': ['different question']},
    ]
    records.write_text('\n'.join(map(json.dumps, rows)), encoding='utf-8')
    with pytest.raises(ValueError, match=r'records\.jsonl:3: duplicate quiz task ID .*bank/7'):
        QuizSuite('reasoning').load_tasks(tmp_path, 'bank')


def test_quiz_allows_the_same_question_id_in_different_banks(tmp_path):
    row = {'question_id': 7, 'turns': ['question']}
    for name in ('first', 'second'):
        bank = tmp_path / name
        bank.mkdir()
        (bank / 'records.jsonl').write_text(
            json.dumps(row) + '\n' + json.dumps({**row, 'enabled': False}) + '\n', encoding='utf-8'
        )

    tasks = QuizSuite('reasoning').load_tasks(tmp_path, '.')
    assert [task.task_id for task in tasks] == ['first/7', 'second/7']


@pytest.mark.parametrize('suite,answer', list(CASES))
def test_quiz_answer(tmp_path, suite, answer):
    model, _ = fake_model(tmp_path, [{'text': answer}])
    label = f'quiz-{time.time_ns()}'
    quiz(['--suite', suite, '--model', json.dumps(model), '--out', str(tmp_path), '--label', label, '--concurrency', '1'],
         tmp_path)
    run_dir = tmp_path / suite / label
    rows = [json.loads(ln) for ln in (run_dir / 'results.jsonl').read_text().splitlines()]
    assert len(rows) == 1 and rows[0]['score'] == CASES[(suite, answer)], rows

    # --regrade: same answers, same scores, no model.
    quiz(['--suite', suite, '--regrade', str(run_dir)], tmp_path)
    again = [json.loads(ln) for ln in (run_dir / 'results.jsonl').read_text().splitlines()]
    assert [r['score'] for r in again] == [r['score'] for r in rows]
    assert (run_dir / 'results.jsonl.pre-regrade').exists()
