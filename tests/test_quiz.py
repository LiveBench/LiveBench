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

from livebench.judges.v1.common import score_answer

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


@pytest.mark.parametrize('release_date,prompt', [
    ('2024-06-24', 'Please convert the Input Table from CSV format to HTML format.\nx\n1'),
    ('2025-04-25', 'Source Format: CSV\nTarget Format: HTML\nx\n1'),
])
def test_quiz_grades_html_tables(release_date, prompt):
    html = '<table><tr><th>x</th></tr><tr><td>1</td></tr></table>'
    question = {
        'task': 'tablereformat',
        'livebench_release_date': release_date,
        'turns': [prompt],
        'ground_truth': html,
    }
    assert score_answer('tablereformat', question, html) == (1.0, None)
    assert score_answer('tablereformat', question, html.replace('>1<', '>2<')) == (0.0, None)
