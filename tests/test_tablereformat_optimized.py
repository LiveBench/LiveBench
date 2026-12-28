"""Grading a reformatted table must not depend on the interpreter's optimization level: a right table scores 1.0 and a
wrong one 0.0, with no status, under `python -O` exactly as under plain `python`."""
import json
import os
import subprocess
import sys

import pytest

from conftest import REPO
from livebench.judges.v1.common import score_answer

BUNDLED = json.loads((REPO / 'tasks/data_analysis/tablereformat/records.jsonl').read_text())   # CSV -> JSON, v1 parser
GT = BUNDLED['ground_truth']
CSV = 'name,score\nx,1.5\ny,2.5'
TABLE = '[{"name":"x","score":1.5},{"name":"y","score":2.5}]'
PROMPTS = {'2024-06-24': f'Please convert the Input Table from JSON format to CSV format.\n{TABLE}',   # v1 parser
           '2025-04-25': f'Source Format: JSON\nTarget Format: CSV\n{TABLE}'}                         # v2 parser
FLOATS = 'k,v\na,\nb,0\nc,2.5'    # a blank, a zero and an ordinary value: a float column with a NaN
CSV_CASES = {'correct': (CSV, CSV, 1.0), 'value': (CSV, 'name,score\nx,1.5\ny,2.4', 0.0),
             'text': (CSV, 'name,score\nx,1.5\nz,2.5', 0.0), 'header-only': (CSV, 'name,score', 0.0),
             'renamed-header': (CSV, 'name,mark\nx,1.5\ny,2.5', 0.0), 'dropped-column': (CSV, 'name\nx\ny', 0.0),
             'float-blank-both': (FLOATS, FLOATS, 1.0),
             'float-below-tolerance': (FLOATS, FLOATS.replace('b,0', 'b,0.00000099'), 1.0),      # |diff| < 1e-6
             'float-at-tolerance': (FLOATS, FLOATS.replace('b,0', 'b,0.000001'), 0.0),           # |diff| == 1e-6
             'float-blank-vs-number': (FLOATS, FLOATS.replace('a,', 'a,0'), 0.0)}
CASES = {'json-correct': (BUNDLED, GT, 1.0), 'json-digit': (BUNDLED, GT.replace('0.40387', '0.40378'), 0.0),
         'json-empty': (BUNDLED, '[]', 0.0)}
for date, prompt in PROMPTS.items():
    for kind, (truth, answer, score) in CSV_CASES.items():
        question = {'turns': [prompt], 'ground_truth': truth, 'task': 'tablereformat', 'livebench_release_date': date}
        CASES[f'csv-{date}-{kind}'] = (question, answer, score)

CHILD = '''import contextlib, io, json, sys
from livebench.judges.v1.common import score_answer
with contextlib.redirect_stdout(io.StringIO()):   # the scorer prints diagnostics
    scores = [score_answer('tablereformat', q, a) for q, a in json.load(sys.stdin)]
print(json.dumps([__debug__, scores]))'''


@pytest.mark.parametrize('optimized', [False, True], ids=['python', 'python -O'])
def test_table_scores_do_not_depend_on_optimization(optimized):
    jobs = [(question, answer) for question, answer, _ in CASES.values()]
    if optimized:
        res = subprocess.run([sys.executable, '-O', '-c', CHILD], input=json.dumps(jobs), cwd=REPO,
                             env={**os.environ, 'PYTHONPATH': str(REPO)}, capture_output=True, text=True, timeout=30)
        assert res.returncode == 0, res.stderr[-2000:]
        debug, scores = json.loads(res.stdout)
        assert debug is False
    else:
        scores = [score_answer('tablereformat', *job) for job in jobs]
    expected = {name: (score, None) for name, (_, _, score) in CASES.items()}
    assert dict(zip(CASES, map(tuple, scores), strict=True)) == expected
