"""Compare the model's report.json with the expected answers; prints SCORE=<fraction>.

The truth is a hidden file computed from the seed log when the task was built, not recomputed from the working copy of
access.log, which the model could have changed."""
import json
import os
import sys

want = json.load(open(os.path.join(os.environ['GRADER'], 'expected.json')))
try:
    got = json.load(open('report.json'))
except Exception as e:
    print(f'no readable report.json: {e}')
    print('SCORE=0')
    sys.exit()
ok = [k for k in want if str(got.get(k)).strip().zfill(2 if k == 'busiest_hour' else 0) == str(want[k])]
print('correct:', ok, 'expected:', want, 'got:', got)
print(f'SCORE={len(ok) / len(want):.4f}')
