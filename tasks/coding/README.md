# tasks/coding

`retry_sleeps_after_last_attempt/`: a bug report against `retrykit`, a small retry library. `retry()` still sleeps after
the final failed attempt, and a jittered `delay_for()` can exceed its cap; the model must fix both.

| Path | What |
|------|------|
| `repo/` | The frozen repository the model starts from (pushed into the sandbox) |
| `hidden/tests/` | The fix's fail-to-pass tests; pushed into a separate grader sandbox only after the model is done |
| `solution/` | The reference fix, which the tests prove scores 1 |

```bash
python -m livebench.harness.run --suite coding --model models/<key>.json --docker --image livebench-sandbox:dev --judge
```

`livebench/judges/coding.py` rebuilds the model's tree in the grader sandbox and runs the record's fail-to-pass and
pass-to-pass lists. A regression or an edited graded test scores 0.
