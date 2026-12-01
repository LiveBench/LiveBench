# judges/pdf

The design grader's parts, called by `../design.py`. Everything is graded from the PDF alone.

| File | Lane |
|------|------|
| `core.py` | Content: the deterministic checks the task's `judgespec.json` declares |
| `batteries.py`, `alignment.py` | Geometry and text batteries (margins, overflow, grid alignment, ...). Deterministic |
| `ladder.py` | Craft: blind vision-model votes against the task's certified reference documents (`refs/`) |
| `strict.py`, `strict_policy.md` | The strict review: two model families list visible defects, and the score can only go down. `strict_policy.md` is the severity policy and point schedule the reviewers are given |
| `params.py` | Every tunable number and the craft vote's prompt. Frozen: a change is a new `PARAMS_VERSION`, and scores across versions are not comparable |
