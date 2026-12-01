# judges/v1

LiveBench v1's scorers for Data Analysis and Reasoning, copied from v1's `livebench/process_results/` with one change
per file: the import line. `common.py` reproduces v1's grading flow (`play_a_match_gt`): it strips thinking, routes a
question to its task's scorer and returns the score.

The subdirectories are v1's own, one per task (`data_analysis/{cta,tablejoin,tablereformat,consecutive_events}`,
`reasoning/{spatial,zebra_puzzle,logic_with_navigation,theory_of_mind}`), and are left as v1 had them, so they carry no
README of their own.

These are exactly the scorers the published LiveBench 2.0 releases grade with, and they stay that way: a board score
and a score from this repository must agree. LiveBench v1 itself is frozen. Should a scorer ever change, it changes in
a release, with a release note, and earlier runs are re-scored with
`python -m livebench.runners.quiz --regrade <run dir>`. Excluded from ruff (`pyproject.toml`) so the code stays as
close to v1's as possible.
