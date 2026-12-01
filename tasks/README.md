# tasks

One example task per category (two for long_agentic), plus the demo suite. Every task except coding's is a real
LiveBench task, graded exactly as it was scored: data_analysis and reasoning use already-published v1 questions,
design's brief is a general ask, and the rest are retired from the scored set. The coding task was written for this
release, because the scored coding tasks are built on a private codebase. `tests/` runs every task end to end with a
scripted model.

Each category directory has a README describing its task and how to run it.

| Directory | Task | Runner-side only (never enters the model's sandbox) |
|-----------|------|-----------------------------------------------------|
| `data_analysis/` | `tablereformat` | `ground_truth` in the record |
| `reasoning/` | `spatial` | `ground_truth` in the record |
| `coding/` | `retry_sleeps_after_last_attempt` | `hidden/` (the fix's tests), `solution/` |
| `browser/` | `c28_atlas_workload_rollup` | the record's `eval` block |
| `design/` | `pdf_menu_v1` | `judgespec.json`, `refs/` (the certified reference documents) |
| `research/` | `residue_limit_v3` | `solution/`; the key is `livebench/judges/research_keys/residue_limit_v3.py` |
| `long_agentic/` | `coldchain` (CLI), `giftaid` (app) | coldchain: `*_truth.tgz`, `solution/`; giftaid: `hidden/` |
| `demo/` | three small tasks that exercise the harness | `hidden/` |

## Task format

A task is a directory `tasks/<category>/<task>/` holding `records.jsonl`, one JSON record per line. Agent tasks carry
`task_id`, `category`, `request` (the first user message) and, for multi-turn tasks, `turns` (every user message in
order), plus whatever the suite reads (`eval`, file pins, grading lists). data_analysis and reasoning records are
LiveBench v1 questions unchanged (`question_id`, `turns`, `ground_truth`, `task`). Other files in the directory are the
task's seed, fixtures and hidden grading material; the category README says which is which.

`--task-file` takes a records file, a task directory or a category directory; `--task-id` picks tasks by id.

## Adding a task

Copy the example's directory, keep its record fields, and add a reference solution the tests can prove scores 1. A
task whose answer the grader cannot check deterministically does not belong in these categories as written.
