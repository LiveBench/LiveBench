# judges

The graders, one per category. Every grader runs on the runner (or in a separate, sealed grader sandbox), never in the
box the model used, and reads what the model produced out of the sandbox with a size cap. A grader that cannot produce
a score abstains (returns `None`) rather than invent one; the judge scores a task that stays unmeasured after the
harness's fault retry as 0 (`livebench/harness/README.md`).

| Category | Grader | How it scores |
|----------|--------|---------------|
| data_analysis, reasoning | `v1/` | LiveBench v1's own scorers (`livebench/process_results/` in v1), unchanged except for one import line each; `v1/common.py` reproduces v1's grading flow (`play_a_match_gt`). Deterministic, no LLM. This is the one copy the 2.0 board grades with. |
| coding | `coding.py` | The fix's hidden fail-to-pass and pass-to-pass tests on the rebuilt tree, in a grader sandbox. A regression or an edited test scores 0. Deterministic. |
| browser | `browser.py` | The submitted answer against the task's expected one (required and forbidden names, amounts in order), plus the app's end state for tasks that change data. Abstains when the app stopped serving or nothing proves the model browsed. Deterministic. |
| design | `design.py`, `pdf/` | The PDF alone: the brief's content checks, times a geometry battery and blind vision-model votes against certified reference documents, then a two-model strict review (`pdf/strict.py`, policy in `pdf/strict_policy.md`) that can only lower the score. Needs `GEMINI_API_KEY` and `ANTHROPIC_API_KEY`. |
| research | `research.py`, `research_keys/` | The task's deterministic answer key (`research_keys/<task>.py`) on the report the request names. No LLM. |
| long_agentic (CLI) | `coldchain/` | `driver.py` runs the model's program on each simulated day under libfaketime, plays the user, and stages the next week. `grader/` grades the final state, after checking itself against reference and null controls. |
| long_agentic (app) | `long_agentic_app.py` | The task's hidden driver, run against the rebuilt app at each turn boundary. The score is the last committed phase's completed episodes over the task's denominator. |

`tasks/README.md` lists the files each grader needs that the model never sees; each category's README under `tasks/`
describes its task.
