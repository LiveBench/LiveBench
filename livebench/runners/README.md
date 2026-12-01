# runners

The suites. A suite owns one kind of task: its system prompt, its tool list, how it seeds the sandbox, and how it grades
the result while the sandbox is still alive. `livebench.harness.run --suite <name>` runs one; the graders it calls are
in `livebench/judges/`.

| `--suite` | File | Tasks | What the model does |
|-----------|------|-------|---------------------|
| `demo` | `demo.py` | `tasks/demo/` | Three small public tasks (shell, coding, browser) that exercise the whole stack. |
| `coding` | `coding.py` | `tasks/coding/` | Fixes a reported bug in a frozen repository. |
| `browser` | `browser.py` | `tasks/browser/` | Operates a Next.js app through a real browser and submits an answer. |
| `design` | `design.py` | `tasks/design/` | Builds a PDF document from a brief. |
| `research` | `research.py` | `tasks/research/` | Writes a research deliverable from sources. |
| `cli_longitudinal` | `cli_longitudinal.py` | `tasks/long_agentic/coldchain/` | Builds and maintains a command-line program over several turns. |
| `long_agentic_app` | `long_agentic_app.py` | `tasks/long_agentic/giftaid/` | Adds features to a Next.js + Postgres app over several turns. |
| `data_analysis`, `reasoning` | `quiz.py` | `tasks/data_analysis/`, `tasks/reasoning/` | Answers one LiveBench v1 question, no tools. Run with `python -m livebench.runners.quiz`, not `harness.run`. |

Shared pieces: `base.py` (the `Suite` interface and task loading), `sandbox_io.py` (moving files in and out of a
sandbox), `next_project.py` (bringing a Next.js project up in a sandbox) and `app_longitudinal.py` (the turn boundaries
of the multi-turn app suite).

## Writing a suite

A suite is a class with a system prompt, a tool list, `setup()` (seed the sandbox), `finalize()` (grade while the
sandbox is still alive) and `result_row()`. `demo.py` is about 140 lines and shows all of it. A suite can live outside
this repository: `--suite mypackage.mymodule:MySuite`.

Grading rules worth copying:

- Push the grader only after the model's last turn, so the model can never read it.
- A grader that cannot produce a score returns `None` (**unmeasured**), never a made-up 0. Mark harness, sandbox and
  provider faults as `env_fault` or `error`: `run` retries those tasks, and the judge scores what stays unmeasured 0
  (`livebench/harness/README.md`).
- Read what the model produced out of the sandbox (size-capped) and grade it on the runner, or in a fresh grader
  sandbox. Never run a grader inside the box the model controlled.
- Freeze a multi-turn task's per-turn outcome at the boundary, before the next turn starts.
- The harness refuses to run a task in a sandbox that can reach cloud credentials (`SandboxClient.assert_sealed`). A
  model that can read your bucket can read your answer key.
