# judges/coldchain

Grading for the `coldchain` long_agentic (CLI) task (`tasks/long_agentic/coldchain/`), run by
`livebench/runners/cli_longitudinal.py`.

- `driver.py` runs at each turn boundary: it runs the model's `./coldcheck` on each simulated Monday under libfaketime,
  plays the clerk who reads its output, and stages the next week's data.
- `grader/` grades the final state, runner-side and never as root. See `grader/README.md`.
