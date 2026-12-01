# tasks/long_agentic

Multi-turn tasks: the model keeps working on the same project over several user turns, and the outcome is fixed at
each turn boundary before the next turn starts.

## coldchain (CLI, suite `cli_longitudinal`)

The model writes `./coldcheck`, a CLI that checks a food business's fridge logs, over four turns on four simulated
weeks. After each turn `livebench/judges/coldchain/driver.py` runs the program on each simulated Monday under
libfaketime, plays the clerk who reads its output and stages the next week's data. The final state is graded by
`livebench/judges/coldchain/grader/gate/grade.py` (deterministic). The grader first checks itself against the reference
and null controls in `*_truth.tgz` (reference at least 0.85, null at most 0.05), or the run is an environment fault
rather than a 0. `solution/coldcheck_ref.py` scores 1.0.

```bash
python -m livebench.harness.run --suite cli_longitudinal --model models/<key>.json --docker --image livebench-sandbox:dev --judge
```

## giftaid (app, suite `long_agentic_app`)

Four edit turns on an existing Next.js + Prisma charity app, each adding the next piece of gift aid handling. Setup
restores `baseline/` (source and a database dump; every file is pinned in `SHA256SUMS` and the record) and writes the
phase-1 interface. At each turn boundary `livebench/runners/app_longitudinal.py` builds and starts the app and runs
`hidden/giftaid_driver.py` (byte-for-byte the scored driver) against it over HTTP and the browser; a build or start
failure is carried as 0 for every later phase. The score is the last committed phase's `completed / denominator` over
six episodes. A run that commits no phase is unmeasured: the harness retries a faulted run once, and what is still
unmeasured then scores 0, as on the board (`livebench/harness/README.md`).

`interfaces/phase-<n>.md` are the interfaces written into the project at each phase.

```bash
python -m livebench.harness.run --suite long_agentic_app --task-id giftaid_brookmere_mt1 --model models/<key>.json \
    --docker --image livebench-sandbox-app:dev --judge
```
