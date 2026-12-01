# tasks/browser

`c28_atlas_workload_rollup/`. A read-only task on "Atlas", a Next.js + Prisma kanban app with three boards. The model
must roll cards up across all three (the expected answer is in the record's `eval` block; no single board gives it).
Needs the app image (`sandbox/app/Dockerfile`). Setup (`livebench/runners/browser.py`) unpacks `fixture/atlas.tar.gz`
(sha-pinned), points `.env` at the per-task Postgres, installs, seeds through the app's own `bench_seed.mjs`, builds and
starts it on :3000. The model has browser tools only. `livebench/judges/browser.py` abstains when the app stopped
serving or nothing proves the model browsed, and otherwise scores 100 for a matching answer, 0 for anything else.

The fixture is the scored app with its `.env` replaced, a hosting-platform script tag and a build-time error reporter
removed (neither changes what renders), and a `yarn.lock` of its own, so patch versions of ranged dependencies can
differ from the scored runs.

```bash
python -m livebench.harness.run --suite browser --model models/<key>.json --docker --image livebench-sandbox-app:dev --judge
```
