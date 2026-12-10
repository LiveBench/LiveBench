# LiveBench

<p align="center">
    <a href="https://livebench.ai/">🏆 Leaderboard</a> •
    <a href="https://huggingface.co/livebench">💻 v1 data</a> •
    <a href="https://arxiv.org/abs/2406.19314">📝 Paper</a>
</p>

LiveBench measures language models on work that has a checkable result. LiveBench 2.0, the board on
[livebench.ai](https://livebench.ai), measures models as agents: a model gets a Linux sandbox, a fixed set of tools and
a task, and works alone until it stops or runs out of turns. A grader then scores what it left behind.

This repository holds what you need to run it yourself: the harness, the sandbox image, the graders, one example
task per category and a small demo suite. The scored task sets are not here, because a public task is a contaminated
task. The examples are tasks retired from the scored set or already-public LiveBench questions, except coding's, which
was written for this release because the scored coding tasks are built on a private codebase.

LiveBench v1, the one-shot question benchmark (ICLR 2025), is frozen in `v1/` and at the tag `v1-final`. Its Data
Analysis and Reasoning suites carry on in 2.0, graded by v1's own scorers.

## Quick start

Requirements: Python 3.12 and Docker on an x86-64 (amd64) machine. The images are amd64 only: on an Apple Silicon Mac
Docker runs them under emulation, which is slow and may not work for every category.

```bash
git clone https://github.com/LiveBench/LiveBench.git && cd LiveBench
pip install -e . -c constraints.txt          # constraints.txt pins litellm, and the harness checks the version
docker pull ghcr.io/livebench/livebench-sandbox@sha256:74faa9b1daefc4a9b4e2fdee80a30f2103288eb26aa1bd12f2ddb76915b35473
docker tag ghcr.io/livebench/livebench-sandbox@sha256:74faa9b1daefc4a9b4e2fdee80a30f2103288eb26aa1bd12f2ddb76915b35473 livebench-sandbox:dev

export OPENAI_API_KEY=...                    # or ANTHROPIC_API_KEY / GEMINI_API_KEY, to match the model config
python -m livebench.harness.run --suite demo --model models/example-openai.json \
    --docker --image livebench-sandbox:dev --judge
```

`--suite` names the set of tasks to run; `demo` is three small tasks (`tasks/demo/README.md`) that take a few minutes.
The run ends with the scores, for example:

```
demo: overall 100.0 over 3 task(s)
  catalog_lookup: 100.0
  fix_interval_merge: 100.0
  log_triage: 100.0
```

**On a cloud VM** (AWS, GCP, Azure) a run can stop with "sandbox can reach cloud credentials ... refusing to run the
task". The harness refuses a sandbox that can reach the cloud's metadata service, where it could pick up the machine's
credentials. Block it on the host once, then run again:

```bash
sudo iptables -I DOCKER-USER -d 169.254.169.254 -j REJECT
```

To build the image yourself instead of pulling it (about 8.5 GB), see `sandbox/README.md`.

A run writes `runs/<suite>/<label>/`: `manifest.json`, `results.jsonl` (one row per task), each task's transcript and
the exact messages sent to the model, and `eval.json` with the score.

No API key? The tests drive the whole stack (CLI, loop, model layer, tools, grading) with a scripted fake model and a
sandbox server running on the host:

```bash
pip install -e '.[test]' -c constraints.txt
python -m playwright install --with-deps chromium    # the design tests render PDFs in Chromium (installs its system libraries via sudo)
python -m pytest
LIVEBENCH_TEST_SANDBOX_IMAGE=livebench-sandbox:dev python -m pytest     # the same tests against the real image
```

## Categories

| Category | Run with | Example task |
|----------|----------|--------------|
| data_analysis | `python -m livebench.runners.quiz --suite data_analysis` | `tablereformat`: a CSV table to JSON |
| reasoning | `python -m livebench.runners.quiz --suite reasoning` | `spatial`: how many triangles two cuts leave |
| coding | `python -m livebench.harness.run --suite coding` | `retry_sleeps_after_last_attempt`: fix two bugs in a retry library |
| browser | `python -m livebench.harness.run --suite browser` | `c28_atlas_workload_rollup`: a workload rollup across three boards of a kanban app, through the browser only |
| design | `python -m livebench.harness.run --suite design` | `pdf_menu_v1`: a restaurant's menu card as a PDF |
| research | `python -m livebench.harness.run --suite research` | `residue_limit_v3`: a compliance note written from eleven seed files |
| long_agentic (CLI) | `python -m livebench.harness.run --suite cli_longitudinal` | `coldchain`: a cold-chain checker run over four simulated weeks |
| long_agentic (app) | `python -m livebench.harness.run --suite long_agentic_app` | `giftaid`: four turns of features on a Next.js + Postgres app |

The `--suite` value is not always the category's name: long_agentic has two suites, `cli_longitudinal` and
`long_agentic_app`. Each `harness.run` line also takes `--model`, `--docker --image ...` and `--judge` as in the quick start. Browser and
long_agentic (app) need the app image (`sandbox/app/README.md`). How each category is graded is in
`livebench/judges/README.md`, and each example task in its category's README under `tasks/`.

Keys some categories need besides the model's own. `run` checks them before the first task and refuses to start
without them, since every task would otherwise end unmeasured and score 0:

- **design**: the grader's vision votes and strict review need `GEMINI_API_KEY` and `ANTHROPIC_API_KEY`.
- **design and research**: the model's search tools need a search provider. Set `LIVEBENCH_SEARCH_PROVIDER` to brave,
  serper, serpapi, exa or keenable, with that provider's key (`BRAVE_API_KEY`, `SERPER_API_KEY`, `SERPAPI_API_KEY`,
  `EXA_API_KEY`, `KEENABLE_API_KEY`), or to `fixture` with `LIVEBENCH_SEARCH_FIXTURE=<json>` for a frozen corpus. The
  default remains brave. `residue_limit_v3` is answered from its seed files alone, so its grade does not depend on the web.

## Repository layout

| Path | What | Read |
|------|------|------|
| `livebench/harness/` | The agent loop, the model layer, the tools, the sandbox client, and the `run` and `judge` commands | `livebench/harness/README.md` |
| `livebench/runners/` | The suites, one per kind of task, and how to write your own | `livebench/runners/README.md` |
| `livebench/judges/` | The graders, one per category | `livebench/judges/README.md` |
| `sandbox/` | The sandbox image and the HTTP API server inside it | `sandbox/README.md` |
| `tasks/` | The example tasks and the demo suite | `tasks/README.md` |
| `models/` | Example model configs | `models/README.md` |
| `tests/` | End-to-end and grader tests, runnable without an API key | `tests/README.md` |
| `scripts/` | `scrub_check.py`, a maintainers' check that nothing unpublishable is in the tree | `scripts/README.md` |
| `.github/ISSUE_TEMPLATE/` | The model request and bug report forms | `CONTRIBUTING.md` |

## Models

`--model` takes a JSON config file, a key under `models/`, or inline JSON. API keys come from the environment, never
from these files. `models/README.md` lists the fields and the examples.

## Getting a model on the leaderboard

We run every model on the board ourselves, on the private task set. To ask for one, open a model request issue (one
per model; add a 👍 to an existing request instead of repeating it) or email livebench@livebench.ai.
`CONTRIBUTING.md` says what a model needs, how we choose, and how to report a bug or send a pull request.

## Reproducing a score

Scores are comparable only within one harness version, one sandbox image and one task set. Every result row records
where it came from: the model config, the sandbox image, the harness commit (with a `dirty` flag for local edits) and
the litellm version. To publish a number, state the release tag, the image digest (`docker inspect --format
'{{index .RepoDigests 0}}'`, not a tag, which can move) and the task set, and keep the rows. A change that can move a
score (the loop's policy, a tool's behaviour, a grader) is called out in `changelog.md`.

The images for this release:

| Image | Digest |
|-------|--------|
| `ghcr.io/livebench/livebench-sandbox` | `sha256:74faa9b1daefc4a9b4e2fdee80a30f2103288eb26aa1bd12f2ddb76915b35473` |
| `ghcr.io/livebench/livebench-sandbox-app` (browser and long_agentic app) | `sha256:a44882928b192e0c76bfdec91de39f687ac24fbe06f12ca9f0badca2c6352d5b` |

Research against a live search provider is not frozen, because the web changes. Use the `fixture` provider for runs
that must reproduce exactly.

## Security

Report a security problem privately, through GitHub's private vulnerability reporting on this repository, not in a
public issue (`SECURITY.md`).

The model under test controls a shell, so treat the sandbox as hostile:

- **No credentials in reach.** Block the cloud metadata service (169.254.169.254) and pass no credentials into the
  container. The harness probes every sandbox and refuses one that can obtain credentials.
- **Graders go in after the model is done.** Answer keys and grader code never enter the sandbox before the model's
  last turn.
- **Files read out of a sandbox are untrusted.** Reads are size-capped and never follow symlinks.
- **API keys stay on the host.** A model config names the environment variable holding its key.

`sandbox/README.md` covers the image's own security model and how to restrict network access.

## License

The code, the sandbox image's own files and the example tasks in `tasks/` are released under the Apache License 2.0;
see `LICENSE`. `NOTICE` lists the third-party code and licences in the repository and in the sandbox image. One
exception: `tasks/data_analysis/tablereformat` is a LiveBench v1 question whose table comes from a public dataset and
keeps that dataset's terms.

The scored task sets behind the leaderboard are private and are not released.

The published leaderboard results (the scores on [livebench.ai](https://livebench.ai) and the release files behind
them) are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): you can display, copy, redistribute
and build on them, including in derived indexes and APIs, as long as you credit LiveBench and link to livebench.ai.

## Citation

```bibtex
@inproceedings{livebench,
  title={LiveBench: A Challenging, Contamination-Free {LLM} Benchmark},
  author={Colin White and Samuel Dooley and Manley Roberts and Arka Pal and Benjamin Feuer and Siddhartha Jain and Ravid Shwartz-Ziv and Neel Jain and Khalid Saifullah and Sreemanti Dey and Shubh-Agrawal and Sandeep Singh Sandha and Siddartha Venkat Naidu and Chinmay Hegde and Yann LeCun and Tom Goldstein and Willie Neiswanger and Micah Goldblum},
  booktitle={The Thirteenth International Conference on Learning Representations},
  year={2025},
}
```
