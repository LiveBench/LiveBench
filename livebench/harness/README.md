# harness

The engine: it creates one sandbox per task, runs the agent loop against a suite from `livebench/runners/`, writes the
outputs, and turns a run directory into a score.

```
tasks/<category>/<task>/records.jsonl
        │
        ▼
livebench.harness.run ──► one sandbox per task (Docker, Kubernetes, or one already running): HTTP API on :2200
        │
        ▼
<out>/<suite>/<label>/results.jsonl + transcripts ──► livebench.harness.judge ──► eval.json
```

- **Sandbox** (`sandbox/`, `livebench/harness/sandbox/`): a container exposing a small HTTP API (run a command,
  read/write/edit a file, drive a headless browser, fetch pages). One per task, created by `DockerSandboxBackend`
  (`--docker`) or `K8sSandboxBackend` (`--kubeconfig`), or reused with `--sandbox-url`. The harness refuses a sandbox
  that can reach cloud credentials (`SandboxClient.assert_sealed`) before the model sees it.
  `LIVEBENCH_ALLOW_UNSEALED_SANDBOX` skips that check only together with `--sandbox-url`, and is recorded in every
  result row. Coding and long_agentic grade in a separate `grader` sandbox; `--sandbox-url` cannot create one and falls
  back to a fresh directory in the task's own sandbox, which a process the model left running could watch.
- **Loop** (`loop.py`): one static system prompt, one fixed tool inventory, one tool call per turn, an iteration cap the
  model is told about, deterministic observation masking (200k-token trigger, 235k ceiling), no summarising by a second
  model. `--context-ceiling N` moves the ceiling for the whole run (the mask trigger and truncation target keep their
  ratio); it is recorded in `manifest.json`, so runs made under different ceilings are never compared by accident.
  Models that cannot take client-side history edits apply the same policy server-side: `server_context_editing`
  (Anthropic context editing) and `server_compaction` (OpenAI compaction at the mask trigger).
  `--count-replayed-thoughts` (opt-in) counts each replayed Gemini turn at what Google bills for it and keeps each
  request under 85% of the 1,048,576-token prompt limit.
- **Model** (`llm/`, `config.py`): litellm, pinned (`constraints.txt`; the run refuses another version unless given
  `--allow-unpinned-litellm REASON`, which is recorded). `--model` takes a registry key (`models/<key>.json`), a path,
  or inline JSON. No silent fallbacks: a run that cannot reach its model ends unmeasured, never scored.
- **Images**: the endpoint says whether the model accepts images (`supports_image_input`); the suite says whether it
  sends any (`Suite.uses_images`).
- **Tools** (`tools/`): bash (isolated or persistent shell, background jobs), batch file read/write/edit, ripgrep, stop,
  the browser tools (`browser_open`, `browser_act`, `browser_read_page`, `submit_answer`), and web search / page
  scraping.
- **Judge** (`judge.py`): reads a run dir and writes `eval.json` (`overall_score` 0-100 over every task,
  `unmeasured`, `abstained_count`, `per_task`). A suite grades each task in `finalize()` while the sandbox is still
  alive, and `Suite.grade_row` reads the row's score.

```bash
python3 -m livebench.harness.run --suite demo --model models/example-openai.json --docker --image livebench-sandbox:dev --judge \
    [--task-id ...] [--concurrency N] [--label <label>] [--out <dir>] [--keep-sandbox]
python3 -m livebench.harness.judge <out>/<suite>/<label>
```

A run dir `<out>/<suite>/<label>/` holds `manifest.json` (suite, label, model record, image, tasks, litellm version,
context ceiling), `results.jsonl` (one row per task: `task_id`, `task_type`, `finish_reason`, `duration`, `error`,
`score`, `provenance`, and the suite's own fields), per task `transcript.jsonl` (the event stream, with `usage` per
assistant turn) and `messages.json` (exactly what was sent to the model), and `eval.json` when judged.

A reply with no tool call ends the task (`assistant_text`, or `empty_response` when it carries no text either), after
the suite's `bare_text_reprompts` nudges. A reply the provider cut at the output cap (`finish_reason` `length`, no tool
call) is not the model stopping: the loop nudges it once per cut streak (`LENGTH_CUT_NUDGE`); a second cut in a row ends
the task, and `LoopStats.length_cuts` counts them.

**Faults are retried; what stays unmeasured scores 0.** This is the LiveBench board's rule. A task whose row ends in
`error` or `env_fault` (the sandbox died, the grader printed nothing, the provider never answered) says nothing about
the model, so `run` reruns it once on a fresh sandbox (`--fault-retries`, default 1); the faulted attempt's files move to
`<task_id>.attempt1/` and its row stays in `results.jsonl`. A model's fair miss is never rerun. The judge takes each
task's first attempt that did not fault. A task still unmeasured after that (every attempt faulted, or the grader
abstained) scores 0 in `overall_score` and is listed in `unmeasured`.
