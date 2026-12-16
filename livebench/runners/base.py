"""Suite interface + task loading: tasks/<category>/<task>/records.jsonl (one directory per task)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from livebench.harness.loop import LoopStats
from livebench.harness.sandbox.client import SandboxClient
from livebench.harness.tools.base import Tool


@dataclass
class TaskRecord:
    task_id: str
    task_type: str
    request: str
    category: Optional[str] = None
    eval: Optional[dict] = None
    doc_infos: list[dict] = field(default_factory=list)
    raw: dict = field(default_factory=dict)
    # Every user message in order. Single-turn tasks have one; a multi-turn chain (coding has
    # seven) has the follow-ups the run must send after each preceding turn terminates. `request` is
    # turns[0], so a suite that ignores `turns` runs the first turn only.
    turns: list[str] = field(default_factory=list)
    # The records.jsonl the record was read from (None for a record built in code). A suite resolves files the
    # record names relative to it (research seeds: <category root>/<seed_files_dir>), so a bank kept outside tasks/
    # finds its own seeds.
    source: Optional[Path] = None

    @classmethod
    def from_json(cls, rec: dict, task_type: str) -> 'TaskRecord':
        history = rec.get('history')
        request = rec.get('request')
        doc_infos: list[dict] = []
        turns: list[str] = []
        if history:
            if isinstance(history, str):
                history = json.loads(history)
            first = history[0]
            request = request or first.get('event_msg') or ''
            for ev in history:
                if ev.get('event_type') == 'user' and (ev.get('event_msg') or '').strip():
                    turns.append(ev['event_msg'])
                for d in (ev.get('additional_context') or {}).get('doc_infos') or []:
                    doc_infos.append(d)
        if not turns and request:
            turns = [request]
        ev = rec.get('eval')
        if isinstance(ev, str):
            ev = json.loads(ev)
        return cls(task_id=rec['task_id'], task_type=task_type, request=request or '', category=rec.get('category'),
                   eval=ev, doc_infos=doc_infos, raw=rec, turns=turns)


def task_files(path: Path) -> list[Path]:
    """The records files a --task-file / Suite.task_file value names: the file itself, a task dir's records.jsonl, or
    the <task>/records.jsonl files of a category dir (sorted by task dir)."""
    if path.is_dir():
        own = path / 'records.jsonl'
        if own.is_file():
            return [own]
        return sorted(path.glob('*/records.jsonl'))
    return [path]


def category_root(task: TaskRecord, default: Path) -> Path:
    """The category directory a record was loaded from: the nearest ancestor of task.source whose parent is a `tasks` dir
    (tasks/<cat>), else the directory holding the task dirs (a bank kept
    elsewhere). Seed dirs (`<task>/seeds`, `_shared/...`) resolve against it. Falls back to `default` for a record built in
    memory."""
    if task.source is not None:
        src = task.source.resolve()
        for d in src.parents:
            if d.parent.name == 'tasks':
                return d
        return src.parent.parent if src.parent.name == task.task_id else src.parent
    return default



def is_fault_row(row: dict) -> bool:
    """A row that ended in a harness, sandbox or provider fault (`error`, `env_fault`): it says nothing about the model.
    `livebench.harness.run` retries such a task, and the judge passes the row over for a valid attempt."""
    return row.get('finish_reason') in ('error', 'env_fault') or bool(row.get('env_fault'))

class Suite:
    task_type: str = ''
    task_file: str = ''
    iteration_limit: int = 100
    # Whether this suite sends images (screenshots, image reads) to a model that accepts them. Turning it on also
    # changes the file-read tool's description. The effective flag is `model.supports_image_input and suite.uses_images`.
    uses_images: bool = False
    wrap_up_at: Optional[int] = None
    bare_text_reprompts: int = 0            # >0: nudge a bare-text (no-tool) turn to call `stop` or continue, instead of ending the run
    bare_text_nudge: Optional[str] = None   # the nudge's wording when the suite's finishing tool is not `stop` (coding: submit_fix)
    # Environment variable naming the sandbox image this suite's pods run. A suite whose tasks need
    # a purpose-built image (a frozen repository with its test dependencies) overrides this, so the
    # image is pinned per-suite rather than globally.
    image_env: str = 'LIVEBENCH_SANDBOX_IMAGE'
    # Extra container ports this suite needs published on the node, as {name: container_port}. The
    # runner allocates a host port for each and puts the externally reachable URLs in
    # ctx['published'], keyed by the same names. Only a suite whose server must be reached from
    # OUTSIDE the pod needs this: app serves the built app for a judge that drives it from
    # the runner, while browser's model browses its fixture over loopback in the same pod and
    # publishes nothing. Port names are k8s IANA_SVC_NAME: <=15 chars, lowercase alphanumeric and '-'.
    publish_ports: dict = {}
    # True if the suite's tasks need the per-pod Postgres the packaged Job carries. browser's
    # fixtures and app's apps both do; the rest do not and should not pay for it.
    needs_fixture_db: bool = False
    # Scheduling requests for this suite's sandbox pod, overriding SandboxSpec's defaults (cpu 250m,
    # memory 2.5Gi). Only REQUESTS may be overridden: they decide how many pods the node packs, not
    # what a task sees. Limits stay SandboxSpec's, since the memory limit is
    # the OOM line and changing it would run the suite in a different sandbox than other runs do. Set
    # a request at or above the suite's observed peak: under memory pressure the kubelet evicts pods
    # that exceed their request first, and an evicted pod ends its task mid-run.
    sandbox_requests: dict = {}
    SANDBOX_REQUEST_KEYS = ('cpu', 'memory_request')
    # May run.py --resume continue a task of this suite from its checkpoint? A checkpoint holds the loop and ctx; a
    # suite that keeps state between tool calls anywhere else (on the suite object, in a module global) must set this
    # False, or a resumed run would continue with that state reset. ctx values that are not JSON (a
    # client object) disable the checkpoint by themselves, at save time.
    resumable: bool = True

    def iteration_limit_for(self, task: TaskRecord) -> int:
        """Per-task turn budget. Defaults to the suite-wide limit; a suite whose tasks are not
        uniform overrides it (design folds three product loops whose budgets differ:
        ppt 100, pdf 128, doc 100). The limit is RENDERED INTO the system prompt, so a suite-wide
        value would change the prompt text as well as the budget."""
        return self.iteration_limit

    def wrap_up_at_for(self, task: TaskRecord) -> Optional[int]:
        """The iteration at which the wrap-up message is sent. Defaults to the suite-wide `wrap_up_at`; a suite whose
        tasks carry their own budget (coding) overrides it together with `iteration_limit_for`."""
        return self.wrap_up_at

    def wrap_up_text_for(self, task: TaskRecord) -> Optional[str]:
        """The wrap-up message's wording; None keeps the loop's default (harness.loop.DEFAULT_WRAP_UP_TEXT)."""
        return None

    def turn_wall_limit_for(self, task: TaskRecord) -> Optional[int]:
        """Opt-in per-turn wall-time limit in seconds (AgentLoop.turn_wall_limit_s); None, the default, is no limit."""
        return None

    def fresh_context_for(self, task: TaskRecord) -> bool:
        """Opt-in per task (`fresh_context_per_turn: true` in its record): every follow-up turn starts
        a new conversation with only the system prompt and that turn's message; the sandbox persists.
        Off by default, so every existing task keeps one continuous conversation."""
        return bool(task.raw.get('fresh_context_per_turn', False))

    def load_tasks(self, repo_root: Path, task_file: str = '') -> list[TaskRecord]:
        """`task_file` overrides `self.task_file` for this call only. Either names one records file (a
        task's tasks/<category>/<task>/records.jsonl, a retired bank, an authoring override) or a DIRECTORY: a
        category root (tasks/<category>) loads every <task>/records.jsonl under it in task-dir order, and a task dir
        loads its own records.jsonl. A suite whose tasks come in REVISIONS reads each in turn without
        mutating itself. Records with `enabled: false` are skipped."""
        if not (task_file or self.task_file):
            raise ValueError(f'{self.task_type} has no default task bank: pass --task-file')
        path = repo_root / (task_file or self.task_file)
        files = task_files(path)
        if not files:
            raise FileNotFoundError(f'{self.task_type}: no records under {path}')
        tasks = []
        for f in files:
            for line in f.read_text(encoding='utf-8').splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get('enabled') is False:
                    continue
                t = TaskRecord.from_json(rec, self.task_type)
                t.source = f
                tasks.append(t)
        return tasks

    # --- hooks a suite implements ---
    def system_prompt(self, task: TaskRecord, ctx: dict) -> str:
        raise NotImplementedError

    def tools(self, sandbox: SandboxClient, ctx: dict) -> list[Tool]:
        raise NotImplementedError

    def setup(self, sandbox: SandboxClient, task: TaskRecord, ctx: dict):
        pass

    def preflight(self) -> Optional[str]:
        """What this suite is missing on the runner before any task starts (a grader's API key, a search provider), as a
        message, or None. `run` refuses to start on a message: without it every task would end unmeasured and score 0."""
        return None

    def resume(self, sandbox: SandboxClient, task: TaskRecord, ctx: dict):
        """Called instead of setup() when run.py --resume continues a task on its live pod. A suite that keeps runtime
        handles in ctx under '_'-prefixed keys overrides this to rebuild them from the restored ctx; the checkpoint
        then leaves those keys out (livebench/harness/run.py Checkpointer). The default rebuilds nothing."""

    def user_message(self, task: TaskRecord, ctx: dict) -> str:
        return task.request

    def side_sandboxes(self, task) -> list[str]:
        """Roles of extra sandboxes livebench/harness/run.py opens next to the task's own (same spec, never reachable by the
        model), as ctx['_side_sandboxes'][role] = (SandboxClient, pod name). Default none."""
        return []

    def on_turn_boundary(self, sandbox, task, ctx, stats, completed_turn, next_turn):
        """Run after one turn ends and before the next user message is sent.

        ``ctx['turn_index']`` still names ``completed_turn`` while this hook runs. The runner advances
        it only after the hook succeeds, so a suite can snapshot a stage or reveal the next stage
        without inferring phase from submit-call count. Single-turn suites never call this hook.
        """

    def on_partial_turn_boundary(self, sandbox, task, ctx, stats, completed_turn, next_turn):
        """Commit a diagnostic cut without claiming or delivering the next turn.

        Suites without staged candidate-visible inputs use their ordinary boundary hook. A suite
        that reveals future inputs at a normal boundary must override this hook and suppress them.
        """
        self.on_turn_boundary(sandbox, task, ctx, stats, completed_turn, next_turn)

    def finalize(self, sandbox: SandboxClient, task: TaskRecord, ctx: dict, stats: LoopStats):
        pass

    def result_row(self, task: TaskRecord, ctx: dict, stats: LoopStats, transcript_path: Optional[Path]) -> dict:
        raise NotImplementedError

    def grade_row(self, row: dict) -> Optional[float]:
        """The task's score in [0, 1] from its result row, or None when it is unmeasured (an env_fault, a grader that
        could not run). `run.py --judge` calls this for every row after generation and writes eval.json
        (livebench/harness/judge.py). The default reads the `score` a suite put in the row during finalize(); a suite whose
        grading runs off the sandbox (an LLM rubric over the deliverable) overrides this instead."""
        if is_fault_row(row):
            return None
        score = row.get('score')
        return None if score is None else float(score)


def get_suite(name: str) -> Suite:
    """A suite by name: `demo` is livebench/runners/demo.py's SUITE; `package.module:ClassName` loads any importable suite, so a
    suite can live in its own repository (keep its own tasks and graders there) and still run on this harness."""
    import importlib
    if ':' in name:
        mod, _, cls = name.partition(':')
        return getattr(importlib.import_module(mod), cls)()
    if not name.isidentifier():
        raise ValueError(f'unknown suite {name!r}')
    try:
        mod = importlib.import_module(f'livebench.runners.{name}')
    except ModuleNotFoundError as e:
        if e.name == f'livebench.runners.{name}':
            raise ValueError(f'unknown suite {name!r}: no livebench/runners/{name}.py') from e
        raise
    suite = getattr(mod, 'SUITE', None)
    if suite is None:
        raise ValueError(f'livebench/runners/{name}.py defines no SUITE')
    return suite() if isinstance(suite, type) else suite
