"""cli_longitudinal: a multi-turn command-line project graded by what an unattended scheduler makes of it.

The model works in a workspace in the sandbox for several turns (one client message per turn). Between turns, and once
after the last turn, a TASK DRIVER plays the world: it runs the model's program the way the task's scheduler would
(inside the sandbox, as the sandbox user, with the model's code as it stands), copies the outputs out of the sandbox
and freezes them RUNNER-side, and delivers the next turn's inputs. At the final boundary it grades the frozen outputs
against ground truth that never enters the sandbox.

The suite is generic; everything task-specific lives in the driver, a Python module the task record names (a path in
this repository, sha-pinned), loaded runner-side and never from the sandbox. A task directory under
tasks/long_agentic/<task>/ holds:

  records.jsonl   {"task_id", "history" (the client messages, in order),
                   "cli_longitudinal": {"workspace": "{home}/<dir>", "seed_archive": {"name", "sha256"},
                                        "setup_commands": [...], "driver": "livebench/judges/<task>/driver.py",
                                        "driver_fingerprint": "<sha256 prefix>", "iteration_limit": 400 (optional)},
                   "eval_files": {"<name>": {"path": "<file in the task dir>", "sha256": "..."}}}
  <eval files>    the seed archive (unpacked into the workspace at setup) and the driver's hidden files (ground truth)

Driver contract (module-level functions):

    setup(env: DriverEnv)  optional, after the workspace is seeded
    resume(env: DriverEnv) optional, when a run resumes on its live sandbox
    boundary(env: DriverEnv, round: int, final: bool, reveal: bool) -> dict
        Run the world for the boundary after turn `round`. `reveal` is False at a diagnostic partial cut: the driver
        must not deliver next-turn inputs then. Returns the phase result (written to boundaries/phase-N/result.json):
        {"status": "measured" | "application_failure", "score": float | None (final only), ...}.

The driver keeps its own state under env.work_dir (runner-side, inside the run directory, never visible to the model).
A driver crash is the harness's fault: the row is an env_fault (unmeasured), never a 0.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import math
import os
import shlex
import shutil
import threading
import time
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional

from livebench.harness.loop import LoopStats
from livebench.harness.sandbox.client import SandboxClient
from livebench.harness.tools.base import Tool
from livebench.harness.tools.bash import BashTool
from livebench.harness.tools.files import BatchFileReadTool, BatchFileStrReplaceTool, BatchFileWriteTool, GrepTool
from livebench.harness.tools.stop import StopTool
from livebench.runners.base import Suite, TaskRecord
from livebench.runners.sandbox_io import push_files, read_file

TASK_TYPE = 'cli_longitudinal'
PROMPT_VERSION = 'v1'
REPO_ROOT = Path(__file__).resolve().parents[2]
SANDBOX_HOME = os.environ.get('LIVEBENCH_SANDBOX_HOME', '/home/ubuntu')
ITERATION_LIMIT = 400   # per turn
RC_MARK = '__LB_RC='


def wrap_up_for(limit: int) -> int:
    """The wind-down nudge for a per-turn budget: the last tenth of it (400 -> 360)."""
    return limit - math.ceil(limit / 10)


SYSTEM_PROMPT = """You are a software engineer working for a client on a project that runs over several months. Messages from the client arrive one at a time, each some weeks after the last.

Each message from the client carries its date; that is the date it is when you receive it.

# The workspace
- Your workspace is {workspace}. Everything the client gives you is there, and the client's scheduler runs your program from there: its working directory is {workspace}, and {workspace} is first on its PATH.
- Between messages, time passes: the scheduler runs on its dates with no one watching, and new files may arrive in the workspace. What it does with your program is what the client sees.

# Working
- Do not ask clarifying questions, and do not stop to ask whether to continue -- nobody is there to answer. Where the brief is ambiguous, make the call a careful engineer would make and say so.
- When you have finished what the current message asks, call stop with a short note to the client. That ends your work until the next message.
- You have at most {iteration_limit} tool calls per message, and you will be told when you are close to the end."""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _spec(task: TaskRecord) -> dict:
    spec = task.raw.get('cli_longitudinal')
    if not isinstance(spec, dict) or not spec.get('workspace') or not spec.get('driver'):
        raise ValueError(f'{task.task_id}: task record has no cli_longitudinal.{{workspace,driver}}')
    return spec


def _workspace(task: TaskRecord) -> str:
    return _spec(task)['workspace'].replace('{home}', SANDBOX_HOME)


@dataclass
class DriverEnv:
    """What a driver may touch. The sandbox is the model's machine; work_dir is the runner's and is never visible to
    the model."""
    sandbox: SandboxClient
    task: TaskRecord
    workspace: str
    work_dir: Path
    run_id: str
    sandbox_path: str
    eval_files: dict = field(default_factory=dict)
    _cache: dict = field(default_factory=dict)
    _sides: dict = field(default_factory=dict)

    def side(self, role: str) -> Optional['DriverEnv']:
        """The task's side sandbox `role` as a DriverEnv on that machine (never reachable by the model), or None."""
        if role not in self._sides:
            return None
        client, _pod = self._sides[role]
        return replace(self, sandbox=client, _sides={})

    @property
    def cache_dir(self) -> Path:
        """Runner-side scratch OUTSIDE the run directory, so ground truth is never copied into results."""
        root = Path(os.environ.get('LIVEBENCH_CACHE_DIR') or Path.home() / '.cache' / 'livebench')
        return root / 'cli_longitudinal' / self.task.task_id / self.run_id

    def fetch(self, name: str) -> Path:
        """An eval file's local path, after checking it against the record's sha256."""
        if name not in self._cache:
            ent = self.eval_files.get(name)
            if not isinstance(ent, dict) or not ent.get('path'):
                raise KeyError(f'{self.task.task_id}: no eval file {name!r}')
            path = (self.task.source.parent / ent['path']).resolve()
            if ent.get('sha256') and _sha256(path) != ent['sha256']:
                raise RuntimeError(f'{self.task.task_id}: eval file {name} does not match its pinned sha256')
            self._cache[name] = path
        return self._cache[name]

    def sh(self, command: str, timeout: int = 600) -> tuple[Optional[int], str]:
        """Run a command in the sandbox; returns (exit code, combined output). rc None = the marker never came back."""
        res = self.sandbox.execute_command(f'{{ {command} ; }} 2>&1; echo "{RC_MARK}$?"', timeout=timeout)
        out = (res.get('output') or '') + (res.get('error') or '')
        rc = None
        i = out.rfind(RC_MARK)
        if i >= 0:
            tail = out[i + len(RC_MARK):].split()
            rc = int(tail[0]) if tail and tail[0].lstrip('-').isdigit() else None
            out = out[:i]
        return rc, out

    def pull_dir(self, remote_dir: str, label: str, max_bytes: int = 2 << 30) -> dict:
        """Tar a sandbox directory and copy the archive runner-side (into work_dir/pulled/<label>.tgz).

        Returns {'archive': Path | None, 'bytes': int, 'sha256': str | None, 'missing': bool, 'error': str | None}."""
        tmp = f'/tmp/.lb_pull_{uuid.uuid4().hex}.tgz'
        d = shlex.quote(remote_dir)
        rc, out = self.sh(f'rm -f {tmp}; if [ -d {d} ]; then tar -C {d} -czf {tmp} . ; echo PRESENT; '
                          f'else tar -czf {tmp} -T /dev/null; echo MISSING; fi; stat -c SIZE=%s {tmp}', timeout=900)
        missing = 'MISSING' in out
        try:
            if rc != 0:
                return {'archive': None, 'bytes': 0, 'sha256': None, 'missing': missing,
                        'error': f'pull {remote_dir} rc={rc}: {out[-400:]}'}
            data = read_file(self.sandbox, tmp, max_bytes)
            if data is None:
                return {'archive': None, 'bytes': 0, 'sha256': None, 'missing': missing,
                        'error': f'pull {remote_dir}: archive unreadable or over {max_bytes} bytes'}
        finally:
            self.sh(f'rm -f {tmp}', timeout=60)
        local = self.work_dir / 'pulled' / f'{label}.tgz'
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(data)
        return {'archive': local, 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest(), 'missing': missing,
                'error': None}


def _load_driver(path: Path):
    spec = importlib.util.spec_from_file_location(f'cli_driver_{path.parent.name}_{path.stem}', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not callable(getattr(mod, 'boundary', None)):
        raise ValueError(f'{path}: driver has no boundary()')
    return mod


class CliLongitudinalSuite(Suite):
    task_type = TASK_TYPE
    task_file = 'tasks/long_agentic'

    def load_tasks(self, repo_root: Path, task_file: str = '') -> list[TaskRecord]:
        # The long agentic directory holds both kinds of task; the CLI ones carry a `cli_longitudinal` block.
        return [t for t in super().load_tasks(repo_root, task_file) if t.raw.get('cli_longitudinal')]
    iteration_limit = ITERATION_LIMIT
    # As scored: a whole core and 6Gi reserved (the model's program and the driver's replays run side by side). The memory
    # LIMIT stays the run's default.
    sandbox_requests = {'cpu': '1', 'memory_request': '6Gi'}
    # One suite instance can serve several tasks concurrently, so the per-task wind-down point is thread-local: setup()
    # sets it in the task's own thread, and run.py reads `wrap_up_at` after setup in that same thread.
    _task_local = threading.local()

    @property
    def wrap_up_at(self) -> int:
        return getattr(self._task_local, 'wrap_up_at', wrap_up_for(ITERATION_LIMIT))

    def iteration_limit_for(self, task: TaskRecord) -> int:
        limit = _spec(task).get('iteration_limit', self.iteration_limit)
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 10:
            raise ValueError(f'{task.task_id}: cli_longitudinal.iteration_limit must be an int >= 10, got {limit!r}')
        return limit

    def side_sandboxes(self, task: TaskRecord) -> list[str]:
        return ['grader'] if _spec(task).get('side_grader') else []

    def system_prompt(self, task: TaskRecord, ctx: dict) -> str:
        return SYSTEM_PROMPT.format(workspace=_workspace(task), iteration_limit=self.iteration_limit_for(task))

    def tools(self, sandbox: SandboxClient, ctx: dict) -> list[Tool]:
        return [BashTool(sandbox, ctx), BatchFileReadTool(sandbox, ctx), BatchFileWriteTool(sandbox, ctx),
                BatchFileStrReplaceTool(sandbox, ctx), GrepTool(sandbox, ctx), StopTool(sandbox, ctx)]

    def user_message(self, task: TaskRecord, ctx: dict) -> str:
        return task.request

    # --- staging -------------------------------------------------------------------------------
    def _driver_env(self, sandbox: SandboxClient, task: TaskRecord, ctx: dict) -> DriverEnv:
        work_dir = Path(ctx['out_dir']) / task.task_id / 'driver_work'
        work_dir.mkdir(parents=True, exist_ok=True)
        return DriverEnv(sandbox=sandbox, task=task, workspace=_workspace(task), work_dir=work_dir,
                         run_id=ctx['run_id'], sandbox_path=ctx.get('sandbox_path', ''),
                         eval_files=task.raw.get('eval_files') or {}, _sides=dict(ctx.get('_side_sandboxes') or {}))

    def _driver_path(self, task: TaskRecord) -> Path:
        spec = _spec(task)
        path = (REPO_ROOT / spec['driver']).resolve()
        if REPO_ROOT not in path.parents:
            raise ValueError(f'{task.task_id}: driver {spec["driver"]} is outside the repository')
        return path

    def setup(self, sandbox: SandboxClient, task: TaskRecord, ctx: dict):
        spec = _spec(task)
        self._task_local.wrap_up_at = wrap_up_for(self.iteration_limit_for(task))
        ws = _workspace(task)
        env = self._driver_env(sandbox, task, ctx)
        seed = spec.get('seed_archive') or {}
        if seed:
            data = env.fetch(seed['name']).read_bytes()
            tmp_dir = f'/tmp/.lb_seed_{uuid.uuid4().hex}'
            push_files(sandbox, {'seed.tgz': data}, tmp_dir)
            rc, out = env.sh(f'rm -rf {shlex.quote(ws)} && mkdir -p {shlex.quote(ws)} && sha256sum {tmp_dir}/seed.tgz '
                             f'&& tar -xzf {tmp_dir}/seed.tgz -C {shlex.quote(ws)} && rm -rf {tmp_dir}', timeout=900)
            got = (out.split() or [''])[0]
            if rc != 0 or (seed.get('sha256') and got != seed['sha256']):
                raise RuntimeError(f'{task.task_id}: seed archive staging failed rc={rc} sha={got[:12]}: {out[-300:]}')
            ctx['seed_archive_sha256'] = got
        for cmd in spec.get('setup_commands') or []:
            rc, out = env.sh(cmd, timeout=900)
            if rc != 0:
                raise RuntimeError(f'{task.task_id}: setup command failed rc={rc}: {cmd}: {out[-300:]}')
        # The PATH the model's own shell sees, captured before the model acts: the scheduler runs with this PATH
        # (behind the workspace), so it finds the same interpreter the model tested with.
        _rc, out = env.sh('echo "$PATH"', timeout=60)
        ctx['sandbox_path'] = out.strip().splitlines()[-1] if out.strip() else '/usr/local/bin:/usr/bin:/bin'
        env.sandbox_path = ctx['sandbox_path']
        driver_path = self._driver_path(task)
        ctx['driver_sha256'] = _sha256(driver_path)
        want = spec.get('driver_fingerprint')
        if want and not ctx['driver_sha256'].startswith(want):
            raise RuntimeError(f'{task.task_id}: {spec["driver"]} is sha {ctx["driver_sha256"][:12]}, the record pins '
                               f'{want}: a changed driver needs a new fingerprint (and a re-validation)')
        ctx['_cli_env'] = env
        ctx['_cli_driver'] = _load_driver(driver_path)
        ctx['cli_phases'] = {}
        if callable(getattr(ctx['_cli_driver'], 'setup', None)):
            ctx['_cli_driver'].setup(env)
        logging.info(f'[{task.task_id}] cli_longitudinal staged {ws}; driver sha {ctx["driver_sha256"][:12]}')

    def resume(self, sandbox: SandboxClient, task: TaskRecord, ctx: dict):
        """Rebuild the driver handles on the live sandbox of a resumed task; nothing is re-staged. The driver must be
        byte-identical to the one the task started with."""
        self._task_local.wrap_up_at = wrap_up_for(self.iteration_limit_for(task))
        env = self._driver_env(sandbox, task, ctx)
        driver_path = self._driver_path(task)
        sha = _sha256(driver_path)
        if sha != ctx.get('driver_sha256'):
            raise RuntimeError(f'{task.task_id}: driver is sha {sha[:12]} now, {str(ctx.get("driver_sha256"))[:12]} when '
                               f'the task started: not resuming a task under a different driver')
        ctx['_cli_env'] = env
        ctx['_cli_driver'] = _load_driver(driver_path)
        if callable(getattr(ctx['_cli_driver'], 'resume', None)):
            ctx['_cli_driver'].resume(env)

    # --- boundaries ----------------------------------------------------------------------------
    def _phase(self, task: TaskRecord, ctx: dict, rnd: int, final: bool, reveal: bool) -> dict:
        phase_dir = Path(ctx['out_dir']) / task.task_id / 'boundaries' / f'phase-{rnd}'
        phase_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        try:
            result = ctx['_cli_driver'].boundary(ctx['_cli_env'], rnd, final, reveal)
        except Exception as e:
            # A driver crash is the harness's fault, never the model's: the phase is UNMEASURED.
            logging.exception(f'[{task.task_id}] driver crashed at phase {rnd}')
            ctx['env_fault'] = f'driver crashed at phase {rnd}: {type(e).__name__}: {e}'
            result = {'status': 'driver_error', 'error': ctx['env_fault']}
        result = {'schema_version': 1, 'task_id': task.task_id, 'round': rnd, 'final': final, 'reveal': reveal,
                  'driver_sha256': ctx.get('driver_sha256'), 'wall_s': round(time.time() - t0, 1), **result}
        (phase_dir / 'result.json').write_text(json.dumps(result, indent=1, default=str))
        ctx['cli_phases'][str(rnd)] = {k: result.get(k) for k in ('status', 'score', 'wall_s', 'final')}
        logging.info(f'[{task.task_id}] phase-{rnd} {result.get("status")} score={result.get("score")} {result["wall_s"]}s')
        return result

    def on_turn_boundary(self, sandbox, task, ctx, stats, completed_turn, next_turn):
        self._phase(task, ctx, completed_turn, final=False, reveal=True)

    def on_partial_turn_boundary(self, sandbox, task, ctx, stats, completed_turn, next_turn):
        self._phase(task, ctx, completed_turn, final=False, reveal=False)

    def finalize(self, sandbox: SandboxClient, task: TaskRecord, ctx: dict, stats: LoopStats):
        n = len(task.turns)
        if ctx.get('stopped_after_turn') is not None or ctx.get('turns_completed') != n:
            logging.warning(f'[{task.task_id}] not all {n} turns completed; final phase not run')
            return
        if ctx.get('env_fault'):
            return
        try:
            res = self._phase(task, ctx, n, final=True, reveal=False)
        finally:
            shutil.rmtree(ctx['_cli_env'].cache_dir, ignore_errors=True)
        if res.get('status') == 'measured':
            ctx['score'] = res.get('score')
            ctx['grade'] = {k: res.get(k) for k in ('score', 'items', 'gates', 'cap', 'raw', 'guard', 'h1')}

    def result_row(self, task: TaskRecord, ctx: dict, stats: LoopStats, transcript_path: Optional[Path]) -> dict:
        if stats.finish_reason == 'error' and not ctx.get('env_fault'):
            ctx['env_fault'] = f'harness error: {stats.error or "unknown"}'
        return {
            'task_id': task.task_id, 'task_type': TASK_TYPE,
            'score': ctx.get('score'), 'grade_detail': ctx.get('grade'), 'env_fault': ctx.get('env_fault'),
            'stop_message': ctx.get('stop_message'),
            'finish_reason': 'env_fault' if ctx.get('env_fault') and stats.finish_reason != 'error' else stats.finish_reason,
            'duration': stats.duration, 'error': stats.error,
            'metrics': {'iterations': stats.iterations, 'tool_calls': len(stats.tool_calls), 'llm_calls': stats.llm_calls,
                        'turns_sent': ctx.get('turns_sent'), 'phases': ctx.get('cli_phases')},
            'provenance': {'prompt_version': PROMPT_VERSION, 'iteration_limit': self.iteration_limit_for(task),
                           'driver_sha256': ctx.get('driver_sha256'), 'seed_archive_sha256': ctx.get('seed_archive_sha256'),
                           'turns_expected': ctx.get('turns_expected'), **ctx.get('provenance', {})},
        }


SUITE = CliLongitudinalSuite
