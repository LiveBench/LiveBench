"""Run a suite against a model: one sandbox pod per task, results.jsonl + transcripts in the run dir.

  python -m livebench.harness.run --suite demo --model models/example-openai.json --docker --image livebench-sandbox:dev --judge
  python -m livebench.harness.run --suite demo --model <key>[#<endpoint>] --kubeconfig ~/.kube/config --image <repo>@sha256:... --judge
"""
from __future__ import annotations

import argparse
import datetime
import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from livebench.harness import litellm_pin
from livebench.harness.config import ModelConfig, RunConfig
from livebench.harness.llm.litellm_model import LitellmModel
from livebench.harness.loop import (CONTEXT_ESTIMATOR_VERSION, DEFAULT_WRAP_UP_TEXT, GEMINI_PROMPT_WINDOW, AgentLoop, LoopStats, budget_for,
                                    fallback_turns)
from livebench.harness.sandbox.client import SandboxClient
from livebench.harness.sandbox.docker_backend import DockerSandboxBackend
from livebench.harness.sandbox.k8s_backend import K8sSandboxBackend, SandboxSpec
from livebench.runners.base import Suite, TaskRecord, get_suite, is_fault_row

REPO_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = 'checkpoint.json'
# Exit codes a scheduler can act on.
RC_SUSPENDED = 75        # a provider outage outlived chat()'s retry budget: sandbox kept, checkpoint kept, relaunch with --resume
RC_NOT_RESUMABLE = 3     # --resume found no usable checkpoint or no live sandbox: nothing was touched, rerun from scratch
RC_UNPINNED_LITELLM = 4  # the installed litellm is not constraints.txt's pin and no --allow-unpinned-litellm was given
# Pinned sandbox image (registry/repo@sha256:...); set $LIVEBENCH_SANDBOX_IMAGE or pass --image.
DEFAULT_IMAGE = os.environ.get('LIVEBENCH_SANDBOX_IMAGE', '')
# Set to a reason to skip the credential-seal check in attached mode (--sandbox-url) only. For tests on a dev host.
ALLOW_UNSEALED_ENV = 'LIVEBENCH_ALLOW_UNSEALED_SANDBOX'


def sandbox_requests(suite) -> dict:
    """the suite's sandbox_requests, refusing any key that is not a request (a typo would otherwise be a TypeError
    deep in SandboxSpec, and a limit would change the sandbox the suite runs in)."""
    bad = set(suite.sandbox_requests) - set(suite.SANDBOX_REQUEST_KEYS)
    if bad:
        raise ValueError(f'{type(suite).__name__}.sandbox_requests: {sorted(bad)} not in {suite.SANDBOX_REQUEST_KEYS}')
    return dict(suite.sandbox_requests)


def sandbox_limits(cfg) -> dict:
    """the run's --sandbox-memory-limit as SandboxSpec kwargs; empty keeps the default."""
    return {'memory_limit': cfg.sandbox_memory_limit} if cfg.sandbox_memory_limit else {}


SIDE_READY_S = 240   # a side sandbox uses the image the task's pod already pulled; past this it is deleted, never left Pending


def sandbox_spec(cfg, suite, task: TaskRecord, role: str | None = None) -> SandboxSpec:
    """The task's sandbox. A side sandbox (`role`, Suite.side_sandboxes) is the same machine -- image, cpu and memory
    requests, memory limit -- labelled with its role, without published ports or a fixture db (nothing reaches it from
    outside, and the model never does)."""
    labels = {'task': task.task_id[:60], 'run': cfg.run_label[:60], **({'role': role} if role else {})}
    return SandboxSpec(image=cfg.sandbox_image, labels=labels, publish_ports={} if role else suite.publish_ports,
                       fixture_db=False if role else suite.needs_fixture_db, **sandbox_requests(suite), **sandbox_limits(cfg))


def open_side_sandboxes(backend, cfg, suite, task: TaskRecord, ctx: dict, handles: list) -> None:
    """Create the task's side sandboxes (a grader pod a driver grades finished turns in while the model works on the
    next one) right after its own, so a scheduler's launch reservation can cover them. One that is not ready within SIDE_READY_S is deleted (a Pending pod holds every
    later launch on the node) and the task runs without it: the driver grades in the task's sandbox, as before."""
    for role in suite.side_sandboxes(task):
        h = None
        try:
            h = backend.create(sandbox_spec(cfg, suite, task, role), name_prefix=f'{cfg.suite[:12]}-{role[:6]}'.replace('_', '-'),
                               ready_timeout=SIDE_READY_S)
            handles.append(h)
            client = SandboxClient(h.base_url, h.auth_str)
            client.wait_until_ready(timeout=SIDE_READY_S)
        except Exception as e:  # noqa: BLE001 - a side sandbox is an optimisation; the task never depends on it
            logging.warning(f'[{task.task_id}] side sandbox {role} unavailable, the driver grades in the task sandbox: {e}')
            ctx.setdefault('side_sandbox_errors', {})[role] = f'{type(e).__name__}: {str(e)[:300]}'
            if h is not None:
                handles.remove(h)
                try:
                    backend.delete(h)
                except Exception:
                    logging.exception('side sandbox delete failed')
            continue
        ctx.setdefault('_side_sandboxes', {})[role] = (client, h.pod_name)
        ctx.setdefault('side_sandboxes', {})[role] = h.pod_name
        logging.info(f'[{task.task_id}] side sandbox {role}: {h.pod_name}')


def _advance_to_follow_up(suite: Suite, sandbox: SandboxClient, task: TaskRecord, ctx: dict, stats: LoopStats, next_turn: int) -> None:
    completed_turn = ctx.get('turn_index')
    if not isinstance(completed_turn, int) or next_turn != completed_turn + 1:
        raise RuntimeError(f'invalid turn transition: {completed_turn!r} -> {next_turn!r}')
    logging.info(f'[{task.task_id}] turn {completed_turn} ended: grading its boundary')   # can run for most of an hour, silent
    suite.on_turn_boundary(sandbox, task, ctx, stats, completed_turn, next_turn)
    ctx['turns_completed'] = completed_turn
    ctx['turn_index'] = next_turn


def _record_partial_boundary(suite: Suite, sandbox: SandboxClient, task: TaskRecord, ctx: dict,
                             stats: LoopStats, next_turn: int) -> None:
    """Commit a completed turn without claiming that the next turn was entered or delivered."""
    completed_turn = ctx.get('turn_index')
    if not isinstance(completed_turn, int) or next_turn != completed_turn + 1:
        raise RuntimeError(f'invalid partial turn transition: {completed_turn!r} -> {next_turn!r}')
    logging.info(f'[{task.task_id}] turn {completed_turn} ended: grading its boundary')
    suite.on_partial_turn_boundary(sandbox, task, ctx, stats, completed_turn, next_turn)
    ctx['turns_completed'] = completed_turn
    ctx['stopped_after_turn'] = completed_turn


class Suspended(Exception):
    """The task's provider stayed down past chat()'s retry budget; the run can continue from its checkpoint."""


# The provider refused the call because of the run's account (out of balance or quota, key revoked or unauthorised), not
# because of anything the model did. Not retried inside chat(): it does not clear by waiting, it clears when someone
# tops the account up or fixes the key, and the suspended task is then resumed.
ACCOUNT_FAULT_STATUS = {401, 402}
ACCOUNT_FAULT_RE = re.compile(r'insufficient[ _]balance|insufficient[ _]quota|exceeded your current quota|credit balance is '
                              r'too low|payment required|billing (?:hard )?limit|account (?:is )?(?:suspended|deactivated)|'
                              r'invalid[ _]api[ _]key|incorrect api key', re.IGNORECASE)


def is_account_fault(e: BaseException | None) -> bool:
    if e is None:
        return False
    import litellm
    return (isinstance(e, litellm.exceptions.AuthenticationError) or getattr(e, 'status_code', None) in ACCOUNT_FAULT_STATUS
            or bool(ACCOUNT_FAULT_RE.search(str(e))))


def is_provider_fault(e: BaseException | None) -> bool:
    """An LLM-call failure that says nothing about the model: transport, timeout, rate limit, a retryable 5xx, or the
    provider refusing the run's account (balance, quota, key)."""
    from livebench.harness.llm.litellm_model import RETRYABLE_STATUS
    import litellm
    if e is None:
        return False
    kinds = (litellm.exceptions.Timeout, litellm.exceptions.APIConnectionError, litellm.exceptions.RateLimitError,
             litellm.exceptions.ServiceUnavailableError, litellm.exceptions.InternalServerError, litellm.exceptions.BadGatewayError)
    return isinstance(e, kinds) or getattr(e, 'status_code', None) in RETRYABLE_STATUS or is_account_fault(e)


def _to_json(v):
    """JSON-native copy of a ctx value; Paths are tagged so they come back as Paths. Anything else is not resumable."""
    if isinstance(v, Path):
        return {'__path__': str(v)}
    if isinstance(v, dict):
        if not all(isinstance(k, str) for k in v):
            raise TypeError(f'non-string dict key in {list(v)[:3]}')
        return {k: _to_json(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_to_json(x) for x in v]
    if v is None or isinstance(v, (str, int, float, bool)):
        return v
    raise TypeError(f'{type(v).__name__} is not JSON')


def _from_json(v):
    if isinstance(v, dict):
        if set(v) == {'__path__'}:
            return Path(v['__path__'])
        return {k: _from_json(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_from_json(x) for x in v]
    return v


class Checkpointer:
    """Writes <task dir>/checkpoint.json: the loop state, ctx, usage and the sandbox pod name (never its auth string,
    which attach() reads back from the pod). Atomic (tmp + rename). `phase` is where a resume picks up: 'loop' (inside a
    turn), 'boundary' (between turns: not resumable, a half-applied boundary cannot be told apart), 'finalize' (the
    conversation is over, grading is next). A ctx or history that does not round-trip through JSON disables it, with
    one exception: ctx keys starting with '_' are runtime handles (a driver module, a client object) and are left out
    when the suite rebuilds them in Suite.resume(). A suite that does not override resume() keeps the old rule.
    The file is local working state: an orchestrator should never upload it and run_task deletes it when the task ends."""

    def __init__(self, task_dir: Path, suite: Suite, cfg: RunConfig):
        self.path = task_dir / CHECKPOINT
        self.enabled = bool(getattr(suite, 'resumable', True)) and not getattr(cfg, 'sandbox_url', None)
        self.drop_runtime = suite_rebuilds_runtime(suite)
        self.cfg = cfg
        self.ctx = self.loop = self.model = None
        self.phase = 'loop'

    def bind(self, ctx: dict, loop, model) -> None:
        self.ctx, self.loop, self.model = ctx, loop, model

    def save(self, phase: str | None = None) -> None:
        if phase:
            self.phase = phase
        if not self.enabled or not hasattr(self.loop, 'state'):
            return
        try:
            body = json.dumps({'version': 1, 'phase': self.phase, 'saved_at': time.time(), 'task_id': self.ctx['task_id'],
                               'pod': (self.ctx.get('sandbox') or {}).get('pod'), 'model': self.cfg.model.record(),
                               'image': self.cfg.sandbox_image, 'usage': self.model.total_usage,
                               'ctx': _to_json({k: v for k, v in self.ctx.items()
                                                if k != 'out_dir' and not (self.drop_runtime and k.startswith('_'))}),
                               'loop': self.loop.state()},
                              ensure_ascii=False)
        except (TypeError, ValueError) as e:
            # Loud and on the record: a run without checkpoints cannot be suspended or resumed, so a provider fault
            # loses it.
            logging.error(f'[{self.ctx.get("task_id")}] CHECKPOINTS DISABLED for this task (state is not JSON: {e}); '
                          f'a provider fault will lose the run')
            self.ctx.setdefault('provenance', {})['checkpoint'] = f'disabled: {e}'
            self.enabled = False
            self.path.unlink(missing_ok=True)
            return
        tmp = self.path.with_suffix('.tmp')
        tmp.write_text(body, encoding='utf-8')
        os.replace(tmp, self.path)

    def clear(self) -> None:
        self.path.unlink(missing_ok=True)
        self.path.with_suffix('.tmp').unlink(missing_ok=True)


def suite_rebuilds_runtime(suite) -> bool:
    """Does the suite override Suite.resume(), i.e. rebuild its '_'-prefixed ctx handles on a resumed pod?"""
    from livebench.runners.base import Suite as _Base
    return getattr(type(suite), 'resume', _Base.resume) is not _Base.resume


def load_checkpoint(task_dir: Path, cfg: RunConfig) -> dict | None:
    """The task's checkpoint if a resume may continue from it, else None (and why, logged)."""
    path = task_dir / CHECKPOINT
    if not path.exists():
        logging.info(f'{task_dir.name}: no checkpoint')
        return None
    ck = json.loads(path.read_text(encoding='utf-8'))
    why = ('phase is ' + ck['phase'] if ck.get('phase') not in ('loop', 'finalize') else
           'no sandbox pod recorded' if not ck.get('pod') else
           'model config changed' if ck.get('model') != cfg.model.record() else
           'sandbox image changed' if ck.get('image') != cfg.sandbox_image else None)
    if why:
        logging.info(f'{task_dir.name}: checkpoint not resumable: {why}')
        return None
    return ck


def harness_revision() -> dict | None:
    """The harness checkout a row was produced by: its commit and whether it had local edits. None outside a git checkout."""
    repo = REPO_ROOT
    try:
        commit = subprocess.run(['git', '-C', str(repo), 'rev-parse', 'HEAD'], capture_output=True, text=True,
                                timeout=10, check=True).stdout.strip()
        dirty = subprocess.run(['git', '-C', str(repo), 'status', '--porcelain', '--untracked-files=no'],
                               capture_output=True, text=True, timeout=10, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):   # not a git checkout (an sdist, a copy): nothing to record
        return None
    return {'commit': commit, 'dirty': bool(dirty)}


HARNESS_REVISION = harness_revision()


def record_litellm(provenance: dict, lite: dict, resume: bool) -> None:
    """A row's provenance keeps the litellm it started on; a resume on another one (possible only with
    --allow-unpinned-litellm) is recorded next to it as litellm_resumed rather than overwriting it."""
    if not resume or 'litellm' not in provenance:
        provenance['litellm'] = lite
    elif provenance['litellm'] != lite:
        provenance['litellm_resumed'] = lite


def provider_window(model: ModelConfig) -> int:
    """The prompt window the window guard holds requests under (loop.GUARD_FIRE_FRACTION): Gemini only, 0 = no guard."""
    if model.protocol != 'gemini':
        return 0
    return int(model.context_length or GEMINI_PROMPT_WINDOW)


def run_task(cfg: RunConfig, suite: Suite, task: TaskRecord, backend, write_lock: threading.Lock,
             resume: dict | None = None, attempt: int = 1) -> dict | None:
    task_dir = cfg.out_dir / task.task_id
    task_dir.mkdir(parents=True, exist_ok=True)
    transcript_path = task_dir / 'transcript.jsonl'
    transcript_f = transcript_path.open('a' if resume else 'w', encoding='utf-8')
    ckpt = Checkpointer(task_dir, suite, cfg)
    suspended = False

    def transcript_cb(ev: dict):
        transcript_f.write(json.dumps(ev, ensure_ascii=False, default=str) + '\n')
        transcript_f.flush()

    run_id = uuid.uuid4().hex[:12]
    now = datetime.datetime.now(datetime.timezone.utc)
    ctx = _from_json(resume['ctx']) if resume else {'run_id': run_id, 'current_date': now.strftime('%Y-%m-%d'), 'timezone': 'UTC', 'task_id': task.task_id,
           'supports_images': bool(cfg.model.supports_image_input) and suite.uses_images, 'out_dir': cfg.out_dir,
           'model_name': cfg.model.display_name, 'coordinate_grid': cfg.model.coordinate_grid,
           'provenance': {'model': cfg.model.record(), 'sandbox_image': cfg.sandbox_image, 'run_label': cfg.run_label,
                          'harness': HARNESS_REVISION}}
    replayed = getattr(cfg, 'count_replayed_thoughts', False)
    if replayed and not resume:   # a resumed task's provenance (and budget) come from its checkpoint
        ctx['provenance']['context_estimator'] = {'version': CONTEXT_ESTIMATOR_VERSION}
    ctx['out_dir'] = cfg.out_dir
    lite = getattr(cfg, 'litellm', None)   # livebench/harness/litellm_pin.check(), made by main() before any task started
    if lite:
        record_litellm(ctx['provenance'], lite, bool(resume))
    run_id = ctx['run_id']
    stop_after_turn = getattr(cfg, 'stop_after_turn', None)
    if stop_after_turn is not None:
        ctx['provenance']['stop_after_turn'] = stop_after_turn
    handle = None
    side_handles: list = []
    stats = None
    try:
        if resume:
            # Resumed (--resume): the same live pod, the same conversation, the same per-task routing key. The suite's
            # setup already ran on this pod and is NOT repeated; the loop continues from its last checkpoint.
            handle = backend.attach(resume['pod'])
            ctx['published'] = {name: handle.published_url(name) for name in suite.publish_ports}
            ctx['sandbox'] = {'pod': handle.pod_name, 'url': handle.base_url, 'published': ctx['published']}
            sandbox = SandboxClient(handle.base_url, handle.auth_str)
            sandbox.wait_until_ready()
            ctx.pop('side_sandboxes', None)   # the suspended run's side pods were deleted; the resumed run gets new ones
            open_side_sandboxes(backend, cfg, suite, task, ctx, side_handles)
            try:
                suite.resume(sandbox, task, ctx)
            except Exception as e:  # noqa: BLE001
                # Keep the pod and the checkpoint: whatever stopped the rebuild can be fixed and the resume retried.
                logging.exception(f'[{task.task_id}] suite resume failed')
                raise Suspended(f'suite resume failed: {type(e).__name__}: {e}') from e
            ctx['provenance'].setdefault('resumes', []).append(
                {'at': time.time(), 'phase': resume['phase'], 'iteration': resume['loop']['stats']['iterations'],
                 'pending_tool': (resume['loop'].get('pending_tool') or {}).get('name'), 'reason': getattr(cfg, 'resume_reason', '')})
            transcript_cb({'kind': 'resumed', 't': time.time(), 'phase': resume['phase'],
                           'iteration': resume['loop']['stats']['iterations'], 'reason': getattr(cfg, 'resume_reason', '')})
            logging.info(f'[{task.task_id}] resuming on {handle.pod_name} at iteration {resume["loop"]["stats"]["iterations"]} ({resume["phase"]})')
        elif cfg.sandbox_url:
            # Attached mode: the sandbox already exists (a sibling container in the runner's pod, or one started by
            # hand). Containers in a pod share a network namespace, so loopback reaches the sandbox API and anything
            # the task serves.
            ctx['sandbox'] = {'url': cfg.sandbox_url}
            ctx['provenance']['sandbox_lifetime'] = 'attached'
            ctx['published'] = {name: f'http://127.0.0.1:{port}' for name, port in suite.publish_ports.items()}
            sandbox = SandboxClient(cfg.sandbox_url, cfg.sandbox_auth or '')
        else:
            logging.info(f'[{task.task_id}] creating sandbox')
            handle = backend.create(sandbox_spec(cfg, suite, task), name_prefix=cfg.suite[:12].replace('_', '-'))
            # Detached mode: the runner is off the sandbox, so anything the task serves is reached on a published host
            # port (the node ip on k8s, 127.0.0.1 on docker).
            ctx['published'] = {name: handle.published_url(name) for name in suite.publish_ports}
            ctx['sandbox'] = {'pod': handle.pod_name, 'url': handle.base_url, 'published': ctx['published']}
            ctx['provenance']['sandbox_lifetime'] = 'per_task'
            sandbox = SandboxClient(handle.base_url, handle.auth_str)
            open_side_sandboxes(backend, cfg, suite, task, ctx, side_handles)
        if not resume:
            sandbox.wait_until_ready()
        # Fail closed on every path, resumed and attached included: a model that can reach cloud credentials can read
        # the grader and truth files, and its score is then not a measurement (SandboxNotSealed).
        # The one opt-out is for tests that run the sandbox server on a developer's host (which can usually reach its own
        # credentials); it is recorded in every row, so such a row can never pass for a measurement.
        unsealed = os.environ.get(ALLOW_UNSEALED_ENV)
        if unsealed and cfg.sandbox_url:
            ctx['provenance']['unsealed_sandbox'] = unsealed
        else:
            sandbox.assert_sealed()
        if not resume:
            suite.setup(sandbox, task, ctx)
        budget = budget_for(cfg.model.context_length, cfg.model.max_output_tokens, cfg.context_ceiling, replayed,
                            provider_window(cfg.model) if replayed else 0)
        compact_threshold = cfg.model.compact_threshold_for(budget.mask_trigger)
        model = LitellmModel(cfg.model, session_key=run_id, compact_threshold=compact_threshold)
        iteration_limit = suite.iteration_limit_for(task)
        loop = AgentLoop(model, suite.tools(sandbox, ctx), suite.system_prompt(task, ctx), iteration_limit,
                         wrap_up_at=suite.wrap_up_at_for(task), wrap_up_text=suite.wrap_up_text_for(task) or DEFAULT_WRAP_UP_TEXT,
                         transcript_cb=transcript_cb,
                         supports_images=ctx['supports_images'], bare_text_reprompts=suite.bare_text_reprompts, bare_text_nudge=suite.bare_text_nudge,
                         fresh_context_per_turn=suite.fresh_context_for(task),
                         budget=budget,
                         checkpoint_cb=ckpt.save, server_context_editing=bool(cfg.model.server_context_editing),
                         server_compaction=compact_threshold, turn_wall_limit_s=suite.turn_wall_limit_for(task))
        ckpt.bind(ctx, loop, model)
        turns = task.turns or [suite.user_message(task, ctx)]
        if resume:
            model.total_usage = resume['usage']
            loop.restore(resume['loop'])
            if loop.budget.count_replayed_thoughts != replayed:
                # The checkpoint's budget wins: one task, one estimator. Say so rather than switch mid-conversation.
                logging.warning(f'[{task.task_id}] --count-replayed-thoughts is {"on" if replayed else "off"} for this launch '
                                f'but {"on" if loop.budget.count_replayed_thoughts else "off"} in the checkpoint; the resumed '
                                f'task keeps the checkpoint\'s')
                replayed = loop.budget.count_replayed_thoughts
            ckpt.phase = resume['phase']
            stats = loop.resume() if resume['phase'] == 'loop' else loop.stats
        else:
            ctx['turn_index'] = 1
            ctx['turns_expected'] = len(turns)
            logging.info(f'[{task.task_id}] running loop (limit {iteration_limit}/turn, {len(turns)} turn(s))')
            stats = loop.run(suite.user_message(task, ctx))
        ctx['turns_sent'] = loop.turns_sent
        _suspend_if_provider_down(cfg, loop, stats, ckpt)
        # A multi-turn task's follow-ups go out only after the preceding turn has terminated. Each
        # is a real turn of the same conversation -- never a re-send of one already delivered, which
        # is how a chain silently loses a turn and still looks complete.
        for i in range(ctx['turn_index'] + 1, len(turns) + 1) if ckpt.phase == 'loop' else ():
            follow_up = turns[i - 1]
            if stats.finish_reason in ('error', 'env_fault'):
                logging.warning(f'[{task.task_id}] turn {i - 1} ended in {stats.finish_reason}; not sending the remaining turn(s)')
                break
            if stop_after_turn is not None and loop.turns_sent >= stop_after_turn:
                _record_partial_boundary(suite, sandbox, task, ctx, stats, i)
                logging.info(
                    f'[{task.task_id}] diagnostic stop after turn {loop.turns_sent}/{len(turns)}; '
                    f'turn {i} was not entered or sent')
                break
            ckpt.save('boundary')
            _advance_to_follow_up(suite, sandbox, task, ctx, stats, i)
            ckpt.phase = 'loop'
            logging.info(f'[{task.task_id}] sending follow-up turn {i}/{len(turns)}')
            stats = loop.continue_with(follow_up)
            ctx['turns_sent'] = loop.turns_sent
            _suspend_if_provider_down(cfg, loop, stats, ckpt)
        ctx['turns_sent'] = loop.turns_sent
        ctx['turns_completed'] = loop.turns_sent
        if stats.finish_reason not in ('error', 'env_fault'):
            ckpt.save('finalize')
        # Last assistant prose: browser's fallback conclusion channel when a run
        # narrates its answer instead of calling submit_answer.
        _final = ''
        for _m in loop.messages:
            if _m.get('role') == 'assistant':
                _c = _m.get('content')
                if isinstance(_c, str) and _c.strip():
                    _final = _c
                elif isinstance(_c, list):
                    _t = ' '.join(b.get('text', '') for b in _c if isinstance(b, dict) and b.get('type') == 'text').strip()
                    if _t:
                        _final = _t
        ctx['final_text'] = _final or None
        if stats.finish_reason == 'env_fault':
            # Grading needs the workspace, and the workspace is what went away. ctx['env_fault'] makes
            # every suite's result_row read as UNMEASURED rather than as a score of zero.
            ctx['env_fault'] = ctx.get('env_fault') or stats.error
            logging.error(f'[{task.task_id}] sandbox went unreachable; NOT grading -- {stats.error}')
        else:
            logging.info(f'[{task.task_id}] loop ended ({stats.finish_reason}): grading')
            # Grading that needs the live sandbox (files the model left, a served app) happens here, before the
            # sandbox is deleted in `finally`.
            suite.finalize(sandbox, task, ctx, stats)
        ctx['provenance']['usage'] = model.total_usage
        if replayed:
            # signed turns the estimate counted by the per-char fallback (no provider usage): 0 on a clean run
            ctx['provenance'].setdefault('context_estimator', {'version': CONTEXT_ESTIMATOR_VERSION})[
                'fallback_signed_turns'] = fallback_turns(loop.messages)
        (task_dir / 'messages.json').write_text(json.dumps(loop.messages, ensure_ascii=False, default=str, indent=1))
    except Suspended as e:
        suspended = True
        logging.warning(f'[{task.task_id}] SUSPENDED: {e}; sandbox {ctx.get("sandbox", {}).get("pod")} and the checkpoint are kept, '
                        f'relaunch with --resume (exit {RC_SUSPENDED})')
        transcript_cb({'kind': 'suspended', 't': time.time(), 'error': str(e)[:500]})
    except Exception as e:  # noqa: BLE001
        logging.exception(f'[{task.task_id}] task failed')
        stats = stats or LoopStats()
        stats.error = stats.error or f'{type(e).__name__}: {e}'
        stats.finish_reason = 'error'
        stats.ended_at = time.time()
    finally:
        transcript_f.close()
        for h in side_handles:
            if suspended or not cfg.keep_sandbox:
                try:
                    backend.delete(h)
                except Exception:
                    logging.exception('side sandbox delete failed')
        if suspended:
            pass
        elif handle and not cfg.keep_sandbox:
            try:
                backend.delete(handle)
            except Exception:  # noqa: BLE001
                logging.exception('sandbox delete failed')
    if suspended:
        return None
    ckpt.clear()
    row = suite.result_row(task, ctx, stats, transcript_path)
    row['attempt'] = attempt
    with write_lock:
        with (cfg.out_dir / 'results.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + '\n')
    logging.info(f'[{task.task_id}] done: finish_reason={row.get("finish_reason")} duration={row.get("duration"):.0f}s error={row.get("error")}')
    return row


def retry_faulted(cfg: RunConfig, suite: Suite, tasks: list[TaskRecord], rows: list[dict], backend,
                  lock: threading.Lock, retries: int) -> tuple[list[dict], int]:
    """Rerun, on a fresh sandbox, every task whose row ended in a fault (`error`, `env_fault`), up to `retries` times: a
    fault says nothing about the model, so the task is measured again rather than left out or scored. A model's fair
    miss is never rerun. The earlier attempt's row stays in results.jsonl (with its `attempt` number) and its files move
    to `<task_id>.attempt<n>/`; the judge takes the first attempt that did not fault. Returns the rows and the number
    of retries that suspended on a provider outage."""
    by_id = {t.task_id: t for t in tasks}
    n_suspended = 0

    def retry(row: dict) -> dict | None:
        tid, attempt = row['task_id'], row['attempt']
        logging.info(f'[{tid}] retrying after a fault (attempt {attempt + 1})')
        (cfg.out_dir / tid).rename(cfg.out_dir / f'{tid}.attempt{attempt}')
        return run_task(cfg, suite, by_id[tid], backend, lock, attempt=attempt + 1)

    # Resumed tasks can be on different attempts. A suspended retry has no row yet: leave its live directory
    # in place and take it out of this invocation's retry pool, just like a suspension on the first attempt.
    latest = {r['task_id']: r for r in rows}
    for _ in range(retries):
        faulted = [r for r in latest.values() if is_fault_row(r) and r['attempt'] <= retries]
        if not faulted:
            break
        with ThreadPoolExecutor(max_workers=cfg.concurrency) as ex:
            for row, result in zip(faulted, ex.map(retry, faulted)):
                if result is None:
                    n_suspended += 1
                    del latest[row['task_id']]
                else:
                    latest[row['task_id']] = result
    return list(latest.values()), n_suspended


def _suspend_if_provider_down(cfg: RunConfig, loop: AgentLoop, stats: LoopStats, ckpt: Checkpointer) -> None:
    """With --suspend-on-provider-fault, a turn that ended on a provider outage (chat() gave up after its retry budget)
    suspends the task instead of failing it: the sandbox and the checkpoint from before the failing call are kept, and
    an orchestrator can relaunch the job with --resume once the provider answers again. Nothing about the model is
    measured by an outage, so it should neither cost the task its progress nor count as the task's result."""
    if (getattr(cfg, 'suspend_on_provider_fault', True) and stats.finish_reason == 'error' and ckpt.enabled
            and ckpt.path.exists() and ckpt.phase == 'loop' and is_provider_fault(getattr(loop, 'last_error', None))):
        raise Suspended(stats.error)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--suite', required=True)
    ap.add_argument('--model', required=True, help='path to a model config JSON, or inline JSON')
    ap.add_argument('--kubeconfig', help='kubeconfig; the harness creates one sandbox pod per task')
    ap.add_argument('--docker', action='store_true', help='create one local Docker container per task (no Kubernetes needed)')
    ap.add_argument('--docker-network', default=None, help='--docker: the container network; default: livebench-sandbox, '
                    'a bridge with inter-container traffic off, so sandboxes cannot reach each other (e.g. slirp4netns under rootful podman)')
    ap.add_argument('--sandbox-url', help='attached mode: use this already-running sandbox (e.g. http://127.0.0.1:2200 in a runner pod); forces concurrency 1')
    ap.add_argument('--sandbox-auth', default=os.environ.get('SANDBOX_AUTH', ''), help='auth string (X-Sandbox-Auth header) for --sandbox-url')
    ap.add_argument('--upload', help='s3 prefix (s3://<bucket>/<path>) to copy the run dir to when done')
    ap.add_argument('--image', default='', help="sandbox image; default is the suite's own image env var "
                    '(most suites $LIVEBENCH_SANDBOX_IMAGE, coding $LIVEBENCH_CODING_IMAGE)')
    ap.add_argument('--task-id', nargs='*')
    ap.add_argument('--task-file', help='authoring/debug task-bank override (JSONL, relative to the repository or absolute)')
    ap.add_argument('--stop-after-turn', type=int,
                    help='diagnostic partial run: commit this turn boundary, then stop before the next user message')
    ap.add_argument('--max-tasks', type=int)
    ap.add_argument('--concurrency', type=int, default=1)
    ap.add_argument('--label')
    ap.add_argument('--out', default=str(REPO_ROOT / 'runs'))
    ap.add_argument('--keep-sandbox', action='store_true')
    ap.add_argument('--judge', action='store_true', help='run the suite judges after generation')
    ap.add_argument('--skip-preflight', metavar='REASON',
                    help="start even though the suite's preflight reports something missing (recorded in the manifest)")
    ap.add_argument('--fault-retries', type=int, default=1,
                    help='rerun a task that ended in error / env_fault up to this many times (default 1, as the board does)')
    ap.add_argument('--resume', action='store_true', help='continue each selected task from its checkpoint.json on its live '
                    f'sandbox pod (an orchestrator); exit {RC_NOT_RESUMABLE} untouched if a task has neither a result row nor a usable checkpoint')
    ap.add_argument('--resume-reason', default='', help='recorded in the row provenance of a resumed task')
    ap.add_argument('--suspend-on-provider-fault', action=argparse.BooleanOptionalAction, default=True,
                    help='a provider fault (an outage past the retry budget, or the provider refusing the run account: balance, '
                    f'quota, key) keeps the sandbox + checkpoint and exits {RC_SUSPENDED} instead of failing the task; '
                    'relaunch with --resume once fixed. On by default: three good turns are never thrown away for a '
                    'provider problem. --no-suspend-on-provider-fault fails the task instead')
    ap.add_argument('--sandbox-memory-limit', help='override the sandbox pod memory LIMIT for this run (e.g. 16Gi); '
                    'recorded in manifest.json. Default: the limit in SandboxSpec')
    ap.add_argument('--context-ceiling', type=int, help='the context policy ceiling for every task in the run (approx_tokens); '
                    'mask trigger and truncation target keep their ratio to it, a declared window still scales it to fit. '
                    'Unset = the uniform 235000. Recorded in manifest.json: compare only runs made under the same ceiling')
    ap.add_argument('--allow-unpinned-litellm', metavar='REASON',
                    help='run although the installed litellm is not the pin in constraints.txt (a deliberate '
                    'experiment only: another version sends different requests). The reason is recorded in manifest.json '
                    'and every row\'s provenance (litellm.unpinned_override). Without it the run refuses to start')
    ap.add_argument('--count-replayed-thoughts', '--count-thought-signatures', dest='count_replayed_thoughts',
                    action='store_true',
                    help='Gemini: the context policy\'s estimate (masking, the ceiling rail, the overflow shrink) counts each '
                    'replayed signed turn at its provider-reported completion tokens (+8 on Gemini 4, + its thought summary '
                    'on 3.x), which is what Google bills for it, and a window guard keeps every request under 85%% of the '
                    'provider\'s prompt window (harness.loop, USAGE_KEY and guard_bound). No effect on a history without '
                    'thought signatures. Off by default; when on, manifest.json and each row\'s provenance record '
                    'context_estimator (the version). --count-thought-signatures is the earlier spelling, kept as an alias')
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    for noisy in ('httpx', 'LiteLLM', 'urllib3', 'kubernetes'):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    model = ModelConfig.load(args.model)
    label = args.label or f"{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d-%H%M%S')}-{args.suite}-{model.display_name}"
    out_dir = Path(args.out) / args.suite / label
    # Before anything else (no run dir, no sandbox): a run off the pinned litellm is not comparable (livebench/harness/litellm_pin.py).
    # A resume is held to the version its own manifest recorded, so a pin bump since the run started does not fail it.
    manifest_path = out_dir / 'manifest.json'
    run_manifest = json.loads(manifest_path.read_text()) if args.resume and manifest_path.exists() else None
    try:
        lite = (litellm_pin.check_resume(run_manifest.get('litellm'), args.allow_unpinned_litellm, what='livebench.harness.run')
                if run_manifest is not None else litellm_pin.check(args.allow_unpinned_litellm, what='livebench.harness.run'))
    except litellm_pin.UnpinnedLitellm as e:
        print(f'error: {e}', file=sys.stderr)
        return RC_UNPINNED_LITELLM
    if lite.get('unpinned_override'):
        os.environ[litellm_pin.OVERRIDE_ENV] = lite['unpinned_override']   # LitellmModel's own check, and child processes
        logging.warning(f'running on litellm {lite["version"]}, not the pinned {lite["pinned"]}: {lite["unpinned_override"]}')
    elif lite.get('resumed_on_run_version'):   # a flag, not an override: LitellmModel takes this process's verdict
        logging.warning(f'resuming on litellm {lite["version"]}, the version this run started on; the pin is now {lite["pinned"]}')
    out_dir.mkdir(parents=True, exist_ok=True)
    if sum(map(bool, (args.kubeconfig, args.docker, args.sandbox_url))) != 1:
        ap.error('exactly one of --docker, --kubeconfig or --sandbox-url is required')
    suite = get_suite(args.suite)
    missing = suite.preflight()
    if missing and not args.skip_preflight:
        ap.error(f'{args.suite}: {missing} (--skip-preflight REASON to run anyway; those tasks will score 0)')
    # An explicit --image always wins; otherwise the suite names the env var holding ITS image, so a
    # suite that needs a purpose-built sandbox (coding) cannot silently run on the stock one: the
    # sandbox would boot and the tools work, with only the suite's own environment missing.
    image = args.image or os.environ.get(suite.image_env, '')
    if args.sandbox_memory_limit and not re.fullmatch(r'[1-9]\d*(Mi|Gi)', args.sandbox_memory_limit):
        ap.error(f'--sandbox-memory-limit must look like 16Gi or 12288Mi, got {args.sandbox_memory_limit!r}')
    if args.sandbox_memory_limit and args.sandbox_url:
        ap.error('--sandbox-memory-limit sizes pods the harness creates; with --sandbox-url the pod already exists')
    if (args.kubeconfig or args.docker) and not image:
        ap.error(f'--image or ${suite.image_env} is required to create sandbox pods for {args.suite}')
    logging.info(f'sandbox image for {args.suite}: {image} (from {"--image" if args.image else "$" + suite.image_env})')
    cfg = RunConfig(suite=args.suite, model=model, run_label=label, out_dir=out_dir, kubeconfig=args.kubeconfig,
                    sandbox_image=image, task_ids=args.task_id, max_tasks=args.max_tasks,
                    concurrency=1 if args.sandbox_url else args.concurrency, keep_sandbox=args.keep_sandbox,
                    sandbox_url=args.sandbox_url, sandbox_auth=args.sandbox_auth,
                    sandbox_memory_limit=args.sandbox_memory_limit, resume_reason=args.resume_reason,
                    suspend_on_provider_fault=args.suspend_on_provider_fault,
                    context_ceiling=args.context_ceiling, litellm=lite,
                    count_replayed_thoughts=args.count_replayed_thoughts)
    # Only the base loader takes a task file; suites that override load_tasks keep their own signature.
    tasks = suite.load_tasks(REPO_ROOT, args.task_file) if args.task_file else suite.load_tasks(REPO_ROOT)
    if cfg.task_ids:
        tasks = [t for t in tasks if t.task_id in cfg.task_ids]
    if cfg.max_tasks:
        tasks = tasks[:cfg.max_tasks]
    if not tasks:
        print('no tasks selected', file=sys.stderr)
        return 2
    if args.stop_after_turn is not None:
        if args.stop_after_turn < 1:
            ap.error('--stop-after-turn must be at least 1')
        invalid = [t.task_id for t in tasks if args.stop_after_turn >= len(t.turns)]
        if invalid:
            ap.error('--stop-after-turn must be smaller than every selected task\'s full turn count; '
                     f'not partial for: {", ".join(invalid)}')
        cfg.stop_after_turn = args.stop_after_turn
    resumes = {}
    attempts = {}
    if args.resume:
        # A completed attempt clears its checkpoint before appending its row. A checkpoint beside only
        # fault rows belongs to the next attempt. A measured task or a fault with no checkpoint stays done.
        rows_path = out_dir / 'results.jsonl'
        if rows_path.exists():
            done_ids = set()
            with rows_path.open() as f:
                for ln in f:
                    if not ln.strip():
                        continue
                    row = json.loads(ln)
                    tid = row['task_id']
                    if is_fault_row(row) and (out_dir / tid / CHECKPOINT).exists():
                        attempts[tid] = row.get('attempt', 1) + 1
                    else:
                        done_ids.add(tid)
            tasks = [t for t in tasks if t.task_id not in done_ids]
        if not tasks:
            # The job finished generating before its runner died. Judge only if it never got that far: a second pass of
            # the LLM judges would re-sample a grade that was already given.
            logging.info('resume: every selected task already has a result row')
            if (out_dir / 'eval.json').exists() or not args.judge:
                return 0
        for t in tasks:
            ck = load_checkpoint(out_dir / t.task_id, cfg)
            if ck is None:
                return RC_NOT_RESUMABLE
            resumes[t.task_id] = ck
        if run_manifest is not None and lite != run_manifest.get('litellm'):
            # Every task is resumable, so the run dir is about to change: record this process's litellm next to the start
            # record (another version, an override, a moved pin, or a run that never recorded one).
            run_manifest.setdefault('litellm_resumes', []).append(lite)
            manifest_path.write_text(json.dumps(run_manifest, indent=1))
    else:
        (out_dir / 'manifest.json').write_text(json.dumps({'suite': args.suite, 'label': label, 'model': model.record(), 'image': image,
                                                           'tasks': [t.task_id for t in tasks], 'task_file': args.task_file,
                                                           'stop_after_turn': args.stop_after_turn,
                                                           'context_ceiling': args.context_ceiling,
                                                           'context_ceilings': {t.task_id: args.context_ceiling for t in tasks},
                                                           **({'context_estimator': CONTEXT_ESTIMATOR_VERSION}
                                                              if args.count_replayed_thoughts else {}),
                                                           'sandbox_memory_limit': args.sandbox_memory_limit or SandboxSpec(image=image).memory_limit,
                                                           'litellm': lite, 'started_at': time.time(),
                                                           **({'skip_preflight': args.skip_preflight} if args.skip_preflight else {})},
                                                          indent=1))
    logging.info(f'run {label}: {len(tasks)} task(s), concurrency {cfg.concurrency}, out {out_dir}')
    backend = (K8sSandboxBackend(cfg.kubeconfig, namespace=cfg.namespace) if cfg.kubeconfig
               else DockerSandboxBackend(args.docker_network) if args.docker else None)
    lock = threading.Lock()
    with ThreadPoolExecutor(max_workers=cfg.concurrency) as ex:
        rows = list(ex.map(lambda t: run_task(cfg, suite, t, backend, lock, resume=resumes.get(t.task_id),
                                              attempt=attempts.get(t.task_id, 1)), tasks))
    n_suspended = sum(1 for r in rows if r is None)
    rows = [r for r in rows if r is not None]
    rows, n_retry_suspended = retry_faulted(cfg, suite, tasks, rows, backend, lock, args.fault_retries)
    n_suspended += n_retry_suspended
    ok = sum(1 for r in rows if not r.get('error'))
    logging.info(f'generation complete: {ok}/{len(rows)} tasks without harness error'
                 + (f', {n_suspended} suspended on a provider outage' if n_suspended else ''))
    if n_suspended:
        return RC_SUSPENDED     # not judged yet: the resumed job judges the whole dir once every task has a row
    if args.judge:
        from livebench.harness.judge import judge_run, print_summary
        print_summary(judge_run(out_dir, suite))
    if args.upload:
        dest = args.upload.rstrip('/') + f'/{args.suite}/{label}'
        subprocess.run(['aws', 's3', 'cp', str(out_dir), dest, '--recursive', '--quiet'], check=False)
        logging.info(f'uploaded run dir to {dest}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
