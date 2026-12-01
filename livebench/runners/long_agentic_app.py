"""long_agentic_app: edit a real Next.js + Postgres app over several requests; a hidden driver grades every turn.

A task is a directory under tasks/long_agentic/<task>/ whose record names a `turn_boundary_driver` (records without
one are the plain long_agentic suite's, and this suite skips them):

  records.jsonl   task_id, history (the user turns, in order), the baseline pointers below, the driver fields
                  livebench/runners/app_longitudinal.py documents, and eval_files {name: path} + eval_files_sha256 {name: sha}
  baseline/       baseline.tar.gz (the app source), database.dump (pg_dump custom format of its Postgres),
                  env.sanitized ({"values": {...}, "shapes": {...}}: the .env entries safe to publish)
  hidden/         the driver and its data files. Runner-side only; never pushed into the sandbox.
  interfaces/     phase-N.md, written into the sandbox when phase N starts

The flow is the original harness's edit-task path, step for step:

  setup     unpack the baseline source into /home/ubuntu/app/web, restore its database into the per-pod
            Postgres, write .env, `yarn install`, generate the prisma client, commit the tree as `livebench-baseline`,
            then hand over to the instrument (app_longitudinal.prepare: fetch the driver runner-side, publish phase 1's
            interface).
  boundary  after turn N: stop any server, checkpoint the source, `next build` + `next start` on the published port,
            run the hidden driver against the app from the runner, snapshot the database, commit
            boundaries/phase-N/manifest.json, then deliver phase N+1's interface (app_longitudinal.run_phase).
  finalize  the same for the last turn, then score from the committed boundaries (livebench/judges/long_agentic_app.py).

What differs from the original harness: assets are read from the task directory and pinned by sha256 in the record
(they were fetched from object storage there), and the source/diff capture its LLM judge read is not taken -- this
task's score never used it. The system prompt is the original byte for byte except one provider-specific
environment-variable name (see APP_SYSTEM_PROMPT).
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import shlex
from pathlib import Path
from typing import Optional

from livebench.harness.loop import LoopStats
from livebench.harness.sandbox.client import SandboxClient
from livebench.harness.tools.app_tools import (
    POD_DATABASE_URL, BrowserConsoleExecTool, DevServerTool, InitializeAuthTool, InitializeCloudStorageTool,
    InitializeLlmApisTool, InitializePostgresDbTool, RunBuildTool, SetEnvVarTool,
)
from livebench.harness.tools.base import Tool
from livebench.harness.tools.bash import BashTool
from livebench.harness.tools.browser import BrowserReadPageTool, OpenURLTool
from livebench.harness.tools.stop import StopTool
from livebench.judges.long_agentic_app import grade
from livebench.runners import app_longitudinal as L
from livebench.runners.base import Suite, TaskRecord
from livebench.runners.next_project import BIND_ALL, NextProject
from livebench.runners.sandbox_io import push_files

TASK_TYPE = 'long_agentic_app'
PROJECT_PATH = '/home/ubuntu/app'
APP_DIRECTORY = f'{PROJECT_PATH}/web'
# The port the built app is served on inside the pod, and the name the runner publishes it under. The hidden driver
# runs on the RUNNER and reaches the app at ctx['published'][APP_PORT_NAME].
APP_PORT_NAME = 'app'
SERVE_PORT = 3000
APP_ITERATION_LIMIT = 400
DEV_SERVER_PORT = 3000
DEV_SERVER_URL = 'http://localhost:3000'
# The context policy this loop was scored under. Not enforced by the suite: pass
# `--context-ceiling 235000` to harness.run for a comparable run.
APP_CONTEXT_TOKENS = 235000
APP_PROMPT_VERSION = 'v2'

# The yarn configuration for every app. The global cache and hardlink mode are what make the
# model's own later `yarn add` cheap; npmMinimalAgeGate needs Yarn >= 4.10 (sandbox/app/Dockerfile).
YARN_CONFIG_COMMANDS = (
    'yarn config set nodeLinker node-modules',
    'yarn config set enableGlobalCache true',
    'yarn config set globalFolder /opt/yarn/global',
    'yarn config set nmMode hardlinks-global',
    'yarn config set npmMinimalAgeGate 2880',
)
# Written for every .env name the baseline declared that the harness does not supply itself. Defined, obviously fake,
# and distinct per variable so a value that turns up in an artifact is traceable.
PLACEHOLDER_ENV_VALUE = 'livebench-placeholder'
# Alphabets for regenerating a withheld value at its own length, keyed by the charset the export recorded. 'other' has
# no alphabet on purpose: an arbitrary-byte value gets the flat placeholder.
SHAPE_ALPHABETS = {'digits': '0123456789', 'hex': '0123456789abcdef',
                   'base64url': 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_',
                   'base64': 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/'}
# Supplied by the harness with real values, so a placeholder must never overwrite them.
RESERVED_ENV_KEYS = ('DATABASE_URL', 'NEXTAUTH_SECRET', 'NEXTAUTH_URL')
# Marks the pristine baseline in the pod's throwaway git repo. The instrument checkpoints every phase's source
# relative to it.
BASELINE_COMMIT_TAG = 'livebench-baseline'
# Never let build output into the baseline commit.
GIT_NEVER_COMMIT = ('node_modules/', '.next/', '.yarn/', 'dist/', 'build/', '.turbo/')
# A task's correction to its baseline data, applied once right after the restore (optional eval file).
BASELINE_PATCH_FILE = 'baseline_patch.sql'
# Where the baseline objects land in the pod: the instrument's turn_scrub_db_copies removes exactly these paths.
POD_BASELINE_SOURCE = '/tmp/baseline.tar.gz'
POD_BASELINE_DB = '/tmp/baseline_db.dump'

# The scored app system prompt, spliced from its source text, never retyped. One change: the initialize_llm_apis
# line named a provider-specific environment variable, now "an API key" (original prompt sha256
# 4f83d4d2f1063e967cbf50ee1d4c81629dff0c7a81194f6b1dac6d7c4f270bdf; this one APP_PROMPT_SHA256).
APP_PROMPT_SHA256 = '06e11b17cf1c1c93cb2b3231dc77e70b4d75dc06e58bcb1781eb28e07521d1be'
APP_SYSTEM_PROMPT = """\
You are a software engineer building a production-quality Next.js web application on a Linux computer. You work alone: read the request, implement it fully, and stop when done.

Current date: {current_date}. User timezone: {timezone}.

# Environment
- The project lives at {project_path}. Application code is in {app_directory} — a Next.js + TypeScript + Tailwind + shadcn/ui + Prisma scaffold.
- The project may already contain a complete application; in that case the request is a change to it. Keep unrelated existing behavior working.
- Use yarn (never npm). node_modules is a shared, pre-installed symlink — do not delete it or reinstall from scratch; `yarn add <pkg>` works normally.
- All commands run on this computer through the bash tool. Individual bash calls time out at 120s.
- Environment variables: never edit .env by hand — use set_env_var, which persists the value and syncs it to the deployment.
- Database: if the app needs persistent data, call initialize_postgres_db once to provision a hosted Postgres (it writes DATABASE_URL), then define your models in prisma/schema.prisma and apply them with `yarn prisma db push`.
- Authentication: if the app needs user accounts, call initialize_auth (sets up next-auth and NEXTAUTH_SECRET).
- LLM features: if the app itself calls language models, call initialize_llm_apis (provisions an API key and prints usage instructions).
- File uploads / object storage: if the app stores user files, call initialize_cloud_storage (provisions a bucket and credentials).

# Running the app and looking at it
The app is not running until you start it. These tools return TEXT ONLY — no screenshots or images are ever returned to you, whichever model you are, so read pages and assert on the DOM rather than looking at them.
- dev_server: `start` launches `yarn dev` on port {dev_server_port} and waits until it answers an HTTP request; the app is then at {dev_server_url}. `logs` returns the tail of the dev server's stdout and stderr — server-side exceptions, failed requests and Prisma errors surface there and nowhere else. `stop` shuts it down.
- browser_open: navigates the computer's browser to a URL (e.g. {dev_server_url}/some/route) or a local file. Returns a short text status.
- browser_read_page: returns the visible text of the page currently open in the browser, after JavaScript has run. This is how you see what a route actually rendered.
- browser_console_exec: runs JavaScript on a page with page.evaluate and returns the JSON-serializable result. Use it to query the DOM, drive a flow (click, fill, submit) and read the result back, or fetch an API route and inspect the response.
- Using them is optional; nothing requires it and nothing checks whether you did.

# How your work is graded
When you stop (or run out of turns), the harness compiles the project with a production build and packages it exactly as it stands, then the deployed app is tested against the request's requirements — behavior only. If the production build fails, nothing ships.
- run_build runs that same production build now and returns the raw compiler output. Use it whenever you want to check your work. If your last run_build passed and you changed nothing afterwards, packaging skips the rebuild.
- run_build and the final packaging build stop the dev server first, because `next dev` and `next build` write the same .next directory. Start it again with dev_server if you want to keep browsing after a build.

# Working rules
- Implement the request completely. Do not ask the user questions; make reasonable decisions and note them briefly in your final summary.
- You have at most {iteration_limit} turns in this session. Budget them: understand, implement, verify if you choose to, then stop.
- Call stop when you are finished."""


class _TaskEvalFiles:
    """What app_longitudinal.run_phase needs of its `suite` argument: `_load_eval_file(ref)`, bound to ONE task. A
    suite instance serves concurrent tasks, so the task cannot live on the suite."""

    def __init__(self, suite: 'LongAgenticAppSuite', task: TaskRecord):
        self._suite, self._task = suite, task

    def _load_eval_file(self, ref: str) -> bytes:
        return self._suite._load_eval_file(ref, self._task)


class LongAgenticAppSuite(Suite):
    task_type = TASK_TYPE
    task_file = 'tasks/long_agentic'
    iteration_limit = APP_ITERATION_LIMIT
    publish_ports = {APP_PORT_NAME: SERVE_PORT}
    # The baseline database is restored into, and the app talks to, the per-pod Postgres.
    needs_fixture_db = True
    # Needs Postgres client 17, Yarn 4.10 and a writable yarn global folder: sandbox/app/Dockerfile.
    image_env = 'LIVEBENCH_APP_SANDBOX_IMAGE'

    def load_tasks(self, repo_root: Path, task_file: str = '') -> list[TaskRecord]:
        return [t for t in super().load_tasks(repo_root, task_file) if t.raw.get(L.BOUNDARY_DRIVER_FIELD)]

    # --- prompt / tools -----------------------------------------------------------------------

    def system_prompt(self, task: TaskRecord, ctx: dict) -> str:
        return APP_SYSTEM_PROMPT.format(
            current_date=ctx['current_date'], timezone=ctx['timezone'], project_path=PROJECT_PATH,
            app_directory=APP_DIRECTORY, iteration_limit=self.iteration_limit,
            dev_server_port=DEV_SERVER_PORT, dev_server_url=DEV_SERVER_URL)

    def tools(self, sandbox: SandboxClient, ctx: dict) -> list[Tool]:
        # Every tool the pinned prompt names, in the order the prompt introduces them.
        return [BashTool(sandbox, ctx), SetEnvVarTool(sandbox, ctx), InitializePostgresDbTool(sandbox, ctx),
                InitializeAuthTool(sandbox, ctx), InitializeLlmApisTool(sandbox, ctx),
                InitializeCloudStorageTool(sandbox, ctx), DevServerTool(sandbox, ctx),
                OpenURLTool(sandbox, ctx), BrowserReadPageTool(sandbox, ctx),
                BrowserConsoleExecTool(sandbox, ctx), RunBuildTool(sandbox, ctx), StopTool(sandbox, ctx)]

    # --- task assets --------------------------------------------------------------------------

    @staticmethod
    def _task_dir(task: TaskRecord) -> Path:
        return task.source.parent

    @staticmethod
    def _expected_sha(task: TaskRecord, field: str) -> str:
        value = str(task.raw.get(field) or '').strip()
        if not re.fullmatch(r'[0-9a-f]{64}', value):
            raise RuntimeError(f'{task.task_id}: {field} is not a lowercase SHA-256 digest')
        return value

    @staticmethod
    def _read_pinned(task: TaskRecord, rel: str, expected: str, what: str) -> bytes:
        """A task-dir file, refused unless it stays inside the task dir and matches its pinned sha256."""
        root = task.source.parent.resolve()
        path = (root / rel).resolve()
        if Path(rel).is_absolute() or root not in path.parents:
            raise RuntimeError(f'{task.task_id}: {what} path {rel!r} leaves the task directory')
        data = path.read_bytes()
        got = hashlib.sha256(data).hexdigest()
        if got != expected:
            raise RuntimeError(f'{task.task_id}: {what} SHA-256 mismatch (expected {expected}, got {got})')
        return data

    def _baseline(self, task: TaskRecord, field: str) -> bytes:
        return self._read_pinned(task, task.raw[field], self._expected_sha(task, f'{field}_sha256'), field)

    def _load_eval_file(self, ref: str, task: TaskRecord) -> bytes:
        """The instrument's loader: an eval_files value -> bytes, sha256-checked against eval_files_sha256."""
        names = [n for n, r in (task.raw.get('eval_files') or {}).items() if r == ref]
        pins = task.raw.get('eval_files_sha256') or {}
        if len(names) != 1 or names[0] not in pins:
            raise RuntimeError(f'{task.task_id}: eval file {ref!r} has no sha256 pin')
        return self._read_pinned(task, ref, pins[names[0]], names[0])

    # --- setup --------------------------------------------------------------------------------

    @staticmethod
    def _observed_sha(output: str, marker: str) -> str | None:
        return next((line.removeprefix(marker) for line in output.splitlines()
                     if re.fullmatch(rf'{re.escape(marker)}[0-9a-f]{{64}}', line.strip())), None)

    @staticmethod
    def _placeholder_env_value(key: str, shape: dict | None = None) -> str:
        """A fake value for a variable whose real one could not be published: shaped by the variable's name first,
        else by the withheld value's own length and alphabet, deterministic per name."""
        upper = key.upper()
        if upper.endswith(('_URL', '_URI', '_ENDPOINT', '_HOST')):
            return 'https://livebench.invalid'
        if 'EMAIL' in upper or upper.endswith(('_FROM', '_SENDER')):
            return 'livebench@example.com'
        if upper.endswith('_PORT'):
            return '0'
        alphabet = SHAPE_ALPHABETS.get((shape or {}).get('charset'))
        length = (shape or {}).get('length') or 0
        if alphabet and length:
            digest = hashlib.sha256(f'livebench/{key}'.encode()).digest()
            return ''.join(alphabet[b % len(alphabet)] for b in (digest * (length // 32 + 1))[:length])
        return f'{PLACEHOLDER_ENV_VALUE}-{key.lower()}'

    def _write_baseline_env(self, sandbox: SandboxClient, task: TaskRecord, ctx: dict):
        """Rebuild the app's .env: the published entries, placeholders for withheld ones, real values for the reserved
        three (DATABASE_URL -> the pod's Postgres, NEXTAUTH_URL -> the published app, a fresh NEXTAUTH_SECRET)."""
        export = json.loads(self._baseline(task, 'baseline_env').decode('utf-8'))
        published, shapes = export['values'], export['shapes']
        keys = [k for k in (task.raw.get('baseline_env_keys') or []) if k not in RESERVED_ENV_KEYS]
        secret = (sandbox.run('openssl rand -hex 32 2>/dev/null || '
                              'python3 -c "import secrets; print(secrets.token_hex(32))"') or '').strip()
        secret = secret or 'livebench-nextauth-secret'
        # Membership, not truthiness: a published '' is a variable the app's author deliberately left blank.
        values = {key: str(published[key]) if key in published
                  else self._placeholder_env_value(key, shapes.get(key)) for key in keys}
        values.update({k: str(v) for k, v in (task.raw.get('env_overrides') or {}).items()
                       if k not in RESERVED_ENV_KEYS})
        values['DATABASE_URL'] = POD_DATABASE_URL
        values['NEXTAUTH_SECRET'] = secret
        if ctx.get('app_url'):
            values['NEXTAUTH_URL'] = ctx['app_url']
        lines = ' && '.join(f'echo {shlex.quote(f"{k}={v}")} >> .env' for k, v in values.items())
        sandbox.run(f'cd {shlex.quote(APP_DIRECTORY)} && rm -f .env && {lines}; echo env-ready')
        # Never record the generated secret.
        ctx.setdefault('env_vars', {}).update({k: v for k, v in values.items() if k != 'NEXTAUTH_SECRET'})
        ctx['baseline_env_keys'] = sorted(values)

    def _apply_baseline_patch(self, sandbox: SandboxClient, task: TaskRecord, ctx: dict, libpq_url: str):
        """The task's optional baseline_patch.sql, in one transaction, before the model's first turn. Fatal on
        failure: the patch defines the starting state the task is measured from."""
        ref = (task.raw.get('eval_files') or {}).get(BASELINE_PATCH_FILE)
        if not ref:
            return
        push_files(sandbox, {BASELINE_PATCH_FILE: self._load_eval_file(ref, task)}, '/tmp')
        out = sandbox.run(
            f'echo PATCH_SHA_$(sha256sum /tmp/{BASELINE_PATCH_FILE} | cut -d" " -f1) && '
            f'psql {shlex.quote(libpq_url)} -v ON_ERROR_STOP=1 --single-transaction -f /tmp/{BASELINE_PATCH_FILE} 2>&1; '
            f'echo BASELINE_PATCH_$?; rm -f /tmp/{BASELINE_PATCH_FILE}', timeout=300)
        if 'BASELINE_PATCH_0' not in out:
            raise RuntimeError(f'{task.task_id}: {BASELINE_PATCH_FILE} did not apply (got: {out[-400:]})')
        ctx['baseline_patch_sha256'] = self._observed_sha(out, 'PATCH_SHA_')

    def _setup_edit_baseline(self, sandbox: SandboxClient, task: TaskRecord, ctx: dict):
        """Scaffold the task from its baseline: source, data, .env, dependencies, prisma client, baseline commit."""
        q = shlex.quote(APP_DIRECTORY)
        source, dump = self._baseline(task, 'baseline_source'), self._baseline(task, 'baseline_database')
        push_files(sandbox, {Path(POD_BASELINE_SOURCE).name: source, Path(POD_BASELINE_DB).name: dump}, '/tmp')
        out = sandbox.run(
            f'rm -rf {shlex.quote(PROJECT_PATH)} && mkdir -p {q} && '
            f'echo SOURCE_SHA_$(sha256sum {POD_BASELINE_SOURCE} | cut -d" " -f1) && '
            f'tar -xzf {POD_BASELINE_SOURCE} --strip-components=1 -C {q} && '
            f'echo SCAFFOLDED $(ls {q} | wc -l)', timeout=900)
        if 'SCAFFOLDED' not in out or 'package.json' not in sandbox.run(f'ls {q}'):
            raise RuntimeError(f'{task.task_id}: baseline source did not scaffold (got: {out[-400:]})')
        source_sha = self._observed_sha(out, 'SOURCE_SHA_')
        if source_sha != self._expected_sha(task, 'baseline_source_sha256'):
            raise RuntimeError(f'{task.task_id}: baseline source SHA-256 mismatch in the pod (got {source_sha})')
        ctx['baseline_source_sha256'] = source_sha

        # libpq rejects Prisma's `?schema=` parameter, so the psql/pg_restore URL is the same one minus the query.
        libpq_url = POD_DATABASE_URL.split('?', 1)[0]
        # --no-owner/--no-acl: the dump names roles that do not exist in this pod.
        out = sandbox.run(
            f'echo DATABASE_SHA_$(sha256sum {POD_BASELINE_DB} | cut -d" " -f1) && '
            f'pg_restore -d {shlex.quote(libpq_url)} --no-owner --no-acl -j 4 {POD_BASELINE_DB} '
            f'>/tmp/db_restore.log 2>&1; echo RESTORE_$?; '
            f'psql {shlex.quote(libpq_url)} -tAc "SELECT count(*) FROM information_schema.tables '
            f'WHERE table_schema=\'public\'"; tail -3 /tmp/db_restore.log', timeout=1800)
        tables = 0
        for line in out.splitlines():
            if line.strip().isdigit():
                tables = int(line.strip())
        # pg_restore's exit code counts harmless errors (the dump recreates `public`; a 17.x dump sets parameters a
        # 16 server does not know), so it is not the test. Zero tables means an empty app whatever the model does.
        if tables == 0:
            raise RuntimeError(f'{task.task_id}: baseline database restored 0 tables into the pod Postgres '
                               f'(got: {out[-500:]})')
        database_sha = self._observed_sha(out, 'DATABASE_SHA_')
        if database_sha != self._expected_sha(task, 'baseline_database_sha256'):
            raise RuntimeError(f'{task.task_id}: baseline database SHA-256 mismatch in the pod (got {database_sha})')
        ctx['baseline_database_sha256'] = database_sha
        ctx['baseline_db_tables'] = tables
        self._apply_baseline_patch(sandbox, task, ctx, libpq_url)
        self._write_baseline_env(sandbox, task, ctx)

        sandbox.run(f'cd {q} && ' + ' && '.join(YARN_CONFIG_COMMANDS) + '; echo yarn-configured', timeout=300)
        out = sandbox.run(f'cd {q} && yarn install >/tmp/baseline_yarn.log 2>&1; echo YARN_$?; '
                          f'tail -5 /tmp/baseline_yarn.log', timeout=3600)
        if 'YARN_0' not in out:
            raise RuntimeError(f'{task.task_id}: `yarn install` failed on the baseline tree (got: {out[-600:]})')
        # The generated client is gitignored, so absent from the baseline; NextProject strips any absolute
        # `output =` first. Fatal: an app that cannot build would score every model as a build failure.
        NextProject(sandbox, APP_DIRECTORY, task_id=task.task_id).prisma_generate()

        excludes = '\\n'.join(GIT_NEVER_COMMIT)
        out = sandbox.run(
            f'cd {q} && git init -q 2>/dev/null; printf "{excludes}\\n" >> .git/info/exclude && git add -A && '
            f'git -c user.email=livebench@example.invalid -c user.name=livebench commit -q -m baseline && '
            f'git tag -f {BASELINE_COMMIT_TAG} && echo BASELINE_COMMITTED', timeout=600)
        if 'BASELINE_COMMITTED' not in out:
            # The instrument checkpoints relative to this commit and refuses to start without it.
            logging.warning(f'[{task.task_id}] baseline commit failed: {out[-300:]}')
            ctx['baseline_commit_failed'] = True
        logging.info(f'[{task.task_id}] baseline scaffolded: {tables} db tables, app url {ctx.get("app_url")}')

    def setup(self, sandbox: SandboxClient, task: TaskRecord, ctx: dict):
        ctx['app_dir'] = APP_DIRECTORY
        ctx['dev_server_port'] = DEV_SERVER_PORT
        ctx['dev_server_url'] = DEV_SERVER_URL
        # The address the driver drives, resolved by the runner before setup, so NEXTAUTH_URL can name it.
        ctx['app_url'] = (ctx.get('published') or {}).get(APP_PORT_NAME)
        ctx['is_edit_task'] = bool(task.raw.get('baseline_web_app_project_id'))
        if not ctx['is_edit_task']:
            raise RuntimeError(f'{task.task_id}: long_agentic_app tasks start from a baseline app')
        self._setup_edit_baseline(sandbox, task, ctx)
        L.prepare(sandbox, task, ctx, lambda ref: self._load_eval_file(ref, task))

    # --- turn boundaries ----------------------------------------------------------------------

    def on_turn_boundary(self, sandbox, task, ctx, stats, completed_turn, next_turn):
        L.run_phase(_TaskEvalFiles(self, task), sandbox, task, ctx, completed_turn)

    def on_partial_turn_boundary(self, sandbox, task, ctx, stats, completed_turn, next_turn):
        # Commit and restart the exact build measured for the completed phase, without delivering the next phase.
        L.run_phase(_TaskEvalFiles(self, task), sandbox, task, ctx, completed_turn, final=True, deliver_next=False)

    def finalize(self, sandbox: SandboxClient, task: TaskRecord, ctx: dict, stats: LoopStats):
        """Run the guarded last phase, then score from the committed boundaries."""
        if ctx.get('stopped_after_turn'):
            # The partial boundary already restarted the exact build it measured.
            pass
        elif L.final_phase_ready(task, ctx, stats):
            L.run_phase(_TaskEvalFiles(self, task), sandbox, task, ctx, len(task.turns), final=True)
        else:
            # The final turn was never reached or an earlier phase is missing. Build and serve for diagnosis only; the
            # future business history is not invented.
            app = NextProject(sandbox, APP_DIRECTORY, task_id=task.task_id, port=SERVE_PORT, host=BIND_ALL)
            served = False
            try:
                app.relax_type_errors()
                app.build()
                ctx['final_build_passed'] = True
            except Exception as e:  # noqa: BLE001 - candidate build failure is a measured app outcome
                ctx['final_build_passed'] = False
                ctx['build_error'] = f'{type(e).__name__}: {e}'
            if ctx['final_build_passed']:
                try:
                    app.start()
                    app.wait_ready()
                    served = True
                except Exception as e:  # noqa: BLE001 - do not relabel candidate startup as environment
                    ctx['build_error'] = f'production start failed: {type(e).__name__}: {e}'
            ctx['served'] = served
            ctx['hostname'] = ctx.get('app_url') if served else None
        if ctx.get('env_fault') or stats.finish_reason in ('error', 'env_fault'):
            return
        result = grade(Path(ctx['out_dir']) / task.task_id, task.task_id, len(task.turns))
        ctx['score'], ctx['grade_detail'] = result['score'], result

    def result_row(self, task: TaskRecord, ctx: dict, stats: LoopStats, transcript_path: Optional[Path]) -> dict:
        metrics = {
            'loop_iterations': stats.iterations,
            'iteration_limit': self.iteration_limit,
            'total_tool_calls': len(stats.tool_calls),
            'llm_calls': stats.llm_calls,
            'builds_run': ctx.get('builds_run', 0),
            'final_build_passed': bool(ctx.get('final_build_passed')),
            'served': bool(ctx.get('served')),
            'turns_sent': ctx.get('turns_sent', 1),
            'turns_expected': ctx.get('turns_expected', 1),
            'num_console_execs': ctx.get('num_console_execs', 0),
            'db_reachable': ctx.get('db_reachable'),
            'unavailable_capabilities': sorted(set(ctx.get('unavailable_capabilities') or [])),
            'prompt_version': APP_PROMPT_VERSION,
            'baseline_db_tables': ctx.get('baseline_db_tables'),
            'baseline_patch_sha256': ctx.get('baseline_patch_sha256'),
        }
        if ctx.get('build_error'):
            metrics['build_error'] = ctx['build_error']
        diag = L.diagnostics(ctx)
        if diag is not None:
            metrics['longitudinal_diagnostics'] = diag
            metrics['longitudinal_phases'] = len(diag['phases'])
            metrics['longitudinal_status'] = diag['status']
        detail = ctx.get('grade_detail') or {}
        return {
            'task_id': task.task_id, 'task_type': self.task_type,
            'score': ctx.get('score'), 'grade_flags': detail.get('flags', []), 'grade_detail': detail,
            'env_fault': ctx.get('env_fault'),
            'turns_completed': ctx.get('turns_completed'), 'turns_expected': len(task.turns),
            'finish_reason': 'env_fault' if ctx.get('env_fault') and stats.finish_reason != 'error' else stats.finish_reason,
            'duration': stats.duration, 'error': stats.error or ctx.get('env_fault'),
            'hostname': ctx.get('hostname'), 'env_vars': ctx.get('env_vars') or {},
            'metrics': metrics, 'provenance': ctx.get('provenance', {}),
        }


SUITE = LongAgenticAppSuite
