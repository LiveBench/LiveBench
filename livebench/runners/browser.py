"""browser: operate a frozen Next.js + Prisma + Postgres fixture app through a real browser.

A port of the private browser suite, step for step. Each task is a directory under tasks/browser/<task>/:

  records.jsonl   task_id, request, seed_manifest (the overrides the fixture's seed applies), eval (the expected
                  answer and the checks livebench/judges/browser.py runs), fixture {name, archive, sha256, baseline_git_sha}
  fixture/        the app, as a tarball rooted at web/ with its yarn.lock; pinned by sha256 in the record
  rescore.py      optional: the task's own rubric scorer (livebench/judges/browser.py task_rescorer)

Setup unpacks the fixture to <home>/<fixture name>/web and points .env at the per-task Postgres
(Suite.needs_fixture_db). It installs, generates the prisma client, pushes the schema and seeds through the fixture's
own scripts/bench_seed.mjs with the manifest. Then it builds, serves on :3000 (`next start`, never `next dev`), empties
the app's request log and opens the front page. The model has browser tools only: screenshots in, clicks and typing out.
After its last turn, the suite reads the request log and the task's oracle queries out of the fixture DB, then grades
the bundle with livebench/judges/browser.py (grade_bundle): 0 or 100 from the answer and end state, or an abstention when the
harness produced no signal.

The answer to a read-only task is only reachable by browsing the app, so the judge also needs proof that the run
browsed: the zeroed request log, or the loop's own browser-tool counters.
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import shlex
from pathlib import Path
from typing import Optional

from livebench.harness.loop import LoopStats
from livebench.harness.sandbox.client import SandboxClient
from livebench.harness.tools.base import Tool
from livebench.harness.tools.browser import (CLIENT_ID, DISPLAY_DIMS, BrowserActTool, BrowserReadPageTool, OpenURLTool,
                                   SubmitAnswerTool, coordinate_guidance)
from livebench.harness.tools.stop import StopTool
from livebench.judges.browser import grade_bundle
from livebench.runners.base import Suite, TaskRecord
from livebench.runners.next_project import NextProject
from livebench.runners.sandbox_io import push_files

TASK_TYPE = 'browser'
SANDBOX_HOME = os.environ.get('LIVEBENCH_SANDBOX_HOME', '/home/ubuntu')
ITERATION_LIMIT = 150
WRAP_UP_AT = 130
# The browser prompt's version at port time (v4: clicks in the screenshot's own coordinate space).
PROMPT_VERSION = 'v4'
PROD_SERVER_PORT = 3000
PROD_SERVER_URL = f'http://localhost:{PROD_SERVER_PORT}'
BENCH_SEED_SCRIPT = 'scripts/bench_seed.mjs'
# Where the fixtures' seed scripts look for the manifest: <app root>/bench_manifest.json (some also take the path as
# argv[2], so both are given). A manifest written anywhere else silently skips every override.
BENCH_MANIFEST_FILENAME = 'bench_manifest.json'
# The per-task Postgres (livebench/harness/sandbox/*_backend.py); the app, prisma and the seed read it through .env.
FIXTURE_DATABASE_URL = 'postgresql://postgres:postgres@localhost:5432/fixture?schema=public'
POD_FIXTURE_ARCHIVE = '/tmp/fixture.tar.gz'

# Verbatim from the scored suite. {coordinate_guidance} is native 1:1 pixels, or the model's grid when its config sets
# coordinate_grid (livebench/harness/tools/browser.py).
SYSTEM_PROMPT = """You are operating a web application through a real browser to complete a task, exactly as a careful human user would: by looking at the page and clicking, typing, and scrolling.

Current date: {current_date}. User timezone: {timezone}.

# The browser
- The application under test is already running at {prod_server_url}. The browser is open on its front page.
- browser_act performs mouse and keyboard actions on the page and returns a fresh screenshot of the page after each call. {coordinate_guidance}
- Native dropdown (<select>) menus do not render in screenshots — use browser_act's select_option action instead of clicking the open menu.
- browser_open navigates to a URL (stay on {prod_server_url} unless the task says otherwise); a screenshot of the loaded page is returned.
- browser_read_page returns the visible text of the current page after JavaScript has run — cheaper than screenshots for reading long content, but it cannot click, and layout/visual details only appear in screenshots.
- Some pages take time to load or process actions; use browser_act's wait action and re-screenshot rather than assuming a click failed.
- Developer tools and script execution are not available. Calling the app's own API instead of using its interface is not a solution here — the point is to operate the app the way a person would. If a control genuinely does not work, report that as the outcome.

# Completing the task
- If the task asks you to report anything back — a value, a count, a status, anything it illustrates with a "Reply like: ..." example — you MUST call submit_answer exactly once with that reply in the requested form. This holds just as much when the task ALSO asked you to change things: doing the work and then describing it in prose is not submitting an answer. Only a submit_answer call counts. The answer must come from what you actually saw in the app — never from general knowledge or guessing. If what the task asks for does not exist in the app, submit the answer "infeasible" with a one-line reason.
- If the task asks you to change something in the app (create, edit, order, book, delete), perform it fully through the browser and confirm from the page that it actually took effect before you report anything. What you report must match what the app really shows — report failures as failures.
- Call stop only when the task asked you to change things and asked for nothing to be reported back.
- You have at most {iteration_limit} turns. Budget them: look, act, verify, finish."""

# The evidence reader, verbatim from the scored suite. Runs in the fixture project dir with .env present and emits one
# BENCH_EVIDENCE_JSON line. __ORACLE_QUERIES__ is replaced with the task's [{key, sql}] list (repo-controlled,
# SELECT-only by contract).
_EVIDENCE_SCRIPT = r"""
const fs=require('fs');
for(const l of fs.readFileSync('.env','utf8').split('\n')){const m=l.match(/^([A-Z0-9_]+)="?([^"\n]*)"?\s*$/);if(m&&!process.env[m[1]])process.env[m[1]]=m[2];}
const {PrismaClient}=require('@prisma/client');
const p=new PrismaClient();
const ORACLE_QUERIES=__ORACLE_QUERIES__;
const scalar=(v)=>{if(typeof v==='bigint')return Number(v);if(v&&typeof v==='object'&&typeof v.toNumber==='function')return v.toNumber();return v;};
const readLog=async()=>{
 for(const d of ['benchRequestLog','bench_request_log','BenchRequestLog']){
  if(p[d]&&typeof p[d].findMany==='function'){try{return await p[d].findMany({orderBy:{id:'asc'}});}catch(e){}}
 }
 for(const t of ['bench_request_log','"BenchRequestLog"','"bench_request_log"']){
  try{return await p.$queryRawUnsafe('SELECT id, method, path, ts FROM '+t+' ORDER BY id ASC');}catch(e){}
 }
 throw new Error('bench_request_log unreadable via delegate or raw SQL');
};
(async()=>{
 const rows=await readLog();
 const paths={};
 for(const r of rows){const k=r.method+' '+r.path.split('?')[0];paths[k]=(paths[k]||0)+1;}
 const oracle={};
 for(const q of ORACLE_QUERIES){
  try{const r=await p.$queryRawUnsafe(q.sql);oracle[q.key]=(r&&r[0])?scalar(Object.values(r[0])[0]):null;}
  catch(e){oracle[q.key]='ORACLE_ERR:'+(e&&e.message?e.message.slice(0,200):'unknown');}
 }
 console.log('BENCH_EVIDENCE_JSON '+JSON.stringify({rows:rows.length,get_rows:rows.filter(r=>r.method==='GET').length,
  non_get_rows:rows.filter(r=>r.method!=='GET').length,
  first_ts:rows[0]?rows[0].ts:null,last_ts:rows.length?rows[rows.length-1].ts:null,
  paths:Object.fromEntries(Object.entries(paths).slice(0,40)),oracle}));
 await p.$disconnect();
})().catch(e=>{console.log('BENCH_EVIDENCE_ERR '+(e&&e.message));process.exit(1);});
"""

# Empty bench_request_log so the judge's positive control (get_rows > 0) means the MODEL browsed, not the harness's
# own readiness curl. Same probe spellings as the reader. Its success is recorded on the run marker: a miss must not
# read as an armed control.
_RESET_SCRIPT = (
    "const fs=require('fs');"
    "for(const l of fs.readFileSync('.env','utf8').split('\\n')){"
    "const m=l.match(/^([A-Z0-9_]+)=\"?([^\"\\n]*)\"?\\s*$/);if(m&&!process.env[m[1]])process.env[m[1]]=m[2];}"
    "const {PrismaClient}=require('@prisma/client');const p=new PrismaClient();"
    "(async()=>{"
    " for(const d of ['benchRequestLog','bench_request_log','BenchRequestLog']){"
    "  if(p[d]&&typeof p[d].deleteMany==='function'){try{await p[d].deleteMany({});"
    "   console.log('BENCH_LOG_RESET ok');await p.$disconnect();return;}catch(e){}}}"
    " for(const t of ['bench_request_log','\"BenchRequestLog\"','\"bench_request_log\"']){"
    "  try{await p.$executeRawUnsafe('DELETE FROM '+t);"
    "   console.log('BENCH_LOG_RESET ok');await p.$disconnect();return;}catch(e){}}"
    " console.log('BENCH_LOG_RESET failed');await p.$disconnect();"
    "})().catch(e=>{console.log('BENCH_LOG_RESET failed '+(e&&e.message));});"
)


def fixture_archive(task: TaskRecord) -> bytes:
    """The task's fixture tarball, refused unless it matches the sha256 the record pins."""
    fx = task.raw['fixture']
    data = (task.source.parent / fx['archive']).read_bytes()
    got = hashlib.sha256(data).hexdigest()
    if got != fx['sha256']:
        raise RuntimeError(f"{task.task_id}: fixture {fx['archive']} sha256 {got[:12]} != pinned {fx['sha256'][:12]}")
    return data


def app_dir_for(task: TaskRecord) -> str:
    return f"{SANDBOX_HOME}/{task.raw['fixture']['name']}/web"


class BrowserSuite(Suite):
    task_type = TASK_TYPE
    task_file = 'tasks/browser'
    iteration_limit = ITERATION_LIMIT
    wrap_up_at = WRAP_UP_AT
    uses_images = True
    # A text-only turn is nudged up to three times instead of ending the run (one model family writes ~3% of its tool
    # calls as plain text). The counter resets on any tool call.
    bare_text_reprompts = 3
    bare_text_nudge = ('You ended your message without calling a tool. If you still need to act or verify, continue with '
                       'the browser tools. When finished, call submit_answer with the requested reply if the task asks you '
                       'to report anything, even if it also asks for changes. Call stop only if the task asks for changes '
                       'and no reply.')
    # Every fixture is Next.js + Prisma + Postgres: without the per-task database every task fails at setup.
    needs_fixture_db = True
    # Node 22, Yarn 4.10 and the yarn global folder the fixtures' .yarnrc.yml names, plus the base image's browser:
    # sandbox/app/Dockerfile.
    image_env = 'LIVEBENCH_APP_SANDBOX_IMAGE'

    # --- prompt / tools -----------------------------------------------------------------------

    def system_prompt(self, task: TaskRecord, ctx: dict) -> str:
        return SYSTEM_PROMPT.format(current_date=ctx['current_date'], timezone=ctx['timezone'],
                                    prod_server_url=PROD_SERVER_URL, iteration_limit=self.iteration_limit,
                                    coordinate_guidance=coordinate_guidance(ctx.get('coordinate_grid')))

    def tools(self, sandbox: SandboxClient, ctx: dict) -> list[Tool]:
        ctx.setdefault('unsupported_actions', [])
        return [BrowserActTool(sandbox, ctx), OpenURLTool(sandbox, ctx), BrowserReadPageTool(sandbox, ctx),
                SubmitAnswerTool(sandbox, ctx), StopTool(sandbox, ctx)]

    # --- staging + serving --------------------------------------------------------------------

    def setup(self, sandbox: SandboxClient, task: TaskRecord, ctx: dict):
        fx = task.raw['fixture']
        app_dir = app_dir_for(task)
        q = shlex.quote(app_dir)
        manifest = task.raw.get('seed_manifest') or {}
        ctx.update(fixture_name=fx['name'], app_dir=app_dir, expected_fixture_git_sha=fx.get('baseline_git_sha'),
                   manifest=manifest)

        push_files(sandbox, {Path(POD_FIXTURE_ARCHIVE).name: fixture_archive(task)}, str(Path(POD_FIXTURE_ARCHIVE).parent))
        out = sandbox.run(f'rm -rf {q} && mkdir -p {q} && tar -xzf {POD_FIXTURE_ARCHIVE} --strip-components=1 -C {q} && '
                          f'rm -f {POD_FIXTURE_ARCHIVE} && echo EXTRACTED $(ls {q} | wc -l)', timeout=900)
        if 'EXTRACTED' not in out or 'package.json' not in sandbox.run(f'ls {q}'):
            raise RuntimeError(f"{task.task_id}: fixture {fx['name']} did not extract (got: {out[:400]})")
        # Point the app, the seed and prisma at the per-task Postgres.
        sandbox.run(f'cd {q} && {{ grep -v "^DATABASE_URL=" .env 2>/dev/null; '
                    f'echo DATABASE_URL={shlex.quote(FIXTURE_DATABASE_URL)}; }} > .env.new && mv .env.new .env')

        self._seed_and_serve(sandbox, task, app_dir, manifest)

        request_log_reset = self._reset_request_log(sandbox, app_dir)
        ctx['request_log_reset'] = request_log_reset
        # The shipped fixture is a tarball, not a git checkout: the observed sha is null, which the judge counts as
        # unattested, never as a mismatch. The tarball's own identity is enforced above (fixture_archive).
        ctx['fixture_git_sha'] = None
        ctx['run_marker'] = {'task_id': task.task_id, 'request_log_reset': request_log_reset,
                             'llm_name': ctx.get('model_name'), 'fixture_git_sha': None,
                             'fixture_sha256': fx['sha256'], 'prompt_version': PROMPT_VERSION,
                             'coordinate_grid': ctx.get('coordinate_grid')}
        # Open the app's front page so the model's first screenshot is the app, as the prompt promises.
        try:
            # The scored payload: a fixed display_dims, not the last screenshot's size (there is none yet).
            sandbox.post('performAction', {'client_id': CLIENT_ID, 'display_dims': DISPLAY_DIMS,
                                           'action': 'go_to_url', 'url': PROD_SERVER_URL})
        except Exception as e:  # noqa: BLE001 - the model's first browser_open still lands the page
            logging.warning(f'[{task.task_id}] front-page open failed (non-fatal): {e}')

    def _seed_and_serve(self, sandbox: SandboxClient, task: TaskRecord, app_dir: str, manifest: dict):
        # The model browses over loopback from inside the same pod, so next's default bind is fine.
        app = NextProject(sandbox, app_dir, task_id=task.task_id, port=PROD_SERVER_PORT)
        app.install()
        app.prisma_generate()
        app.prisma_db_push()
        b64m = base64.b64encode(json.dumps(manifest).encode()).decode()
        app.run(f'echo {b64m} | base64 -d > {BENCH_MANIFEST_FILENAME} && echo wrote')
        out = app.step(f'node {BENCH_SEED_SCRIPT} {BENCH_MANIFEST_FILENAME}', 'SEED', '/tmp/bench_seed.log', tail=8,
                       timeout=900)
        # A seed that never saw the manifest still exits 0, and the task would then run against a world its expected
        # answer does not describe. Refuse it.
        if any(k != 'seed_version' for k in manifest) and 'No bench_manifest.json found' in out:
            raise RuntimeError(f'{task.task_id}: seed ran without the manifest; overrides {sorted(manifest)} not applied')
        app.relax_type_errors()
        app.build()
        app.start()
        app.wait_ready()

    def _reset_request_log(self, sandbox: SandboxClient, app_dir: str) -> bool:
        out = NextProject(sandbox, app_dir).node_script(_RESET_SCRIPT, timeout=120)
        ok = 'BENCH_LOG_RESET ok' in out
        if not ok:
            logging.error(f'[browser] could not zero bench_request_log; positive control reported unknown: {out[-300:]}')
        return ok

    def user_message(self, task: TaskRecord, ctx: dict) -> str:
        return task.request

    # --- evidence capture + grading -----------------------------------------------------------

    def finalize(self, sandbox: SandboxClient, task: TaskRecord, ctx: dict, stats: LoopStats):
        try:
            ctx['browser_evidence'] = self._capture_evidence(sandbox, task, ctx)
        except Exception as e:  # an evidence-capture fault abstains the row, never scores it 0
            logging.exception(f'[{task.task_id}] evidence capture failed')
            ctx['env_fault'] = f'evidence capture failed: {type(e).__name__}: {e}'
            ctx['browser_evidence'] = None
            ctx['fixture_unreachable'] = f'{type(e).__name__}: {e}'
        bundle = self.bundle(task, ctx, stats)
        cache = Path(ctx['out_dir']) / task.task_id / 'grading' if ctx.get('out_dir') else None
        result = grade_bundle(bundle, cache)
        ctx['score'] = None if 'abstain' in result else result['score'] / 100
        ctx['grade_detail'] = result

    def _capture_evidence(self, sandbox: SandboxClient, task: TaskRecord, ctx: dict) -> Optional[dict]:
        app_dir = ctx.get('app_dir')
        if not app_dir:
            return None
        oracle_queries = (task.eval or {}).get('oracle_queries') or []
        script = _EVIDENCE_SCRIPT.replace('__ORACLE_QUERIES__', json.dumps(oracle_queries))
        out = NextProject(sandbox, app_dir).node_script(script, timeout=180)
        for line in out.splitlines():
            if line.startswith('BENCH_EVIDENCE_JSON '):
                return json.loads(line[len('BENCH_EVIDENCE_JSON '):])
        raise RuntimeError(f'no BENCH_EVIDENCE_JSON in evidence output: {out[-400:]}')

    def _metrics(self, ctx: dict, stats: LoopStats) -> dict:
        metrics = {
            'num_browser_actions': ctx.get('num_browser_actions', 0),
            'num_browser_opens': ctx.get('num_browser_opens', 0),
            'num_page_reads': ctx.get('num_page_reads', 0),
            'num_browser_errors': ctx.get('num_browser_errors', 0),
            'browser_error_samples': ctx.get('browser_error_samples') or None,
            'loop_iterations': stats.iterations,
            'iteration_limit': self.iteration_limit,
            'llm_name': ctx.get('model_name'),
            'answer_submitted': bool(ctx.get('answer_submitted')),
            'total_tool_calls': len(stats.tool_calls),
            'llm_calls': stats.llm_calls,
            'llm_latency_s': round(stats.llm_latency, 1),
        }
        if ctx.get('env_fault'):
            metrics['env_fault'] = ctx['env_fault']
        return metrics

    def bundle(self, task: TaskRecord, ctx: dict, stats: LoopStats) -> dict:
        """What the judge grades: everything is captured here, while the fixture database is alive."""
        answer = ctx.get('answer')
        return {
            'task_id': task.task_id, 'request': task.request, 'eval': task.eval, 'manifest': ctx.get('manifest'),
            'browser_answer': {'answer': answer} if answer is not None else None,
            'browser_final_prose': ctx.get('final_text'),
            'browser_run_marker': ctx.get('run_marker'),
            'browser_evidence': ctx.get('browser_evidence'),
            'browser_stalls': {'counts': ctx.get('stall_counts', {}), 'ended_run': bool(ctx.get('stall_ended_run')),
                               'loop_iterations': stats.iterations, 'iteration_limit': self.iteration_limit,
                               'answer_submitted': bool(ctx.get('answer_submitted'))},
            'browser_unsupported_actions': sorted(ctx.get('unsupported_actions') or []) or None,
            'browser_fixture_health': {'watched': True, 'heals': ctx.get('fixture_heals', []),
                                       'unreachable': ctx.get('fixture_unreachable')},
            'debug_info_metrics': self._metrics(ctx, stats),
            'provenance': {'prompt_version': PROMPT_VERSION, 'coordinate_grid': ctx.get('coordinate_grid'),
                           'iteration_limit': self.iteration_limit, 'fixture_name': ctx.get('fixture_name'),
                           'fixture_git_sha': ctx.get('fixture_git_sha'),
                           'expected_fixture_git_sha': ctx.get('expected_fixture_git_sha'),
                           'request_log_reset': ctx.get('request_log_reset')},
        }

    def result_row(self, task: TaskRecord, ctx: dict, stats: LoopStats, transcript_path: Optional[Path]) -> dict:
        b = self.bundle(task, ctx, stats)
        return {
            **b, 'task_type': TASK_TYPE,
            'score': ctx.get('score'), 'grade_detail': ctx.get('grade_detail'), 'env_fault': ctx.get('env_fault'),
            'finish_reason': 'env_fault' if ctx.get('env_fault') and stats.finish_reason != 'error' else stats.finish_reason,
            'duration': stats.duration, 'error': stats.error or ctx.get('env_fault'),
            'metrics': b['debug_info_metrics'],
            'provenance': {**ctx.get('provenance', {}), **b['provenance']},
        }


SUITE = BrowserSuite
