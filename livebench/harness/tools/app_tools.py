"""The tools the app system prompt promises the model (livebench/runners/long_agentic_app.py).

The prompt is pinned for parity with the harness this suite was originally scored on, so every tool it names has to
exist here: advertising a tool the model cannot call is worse than omitting it, but the prompt cannot be edited
without breaking that comparison. Each tool is implemented as faithfully as a standalone harness allows, and the two
that depend on provisioning a sandbox cannot do say so plainly rather than pretending.

  set_env_var             real -- persists to the app's .env, which the build and server read
  initialize_postgres_db  real -- points DATABASE_URL at the per-pod Postgres (Suite.needs_fixture_db)
  initialize_auth         real -- next-auth ships in the app; this writes its secrets
  initialize_llm_apis     UNAVAILABLE -- needs provisioned model credentials
  initialize_cloud_storage UNAVAILABLE -- needs a provisioned bucket and credentials
  dev_server              real -- start/logs/stop for `yarn dev`
  run_build               real -- the same production build the harness packages with
  browser_console_exec    real -- page.evaluate via the sandbox's browser (sandbox/server.py execute_javascript)

The two unavailable ones return a clear, non-crashing message telling the model to build without that capability.
No shipped task needs either.
"""
from __future__ import annotations

import json
import shlex

from livebench.harness.tools.base import Tool, ToolParam, ToolResult, truncate_text
from livebench.harness.tools.browser import CLIENT_ID, DISPLAY_DIMS
from livebench.harness.tools.common import parse_computer_response
from livebench.runners.next_project import BUILD_HEAP, NODE_ACTIVATE

# The per-pod Postgres (Suite.needs_fixture_db: a sidecar on k8s, a second container sharing the network namespace on
# Docker). Same credentials both backends create.
POD_DATABASE_URL = 'postgresql://postgres:postgres@localhost:5432/fixture?schema=public'
DEV_SERVER_LOG = '/tmp/next_dev.log'
BUILD_LOG = '/tmp/next_build.log'
# Tool output the model sees is capped well below the loop's limit: a failed `next build` can run to
# hundreds of KB of stack traces, and the useful part is the first errors.
BUILD_OUTPUT_TOKENS = 6 * 1024


class _AppTool(Tool):
    """Base for tools that act on the task's app directory, which setup() records in ctx."""

    @property
    def app_dir(self) -> str:
        return self.ctx['app_dir']

    @property
    def q(self) -> str:
        return shlex.quote(self.app_dir)

    def sh(self, cmd: str, timeout: int = 120, node: bool = False) -> str:
        prefix = NODE_ACTIVATE if node else ''
        resp = self.sandbox.execute_command(f'cd {self.q} && {prefix}{cmd}', timeout=timeout, isolated=True)
        return parse_computer_response(resp, clean_ascii=True) or ''


class SetEnvVarTool(_AppTool):
    name = 'set_env_var'
    description = ('Set an environment variable for the application. The value is persisted to the project '
                   'and picked up by the dev server and the production build. Use this instead of editing .env '
                   'by hand.')
    parameters = [
        ToolParam('key', 'string', 'Variable name, e.g. NEXT_PUBLIC_APP_NAME.'),
        ToolParam('value', 'string', 'Value to set.'),
    ]

    def validate(self, params: dict):
        err = super().validate(params)
        if err:
            return err
        key = str(params.get('key', ''))
        # A key with '=' or a newline would write a line that parses back as a DIFFERENT variable,
        # so reject it rather than silently corrupting .env.
        if not key or '=' in key or '\n' in key or ' ' in key:
            return f'REJECTED: {key!r} is not a valid environment variable name'
        return None

    def run(self, params: dict) -> ToolResult:
        key, value = params['key'], str(params['value'])
        if '\n' in value:
            return ToolResult(content='Value must be a single line; .env cannot represent embedded newlines.')
        # Rewrite rather than append: a second set_env_var on the same key must replace the first, or
        # the app reads whichever line dotenv happens to win with.
        line = f'{key}={shlex.quote(value)}' if (' ' in value or '"' in value) else f'{key}={value}'
        self.sh(f'{{ grep -v {shlex.quote("^" + key + "=")} .env 2>/dev/null; echo {shlex.quote(line)}; }} > .env.new && mv .env.new .env')
        recorded = self.ctx.setdefault('env_vars', {})
        recorded[key] = value
        return ToolResult(content=f'Set {key}. It is available to the dev server and the production build.')


class InitializePostgresDbTool(_AppTool):
    name = 'initialize_postgres_db'
    description = ('Provision a Postgres database for this application and write DATABASE_URL. Call once, '
                   'then define your models in prisma/schema.prisma and apply them with `yarn prisma db push`.')
    parameters: list[ToolParam] = []

    def run(self, params: dict) -> ToolResult:
        if self.ctx.get('db_initialized'):
            return ToolResult(content='The database is already provisioned and DATABASE_URL is set.')
        self.sh(f'{{ grep -v "^DATABASE_URL=" .env 2>/dev/null; echo DATABASE_URL={shlex.quote(POD_DATABASE_URL)}; }} '
                '> .env.new && mv .env.new .env')
        self.ctx.setdefault('env_vars', {})['DATABASE_URL'] = POD_DATABASE_URL
        # PROBE, and call a failure what it is. The database exists only when the runner created it
        # (Suite.needs_fixture_db); without a probe a missing database surfaces turns later as a
        # `prisma db push` failure that reads as a model failure. A bare TCP check answers in
        # milliseconds and does not depend on the schema or a generated client.
        probe = self.sh('(exec 3<>/dev/tcp/localhost/5432) 2>/dev/null && echo DB_OPEN || echo DB_CLOSED',
                        timeout=60)
        reachable = 'DB_OPEN' in probe
        self.ctx['db_initialized'] = True
        self.ctx['db_reachable'] = reachable
        if not reachable:
            self.ctx['env_fault'] = ('no Postgres answering on localhost:5432 -- this suite needs the per-pod '
                                     'fixture database (Suite.needs_fixture_db)')
            return ToolResult(content='DATABASE_URL is set, but nothing is answering on the database port. That '
                                      'is an environment fault, not anything you did. Build what you can without '
                                      'persistence; the run is flagged.')
        return ToolResult(content='Provisioned Postgres and wrote DATABASE_URL to the project environment. '
                                  'Define your models in prisma/schema.prisma and run `yarn prisma db push` '
                                  'to apply them.')


class InitializeAuthTool(_AppTool):
    name = 'initialize_auth'
    description = 'Set up authentication for this application (next-auth and NEXTAUTH_SECRET).'
    parameters: list[ToolParam] = []

    def run(self, params: dict) -> ToolResult:
        secret = self.sh('openssl rand -base64 32 2>/dev/null | tr -d "\\n"').strip() or 'livebench-dev-secret'
        url = self.ctx.get('app_url') or 'http://localhost:3000'
        for key, value in (('NEXTAUTH_SECRET', secret), ('NEXTAUTH_URL', url)):
            self.sh(f'{{ grep -v {shlex.quote("^" + key + "=")} .env 2>/dev/null; echo {key}={shlex.quote(value)}; }} '
                    '> .env.new && mv .env.new .env')
            self.ctx.setdefault('env_vars', {})[key] = value
        self.ctx['auth_initialized'] = True
        return ToolResult(content='Authentication is set up: next-auth is available in the template and '
                                  f'NEXTAUTH_SECRET and NEXTAUTH_URL ({url}) are set.')


class _UnavailableTool(_AppTool):
    """A capability a hosted platform provisions and a standalone pod cannot.

    It returns a message rather than raising: the model should hear a clear "not available here,
    build without it" and carry on, not lose a turn to an error it cannot act on. No shipped task
    needs one of these, so this should never fire on a real run.
    """
    capability = ''
    guidance = ''

    def run(self, params: dict) -> ToolResult:
        self.ctx.setdefault('unavailable_capabilities', []).append(self.name)
        return ToolResult(content=f'{self.capability} is not available in this environment. {self.guidance}')


class InitializeLlmApisTool(_UnavailableTool):
    name = 'initialize_llm_apis'
    description = 'Provision API access so the application itself can call language models (an API key).'
    parameters: list[ToolParam] = []
    capability = 'Provisioned LLM API access'
    guidance = ('This sandbox has no outbound model credentials to grant. Implement the requested behaviour '
                'without calling a language model at runtime.')


class InitializeCloudStorageTool(_UnavailableTool):
    name = 'initialize_cloud_storage'
    description = 'Provision object storage (a bucket and credentials) so the application can store user files.'
    parameters: list[ToolParam] = []
    capability = 'Provisioned cloud object storage'
    guidance = ('This sandbox has no bucket to grant. If the application needs to keep uploaded files, store '
                'them on the local filesystem or in the database instead.')


class DevServerTool(_AppTool):
    name = 'dev_server'
    description = ("Control the application's development server. 'start' launches `yarn dev` and waits until it "
                   "answers an HTTP request; 'logs' returns the tail of its stdout and stderr, where server-side "
                   "exceptions, failed requests and Prisma errors surface; 'stop' shuts it down.")
    parameters = [ToolParam('action', {'type': 'string', 'enum': ['start', 'logs', 'stop']}, 'What to do.')]

    def run(self, params: dict) -> ToolResult:
        action = params['action']
        port = self.ctx.get('dev_server_port', 3000)
        if action == 'stop':
            self.sh('pkill -f "next dev" 2>/dev/null; pkill -f "next-server" 2>/dev/null; sleep 1; echo stopped')
            self.ctx['dev_server_running'] = False
            return ToolResult(content='Dev server stopped.')
        if action == 'logs':
            out = self.sh(f'tail -100 {DEV_SERVER_LOG} 2>/dev/null || echo "(no dev server log yet)"')
            return ToolResult(content=truncate_text(out or '(dev server log is empty)'))
        # `next dev` and `next build` write the same .next directory, so a build running underneath a
        # dev server corrupts both. run_build stops the server before building; the reverse ordering
        # is enforced here so a start cannot race a build that is still writing.
        # Defensive: a standalone build's node_modules symlink under .next must never be there when
        # `next dev` cleans .next (see NextProject.build).
        self.sh(f'rm -rf .next/standalone; nohup yarn dev -p {port} > {DEV_SERVER_LOG} 2>&1 & sleep 2; echo started', node=True)
        ready = self.sh(
            f'for i in $(seq 1 45); do code=$(curl -s -o /dev/null -w "%{{http_code}}" http://localhost:{port}/ || true); '
            f'if [ -n "$code" ] && [ "$code" != "000" ]; then echo READY_$code; break; fi; sleep 2; done', timeout=120)
        if 'READY_' not in ready:
            tail = self.sh(f'tail -30 {DEV_SERVER_LOG} 2>/dev/null')
            self.ctx['dev_server_running'] = False
            return ToolResult(content=f'The dev server did not answer on port {port}.\n\n{truncate_text(tail)}')
        self.ctx['dev_server_running'] = True
        return ToolResult(content=f'Dev server is running at http://localhost:{port} (HTTP {ready.split("READY_")[-1].strip()}).')


class RunBuildTool(_AppTool):
    name = 'run_build'
    description = ('Run the production build (`next build`) and return the raw compiler output. This is the same '
                   'build the harness runs when it packages your work; if it fails, nothing ships.')
    parameters: list[ToolParam] = []

    def run(self, params: dict) -> ToolResult:
        # Stop the dev server first: `next dev` and `next build` write the same .next directory. The
        # prompt tells the model it happens.
        self.sh('pkill -f "next dev" 2>/dev/null; pkill -f "next-server" 2>/dev/null; sleep 1; echo stopped')
        self.ctx['dev_server_running'] = False
        # Same heap ceiling the harness's own packaging build uses, so the model is never told a build
        # passes that the harness then cannot reproduce (and vice versa) -- see next_project.BUILD_HEAP.
        # rm -rf .next/standalone: see NextProject.build -- the standalone output holds a node_modules symlink
        # that the next `next dev`/`next build` clean step follows into the shared tree and empties.
        out = self.sh(f'{BUILD_HEAP} yarn next build > {BUILD_LOG} 2>&1; rc=$?; rm -rf .next/standalone; cat {BUILD_LOG}; echo BUILD_EXIT_$rc',
                      timeout=1800, node=True)
        passed = 'BUILD_EXIT_0' in out
        # The FINAL packaging build can skip a rebuild when the last run_build passed and nothing
        # changed since, exactly as the prompt promises -- finalize reads this.
        self.ctx['last_build_passed'] = passed
        self.ctx['builds_run'] = self.ctx.get('builds_run', 0) + 1
        verdict = 'Build succeeded.' if passed else 'Build FAILED — nothing would ship in this state.'
        return ToolResult(content=f'{verdict}\n\n{truncate_text(out, BUILD_OUTPUT_TOKENS)}')


class BrowserConsoleExecTool(_AppTool):
    """The pod action is `execute_javascript` with `javascript` + `url` (sandbox/server.py), NOT a
    'console_exec' action -- an unrecognised action answers 'Unknown action' and the model loses
    turns to a tool that looks broken. No get_page_urls: this suite has exactly one app and the
    prompt never mentions it."""

    name = 'browser_console_exec'
    description = ('Run JavaScript on a page with page.evaluate and return the JSON-serializable result. Pass a '
                   'single function expression -- `() => { ... }`, or `async () => { ... }` when the body awaits. '
                   'Use it to query the DOM, drive a flow (click, fill, submit) and read the result back, or fetch '
                   'an API route and inspect the response.')
    parameters = [
        ToolParam('javascript', 'string', 'A function expression to evaluate on the page.'),
        ToolParam('url', 'string', "Page to run it on. Defaults to the application's own URL.", required=False),
    ]

    def run(self, params: dict) -> ToolResult:
        # The pod action requires a url; defaulting to the app means the model can omit it for the
        # overwhelmingly common case instead of repeating localhost on every call.
        url = params.get('url') or self.ctx.get('dev_server_url') or 'http://localhost:3000'
        resp = self.sandbox.post('performAction', {'client_id': CLIENT_ID, 'display_dims': DISPLAY_DIMS,
                                                   'action': 'execute_javascript',
                                                   'javascript': params['javascript'], 'url': url})
        out = parse_computer_response(resp, clean_ascii=True)
        if not out:
            out = json.dumps(resp) if isinstance(resp, dict) else str(resp)
        self.ctx['num_console_execs'] = self.ctx.get('num_console_execs', 0) + 1
        return ToolResult(content=truncate_text(out or '(no result)'))
