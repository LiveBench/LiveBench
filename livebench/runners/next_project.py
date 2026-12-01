"""Bring a Next.js project up inside a sandbox: install, prisma, build, serve, wait.

Used by the long_agentic app suite (livebench/runners/long_agentic_app.py) and its turn-boundary instrument
(livebench/runners/app_longitudinal.py). The steps -- activating node, capturing a real exit code, generating the prisma client,
relaxing the type gate, building, starting, polling readiness -- are the original harness's, step for step. What
deliberately does NOT live here: anything that knows what an app is FOR. This module knows how to run a Next app, not
how to grade one.
"""
from __future__ import annotations

import base64
import shlex

from livebench.harness.sandbox.client import SandboxClient

# Put a version-managed node on PATH when the image has one (an nvm tree under /usr/local/nvm); otherwise the image's
# own node on the default PATH is used. Prepended to every command that shells out to node/npx/yarn. Unlike a bare
# `$(dirname $(find ...))`, an absent nvm tree adds nothing to PATH (not '.').
NODE_ACTIVATE = ('n=$(find /usr/local/nvm/versions/node -name node -type f 2>/dev/null | head -1); '
                 'if [ -n "$n" ]; then export PATH="$(dirname "$n"):$PATH"; fi && ')
DEFAULT_PORT = 3000
# Reachable from every interface. next start already defaults to this, but a suite whose judge is OUTSIDE the pod
# passes it explicitly: if a future Next release flips the default to loopback, an implicit bind fails as an
# unreachable app, which grades as a bad model rather than a broken harness.
BIND_ALL = '0.0.0.0'
START_LOG = '/tmp/next_start.log'
# `next build` on a real app outgrows node's default heap. The ceiling stays below a 9Gi sandbox memory limit: a heap
# above the cgroup would only trade a V8 abort for a kernel OOM kill.
BUILD_HEAP = 'NODE_OPTIONS="--max-old-space-size=6144"'
# A served app answers 200, or 30x when its root redirects to a real landing route.
READY_CODES = ('200', '307', '308')


class NextProject:
    """A Next.js project in a sandbox, driven step by step."""

    def __init__(self, sandbox: SandboxClient, app_dir: str, *, task_id: str = '',
                 port: int = DEFAULT_PORT, host: str | None = None):
        self.sandbox = sandbox
        self.app_dir = app_dir
        self.task_id = task_id
        self.port = port
        # None omits -H and takes next's own default. Pass BIND_ALL when something outside the pod must reach the app.
        self.host = host
        self.q = shlex.quote(app_dir)

    @property
    def local_url(self) -> str:
        """Where to probe from INSIDE the pod. Readiness is always loopback even when the app binds every interface."""
        return f'http://localhost:{self.port}'

    # --- primitives ---------------------------------------------------------------------------

    def run(self, cmd: str, timeout: int = 120) -> str:
        """A plain command in the app dir, no node on PATH and no exit-code check."""
        return self.sandbox.run(f'cd {self.q} && {cmd}', timeout=timeout)

    def step(self, cmd: str, marker: str, log: str, tail: int = 6, timeout: int = 900) -> str:
        """A node command whose failure must stop the run.

        Capture the REAL exit code. `cmd | tail; echo $?` reports TAIL's exit (always 0) and silently passes a failed
        install/build.
        """
        out = self.sandbox.run(
            f'cd {self.q} && {NODE_ACTIVATE}{{ {cmd} ; }} > {log} 2>&1; rc=$?; tail -{tail} {log}; echo {marker}_$rc',
            timeout=timeout)
        if f'{marker}_0' not in out:
            raise RuntimeError(f'{self.task_id}: {marker.lower()} failed: {out[-900:]}')
        return out

    def node_script(self, script: str, timeout: int = 180) -> str:
        """Run a node script in the app dir, shipped base64 so quoting cannot mangle it."""
        b64 = base64.b64encode(script.encode()).decode()
        return self.sandbox.run(f'cd {self.q} && {NODE_ACTIVATE}echo {b64} | base64 -d | node 2>&1', timeout=timeout)

    # --- the sequence -------------------------------------------------------------------------

    def install(self, timeout: int = 1800) -> str:
        return self.step('yarn install', 'INSTALL', '/tmp/yarn_install.log', tail=6, timeout=timeout)

    def prisma_generate(self, timeout: int = 600) -> str:
        """Generate the prisma client. Must run before anything imports @prisma/client.

        Strip any absolute `output =` from the generator block first: a schema authored in another workspace pins its
        client to a path nothing here imports, generate reports success, and the build then dies at page-data
        collection with "@prisma/client did not initialize yet".
        """
        self.sandbox.run(f'cd {self.q} && sed -i "/^\\s*output\\s*=/d" prisma/schema.prisma 2>/dev/null; echo done')
        return self.step('npx prisma generate', 'GEN', '/tmp/prisma_gen.log', tail=4, timeout=timeout)

    def prisma_db_push(self, timeout: int = 900) -> str:
        return self.step('npx prisma db push --skip-generate --accept-data-loss', 'PUSH',
                         '/tmp/prisma_push.log', tail=4, timeout=timeout)

    def relax_type_errors(self) -> str:
        """Turn off next.config's typescript.ignoreBuildErrors gate.

        A stray type nit in a route the task never touches otherwise fails `next build` and voids the whole app.
        """
        return self.sandbox.run(
            f'cd {self.q} && sed -i "s/ignoreBuildErrors: *false/ignoreBuildErrors: true/" next.config.js; echo patched')

    def build(self, timeout: int = 1800) -> str:
        # A standalone build recreates a node_modules SYMLINK inside .next/standalone, and Next's recursiveDelete
        # follows a symlinked directory into its target when the next `next dev`/`next build` cleans .next. Nothing
        # here serves from standalone (`next start` is used), so drop it right after the build.
        return self.step(f'{BUILD_HEAP} npx next build && rm -rf .next/standalone', 'BUILD', '/tmp/next_build.log',
                         tail=10, timeout=timeout)

    def start(self, log: str = START_LOG) -> str:
        """Serve the production build (never `next dev`)."""
        host_flag = f' -H {self.host}' if self.host else ''
        return self.sandbox.run(
            f'cd {self.q} && {NODE_ACTIVATE}nohup npx next start -p {self.port}{host_flag} > {log} 2>&1 & sleep 2; echo started')

    def wait_ready(self, attempts: int = 30, sleep_s: int = 2, timeout: int = 90, log: str = START_LOG) -> str:
        codes = ' || '.join(f'[ "$code" = "{c}" ]' for c in READY_CODES)
        ready = self.sandbox.run(
            f'for i in $(seq 1 {attempts}); do '
            f'  code=$(curl -s -o /dev/null -w "%{{http_code}}" {self.local_url}/ || true); '
            f'  if {codes}; then echo READY_$code; break; fi; sleep {sleep_s}; done', timeout=timeout)
        if 'READY_' not in ready:
            tail = self.sandbox.run(f'tail -20 {log} 2>/dev/null')
            raise RuntimeError(f'{self.task_id}: app did not start serving on :{self.port}: {tail[-500:]}')
        return ready
