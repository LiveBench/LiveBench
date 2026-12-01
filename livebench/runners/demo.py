"""demo: a small, fully public suite that exercises every part of the harness end to end.

Each task is a directory under tasks/demo/<task>/:

  records.jsonl   one record: task_id, request, kind (shell | coding | browser), and the grading spec
  seed/           files copied into the sandbox's /home/ubuntu/work before the model starts
  hidden/         grading material, copied in only AFTER the model's last turn (finalize), so the model never sees it

Grading happens in finalize(), while the sandbox is still alive: the record's `check` command runs in the sandbox and
prints `SCORE=<0..1>`, or, for a browser task, the submitted answer is compared with the record's `answer`. The score
goes in the result row, and Suite.grade_row reads it.

This suite exists to show how a suite is built and to smoke-test a sandbox image and a model endpoint. Its tasks
are easy on purpose and are not a benchmark.
"""
from __future__ import annotations

import base64
import os
import re
import shlex
from pathlib import Path
from typing import Optional

from livebench.harness.loop import LoopStats
from livebench.harness.sandbox.client import SandboxClient
from livebench.harness.tools.base import Tool
from livebench.harness.tools.bash import BashTool
from livebench.harness.tools.browser import BrowserActTool, BrowserReadPageTool, OpenURLTool, SubmitAnswerTool
from livebench.harness.tools.files import BatchFileReadTool, BatchFileStrReplaceTool, BatchFileWriteTool, GrepTool
from livebench.harness.tools.stop import StopTool
from livebench.runners.base import Suite, TaskRecord

# Overridable so the tests can run the suite against a sandbox server on the host, outside a container.
WORK = os.environ.get('LIVEBENCH_DEMO_WORKDIR', '/home/ubuntu/work')
GRADER_ROOT = os.environ.get('LIVEBENCH_DEMO_GRADER_ROOT', '/tmp')
SCORE_RE = re.compile(r'^SCORE=([0-9.]+)\s*$', re.M)

SYSTEM_PROMPT = """You are an autonomous agent working on a Linux computer. You work alone: read the task, do it completely, and stop when done.

Current date: {current_date}.

# Environment
- Your working directory is {work}. The task's input files are there.
- You have a bash shell, file tools, and{browser} a stop tool. Run commands rather than guessing: compute with code, never in your head.
- Do not ask questions; make reasonable decisions.

# Budget
You have at most {iteration_limit} turns. {finish}"""


class DemoSuite(Suite):
    task_type = 'demo'
    task_file = 'tasks/demo'
    iteration_limit = 40
    uses_images = True
    bare_text_reprompts = 2

    def system_prompt(self, task: TaskRecord, ctx: dict) -> str:
        browser = task.raw.get('kind') == 'browser'
        return SYSTEM_PROMPT.format(
            current_date=ctx['current_date'], work=WORK, iteration_limit=self.iteration_limit,
            browser=' a headless browser (screenshots after every action),' if browser else '',
            finish='Call submit_answer with your final answer.' if browser else 'Call stop when you are finished.')

    def tools(self, sandbox: SandboxClient, ctx: dict) -> list[Tool]:
        tools = [BashTool(sandbox, ctx), BatchFileReadTool(sandbox, ctx), BatchFileWriteTool(sandbox, ctx),
                 BatchFileStrReplaceTool(sandbox, ctx), GrepTool(sandbox, ctx)]
        if ctx.get('kind') == 'browser':
            return tools + [OpenURLTool(sandbox, ctx), BrowserActTool(sandbox, ctx), BrowserReadPageTool(sandbox, ctx),
                            SubmitAnswerTool(sandbox, ctx)]
        return tools + [StopTool(sandbox, ctx)]

    @staticmethod
    def _task_dir(task: TaskRecord) -> Path:
        return task.source.parent

    @staticmethod
    def _push_dir(sandbox: SandboxClient, local: Path, remote: str):
        """Copy a local directory into the sandbox (as a base64 tar, in chunks, so no single request is huge)."""
        import io
        import tarfile
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode='w:gz') as tar:
            for p in sorted(local.rglob('*')):
                tar.add(p, arcname=str(p.relative_to(local)), recursive=False)
        b64 = base64.b64encode(buf.getvalue()).decode()
        tmp = f'/tmp/push-{abs(hash(remote))}.b64'
        sandbox.run(f': > {tmp}')
        for i in range(0, len(b64), 60_000):
            sandbox.run(f"printf %s '{b64[i:i + 60_000]}' >> {tmp}")
        sandbox.run(f'mkdir -p {shlex.quote(remote)} && base64 -d {tmp} | tar -xz -C {shlex.quote(remote)} && rm -f {tmp}')

    def setup(self, sandbox: SandboxClient, task: TaskRecord, ctx: dict):
        ctx['kind'] = task.raw.get('kind', 'shell')
        seed = self._task_dir(task) / 'seed'
        if seed.is_dir():
            self._push_dir(sandbox, seed, WORK)
        else:
            sandbox.run(f'mkdir -p {WORK}')
        serve = task.raw.get('serve')
        if serve:
            # Started by the harness before the model's first turn, in the persistent shell so it outlives this call.
            sandbox.execute_command(f'cd {WORK} && nohup {serve} > /tmp/serve.log 2>&1 &', timeout=30, isolated=False)
            sandbox.run('for i in $(seq 30); do curl -fs -o /dev/null http://127.0.0.1:8080/ && break; sleep 1; done', timeout=60)

    def finalize(self, sandbox: SandboxClient, task: TaskRecord, ctx: dict, stats: LoopStats):
        if task.raw.get('answer') is not None:
            got = normalize(ctx.get('answer'))
            ctx['score'] = 1.0 if got and got == normalize(task.raw['answer']) else 0.0
            ctx['grade_detail'] = {'submitted': ctx.get('answer')}
            return
        hidden = self._task_dir(task) / 'hidden'
        grader = f'{GRADER_ROOT}/grader-{ctx["run_id"]}'
        if hidden.is_dir():
            self._push_dir(sandbox, hidden, grader)
        res = sandbox.execute_command(f'cd {WORK} && export GRADER={grader} && {task.raw["check"]}', timeout=600)
        out = (res.get('output') or '') + '\n' + (res.get('error') or '')
        m = SCORE_RE.findall(out)
        if not m:
            # The grader itself did not produce a score: unmeasured, not 0.
            ctx['env_fault'] = f'grader printed no SCORE line: {out[-500:]!r}'
            return
        ctx['score'] = max(0.0, min(1.0, float(m[-1])))
        ctx['grade_detail'] = out[-2000:]

    def result_row(self, task: TaskRecord, ctx: dict, stats: LoopStats, transcript_path: Optional[Path]) -> dict:
        return {
            'task_id': task.task_id, 'task_type': self.task_type, 'kind': ctx.get('kind'),
            'score': ctx.get('score'), 'grade_detail': ctx.get('grade_detail'), 'env_fault': ctx.get('env_fault'),
            'answer': ctx.get('answer'), 'stop_message': ctx.get('stop_message'),
            'finish_reason': 'env_fault' if ctx.get('env_fault') and stats.finish_reason != 'error' else stats.finish_reason,
            'duration': stats.duration, 'error': stats.error,
            'metrics': {'iterations': stats.iterations, 'tool_calls': len(stats.tool_calls), 'llm_calls': stats.llm_calls,
                        'length_cuts': stats.length_cuts},
            'provenance': ctx.get('provenance', {}),
        }


def normalize(v) -> str:
    return re.sub(r'\s+', ' ', str(v or '')).strip().strip('.').lower()


SUITE = DemoSuite
