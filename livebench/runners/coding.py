"""coding: fix a reported bug in a frozen repository, graded by the fix's hidden tests.

Each task is a directory under tasks/coding/<task>/:

  records.jsonl   task_id, request (the bug report), grading (fail_to_pass, pass_to_pass, protected_files, fix_files)
  repo/           the repository with the bug, as the model first sees it. Seeded into /home/ubuntu/workspace.
  hidden/         files injected into the rebuilt tree at grade time only (the fix's tests). Never enters the model's sandbox.
  solution/       optional: the reference fix's files, used by the tests to prove the task is solvable. Never pushed.

The model gets a guarded bash (no fetches, no installs), file tools, grep, run_tests over the visible tests, and ends with
submit_fix. After its last turn the suite hashes the workspace, diffs it against the seed tree runner-side, reads the
changed files out, and grades them in a clean directory: in a separate `grader` sandbox when the backend can create one
(the model's sandbox is never trusted to run its own grader), else in the task's sandbox. livebench/judges/coding.py has the rules.
"""
from __future__ import annotations

import json
import os
import shlex
import uuid
from pathlib import Path
from typing import Optional

from livebench.harness.loop import LoopStats
from livebench.harness.sandbox.client import SandboxClient
from livebench.harness.tools.base import Tool
from livebench.harness.tools.coding import CodingBashTool, RunTestsTool, SubmitFixTool
from livebench.harness.tools.files import BatchFileReadTool, BatchFileStrReplaceTool, BatchFileWriteTool, GrepTool
from livebench.judges.coding import grade
from livebench.runners.base import Suite, TaskRecord
from livebench.runners.sandbox_io import diff_manifests, local_manifest, push_dir, push_files, read_file, remote_manifest

# Overridable so the tests can run against a sandbox server on the host.
SANDBOX_HOME = os.environ.get('LIVEBENCH_SANDBOX_HOME', '/home/ubuntu')
WORKSPACE = f'{SANDBOX_HOME}/workspace'
MAX_CHANGED_FILES = 200
MAX_FILE_BYTES = 2_000_000

# Runs inside the grader sandbox with PYTHONSAFEPATH=1 so repository files (e.g. a dropped pytest.py) cannot shadow
# pytest. Reads the node ids and randomized report path from a spec file, unlinks both runner and spec before importing
# repository code, clears sys.argv so hidden node ids are not exposed there, and records per-node outcomes via a pytest
# plugin to JSON instead of scraping stdout.
_PYTEST_RUNNER_PY = r'''
import json
import os
import sys
import pytest


class _OutcomePlugin:
    def __init__(self):
        self.outcomes = {}

    def pytest_runtest_logreport(self, report):
        if report.when == 'setup':
            if report.failed:
                self.outcomes[report.nodeid] = 'ERROR'
            elif report.skipped:
                self.outcomes[report.nodeid] = 'XFAIL' if hasattr(report, 'wasxfail') else 'SKIPPED'
        elif report.when == 'call':
            if report.passed:
                self.outcomes[report.nodeid] = 'XPASS' if hasattr(report, 'wasxfail') else 'PASSED'
            elif report.failed:
                self.outcomes[report.nodeid] = 'FAILED'
            elif report.skipped:
                self.outcomes[report.nodeid] = 'XFAIL' if hasattr(report, 'wasxfail') else 'SKIPPED'
        elif report.when == 'teardown' and report.failed:
            self.outcomes[report.nodeid] = 'ERROR'


def main():
    spec_path = sys.argv[1]
    with open(spec_path, encoding='utf-8') as f:
        spec = json.load(f)
    for p in (spec_path, __file__):
        try:
            os.unlink(p)
        except OSError:
            pass
    sys.argv = ['pytest']
    sys.path.insert(0, os.getcwd())
    plugin = _OutcomePlugin()
    rc = int(pytest.main(['-q', '-rA', '-p', 'no:cacheprovider', '--', *spec['nodes']], plugins=[plugin]))
    with open(spec['report'], 'w', encoding='utf-8') as f:
        json.dump({'rc': rc, 'outcomes': plugin.outcomes}, f)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)


if __name__ == '__main__':
    main()
'''

SYSTEM_PROMPT = """You are an expert software engineer working alone in a repository checkout. Fix the problem the user reports.

Current date: {current_date}.

# Environment
- The repository is at {workspace}. It has no remotes and there is no network: do not clone, fetch or install anything.
- You have bash, file tools, grep, and run_tests (pytest on the tests under tests/).
- Make the smallest change that fixes the reported problem without breaking anything else. Do not edit existing tests to
  make them pass.

# Budget
You have at most {iteration_limit} tool calls. When the fix is done and tested, call submit_fix."""


class CodingSuite(Suite):
    task_type = 'coding'
    task_file = 'tasks/coding'
    iteration_limit = 60
    bare_text_reprompts = 2
    # The finishing tool here is submit_fix, not `stop`: a final summary written as a message gets a nudge that names it.
    bare_text_nudge = ('You ended your message without calling any tool. If your change is complete, call submit_fix now: '
                       'the run is only finished once it is called. Otherwise continue by calling tools.')

    def system_prompt(self, task: TaskRecord, ctx: dict) -> str:
        return SYSTEM_PROMPT.format(current_date=ctx['current_date'], workspace=WORKSPACE, iteration_limit=self.iteration_limit)

    def tools(self, sandbox: SandboxClient, ctx: dict) -> list[Tool]:
        ctx['workspace'] = WORKSPACE
        return [CodingBashTool(sandbox, ctx), BatchFileReadTool(sandbox, ctx), BatchFileWriteTool(sandbox, ctx),
                BatchFileStrReplaceTool(sandbox, ctx), GrepTool(sandbox, ctx), RunTestsTool(sandbox, ctx),
                SubmitFixTool(sandbox, ctx)]

    def side_sandboxes(self, task: TaskRecord) -> list[str]:
        return ['grader']

    @staticmethod
    def _task_dir(task: TaskRecord) -> Path:
        return task.source.parent

    def setup(self, sandbox: SandboxClient, task: TaskRecord, ctx: dict):
        push_dir(sandbox, self._task_dir(task) / 'repo', WORKSPACE)
        # A local git history so `git diff` / `git status` work for the model; no remote.
        sandbox.run(f'cd {WORKSPACE} && git init -q && git add -A && git -c user.name=task -c user.email=task@localhost '
                    f'commit -qm "baseline" && echo ok')

    def user_message(self, task: TaskRecord, ctx: dict) -> str:
        return task.request

    def finalize(self, sandbox: SandboxClient, task: TaskRecord, ctx: dict, stats: LoopStats):
        spec = task.raw['grading']
        repo = self._task_dir(task) / 'repo'
        try:
            now = remote_manifest(sandbox, WORKSPACE)
        except Exception as e:  # noqa: BLE001 - the tree could not be read: unmeasured, not 0
            ctx['env_fault'] = f'workspace manifest failed: {e}'
            return
        changed, deleted = diff_manifests(local_manifest(repo), now)
        if len(changed) > MAX_CHANGED_FILES:
            ctx['score'], ctx['grade_detail'] = 0.0, {'reason': f'{len(changed)} changed files (cap {MAX_CHANGED_FILES})'}
            return
        overlay = {}
        for rel in changed:
            if now[rel].startswith('symlink:'):
                continue    # a symlink is never followed out of the sandbox; it is simply not carried over
            data = read_file(sandbox, f'{WORKSPACE}/{rel}', MAX_FILE_BYTES)
            if data is not None:
                overlay[rel] = data
        result = grade(spec, changed, deleted, None)
        if result['reason'] in ('no change', 'integrity'):
            self._record(ctx, result)
            return
        grader, where = self._grader(sandbox, ctx)
        if grader is None:
            return
        outcomes = self._run_tests(grader, task, overlay, deleted, ctx)
        result = grade(spec, changed, deleted, outcomes)
        result['graded_in'] = where
        self._record(ctx, result)

    def _grader(self, sandbox: SandboxClient, ctx: dict) -> tuple[Optional[SandboxClient], str]:
        side = (ctx.get('_side_sandboxes') or {}).get('grader')
        if not side:
            return sandbox, 'task sandbox'
        client = side[0]
        try:
            client.assert_sealed()    # the grader runs the model's code too
        except Exception as e:  # noqa: BLE001
            ctx['env_fault'] = f'grader sandbox is not sealed: {e}'
            return None, ''
        return client, 'grader sandbox'

    def _run_tests(self, grader: SandboxClient, task: TaskRecord, overlay: dict, deleted: list[str], ctx: dict):
        spec = task.raw['grading']
        run_tag = uuid.uuid4().hex[:12]
        root = f'/tmp/grade-{run_tag}'
        meta = f'/tmp/grade-meta-{run_tag}'
        report = f'{meta}/report-{uuid.uuid4().hex[:12]}.json'
        nodes = list(spec['fail_to_pass'] + spec['pass_to_pass'])
        try:
            push_dir(grader, self._task_dir(task) / 'repo', root)
            if overlay:
                push_files(grader, overlay, root)
            for rel in deleted:
                grader.run(f'rm -f {shlex.quote(f"{root}/{rel}")}')
            hidden = self._task_dir(task) / 'hidden'
            if hidden.is_dir():
                push_dir(grader, hidden, root)
            push_files(grader, {
                'runner.py': _PYTEST_RUNNER_PY.encode(),
                'spec.json': json.dumps({'nodes': nodes, 'report': report}).encode(),
            }, meta)
            res = grader.execute_command(
                f'cd {root} && PYTHONDONTWRITEBYTECODE=1 PYTHONSAFEPATH=1 timeout 900 '
                f'python3 {shlex.quote(f"{meta}/runner.py")} {shlex.quote(f"{meta}/spec.json")} 2>&1',
                timeout=960,
            )
            out = res.get('output') or ''
            ctx['pytest_tail'] = out[-4000:]
            raw_report = read_file(grader, report, MAX_FILE_BYTES)
        finally:
            grader.run(f'rm -rf {shlex.quote(root)} {shlex.quote(meta)}')
        if not raw_report:
            return None
        try:
            data = json.loads(raw_report.decode('utf-8'))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None
        outcomes = data.get('outcomes')
        return outcomes if isinstance(outcomes, dict) and outcomes else None

    @staticmethod
    def _record(ctx: dict, result: dict):
        if result['score'] is None:
            ctx['env_fault'] = f'grader: {result["reason"]}'
        ctx['score'] = result['score']
        ctx['grade_detail'] = result

    def result_row(self, task: TaskRecord, ctx: dict, stats: LoopStats, transcript_path: Optional[Path]) -> dict:
        return {
            'task_id': task.task_id, 'task_type': self.task_type,
            'score': ctx.get('score'), 'grade_detail': ctx.get('grade_detail'), 'env_fault': ctx.get('env_fault'),
            'submitted': 'coding_fix' in ctx, 'fix': ctx.get('coding_fix'), 'pytest_tail': ctx.get('pytest_tail'),
            'finish_reason': 'env_fault' if ctx.get('env_fault') and stats.finish_reason != 'error' else stats.finish_reason,
            'duration': stats.duration, 'error': stats.error,
            'metrics': {'iterations': stats.iterations, 'tool_calls': len(stats.tool_calls), 'llm_calls': stats.llm_calls,
                        'test_runs': ctx.get('test_runs', 0)},
            'provenance': ctx.get('provenance', {}),
        }


SUITE = CodingSuite
