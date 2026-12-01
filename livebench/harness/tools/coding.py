"""Tools of the coding suite: a guarded bash, run_tests, submit_fix.

The guard's rules are part of the task definition, not a safety wrapper: a coding task measures what the model can do
with the repository it is given, so a run that fetches or installs code is measuring something else. The sandbox may well
have network; the tool refuses to use it, and says so plainly, because a model told
there is no network stops hunting for one.

The guard reads each command in COMMAND POSITION, not as a substring. A substring match would reject
`grep -rn "curl" src/` (searching the repo for the word curl) as an attempted download. The tokenizer keeps quotes, so a
word inside a string literal is never a command, and splits on shell operators, so `ls && curl x` and `$(curl x)` still
are. `bash -c "..."` is read through.

run_tests is the MODEL's feedback loop over the tests it can see. It is not the grader: the fix's own tests are injected
and run after the model's last turn, on a rebuilt tree.
"""
from __future__ import annotations

import re
import shlex
from typing import Optional

from livebench.harness.tools.base import Tool, ToolParam, ToolResult, truncate_text
from livebench.harness.tools.bash import BashTool
from livebench.harness.tools.common import parse_computer_response

WORKSPACE = '/home/ubuntu/workspace'

SHELL_OPERATORS = frozenset({';', '|', '||', '&&', '&', '(', ')', '$', '\n', '{', '}', '!'})
# Skipped when looking for the head of a segment: env assignments, and wrappers that take a command.
COMMAND_WRAPPERS = frozenset({'sudo', 'env', 'nohup', 'time', 'timeout', 'xargs', 'command', 'exec',
                              'stdbuf', 'nice', 'then', 'do', 'else', 'if', 'while'})
ASSIGNMENT_RE = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*=')
GIT_REMOTE_SUBCOMMANDS = frozenset({'clone', 'fetch', 'pull', 'push', 'remote', 'ls-remote', 'submodule', 'svn'})
NETWORK_COMMANDS = frozenset({'curl', 'wget'})
SHELL_HEADS = frozenset({'bash', 'sh', 'zsh', 'dash', 'ksh', 'eval'})
INSTALL_SUBCOMMANDS = {
    'pip': {'install', 'download'}, 'pip3': {'install', 'download'}, 'pipx': {'install'},
    'uv': {'install', 'add', 'pip'}, 'poetry': {'install', 'add'}, 'conda': {'install'},
    'npm': {'install', 'add', 'i'}, 'yarn': {'install', 'add'}, 'pnpm': {'install', 'add', 'i'},
    'apt': {'install'}, 'apt-get': {'install'},
}

NO_EGRESS_REASON = ('REJECTED: this repository has no remotes and no network. You cannot clone, fetch, pull, push or use '
                    'gh. Work from the checkout as it is.')
NO_INSTALL_REASON = ('REJECTED: no network installs or downloads in this environment. If an import fails here, that is the '
                     'environment, not the bug you were asked to fix: read the code and reason about it instead.')


def shell_segments(cmd: str) -> list[list[str]]:
    """Split a command line into (head, *args) token lists, one per command position. Unparseable input (an unbalanced
    quote) is split on whitespace, so the guard still reads it rather than waving it through."""
    try:
        lex = shlex.shlex(cmd, posix=False, punctuation_chars=True)
        lex.whitespace_split = True
        tokens = list(lex)
    except ValueError:
        tokens = cmd.split()
    segments, current = [], []
    for token in tokens:
        if token in SHELL_OPERATORS:
            if current:
                segments.append(current)
            current = []
            continue
        current.append(token.strip('`'))
    if current:
        segments.append(current)
    out = []
    for seg in segments:
        i = 0
        while i < len(seg) and (ASSIGNMENT_RE.match(seg[i]) or seg[i].lower() in COMMAND_WRAPPERS
                                or seg[i].startswith('-') or seg[i].isdigit()):
            i += 1
        if i < len(seg):
            out.append([t.strip('\'"') if t[:1] in '\'"' else t for t in seg[i:]])
    return out


def first_non_flag(args: list[str]) -> Optional[str]:
    """The first positional argument, skipping flags and the value of `git -C <dir>`."""
    i = 0
    while i < len(args):
        if args[i] == '-C':
            i += 2
            continue
        if args[i].startswith('-'):
            i += 1
            continue
        return args[i].lower()
    return None


def rejected_command_reason(cmd: str, _depth: int = 0) -> Optional[str]:
    """Why the coding suite refuses this command line, or None."""
    for seg in shell_segments(cmd):
        head, args = seg[0].lower().rsplit('/', 1)[-1], seg[1:]
        if head == 'git' and first_non_flag(args) in GIT_REMOTE_SUBCOMMANDS:
            return NO_EGRESS_REASON
        if head in ('gh', 'hub'):
            return NO_EGRESS_REASON
        if head in NETWORK_COMMANDS:
            return NO_INSTALL_REASON
        # `python -m pip install x` puts the package manager in the args, not the head.
        for idx, tok in enumerate(seg[:-1]):
            subs = INSTALL_SUBCOMMANDS.get(tok.lower().rsplit('/', 1)[-1])
            if subs and seg[idx + 1].lower() in subs:
                return NO_INSTALL_REASON
        if head in SHELL_HEADS and _depth < 3:
            for inner in args:
                reason = rejected_command_reason(inner, _depth + 1)
                if reason:
                    return reason
    return None


class CodingBashTool(BashTool):
    """bash with the coding suite's egress rules, rejected with a reason the model can act on."""

    def validate(self, params: dict):
        return super().validate(params) or rejected_command_reason(params.get('command') or '')


# pytest's last line is the only reliable "the run finished" evidence. Under -q it is undecorated
# (`5 failed, 43 passed in 7.88s`), so the pattern must not require the `====` banner.
SUMMARY_RE = re.compile(r'^=*\s*(?:\d+\s+(?:passed|failed|errors?|skipped|xfailed|xpassed|deselected|warnings?)'
                        r'|no tests ran)\b.*$', re.M)


class RunTestsTool(Tool):
    name = 'run_tests'
    description = ('Run pytest on one or more test files or node ids in the repository (paths relative to the repository '
                   'root, e.g. tests/test_x.py or tests/test_x.py::test_y). Bounded to a few minutes; pick the tests that '
                   'exercise what you changed.')
    parameters = [
        ToolParam('targets', {'type': 'array', 'items': {'type': 'string'}}, 'Test files or pytest node ids under tests/. At least one.'),
        ToolParam('extra_args', 'string', 'Optional extra pytest flags, e.g. "-k name" or "-x". No shell metacharacters.', required=False),
    ]
    python = 'python3'
    timeout_s = 300
    tail_lines = 80

    @staticmethod
    def coerce_targets(value) -> list[str]:
        """`targets` is an array, but models often send a bare string; iterating it would yield characters."""
        if isinstance(value, str):
            try:
                return shlex.split(value) or [value]
            except ValueError:
                return [value]
        return list(value or [])

    def validate(self, params: dict):
        err = super().validate(params)
        if err:
            return err
        targets = self.coerce_targets(params.get('targets'))
        if not targets:
            return 'REJECTED: give at least one test file or node id.'
        for t in targets:
            if not isinstance(t, str):
                return f'REJECTED: {t!r}: each target must be a path string.'
            base = t.split('::', 1)[0]
            if base.startswith('/') or '..' in base.split('/') or not base.startswith('tests/'):
                return f'REJECTED: {t!r}: targets must be under tests/, relative to the repository root, with no "..".'
        extra = params.get('extra_args') or ''
        if not isinstance(extra, str):
            return 'REJECTED: extra_args must be a single string of pytest arguments.'
        if re.search(r'[;&|`$<>]', extra):
            return 'REJECTED: extra_args may not contain shell metacharacters.'
        return None

    def build_command(self, targets: list[str], extra_args: str = '') -> str:
        quoted = ' '.join(shlex.quote(t) for t in targets)
        return (f'cd {shlex.quote(self.ctx.get("workspace", WORKSPACE))} && PYTHONDONTWRITEBYTECODE=1 timeout {self.timeout_s} '
                f'{self.python} -m pytest -q --no-header -p no:cacheprovider {extra_args} {quoted} 2>&1 | tail -n {self.tail_lines}')

    def run(self, params: dict) -> ToolResult:
        command = self.build_command(self.coerce_targets(params.get('targets')), params.get('extra_args') or '')
        resp = self.sandbox.execute_command(command, timeout=self.timeout_s + 30, isolated=True)
        output = (parse_computer_response(resp) or '').strip()
        self.ctx['test_runs'] = self.ctx.get('test_runs', 0) + 1
        if not output:
            output = 'run_tests produced no output. The command may have timed out before pytest printed anything.'
        elif not SUMMARY_RE.search(output):
            output += '\n\n[no pytest summary line: the run did not complete (collection/import error or timeout above)]'
        return ToolResult(content=truncate_text(output))


class SubmitFixTool(Tool):
    """Terminal submission: records the model's own account of the change and ends the turn. The grader reads the changed
    files, not this text; its presence is the run's positive control (a run that never claimed to be done is told apart
    from one that claimed a fix which then failed)."""
    name = 'submit_fix'
    description = 'Submit your finished change. Call it once, when the fix is complete and you have run the relevant tests.'
    parameters = [
        ToolParam('summary', 'string', 'What you changed and why, which tests you ran and their result, and anything you are unsure about.'),
        ToolParam('files_changed', {'type': 'array', 'items': {'type': 'string'}}, 'Paths you modified or created, relative to the repository root.', required=False),
        ToolParam('confidence', 'string', 'One of: high, medium, low.', required=False),
    ]

    def run(self, params: dict) -> ToolResult:
        payload = {'summary': params['summary'], 'files_changed': params.get('files_changed') or [],
                   'confidence': (params.get('confidence') or '').strip().lower() or None}
        self.ctx.setdefault('coding_fix_history', []).append(payload)
        self.ctx['coding_fix'] = payload
        return ToolResult(content='Fix submitted.', terminate=True, data=payload)
