"""bash: run a command in the sandbox.

Timeout envelope 120 / 180 / 300 s by command shape; foreground commands run in a fresh isolated
shell, backgrounded ones in the persistent shell (restarted automatically if it died); output is
truncated to the tool-result cap.
"""
from __future__ import annotations

import re

from livebench.harness.tools.base import Tool, ToolParam, ToolResult, truncate_text
from livebench.harness.tools.common import parse_computer_response

SLOW_COMMAND_MARKERS = ('ssh ', 'docker build', 'pip install', 'pip3 install')
TIMEOUT_HINT = ('\n\nPossible options:\n1. Wait for the command to finish for a while longer.\n'
                '2. If it is stuck waiting for stdin input, try to avoid that by modifying command. If that is not possible, try using nohup.')
_BG_LINE_END = re.compile(r'&\s*$', re.M)


def is_background_command(cmd: str) -> bool:
    c = cmd.strip()
    return ' & ' in c or 'nohup' in c or c.endswith('&') or bool(_BG_LINE_END.search(c))


def annotate_shell_failure(output: str) -> str:
    if 'command not found' in output:
        return '\n\nNote: a command was not found. Check the spelling or install the package first.'
    if re.search(r'\bKilled\b', output):
        return '\n\nNote: the process was killed by a signal (often out-of-memory). Try a smaller workload.'
    return ''


class BashTool(Tool):
    name = 'bash'
    description = """Run commands in a bash shell.
- Use for: running scripts, git operations, installs, build tools, process management
- Do NOT use for: file reading (use FileRead), content search (use Grep), file discovery (use Glob)
- The "command" parameter does NOT need to be XML-escaped.
- You have access to a mirror of common linux and python packages via apt and pip.
- File system is persistent across command calls and discussions with the user.
- Commands run in a fresh bash session without access to previous history or environment changes.
- Please avoid commands that may produce a very large amount of output.
- Please run long lived commands in the background, e.g. '<command> > out.log 2>&1 & echo $!' (the echoed PID lets you wait for it), or start a server in the background.
- Avoid embedding very large script/file contents (>200 lines of code) directly in commands. If possible, for large scripts/files, write content to files first and then operate on those files.
- Avoid complicated heredocs."""
    parameters = [
        ToolParam('command', 'string', 'The bash command to run.'),
        ToolParam('background', 'boolean', 'An indication that the command is a persistent/long running command (like a server or deployment) to be run in the background.', required=False),
    ]

    def validate(self, params: dict):
        err = super().validate(params)
        if err:
            return err
        if params.get('background') and not is_background_command(params['command']):
            return 'REJECTED: `background` was set but the command does not contain `&` or `nohup`'
        return None

    def run(self, params: dict) -> ToolResult:
        command = params['command']
        if not command.strip():
            return ToolResult(content='Command not found error: empty command')
        timeout = 120
        if 'npm' in command or 'yarn' in command:
            timeout = 300 if ' install ' in command else 180
        elif any(m in command for m in SLOW_COMMAND_MARKERS):
            timeout = 300
        isolated = not is_background_command(command)
        resp = self.sandbox.execute_command(command, timeout=timeout, isolated=isolated)
        system_note = ''
        if not isolated and resp.get('system') == 'tool must be restarted':
            self.sandbox.post('executeCommand', {'restart': True})
            resp = self.sandbox.execute_command(command, timeout=timeout, isolated=False)
            system_note = '[The persistent shell had exited; it was restarted automatically before running this command.]\n\n'
        output = parse_computer_response(resp, clean_ascii=True) or 'Command executed'
        output = system_note + output
        if 'Timed out' in output or 'timed out' in output:
            output += TIMEOUT_HINT
        note = annotate_shell_failure(output)
        output = truncate_text(output, suffix='... [truncated]')
        return ToolResult(content=output + note)
