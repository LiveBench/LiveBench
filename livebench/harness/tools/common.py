"""Shared tool helpers: sandbox response rendering, path rebasing onto the sandbox home, terminal log cleaning."""
from __future__ import annotations

import json
import re

ANSI_RE = re.compile(r'\x1b\[[0-9;?]*[ -/]*[@-~]')
HOME = '/home/ubuntu'


def get_absolute_file_path(path: str) -> str:
    path = (path or '').strip()
    if path.startswith('~/'):
        return f'{HOME}/{path[2:]}'
    if path == '~':
        return HOME
    if not path.startswith('/'):
        return f'{HOME}/{path}'
    return path


def clean_terminal_logs(text: str) -> str:
    text = ANSI_RE.sub('', text)
    text = text.replace(' ', ' ').replace('‘', "'").replace('’', "'").replace('“', '"').replace('”', '"')
    text = re.sub(r'\r(?!\n)', '\n', text)
    return text


def parse_computer_response(resp: dict | None, clean_ascii: bool = False) -> str:
    """Concatenate system / output / error with blank lines, in that order. Errors are
    delivered to the model as ordinary text, never raised."""
    if not resp:
        return 'Unknown error'
    parts = []
    for key in ('system', 'output', 'error'):
        val = resp.get(key)
        if val is None or val == '':
            continue
        if not isinstance(val, str):
            val = json.dumps(val)
        parts.append(val)
    text = '\n\n'.join(parts)
    return clean_terminal_logs(text) if clean_ascii else text


def escape_spaces(path: str) -> str:
    return path.replace(' ', r'\ ')
