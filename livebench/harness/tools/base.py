"""Tool base: schema as the model sees it, validation, and execution against a sandbox."""
from __future__ import annotations

import json
import re
import shlex

from dataclasses import dataclass, field
from typing import Any, Optional

from livebench.harness.sandbox.client import SandboxClient

# Cap on what a single tool result may feed back to the model (chars/4 token estimate).
TOOL_RESPONSE_TOKEN_LIMIT = 16 * 1024


def truncate_text(text: str, token_limit: int = TOOL_RESPONSE_TOKEN_LIMIT, suffix: str = '... [truncated]') -> str:
    char_limit = token_limit * 4
    if len(text) <= char_limit:
        return text
    return text[:char_limit] + suffix


class ToolEnvironmentFault(RuntimeError):
    """The service behind a tool refused the bench itself (a missing or rejected key), not the model's request.
    The loop ends the run as env_fault: a model that sees only errors from a tool is not being measured."""


@dataclass
class ToolParam:
    name: str
    param_type: Any           # 'string' | 'integer' | 'boolean' | 'array' | 'object' or a full schema dict
    description: str
    required: bool = True

    def json_schema(self) -> dict:
        if isinstance(self.param_type, str):
            return {'type': self.param_type, 'description': self.description}
        return {**self.param_type, 'description': self.description}


@dataclass
class ToolResult:
    content: str
    terminate: bool = False
    data: dict = field(default_factory=dict)
    image_b64: Optional[str] = None   # a screenshot (PNG base64) to show the model after this result


class Tool:
    name: str = ''
    description: str = ''
    parameters: list[ToolParam] = []

    def __init__(self, sandbox: SandboxClient, ctx: Optional[dict] = None):
        self.sandbox = sandbox
        # `ctx or {}` would swap an EMPTY caller dict for a private one, so anything the tool records
        # there (a submitted report, an environment fault) would never reach the result row. Today's
        # callers always pass a populated ctx, which is the only reason this has not bitten.
        self.ctx = ctx if ctx is not None else {}

    def schema(self) -> dict:
        props = {p.name: p.json_schema() for p in self.parameters}
        required = [p.name for p in self.parameters if p.required]
        return {'type': 'function', 'function': {
            'name': self.name, 'description': self.description,
            'parameters': {'type': 'object', 'properties': props, 'required': required}}}

    @staticmethod
    def _items_type(schema: dict) -> Optional[str]:
        items = schema.get('items')
        return items.get('type') if isinstance(items, dict) else None

    def coerce_params(self, params: dict) -> dict:
        """Return a NEW dict with declared array params parsed from a bare string (models routinely send
        a JSON array as a string, or a whitespace list). NON-mutating and IDEMPOTENT — a value that is
        already a list is left untouched, so a tool that also coerces sees a no-op rather than a double
        transform. array-of-strings splits (shlex, honouring quotes); array-of-numbers parses to numbers,
        and if it cannot, the value is left as-is for validate() to reject LOUDLY rather than silently
        coerced into something plausible."""
        out = dict(params)
        for pspec in self.parameters:
            if pspec.name not in out:
                continue
            schema = pspec.json_schema()
            val = out[pspec.name]
            if schema.get('type') != 'array' or not isinstance(val, str):
                continue
            if self._items_type(schema) in ('number', 'integer'):
                parsed = self._parse_number_array(val)
                if parsed is not None:
                    out[pspec.name] = parsed
            else:
                try:
                    out[pspec.name] = shlex.split(val)
                except ValueError:
                    out[pspec.name] = val.split()
        return out

    @staticmethod
    def _parse_number_array(s: str) -> Optional[list]:
        s = s.strip()
        try:
            v = json.loads(s)
            if isinstance(v, list):
                return v
        except (ValueError, TypeError):
            pass
        parts = [p for p in re.split(r'[,\s]+', s.strip('[]() ')) if p]
        try:
            return [int(p) if re.fullmatch(r'-?\d+', p) else float(p) for p in parts] or None
        except ValueError:
            return None

    def validate(self, params: dict) -> Optional[str]:
        # Coerce first so a subclass calling super().validate() on the RAW args (a bare-string array
        # param) is type-checked against the normalized value, not rejected before its own coercion.
        params = self.coerce_params(params)
        missing = [p.name for p in self.parameters if p.required and p.name not in params]
        if missing:
            return f'missing required parameter(s): {", ".join(missing)}'
        for pspec in self.parameters:
            if pspec.name not in params:
                continue
            schema = pspec.json_schema()
            if schema.get('type') != 'array':
                continue
            val = params[pspec.name]
            if not isinstance(val, list):
                return f'parameter {pspec.name!r} must be an array, got {type(val).__name__}'
            if self._items_type(schema) in ('number', 'integer') and not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in val):
                return f'parameter {pspec.name!r} must be an array of numbers'
            err = self._check_item_keys(pspec.name, schema, val)
            if err:
                return err
        return None

    @staticmethod
    def _check_item_keys(name: str, schema: dict, val: list) -> Optional[str]:
        """Enforce the per-ITEM `required` list an array-of-objects schema already declares.

        The declaration was there and nothing read it, so a batch tool handed an entry missing a key
        indexed it directly and raised. The model then received
        `Error running tool batch_file_str_replace: KeyError: 'path'`, which names neither the
        offending entry nor the keys the tool wanted -- and a real run repeated the same malformed
        call three times over two and a half minutes on the back of it. Every such round trip is an
        iteration spent on the harness rather than on the task.

        Driven by the schema rather than by a per-tool check, because the schema is what the model
        was shown: a message derived from anything else could disagree with its instructions. It
        also covers the tools that have not crashed yet -- `batch_file_read` and `batch_file_write`
        index their keys the same unguarded way.
        """
        items = schema.get('items')
        if not isinstance(items, dict) or items.get('type') != 'object':
            return None
        required = items.get('required') or []
        if not required:
            return None
        for i, entry in enumerate(val):
            if not isinstance(entry, dict):
                return (f'parameter {name!r}[{i}] must be an object with '
                        f'{", ".join(required)}, got {type(entry).__name__}')
            absent = [k for k in required if k not in entry]
            if absent:
                return (f'parameter {name!r}[{i}] is missing required key(s): '
                        f'{", ".join(absent)}. Each entry needs: {", ".join(required)}. '
                        f'Got keys: {", ".join(sorted(entry)) or "(none)"}')
            # A null old_str would otherwise trigger a whole-file overwrite just like an empty string.
            for key in required:
                prop = items.get("properties", {}).get(key)
                if isinstance(prop, dict) and prop.get("type") == "string" and not isinstance(entry[key], str):
                    return f"parameter {name!r}[{i}].{key} must be a string, got {type(entry[key]).__name__}"
        return None

    def run(self, params: dict) -> ToolResult:
        raise NotImplementedError
