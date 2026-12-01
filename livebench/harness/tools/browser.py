"""Browser tools for browser: drive the sandbox's headless browser over its :2200 API.

The model works a frozen fixture web app by screenshot-coordinate actions; a screenshot is returned
after every action so the model can see the result. Coordinates are pixels on the screenshot the model
was last shown, 1:1. The pod rescales every coordinate from the `display_dims` we send onto its live
viewport (v * viewport / display_dims), and its screenshot is that viewport at native
size (the sandbox's configured viewport), NOT 1024x768. So we send
the size of the last screenshot as `display_dims`, which makes the pod's rescale the identity; a fixed
[1024, 768] would shift every click vertically.
The one exception is a model that clicks on a grid although told pixels (ModelConfig.coordinate_grid, e.g. the
Nemotron 3.5 Super VL family on a 0-1000 grid): it is told that grid, and we send
display_dims [N, N], so the pod's rescale maps the grid onto the viewport.
client_id is a fixed key the pod's browser registry recognises; a wrong id makes performAction answer
'Unknown action', which the judge counts as an environment fault, so it is pinned here and every
unrecognised action is recorded to ctx['unsupported_actions'] rather than passed off as a model miss."""
from __future__ import annotations

import base64
import struct

from livebench.harness.sandbox.client import SandboxClient
from livebench.harness.tools.base import Tool, ToolParam, ToolResult, truncate_text

CLIENT_ID = 'browser_bench'
# The browser WINDOW size, for non-coordinate calls (go_to_url, execute_javascript) that never move the
# mouse. Coordinate actions send the last screenshot's size instead (see the module docstring).
DISPLAY_DIMS = [1024, 768]
# Actions the sandbox image implements; select_option is for native <select> menus (they don't render).
BROWSER_ACTIONS = ['left_click', 'right_click', 'double_click', 'mouse_move', 'left_click_drag',
                   'key', 'type', 'scroll', 'wait', 'screenshot', 'select_option']


def png_dims(b64: str | None) -> list[int] | None:
    """[width, height] from a base64 PNG's IHDR, or None if it is not a PNG."""
    try:
        head = base64.b64decode(b64[:44] + '=' * (-len(b64[:44]) % 4))
    except Exception:  # noqa: BLE001 - not base64: no dims
        return None
    if len(head) < 24 or head[:8] != b'\x89PNG\r\n\x1a\n':
        return None
    return list(struct.unpack('>II', head[16:24]))


def _perform(sandbox: SandboxClient, data: dict, ctx: dict | None = None) -> dict:
    # The coordinate space is the screenshot the model was last shown; before any screenshot (or if it
    # did not parse) omit display_dims, which the pod treats as its own viewport, i.e. still 1:1. A grid
    # model's space is its grid from the first action on.
    grid = (ctx or {}).get('coordinate_grid')
    dims = [grid, grid] if grid else (ctx or {}).get('screenshot_dims')
    payload = {'client_id': CLIENT_ID, **data}
    if dims:
        payload['display_dims'] = dims
    return sandbox.post('performAction', payload)


def _screenshot(sandbox: SandboxClient, ctx: dict | None = None) -> str | None:
    try:
        resp = _perform(sandbox, {'action': 'screenshot'}, ctx)
    except Exception as e:  # noqa: BLE001 - a failed screenshot must not kill the action's result
        _note_browser_error(ctx, 'screenshot', {'exception': f'{type(e).__name__}: {e}'})
        return None
    shot = resp.get('base64_image')
    if not shot:
        _note_browser_error(ctx, 'screenshot', resp)
    dims = png_dims(shot)
    if dims and ctx is not None:
        ctx['screenshot_dims'] = dims
    return shot


def _with_size(text: str, shot: str | None) -> str:
    dims = png_dims(shot)
    if not shot:
        return f'{text} [no screenshot: the browser returned none. {BROWSER_BROKEN_HINT}]'
    return f'{text} [screenshot {dims[0]}x{dims[1]}]' if dims else text


def _is_unsupported(resp: dict) -> bool:
    err = str(resp.get('error') or resp.get('output') or '')
    return 'Unknown action' in err or 'not implemented' in err.lower()


# The pod can lose its page mid-run (every action, screenshot and read_page then answers instantly with no output and
# no image). A failure is an error the model sees, counted, with a few of the pod's raw replies kept for the run's
# metrics, rather than a silent "done" and an empty page.
BROWSER_ERROR_SAMPLES = 5
BROWSER_BROKEN_HINT = 'The browser may have lost the page: browser_open the app again to recover.'


def _note_browser_error(ctx: dict | None, what: str, resp: dict | None) -> None:
    if ctx is None:
        return
    ctx['num_browser_errors'] = ctx.get('num_browser_errors', 0) + 1
    samples = ctx.setdefault('browser_error_samples', [])
    if len(samples) < BROWSER_ERROR_SAMPLES:
        raw = {k: str(v)[:300] for k, v in (resp or {}).items() if k != 'base64_image'}
        samples.append({'what': what, 'reply': raw})


def _pod_error(resp: dict) -> str | None:
    err = resp.get('error')
    return str(err)[:300] if err else None


class _BrowserToolBase(Tool):
    def _bump(self, key: str, n: int = 1):
        self.ctx[key] = self.ctx.get(key, 0) + n


def coordinate_guidance(grid: int | None) -> str:
    """How the model is told to give coordinates: pixels of the last screenshot, or the model's grid over it."""
    if grid:
        return (f'Give coordinates as [x, y] on a {grid}x{grid} grid over the screenshot you were last shown: [0, 0] is its '
                f'top-left corner and [{grid}, {grid}] its bottom-right, whatever its pixel size.')
    return 'Give coordinates as [x, y] pixels on the screenshot you were last shown, 1:1 (each result states the screenshot size).'


_ACT_DESCRIPTION = ('Interact with the page in the browser. {guidance} A fresh screenshot is returned after every action so you can see the result.\n'
                   '- left_click / right_click / double_click / mouse_move: give `coordinate`.\n'
                   '- left_click_drag: give `start_coordinate` and `coordinate`.\n'
                   '- type: give `text` to type at the current focus. key: give a key or chord in `text` (e.g. "Return", "ctrl+a").\n'
                   '- scroll: give `coordinate` (where) and `scroll_direction` ("up"/"down") and `scroll_amount`.\n'
                   '- select_option: pick an option in a native <select> — `coordinate` of the select box, option visible text in `text`.\n'
                   '- wait: pause for the page to settle. screenshot: just re-observe.')


def _act_parameters(grid: int | None) -> list[ToolParam]:
    target = f'[x, y] target on the {grid}x{grid} grid.' if grid else '[x, y] pixel target.'
    return [
        ToolParam('action', {'type': 'string', 'enum': BROWSER_ACTIONS}, 'The action to perform.'),
        ToolParam('coordinate', {'type': 'array', 'items': {'type': 'number'}}, target, required=False),
        ToolParam('start_coordinate', {'type': 'array', 'items': {'type': 'number'}}, '[x, y] drag start.', required=False),
        ToolParam('text', {'type': 'string'}, 'Text to type / key chord / option text.', required=False),
        ToolParam('scroll_direction', {'type': 'string', 'enum': ['up', 'down', 'left', 'right']}, 'Scroll direction.', required=False),
        ToolParam('scroll_amount', {'type': 'integer'}, 'Scroll clicks.', required=False),
    ]


class BrowserActTool(_BrowserToolBase):
    name = 'browser_act'
    description = _ACT_DESCRIPTION.format(guidance='Give coordinates as [x, y] pixels on the screenshot you were last shown, 1:1 '
                                                   '(each result states the screenshot size, e.g. 1024x621).')
    parameters = _act_parameters(None)

    def __init__(self, sandbox: SandboxClient, ctx: dict | None = None):
        super().__init__(sandbox, ctx)
        grid = self.ctx.get('coordinate_grid')
        if grid:
            self.description = _ACT_DESCRIPTION.format(guidance=coordinate_guidance(grid))
            self.parameters = _act_parameters(grid)

    def run(self, params: dict) -> ToolResult:
        action = params.get('action')
        data = {k: params[k] for k in ('action', 'coordinate', 'start_coordinate', 'text', 'scroll_direction', 'scroll_amount') if params.get(k) is not None}
        resp = _perform(self.sandbox, data, self.ctx)
        self._bump('num_browser_actions')
        if _is_unsupported(resp):
            self.ctx.setdefault('unsupported_actions', [])
            if action not in self.ctx['unsupported_actions']:
                self.ctx['unsupported_actions'].append(action)
            return ToolResult(content=f'Error: the action {action!r} is not supported by this browser.')
        err = _pod_error(resp)
        if err:
            _note_browser_error(self.ctx, action or 'act', resp)
        shot = _screenshot(self.sandbox, self.ctx)
        text = f'Error: the browser failed the {action!r} action: {err}' if err else str(resp.get('output') or 'done')
        return ToolResult(content=_with_size(text, shot), image_b64=shot)


class OpenURLTool(_BrowserToolBase):
    name = 'browser_open'
    description = 'Navigate the browser to a URL (within the app under test). Returns a screenshot of the loaded page.'
    parameters = [ToolParam('url', 'string', 'The URL to open.')]

    def run(self, params: dict) -> ToolResult:
        resp = _perform(self.sandbox, {'action': 'go_to_url', 'url': params['url']}, self.ctx)
        self._bump('num_browser_opens')
        err = _pod_error(resp)
        if err:
            _note_browser_error(self.ctx, 'go_to_url', resp)
        shot = _screenshot(self.sandbox, self.ctx)
        text = f'Error: the browser failed to open the URL: {err}' if err else str(resp.get('output') or 'opened')
        return ToolResult(content=_with_size(text, shot), image_b64=shot)


class BrowserReadPageTool(_BrowserToolBase):
    name = 'browser_read_page'
    description = 'Read the visible text content of the current page (accessibility text), for when reading is faster than scanning the screenshot.'
    parameters: list[ToolParam] = []

    def run(self, params: dict) -> ToolResult:
        resp = _perform(self.sandbox, {'action': 'read_page'}, self.ctx)
        self._bump('num_page_reads')
        if _is_unsupported(resp):
            self.ctx.setdefault('unsupported_actions', [])
            if 'read_page' not in self.ctx['unsupported_actions']:
                self.ctx['unsupported_actions'].append('read_page')
            return ToolResult(content='Error: read_page is not supported by this browser.')
        text = str(resp.get('output') or resp.get('text') or '')
        if text.strip():
            return ToolResult(content=truncate_text(text))
        _note_browser_error(self.ctx, 'read_page', resp)
        err = _pod_error(resp)
        return ToolResult(content=f'Error: read_page returned no text{": " + err if err else ""}. {BROWSER_BROKEN_HINT}')


class SubmitAnswerTool(_BrowserToolBase):
    name = 'submit_answer'
    description = 'Submit your final answer to the task. Call this once you have the answer; it ends the task.'
    parameters = [ToolParam('answer', 'string', 'Your final answer, in the exact format the task asked for.')]

    def run(self, params: dict) -> ToolResult:
        self.ctx['answer'] = params['answer']
        self.ctx['answer_submitted'] = True
        return ToolResult(content='Answer submitted.', terminate=True, data={'answer': params['answer']})
