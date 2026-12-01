"""The sandbox API server: the only thing the harness talks to inside a sandbox container.

A clean-room implementation of the five endpoints the harness's tools call (livebench/harness/sandbox/client.py). Everything is
JSON over HTTP; every response is a dict with some of `output`, `error`, `system`, `base64_image`:

  GET  /test                  liveness
  POST /executeCommand        {command, timeout, isolated, restart}            run a shell command as the agent user
  POST /performFileOperation  {path, command: view_raw|overwrite|str_replace|create, file_text, old_str, new_str}
  POST /performAction         {action, coordinate, display_dims, text, ...}     drive the headless Chromium
  POST /scrapeUrls            {urls, include_links}                             page text for the research tools

Security model (README "Sandbox"): the server runs as root; the model's commands and files run as the unprivileged
agent user. Requests need the `X-Sandbox-Auth` header equal to $SANDBOX_AUTH, which keeps OTHER sandboxes on the same
host from driving this one; it does not hide the server from the model inside it (the model owns this container).
Request bodies are never logged: the harness's own setup commands (seed URLs, fixture pushes) must not be readable by
the model afterwards.

Replies match the server of the image the published scores were made on (wording, truncation and quirks included), so
a model sees the same tool results here. Standard library plus Playwright for the browser and PyMuPDF for PDF reads,
both imported lazily; scraping runs Crawl4AI in the agent's own python.
"""
from __future__ import annotations

import base64
import hmac
import json
import logging
import os
import pwd
import queue
import signal
import subprocess
import tempfile
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PORT = int(os.environ.get('SANDBOX_PORT', '2200'))
AUTH = os.environ.pop('SANDBOX_AUTH', '')
AGENT_USER = os.environ.get('SANDBOX_AGENT_USER', 'ubuntu')
MAX_TIMEOUT_S = 3600
OUTPUT_CAP = 2_000_000          # bytes kept from one command; the harness truncates further for the model
# The page viewport. 1024x621 is what the scored image's browser showed (a 1024x768 window less its toolbars); every
# screenshot the model sees is this size.
VIEWPORT = (int(os.environ.get('SANDBOX_VIEWPORT_W', '1024')), int(os.environ.get('SANDBOX_VIEWPORT_H', '621')))
WAIT_SECONDS = 3

try:
    _pw = pwd.getpwnam(AGENT_USER)
    AGENT_UID, AGENT_GID, AGENT_HOME = _pw.pw_uid, _pw.pw_gid, _pw.pw_dir
except KeyError:                 # running unprivileged outside the image (tests): act as ourselves
    AGENT_UID, AGENT_GID, AGENT_HOME = os.getuid(), os.getgid(), os.path.expanduser('~')
AS_AGENT = os.getuid() == 0 and AGENT_UID != 0


def agent_env() -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith('SANDBOX_')}
    env.update(HOME=AGENT_HOME, USER=AGENT_USER, LOGNAME=AGENT_USER, TERM='dumb', PAGER='cat', GIT_PAGER='cat')
    return env


def _demote():
    if AS_AGENT:
        os.setgroups([])
        os.setgid(AGENT_GID)
        os.setuid(AGENT_UID)
    os.setsid()


def _chown(path: str):
    if AS_AGENT:
        try:
            os.chown(path, AGENT_UID, AGENT_GID)
        except OSError:
            pass


# ---------------------------------------------------------------- shell

def run_isolated(command: str, timeout: int) -> dict:
    """A fresh `bash -lc` per command; the call returns when that bash exits. On timeout the whole process group is killed.

    Output goes to unlinked temp files, not pipes. A job the command backgrounds (`cd app && nohup next start > log &`)
    inherits bash's stdout, and through a pipe it would hold the call open until the timeout killed it; through a file it
    keeps running after the call returns, as it would in a long-lived shell."""
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        # `/bin/bash` and a first line ahead of the command, so bash's own errors read `/bin/bash: line 2: ...` as scored.
        p = subprocess.Popen(['/bin/bash', '-lc', ':\n' + command], cwd=AGENT_HOME, env=agent_env(), preexec_fn=_demote,
                             stdin=subprocess.DEVNULL, stdout=out, stderr=err)
        try:
            p.wait(timeout=timeout)
            timed_out = False
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()
            timed_out = True
        stdout, stderr = _tail(out), _tail(err)
    if timed_out:
        return {'error': f'Timed out: bash command did not complete in {timeout} seconds. Current stdout={stdout} and stderr={stderr}.'}
    # As scored: one trailing newline dropped, stderr only when there is some, no exit status.
    res = {'output': _chomp(stdout)}
    if stderr:
        res['error'] = _chomp(stderr)
    return res


def _chomp(text: str) -> str:
    return text[:-1] if text.endswith('\n') else text


def _tail(f) -> str:
    size = f.seek(0, os.SEEK_END)
    f.seek(max(0, size - OUTPUT_CAP))
    return f.read(OUTPUT_CAP).decode(errors='replace')


class PersistentShell:
    """One long-lived bash for backgrounded commands (servers, `nohup ... &`): their children keep running after the
    call returns. Output goes to a log file; a call reads from its own offset up to a unique end marker."""

    def __init__(self):
        self.lock = threading.Lock()
        self.proc = None
        state = os.environ.get('SANDBOX_STATE_DIR') or ('/var/lib/sandbox' if AS_AGENT else '/tmp')
        os.makedirs(state, exist_ok=True)
        self.log = Path(state) / f'shell-{os.getpid()}.log'
        self.start()

    def start(self):
        if self.proc and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        self.log.parent.mkdir(parents=True, exist_ok=True)
        fh = open(self.log, 'wb')
        self.proc = subprocess.Popen(['bash', '--noprofile', '--norc'], cwd=AGENT_HOME, env=agent_env(),
                                     preexec_fn=_demote, stdin=subprocess.PIPE, stdout=fh, stderr=subprocess.STDOUT)
        fh.close()

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def run(self, command: str, timeout: int) -> dict:
        with self.lock:
            if not self.alive():
                return {'system': 'tool must be restarted'}
            marker = f'__SBX_END_{uuid.uuid4().hex}__'
            start = self.log.stat().st_size
            self.proc.stdin.write(f'{command}\necho "{marker}"\n'.encode())
            self.proc.stdin.flush()
            deadline = time.time() + timeout
            while time.time() < deadline:
                with open(self.log, 'rb') as f:
                    f.seek(start)
                    text = f.read().decode(errors='replace')
                i = text.find(marker)
                if i >= 0:
                    return {'output': _chomp(text[:i][-OUTPUT_CAP:])}
                if not self.alive():
                    return {'output': _chomp(text[-OUTPUT_CAP:]), 'system': 'tool must be restarted'}
                time.sleep(0.1)
            return {'error': f'Timed out: bash did not return in {timeout} seconds. Current stdout={text[-OUTPUT_CAP:]} and stderr=.'}


SHELL: PersistentShell | None = None


def execute_command(body: dict) -> dict:
    global SHELL
    if body.get('restart'):
        SHELL = PersistentShell()
        return {'output': 'shell restarted'}
    command = body.get('command') or ''
    if not command.strip():
        return {'error': 'empty command'}
    timeout = max(1, min(int(body.get('timeout') or 120), MAX_TIMEOUT_S))
    if body.get('isolated', True):
        return run_isolated(command, timeout)
    if SHELL is None:
        SHELL = PersistentShell()
    return SHELL.run(command, timeout)


# ---------------------------------------------------------------- files

def _pdf_text(path: str) -> str:
    """A PDF as the scored server returned it: each page's PyMuPDF text under a `--- Page N ---` line."""
    import fitz  # PyMuPDF, in the server venv; imported here so the shell endpoints never need it
    with fitz.open(path) as doc:
        return ''.join(f'--- Page {i} ---\n{page.get_text()}\n\n' for i, page in enumerate(doc, 1))


def _agent_can(path: str, mode: int) -> bool:
    """Run the access check as the agent user would, so the root server never reads or writes for the model what the
    agent itself could not (e.g. a root-only file holding grading material)."""
    if not AS_AGENT:
        return os.access(path, mode)
    flag = {os.R_OK: '-r', os.W_OK: '-w'}[mode]
    r = subprocess.run(['test', flag, path], preexec_fn=_demote)
    return r.returncode == 0


# File operations answer with the scored server's messages (they are what the model reads). Their str_replace is the
# reference text editor's: tabs are expanded in the whole file, and a successful edit shows a numbered snippet of
# SNIPPET_LINES lines either side.
SNIPPET_LINES = 4


def _no_path(path: str) -> dict:
    return {'error': f'The path {path} does not exist. Please provide a valid path.'}


def _numbered(text: str, what: str, first: int = 1) -> str:
    lines = '\n'.join(f'{i + first:6}\t{line}' for i, line in enumerate(text.expandtabs().split('\n')))
    return f"Here's the result of running `cat -n` on {what}:\n{lines}\n"


def _read_text(path: str) -> str | dict:
    """The file as UTF-8 text, or the scored server's error reply (permission, undecodable bytes)."""
    if not _agent_can(path, os.R_OK):
        return {'error': f"Ran into [Errno 13] Permission denied: '{path}' while trying to read {path}"}
    try:
        with open(path, 'rb') as f:
            return f.read(OUTPUT_CAP * 5).decode('utf-8')
    except (OSError, UnicodeDecodeError) as e:
        return {'error': f'Ran into {e} while trying to read {path}'}


def _write_text(path: str, text: str) -> dict | None:
    parent = os.path.dirname(path) or '/'
    if not os.path.isdir(parent):
        return {'error': f"Ran into [Errno 2] No such file or directory: '{path}' while trying to write to {path}"}
    existed = os.path.exists(path)
    if not _agent_can(path if existed else parent, os.W_OK):
        return {'error': f"Ran into [Errno 13] Permission denied: '{path}' while trying to write to {path}"}
    with open(path, 'w', encoding='utf-8') as f:
        f.write(text)
    if not existed:
        _chown(path)
    return None


def file_operation(body: dict) -> dict:
    path = body.get('path') or ''
    op = body.get('command') or ''
    if not path.startswith('/'):
        path = os.path.join(AGENT_HOME, path)
    if op in ('view_raw', 'view'):
        if not os.path.exists(path):
            return _no_path(path)
        if os.path.isdir(path):
            if op == 'view_raw':
                return {'error': f'The path {path} is a directory and only the `view` command can be used on directories'}
            return {'output': '\n'.join(sorted(os.listdir(path)))}
        if path.lower().endswith('.pdf') and _agent_can(path, os.R_OK):
            return {'output': _pdf_text(path)}
        text = _read_text(path)
        if isinstance(text, dict):
            return text
        return {'output': text if op == 'view_raw' else _numbered(text, path)}
    if op in ('overwrite', 'create'):
        if op == 'create' and os.path.exists(path):
            return {'error': f'File already exists at: {path}. Cannot overwrite files using command `create`.'}
        err = _write_text(path, body.get('file_text') or '')
        return err or {'output': f'File created successfully at: {path}'}
    if op == 'str_replace':
        if not os.path.exists(path):
            return _no_path(path)
        text = _read_text(path)
        if isinstance(text, dict):
            return text
        text = text.expandtabs()
        old, new = (body.get('old_str') or '').expandtabs(), (body.get('new_str') or '').expandtabs()
        n = text.count(old)
        if n == 0:
            return {'error': f'No replacement was performed, old_str `{old}` did not appear verbatim in {path}.'}
        if n > 1:
            lines = [i + 1 for i, line in enumerate(text.split('\n')) if old in line]
            return {'error': f'No replacement was performed. Multiple occurrences of old_str `{old}` in lines {lines}. '
                             'Please ensure it is unique'}
        edited = text.replace(old, new)
        err = _write_text(path, edited)
        if err:
            return err
        at = text.split(old)[0].count('\n')
        start, end = max(0, at - SNIPPET_LINES), at + SNIPPET_LINES + new.count('\n')
        snippet = '\n'.join(edited.split('\n')[start:end + 1])
        return {'output': f'The file {path} has been edited. ' + _numbered(snippet, f'a snippet of {path}', start + 1)
                          + 'Review the changes and make sure they are as expected. Edit the file again if necessary.'}
    return {'error': f'unknown file operation {op!r}'}


# ---------------------------------------------------------------- browser

class Browser:
    """Headless Chromium on its own thread (Playwright's sync API is thread-bound); calls are queued to it."""

    KEYS = {'return': 'Enter', 'enter': 'Enter', 'esc': 'Escape', 'escape': 'Escape', 'tab': 'Tab', 'backspace': 'Backspace',
            'delete': 'Delete', 'space': ' ', 'up': 'ArrowUp', 'down': 'ArrowDown', 'left': 'ArrowLeft', 'right': 'ArrowRight',
            'page_down': 'PageDown', 'pagedown': 'PageDown', 'page_up': 'PageUp', 'pageup': 'PageUp', 'home': 'Home',
            'end': 'End', 'ctrl': 'Control', 'control': 'Control', 'cmd': 'Meta', 'super': 'Meta', 'alt': 'Alt', 'shift': 'Shift'}

    def __init__(self):
        self.q: queue.Queue = queue.Queue()
        self.page = None
        self.error = None
        self.mouse = (0.0, 0.0)          # where the pointer is; a click without a coordinate lands there
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        try:
            from playwright.sync_api import sync_playwright
            pw = sync_playwright().start()
            browser = pw.chromium.launch(headless=True, args=['--no-sandbox', '--disable-dev-shm-usage'])
            self.context = browser.new_context(viewport={'width': VIEWPORT[0], 'height': VIEWPORT[1]})
            self.page = self.context.new_page()
        except Exception as e:  # noqa: BLE001 - reported on every browser call
            self.error = f'browser unavailable: {type(e).__name__}: {e}'
        while True:
            body, box = self.q.get()
            try:
                box['res'] = self._act(body) if self.page else {'error': self.error or 'browser not started'}
            except Exception as e:  # noqa: BLE001 - one failed action is an error reply, not a dead browser
                box['res'] = {'error': f'{type(e).__name__}: {str(e)[:500]}'}
            box['done'].set()

    def call(self, body: dict, timeout: float = 120) -> dict:
        box = {'done': threading.Event()}
        self.q.put((body, box))
        if not box['done'].wait(timeout):
            return {'error': 'browser action timed out'}
        return box['res']

    def _xy(self, coord, dims):
        x, y = float(coord[0]), float(coord[1])
        if dims and dims[0] and dims[1]:
            x, y = x * VIEWPORT[0] / float(dims[0]), y * VIEWPORT[1] / float(dims[1])
        return x, y

    def _shot(self) -> str:
        return base64.b64encode(self.page.screenshot(type='png')).decode()

    def _key(self, chord: str) -> str:
        return '+'.join(self.KEYS.get(k.strip().lower(), k.strip() if len(k.strip()) == 1 else k.strip().capitalize())
                        for k in chord.split('+'))

    def _act(self, b: dict) -> dict:
        """One action, answered with the scored server's messages: `<action> done` plus whether the URL changed."""
        a, p, dims = b.get('action'), self.page, b.get('display_dims')
        if a == 'screenshot':
            return {'output': 'Screenshot captured', 'base64_image': self._shot()}
        if a == 'go_to_url':
            url = b['url']
            try:
                resp = p.goto(url, wait_until='load', timeout=60_000)
            except Exception as e:  # noqa: BLE001 - the navigation error is the reply
                return {'error': f'Failed to navigate to {url}: {e}\n with status - None'}
            return {'output': f'Opened {url} in browser with status - {resp.status if resp else None}'}
        if a == 'read_page':
            return {'output': f'{p.title()}\n{p.url}\n\n' + p.inner_text('body')}
        if a == 'wait':
            seconds = int(b.get('duration') or WAIT_SECONDS)
            p.wait_for_timeout(seconds * 1000)
            return {'output': f'Waited for {seconds} seconds'}
        if a == 'execute_javascript':
            # page.evaluate on `url` (opened first unless the page is already there); the result comes back as JSON.
            # The app suite's browser_console_exec tool (livebench/harness/tools/app_tools.py) is the caller.
            url = b.get('url')
            if url and p.url.rstrip('/') != url.rstrip('/'):
                p.goto(url, wait_until='load', timeout=60_000)
            result = p.evaluate(b.get('javascript') or 'undefined')
            return {'output': json.dumps(result, default=str, ensure_ascii=False)}
        before = p.url
        if a in ('left_click', 'right_click', 'double_click', 'mouse_move'):
            if b.get('coordinate'):
                self.mouse = self._xy(b['coordinate'], dims)
            x, y = self.mouse
            if a == 'mouse_move':
                p.mouse.move(x, y)
            else:
                p.mouse.click(x, y, button='right' if a == 'right_click' else 'left', click_count=2 if a == 'double_click' else 1)
            p.wait_for_timeout(300)
        elif a == 'left_click_drag':
            x0, y0 = self._xy(b['start_coordinate'], dims)
            self.mouse = self._xy(b['coordinate'], dims)
            p.mouse.move(x0, y0)
            p.mouse.down()
            p.mouse.move(*self.mouse, steps=10)
            p.mouse.up()
        elif a == 'type':
            p.keyboard.type(b.get('text') or '', delay=10)
        elif a == 'key':
            p.keyboard.press(self._key(b.get('text') or ''))
            p.wait_for_timeout(200)
        elif a == 'scroll':
            if b.get('coordinate'):
                self.mouse = self._xy(b['coordinate'], dims)
                p.mouse.move(*self.mouse)
            n = int(b.get('scroll_amount') or 3) * 100
            dx, dy = {'up': (0, -n), 'down': (0, n), 'left': (-n, 0), 'right': (n, 0)}[b.get('scroll_direction') or 'down']
            p.mouse.wheel(dx, dy)
            p.wait_for_timeout(300)
        elif a == 'select_option':
            x, y = self._xy(b['coordinate'], dims)
            handle = p.evaluate_handle('([x, y]) => document.elementFromPoint(x, y)', [x, y]).as_element()
            if handle is None or handle.evaluate('e => e.tagName') != 'SELECT':
                return {'error': 'no <select> element at that coordinate'}
            handle.select_option(label=b.get('text') or '')
        else:
            return {'error': f'Unknown action {a!r}'}
        return {'output': f'{a} done', 'url_changed': p.url != before}


BROWSER: Browser | None = None
BROWSER_LOCK = threading.Lock()


def perform_action(body: dict) -> dict:
    global BROWSER
    with BROWSER_LOCK:
        if BROWSER is None:
            BROWSER = Browser()
    return BROWSER.call(body)


# ---------------------------------------------------------------- scraping

# Crawl4AI with the scored server's settings, run by the agent's own python (which carries Crawl4AI and the same
# Playwright as this server, so it finds the browsers under PLAYWRIGHT_BROWSERS_PATH). A page that fails comes back as
# the string 'None', as it did on the scored image.
SCRAPE_SCRIPT = r"""
import asyncio, json, sys
from crawl4ai import AsyncWebCrawler, CacheMode, CrawlerRunConfig
from crawl4ai.markdown_generation_strategy import DefaultMarkdownGenerator
req = json.load(sys.stdin)
urls, links = req['urls'], bool(req.get('include_links'))
async def main():
    config = CrawlerRunConfig(cache_mode=CacheMode.DISABLED,
                              markdown_generator=DefaultMarkdownGenerator(options={'ignore_links': not links}),
                              exclude_all_images=not links, table_score_threshold=5, page_timeout=10 * 1000)
    async with AsyncWebCrawler() as crawler:
        results = await crawler.arun_many(urls, config=config)
    got = {r.url: str(r.markdown) for r in results}
    return [got.get(u, '') for u in urls]
out = asyncio.run(main())
sys.stdout.write('\n@@SCRAPE@@' + json.dumps(out))
"""
SCRAPE_TIMEOUT = 60
AGENT_PYTHON = os.environ.get('SANDBOX_AGENT_PYTHON', '/usr/local/bin/python3')


def scrape_urls(body: dict) -> dict:
    """Page markdown for each URL, fetched from inside the sandbox so the sandbox's egress policy applies."""
    urls = list(body.get('urls') or [])
    if not urls:
        return {'success': True, 'output': []}
    try:
        r = subprocess.run([AGENT_PYTHON, '-c', SCRAPE_SCRIPT], input=json.dumps({'urls': urls, 'include_links': body.get('include_links')}),
                           capture_output=True, text=True, timeout=SCRAPE_TIMEOUT, env=agent_env(), cwd=AGENT_HOME,
                           preexec_fn=_demote)
    except subprocess.TimeoutExpired:
        return {'error': f'Timed out: scraping did not complete in {SCRAPE_TIMEOUT} seconds.'}
    if '@@SCRAPE@@' not in r.stdout:
        logging.info(f'scrape failed: exit {r.returncode}')
        return {'error': 'Scraping failed.'}
    return {'success': True, 'output': json.loads(r.stdout.rsplit('@@SCRAPE@@', 1)[1])}


# ---------------------------------------------------------------- http

ROUTES = {'executeCommand': execute_command, 'performFileOperation': file_operation,
          'performAction': perform_action, 'scrapeUrls': scrape_urls}


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, fmt, *args):   # method + path + status only; never bodies
        logging.info('%s %s', self.command, self.path)

    def _send(self, code: int, payload):
        data = json.dumps(payload).encode() if not isinstance(payload, bytes) else payload
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _authed(self) -> bool:
        return not AUTH or hmac.compare_digest(self.headers.get('X-Sandbox-Auth', ''), AUTH)

    def do_GET(self):
        if self.path.rstrip('/') == '/test':
            return self._send(200, {'output': 'ok'})
        self._send(404, {'error': 'not found'})

    def do_POST(self):
        if not self._authed():
            return self._send(401, {'error': 'unauthorized'})
        fn = ROUTES.get(self.path.strip('/'))
        n = int(self.headers.get('Content-Length') or 0)
        try:
            body = json.loads(self.rfile.read(n) or b'{}')
        except ValueError:
            return self._send(400, {'error': 'body is not JSON'})
        if fn is None:
            return self._send(404, {'error': f'unknown endpoint {self.path}'})
        try:
            self._send(200, fn(body))
        except Exception as e:  # noqa: BLE001 - the harness reads errors from the body
            logging.exception('handler failed')
            self._send(200, {'error': f'{type(e).__name__}: {str(e)[:500]}'})


def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    if not AUTH:
        logging.warning('SANDBOX_AUTH is empty: any client that can reach this port can drive the sandbox')
    srv = ThreadingHTTPServer(('0.0.0.0', PORT), Handler)
    srv.daemon_threads = True
    logging.info(f'sandbox api on :{PORT} (agent user {AGENT_USER}, uid {AGENT_UID})')
    srv.serve_forever()


if __name__ == '__main__':
    main()
