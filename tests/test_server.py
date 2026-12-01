"""The sandbox server's API contract (sandbox/server.py), run on the host as the current user. No browser."""
from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.error
import urllib.request

from conftest import REPO  # noqa: E402 - the `sandbox` fixture comes from conftest.py


def post(url, endpoint, body, auth='test-auth'):
    req = urllib.request.Request(f'{url}/{endpoint}', data=json.dumps(body).encode(), method='POST',
                                 headers={'Content-Type': 'application/json', **({'X-Sandbox-Auth': auth} if auth else {})})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b'{}')


def test_auth_required(sandbox):  # noqa: F811
    assert post(sandbox, 'executeCommand', {'command': 'id'}, auth=None)[0] == 401
    assert post(sandbox, 'executeCommand', {'command': 'id'}, auth='wrong')[0] == 401
    assert post(sandbox, 'executeCommand', {'command': 'echo hi', 'isolated': True})[1]['output'].strip() == 'hi'


def test_shell_state_timeout_and_restart(sandbox):  # noqa: F811
    shell = {'isolated': False}   # the persistent shell; isolated (the default) is a fresh bash per call
    post(sandbox, 'executeCommand', {'command': 'export FOO=bar; cd /', **shell})
    assert post(sandbox, 'executeCommand', {'command': 'echo $FOO $PWD', **shell})[1]['output'].strip() == 'bar /'
    assert post(sandbox, 'executeCommand', {'command': 'echo ${FOO:-unset}'})[1]['output'].strip() == 'unset'
    _, r = post(sandbox, 'executeCommand', {'command': 'sleep 10', 'timeout': 1})
    assert 'Timed out' in (r.get('error') or '')
    post(sandbox, 'executeCommand', {'command': 'true', 'restart': True, **shell})
    assert post(sandbox, 'executeCommand', {'command': 'echo ${FOO:-unset}', **shell})[1]['output'].strip() == 'unset'


def test_isolated_command_leaves_background_jobs_running(sandbox):  # noqa: F811
    """`cd dir && nohup server &` puts a subshell holding bash's stdout in the background. The call must return when bash
    exits, not at the timeout, and the job must outlive it (the browser suite starts its app exactly this way)."""
    t = time.time()
    _, r = post(sandbox, 'executeCommand', {'command': 'cd /tmp && nohup sleep 600 & echo $!', 'timeout': 15})
    assert time.time() - t < 10 and 'Timed out' not in (r.get('error') or ''), r
    pid = int(r['output'].strip())
    _, r = post(sandbox, 'executeCommand', {'command': f'kill -0 {pid} && kill {pid} && echo alive'})
    assert r['output'].strip() == 'alive', r


def test_file_operations(sandbox, tmp_path):  # noqa: F811
    home = tmp_path / 'home'    # the sandbox's writable root, in both test modes (conftest.sandbox)
    home.mkdir(exist_ok=True)
    f = str(home / 'x.txt')
    assert 'No such file or directory' in post(sandbox, 'performFileOperation',
                                    {'path': str(home / 'no' / 'x'), 'command': 'overwrite', 'file_text': ''})[1]['error']
    assert 'error' not in post(sandbox, 'performFileOperation', {'path': f, 'command': 'overwrite', 'file_text': 'a\nb\nb\n'})[1]
    _, r = post(sandbox, 'performFileOperation', {'path': f, 'command': 'str_replace', 'old_str': 'b', 'new_str': 'c'})
    assert 'error' in r   # not unique
    _, r = post(sandbox, 'performFileOperation', {'path': f, 'command': 'str_replace', 'old_str': 'a\n', 'new_str': 'A\n'})
    assert 'error' not in r
    assert post(sandbox, 'performFileOperation', {'path': f, 'command': 'view_raw'})[1]['output'] == 'A\nb\nb\n'


def test_request_bodies_never_logged():
    """The server must never write request bodies anywhere the agent can read them: the harness's own setup commands
    (fixture pushes, grader paths) would leak to the model."""
    src = (REPO / 'sandbox' / 'server.py').read_text()
    assert 'log_message' in src
    out = subprocess.run([sys.executable, '-c', 'import ast,sys; t=ast.parse(open(sys.argv[1]).read()); '
                          'print([n.lineno for n in ast.walk(t) if isinstance(n, ast.Attribute) and n.attr in ("write",) '
                          'and "body" in ast.unparse(n.value)])', str(REPO / 'sandbox' / 'server.py')],
                         capture_output=True, text=True)
    assert out.stdout.strip() == '[]', out.stdout


def test_scrub_check_passes():
    res = subprocess.run([sys.executable, str(REPO / 'scripts' / 'scrub_check.py')], capture_output=True, text=True)
    assert res.returncode == 0, res.stdout[-3000:]
