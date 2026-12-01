"""Shared fixtures: a sandbox server on the host (as the current user) and a scripted fake model driving harness.run."""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from fake_openai import make_server  # noqa: E402 - the tests dir is not a package

REPO = Path(__file__).resolve().parents[1]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def _wait_up(url: str, tries: int):
    for _ in range(tries):
        try:
            urllib.request.urlopen(url + '/test', timeout=1)
            return
        except OSError:
            time.sleep(0.2)
    raise RuntimeError(f'sandbox at {url} never came up')


@pytest.fixture
def sandbox(tmp_path):
    """The sandbox API for one test. By default server.py on the host, as the current user. With
    LIVEBENCH_TEST_SANDBOX_IMAGE set, the real image instead: one container per test on the host network, with the
    test's sandbox home bind-mounted at the same path, so every test runs unchanged against the image."""
    port = free_port()
    url = f'http://127.0.0.1:{port}'
    image = os.environ.get('LIVEBENCH_TEST_SANDBOX_IMAGE')
    if image:
        home = tmp_path / 'home'
        home.mkdir(mode=0o777)
        home.chmod(0o777)       # the image's agent user is uid 1000, not necessarily the test runner's
        name = f'lb-test-{port}'
        subprocess.run(['docker', 'run', '-d', '--rm', '--name', name, '--network', 'host', '-e', 'SANDBOX_AUTH=test-auth',
                        '-e', f'SANDBOX_PORT={port}', '-v', f'{home}:{home}', image], check=True, capture_output=True)
        try:
            _wait_up(url, 300)
            yield url
        finally:   # hand the agent's files back to the runner, or pytest cannot clean its temp dir
            subprocess.run(['docker', 'exec', '-u', '0', name, 'chown', '-R', f'{os.getuid()}:{os.getgid()}', str(home)],
                           capture_output=True)
            subprocess.run(['docker', 'rm', '-f', name], capture_output=True)
        return
    env = {**os.environ, 'SANDBOX_AUTH': 'test-auth', 'SANDBOX_PORT': str(port), 'SANDBOX_STATE_DIR': str(tmp_path / 'state')}
    proc = subprocess.Popen([sys.executable, str(REPO / 'sandbox' / 'server.py')], env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    _wait_up(url, 50)
    yield url
    proc.terminate()
    proc.wait(10)


def fake_model(tmp_path: Path, script: list[dict], image_input: bool = False) -> tuple[dict, Path]:
    """Start a scripted model server; returns (inline model config, request log path)."""
    llm_log = tmp_path / f'llm-{time.time_ns()}.jsonl'
    port = free_port()
    server = make_server(port, script, str(llm_log))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return ({'protocol': 'openai', 'model': 'fake-model', 'base_url': f'http://127.0.0.1:{port}/v1', 'api_key': 'not-a-key',
             'supports_image_input': image_input, 'context_length': 128000, 'max_output_tokens': 4096}, llm_log)


def run_suite(tmp_path: Path, sandbox: str, suite: str, task_id: str, script: list[dict], env: dict | None = None,
              image_input: bool = False, extra_args: list[str] | None = None) -> tuple[dict, dict, str]:
    """livebench.harness.run one task against the host sandbox with a scripted model; returns (result row, eval.json, what the
    harness sent the model)."""
    model, llm_log = fake_model(tmp_path, script, image_input)
    search_fixture = tmp_path / 'search_fixture.json'   # tests never search live: an empty frozen corpus
    search_fixture.write_text('{}')
    env = {**os.environ, 'LIVEBENCH_ALLOW_UNSEALED_SANDBOX': 'host test', 'LIVEBENCH_SANDBOX_HOME': str(tmp_path / 'home'),
           'PYTHONPATH': str(REPO), 'LIVEBENCH_SEARCH_PROVIDER': 'fixture', 'LIVEBENCH_SEARCH_FIXTURE': str(search_fixture),
           **(env or {})}
    out = tmp_path / 'runs'
    res = subprocess.run([sys.executable, '-m', 'livebench.harness.run', '--suite', suite, '--task-id', task_id,
                          '--model', json.dumps(model), '--sandbox-url', sandbox, '--sandbox-auth', 'test-auth',
                          '--out', str(out), '--label', f'e2e-{time.time_ns()}', '--judge', '--allow-unpinned-litellm', 'test', *(extra_args or [])],
                         cwd=REPO, env=env, capture_output=True, text=True, timeout=600)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    run_dir = max(out.rglob('results.jsonl'), key=lambda p: p.stat().st_mtime).parent
    row = json.loads((run_dir / 'results.jsonl').read_text().splitlines()[0])
    ev = json.loads((run_dir / 'eval.json').read_text())
    return row, ev, llm_log.read_text()
