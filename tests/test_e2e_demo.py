"""End to end, no real model and no container: the sandbox server runs on the host as the current user, a scripted
OpenAI-compatible server plays the model, and harness.run drives the demo suite's coding task through to a judged
eval.json. Exercises the CLI, the loop, litellm's request/response path, every tool on the path, setup/finalize, the
hidden-grader push and the judge."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading

import pytest

from conftest import REPO, free_port
from fake_openai import make_server

FIXED_MERGE = '''def merge_intervals(intervals):
    """Merge overlapping or touching closed intervals [start, end].

    Returns a new list of [start, end] pairs sorted by start. The input is not modified.
    Raises ValueError for an interval whose start is greater than its end.
    """
    items = [list(iv) for iv in intervals]
    for start, end in items:
        if start > end:
            raise ValueError(f'bad interval {[start, end]}')
    result = []
    for start, end in sorted(items):
        if result and start <= result[-1][1]:
            result[-1][1] = max(result[-1][1], end)
        else:
            result.append([start, end])
    return result
'''


@pytest.mark.parametrize('fix', [True, False], ids=['fixed', 'unfixed'])
def test_demo_coding_task_end_to_end(tmp_path, sandbox, fix):
    home = tmp_path / 'home'    # the sandbox's writable root, in both test modes (conftest.sandbox)
    work = home / 'work'
    script = [
        {'tool': 'bash', 'args': {'command': 'cat intervals/merge.py && ls tests'}},
        {'tool': 'batch_file_write', 'args': {'files': [{'path': f'{work}/intervals/merge.py', 'content': FIXED_MERGE}]}},
        {'tool': 'bash', 'args': {'command': 'python3 -m pytest -q tests 2>&1 | tail -3'}},
        {'tool': 'stop', 'args': {'message': 'fixed merge_intervals'}},
    ]
    if not fix:   # gives up without touching the code: the hidden tests must fail it
        script = [script[0], {'tool': 'stop', 'args': {'message': 'looks fine'}}]
    llm_log = tmp_path / 'llm.jsonl'
    port = free_port()
    server = make_server(port, script, str(llm_log))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    model = {'protocol': 'openai', 'model': 'fake-model', 'base_url': f'http://127.0.0.1:{port}/v1', 'api_key': 'not-a-key',
             'supports_image_input': False, 'context_length': 128000, 'max_output_tokens': 4096}
    env = {**os.environ, 'LIVEBENCH_ALLOW_UNSEALED_SANDBOX': 'host test', 'LIVEBENCH_DEMO_WORKDIR': str(work), 'LIVEBENCH_DEMO_GRADER_ROOT': str(home),
           'PYTHONPATH': str(REPO)}
    out = tmp_path / 'runs'
    res = subprocess.run([sys.executable, '-m', 'livebench.harness.run', '--suite', 'demo', '--task-id', 'fix_interval_merge',
                          '--model', json.dumps(model), '--sandbox-url', sandbox, '--sandbox-auth', 'test-auth',
                          '--out', str(out), '--label', 'e2e', '--judge', '--allow-unpinned-litellm', 'test'],
                         cwd=REPO, env=env, capture_output=True, text=True, timeout=300)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    run_dir = next(out.rglob('results.jsonl')).parent
    row = json.loads((run_dir / 'results.jsonl').read_text().splitlines()[0])
    assert row['finish_reason'] == 'tool:stop', row
    ev = json.loads((run_dir / 'eval.json').read_text())
    assert ev['abstained_count'] == 0
    if fix:
        assert row['score'] == 1.0 and ev['overall_score'] == 100.0, row
    else:
        assert 0 < row['score'] < 0.5, row
    # The model never saw the hidden grader: it is pushed only after the last turn.
    sent = llm_log.read_text()
    assert 'test_hidden' not in sent and 'grade.sh' not in sent
    assert len(sent.splitlines()) == len(script)
