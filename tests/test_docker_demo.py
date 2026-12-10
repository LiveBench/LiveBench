"""The demo suite in the real sandbox image, through the Docker backend, with a scripted fake model. Skipped unless
LIVEBENCH_TEST_IMAGE names a built image (docker build -t livebench-sandbox:dev sandbox/). The host must keep containers
away from the cloud metadata service, or the harness refuses the sandbox, which is the point (sandbox/README.md)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from fake_openai import make_server  # noqa: E402
from conftest import REPO, free_port  # noqa: E402

IMAGE = os.environ.get('LIVEBENCH_TEST_IMAGE')
# Or an already-running container of the image (attached mode); on a host whose containers can reach the metadata
# service this is the only way to exercise the image, and every row records the unsealed opt-out.
ATTACHED_URL = os.environ.get('LIVEBENCH_TEST_SANDBOX_URL')
pytestmark = pytest.mark.skipif(not (IMAGE or ATTACHED_URL),
                                reason='set LIVEBENCH_TEST_IMAGE (or LIVEBENCH_TEST_SANDBOX_URL + SANDBOX_AUTH)')

SOLVE_LOG = r"""import collections, json, re
ip, hour, n5xx = collections.Counter(), collections.Counter(), 0
for line in open('access.log'):
    m = re.match(r'(\S+) .*?\[[^:]+:(\d\d):.*?" (\d{3}) ', line)
    ip[m[1]] += 1
    hour[m[2]] += 1
    n5xx += m[3].startswith('5')
json.dump({'top_ip': ip.most_common(1)[0][0], 'status_5xx': n5xx, 'busiest_hour': hour.most_common(1)[0][0]},
          open('report.json', 'w'))
"""

SCRIPTS = {
    'log_triage': [
        {'tool': 'batch_file_write', 'args': {'files': [{'path': '/home/ubuntu/work/solve.py', 'content': SOLVE_LOG}]}},
        {'tool': 'bash', 'args': {'command': 'cd /home/ubuntu/work && python3 solve.py && cat report.json'}},
        {'tool': 'stop', 'args': {'message': 'report.json written'}},
    ],
    'catalog_lookup': [
        {'tool': 'browser_open', 'args': {'url': 'http://127.0.0.1:8080/'}},
        {'tool': 'browser_read_page', 'args': {}},
        {'tool': 'submit_answer', 'args': {'answer': 'OUT-9313'}},
    ],
}


@pytest.mark.parametrize('task_id', sorted(SCRIPTS))
def test_demo_task_in_docker(tmp_path, task_id):
    port = free_port()
    log = tmp_path / 'llm.jsonl'
    server = make_server(port, SCRIPTS[task_id], str(log))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    model = {'protocol': 'openai', 'model': 'fake-model', 'base_url': f'http://127.0.0.1:{port}/v1', 'api_key': 'not-a-key',
             'supports_image_input': True, 'context_length': 128000, 'max_output_tokens': 4096}
    out = tmp_path / 'runs'
    env = {k: v for k, v in os.environ.items() if not k.startswith('LIVEBENCH_DEMO_')}
    if ATTACHED_URL:
        where = ['--sandbox-url', ATTACHED_URL, '--sandbox-auth', os.environ['SANDBOX_AUTH']]
        env['LIVEBENCH_ALLOW_UNSEALED_SANDBOX'] = 'attached image test'
    else:
        net = os.environ.get('LIVEBENCH_TEST_DOCKER_NETWORK')   # default: the harness's own isolated network
        where = ['--docker', '--image', IMAGE] + (['--docker-network', net] if net else [])
    res = subprocess.run([sys.executable, '-m', 'livebench.harness.run', '--suite', 'demo', '--task-id', task_id, *where,
                          '--model', json.dumps(model), '--out', str(out), '--label', 'docker', '--judge',
                          '--allow-unpinned-litellm', 'test'],
                         cwd=REPO, env={**env, 'PYTHONPATH': str(REPO)}, capture_output=True, text=True, timeout=600)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    row = json.loads(next(out.rglob('results.jsonl')).read_text().splitlines()[0])
    assert row['score'] == 1.0, {k: row.get(k) for k in ('score', 'error', 'env_fault', 'finish_reason', 'grade_detail')}
