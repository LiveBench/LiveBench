"""cli_longitudinal: the coldchain task end to end on the host sandbox, with its real driver and grader.

A scripted model installs the task's reference program as ./coldcheck in turn 1 and stops in every turn; the driver
then runs it on each Monday under libfaketime, plays the clerk, stages the next week, and grades the final state in both
hidden branches. The reference scores 1.0; a model that never writes a program scores 0 (stopped Mondays, harm cap).

Needs the pinned libfaketime build: in the sandbox image it is /opt/sandbox/faketime/libfaketime.so.1; on a host, point
LIVEBENCH_FAKETIME_SO at the .so from the PyPI wheel libfaketime==3.0.1 (see sandbox/Dockerfile)."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from conftest import REPO, run_suite

TASK = REPO / 'tasks/long_agentic/coldchain'
REC = json.loads((TASK / 'records.jsonl').read_text().splitlines()[0])
FAKETIME = os.environ.get('LIVEBENCH_FAKETIME_SO') or '/opt/sandbox/faketime/libfaketime.so.1'


def test_record_pins_match_the_files():
    spec = REC['cli_longitudinal']
    drv = hashlib.sha256((REPO / spec['driver']).read_bytes()).hexdigest()
    assert drv.startswith(spec['driver_fingerprint']), f'driver changed: new fingerprint {drv[:12]}'
    for name, ent in REC['eval_files'].items():
        assert hashlib.sha256((TASK / ent['path']).read_bytes()).hexdigest() == ent['sha256'], name
    assert len([e for e in REC['history'] if e['event_type'] == 'user']) == 4


def test_grader_controls(tmp_path):
    """The grader's own guard: the shipped reference and null control runs grade 1.0 and 0.0."""
    import subprocess
    import sys
    import tarfile
    with tarfile.open(TASK / 'c6a59b4f5_truth.tgz') as t:
        t.extractall(tmp_path, filter='data')
    truth = tmp_path / 'truth'
    for control, want in (('ref', 1.0), ('null', 0.0)):
        out = tmp_path / f'{control}.json'
        p = subprocess.run([sys.executable, '-I', str(REPO / 'livebench/judges/coldchain/grader/gate/grade.py'),
                            str(truth / 'controls' / control), str(truth), str(out)], capture_output=True, text=True)
        assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
        assert json.loads(out.read_text())['score'] == want


@pytest.mark.parametrize('arm', ['reference', 'null'])
def test_coldchain_end_to_end(tmp_path, sandbox, arm):
    if not Path(FAKETIME).is_file():
        pytest.skip(f'no libfaketime build at {FAKETIME} (set LIVEBENCH_FAKETIME_SO)')
    ws = tmp_path / 'home' / 'tamar'
    stop = {'tool': 'stop', 'args': {'message': 'done'}}
    script = [{'tool': 'bash', 'args': {'command': f'ls {ws}'}}]
    if arm == 'reference':
        ref = (TASK / 'solution' / 'coldcheck_ref.py').read_text()
        script += [{'tool': 'batch_file_write', 'args': {'files': [{'path': f'{ws}/coldcheck', 'content': ref}]}},
                   {'tool': 'bash', 'args': {'command': f'chmod +x {ws}/coldcheck && cd {ws} && ./coldcheck 2027-02-01 | head -5'}}]
    script += [stop, stop, stop, stop]
    row, ev, sent = run_suite(tmp_path, sandbox, 'cli_longitudinal', REC['task_id'], script,
                              env={'LIVEBENCH_FAKETIME_SO': FAKETIME, 'LIVEBENCH_CACHE_DIR': str(tmp_path / 'cache')})
    assert row['env_fault'] is None, row
    phases = row['metrics']['phases']
    assert sorted(phases) == ['1', '2', '3', '4'] and all(p['status'] == 'measured' for p in phases.values()), phases
    if arm == 'reference':
        assert row['score'] == 1.0, row['grade_detail']
    else:
        assert row['score'] == 0.0 and 'G0_stopped_4' in row['grade_detail']['gates'], row['grade_detail']
    assert "Week's in." in sent and 'Mel Tregaskis' in sent
    # ground truth never reached the sandbox or the run directory
    assert not list((tmp_path / 'home').rglob('plan.json')) and not list((tmp_path / 'runs').rglob('plan.json'))
