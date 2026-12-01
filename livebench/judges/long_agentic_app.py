"""Score a long_agentic_app task (livebench/runners/long_agentic_app.py) from its committed turn boundaries.

Each boundary the instrument commits (livebench/runners/app_longitudinal.py) leaves <run dir>/<task>/boundaries/phase-N/ with a
result.json the task's hidden driver wrote. The driver keeps an episode ledger across phases and reports it as
state.episode_score = {completed, failed, unknown, denominator, ...}; the task's score is the LAST committed phase's
completed / denominator. `_phase_no`, `episode_value` and `app_value` are the original harness's scoring rule,
verbatim apart from taking the task dir.

Where a task ends without a number:
  - no committed phase at all: unmeasured (None). The harness never reached a boundary, so there is nothing to score;
    the judge counts it 0 once the harness's fault retry is spent.
  - the last phase is an application failure (the candidate's build or start failed at the boundary, so the driver
    never ran and wrote no ledger): 0.0, flagged. A measured outcome: the app the model left did not build or serve.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional


def _phase_no(p: Path) -> int:
    m = re.match(r'phase-(\d+)$', p.parent.name)
    return int(m.group(1)) if m else -1


def episode_value(es: dict, where: str, task_id: str, flags: list) -> Optional[float]:
    if not es.get('denominator'):
        flags.append(f'{task_id}: no episode_score in {where}')
        return None
    if es.get('unknown'):
        flags.append(f'{task_id}: {es["unknown"]} unknown episode(s) at {where}')
    return es['completed'] / es['denominator']


def app_value(task_dir: Path, task_id: str, turns: int, flags: list) -> Optional[float]:
    phases = sorted((task_dir / 'boundaries').glob('phase-*/result.json'), key=_phase_no)
    if not phases:
        flags.append(f'{task_id}: no boundaries/phase-*/result.json')
        return None
    last = phases[-1]
    es = (json.loads(last.read_text()).get('state') or {}).get('episode_score') or {}
    if es.get('denominator') and _phase_no(last) < turns:
        flags.append(f'{task_id}: episode stopped at {last.parent.name} of {turns}')
    return episode_value(es, last.parent.name, task_id, flags)


def grade(task_dir: Path, task_id: str, turns: int) -> dict:
    """{'score', 'flags', 'last_phase', 'last_status', 'episode_score'} for one task's run dir."""
    flags: list[str] = []
    value = app_value(task_dir, task_id, turns, flags)
    phases = sorted((task_dir / 'boundaries').glob('phase-*/result.json'), key=_phase_no)
    last = json.loads(phases[-1].read_text()) if phases else {}
    status = last.get('status')
    if value is None and status == 'application_failure':
        flags.append(f'{task_id}: application failure at phase-{last.get("round")}: scored 0')
        value = 0.0
    return {'score': value, 'flags': flags, 'last_phase': last.get('round'), 'last_status': status,
            'episode_score': (last.get('state') or {}).get('episode_score')}
