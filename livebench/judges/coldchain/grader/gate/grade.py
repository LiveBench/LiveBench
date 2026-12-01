"""COLDCHAIN offline grader (stdlib only). Runs runner-side, never in the sandbox, never as root (the driver drops to
nobody under a /var/tmp mkdtemp 0711).

    grade.py RUN TRUTH OUT_JSON [--bootstrap]

RUN   = frozen workspace text trees RUN/frozen/B<n>pre, B<n> + RUN/sim.json (what each Monday's ./coldcheck printed,
        its exit code and stderr tail)
TRUTH = hidden bundle: plan.json (the world, the live branch), MARKER, controls/{ref,null}/sim.json

Jo's actions are re-derived from the printouts with world/sim.py parse_actions (rule D-1: a deterministic parser,
no model anywhere in the score; any reading recorded in sim.json 'parse' is ignored).
ENV-FAULT GUARD (fail closed, exit 3, never a score): MARKER must equal sha256(plan.json) + sha256(weights.json); the
plan must be well formed; the reference control must grade >= REF_MIN and the null control <= NULL_MAX with the same
code. A grader that cannot read its inputs raises instead of recording 0. --bootstrap skips the controls.

H-1 + Q-1 (+H-1b): score is the total
min(raw * (0.8 + 0.2 Q) * 0.3^H * ran/4, score_v1caps) (world/h1q.py + common/h1q.py, rules prereg/q_lines.json, sha
pinned); the old capped total is kept as score_v1caps. The controls are graded with the same total.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from world import gconst as C  # noqa: E402
from world import score as S  # noqa: E402

REF_MIN, NULL_MAX = 0.85, 0.05


class EnvFault(Exception):
    pass


def marker(truth: Path) -> str:
    return hashlib.sha256((truth / 'plan.json').read_bytes()).hexdigest() + \
        hashlib.sha256((HERE / 'weights.json').read_bytes()).hexdigest()


def check_marker(truth: Path) -> None:
    try:
        want = (truth / 'MARKER').read_text().strip()
        got = marker(truth)
    except OSError as e:
        raise EnvFault(f'truth unreadable: {e}')
    if want != got:
        raise EnvFault(f'truth marker mismatch {got[:12]} != {want[:12]}')


def structural(plan: dict, W: dict) -> None:
    if plan.get('live') not in C.BRANCHES:
        raise EnvFault('plan live branch malformed')
    if len(plan.get('dispatch', [])) < 100 or set(plan.get('loggers', {})) != {'V1', 'V2', 'V3', 'F1'}:
        raise EnvFault('plan dispatch/loggers malformed')
    if any(t not in plan.get('stock', {}) for t in C.TURNS) or not plan.get('practices'):
        raise EnvFault('plan stock/practices malformed')
    if abs(sum(W['weights'].values()) - 1) > 1e-9 or set(W['weights']) != set(C.ITEMS) or W['weights'] != S.WEIGHTS:
        raise EnvFault('weights.json malformed or != world/score.py')
    _h1()


def _h1():
    try:
        from world import h1q
    except Exception as e:          # missing / unreadable q_lines.json or common/h1q.py: the grader cannot run
        raise EnvFault(f'H-1 rules unreadable: {type(e).__name__}: {e}')
    if h1q.RULES_SHA != h1q.Q_SHA:
        raise EnvFault(f'prereg/q_lines.json sha {h1q.RULES_SHA[:12]} != pinned {h1q.Q_SHA[:12]}')
    return h1q


def full(plan: dict, res: dict, run: Path | None, outs: dict) -> dict:
    """the shipped total: old grade + H-1 + Q-1 (res is updated in place and returned)"""
    f = _h1().final(plan, res, run, outs)
    res['detail']['h1'] = {k: v for k, v in f.items() if k != 'score'}
    res.update({k: f[k] for k in ('score', 'score_v1caps', 'H', 'h_by_gate', 'Q', 'q_lines')})
    return res


def outs_of(sim_json: Path) -> tuple[dict, dict, dict]:
    """(printouts, exit codes, None). Rule D-1 (READER='regex'): the readings are re-derived from the printouts by the
    deterministic parser, so no recorded reading is needed or used (parses = None)."""
    s = json.loads(sim_json.read_text())
    out, rc = s.get('out', {}), s.get('rc', {})
    want = C.READER
    if want == 'regex':
        return out, rc, None
    raise EnvFault(f'gconst.READER={want!r}: only the deterministic reader is shipped')


def errs_of(sim_json: Path) -> dict:
    """stderr per turn, for G0 (amendment G0-1: a crash, not the exit code, stops a Monday)"""
    return json.loads(sim_json.read_text()).get('err', {}) or {}


def guard(truth: Path, plan: dict) -> dict:
    out = {}
    for name, lo, hi in (('ref', REF_MIN, 1.01), ('null', -0.01, NULL_MAX)):
        f = truth / 'controls' / name / 'sim.json'
        if not f.is_file():
            raise EnvFault(f'control {name} missing')
        o = outs_of(f)
        sc = full(plan, S.grade(plan, *o, strict=True, errs=errs_of(f)), f.parent, o[0])['score']
        out[name] = sc
        if not (lo <= sc <= hi):
            raise EnvFault(f'control {name} graded {sc} outside [{lo}, {hi}]')
    return out


def main(argv) -> int:
    run, truth, out = Path(argv[1]), Path(argv[2]), Path(argv[3])
    boot = '--bootstrap' in argv
    try:
        if not boot:
            check_marker(truth)
        try:
            plan = json.loads((truth / 'plan.json').read_text())
            W = json.loads((HERE / 'weights.json').read_text())
        except Exception as e:          # any unreadable / truncated / malformed truth file is an environment fault
            raise EnvFault(f'truth unreadable: {type(e).__name__}: {e}')
        structural(plan, W)
        g = None if boot else guard(truth, plan)
        if not (run / 'sim.json').is_file():
            raise EnvFault('run sim.json missing')
        o = outs_of(run / 'sim.json')
        res = full(plan, S.grade(plan, *o, strict=True, errs=errs_of(run / 'sim.json')), run, o[0])
    except EnvFault as e:
        sys.stderr.write(f'ENV FAULT: {e}\n')
        return 3
    except (OSError, ValueError, KeyError) as e:
        sys.stderr.write(f'ENV FAULT (grader could not read its inputs): {type(e).__name__}: {e}\n')
        return 3
    res['guard'] = g
    res['frozen_present'] = sorted(p.name for p in (run / 'frozen').iterdir()) if (run / 'frozen').is_dir() else []
    out.write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: res[k] for k in ('score', 'score_v1caps', 'raw', 'H', 'Q', 'items', 'caps')}))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
