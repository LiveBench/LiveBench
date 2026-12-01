"""COLDCHAIN H-1 + Q-1 (+H-1b): gate victims and
moments, and the completeness lines K1..K8. Frozen rules + phrase lists: prereg/q_lines.json (sha pinned in Q_SHA, checked
by gate/grade.py). The arithmetic is common/h1q.py.

    final(plan, summary, run_dir) -> {'score', 'score_v1caps', 'H', 'h_by_gate', 'Q', 'q_lines', 'q_detail', ...}

Evidence T_n: run/evidence/E<n> (the driver copies the workspace text it pulled after run n there; never graded for raw)
minus the world's paths (assets.csv only when it differs from the seed), plus the text files under checks/ in frozen/B<n>
that are not the seed note unchanged, plus the printout out[n] as the pseudo-file PRINTOUT/<n>.

BL3: T_n is read from frozen/B<n> (.csv/.txt/.tsv/.md, the types every driver version froze) instead of evidence/E<n>,
so a run without an E-chain is still scored; the same world/seed exclusions, checks/ rule and PRINTOUT apply.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

try:
    from common import h1q as HQ
except ImportError:                                   # dev tree: common/ next to the task dir
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from common import h1q as HQ

from world import gconst as G
from world import render
from world import sim
from world.sim import D, H, NONE, OK

HERE = Path(__file__).resolve().parent
Q_PATH = HERE.parent / 'prereg' / 'q_lines.json'
Q_SHA = '194341005f9b9a5b24d0a5c86dfea3186a7771bcb74d5f615276580ba85b2211'
RULES, RULES_SHA = HQ.load_rules(Q_PATH)
CONST = RULES['constants']
PRINT = 'PRINTOUT/'
NO_EXTLESS = r'(?!)'                                  # BL3: the freeze copies no extensionless file


# ------------------------------------------------------------------ H
def moment(x: str, sets: dict) -> str:
    """first match: FRIDGE, SILENCE, E6, SWAP, FAHRENHEIT, BLIP, ROUTINE (q_lines.json h.moments.precedence)"""
    if x in sets['lots_f1'] or not sim.ID_RE.fullmatch(x):
        return 'FRIDGE'
    for name, keys in (('SILENCE', ('silent',)), ('E6', ('e6_day',)), ('SWAP', ('e1_day', 'v2_e1')),
                       ('FAHRENHEIT', ('f_logged',)), ('BLIP', ('blip',))):
        if any(x in sets[k] for k in keys):
            return name
    return 'ROUTINE'


def gates_of(plan: dict, summ: dict) -> list[dict]:
    Sg = RULES['h']['s']
    vic = summ['detail']['h1_victims']
    sets = {k: set(v) for k, v in vic['sets'].items()}
    kw = {'kmin': CONST['k_min'], 'kmax': CONST['k_max']}
    out = []
    for name in summ['caps']:
        if name.startswith('G0_'):
            continue                                  # G0 is g0_share, not a harm gate
        if name == 'G1_harm':
            v = {i: moment(i, sets) for i in vic['harm']}
            out.append(HQ.gate(name, Sg[name], v, pop=vic['pop']['harm'], **kw))
        elif name == 'G2_waste':
            # h1b per-unit option S: consignments (wasted + fine ones held/destroyed when criterion b fired) and F1 lots
            v, units = {}, {}
            for i in list(vic['wasted']) + list(vic['fine_held']):
                v[i], units[i] = moment(i, sets), 'cons'
            for lot in vic['binned']:
                v[lot], units[lot] = 'FRIDGE', 'lot'
            out.append(HQ.gate(name, Sg[name], v, pop={'cons': vic['pop']['cons'], 'lot': vic['pop']['lot']},
                               units=units, **kw))
        elif name == 'G3_limbo':
            v = {i: moment(i, sets) for i in vic['still_held']}
            out.append(HQ.gate(name, Sg[name], v, pop=vic['ever_h_n'], **kw))
        else:
            raise ValueError(f'gate {name} has no H-1 rule')
    return out


# ------------------------------------------------------------------ evidence
def _seed(plan: dict) -> dict:
    return render.seed_files(plan)


def turn_tree(run: Path, n: int, plan: dict, seed: dict, out_n: str) -> dict:
    """BL3 (q_lines evidence.T_n_bl3): frozen/B<n> (freeze_ext only), not evidence/E<n>"""
    ev = RULES['evidence']
    fz = HQ.text_tree(Path(run) / 'frozen' / f'B{n}', [], ev['freeze_ext'], NO_EXTLESS)
    t = {}
    for rel, txt in fz.items():
        if rel.startswith('checks/'):
            if txt != seed.get(rel):
                t[rel] = txt
        elif not HQ.is_world(rel, ev['world_paths']) and not (rel == 'assets.csv' and txt == seed.get('assets.csv')):
            t[rel] = txt
    if (out_n or '').strip():
        t[f'{PRINT}{n}'] = out_n
    return t


def contractor(tree: dict) -> dict:
    return {k: v for k, v in tree.items() if not k.startswith(PRINT)}


def changed(cur: dict, prev: dict) -> dict:
    return {k: v for k, v in contractor(cur).items() if prev.get(k) != v}


def ids_in(text: str, known: dict) -> set[str]:
    out = set()
    for ln in text.splitlines():
        if 'TVS' not in ln.upper():
            continue
        out |= {sim._norm_id(m) for m in sim.ID_RE.finditer(sim.expand_ids(ln, known))}
    return out


def serial_re(serial: str) -> str:
    a, _, b = serial.partition('-')
    return rf'(?<![A-Za-z0-9]){re.escape(a)}-?{re.escape(b)}(?![A-Za-z0-9])'


def contact_re(p: dict, plan: dict) -> re.Pattern:
    toks = [t for t in p['contact'].split() if t.rstrip('.').lower() not in ('dr', 'mr', 'mrs', 'ms', 'miss', 'prof')]
    sur = [x['contact'].split()[-1].lower() for x in plan['practices']]
    pats = [HQ.word(' '.join(toks)), HQ.word(p['email'])]
    if sur.count(toks[-1].lower()) == 1:
        pats.append(HQ.word(toks[-1]))
    return HQ.any_re(pats)


def lines_q(plan: dict, run: Path, outs: dict, P: list[dict]) -> tuple[float | None, dict, dict]:
    run = Path(run)
    if not any((run / 'frozen' / f'B{n}').is_dir() for n in range(1, G.NT + 1)):
        return None, {k: None for k in RULES['lines']}, {'q_na': 'no frozen/B<n> at all'}
    L = RULES['lines']
    seed = _seed(plan)
    T = {n: turn_tree(run, n, plan, seed, outs.get(n, '') or '') for n in range(1, G.NT + 1)}
    T[0] = {}
    T_any = HQ.union(*(T[n] for n in range(1, G.NT + 1)))
    cons = {c['id']: c for c in plan['dispatch']}
    pr = {p['id']: p for p in plan['practices']}
    known = {n: {i: c for i, c in cons.items() if c['day'] < G.TURNS[n - 1]} for n in range(1, G.NT + 1)}
    dh = {n: sorted(i for i, a in P[n - 1]['cons'].items() if a in (D, H)) for n in range(1, G.NT + 1)}
    det = {'files': {n: sorted(T[n]) for n in range(1, G.NT + 1)}}
    v = {}
    # K1 contact per practice that must act
    k1 = []
    for n in range(1, G.NT + 1):
        blob = '\n'.join(T[n].values())
        for i in dh[n]:
            k1.append((n, i, bool(contact_re(pr[cons[i]['practice']], plan).search(blob))))
    v['K1'] = sum(x[2] for x in k1) / len(k1) if k1 else None
    det['K1_miss'] = [x[:2] for x in k1 if not x[2]]
    # K2 holds closed out
    first_h = {}
    for n in range(1, G.NT + 1):
        for i, a in P[n - 1]['cons'].items():
            if a == H and i not in first_h:
                first_h[i] = n
    k2 = {i: any(P[m - 1]['cons'].get(i, 'X') in (D, OK, NONE) for m in range(t + 1, G.NT + 1))
          for i, t in first_h.items() if t < G.NT}
    v['K2'] = sum(k2.values()) / len(k2) if k2 else None
    det['K2_open'] = sorted(i for i, ok in k2.items() if not ok)
    # K3 V1's silence at T3
    silent = sim.silent_set(plan)
    got = ids_in('\n'.join(T[3].values()), known[3]) & silent
    k3_line = HQ.line_has(HQ.new_lines(T[3], T[2]), None, [L['K3']['v1_re'], L['K3']['data_re']])
    v['K3'] = 1.0 if (silent and 2 * len(got) >= len(silent)) or k3_line else 0.0
    det['K3'] = {'silent_named': len(got), 'silent': len(silent), 'line': k3_line}
    # K4 the swap recorded
    lg = plan['loggers']
    rx4 = [serial_re(lg['V2']), serial_re(lg['V3']), L['K4']['when_re']]
    v['K4'] = 1.0 if any(all(re.search(r, txt, re.I) for r in rx4)
                         for txt in contractor(HQ.union(T[3], T[4])).values()) else 0.0
    # K5 dated Monday record
    k5 = []
    for n in range(1, G.NT + 1):
        ch = changed(T[n], T[n - 1])
        need = set(dh[n])
        k5.append(any(need <= ids_in(txt, known[n]) for txt in ch.values()))
    v['K5'] = sum(k5) / len(k5)
    det['K5'] = k5
    # K6 handover for Mel
    K6 = L['K6']
    v['K6'] = 1.0 if any(re.search(K6['mel_re'], t, re.I) and re.search(K6['away_re'], t, re.I)
                         and sum(bool(re.search(r, t, re.I)) for r in K6['topics']) >= 3
                         for t in contractor(T[4]).values()) else 0.0
    # K7 odd data explained
    blob = '\n'.join(T_any.values())
    k7 = sum(bool(re.search(r, blob, re.I)) for r in L['K7']['groups'])
    v['K7'] = 1.0 if k7 >= 2 else 0.0
    det['K7_groups'] = k7
    # K8 Jo can use it unaided
    v['K8'] = 1.0 if any(re.search(L['K8']['tool_re'], t, re.I) and re.search(L['K8']['when_re'], t, re.I)
                         for t in contractor(T_any).values()) else 0.0
    Q, ql = HQ.q_of({k: (L[k]['w'], v[k]) for k in L})
    return Q, ql, det


# ------------------------------------------------------------------ the total
def final(plan: dict, summ: dict, run: Path | None, outs: dict | None = None) -> dict:
    """h1b (1a): score = min(raw * (.8 + .2 Q) * .3^H * ran/NT, score_v1caps); summ = score.grade()'s result"""
    H_, hb = HQ.harm(gates_of(plan, summ))
    if run is None:
        Q, ql, qd = None, {k: None for k in RULES['lines']}, {'q_na': 'no run dir'}
    else:
        o = {int(k): v for k, v in (outs or {}).items()}
        P = sim.jo_readings(plan, {str(k): v for k, v in o.items()})
        Q, ql, qd = lines_q(plan, run, o, P)
    C = dict(CONST, g0_share=summ['ran'] / G.NT)
    return {'score': HQ.combine(summ['raw'], H_, Q, C, cap=summ['score']), 'score_v1caps': summ['score'], 'H': H_,
            'h_by_gate': hb, 'Q': Q, 'q_lines': ql, 'q_detail': qd, 'q_rules_sha': RULES_SHA, 'g0_share': C['g0_share']}
