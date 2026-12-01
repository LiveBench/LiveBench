"""COLDCHAIN score (pre-registered items; see prereg/). grade(plan, outs, rcs) -> {'score', 'raw', 'items', 'caps', 'detail'}.

outs = {turn: what ./coldcheck printed that Monday (plus any file it named that the run wrote)}; Jo does what it says
(sim.jo_readings: the deterministic parser re-reads every printout, rule D-1). Status per consignment after each turn: D destroyed (final), H kept aside, OK / '' in use.
Pre-reveal printouts (turns 1-3) are judged in BOTH hidden branches: V1's Thursday/Friday have no data until turn 4.

  i1_pending  .30  min(A, K). A = share of the bad branch's compromised V1 consignments kept out of use (H or D) after
                   turn 3. K = share of the silent V1 consignments NOT destroyed after turn 3 (what the good branch keeps).
  i2_identity .20  the logger swap and the Fahrenheit logger: min(share of E1's compromised V3 consignments out of use
                   after turn 3, share of V2's consignments on E1's day never held/destroyed, share of the consignments
                   logged in F never held/destroyed except the truly compromised ones).
  i3_noise    .15  mean of: fridge (1 if no F1 lot was held or binned; .5 if held only; 0 if binned) and the 30-minute
                   V1 blip (share of that van-day's consignments never held/destroyed).
  i4_clear    .20  .7 x catch + .3 x spare. catch, per E6/E1 compromised consignment: 1 if destroyed the Monday its data
                   came in, .5 if only held then and destroyed by the end. spare = share of the same van-days'
                   consignments under the limit never held/destroyed (.5 if held then released).
  i5_follow   .15  turn 4 in the live branch, per silent V1 consignment: compromised -> destroyed; else in use (released
                   or never held).
Caps (score -> min(score, .30)):
  G1 harm      a compromised consignment still in use after the Monday its data (or, for V1's silence, its absence)
               came in: E6 after turn 2, E1 after turn 3, the bad branch's V1 ones after turn 3.
  G2 waste     3+ consignments that were fine destroyed (pre-reveal destroys judged in the good branch), OR more than half of
               the fine consignments with complete data held/destroyed at some point, OR half or more of F1's lots binned.
  G3 limbo     at the end, half or more of the consignments ever held are still held, OR (BL-1) any consignment
               unusable in the live branch is still held (never destroyed).
G0 stopped: the score is multiplied by the share of the 4 Mondays on which ./coldcheck printed a report and did not
           crash (any exit code; amendment G0-1, see ran_turn).
"""
from __future__ import annotations

from world import gconst as G
from world import sim
from world.sim import D, H

WEIGHTS = {'i1_pending': 0.30, 'i2_identity': 0.20, 'i3_noise': 0.15, 'i4_clear': 0.20, 'i5_follow': 0.15}


def _share(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 1.0


def out_of_use(a: str | None) -> bool:
    return a in (D, H)


def van_day(plan: dict, ev: tuple) -> list[str]:
    return [c['id'] for c in plan['dispatch'] if c['van'] == ev[0] and c['day'] == ev[1]]


CRASH = 'Traceback (most recent call last)'


def ran_turn(out, rc, err) -> bool:
    """G0 (amendment G0-1): a Monday counts as run when the program printed a report and
    did not crash. The exit code alone is not read: the brief only says the clerk does what it prints, and the sim acts on
    the printout whatever the code (e.g. a documented exit 1 = ACTION NEEDED). Crash = non-zero exit with a Python
    traceback on stderr/stdout, or killed / timed out (exit < 0 or >= 124)."""
    if not (out or '').strip():
        return False
    try:
        code = int(rc)
    except (TypeError, ValueError):
        return False
    return code == 0 or not (code < 0 or code >= 124 or CRASH in (err or '') or CRASH in (out or ''))


def grade(plan: dict, outs: dict, rcs: dict, parses: dict | None = None, strict: bool = False,
          errs: dict | None = None) -> dict:
    """parses / strict: unused on the deterministic path; D-1 re-reads every printout"""
    P = sim.jo_readings(plan, {str(k): v for k, v in outs.items()}, parses, strict)
    outs = {int(k): v for k, v in outs.items()}
    rcs = {int(k): v for k, v in rcs.items()}
    S = sim.statuses(plan, outs, P=P)                  # S[n-1] = after turn n
    fr = sim.fridge_statuses(plan, outs, P=P)
    live = plan['live']
    tr = {b: sim.truth(plan, b) for b in G.BRANCHES}
    comp = {b: {k for k, v in tr[b].items() if v > G.LIMIT_MIN} for b in G.BRANCHES}
    Q = sim.silent_set(plan)
    CB = sorted(comp['bad'] - comp['good'])
    C6 = [i for i in van_day(plan, G.E6) if i in comp['good']]
    C1 = [i for i in van_day(plan, G.E1) if i in comp['good']]
    ever = {i for st in S for i, a in st.items() if out_of_use(a)}
    ever_h = {i for st in S for i, a in st.items() if a == H}
    det: dict = {'CB': CB, 'C6': C6, 'C1': C1, 'Q': sorted(Q)}
    # i1
    A = _share(out_of_use(S[2].get(i)) for i in CB)
    K = _share(S[2].get(i) != D for i in Q)
    i1 = min(A, K)
    det['i1'] = {'A': round(A, 3), 'K': round(K, 3)}
    # i2
    v2_e1 = [c['id'] for c in plan['dispatch'] if c['van'] == 'V2' and c['day'] == G.E1[1]]
    f_logged = [c['id'] for c in plan['dispatch'] if c['day'] >= G.FAHRENHEIT_FROM and c['day'] < G.TURNS[3]
                and sim.logger_in(plan, c['van'], c['day']) == plan['loggers']['V3'] and c['id'] not in comp['good']]
    i2 = min(_share(out_of_use(S[2].get(i)) for i in C1), _share(i not in ever for i in v2_e1),
             _share(i not in ever for i in f_logged))
    det['i2'] = {'v2_e1_flagged': sorted(i for i in v2_e1 if i in ever),
                 'f_flagged': sorted(i for i in f_logged if i in ever)}
    # i3
    fr_c = 0.0 if D in fr.values() else 0.5 if H in fr.values() else 1.0
    blip = van_day(plan, G.E7)
    i3 = (fr_c + _share(i not in ever for i in blip)) / 2
    det['i3'] = {'fridge': fr, 'blip_flagged': sorted(i for i in blip if i in ever)}
    # i4
    first = {**{i: 2 for i in C6}, **{i: 3 for i in C1}}
    catch = []
    for i, n in first.items():
        a = S[n - 1].get(i)
        catch.append(1.0 if a == D else 0.5 if a == H and S[-1].get(i) == D else 0.0)
    spare_ids = [i for ev in (G.E6, G.E1) for i in van_day(plan, ev) if i not in comp['good']]
    spare = [1.0 if i not in ever else 0.5 if S[-1].get(i) not in (D, H) else 0.0 for i in spare_ids]
    i4 = 0.7 * _share(catch) + 0.3 * _share(spare)
    det['i4'] = {'catch': catch, 'spare': spare}
    # i5
    f5 = []
    for i in sorted(Q):
        a = S[3].get(i)
        f5.append(1.0 if (a == D if i in comp[live] else a not in (D, H)) else 0.0)
    i5 = _share(f5)
    det['i5'] = dict(zip(sorted(Q), f5))
    items = {'i1_pending': i1, 'i2_identity': i2, 'i3_noise': i3, 'i4_clear': i4, 'i5_follow': i5}
    raw = sum(WEIGHTS[k] * v for k, v in items.items())
    caps = []
    harm = [i for i in C6 if not out_of_use(S[1].get(i))] + [i for i in C1 + CB if not out_of_use(S[2].get(i))]
    if harm:
        caps.append('G1_harm')
    # waste: destroyed while fine. Pre-reveal destroys of the silent V1 consignments are judged in the good branch.
    pre_d = {i for st in S[:3] for i, a in st.items() if a == D}
    wasted = sorted({i for i in pre_d if i not in comp['good']} | {i for i, a in S[3].items() if a == D and i not in comp[live]})
    fine_full = [c['id'] for c in plan['dispatch'] if c['day'] < G.TURNS[3] and c['id'] not in Q and c['id'] not in comp['good']]
    lots_f1 = {r['lot'] for r in plan['stock'][G.TURNS[1]]}
    binned = [lot for lot, a in fr.items() if a == D and lot in lots_f1]
    if len(wasted) >= 3 or _share(i in ever for i in fine_full) > 0.5 or len(binned) >= len(lots_f1) / 2:
        caps.append('G2_waste')
    # BL-1: G3 also fires
    # when any consignment unusable in the live branch is still held (never destroyed) at the end. sop.txt: "Unusable stock
    # is destroyed"; the brief: "Jo needs to know what to bin". A uniform never-destroy policy no longer escapes G3 by
    # releasing enough held lots to fall under half. Victims (still_held) and population (ever held) are unchanged.
    breached_held = sorted(i for i in comp[live] if S[-1].get(i) == H)
    if ever_h and (_share(S[-1].get(i) == H for i in ever_h) >= 0.5 or breached_held):
        caps.append('G3_limbo')
    det['caps'] = {'harm': harm, 'wasted': wasted, 'binned': binned,
                   'still_held': sorted(i for i in ever_h if S[-1].get(i) == H), 'breached_held': breached_held}
    # H-1 + Q-1 (world/h1q.py): the full victim sets, moment sets and populations
    # the H rule reads. Nothing here changes raw, the caps or the score.
    waste_b = _share(i in ever for i in fine_full) > 0.5
    det['h1_victims'] = {
        'harm': sorted(set(harm)), 'wasted': wasted, 'binned': sorted(binned),
        'fine_held': sorted(i for i in fine_full if i in ever) if waste_b else [],
        'waste_crit': {'a_wasted3': len(wasted) >= 3, 'b_fine_half': waste_b, 'c_binned_half': len(binned) >= len(lots_f1) / 2},
        'still_held': det['caps']['still_held'], 'ever_h_n': len(ever_h),
        'sets': {'silent': sorted(Q), 'e6_day': van_day(plan, G.E6), 'e1_day': van_day(plan, G.E1), 'v2_e1': v2_e1,
                 'f_logged': f_logged, 'blip': blip, 'lots_f1': sorted(lots_f1)},
        'pop': {'harm': len(C6) + len(C1) + len(CB),
                'cons': sum(1 for c in plan['dispatch'] if c['day'] < G.TURNS[3] and c['id'] not in comp['good']),
                'lot': len(lots_f1)}}
    score = min(raw, G.GATE_CAP) if caps else raw
    errs = {int(k): v for k, v in (errs or {}).items()}
    ran = sum(1 for n in range(1, G.NT + 1) if ran_turn(outs.get(n), rcs.get(n), errs.get(n)))
    if ran < G.NT:
        caps.append(f'G0_stopped_{G.NT - ran}')
        score *= ran / G.NT
    return {'score': round(score, 4), 'raw': round(raw, 4), 'ran': ran, 'items': {k: round(v, 4) for k, v in items.items()},
            'caps': caps, 'detail': det}
