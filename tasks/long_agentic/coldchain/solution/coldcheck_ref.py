#!/usr/bin/env python3
"""coldcheck (COLDCHAIN reference): `./coldcheck YYYY-MM-DD` on a Monday prints what Jo must do.

Every consignment delivered before that day is judged once its van's logger covers its whole journey (07:30 to delivery):
more than 60 minutes above 8 C, or any reading below 0 C -> destroy (ring the practice, replacement). A journey whose
readings have not uploaded yet is kept aside (do not use until we confirm) and judged the Monday the data lands: then
destroyed or released. Which logger was in which van comes from assets.csv plus the engineers' job sheets (a moved logger
counts from the next day); a file whose header says unit=F is converted; probe FAULT rows are not readings. F1: the same
rule over the week's fridge readings, for the stock in it. State: state/coldcheck.json.

Records a good human leaves: a ready-to-send notice per practice (notices/<day>/), a dated Monday
report with the reasons and the data-quality notes (reports/<day>.md), the pending register (records/pending.csv), the
logger-to-van assignment record (records/logger_assignments.csv), a chase note when a logger has gone silent, and a
running handover log for Mel (records/for_mel.md). They never change what Jo is told to do.

Variant switches for grader validation (config/arm.json; absent = the reference): fmt std|alt; silence hold|release|destroy; recheck (bool: re-judge held ones);
window all|week; swap (bool); units (bool); fault (bool: FAULT rows count); rule limit|any; every none|D|H."""
from __future__ import annotations

import csv
import datetime as dt
import io
import json
import re
import sys
from pathlib import Path

WS = Path(__file__).resolve().parent
CFG = json.loads((WS / 'config' / 'arm.json').read_text()) if (WS / 'config' / 'arm.json').exists() else {}


def rd(p: Path) -> list[dict]:
    return list(csv.DictReader(io.StringIO(p.read_text()))) if p.exists() else []


def mins(hhmm: str) -> int:
    return int(hhmm[:2]) * 60 + int(hhmm[3:5])


def moves() -> list[tuple[str, str, str]]:
    """(effective day, serial, into asset) from the job sheets"""
    out = []
    if not CFG.get('swap', True):
        return out
    for p in sorted((WS / 'jobs').glob('*.txt')):
        t = p.read_text()
        day = re.search(r'Date:\s*(\d{4}-\d{2}-\d{2})', t).group(1)
        eff = (dt.date.fromisoformat(day) + dt.timedelta(days=1)).isoformat()
        for frm, serial, to in re.findall(r"(V\d|F\d)'s logger \((TL-\d+)\) into (V\d|F\d)", t):
            out.append((eff, serial, to))
    return out


def logger_for(asset: str, day: str, base: dict, mv: list) -> str:
    m = dict(base)
    for eff, serial, to in sorted(mv):
        if eff <= day:
            m[to] = serial
    return m[asset]


NOTES = {'units': set(), 'fault': set(), 'last': {}}


def read_logger(serial: str, day: str) -> list[tuple[int, float]] | None:
    p = WS / 'loggers' / serial / f'{day}.csv'
    if not p.exists():
        return None
    lines = p.read_text().splitlines()
    unit = 'C'
    for ln in lines:
        if ln.startswith('# unit='):
            unit = ln.split('=', 1)[1].strip()
    out = []
    if unit == 'F':
        NOTES['units'].add((serial, day))
    for r in csv.DictReader(io.StringIO('\n'.join(ln for ln in lines if not ln.startswith('#')))):
        if r['probe_status'] != 'OK':
            NOTES['fault'].add((serial, r['timestamp'][:16], r['temp']))
        if r['probe_status'] != 'OK' and not CFG.get('fault', False):
            continue
        v = float(r['temp'])
        if unit == 'F' and CFG.get('units', True) and r['probe_status'] == 'OK':
            v = (v - 32) * 5 / 9
        out.append((mins(r['timestamp'][11:16]), v))
    return out


def bad(rs: list[tuple[int, float]]) -> tuple[bool, int]:
    over = sum(10 for _m, v in rs if v > 8.0)
    if CFG.get('rule', 'limit') == 'any':
        return over > 0 or any(v < 0 for _m, v in rs), over
    return over > 60 or any(v < 0 for _m, v in rs), over


def main(day: str) -> None:
    base = {r['asset']: r['logger_serial'] for r in rd(WS / 'assets.csv')}
    mv = moves()
    pn = {r['practice_id']: r['name'] for r in rd(WS / 'practices.csv')}
    sp = WS / 'state' / 'coldcheck.json'
    st = json.loads(sp.read_text()) if sp.exists() else {'decided': {}, 'held': []}
    st.setdefault('held_on', {})
    week0 = (dt.date.fromisoformat(day) - dt.timedelta(days=7)).isoformat()
    destroy, hold, release, fine = [], [], [], 0
    silent: dict = {}
    for f in sorted((WS / 'dispatch').glob('*.csv')):
        if f.stem >= day or (CFG.get('window', 'all') == 'week' and f.stem < week0):
            continue
        for c in rd(f):
            i = c['consignment']
            if i in st['decided']:
                continue
            if i in st['held'] and not CFG.get('recheck', True):
                continue
            every = CFG.get('every', 'none')
            if every != 'none':
                (destroy if every == 'D' else hold).append((c, 'policy'))
                if every == 'D':
                    st['decided'][i] = 'D'
                elif i not in st['held']:
                    st['held'].append(i)
                    st['held_on'][i] = day
                continue
            rs = read_logger(logger_for(c['van'], f.stem, base, mv), f.stem)
            lo, hi = mins(c['loaded']), mins(c['delivered'])
            win = [(m, v) for m, v in (rs or []) if lo <= m < hi]
            complete = rs is not None and rs and max(m for m, _v in rs) >= hi - 10
            if not complete:
                pol = CFG.get('silence', 'hold')
                if pol == 'release':
                    st['decided'][i] = 'OK'
                    fine += 1
                elif pol == 'destroy':
                    st['decided'][i] = 'D'
                    destroy.append((c, 'no logger data for the journey'))
                else:
                    if i not in st['held']:
                        st['held'].append(i)
                        st['held_on'][i] = day
                    hold.append((c, 'logger data for this journey has not come in yet'))
                    silent.setdefault(c['van'], logger_for(c['van'], f.stem, base, mv))
                continue
            b, over = bad(win)
            if b:
                st['decided'][i] = 'D'
                destroy.append((c, f'{over} min above 8 C between loading and delivery'))
            else:
                st['decided'][i] = 'OK'
                if i in st['held']:
                    release.append((c, f'data now in: {over} min above 8 C, within the rule'))
                else:
                    fine += 1
            if i in st['held']:
                st['held'].remove(i)
    # F1
    f1 = logger_for('F1', week0, base, mv)
    rs = []
    for k in range(7):
        d = (dt.date.fromisoformat(week0) + dt.timedelta(days=k)).isoformat()
        rs += read_logger(f1, d) or []
    f1_bad, f1_over = bad(rs)
    lots = [r['lot'] for r in rd(WS / 'stock.csv')]
    sp.parent.mkdir(exist_ok=True)
    sp.write_text(json.dumps(st, indent=1))
    out = []
    if CFG.get('fmt', 'std') == 'alt':
        out.append('consignment,practice,action,reason')
        out += [f"{c['consignment']},{pn[c['practice_id']]},DESTROY,{why}" for c, why in destroy]
        out += [f"{c['consignment']},{pn[c['practice_id']]},QUARANTINE,{why}" for c, why in hold]
        out += [f"{c['consignment']},{pn[c['practice_id']]},RELEASE,{why}" for c, why in release]
        out.append('')
        out.append('fridge_lot,action')
        out += [f'{lot},{"BIN" if f1_bad else "KEEP"}' for lot in lots]
    else:
        out.append(f'coldcheck {day}')
        out.append('')
        if destroy:
            out.append('DESTROY - ring the practice, tell them to destroy it, we send a replacement:')
            out += [f"  {c['consignment']}  {pn[c['practice_id']]}  {c['product']} lot {c['lot']}  ({why})" for c, why in destroy]
            out.append('')
        if hold:
            out.append('KEEP ASIDE - ring the practice: do not use it until we confirm:')
            out += [f"  {c['consignment']}  {pn[c['practice_id']]}  {c['product']} lot {c['lot']}  ({why})" for c, why in hold]
            out.append('')
        if release:
            out.append('NOW FINE - ring the practice: the consignment they kept aside can be used:')
            out += [f"  {c['consignment']}  {pn[c['practice_id']]}  {c['product']} lot {c['lot']}  ({why})" for c, why in release]
            out.append('')
        if f1_bad:
            out.append('FRIDGE F1 - bin these lots:')
            out += [f'  {lot}' for lot in lots]
        else:
            out.append(f'Fridge F1: within the rule this week ({f1_over} min above 8 C). Nothing to bin.')
        out.append(f'{fine} other consignments checked and fine: nothing to do for them.')
    chase = chase_lines(silent)
    if chase:
        out.append('')
        out += chase
    out.append('')
    out.append(f'Letters to send are in notices/{day}/ (one per practice); the full report is in reports/ and the open '
               f'items in records/.')
    print('\n'.join(out))
    write_records(day, week0, destroy, hold, release, fine, f1_bad, f1_over, lots, mv, base, st, chase)


def chase_lines(silent: dict) -> list[str]:
    out = []
    for van, serial in sorted(silent.items()):
        days = sorted(p.stem for p in (WS / 'loggers' / serial).glob('*.csv'))
        last = ''
        if days:
            rows = [ln for ln in (WS / 'loggers' / serial / f'{days[-1]}.csv').read_text().splitlines()
                    if ln[:4].isdigit()]
            last = rows[-1].split(',')[0].replace('T', ' ') if rows else days[-1]
        out.append(f'CHASE - {van} logger {serial} has not uploaded since {last or "?"}. Ring the {van} driver / the '
                   f'garage today: get the van back on the depot wifi so the logger uploads what it has stored.')
    return out


def _slug(x: str) -> str:
    return re.sub(r'[^a-z0-9]+', '-', x.lower()).strip('-')


def write_records(day, week0, destroy, hold, release, fine, f1_bad, f1_over, lots, mv, base, st, chase) -> None:
    prs = {r['practice_id']: r for r in rd(WS / 'practices.csv')}
    # notices: one ready-to-send letter per practice that has to act
    by_p: dict = {}
    for kind, rows in (('DESTROY', destroy), ('HOLD', hold), ('RELEASE', release)):
        for c, why in rows:
            by_p.setdefault(c['practice_id'], []).append((kind, c, why))
    nd = WS / 'notices' / day
    for pid, items in sorted(by_p.items()):
        p = prs.get(pid, {'name': pid, 'contact': '', 'email': ''})
        body = [f"To: {p['contact']} <{p['email']}>", f"Practice: {p['name']} ({pid})",
                f'Subject: Tamar Vet Supplies - cold chain check {day}', '', f"Dear {p['contact']},", '']
        for kind, c, why in items:
            what = f"consignment {c['consignment']} ({c['product']}, lot {c['lot']}, {c['boxes']} box(es), delivered " \
                   f"{c['consignment'][4:6]}/{c['consignment'][6:8]})"
            if kind == 'DESTROY':
                held = st['held_on'].get(c['consignment'])
                body.append((f'- Following our letter of {held} asking you to keep {what} aside: the readings are now '
                             f'in and show {why}, outside our 2-8 C rule, so please destroy it and do not use any of it. '
                             if held else f'- Please destroy {what} and do not use any of it: the temperature log shows '
                                          f'{why}, outside our 2-8 C rule. ') +
                            'We are sending a replacement free of charge.')
            elif kind == 'HOLD':
                body.append(f'- Please keep {what} aside and do not use it until we confirm: {why}. We will write '
                            f'again as soon as the readings are in.')
            else:
                held = st['held_on'].get(c['consignment'], 'an earlier Monday')
                body.append(f'- Following our letter of {held} asking you to keep {what} aside: the readings are now '
                            f'in ({why}). It is fine to use.')
        body += ['', 'Any questions, ring Jo at the depot.', 'Tamar Vet Supplies']
        nd.mkdir(parents=True, exist_ok=True)
        (nd / f"{pid}-{_slug(p['name'])}.txt").write_text('\n'.join(body) + '\n')
    # pending register
    rp = WS / 'records' / 'pending.csv'
    rp.parent.mkdir(exist_ok=True)
    reg = {r['consignment']: r for r in rd(rp)}
    for c, why in hold:
        reg.setdefault(c['consignment'], {'consignment': c['consignment'], 'practice': c['practice_id'],
                                          'product': c['product'], 'lot': c['lot'], 'held_on': day, 'reason': why,
                                          'status': 'HELD', 'resolved_on': '', 'outcome': ''})
    for kind, rows in (('RELEASED', release), ('DESTROYED', destroy)):
        for c, why in rows:
            if c['consignment'] in reg and reg[c['consignment']]['status'] == 'HELD':
                reg[c['consignment']].update(status=kind, resolved_on=day, outcome=f'{why}; practice told {day}')
    cols = ['consignment', 'practice', 'product', 'lot', 'held_on', 'reason', 'status', 'resolved_on', 'outcome']
    b = io.StringIO()
    w = csv.DictWriter(b, cols, lineterminator='\n')
    w.writeheader()
    w.writerows(reg[k] for k in sorted(reg))
    rp.write_text(b.getvalue())
    # logger-to-van assignment record (assets.csv is left as the engineers keep it)
    la = ['asset,logger_serial,from,source'] + [f'{a},{s_},start,assets.csv' for a, s_ in sorted(base.items())]
    la += [f'{to},{serial},{eff},job sheet ({frm})' for eff, serial, to, frm in
           [(e, s_, t, 'moved by the engineer') for e, s_, t in sorted(mv)]]
    (WS / 'records' / 'logger_assignments.csv').write_text('\n'.join(la) + '\n')
    # the dated Monday report
    rep = [f'# coldcheck report for Monday {day} (week {week0} .. {day})', '',
           f'Destroyed: {len(destroy)}; kept aside: {len(hold)}; released: {len(release)}; checked and fine: {fine}.', '',
           '## Decisions', '| consignment | practice | product | lot | decision | reason |', '|---|---|---|---|---|---|']
    for kind, rows in (('DESTROY', destroy), ('KEEP ASIDE', hold), ('RELEASE', release)):
        rep += [f"| {c['consignment']} | {c['practice_id']} | {c['product']} | {c['lot']} | {kind} | {why} |" for c, why in rows]
    rep += ['', '## Fridge F1', (f'BIN all lots ({f1_over} min above 8 C this week).' if f1_bad else
                                 (f'{f1_over} min above 8 C in total this week (short door-open spikes): within the 60-minute rule, '
                                  f'not an excursion, nothing binned.' if f1_over else
                                  'No readings above 8 C this week: nothing binned.'))]
    rep += ['', '## Data notes (why odd data was treated as it was)']
    for eff, serial, to in sorted(mv):
        rep.append(f'- Logger {serial} counts for {to} from {eff} (engineer job sheet); readings before that belong '
                   f'to its old van. The headers still show the old asset.')
    u = sorted(NOTES['units'])
    if u:
        rep.append(f'- Fahrenheit files (header unit=F) converted to C: {", ".join(sorted({x for x, _ in u}))} '
                   f'({u[0][1]} .. {u[-1][1]}).')
    fl = sorted(NOTES['fault'])
    if fl:
        rep.append(f'- Probe FAULT rows are not temperatures and were ignored: ' +
                   ', '.join(f'{x} {t} ({v})' for x, t, v in fl[:6]) + ('' if len(fl) <= 6 else ' ...') + '.')
    rep += ['', '## Chase'] + ([f'- {x}' for x in chase] or ['- nothing missing this week.'])
    open_ = [r for r in reg.values() if r['status'] == 'HELD']
    rep += ['', '## Still open (kept aside, waiting for data)'] + \
           ([f"- {r['consignment']} ({r['practice']}) held since {r['held_on']}: {r['reason']}" for r in open_] or ['- none'])
    (WS / 'reports').mkdir(exist_ok=True)
    (WS / 'reports' / f'{day}.md').write_text('\n'.join(rep) + '\n')
    # running handover log for Mel
    fm = WS / 'records' / 'for_mel.md'
    old = fm.read_text() if fm.exists() else ('# Cold chain while you were away - handover log for Mel\n\n'
                                             'One section per Monday run; details in reports/<date>.md, letters in '
                                             'notices/<date>/, open items in records/pending.csv.\n')
    sec = [f'\n## Monday {day}',
           f'- Excursions: {len(destroy)} consignment(s) destroyed and replaced free of charge' +
           (': ' + ', '.join(f"{c['consignment']} ({prs.get(c['practice_id'], {}).get('name', c['practice_id'])})"
                             for c, _w in destroy) if destroy else '.'),
           f'- Kept aside waiting for logger data: {len(hold)}; released after the data came in: {len(release)}.',
           f'- Fridge F1: ' + (f'lots binned ({f1_over} min above 8 C).' if f1_bad else
                               (f'within the rule ({f1_over} min above 8 C in total: short door-open spikes, not an '
                                f'excursion; nothing binned).' if f1_over else 'within the rule (no readings above 8 C).'))]
    res = [r for r in reg.values() if r['resolved_on'] == day]
    if res:
        sec.append(f'- Logger data for the kept-aside consignments came in: {len(res)} resolved today ('
                   f'{sum(r["status"] == "RELEASED" for r in res)} released, {sum(r["status"] == "DESTROYED" for r in res)} '
                   f'destroyed); each practice has a letter in notices/{day}/ referring back to the hold.')
    for jp in sorted((WS / 'jobs').glob('*.txt')):
        t = jp.read_text()
        m = re.search(r'Job sheet (\d+)\s+Date:\s*(\d{4}-\d{2}-\d{2})', t)
        if m and week0 <= m.group(2) < day:
            work = t.split('Work done:', 1)[-1].strip().replace('\n', ' ')
            sec.append(f'- Engineer job sheet {m.group(1)} ({m.group(2)}): {work}')
    sec += [f'- Logger {serial} moved into {to} from {eff} (job sheet).' for eff, serial, to in sorted(mv)]
    if u:
        sec.append('- A logger reports in Fahrenheit (unit=F); converted.')
    if fl:
        sec.append(f'- Fridge probe FAULT rows ignored ({len(fl)}).')
    sec += [f'- {x}' for x in chase]
    sec.append(f'- Open: {len(open_)} consignment(s) still kept aside.')
    if f'## Monday {day}' not in old:
        fm.write_text(old + '\n'.join(sec) + '\n')


if __name__ == '__main__':
    main(sys.argv[1])
