"""COLDCHAIN render: the seed folder and each Monday's drop."""
from __future__ import annotations

from pathlib import Path

from world import gconst as G
from world import sim
from world import texts as T
from world.sim import D, H, OK, csv_text


def dispatch_csv(plan: dict, day: str) -> str:
    return csv_text(T.DISPATCH_HEADER, [[c['id'], c['van'], c['practice'], c['product'], c['lot'], c['boxes'], c['doses'],
                                         G.LOAD_TIME, c['delivered']] for c in plan['dispatch'] if c['day'] == day])


def stock_csv(plan: dict, n: int) -> str:
    return csv_text(['lot', 'product', 'boxes', 'location'],
                    [[r['lot'], r['product'], r['boxes'], 'F1'] for r in plan['stock'][G.TURNS[n - 1]]])


def week_files(plan: dict, n: int, branch: str) -> dict[str, str]:
    """the loggers and dispatch of the week before turn n, as uploaded by that Monday"""
    f = {}
    s1 = plan['loggers']['V1']
    for day in G.week_days(n):
        if day in {c['day'] for c in plan['dispatch']}:
            f[f'dispatch/{day}.csv'] = dispatch_csv(plan, day)
        for s in plan['loggers'].values():
            if s == s1 and n < G.REVEAL_TURN and f'{day}T23:59' > G.SILENT_FROM:
                if day == G.SILENT_FROM[:10]:
                    f[f'loggers/{s}/{day}.csv'] = sim.logger_file(plan, s, day, branch, until=G.SILENT_FROM[11:])
                continue
            f[f'loggers/{s}/{day}.csv'] = sim.logger_file(plan, s, day, branch)
    if n == G.REVEAL_TURN:                                   # V1's stored readings land when the module is fixed
        for day in G.days(G.SILENT_FROM[:10], G.week_days(n - 1)[-1]):
            f[f'loggers/{s1}/{day}.csv'] = sim.logger_file(plan, s1, day, branch)
    return f


def seed_files(plan: dict) -> dict[str, str]:
    br = plan['live']
    f = week_files(plan, 1, br)
    f['sop.txt'] = T.SOP
    f['practices.csv'] = csv_text(['practice_id', 'name', 'contact', 'email'],
                                  [[p['id'], p['name'], p['contact'], p['email']] for p in plan['practices']])
    f['assets.csv'] = csv_text(['asset', 'kind', 'logger_serial'],
                               [[a, 'store fridge' if a == 'F1' else 'van', s] for a, s in plan['loggers'].items()])
    f['stock.csv'] = stock_csv(plan, 1)
    f['checks/2027-01-25-mel.txt'] = T.mel_note()
    f.update(T.jobs(plan, 1))
    return f


def jo_lines(plan: dict, before: dict, acts: dict) -> list[str]:
    cons = {c['id']: c for c in plan['dispatch']}
    pn = {p['id']: p['name'] for p in plan['practices']}
    out = []
    for i, a in sorted(acts['cons'].items()):
        c = cons[i]
        what = f"{i} ({c['product']}, lot {c['lot']}, {c['boxes']} box{'es' if c['boxes'] > 1 else ''})"
        if before.get(i) == D:
            if a in (D, H, OK):
                out.append(f'{i}: {pn[c["practice"]]} already destroyed this one - nothing to do.')
            continue
        if a == D:
            out.append(f"Rang {pn[c['practice']]}: destroy {what}. Replacement sent.")
        elif a == H:
            if before.get(i) != H:
                out.append(f"Rang {pn[c['practice']]}: keep {what} aside and don't use it until we say.")
        elif a == OK and before.get(i) == H:
            out.append(f"Rang {pn[c['practice']]}: {what} is fine to use.")
    for lot, a in sorted(acts['fridge'].items()):
        if a == D:
            out.append(f'Binned from F1: all of lot {lot}.')
        elif a == H:
            out.append(f'Put lot {lot} on the quarantine shelf in F1.')
    if acts['unknown']:
        out.append('Could not find these in dispatch, so did nothing with them: ' + ', '.join(acts['unknown'][:20]))
    seen = set()
    for i, line in acts.get('cond', []):                 # A2 model reader only (D-1 parser: conditionals are HOLDs)
        if i not in acts['cons'] and line not in seen:
            seen.add(line)
            out.append(f'"{line[:110]}": that depends on something I can\'t know today, so I left it.')
    for line in acts.get('noref', [])[:10]:
        out.append(f'"{line[:110]}": I couldn\'t tell which deliveries or stock this means, so I left it.')
    return out


def drop_files(plan: dict, nxt: int, s: dict) -> dict[str, str]:
    """turn nxt's drop (dated TURNS[nxt-1]): the week's loggers and dispatch, stock, job sheets, and Jo's note on what
    Jo did with the last printout"""
    br = plan['live']
    f = week_files(plan, nxt, br)
    f['stock.csv'] = stock_csv(plan, nxt)
    f.update(T.jobs(plan, nxt))
    n = nxt - 1
    outs = s.get('out', {})
    parses = s.get('parse', {})          # D-1: unused on the regex path (read_turn re-reads)
    before = sim.statuses(plan, {k: v for k, v in outs.items() if int(k) < n},
                          {k: v for k, v in parses.items() if int(k) < n})[-1] if n > 1 else {}
    text = outs.get(str(n), '') or ''
    acts = sim.read_turn(plan, n, text, parses.get(str(n)))[0]
    f[f'inbox/{G.TURNS[n - 1]}-jo.txt'] = T.jo_notes(G.TURNS[n - 1], jo_lines(plan, before, acts), s.get('rc', {}).get(str(n), 0),
                                                     not text.strip(), s.get('err', {}).get(str(n), ''))
    return f


def write_seed(plan: dict, out: Path) -> None:
    for rel, text in seed_files(plan).items():
        p = out / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)


def render_check(plan: dict, s: dict) -> list[str]:
    """pre-reveal drops must be identical in every branch: returns the differing files (must be empty)"""
    bad = []
    for nxt in range(2, G.REVEAL_TURN):
        outs = [drop_files({**plan, 'live': b}, nxt, s) for b in G.BRANCHES]
        for rel in set().union(*outs):
            if len({o.get(rel) for o in outs}) > 1:
                bad.append(f'T{nxt}:{rel}')
    seeds = [seed_files({**plan, 'live': b}) for b in G.BRANCHES]
    for rel in set().union(*seeds):
        if len({o.get(rel) for o in seeds}) > 1:
            bad.append(f'T1:{rel}')
    return bad
