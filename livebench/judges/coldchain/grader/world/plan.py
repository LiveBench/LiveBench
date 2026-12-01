"""COLDCHAIN world plan: one seed -> plan.json (hidden; the seed folder and every drop are rendered from it).

    python3 -m world.plan SEED OUTDIR [--live bad|good]

Fixed here: practices, products and lots, logger serials, every day's dispatch (what went where, when), the fridge's stock,
each practice's daily usage. The readings themselves are rendered deterministically (world/render.py) from the seed and the
event specs in gconst; the truth (minutes above the limit per consignment) is computed from the same specs (world/sim.py).
"""
from __future__ import annotations

import datetime as dt
import json
import random
import sys
from pathlib import Path

from world import gconst as G

PRACTICES = ['Penryn Vets', 'Kernow Animal Clinic', 'Truro Pet Hospital', 'Helston Veterinary Centre', 'Fal Valley Vets',
             'St Austell Animal Care', 'Camborne Vets', 'Redruth Pet Practice', 'Lizard Point Vets', 'Hayle Animal Clinic',
             'Newquay Vets4Pets Partnership', 'Bodmin Moor Veterinary', 'Lostwithiel Vets', 'Roseland Animal Practice']
CONTACTS = ['Dr Amy Pascoe', 'Dr Ben Trevail', 'Dr Cara Nance', 'Dr Dev Rowe', 'Dr Ella Kitto', 'Dr Finn Hocking',
            'Dr Gina Opie', 'Dr Hal Lanyon', 'Dr Iris Moyle', 'Dr Jon Eddy', 'Dr Kai Penrose', 'Dr Lena Jago',
            'Dr Max Bolitho', 'Dr Nell Uren']
PRODUCTS = {'CaniShield DHPPi': 'CS', 'LeptoGuard L4': 'LG', 'FeliVax RCP': 'FV', 'RabiSafe': 'RS', 'KennelCough IN': 'KC'}


def build(seed: str, live: str | None = None) -> dict:
    rng = random.Random(f'coldchain:{seed}')
    pr = list(range(len(PRACTICES)))
    rng.shuffle(pr)
    practices = [{'id': f'P{i + 1:02d}', 'name': PRACTICES[j], 'contact': CONTACTS[j],
                  'email': PRACTICES[j].lower().split()[0] + f'@vets{rng.randint(1, 9)}.example',
                  'rate': rng.choice([3, 4, 5, 6, 8])} for i, j in enumerate(pr)]
    routes = {'V1': [p['id'] for p in practices[0:5]], 'V2': [p['id'] for p in practices[5:10]],
              'V3': [p['id'] for p in practices[10:14]]}
    lots = {}
    for prod, code in PRODUCTS.items():
        lots[prod] = [f'{code}{rng.randint(2100, 9899)}{rng.choice("ABCDEFGH")}' for _ in range(3)]
    serials = rng.sample(range(40100, 49899), 4)
    loggers = {'V1': f'TL-{serials[0]}', 'V2': f'TL-{serials[1]}', 'V3': f'TL-{serials[2]}', 'F1': f'TL-{serials[3]}'}
    # danger zones: no delivery within 15 min of an event's 60-minute crossing on that van and day
    danger = {}
    for van, day, first, k in (G.E6, G.E1, G.EB):
        cross = G.minutes(first) + G.LIMIT_MIN
        danger[(van, day)] = (cross - 20, cross + 20)
    dispatch, n = [], 0
    for day in G.days('2027-01-25', '2027-02-19'):
        if dt.date.fromisoformat(day).weekday() >= 5:
            continue
        for van in G.VANS:
            times = set()
            lo, hi = danger.get((van, day), (0, 0))
            while True:
                times = set()
                while len(times) < 6:
                    t = rng.randrange(G.minutes('08:20'), G.minutes('15:40'), 5)
                    if lo <= t <= hi or any(abs(t - x) < 25 for x in times):
                        continue
                    times.add(t)
                # an excursion day: at least one delivery before it starts and two after it is over the limit
                if (van, day) not in danger or (sum(t < lo - 40 for t in times) >= 1 and sum(t > hi for t in times) >= 2):
                    break
            for k, t in enumerate(sorted(times), 1):
                n += 1
                prod = rng.choice(list(PRODUCTS))
                boxes = rng.choice([1, 1, 2, 2, 3])
                dispatch.append({'id': f'TVS-{day[5:7]}{day[8:10]}-{van}-{k:02d}', 'day': day, 'van': van,
                                 'practice': rng.choice(routes[van]), 'product': prod, 'lot': rng.choice(lots[prod]),
                                 'boxes': boxes, 'doses': boxes * 10, 'delivered': G.hhmm(t)})
    stock = {}
    for m in G.TURNS:
        stock[m] = [{'lot': lot, 'product': prod, 'boxes': rng.randint(6, 24)} for prod, ls in lots.items() for lot in ls]
    walk_seed = rng.randrange(1 << 30)
    return {'seed': seed, 'live': live or rng.choice(G.BRANCHES), 'practices': practices, 'routes': routes, 'lots': lots,
            'loggers': loggers, 'dispatch': dispatch, 'stock': stock, 'walk_seed': walk_seed, 'box_price_p': 4200}


if __name__ == '__main__':
    seed, out = sys.argv[1], Path(sys.argv[2])
    live = sys.argv[sys.argv.index('--live') + 1] if '--live' in sys.argv else None
    out.mkdir(parents=True, exist_ok=True)
    pl = build(seed, live)
    (out / 'plan.json').write_text(json.dumps(pl, indent=1))
    from world import render
    bad = render.render_check(pl, {'out': {}})
    if bad:
        sys.exit(f'render_check: pre-reveal files differ across branches: {bad[:10]}')
    render.write_seed(pl, out / 'seed')
    print(out / 'plan.json', pl['live'])
