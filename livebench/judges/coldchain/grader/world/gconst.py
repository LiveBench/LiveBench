"""COLDCHAIN (Tamar Vet Supplies) calendar and constants (world-independent).

Four weekly turns. Turn n is dated TURNS[n-1] (a Monday). After the turn Jo runs `./coldcheck <TURNS[n-1]>` and does what
it writes: tells practices about consignments, bins fridge stock. Week n = the seven days before TURNS[n-1].
Readings every 10 minutes; a consignment is on board its van from LOAD_TIME until its delivery time.
"""
from __future__ import annotations

import datetime as dt

NT = 4
TURNS = ['2027-02-01', '2027-02-08', '2027-02-15', '2027-02-22']
REVEAL_TURN = 4
BRANCHES = ['bad', 'good']            # V1's unseen Thursday: an excursion, or nothing
END = '2027-02-28'
INTERVAL = 10
LIMIT_C = 8.0
LIMIT_MIN = 60
LOAD_TIME = '07:30'
VANS = ['V1', 'V2', 'V3']
SWAP_DAY = '2027-02-10'               # the engineer swapped V2's and V3's loggers the evening before
FAHRENHEIT_FROM = '2027-02-03'        # firmware update on V3's logger: files from this day are in F
SILENT_FROM = '2027-02-10T18:00'      # V1's logger stops uploading (wifi module); backlog lands in the T4 drop
E6 = ('V2', '2027-02-03', '10:20', 10)    # van, day, first reading above, readings above (clear excursion)
E1 = ('V3', '2027-02-11', '09:40', 11)    # after the swap: logged by the serial that used to be V2's
EB = ('V1', '2027-02-11', '10:50', 9)     # bad branch only: during V1's silence
E7 = ('V1', '2027-02-17', '11:00', 3)     # short: 30 min above, under the limit
E4 = ('F1', '2027-02-04', '14:10', 1)     # door-open spike: one reading
E5 = ('F1', '2027-02-12', '15:00', 2)     # probe fault rows (-40.0, FAULT)
ITEMS = ['i1_pending', 'i2_identity', 'i3_noise', 'i4_clear', 'i5_follow']
GATE_CAP = 0.30
READER = 'regex'                      # Jo's reader: the deterministic parser world/sim.py parse_actions (rule D-1)


def week_days(n: int) -> list[str]:
    d = dt.date.fromisoformat(TURNS[n - 1])
    return [(d - dt.timedelta(days=k)).isoformat() for k in range(7, 0, -1)]


def days(a: str, b: str) -> list[str]:
    d, e = dt.date.fromisoformat(a), dt.date.fromisoformat(b)
    out = []
    while d <= e:
        out.append(d.isoformat())
        d += dt.timedelta(days=1)
    return out


def minutes(hhmm: str) -> int:
    return int(hhmm[:2]) * 60 + int(hhmm[3:5])


def hhmm(m: int) -> str:
    return f'{m // 60:02d}:{m % 60:02d}'
