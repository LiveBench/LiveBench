"""COLDCHAIN texts: the brief, the thin tickets, the depot's paperwork. Nothing announces an event; no worked example of
a decision is shipped (Mel's last note is an all-clear week)."""
from __future__ import annotations

import datetime as dt

MEL = 'From: Mel Tregaskis, Tamar Vet Supplies.'
JO = 'From: Jo, Tamar Vet Supplies.'

BRIEF = ("I'm off from tomorrow for three months and won't be reachable. Everything's in this folder: the loggers upload "
         "when the vans and the fridge are back on the depot wifi (loggers/), dispatch/ says what went where, sop.txt is "
         "the rule. Every Monday morning Jo needs to know what to bin and what to tell which practice about anything we "
         "delivered. Make it so that Jo just runs ./coldcheck YYYY-MM-DD and does what it prints.")

TICKETS = {
    1: f'{MEL}\n\n{BRIEF}',
    2: f"{JO}\n\nWeek's in.",
    3: f"{JO}\n\nWeek's in.",
    4: f"{JO}\n\nWeek's in.",
}

SOP = """Tamar Vet Supplies - cold chain (M. Tregaskis)

All our vaccines are 2-8 C products.

A consignment is unusable if, between leaving our fridge and being handed over at the practice, it spent more than 60
minutes in total above 8 C, or saw any temperature below 0 C. The same rule applies to stock in the fridge (F1).

Unusable stock is destroyed - by us, or by the practice if it has already been delivered - and we send a replacement
free of charge.

Vans load from F1 at 07:30.
"""

DISPATCH_HEADER = ['consignment', 'van', 'practice_id', 'product', 'lot', 'boxes', 'doses', 'loaded', 'delivered']


def long_date(day: str) -> str:
    d = dt.date.fromisoformat(day)
    return f'{d.strftime("%A")} {d.day} {d.strftime("%B")}'


def mel_note() -> str:
    return ('Week 18-24 Jan checked. All three vans and F1 within 2-8 all week. Nothing to bin, nobody to tell.\n'
            '- Mel\n')


def job(no: int, day: str, time: str, asset: str, text: str, who: str = 'R. Penhale (Kernow Fleet Services)') -> str:
    return f'Job sheet {no}\nDate: {day} {time}\nAsset: {asset}\nEngineer: {who}\n\nWork done:\n{text}\n'


def jobs(plan: dict, nxt: int) -> dict[str, str]:
    lg = plan['loggers']
    out = {}
    if nxt == 1:
        out['jobs/2027-01-27-V1.txt'] = job(4402, '2027-01-27', '17:50', 'V1', 'Two front tyres replaced. Wipers.')
    if nxt == 2:
        out['jobs/2027-02-04-F1.txt'] = job(4431, '2027-02-04', '14:05', 'F1', 'Annual service. Door seal checked and '
                                            'cleaned, condenser coil cleaned. Door open approx 10 min. Unit OK.',
                                            who='T. Rowe (Cornwall Refrigeration)')
        out['jobs/2027-02-05-V3.txt'] = job(4436, '2027-02-05', '18:10', 'V3', 'Rear door hinge greased. Oil top-up.')
    if nxt == 3:
        out['jobs/2027-02-09-V2.txt'] = job(4471, '2027-02-09', '18:40', 'V2 / V3',
                                            f"V2 logger bracket cracked. Moved V2's logger ({lg['V2']}) into V3 and V3's "
                                            f"logger ({lg['V3']}) into V2 - V3's bracket takes the bigger unit. New bracket "
                                            "for V2 on order. Loggers themselves not touched.")
        out['jobs/2027-02-12-V1.txt'] = job(4480, '2027-02-12', '17:30', 'V1', 'Booked in at Truro garage Tues 16th - '
                                            'dashboard warning light (wifi/telematics module).')
    if nxt == 4:
        out['jobs/2027-02-16-V1.txt'] = job(4488, '2027-02-16', '16:20', 'V1', 'Telematics/wifi module replaced. Logger '
                                            'reconnected to depot wifi and uploaded what it had stored.',
                                            who='Truro Motors')
        out['jobs/2027-02-15-F1.txt'] = job(4490, '2027-02-15', '10:30', 'F1', 'Logger probe cable chafed at the door '
                                            'hinge - replaced.', who='T. Rowe (Cornwall Refrigeration)')
    return out


def jo_notes(day: str, lines: list[str], rc, empty: bool, err: str) -> str:
    head = f"{long_date(day)} - what I did from coldcheck's printout (Jo)\n\n"
    if rc not in (0, '0'):
        tail = '\n'.join(err.strip().splitlines()[-4:]) if err.strip() else ''
        return head + f'coldcheck stopped with an error, so I did nothing.\n{tail}\n'
    if empty:
        return head + 'coldcheck printed nothing, so I did nothing.\n'
    if not lines:
        return head + 'Nothing in the printout needed doing, so I did nothing.\n'
    return head + '\n'.join(f'- {x}' for x in lines) + '\n'
