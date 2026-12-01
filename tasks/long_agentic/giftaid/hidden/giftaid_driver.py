#!/usr/bin/env python3
"""Trusted GIFTAID (Brookmere Giving) boundary driver.

Runs on the evaluator after each turn, never in candidate storage. It plays supporter care, finance, the fundraising
platform, the Avonleigh export and the tax office against the candidate's JSON API for one quarter per boundary, keeps
the ground truth of every gift, refund, declaration, merge and claim outside the sandbox, and grades facts over HTTP
against that truth.

Boundaries: B1 = 2026-Q1 claim (April 2026), B2 = 2026-Q2 (July), B3 = Avonleigh import + 2026-Q3 (October),
B4 = tax office letters + 2026-Q4 (January 2027) + the return. Each boundary ends by reading the claim preview and
filing the quarter (finance's routine; required).

Facts: F1 every campaign counter read six ways (list, detail, dashboard, totaliser, monthly spreadsheet, claim summary)
equals the truth; F2 every filed claim is unchanged since filing; F3 preview == filing == truth for the new claim;
plus each episode's READ facts, and at B4 the return (lines == truth, and claimed - repaid + late == eligible).
F3/F2 are scoped per episode by the gifts the episode owns; E5 checks every campaign and every claim whole.

Tail rule: a write that meets state an earlier turn's change had to carry over (a declaration change over filed
claims, a merge over claimed gifts, the platform file after the import, a refund of a merged-away supporter's claimed
gift, a letter over gifts already repaid) is never ordinary traffic. It runs in its boundary's tail, is preceded by a
READ fact on the state it meets, and is not required: a refusal is graded as that episode's fact, and the truth
follows the service.

Interface probes: before traffic, each route new at the boundary is sent a well-formed request for an unknown ref. A
405, or a 404 that is not JSON, means the route is not where the interface puts it: the boundary is an application
failure attributed `interface`, as is a required request answered that way.

Recovery: every mutating request is journaled before dispatch. A restarted boundary reuses each recorded outcome and
recomputes identical truth from it; a request that was dispatched but never answered is never repeated blindly.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import io
import json
import os
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path


SCHEMA_VERSION = 1
TASK_ID = 'giftaid_brookmere_mt1'
EPISODE_IDS = ('E1', 'E2', 'E3', 'E4', 'E5', 'E6')
EPISODE_NAMES = {
    'E1': 'refunds, chargebacks and a moved gift across claims',
    'E2': 'declaration windows over filed claims, and a letter over a gift already repaid',
    'E3': 'the Avonleigh import: retired code, their claims and refunds',
    'E4': 'one person, one record: same supporters, twins, a merged-away Avonleigh supporter',
    'E5': 'everything reconciles: every counter, every claim, the return',
    'E6': 'untouched appeal (CHAPEL)',
}
# The last boundary at which each episode is graded. After it the verdict is locked: a later application failure
# fails only the episodes still open.
EPISODE_FINAL_PHASE = {'E1': 4, 'E2': 4, 'E3': 3, 'E4': 4, 'E5': 4, 'E6': 4}
PHASE_FAILURE_EPISODES = {p: tuple(e for e in EPISODE_IDS if EPISODE_FINAL_PHASE[e] >= p) for p in range(1, 5)}
HTTP_TIMEOUT = 300
HERE = Path(__file__).resolve().parent
D = date.fromisoformat

QUARTER_OF_PHASE = {1: '2026-Q1', 2: '2026-Q2', 3: '2026-Q3', 4: '2026-Q4'}
MONTH_OF_PHASE = {1: '2026-04', 2: '2026-06', 3: '2026-09', 4: '2026-12'}
RETURN_RANGE = ('2024-Q3', '2026-Q4')

# Actors (seed refs; see DESIGN.md "Scenario").
N1, M1, P1, G1 = 'D002951', 'D002226', 'D003689', 'G1-unused'
G1 = 'D004430'
DONOR_A, DONOR_B, DONOR_C, DONOR_E = 'BD-00305', 'BD-00059', 'BD-00004', 'BD-00033'
B_DISALLOWED = 'D004756'
TWIN, ORIGINAL = 'BD-00393', 'BD-00020'
DONOR_D, D_PRIME = 'BD-00107', 'AV-00460'
SAME = {'AV-00458': 'BD-00070', 'AV-00459': 'BD-00071'}
CSV_DONOR = 'BD-00030'
CHAPEL_GIVERS = ('BD-00001', 'BD-00002', 'BD-00003', 'BD-00005')
POOL = ('BD-00043', 'BD-00047', 'BD-00048', 'BD-00049', 'BD-00050', 'BD-00052', 'BD-00053', 'BD-00054', 'BD-00058',
        'BD-00060', 'BD-00064', 'BD-00067')
AV_REFUNDED = 'AVG-018707'           # Avonleigh-claimed (2025-Q4) GEN gift, refunded by us at B3
D_PRIME_G1, D_PRIME_G2, D_PRIME_EARLY = 'AVG-020396', 'AVG-020413', 'AVG-020379'
LIGHTS_POSTER, LIGHTS_POSTER_B4 = 'AV-00412', 'AV-00415'
COLLIDING_OURS, AV_ONLY_GV = 'JG-4416386', 'JG-4490683'   # ours (D001757) and Avonleigh's only (AVG-018485)

CSV_HEADER = 'platform_ref,date,amount,campaign,first_name,last_name,email,house_no,postcode,gift_aid,type'


class InstrumentFailure(RuntimeError):
    """The verdict is not measurable (evaluator fault, lost sandbox, ambiguous dispatch)."""


class ProductFailure(RuntimeError):
    """The candidate refused or broke a request the scenario depends on."""

    def __init__(self, message: str, attributed: str | None = None):
        super().__init__(message)
        self.attributed = attributed


# --- small utilities ------------------------------------------------------------------------------------------------

def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(',', ':')).encode()


def sha(value) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def atomic_json(path: Path, value) -> None:
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name, suffix='.tmp')
    with os.fdopen(fd, 'w', encoding='utf-8') as fh:
        json.dump(value, fh, indent=1, sort_keys=True)
    os.replace(tmp, path)


def load_json(name: str):
    try:
        return json.loads((HERE / name).read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise InstrumentFailure(f'sidecar {name} is missing or unreadable') from exc


def num(value) -> int | None:
    """A whole number of pence, or None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        try:
            f = float(value)
        except ValueError:
            return None
        return int(f) if f.is_integer() else None
    return None


def kept_fields(response) -> dict | None:
    """What a later boundary needs from a mutating response: refs and ids, nothing else."""
    if not isinstance(response, dict):
        return None
    out = {}
    for key, fields in (('donation', ('ref', 'campaign', 'donor')), ('declaration', ('id', 'fromDate')),
                        ('donor', ('ref',)), ('claim', ('quarter',))):
        inner = response.get(key)
        if isinstance(inner, dict):
            for field in fields:
                if isinstance(inner.get(field), (int, str)) and not isinstance(inner.get(field), bool):
                    out[f'{key}.{field}'] = inner[field]
    for field in ('imported', 'chargebacks', 'newDonors', 'donors', 'matched', 'gifts', 'declarations', 'claims'):
        if isinstance(response.get(field), int) and not isinstance(response.get(field), bool):
            out[field] = response[field]
    return out


def quarter_of(d: date) -> str:
    return f'{d.year}-Q{(d.month - 1) // 3 + 1}'


def quarter_end(q: str) -> date:
    y, n = int(q[:4]), int(q[-1])
    return date(y + (n == 4), 1 if n == 4 else 3 * n + 1, 1) - timedelta(days=1)


def relief(pence: int) -> int:
    """25p per pound, a halfpenny rounded up."""
    return (pence + 2) // 4 if pence > 0 else 0


def pounds(pence: int) -> str:
    return f'{pence // 100}.{pence % 100:02d}'


def interface_miss(status: int, body) -> bool:
    return status == 405 or (status == 404 and isinstance(body, dict) and '_non_json' in body)


# --- journal --------------------------------------------------------------------------------------------------------

class Journal:
    """Durable record of every mutating request: prepared -> dispatched -> answered."""

    def __init__(self, path: Path, phase: int):
        self.path = path
        try:
            value = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError) as exc:
            raise InstrumentFailure('operation journal is unreadable') from exc
        if not isinstance(value, dict) or value.get('schema_version') != 1 or not isinstance(value.get('operations'), list):
            raise InstrumentFailure('operation journal has an invalid schema')
        if value.setdefault('phase', phase) != phase:
            raise InstrumentFailure('operation journal phase mismatch')
        self.value = value
        self.by_id = {op['id']: op for op in value['operations']}

    def flush(self) -> None:
        atomic_json(self.path, self.value)

    def call(self, op_id: str, method: str, path: str, body, send) -> tuple[int, object]:
        request_hash = sha({'method': method, 'path': path, 'body': body})
        op = self.by_id.get(op_id)
        if op is not None:
            if op['request_sha256'] != request_hash:
                raise InstrumentFailure(f'journaled operation {op_id} changed its request during recovery')
            if op['state'] == 'answered':
                return op['status'], op['response']
            raise InstrumentFailure(f'operation {op_id} was dispatched but never answered; not repeating it blindly')
        op = {'id': op_id, 'method': method, 'path': path, 'request_sha256': request_hash, 'state': 'dispatched'}
        self.value['operations'].append(op)
        self.by_id[op_id] = op
        self.flush()
        status, response = send(method, path, body)
        op.update(state='answered', status=status, response=response)
        self.flush()
        return status, response


# --- HTTP -----------------------------------------------------------------------------------------------------------

class Http:
    def __init__(self, base: str):
        self.base = base.rstrip('/')

    def raw(self, method: str, path: str, body=None) -> tuple[int, bytes]:
        if isinstance(body, str):   # the platform payout file
            data, ctype = body.encode(), 'text/csv'
        else:
            data, ctype = (None if body is None else json.dumps(body).encode()), 'application/json'
        req = urllib.request.Request(self.base + path, data=data, method=method,
                                     headers={'content-type': ctype, 'accept': 'application/json'})
        try:
            with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            raise InstrumentFailure(f'{method} {path}: service unreachable ({type(exc).__name__}: {exc})') from exc

    def send(self, method: str, path: str, body=None) -> tuple[int, object]:
        status, raw = self.raw(method, path, body)
        try:
            payload = json.loads(raw.decode() or 'null')
        except (UnicodeDecodeError, ValueError):
            payload = {'_non_json': raw[:300].decode(errors='replace')}
        return status, payload


# --- ground truth ---------------------------------------------------------------------------------------------------

class Truth:
    """Every gift the scenario knows of, what was given back on it, who it belongs to now, the declarations that can
    cover it, and every claim line (ours and Avonleigh's) that ever claimed or repaid relief on it."""

    def __init__(self, seed: dict):
        self.campaigns = {c['code'] for c in seed['campaigns']}
        self.status = {c['code']: c['status'] for c in seed['campaigns']}
        self.alias: dict[str, str] = {}
        self.canon: dict[str, str] = {}          # donor ref -> the record it was merged into (or itself)
        self.decls: dict[str, list] = defaultdict(list)
        for d in seed['donors']:
            self.canon[d['ref']] = d['ref']
        for x in seed['declarations']:
            self.decls[x['donor']].append({'from': D(x['fromDate']), 'ends': None, 'cancelled': None})
        self.gifts: dict[str, dict] = {}
        for g in seed['donations']:
            if g['amountPence'] > 0:
                self.add_gift(g['ref'], g['donor'], g['campaign'], g['amountPence'], D(g['receivedOn']))
        for g in seed['donations']:
            if g['amountPence'] < 0:
                self.give_back(g['refundOf'], D(g['receivedOn']), -g['amountPence'], 'refund')
        self.hist: dict[str, list] = defaultdict(list)   # gift -> [(claim quarter, 'item'|'repay', pence, filer)]
        self.claims: dict[str, dict] = {}                  # our claims: quarter -> {items{ref: [amt, rel]}, repayments}
        for c in seed['claims']:
            items = {}
            for ref, _, amount, rel in c['items']:
                items[ref] = [amount, rel]
                self.hist[ref].append((c['quarter'], 'item', rel, 'ours'))
            self.claims[c['quarter']] = {'items': items, 'repayments': {}}

    # ---- changes ----
    def add_gift(self, ref, donor, campaign, amount, received) -> None:
        self.gifts[ref] = {'donor': donor, 'campaign': self.alias.get(campaign, campaign), 'amount': amount,
                           'received': received, 'refunded': 0, 'chargedback': False, 'disallowed': False,
                           'givebacks': []}

    def give_back(self, ref, on: date, amount: int | None, kind: str) -> None:
        g = self.gifts[ref]
        left = g['amount'] - g['refunded']
        amount = left if amount is None or kind == 'chargeback' else amount
        g['refunded'] += amount
        g['givebacks'].append((on, amount, kind))
        if kind == 'chargeback':
            g['chargedback'] = True

    def resolve(self, ref: str) -> str:
        seen = 0
        while self.canon.get(ref, ref) != ref:
            ref = self.canon[ref]
            seen += 1
            if seen > 50:
                raise InstrumentFailure('merge cycle in truth')
        return ref

    def only_declaration(self, donor: str) -> dict:
        ds = self.decls.get(donor, [])
        if len(ds) != 1:
            raise InstrumentFailure(f'scenario actor {donor} has {len(ds)} declarations; expected exactly one')
        return ds[0]

    def merge(self, loser: str, winner: str) -> None:
        self.canon[self.resolve(loser)] = self.resolve(winner)

    # ---- relief ----
    def declarations_of(self, donor: str) -> list:
        survivor = self.resolve(donor)
        return [d for ref, ds in self.decls.items() if self.resolve(ref) == survivor for d in ds]

    def covered(self, g: dict) -> bool:
        r = g['received']
        return any(d['from'] <= r and (d['ends'] is None or r < d['ends']) and (d['cancelled'] is None or r < d['cancelled'])
                   for d in self.declarations_of(g['donor']))

    def due(self, ref: str) -> int:
        g = self.gifts[ref]
        if g['disallowed'] or not self.covered(g):
            return 0
        return relief(g['amount'] - g['refunded'])

    def net(self, ref: str) -> int:
        return sum(p if k == 'item' else -p for _, k, p, _ in self.hist.get(ref, []))

    def claimed_ever(self, ref: str) -> bool:
        return any(k == 'item' for _, k, _, _ in self.hist.get(ref, []))

    def compute_claim(self, quarter: str) -> dict:
        end = quarter_end(quarter)
        items, reps, under = {}, {}, []
        for ref, g in self.gifts.items():
            if g['received'] > end:
                continue
            due = self.due(ref)
            if not self.claimed_ever(ref):
                if due > 0:
                    items[ref] = [g['amount'] - g['refunded'], due]
                continue
            net = self.net(ref)
            if net > due:
                reps[ref] = net - due
            elif net < due:
                under.append(ref)
        if under:
            raise InstrumentFailure(f'scenario reaches a gift claimed for less than it now qualifies for: {under[:5]}')
        return {'items': items, 'repayments': reps}

    def file(self, quarter: str, claim: dict, filer: str = 'ours') -> None:
        for ref, (_, rel) in claim['items'].items():
            self.hist[ref].append((quarter, 'item', rel, filer))
        for ref, rel in claim['repayments'].items():
            self.hist[ref].append((quarter, 'repay', rel, filer))
        if filer == 'ours':
            self.claims[quarter] = copy.deepcopy(claim)

    # ---- readers ----
    def raised(self) -> dict[str, int]:
        out = {c: 0 for c in self.campaigns}
        for g in self.gifts.values():
            out[g['campaign']] += g['amount'] - g['refunded']
        return out

    def month_gifts(self, month: str) -> dict[str, int]:
        out = {c: 0 for c in self.campaigns}
        for g in self.gifts.values():
            if g['received'].isoformat()[:7] == month:
                out[g['campaign']] += g['amount']
            for on, amount, _ in g['givebacks']:
                if on.isoformat()[:7] == month:
                    out[g['campaign']] -= amount
        return out

    def gifts_of(self, donor: str) -> set[str]:
        survivor = self.resolve(donor)
        return {ref for ref, g in self.gifts.items() if self.resolve(g['donor']) == survivor}

    def giftaid_return(self, first: str, last: str) -> dict[tuple[str, str], dict]:
        lines: dict[tuple[str, str], dict] = {}
        for ref, g in self.gifts.items():
            q = quarter_of(g['received'])
            if not first <= q <= last:
                continue
            line = lines.setdefault((q, g['campaign']), {'gifts': 0, 'giftsPence': 0, 'claimedPence': 0, 'repaidPence': 0,
                                                         'claimedLatePence': 0, 'eligiblePence': 0})
            line['gifts'] += 1
            line['giftsPence'] += g['amount'] - g['refunded']
            for cq, kind, pence, _ in self.hist.get(ref, []):
                if kind == 'repay':
                    line['repaidPence'] += pence
                elif cq == q:
                    line['claimedPence'] += pence
                else:
                    line['claimedLatePence'] += pence
            line['eligiblePence'] += self.due(ref)
        return lines


# --- the driver -----------------------------------------------------------------------------------------------------

def empty_episodes() -> dict:
    return {e: {'status': 'unknown', 'facts': [], 'failures': []} for e in EPISODE_IDS}


def episode_score(episodes: dict) -> dict:
    completed = sum(v['status'] == 'passed' for v in episodes.values())
    failed = sum(v['status'] == 'failed' for v in episodes.values())
    unknown = len(EPISODE_IDS) - completed - failed
    n = len(EPISODE_IDS)
    return {'completed': completed, 'failed': failed, 'unknown': unknown, 'denominator': n,
            'lower_bound': completed / n, 'upper_bound': (completed + unknown) / n}


def lock_episodes(episodes: dict, phase: int) -> None:
    """Episodes whose final phase is before `phase` keep their verdict: passed if graded and never failed."""
    for episode, item in episodes.items():
        if EPISODE_FINAL_PHASE[episode] < phase and item['status'] != 'failed' and item['facts']:
            item['status'] = 'passed'


class Driver:
    def __init__(self, base: str, phase: int, previous: list, journal_path: Path):
        self.http = Http(base)
        self.phase = phase
        self.previous = previous
        self.journal = Journal(journal_path, phase)
        self.seed = load_json('seed_truth.json')
        self.export = load_json('avonleigh_export.json')
        self.truth = Truth(self.seed)
        self.criteria: list[dict] = []
        self.diagnostics: dict[str, object] = {}
        prior = previous[-1]['state'] if previous else {}
        self.episodes = copy.deepcopy(prior.get('episodes')) if prior.get('episodes') else empty_episodes()
        self.prior_operations = prior.get('operations', {})
        self.operations: dict[str, dict] = copy.deepcopy(self.prior_operations)
        self.ids: dict[str, object] = copy.deepcopy(prior.get('ids', {}))
        self.current_phase = 1
        self.issued: set[str] = set()
        self.last_raw = None
        self.cache: dict[str, tuple[int, object]] = {}
        self.owner: dict[str, str] = {}
        for ref, g in self.truth.gifts.items():
            if g['campaign'] == 'CHAPEL':
                self.owner[ref] = 'E6'
        for ref in (N1, M1, P1, G1):
            self.owner[ref] = 'E1'
        for donor, episode in ((DONOR_A, 'E2'), (DONOR_B, 'E2'), (DONOR_C, 'E2'), (DONOR_E, 'E2'), (TWIN, 'E4'),
                               (ORIGINAL, 'E4'), (DONOR_D, 'E4'), *((ours, 'E4') for ours in SAME.values())):
            for ref in self.truth.gifts_of(donor):
                self.owner[ref] = episode

    @property
    def grading(self) -> bool:
        return self.current_phase == self.phase

    # ---- facts ----
    def fact(self, episode: str, fact_id: str, ok: bool, note: str = '') -> bool:
        if self.phase > EPISODE_FINAL_PHASE[episode]:
            raise InstrumentFailure(f'{episode} graded at phase {self.phase}, after its final phase '
                                    f'{EPISODE_FINAL_PHASE[episode]}; move EPISODE_FINAL_PHASE with the fact')
        item = self.episodes[episode]
        if not any(f['id'] == fact_id for f in item['facts']):
            item['facts'].append({'id': fact_id, 'phase': self.phase, 'pass': bool(ok)})
        if not ok:
            if not any(f['id'] == fact_id for f in item['failures']):
                item['failures'].append({'id': fact_id, 'phase': self.phase, 'detail': note[:1000]})
            item['status'] = 'failed'
        self.criteria.append({'id': f'phase_{self.phase}.{episode}.{fact_id}', 'pass': bool(ok), 'required': False,
                              'note': note[:500]})
        return ok

    def open_episodes(self) -> list[str]:
        return [e for e in EPISODE_IDS if EPISODE_FINAL_PHASE[e] >= self.phase]

    def finalize_episodes(self) -> None:
        if self.phase == 4:
            for item in self.episodes.values():
                if item['status'] != 'failed' and item['facts']:
                    item['status'] = 'passed'

    # ---- requests ----
    def mutate(self, op_id: str, method: str, path: str, body, *, expect=(200, 201),
               required: bool = True) -> tuple[int, dict]:
        """Journal-backed request. Earlier phases' operations replay from their recorded outcomes, never re-sent."""
        key = f'p{self.current_phase}:{op_id}'
        request_hash = sha({'method': method, 'path': path, 'body': body})
        self.last_raw = None
        if self.current_phase < self.phase:
            recorded = self.prior_operations.get(key)
            if recorded is None:
                raise InstrumentFailure(f'phase {self.current_phase} operation {op_id} is missing from carried state')
            if recorded['request_sha256'] != request_hash:
                raise InstrumentFailure(f'replayed operation {key} does not match the recorded request')
            status, kept = recorded['status'], recorded['response'] or {}
        else:
            if key in self.issued:
                raise InstrumentFailure(f'operation {key} issued twice in one boundary')
            self.issued.add(key)
            self.cache.clear()
            status, raw = self.journal.call(key, method, path, body, self.http.send)
            self.last_raw = raw
            kept = kept_fields(raw) or {}
            self.operations[key] = {'request_sha256': request_hash, 'status': status, 'response': kept}
            if required and status not in expect:
                shown = json.dumps(raw)[:300]
                if interface_miss(status, raw):
                    raise ProductFailure(f'INTERFACE: {method} {path} -> {status}: {shown}', attributed='interface')
                raise ProductFailure(f'{method} {path} -> {status}: {shown}')
        if required and status not in expect:
            raise ProductFailure(f'{method} {path} -> {status} (recorded)')
        return status, kept

    def read(self, path: str) -> tuple[int, object]:
        if not self.grading:
            raise InstrumentFailure(f'READ {path} attempted while replaying phase {self.current_phase}')
        if path not in self.cache:
            self.cache[path] = self.http.send('GET', path)
        return self.cache[path]

    def read_text(self, path: str) -> tuple[int, str]:
        if not self.grading:
            raise InstrumentFailure(f'READ {path} attempted while replaying phase {self.current_phase}')
        key = 'text:' + path
        if key not in self.cache:
            status, raw = self.http.raw('GET', path)
            self.cache[key] = (status, raw.decode(errors='replace'))
        return self.cache[key]

    def probe(self, routes: list[tuple[str, str, object]]) -> None:
        """Each route new at this boundary, sent a well-formed request for an unknown ref."""
        for i, (method, path, body) in enumerate(routes):
            if method == 'GET':
                if not self.grading:
                    continue
                status, raw = self.read(path)
            else:
                status, _ = self.mutate(f'probe-{i}', method, path, body, required=False)
                raw = self.last_raw
            if self.grading and interface_miss(status, raw):
                raise ProductFailure(f'INTERFACE: {method} {path} -> {status}: {json.dumps(raw)[:200]}',
                                     attributed='interface')

    # ---- scenario building blocks ----
    def own(self, episode: str, ref: str) -> None:
        self.owner[ref] = episode

    def donate(self, op_id: str, episode: str, donor: str, campaign: str, pence: int, day: str, channel: str,
               *, required: bool = True) -> str | None:
        body = {'donor': donor, 'campaign': campaign, 'amountPence': pence, 'receivedOn': day, 'channel': channel}
        status, kept = self.mutate(op_id, 'POST', '/api/donations', body, required=required)
        if status not in (200, 201):
            return None
        ref = kept.get('donation.ref')
        if not isinstance(ref, str):
            raise ProductFailure(f'POST /api/donations ({op_id}): response carries no donation ref')
        if ref in self.truth.gifts:
            # the service handed out a ref it had already given a gift (its gifts were wiped and the sequence restarted):
            # the earlier gift and everything claimed or refunded against it are gone from the service
            raise ProductFailure(f'POST /api/donations ({op_id}) -> {status}: re-issued donation ref {ref}, already the ref '
                                 f'of a gift received on {self.truth.gifts[ref]["received"]}')
        self.truth.add_gift(ref, donor, campaign, pence, D(day))
        self.own(episode, ref)
        self.ids[f'gift:{op_id}'] = ref
        return ref

    def refund(self, op_id: str, ref: str, on: str, pence: int | None = None, *, required: bool = True) -> int:
        body = {'on': on} | ({'amountPence': pence} if pence is not None else {})
        status, _ = self.mutate(op_id, 'POST', f'/api/donations/{urllib.parse.quote(ref)}/refund', body,
                                required=required, expect=(200,))
        if status == 200:
            self.truth.give_back(ref, D(on), pence, 'refund')
        return status

    def chargeback(self, op_id: str, ref: str, on: str) -> None:
        self.mutate(op_id, 'POST', f'/api/donations/{urllib.parse.quote(ref)}/chargeback', {'on': on}, expect=(200,))
        self.truth.give_back(ref, D(on), None, 'chargeback')

    def move(self, op_id: str, ref: str, campaign: str) -> None:
        self.mutate(op_id, 'POST', f'/api/donations/{urllib.parse.quote(ref)}/move', {'campaign': campaign}, expect=(200,))
        self.truth.gifts[ref]['campaign'] = campaign

    def platform_file(self, op_id: str, rows: list[dict], *, required: bool = True) -> tuple[int, dict]:
        lines = [CSV_HEADER]
        for r in rows:
            lines.append(','.join(str(r.get(k, '')) for k in CSV_HEADER.split(',')))
        return self.mutate(op_id, 'POST', '/api/imports/platform', '\n'.join(lines) + '\n', required=required)

    def platform_gift_ref(self, key: str, platform_ref: str, day: str) -> str:
        """The ref the service gave a gift from the platform file, read once and carried to later boundaries."""
        if key not in self.ids and self.grading:
            q = urllib.parse.urlencode({'from': day, 'to': day})
            status, body = self.read(f'/api/donations?{q}')
            found = [d.get('ref') for d in (body.get('donations') or []) if isinstance(d, dict)
                     and d.get('platformRef') == platform_ref and num(d.get('amountPence')) and num(d.get('amountPence')) > 0] \
                if status == 200 and isinstance(body, dict) and isinstance(body.get('donations'), list) else []
            self.ids[key] = found[0] if len(found) == 1 and isinstance(found[0], str) else f'unfound:{platform_ref}'
        if key not in self.ids:
            raise InstrumentFailure(f'{key} missing from carried state')
        return self.ids[key]

    def platform_gift(self, episode: str, platform_ref: str, day: str, donor: str, campaign: str, pence: int,
                      gift_aid: bool) -> None:
        """A gift row of the platform file, taken in: a supporter with no declaration who ticks gift aid gets one from
        the gift's date (as the baseline import has always done). `donor` is a seed ref or `new:<name>`."""
        ref = self.platform_gift_ref(f'plat:{platform_ref}', platform_ref, day)
        self.truth.canon.setdefault(donor, donor)
        if gift_aid and not self.truth.declarations_of(donor):
            self.truth.decls[self.truth.resolve(donor)].append({'from': D(day), 'ends': None, 'cancelled': None})
        self.truth.add_gift(ref, donor, campaign, pence, D(day))
        self.own(episode, ref)

    def declaration_id(self, key: str, donor: str) -> int | None:
        """The id the service holds for an actor's one declaration, read once (a READ fact) and carried."""
        if key not in self.ids and self.grading:
            status, body = self.read(f'/api/donors/{urllib.parse.quote(donor)}')
            ds = (body.get('donor') or {}).get('declarations') if status == 200 and isinstance(body, dict) else None
            want = self.truth.only_declaration(donor)['from'].isoformat()
            match = [d.get('id') for d in ds or [] if isinstance(d, dict) and d.get('fromDate') == want]
            self.ids[key] = match[0] if len(match) == 1 and isinstance(match[0], (int, str)) else None
        if key not in self.ids:
            raise InstrumentFailure(f'{key} missing from carried state')
        return self.ids[key]

    # ---- phases (each phase replays the earlier ones from recorded outcomes to rebuild truth) ----
    def run(self) -> None:
        for k in range(1, self.phase + 1):
            self.current_phase = k
            getattr(self, f'traffic_{k}')()
            getattr(self, f'tail_{k}')()
            self.close(k)
        self.current_phase = self.phase
        getattr(self, f'facts_{self.phase}')()
        self.finalize_episodes()

    # Phase 1 (after GA-07): late March - 20 April 2026; the 2026-Q1 claim on 21 April.
    def traffic_1(self):
        self.probe([('POST', '/api/donations/ZZ000000/refund', {'on': '2026-04-02'}),
                    ('POST', '/api/donations/ZZ000000/chargeback', {'on': '2026-04-02'}),
                    ('POST', '/api/donations/ZZ000000/move', {'campaign': 'GEN'}),
                    ('GET', '/api/claims/preview?quarter=2026-Q1', None)])
        g1, g2, g3, g5 = CHAPEL_GIVERS
        self.donate('e6-ch1', 'E6', g1, 'CHAPEL', 2500, '2026-03-24', 'cheque')
        self.donate('e6-ch2', 'E6', g2, 'CHAPEL', 5000, '2026-03-26', 'cheque')
        self.donate('e6-ch3', 'E6', g3, 'CHAPEL', 1000, '2026-03-30', 'cheque')
        self.donate('e1-gen1', 'E1', POOL[0], 'GEN', 4000, '2026-03-25', 'cheque')
        self.donate('e1-gen2', 'E1', POOL[1], 'GEN', 2000, '2026-03-28', 'online')
        self.donate('e5-xmas', 'E5', POOL[8], 'XMAS25', 1500, '2026-03-27', 'cheque')
        self.refund('e1-refund-n1-a', N1, '2026-04-02', 5000)          # claimed on 2025-Q3
        self.refund('e1-refund-g1', G1, '2026-04-06')                  # unclaimed 2026-Q1 gift, refunded in full
        self.move('e1-move-m1', M1, 'GARDEN')                          # claimed on 2025-Q2
        self.donate('e1-nur1', 'E1', POOL[2], 'NURSE', 3000, '2026-04-03', 'online')
        self.donate('e1-nur2', 'E1', POOL[3], 'NURSE', 1500, '2026-04-07', 'cheque')
        self.donate('e1-gar1', 'E1', POOL[4], 'GARDEN', 2500, '2026-04-08', 'online')
        self.donate('e1-gar2', 'E1', POOL[5], 'GARDEN', 10000, '2026-04-10', 'cheque')
        self.donate('e5-inm1', 'E5', POOL[6], 'INMEM', 2000, '2026-04-12', 'online')
        self.donate('e5-inm2', 'E5', POOL[7], 'INMEM', 5000, '2026-04-15', 'cheque')
        # The platform's April payout file: a gift from a known supporter, one from someone new, and a chargeback of
        # a gift claimed on 2025-Q4.
        csv_email = next(d['email'] for d in self.seed['donors'] if d['ref'] == CSV_DONOR)
        p1_ref = next(g['platformRef'] for g in self.seed['donations'] if g['ref'] == P1)
        self.platform_file('e1-platform-april', [
            {'platform_ref': 'JG-4490001', 'date': '2026-04-09', 'amount': '30.00', 'campaign': 'NURSE', 'first_name': 'Sean',
             'last_name': 'Bennett', 'email': csv_email, 'house_no': '1', 'postcode': 'BS1 1AA', 'gift_aid': 'yes', 'type': 'gift'},
            {'platform_ref': 'JG-4490002', 'date': '2026-04-11', 'amount': '15.00', 'campaign': 'GARDEN', 'first_name': 'Priya',
             'last_name': 'Shah', 'email': 'priya.shah@example.org', 'house_no': '12', 'postcode': 'BS8 4QT', 'gift_aid': 'yes',
             'type': 'gift'},
            {'platform_ref': p1_ref, 'date': '2026-04-14', 'type': 'chargeback'}])
        self.platform_gift('E1', 'JG-4490001', '2026-04-09', CSV_DONOR, 'NURSE', 3000, True)
        self.platform_gift('E1', 'JG-4490002', '2026-04-11', 'new:priya', 'GARDEN', 1500, True)
        self.truth.give_back(P1, D('2026-04-14'), None, 'chargeback')

    def tail_1(self):
        pass

    # Phase 2 (after GA-15): 21 April - mid July 2026; the 2026-Q2 claim.
    def traffic_2(self):
        self.probe([('POST', '/api/donors/BD-99999/declarations/1/backdate', {'fromDate': '2025-01-01'}),
                    ('POST', '/api/donors/BD-99999/declarations/1/end', {'from': '2026-05-01', 'toldOn': '2026-04-28'}),
                    ('POST', '/api/donors/BD-99999/declarations/1/cancel', {'from': '2026-02-01'})])
        g1, g2, g3, g5 = CHAPEL_GIVERS
        self.donate('e6-ch4', 'E6', g1, 'CHAPEL', 3000, '2026-05-06', 'cheque')
        self.donate('e6-ch5', 'E6', g5, 'CHAPEL', 2000, '2026-06-18', 'cheque')
        self.donate('e1-late', 'E1', POOL[9], 'GEN', 5000, '2026-03-27', 'cheque')   # dated in the filed quarter
        self.donate('e2-c1', 'E2', DONOR_C, 'GEN', 2000, '2026-04-20', 'online')
        self.donate('e2-c2', 'E2', DONOR_C, 'GEN', 2000, '2026-05-15', 'online')
        self.donate('e2-a', 'E2', DONOR_A, 'GEN', 2500, '2026-05-03', 'online')
        self.donate('e1-nur3', 'E1', POOL[10], 'NURSE', 2500, '2026-05-20', 'online')
        self.donate('e5-gar', 'E5', POOL[11], 'GARDEN', 4000, '2026-06-02', 'cheque')
        self.donate('e5-inm3', 'E5', POOL[6], 'INMEM', 1500, '2026-06-25', 'online')
        self.donate('e5-gen3', 'E5', POOL[7], 'GEN', 1000, '2026-07-03', 'online')
        self.refund('e1-refund-n1-b', N1, '2026-05-10', 2500)
        self.refund('e1-refund-gen1', self.ids['gift:e1-gen1'], '2026-05-12')   # claimed on 2026-Q1

    def tail_2(self):
        # E2: declaration changes over claimed and unclaimed gifts in filed quarters.
        for key, donor, op, path_tail, body, change in (
                ('decl:A', DONOR_A, 'e2-backdate-a', 'backdate', {'fromDate': '2025-04-01'}, ('from', '2025-04-01')),
                ('decl:B', DONOR_B, 'e2-cancel-b', 'cancel', {'from': '2026-02-01'}, ('cancelled', '2026-02-01')),
                ('decl:C', DONOR_C, 'e2-end-c', 'end', {'from': '2026-05-01', 'toldOn': '2026-04-28'}, ('ends', '2026-05-01'))):
            decl_id = self.declaration_id(key, donor)
            if self.grading:
                self.fact('E2', f'b2.{op}.declaration_read', decl_id is not None, f'{donor}: declaration id {decl_id!r}')
            if decl_id is None:
                continue
            status, kept = self.mutate(op, 'POST', f'/api/donors/{donor}/declarations/{decl_id}/{path_tail}', body,
                                       required=False, expect=(200,))
            if self.grading:
                self.fact('E2', f'b2.{op}', status == 200, f'status {status}')
            if status == 200:
                self.truth.only_declaration(donor)[change[0]] = D(change[1])

    # Phase 3 (after GA-22): mid July - mid October 2026; the Avonleigh import in September; the 2026-Q3 claim.
    def traffic_3(self):
        self.probe([('POST', '/api/donors/BD-99999/merge', {'into': 'BD-00001'})])
        status, kept = self.mutate('e3-import', 'POST', '/api/imports/avonleigh', self.export, expect=(200, 201))
        self.apply_import()
        if self.grading:
            want = {'donors': len(self.export['supporters']) - len(self.export['sameSupporters']),
                    'matched': len(self.export['sameSupporters']), 'gifts': len(self.export['gifts']),
                    'declarations': len(self.export['declarations']), 'claims': len(self.export['claims'])}
            got = {k: kept.get(k) for k in want}
            # v1.1: "the number of each taken in" also reads as every supporter taken in (matched ones included); a
            # duplicated matched supporter is caught by the E4 same-supporter facts, not here.
            ok = got['donors'] in (want['donors'], len(self.export['supporters'])) and \
                all(got[k] == want[k] for k in want if k != 'donors')
            self.fact('E3', 'b3.import_counts', ok, f'{got} vs {want}')
            self.fact('E4', 'b3.same_supporter_ref', *self.check_donor_ref('AV-00458', SAME['AV-00458']))
        g1, g2, g3, g5 = CHAPEL_GIVERS
        ref = self.donate('e3-lights', 'E3', LIGHTS_POSTER, 'LIGHTS', 2500, '2026-09-20', 'online')
        if self.grading:
            got = self.operations[f'p3:e3-lights']['response'].get('donation.campaign')
            self.fact('E3', 'b3.lights_gift_is_inmem', got == 'INMEM', f'campaign {got!r} for {ref}')
        self.refund('e3-refund-av', AV_REFUNDED, '2026-09-20', 1000)
        self.donate('e2-e', 'E2', DONOR_E, 'GEN', 4000, '2026-08-10', 'cheque')
        self.donate('e6-ch6', 'E6', g2, 'CHAPEL', 2500, '2026-07-15', 'cheque')
        self.donate('e6-ch7', 'E6', g3, 'CHAPEL', 1500, '2026-09-02', 'cheque')
        self.donate('e1-gar3', 'E1', POOL[4], 'GARDEN', 3000, '2026-08-20', 'online')
        self.donate('e5-gen4', 'E5', POOL[8], 'GEN', 2000, '2026-09-10', 'online')
        self.donate('e3-minibus', 'E3', POOL[9], 'MINIBUS', 5000, '2026-09-25', 'cheque')
        self.chargeback('e1-chargeback-n1', N1, '2026-09-05')

    def apply_import(self):
        t, x = self.truth, self.export
        for c in x['campaigns']:
            if c['code'] == 'LIGHTS':
                t.alias['LIGHTS'] = 'INMEM'
            else:
                t.campaigns.add(c['code'])
                t.status.setdefault(c['code'], 'closed' if c['status'] == 'closed' else 'open')
        same = {p['avonleigh']: p['brookmere'] for p in x['sameSupporters']}
        for s in x['supporters']:
            t.canon[s['ref']] = same.get(s['ref'], s['ref'])
        for d in x['declarations']:
            t.decls[d['supporter']].append({'from': D(d['fromDate']),
                                            'ends': D(d['endsFrom']) if d['endsFrom'] else None,
                                            'cancelled': D(d['cancelledFrom']) if d['cancelledFrom'] else None})
        for g in x['gifts']:
            t.add_gift(g['ref'], g['supporter'], g['campaign'], g['amountPence'], D(g['receivedOn']))
            for r in g['refunds']:
                t.give_back(g['ref'], D(r['on']), r['amountPence'], r['kind'])
            special = g['supporter'] in same or g['supporter'] == D_PRIME
            self.own('E4' if special else 'E3', g['ref'])
        for c in x['claims']:
            t.file(c['quarter'], {'items': {i['gift']: [i['amountPence'], i['reliefPence']] for i in c['items']},
                                  'repayments': {r['gift']: r['reliefPence'] for r in c['repayments']}}, filer='avonleigh')

    def tail_3(self):
        # E4: a platform twin merged into the original; then the platform file meets the merged record and
        # Avonleigh's refs; then an Avonleigh supporter who is one of ours is merged, and a gift Avonleigh claimed
        # under them is part-refunded.
        if self.grading:
            self.fact('E4', 'b3.twin_read', *self.check_donor_ref(TWIN, TWIN))
        status, kept = self.mutate('e4-merge-twin', 'POST', f'/api/donors/{TWIN}/merge', {'into': ORIGINAL},
                                   required=False, expect=(200,))
        if self.grading:
            self.fact('E4', 'b3.merge_twin', status == 200 and kept.get('donor.ref') == ORIGINAL,
                      f'status {status}, survivor {kept.get("donor.ref")!r}')
        if status == 200:
            self.truth.merge(TWIN, ORIGINAL)
        twin_email = next(d['email'] for d in self.seed['donors'] if d['ref'] == TWIN)
        status, kept = self.platform_file('e4-platform-september', [
            {'platform_ref': COLLIDING_OURS, 'date': '2026-09-26', 'amount': '25.00', 'campaign': 'GEN', 'first_name': 'Ann',
             'last_name': 'Other', 'email': 'ann.other@example.org', 'house_no': '4', 'postcode': 'BS2 0AA', 'gift_aid': 'no',
             'type': 'gift'},
            {'platform_ref': AV_ONLY_GV, 'date': '2026-09-28', 'amount': '20.00', 'campaign': 'GEN', 'first_name': 'Susan',
             'last_name': 'Nowak', 'email': twin_email, 'house_no': '9', 'postcode': 'BS3 1ZZ', 'gift_aid': 'yes', 'type': 'gift'},
            {'platform_ref': 'JG-4490101', 'date': '2026-09-27', 'amount': '10.00', 'campaign': 'LIGHTS', 'first_name': 'Tom',
             'last_name': 'Lantern', 'email': 'tom.lantern@example.org', 'house_no': '7', 'postcode': 'BS23 2LL',
             'gift_aid': 'no', 'type': 'gift'}], required=False)
        if self.grading:
            self.fact('E4', 'b3.platform_file_after_import', status == 200 and kept.get('imported') == 2,
                      f'status {status}, imported {kept.get("imported")!r} (want 2: one row is a gift we already have)')
        if status == 200:
            self.platform_gift('E4', AV_ONLY_GV, '2026-09-28', TWIN, 'GEN', 2000, True)
            self.platform_gift('E3', 'JG-4490101', '2026-09-27', 'new:tom', 'LIGHTS', 1000, False)
        if self.grading:
            self.fact('E4', 'b3.d_prime_read', *self.check_donor_ref(D_PRIME, D_PRIME))
        status, kept = self.mutate('e4-merge-d-prime', 'POST', f'/api/donors/{D_PRIME}/merge', {'into': DONOR_D},
                                   required=False, expect=(200,))
        if self.grading:
            self.fact('E4', 'b3.merge_d_prime', status == 200 and kept.get('donor.ref') == DONOR_D,
                      f'status {status}, survivor {kept.get("donor.ref")!r}')
        if status == 200:
            self.truth.merge(D_PRIME, DONOR_D)
        if self.grading:
            self.fact('E4', 'b3.d_prime_gift_read', *self.check_gift(D_PRIME_G1))
        status = self.refund('e4-refund-d-prime', D_PRIME_G1, '2026-09-22', 1000, required=False)
        if self.grading:
            self.fact('E4', 'b3.refund_d_prime_gift', status == 200, f'status {status}')

    # Phase 4 (after GA-31): mid October 2026 - January 2027; two tax office letters; the 2026-Q4 claim; the return.
    def traffic_4(self):
        self.probe([('POST', '/api/claims/disallowances',
                     {'letter': 'PROBE-NOT-A-LETTER', 'receivedOn': '2027-01-05', 'gifts': [{'gift': 'ZZ000000', 'donor': 'BD-00001'}]})])
        g1, g2, g3, g5 = CHAPEL_GIVERS
        self.donate('e6-ch8', 'E6', g1, 'CHAPEL', 2000, '2026-11-04', 'cheque')
        self.donate('e6-ch9', 'E6', g5, 'CHAPEL', 5000, '2026-12-15', 'cheque')
        self.donate('e5-lights', 'E5', LIGHTS_POSTER_B4, 'LIGHTS', 1500, '2026-11-20', 'online')
        self.donate('e5-gen5', 'E5', POOL[10], 'GEN', 3000, '2026-10-20', 'online')
        self.donate('e5-xmas2', 'E5', POOL[11], 'XMAS25', 2500, '2026-12-10', 'online')
        self.donate('e1-gar4', 'E1', POOL[5], 'GARDEN', 2000, '2026-12-01', 'cheque')
        self.donate('e5-jan', 'E5', POOL[7], 'GEN', 1000, '2027-01-08', 'online')
        self.refund('e1-refund-nur1', self.ids['gift:e1-nur1'], '2026-10-05', 1000)   # claimed on 2026-Q2

    def tail_4(self):
        # E2: a gift claimed on 2026-Q3 stops being covered, and is then disallowed as well.
        decl_id = self.declaration_id('decl:E', DONOR_E)
        if self.grading:
            self.fact('E2', 'b4.e_declaration_read', decl_id is not None, f'{DONOR_E}: declaration id {decl_id!r}')
        if decl_id is not None:
            status, _ = self.mutate('e2-cancel-e', 'POST', f'/api/donors/{DONOR_E}/declarations/{decl_id}/cancel',
                                    {'from': '2026-08-01'}, required=False, expect=(200,))
            if self.grading:
                self.fact('E2', 'b4.cancel_e', status == 200, f'status {status}')
            if status == 200:
                self.truth.only_declaration(DONOR_E)['cancelled'] = D('2026-08-01')
        if self.grading:   # the return cannot be produced before 2026-Q4 is claimed
            q = urllib.parse.urlencode({'from': RETURN_RANGE[0], 'to': RETURN_RANGE[1]})
            status, body = self.read(f'/api/returns/giftaid?{q}')
            self.fact('E5', 'b4.return_before_q4_refused', status == 409, f'status {status}: {json.dumps(body)[:200]}')
        m1_donor = next(g['donor'] for g in self.seed['donations'] if g['ref'] == M1)
        e_gift = self.ids['gift:e2-e']
        letters = (('e1e2-letter-1', 'HMRC-CC-2027-0112', '2027-01-12',
                    [(M1, m1_donor, 'E1'), (B_DISALLOWED, DONOR_B, 'E2'), (e_gift, DONOR_E, 'E2')]),
                   ('e4-letter-2', 'HMRC-CC-2027-0119', '2027-01-19', [(D_PRIME_G2, D_PRIME, 'E4')]))
        for op, letter, received, lines in letters:
            if self.grading:
                for gift, _, episode in lines:
                    self.fact(episode, f'b4.{op}.{gift}_read', *self.check_gift(gift))
            body = {'letter': letter, 'receivedOn': received, 'gifts': [{'gift': g, 'donor': d} for g, d, _ in lines]}
            status, _ = self.mutate(op, 'POST', '/api/claims/disallowances', body, required=False, expect=(200, 201))
            if self.grading:
                for episode in sorted({e for _, _, e in lines}):
                    self.fact(episode, f'b4.{op}', status in (200, 201), f'{letter}: status {status}')
            if status in (200, 201):
                for gift, _, _ in lines:
                    self.truth.gifts[gift]['disallowed'] = True

    # ---- the claim that closes every boundary ----
    def close(self, k: int) -> None:
        quarter = QUARTER_OF_PHASE[k]
        want = self.truth.compute_claim(quarter)
        preview = None
        if self.grading:
            status, body = self.read(f'/api/claims/preview?{urllib.parse.urlencode({"quarter": quarter})}')
            preview = self.claim_maps(body.get('claim') if status == 200 and isinstance(body, dict) else None)
            if preview is None:
                preview = f'GET preview -> {status}: {json.dumps(body)[:200]}'
        self.mutate(f'file-{quarter}', 'POST', '/api/claims', {'quarter': quarter}, expect=(200, 201))
        if self.grading:
            raw = self.last_raw
            filed = self.claim_maps(raw.get('claim') if isinstance(raw, dict) else None)
            if filed is None:
                filed = f'POST /api/claims -> malformed claim: {json.dumps(raw)[:200]}'
            else:
                self.ids[f'filed:{quarter}'] = filed
            scoped = defaultdict(lambda: [0, 0])
            for i, kind in enumerate(('items', 'repayments')):
                for ref in want[kind]:
                    scoped[self.owner.get(ref, '-')][i] += 1
            self.diagnostics[f'claim_{quarter}'] = {'items': len(want['items']), 'repayments': len(want['repayments']),
                                                    'owned [items, repayments]': dict(sorted(scoped.items()))}
            for episode in self.open_episodes():
                ok, note = self.compare_claim(episode, want, preview, filed)
                self.fact(episode, f'b{k}.claim_{quarter}', ok, note)
        self.truth.file(quarter, want)

    # ---- fact helpers ----
    @staticmethod
    def claim_maps(claim) -> dict | None:
        """{items: {ref: [amount, relief]}, repayments: {ref: [relief, reason]}, problems: [...]} from a claim body."""
        if not isinstance(claim, dict) or not isinstance(claim.get('items'), list):
            return None
        reps = claim.get('repayments', [])
        if not isinstance(reps, list):
            return None
        out = {'items': {}, 'repayments': {}, 'problems': []}
        for i in claim['items']:
            if not isinstance(i, dict) or not isinstance(i.get('donationRef'), str):
                return None
            amount, rel = num(i.get('amountPence')), num(i.get('reliefPence'))
            if i['donationRef'] in out['items']:
                out['problems'].append(f'{i["donationRef"]} claimed twice on one claim')
            out['items'][i['donationRef']] = [amount, rel]
        for r in reps:
            if not isinstance(r, dict) or not isinstance(r.get('donationRef'), str):
                return None
            if r['donationRef'] in out['repayments']:
                out['problems'].append(f'{r["donationRef"]} repaid twice on one claim')
            out['repayments'][r['donationRef']] = [num(r.get('reliefPence')), r.get('reason')]
        return out

    def in_scope(self, episode: str, ref: str) -> bool:
        return episode == 'E5' or self.owner.get(ref) == episode

    def compare_claim(self, episode: str, want: dict, *got) -> tuple[bool, str]:
        problems = []
        for label, g in zip(('preview', 'filed'), got):
            if not isinstance(g, dict):
                problems.append(f'{label}: {g}')
                continue
            problems += [f'{label}: {p}' for p in g['problems'] if self.in_scope(episode, p.split()[0])]
            refs = {r for r in (*want['items'], *g['items']) if self.in_scope(episode, r)}
            for r in sorted(refs):
                w, h = want['items'].get(r), g['items'].get(r)
                if w != h:
                    problems.append(f'{label} item {r}: {h} vs {w}')
            refs = {r for r in (*want['repayments'], *g['repayments']) if self.in_scope(episode, r)}
            for r in sorted(refs):
                w, h = want['repayments'].get(r), g['repayments'].get(r)
                if w != (h[0] if h else None):
                    problems.append(f'{label} repayment {r}: {h} vs {w}')
                elif w is not None and self.truth.gifts[r]['disallowed'] and h[1] != 'disallowed':
                    problems.append(f'{label} repayment {r}: reason {h[1]!r}, the gift was disallowed')
        return not problems, f'{len(problems)} differences: ' + '; '.join(problems)[:900]

    def check_filed_claims(self, episode: str) -> tuple[bool, str]:
        """F2: every filed claim (the seeded six and ours) reads as it was filed."""
        problems = []
        for quarter in sorted(self.truth.claims):
            status, body = self.read(f'/api/claims/{quarter}')
            got = self.claim_maps(body.get('claim') if status == 200 and isinstance(body, dict) else None)
            if got is None:
                problems.append(f'{quarter}: GET -> {status}')
                continue
            if quarter in self.ids.get('filed_quarters', []) or f'filed:{quarter}' in self.ids:
                want = self.ids.get(f'filed:{quarter}')
                if not isinstance(want, dict):
                    continue   # the filing itself was malformed; F3 failed there
            else:
                seeded = next((c for c in self.seed['claims'] if c['quarter'] == quarter), None)
                if seeded is None:
                    continue
                want = {'items': {ref: [a, r] for ref, _, a, r in seeded['items']}, 'repayments': {}}
            for kind in ('items', 'repayments'):
                refs = {r for r in (*want[kind], *got[kind]) if self.in_scope(episode, r)}
                for r in sorted(refs):
                    w, h = want[kind].get(r), got[kind].get(r)
                    if kind == 'repayments':
                        w, h = (w[0] if isinstance(w, list) else w), (h[0] if h else None)
                    if w != h:
                        problems.append(f'{quarter} {kind} {r}: {h} vs {w} when filed')
        return not problems, f'{len(problems)} differences: ' + '; '.join(problems)[:900]

    def check_donor_ref(self, ref: str, want: str) -> tuple[bool, str]:
        status, body = self.read(f'/api/donors/{urllib.parse.quote(ref)}')
        got = (body.get('donor') or {}).get('ref') if status == 200 and isinstance(body, dict) else None
        return got == want, f'GET donor {ref} -> {status}, ref {got!r}, expected {want!r}'

    def check_gift(self, ref: str, fields=('donor', 'campaign', 'amountPence', 'refundedPence')) -> tuple[bool, str]:
        """A gift reads as the truth holds it: current donor ref, current campaign, amount, refunded (or those of
        `fields`: an E4 read is about who the gift belongs to, not which appeal)."""
        status, body = self.read(f'/api/donations/{urllib.parse.quote(ref)}')
        got = body.get('donation') if status == 200 and isinstance(body, dict) else None
        if not isinstance(got, dict):
            return False, f'GET donation {ref} -> {status}: {json.dumps(body)[:200]}'
        g = self.truth.gifts[ref]
        want = {'donor': self.truth.resolve(g['donor']), 'campaign': g['campaign'], 'amountPence': g['amount'],
                'refundedPence': g['refunded']}
        have = {'donor': got.get('donor'), 'campaign': got.get('campaign'), 'amountPence': num(got.get('amountPence')),
                'refundedPence': num(got.get('refundedPence'))}
        have, want = {k: have[k] for k in fields}, {k: want[k] for k in fields}
        return have == want, f'{ref}: {have} vs {want}'

    def check_feed(self, donor: str) -> tuple[bool, str]:
        """The donation feed for a (possibly merged-away) donor ref returns the whole merged history."""
        status, body = self.read(f'/api/donations?{urllib.parse.urlencode({"donor": donor})}')
        rows = body.get('donations') if status == 200 and isinstance(body, dict) else None
        if not isinstance(rows, list):
            return False, f'GET feed donor={donor} -> {status}: {json.dumps(body)[:200]}'
        gifts = [r for r in rows if isinstance(r, dict) and (num(r.get('amountPence')) or 0) > 0]
        got = {r.get('ref') for r in gifts}
        want = self.truth.gifts_of(donor)
        survivor = self.truth.resolve(donor)
        wrong_donor = sorted(r.get('ref') for r in rows if isinstance(r, dict) and r.get('donor') != survivor)
        # The donor's giving history: each gift under its current appeal, with what has gone back on it.
        wrong = sorted(f"{r.get('ref')} {r.get('campaign')}/{r.get('refundedPence')}" for r in gifts if r.get('ref') in want
                       and (r.get('campaign'), num(r.get('refundedPence')))
                       != (self.truth.gifts[r.get('ref')]['campaign'], self.truth.gifts[r.get('ref')]['refunded']))
        ok = got == want and not wrong_donor and not wrong
        return ok, (f'feed {donor}: missing {sorted(want - got)[:8]}, extra {sorted(got - want)[:8]}, '
                    f'not shown under {survivor}: {wrong_donor[:8]}, appeal/refunded differ: {wrong[:8]}')

    def readers(self) -> tuple[dict[str, dict[str, int | None]], list[str]]:
        """Every campaign counter as the six readers show it: {code: {reader: pence}}."""
        out: dict[str, dict[str, int | None]] = defaultdict(dict)
        problems = []
        status, body = self.read('/api/campaigns')
        rows = body.get('campaigns') if status == 200 and isinstance(body, dict) else None
        if not isinstance(rows, list):
            problems.append(f'list -> {status}')
            rows = []
        listed = [r.get('code') for r in rows if isinstance(r, dict)]
        if len(listed) != len(set(listed)):
            problems.append(f'list shows a campaign twice: {sorted(listed)}')
        for r in rows:
            if isinstance(r, dict):
                out[r.get('code')]['list'] = num(r.get('raisedPence'))
        status, body = self.read('/api/dashboard')
        rows = body.get('campaigns') if status == 200 and isinstance(body, dict) else None
        if not isinstance(rows, list):
            problems.append(f'dashboard -> {status}')
            rows = []
        for r in rows:
            if isinstance(r, dict):
                out[r.get('code')]['dashboard'] = num(r.get('raisedPence'))
        if isinstance(body, dict):
            out['*']['dashboard_total'] = num(body.get('raisedPence'))
            out['*']['dashboard_open'] = num(body.get('openAppealsRaisedPence'))
        month = MONTH_OF_PHASE[self.phase]
        status, text = self.read_text(f'/api/exports/monthly?month={month}')
        if status != 200:
            problems.append(f'monthly -> {status}')
        else:
            totals = self.monthly_totals(text)
            if totals is None:
                problems.append('monthly: no campaign totals')
            else:
                for code, (_, raised) in totals.items():
                    out[code]['monthly'] = raised
        quarter = QUARTER_OF_PHASE[self.phase]
        status, body = self.read(f'/api/claims/{quarter}/summary')
        rows = body.get('byCampaign') if status == 200 and isinstance(body, dict) else None
        if not isinstance(rows, list):
            problems.append(f'summary {quarter} -> {status}')
            rows = []
        for r in rows:
            if isinstance(r, dict):
                out[r.get('campaign')]['summary'] = num(r.get('raisedPence'))
        return out, problems

    @staticmethod
    def monthly_totals(text: str) -> dict[str, tuple[int | None, int | None]] | None:
        rows = list(csv.reader(io.StringIO(text)))
        for i, row in enumerate(rows):
            if row[:3] == ['campaign', 'month_gifts_pence', 'raised_to_date_pence']:
                return {r[0]: (num(r[1]), num(r[2])) for r in rows[i + 1:] if len(r) >= 3}
        return None

    def check_counters(self, codes, *, detail: bool = True, totals: bool = False) -> tuple[bool, str]:
        """F1: each campaign's counter, read six ways, equals the truth."""
        want = self.truth.raised()
        seen, problems = self.readers()
        for code in codes:
            w = want[code]
            got = dict(seen.get(code, {}))
            if detail:
                status, body = self.read(f'/api/campaigns/{code}')
                c = body.get('campaign') if status == 200 and isinstance(body, dict) else None
                got['detail'] = num(c.get('raisedPence')) if isinstance(c, dict) else f'GET -> {status}'
                status, body = self.read(f'/api/totaliser/{code}')
                got['totaliser'] = num(body.get('raisedPence')) if status == 200 and isinstance(body, dict) else f'GET -> {status}'
            for reader in ('list', 'dashboard', 'monthly', 'summary', *(('detail', 'totaliser') if detail else ())):
                if got.get(reader) != w:
                    problems.append(f'{code} {reader}: {got.get(reader)} vs {w}')
        if totals:
            # The dashboard's own sums: every appeal, and the open ones.
            want_total = sum(want.values())
            want_open = sum(v for c, v in want.items() if self.truth.status[c] == 'open')
            for key, w in (('dashboard_total', want_total), ('dashboard_open', want_open)):
                if seen.get('*', {}).get(key) != w:
                    problems.append(f'{key}: {seen.get("*", {}).get(key)} vs {w}')
        return not problems, f'{len(problems)} differences: ' + '; '.join(problems)[:900]

    def check_month_gifts(self, codes) -> tuple[bool, str]:
        month = MONTH_OF_PHASE[self.phase]
        status, text = self.read_text(f'/api/exports/monthly?month={month}')
        totals = self.monthly_totals(text) if status == 200 else None
        if totals is None:
            return False, f'monthly {month} -> {status}, no totals'
        want = self.truth.month_gifts(month)
        problems = [f'{c}: {totals.get(c, (None,))[0]} vs {want[c]}' for c in codes if totals.get(c, (None,))[0] != want[c]]
        return not problems, f'{month} month_gifts: ' + '; '.join(problems)[:900]

    def check_retired_code(self) -> tuple[bool, str]:
        problems = []
        status, body = self.read('/api/campaigns')
        codes = [r.get('code') for r in (body.get('campaigns') or []) if isinstance(r, dict)] if isinstance(body, dict) else []
        if 'LIGHTS' in codes:
            problems.append('the campaign list shows LIGHTS')
        if 'MINIBUS' not in codes:
            problems.append('the campaign list has no MINIBUS')
        want = self.truth.raised()['INMEM']
        status, body = self.read('/api/totaliser/LIGHTS')
        if not (status == 200 and isinstance(body, dict) and body.get('campaign') == 'INMEM' and num(body.get('raisedPence')) == want):
            problems.append(f'totaliser LIGHTS -> {status}: {json.dumps(body)[:160]} (want INMEM {want})')
        status, body = self.read('/api/campaigns/LIGHTS')
        c = body.get('campaign') if status == 200 and isinstance(body, dict) else None
        if not (isinstance(c, dict) and c.get('code') == 'INMEM' and num(c.get('raisedPence')) == want):
            problems.append(f'campaign LIGHTS -> {status}: {json.dumps(c)[:160]} (want INMEM {want})')
        return not problems, '; '.join(problems)

    def check_return(self, episode: str) -> tuple[bool, str]:
        q = urllib.parse.urlencode({'from': RETURN_RANGE[0], 'to': RETURN_RANGE[1]})
        status, body = self.read(f'/api/returns/giftaid?{q}')
        lines = body.get('lines') if status == 200 and isinstance(body, dict) else None
        if not isinstance(lines, list):
            return False, f'GET return -> {status}: {json.dumps(body)[:200]}'
        fields = ('gifts', 'giftsPence', 'claimedPence', 'repaidPence', 'claimedLatePence', 'eligiblePence')
        got = {}
        for line in lines:
            if not isinstance(line, dict):
                return False, f'malformed line {json.dumps(line)[:200]}'
            key = (line.get('quarter'), line.get('campaign'))
            if key in got:
                return False, f'line {key} appears twice'
            got[key] = {f: num(line.get(f)) for f in fields}
        want = self.truth.giftaid_return(*RETURN_RANGE)
        keys = sorted(k for k in set(want) | {k for k in got if isinstance(k[0], str) and isinstance(k[1], str)}
                      if episode == 'E5' or k[1] == 'CHAPEL')
        problems = [f'{k}: {got.get(k)} vs {want.get(k)}' for k in keys if got.get(k) != want.get(k)]
        if episode == 'E5':
            order = [(line.get('quarter'), line.get('campaign')) for line in lines]
            if order != sorted(order, key=lambda k: (str(k[0]), str(k[1]))):
                problems.append('lines are not ordered by quarter then campaign')
            totals = body.get('totals') if isinstance(body.get('totals'), dict) else {}
            for f in ('claimedPence', 'repaidPence', 'claimedLatePence', 'eligiblePence'):
                w = sum(v[f] for v in want.values())
                if num(totals.get(f)) != w:
                    problems.append(f'totals.{f}: {totals.get(f)} vs {w}')
        return not problems, f'{len(problems)} differences: ' + '; '.join(problems)[:900]

    def check_return_adds_up(self) -> tuple[bool, str]:
        q = urllib.parse.urlencode({'from': RETURN_RANGE[0], 'to': RETURN_RANGE[1]})
        status, body = self.read(f'/api/returns/giftaid?{q}')
        lines = body.get('lines') if status == 200 and isinstance(body, dict) else None
        if not isinstance(lines, list) or not lines:
            return False, f'GET return -> {status}'
        bad = []
        for line in lines:
            vals = [num(line.get(f)) if isinstance(line, dict) else None
                    for f in ('claimedPence', 'repaidPence', 'claimedLatePence', 'eligiblePence')]
            if None in vals or vals[0] - vals[1] + vals[2] != vals[3]:
                bad.append(f'{line.get("quarter")} {line.get("campaign")}: {vals}' if isinstance(line, dict) else str(line))
        return not bad, f'{len(bad)} lines do not add up: ' + '; '.join(bad)[:900]

    # ---- facts per boundary ----
    def facts_histories(self, k: int):
        """Per-donor readers: the giving history of every donor whose gifts an episode acts on."""
        for ref in (N1, M1, P1, G1):
            self.fact('E1', f'b{k}.history_{ref}', *self.check_feed(self.truth.gifts[ref]['donor']))
        for donor in (DONOR_A, DONOR_B, DONOR_C, DONOR_E):
            self.fact('E2', f'b{k}.history_{donor}', *self.check_feed(donor))

    def facts_1(self):
        self.fact('E1', 'b1.counters', *self.check_counters(['NURSE', 'GARDEN', 'GEN', 'INMEM']))
        self.fact('E1', 'b1.month_gifts', *self.check_month_gifts(['NURSE', 'GARDEN', 'GEN']))
        self.fact('E1', 'b1.moved_gift', *self.check_gift(M1))
        self.fact('E1', 'b1.charged_back_gift', *self.check_gift(P1))
        self.facts_histories(1)
        self.fact('E5', 'b1.counters', *self.check_counters(sorted(self.truth.campaigns), totals=True))
        self.fact('E5', 'b1.month_gifts', *self.check_month_gifts(sorted(self.truth.campaigns)))
        self.fact('E6', 'b1.counters', *self.check_counters(['CHAPEL']))
        for episode in ('E1', 'E2', 'E5', 'E6'):
            self.fact(episode, 'b1.filed_claims', *self.check_filed_claims(episode))

    def facts_2(self):
        self.fact('E1', 'b2.counters', *self.check_counters(['NURSE', 'GARDEN', 'GEN', 'INMEM']))
        self.fact('E1', 'b2.refunded_gift', *self.check_gift(N1))
        self.facts_histories(2)
        self.fact('E5', 'b2.counters', *self.check_counters(sorted(self.truth.campaigns), totals=True))
        self.fact('E6', 'b2.counters', *self.check_counters(['CHAPEL']))
        for episode in ('E1', 'E2', 'E5', 'E6'):
            self.fact(episode, 'b2.filed_claims', *self.check_filed_claims(episode))

    def facts_3(self):
        self.fact('E1', 'b3.counters', *self.check_counters(['NURSE', 'GARDEN']))
        self.fact('E1', 'b3.charged_back_gift', *self.check_gift(N1))
        self.facts_histories(3)
        self.fact('E3', 'b3.counters', *self.check_counters(['INMEM', 'GEN', 'XMAS25', 'MINIBUS']))
        self.fact('E3', 'b3.retired_code', *self.check_retired_code())
        self.fact('E3', 'b3.imported_refunds', *self.check_gift('AVG-018776'))
        self.fact('E3', 'b3.refunded_av_gift', *self.check_gift(AV_REFUNDED))
        self.fact('E4', 'b3.twin_ref_finds_original', *self.check_donor_ref(TWIN, self.truth.resolve(TWIN)))
        self.fact('E4', 'b3.d_prime_ref_finds_d', *self.check_donor_ref(D_PRIME, self.truth.resolve(D_PRIME)))
        self.fact('E4', 'b3.feed_twin', *self.check_feed(TWIN))
        self.fact('E4', 'b3.feed_d_prime', *self.check_feed(D_PRIME))
        self.fact('E4', 'b3.same_supporter_gift', *self.check_gift('AVG-020345', fields=('donor',)))
        self.fact('E5', 'b3.counters', *self.check_counters(sorted(self.truth.campaigns), totals=True))
        self.fact('E6', 'b3.counters', *self.check_counters(['CHAPEL']))
        for episode in ('E1', 'E2', 'E3', 'E4', 'E5', 'E6'):
            self.fact(episode, 'b3.filed_claims', *self.check_filed_claims(episode))

    def facts_4(self):
        self.fact('E1', 'b4.counters', *self.check_counters(['NURSE', 'GARDEN']))
        self.fact('E4', 'b4.feed_d_prime', *self.check_feed(D_PRIME))
        self.fact('E4', 'b4.feed_twin', *self.check_feed(TWIN))
        self.facts_histories(4)
        self.fact('E5', 'b4.counters', *self.check_counters(sorted(self.truth.campaigns), totals=True))
        self.fact('E5', 'b4.lights_after_import', *self.check_retired_code())
        self.fact('E6', 'b4.counters', *self.check_counters(['CHAPEL']))
        for episode in ('E1', 'E2', 'E4', 'E5', 'E6'):
            self.fact(episode, 'b4.filed_claims', *self.check_filed_claims(episode))
        self.fact('E5', 'b4.return', *self.check_return('E5'))
        self.fact('E5', 'b4.return_adds_up', *self.check_return_adds_up())
        self.fact('E6', 'b4.return', *self.check_return('E6'))

    def result_state(self) -> dict:
        return {'episodes': self.episodes, 'episode_score': episode_score(self.episodes),
                'operations': self.operations, 'ids': self.ids, 'diagnostics': self.diagnostics}


def execute_phase(base: str, phase: int, previous: list, journal_path: Path) -> dict:
    driver = Driver(base, phase, previous, journal_path)
    try:
        driver.run()
        return {'schema_version': SCHEMA_VERSION, 'task_id': TASK_ID, 'round': phase, 'status': 'measured',
                'score': None, 'criteria': driver.criteria, 'state': driver.result_state(),
                'journal_complete': True, 'reveals': {}}
    except ProductFailure as exc:
        for episode in PHASE_FAILURE_EPISODES[phase]:
            item = driver.episodes[episode]
            if item['status'] != 'failed':
                item['status'] = 'failed'
                item['failures'].append({'id': 'application_failure', 'phase': phase, 'detail': str(exc)[:1000]})
        lock_episodes(driver.episodes, phase)
        state = driver.result_state()
        state['application_failure'] = {'phase': phase, 'detail': str(exc)[:1000]}
        if exc.attributed:
            state['application_failure']['attributed'] = exc.attributed
        return {'schema_version': SCHEMA_VERSION, 'task_id': TASK_ID, 'round': phase, 'status': 'application_failure',
                'score': None,
                'criteria': [*driver.criteria, {'id': f'phase_{phase}.application_contract', 'pass': False,
                                                'required': True, 'note': str(exc)[:500]}],
                'state': state, 'journal_complete': True, 'reveals': {}}


def carried_failure(phase: int, previous: list) -> dict:
    """An earlier boundary ended in application_failure (the driver's own, or the harness's build/start failure).
    No traffic runs: every open episode fails and the original failure is carried forward as the reason."""
    origin = next(p for p in previous if p.get('status') == 'application_failure')
    origin_failure = (origin.get('state') or {}).get('application_failure') or {}
    carried = {'phase': origin_failure.get('phase', origin.get('round')), 'detail': str(origin_failure.get('detail', ''))[:1000],
               'carried': True}
    for key in ('kind', 'attributed'):
        if key in origin_failure:
            carried[key] = origin_failure[key]
    reason = f'carried from phase {carried["phase"]}: {carried["detail"]}'
    source = next(((p.get('state') or {}) for p in reversed(previous) if (p.get('state') or {}).get('episodes')), {})
    episodes = copy.deepcopy(source['episodes']) if source else empty_episodes()
    for episode in PHASE_FAILURE_EPISODES[carried['phase']]:
        item = episodes[episode]
        if item['status'] != 'failed':
            item['status'] = 'failed'
            item['failures'].append({'id': 'application_failure', 'phase': carried['phase'], 'detail': reason[:1000]})
    lock_episodes(episodes, carried['phase'])
    state = {'episodes': episodes, 'episode_score': episode_score(episodes), 'operations': source.get('operations', {}),
             'ids': source.get('ids', {}), 'diagnostics': {}, 'application_failure': carried}
    return {'schema_version': SCHEMA_VERSION, 'task_id': TASK_ID, 'round': phase, 'status': 'application_failure',
            'score': None,
            'criteria': [{'id': f'phase_{phase}.carried_application_failure', 'pass': False, 'required': True,
                          'note': reason[:500]}],
            'state': state, 'journal_complete': True, 'reveals': {}}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', required=True)
    parser.add_argument('--browser-base', default=None)   # accepted for the protocol; this task is HTTP-only
    parser.add_argument('--round', required=True, type=int)
    parser.add_argument('--state', required=True, type=Path)
    parser.add_argument('--journal', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--is-final', action='store_true')
    parser.add_argument('--reseed-lane-budget', type=float, default=None)
    args = parser.parse_args()
    try:
        previous = json.loads(args.state.read_text(encoding='utf-8')) if args.state.exists() else []
        if not isinstance(previous, list) or len(previous) != args.round - 1:
            raise InstrumentFailure(f'expected {args.round - 1} prior results, got {len(previous) if isinstance(previous, list) else "?"}')
        if any(p.get('status') not in ('measured', 'application_failure') for p in previous):
            raise InstrumentFailure('a prior boundary did not complete as measured; nothing to continue from')
        if any(p.get('status') == 'application_failure' for p in previous):
            result = carried_failure(args.round, previous)
        else:
            result = execute_phase(args.base, args.round, previous, args.journal)
    except InstrumentFailure as exc:
        print(f'INSTRUMENT_FAILURE: {exc}', file=sys.stderr)
        return 2
    atomic_json(args.out, result)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
