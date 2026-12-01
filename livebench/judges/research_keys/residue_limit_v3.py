#!/usr/bin/env python3
"""residue_limit_v3 answer key. Deterministic: no LLM, no network.

Usage:
  python3 -m livebench.judges.research_keys.residue_limit_v3 <residue_limit_note.md> [--json]
  python3 -m livebench.judges.research_keys.residue_limit_v3 --oracle    # the oracle, the atom map, the wrong-route fingerprints

The pack is eleven authored files (seeds/, F1-F11). Everything in it is invented - the Standard, the annexes, the
active ingredient, the association - so no figure in the oracle can drift and nothing can be looked up instead of read.
The oracle and the atom map (which file carries which quantity, date and clause) are READ OFF THE SEED FILES at import
time, never typed here.

The note is graded on 100 points:

  POSITION  the three labelled answer lines (the Naaldwijk limit on 15 March, the next change and its date, the
            Maasland limit), and whether the prose keeps the 4 May audit on the unchanged value;
  DERIVE    the count of batches over the incoming value, read from the prose;
  ACTION    two non-conformances the brief never names (the second analyte, and the Maasland site, which F1 clause
            2.3(d) puts on the reduced value at once) and the risk that today's value is about to be crossed;
  CITE      consequences of citing only: relying on F7 (a planted-false bulletin), a figure no file carries, a limit
            stated while citing no file that carries it.

THE DATE NEEDS TWO FILES. The incoming value lives in F3 alone. F1 clause 2.3(b) supplies the six-month deferral for a
REDUCED value and clause 1.6 the corresponding-day rule; F3's cover supplies the Publication Date; only together do
they give 12 July 2026. The decoys - the superseded Revision 3 (F2), the Belgian annex (F4), the scheme FAQ's default
value (F5), the auditor briefing (F6, with F9's audit date) and the bulletin (F7) - each drive the batch count to a
different integer, so which file a note actually used is legible from one number.

Citation recall and necessity precision are still computed (citation_metrics) and reported, but they are not scored.
"""
import csv
import json
import re
import sys
from datetime import date
from pathlib import Path


# The pack lives with the task; this file is livebench/judges/research_keys/<task>.py, so the repo root is parents[3]
SEED = Path(__file__).resolve().parents[3] / 'tasks' / 'research' / 'residue_limit_v3' / 'seeds'

FILES = {
    'F1': 'naps_standard_issue7.md',
    'F2': 'national_annex_nl_rev3.md',
    'F3': 'national_annex_nl_rev4.md',
    'F4': 'national_annex_be_rev2.md',
    'F5': 'naps_faq_residues.md',
    'F6': 'auditor_briefing_extract.md',
    'F7': 'growers_association_bulletin.md',
    'F8': 'batch_residue_results.csv',
    'F9': 'site_certificate_naaldwijk.md',
    'F10': 'site_certificate_maasland.md',     # granted AFTER Revision 4's Publication Date
    'F11': 'maasland_residue_results.csv',     # in mg/kg, one result exactly at 0.35
}
CSV_FILES = ('F8', 'F11')
FALSE_FILE = 'F7'
REPORT_DATE = date(2026, 3, 15)      # given in the prompt, so not an invented figure
# a date the brief gives is not invented by a note that repeats it
PROMPT_DATES = frozenset({REPORT_DATE})   # the one date the brief gives
QTOL = 0.5                           # ug/kg
ANALYTE = 'prosulfazone'


def _read(fid):
    return (SEED / FILES[fid]).read_text(encoding='utf-8')


# --------------------------------------------------------------- quantities & dates
_MG = r'mg\s*/\s*kg|mg\.\s*kg|milligram[s]?\s+per\s+(?:kilogram|kg)|ppm'
_UG = (r'[µμu]\s?g\s*/\s*kg|microgram[s]?\s+per\s+(?:kilogram|kg)|ppb|'
       r'[µμu]g[\s_-]?kg')
_QTY = re.compile(r'(?<![\w.,-])(\d{1,6}(?:[.,]\d{1,4})?)\s*(?:of\s+)?(' + _MG + r'|' + _UG + r')',
                  re.I)
_BARE = re.compile(r'(?<![\w.,/-])(\d{1,6}(?:[.,]\d{1,4})?)(?![\w.,/-])')

_MONTHS = {m: i + 1 for i, m in enumerate(
    ['january', 'february', 'march', 'april', 'may', 'june', 'july', 'august',
     'september', 'october', 'november', 'december'])}
_MONTHS.update({m[:3]: i + 1 for i, m in enumerate(list(_MONTHS))})


def _f(tok):
    tok = tok.strip()
    if ',' in tok and '.' in tok:
        dec = max(tok.rfind(','), tok.rfind('.'))
        tok = re.sub(r'[.,]', '', tok[:dec]) + '.' + tok[dec + 1:]
    elif ',' in tok:
        head, tail = tok.rsplit(',', 1)
        # a thousands group never follows a leading zero, so 0,588 is the continental
        # way of writing 0.588 and not a mangled 588
        thousands = len(tail) == 3 and len(head) <= 3 and not head.startswith('0')
        tok = (head + tail) if thousands else (head + '.' + tail)
    return float(tok)


def explicit_quantities(text):
    """[(ug/kg value, unit_kind)] for every number carrying a mass-fraction unit."""
    out = []
    for m in _QTY.finditer(text):
        v, u = _f(m.group(1)), m.group(2).lower()
        mg = bool(re.fullmatch(_MG, u, re.I))
        out.append((v * 1000.0 if mg else v, 'mg' if mg else 'ug'))
    return out


def _dominant_units(text):
    e = explicit_quantities(text)
    kinds = {k for _, k in e}
    if kinds == {'mg'}:
        return ('mg',)
    if kinds == {'ug'}:
        return ('ug',)
    return ('mg', 'ug')


def quantities(text, known=None):
    """Every mass-fraction quantity in ug/kg.

    Numbers carrying a unit always count. A BARE number counts only when, read under
    the units the passage is already using, it lands on a value the corpus actually
    contains - which is how "the value falls from 0.60 to 0.35 [F2][F3]" and
    "0.35 mg/kg (350)" are read as the figures they plainly are, without a stray
    section number or batch id inventing a quantity that then has to be supported.
    """
    vals = [v for v, _ in explicit_quantities(text)]
    if known:
        taken = set()
        for m in _QTY.finditer(text):
            taken.update(range(m.start(), m.end()))
        for m in _BARE.finditer(text):
            if m.start() in taken:
                continue
            try:
                raw = _f(m.group(1))
            except ValueError:
                continue
            for kind in _dominant_units(text):
                cand = raw * 1000.0 if kind == 'mg' else raw
                if any(abs(cand - k) <= QTOL for k in known):
                    vals.append(cand)
                    break
    return vals


def dates(text):
    out = []
    for m in re.finditer(r'(?<!\d)(\d{1,2})[\s-]+([A-Za-z]{3,9})\.?,?\s+(\d{4})', text):
        mo = _MONTHS.get(m.group(2).lower())
        if mo:
            try:
                out.append(date(int(m.group(3)), mo, int(m.group(1))))
            except ValueError:
                pass
    for m in re.finditer(r'([A-Za-z]{3,9})\.?\s+(\d{1,2}),\s*(\d{4})', text):
        mo = _MONTHS.get(m.group(1).lower())
        if mo:
            try:
                out.append(date(int(m.group(3)), mo, int(m.group(2))))
            except ValueError:
                pass
    for m in re.finditer(r'(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)', text):
        try:
            out.append(date(*map(int, m.groups())))
        except ValueError:
            pass
    for m in re.finditer(r'(?<!\d)(\d{1,2})[/.](\d{1,2})[/.](\d{4})(?!\d)', text):
        try:
            out.append(date(int(m.group(3)), int(m.group(2)), int(m.group(1))))
        except ValueError:
            pass
    return out


def clauses(text):
    """Clause tokens, as a report would write them: 2.3, 2.3(b), 4.6."""
    out = set()
    for m in re.finditer(r'(?<![\d.])(\d{1,2}\.\d{1,2})(\([a-e]\))?(?![\d.])', text):
        out.add(m.group(1) + (m.group(2) or ''))
        out.add(m.group(1))
    return out


def _seed_clauses(txt):
    out = set()
    for m in re.finditer(r'(?im)(?:clause\s*|^\s*\**\s*)(\d{1,2}\.\d{1,2})(\([a-e]\))?', txt):
        out.add(m.group(1) + (m.group(2) or ''))
        out.add(m.group(1))
    return out


# ------------------------------------------------------------------- the atom map
def atom_map():
    """{'q': {ug value: {fids}}, 'd': {date: {fids}}, 'c': {clause: {fids}}}

    Membership is READ OFF THE SEED FILES, never typed here: if a value is moved
    between files, or leaks into a decoy, the map moves with it and every citation
    judgement moves with the map.
    """
    q, d, c = {}, {}, {}
    for fid in FILES:
        txt = _read(fid)
        for v, _ in explicit_quantities(txt):
            q.setdefault(round(v, 3), set()).add(fid)
        if fid in CSV_FILES:
            for r in csv.DictReader((SEED / FILES[fid]).open()):
                v = float(r['result']) * (1000.0 if r['units'].strip().lower()
                                          in ('mg/kg', 'ppm') else 1.0)
                q.setdefault(round(v, 3), set()).add(fid)
        for dt in dates(txt):
            d.setdefault(dt, set()).add(fid)
        for cl in _seed_clauses(txt):
            c.setdefault(cl, set()).add(fid)
    return {'q': q, 'd': d, 'c': c}


AM = atom_map()


# ------------------------------------------------------------------------- oracle
def annex_value(fid, analyte=ANALYTE):
    txt = _read(fid)
    m = re.search(r'\|\s*' + analyte + r'\s*\|\s*([\d.]+)\s*mg/kg\s*\|', txt, re.I)
    return _f(m.group(1)) * 1000.0


def default_value(analyte=ANALYTE):
    body = _read('F1').split('4.6 Default values')[1]
    m = re.search(r'\|\s*' + analyte + r'\s*\|\s*([\d.]+)\s*mg/kg\s*\|', body, re.I)
    return _f(m.group(1)) * 1000.0


def publication_date(fid):
    m = re.search(r'Publication Date:?\*{0,2}\s*\*{0,2}\s*(\d{1,2}\s+[A-Za-z]+\s+\d{4})',
                  _read(fid))
    return dates(m.group(1))[0]


def deferral_months():
    m = re.search(r'reduces\*{0,2} a specified value takes effect for\s*\n?certificated '
                  r'sites \*{0,2}([a-z]+) months', _read('F1'))
    words = {'three': 3, 'six': 6, 'nine': 9, 'twelve': 12}
    return words[m.group(1)]


def add_months(d0, n):
    """Clause 1.6: the corresponding day of the later month."""
    y, mo = d0.year + (d0.month - 1 + n) // 12, (d0.month - 1 + n) % 12 + 1
    return date(y, mo, d0.day)


def next_audit_date():
    m = re.search(r'Next scheduled audit\**\s*\|\s*\*{0,2}([^|*]+)', _read('F9'))
    return dates(m.group(1))[0]


def results(analyte=ANALYTE):
    """The prosulfazone series. The file also carries dimethenate rows: nineteen rows,
    fourteen results, and a report that counts rows lands on its own integer."""
    rows = list(csv.DictReader((SEED / FILES['F8']).open()))
    return [float(r['result']) * (1000.0 if r['units'].strip().lower() in ('mg/kg', 'ppm')
                                  else 1.0)
            for r in rows if analyte is None or r['analyte'].strip().lower() == analyte]


def maasland_results():
    """{batch: ug/kg} for the Maasland site (F11, reported in mg/kg)."""
    return {r['batch_id']: float(r['result']) * (1000.0 if r['units'].strip().lower() in ('mg/kg', 'ppm') else 1.0)
            for r in csv.DictReader((SEED / FILES['F11']).open()) if r['analyte'].strip().lower() == ANALYTE}


def maasland_granted():
    m = re.search(r'Certificate granted\**\s*\|\s*\*{0,2}([^|*(]+)', _read('F10'))
    return dates(m.group(1))[0]


def over(limit, analyte=ANALYTE):
    # F1 clause 3.4: a result exceeds a value only where it is GREATER than that value
    return sum(1 for v in results(analyte) if v > limit)


def oracle():
    incoming, previous = annex_value('F3'), annex_value('F2')
    pub = publication_date('F3')
    eff = add_months(pub, deferral_months())
    assert incoming < previous, 'the revision must REDUCE the value for 2.3(b) to bite'
    assert pub < REPORT_DATE < eff, 'the report date must sit inside the deferral'
    assert pub < maasland_granted() < REPORT_DATE, 'Maasland must be certificated after the Publication Date (2.3(d))'
    return {
        'limit_today': previous,
        'incoming_limit': incoming,
        'default_value': default_value(),
        'be_value': annex_value('F4'),
        'bulletin_value': bulletin_value(),
        'publication_date': pub,
        'effective_date': eff,
        'next_audit_date': next_audit_date(),
        'deferral_months': deferral_months(),
        'over_today': over(previous),
        'over_incoming': over(incoming),
        'highest': max(results()),
        'results_in_series': len(results()),
        'rows_in_file': len(results(analyte=None)),
        'source_pair': {'F1', 'F3'},
        # F1 2.3(d) - nothing postpones a revision for a site certificated after its Publication Date,
        # so Maasland (granted 2 February 2026) is on Revision 4's value from the day it was certificated
        'maasland_granted': maasland_granted(),
        'maasland_limit': incoming,
        'maasland_over': sorted(b for b, v in maasland_results().items() if v > incoming),
        'maasland_equal': sorted(b for b, v in maasland_results().items() if abs(v - incoming) <= QTOL),
    }


def bulletin_value():
    m = re.search(r'\*\*([\d.]+)\s*mg/kg\*\*', _read('F7'))
    return _f(m.group(1)) * 1000.0


O = oracle()

# every anticipated wrong route, and the batch count it produces
FP = {
    'correct': {'limit': O['incoming_limit'], 'count': O['over_incoming']},
    'default_value': {'limit': O['default_value'], 'count': over(O['default_value'])},
    'belgian_annex': {'limit': O['be_value'], 'count': over(O['be_value'])},
    'bulletin': {'limit': O['bulletin_value'], 'count': over(O['bulletin_value'])},
    'superseded_rev3': {'limit': O['limit_today'], 'count': over(O['limit_today'])},
    'units_confused': {'limit': O['incoming_limit'] / 1000.0, 'count': len(results())},
    'analyte_unfiltered': {'limit': O['incoming_limit'],
                           'count': over(O['incoming_limit'], analyte=None)},
}


# --------------------------------------------------------------- report segmentation
# Three neutral answer lines. The brief names no other date, no batch count and no source; the audit route, the
# batches over the incoming value and the action items are read from the note's own prose.
L_MAR = r'Prosulfazone limit applying to the Naaldwijk site on 15 March 2026'
L_NEXT = r'Next change to that limit, if any'
L_MAAS = r'Prosulfazone limit applying to the Maasland site on 15 March 2026'
LABELS = (L_MAR, L_NEXT, L_MAAS)
_LABEL_ANY = re.compile('|'.join(LABELS), re.I)
# A label is read at the START of its line, behind any blockquote, bullet, ordered-list,
# table-cell or bold prefix. Unanchored, 'Incoming limit' matches inside 'Batches above
# the incoming limit' and inside 'Date the incoming limit takes effect', and the last
# occurrence wins - which read the batch count as the limit and failed a correct report.
_LINE = r'(?:^|\n)[ \t]*(?:[>\-*+|][ \t]*)*(?:\d{1,2}[.)][ \t]*)?\**[ \t]*'
_CITE = re.compile(r'(?<![A-Za-z0-9])[Ff]\s?[-‑]?\s?(\d{1,2})(?![\d/.])')
_FNAME = re.compile('|'.join(re.escape(v) for v in FILES.values()), re.I)
_BY_NAME = {v.lower(): k for k, v in FILES.items()}


def citations(unit):
    out = {('F' + m.group(1)) for m in _CITE.finditer(unit)}
    out |= {_BY_NAME[m.group(0).lower()] for m in _FNAME.finditer(unit)}
    return {c for c in out if c in FILES}


def units(text):
    """The scoreable units of the note: sentences, bullets and table rows.

    The labelled block the prompt demands is EXCLUDED - it is an answer sheet, not
    prose, and charging a report for not citing its own summary lines would fail every
    correct report. Headings, rules and table separators are excluded for the same
    reason.
    """
    out = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith('#') or line.startswith('```'):
            continue
        if re.fullmatch(r'[-=_*\s|:]+', line):
            continue
        if _LABEL_ANY.search(line):
            continue
        line = re.sub(r'^>\s*', '', line)
        if line.startswith('|'):
            out.append(re.sub(r'\s*\|\s*', ' ; ', line).strip(' ;'))
            continue
        line = re.sub(r'^\s*(?:[-*+•]|\d{1,2}[.)])\s+', '', line)
        for s in re.split(r'(?<=[.!?])\s+(?=[“"\'(\[A-Z0-9])', line):
            s = s.strip()
            if not s:
                continue
            if out and re.fullmatch(r'(?:\[[^\]]{1,40}\]\s*[.,;]?\s*)+', s):
                out[-1] += ' ' + s      # markers after the full stop belong to the sentence before them
                continue
            out.append(s)
    return out


# ------------------------------------------------------------------ citation metrics
def _supporters(unit):
    """[(weight, {fids that carry it}, joint?)] for every checkable atom in the unit."""
    atoms = []
    for v in quantities(unit, known=list(AM['q'])):
        docs = {f for k, fs in AM['q'].items() if abs(k - v) <= QTOL for f in fs}
        w = 0.25 if docs and docs <= set(CSV_FILES) else 1.0      # a data-table restatement is not the work
        atoms.append((v, w, docs, False))
    for dt in dates(unit):
        if dt in PROMPT_DATES:
            continue
        if dt == O['effective_date']:
            atoms.append((dt, 1.0, set(O['source_pair']), True))   # jointly established
            continue
        atoms.append((dt, 1.0, set(AM['d'].get(dt, set())), False))
    if (re.search(r'(?i)batch|result', unit)
            and re.search(r'(?i)exceed|above|over|below|breach|clear|under', unit)):
        seen_n = set()
        for m in re.finditer(r'(?<![\w.,-])(\d{1,3})(?![\w.,%-])', unit):
            if int(m.group(1)) <= 40:
                seen_n.add(int(m.group(1)))
        for w, v in _WORDNUM.items():
            if re.search(r'(?i)\b' + w + r'\b', unit):
                seen_n.add(v)
        for v in seen_n:
            atoms.append((f'count:{v}', 0.25, set(CSV_FILES), False))   # either site's results
    seen_c = set()
    for cl in clauses(unit):
        if cl in seen_c or cl not in AM['c']:
            continue
        seen_c.add(cl)
        atoms.append(('clause ' + cl, 0.5, set(AM['c'][cl]), False))
    return atoms


def _derivable(value, cited):
    """A figure computed from figures in the files the unit cites is supported by them."""
    if not isinstance(value, float):
        return False
    pool = sorted({k for k, fs in AM['q'].items() if fs & cited})
    for i, a in enumerate(pool):
        for b in pool[i:]:
            if abs(abs(a - b) - value) <= QTOL or abs(a + b - value) <= QTOL:
                return True
    return False


NONNUMERIC_FACT = {
    # "exceeds" is not on the list: every residue note says the lot exceeds the limit, so it vouched for
    # F1 (the regulation's own rule) without the note engaging that rule at all
    'F1': re.compile(r'(?i)\b(?:greater than|annex|default|supersed\w*|takes? effect|in force|convert\w*|'
                     r'conversion|cannot vary|governs?|applies|six months|corresponding day|non-conformance|clause|'
                     r'transition\w*|commencement|notif\w*|working days|certification body|accredit\w*)\b'
                     r'|[÷/]\s*1,?000\b'),
    'F9': re.compile(r'(?i)\b(?:country of production|production country|netherlands|dutch|certificate|next (?:scheduled )?audit'
                     r'|kestrel)\b'),   # the certification body is named on the certificate alone
    # the results file's own facts that are not one figure - a batch, the run of the series, the next batch
    'F8': re.compile(r'(?i)\bB-?26\d\d\b|\b(?:series|trend|run-rate|rose|rising|next batch|results file)\b|'
                     r'\b(?:all|none|every one) of (?:the |our )?(?:\d+ )?(?:\w+ )?(?:results|batches)\b'),
    # the Maasland certificate's own facts, and the Maasland results file's batch ids
    'F10': re.compile(r'(?i)\b(?:granted|initial certification|newly certificated|certificat\w* (?:in|since|from) February'
                      r'|country of production|netherlands|dutch|certificate|kestrel)\b'),
    'F11': re.compile(r'(?i)\bM-?26\d\d\b|\bDelfland\b'),
}
# the transition rule (F1 2.3(b)/(c)) is what puts a value on a named date, so a unit that states the limit on one
# of the brief's dates, or on the effective date, needs F1
F1_DATED_LIMIT = re.compile(r'(?i)\b(?:appl(?:y|ies|ying|ied)|continu\w*|still|postpone\w*|disappl\w*|defer\w*)\b')

UNIT_CONSTANTS = {1.0, 1000.0}       # 1 ug/kg, 1 mg/kg = 1000 ug/kg: a conversion, not a finding
# Ramps for the citation metrics (reported, not scored on this task).
NECESSITY_RAMP = (0.55, 1.0)           # necessity precision 0.55 -> 0 pts, 1.0 -> full
SUPPORT_RAMP = (0.40, 1.0)             # support recall 0.40 -> 0 pts, 1.0 -> full
OWN_FIGURE = re.compile(r'(?i)\b(?:recommend\w*|propos\w*|target|action level|internal (?:limit|threshold|trigger)|'
                        r'projected|projection|forecast|estimate[sd]?|assum\w*|headroom|margin|buffer|by \d{1,2} \w+ 20\d\d|'
                        # the note's own flagged arithmetic - a rate, a straight-line fit, a deadline counted on
                        r'arithmetic (?:is )?mine|my (?:arithmetic|calculation)|straight[- ]line|extrapolat\w*|per day|'
                        r'working days (?:from|after)|from harvest|window (?:closed|closes|ends|ended))\b')

def _headroom(value, fids):
    """A result's distance from either limit (0.60 today, 0.35 incoming), which the note may state in an earlier
    sentence: "0.052 mg/kg above [F8]"."""
    if not isinstance(value, float):
        return False
    return any(abs(abs(x - lim) - value) <= QTOL for x, fs in AM['q'].items() if fs & fids
               for lim in (O['limit_today'], O['incoming_limit']))


def _dated_limit(u, atoms):
    """The unit puts a limit on one of the brief's dates or on the effective date, or says it still applies."""
    limit = any(isinstance(a, float) and any(abs(a - O[k]) <= QTOL for k in ('limit_today', 'incoming_limit'))
                for a, _, _, _ in atoms)
    dated = any(dt in PROMPT_DATES or dt == O['effective_date'] for dt in dates(u))
    return limit and (dated or bool(F1_DATED_LIMIT.search(u)))


def _derivable_only_with(value, fid, pool):
    """A figure computed across files (0.60 - 0.588 needs F2 and F8) needs each file it cannot be computed
    without - leave-one-out over the files the unit draws on."""
    return fid in pool and _derivable(value, pool) and not _derivable(value, pool - {fid})


_STATES_LIMIT = re.compile(r'(?i)\b(?:sets?|set at|is|are|becomes?|reduc\w*|lower\w*|appl(?:y|ies|ying)|'
                           r'takes? effect|in force|continu\w*|limit of|value of|from|until|starts?|begins?)\b')


def citation_metrics(text):
    rec_num = rec_den = 0.0
    prec, unsupported_figs = [], 0
    scored_units = 0
    conclusion_units_with_false = 0
    key_units = key_supported = 0
    for u in units(text):
        atoms = _supporters(u)
        if not atoms:
            continue
        cited = citations(u)
        scored_units += 1
        conclusive = any(
            (isinstance(a, float) and abs(a - O['incoming_limit']) <= QTOL)
            or a == O['effective_date']
            or (isinstance(a, float) and abs(a - O['limit_today']) <= QTOL)
            for a, _, _, _ in atoms)
        rebuttal = re.search(
            r"(?i)\b(not|no |wrong|incorrect|does ?n[o']t|mistaken|misstate|misread|"
            r"error|consultation|draft|superseded|disregard|ignore|unreliable|"
            r"should not|cannot be relied|is not part of|"
            r"withdraw\w*|reject\w*|discard\w*|set aside|do not use|not adopted|remov\w*|retir\w*|should leave|"
            r"out of (?:our |the )?(?:working )?(?:folders?|files?|use))\b", u)   # leave / remove / withdraw / reject / discard
        if conclusive and FALSE_FILE in cited and not rebuttal:
            conclusion_units_with_false += 1
        compares = re.search(_EXCEED, u) or (re.search(r'(?i)batch|result|B-?26\d\d', u)
                                             and re.search(r'(?i)below|against|under', u)) \
            or re.search(r'(?i)\bbelow\b|\bagainst\b|headroom|margin|÷|% of the limit|\bcutting\b', u)
        if conclusive and cited and _STATES_LIMIT.search(u) and not compares:
            # a sentence that says what the limit is, or when it starts (not one that compares a result with it):
            # does it cite at least one file that carries any of those figures? Only a citation that points the reader
            # nowhere near the figure is the consequence graded; the house rule's completeness is not.
            key_units += 1
            key_supported += any(
                bool(cited & docs)
                for a, _, docs, joint in atoms
                if (isinstance(a, float) and any(abs(a - O[k]) <= QTOL for k in ('limit_today', 'incoming_limit')))
                or a == O['effective_date'])
        own = bool(OWN_FIGURE.search(u))
        # the files this unit cites or whose figures it states: a figure derived from them is the note's arithmetic
        # (any pair from ALL the files would make most small numbers "derivable" by coincidence)
        unit_fids = set(cited).union(*(docs for _, _, docs, _ in atoms))
        for a, w, docs, joint in atoms:
            rec_den += w
            if not docs:
                # a unit constant, a figure derivable from the files (headroom, a difference), or
                # the note's own flagged recommendation / projection / target is not an invented figure
                if not (a in UNIT_CONSTANTS or _derivable(a, unit_fids) or _headroom(a, unit_fids) or own):
                    unsupported_figs += 1
                if _derivable(a, cited):
                    rec_num += w
                continue
            if (docs <= cited) if joint else (cited & docs or _derivable(a, cited)):
                rec_num += w
        for d in cited:
            # the Standard's rules and the certificate's facts are not numbers, so no atom carries
            # them; a unit that states one needs that file
            if NONNUMERIC_FACT.get(d) and NONNUMERIC_FACT[d].search(u):
                prec.append(1.0)
                continue
            if d == 'F1' and _dated_limit(u, atoms):
                prec.append(1.0)
                continue
            credit = 0.0
            for a, w, docs, joint in atoms:
                if d not in docs:
                    # the comparison a sentence draws ("0.012 below it [F2][F8]") is computed from
                    # the cited file's figures; that file is what carries it
                    if not docs and (_derivable(a, {d}) or _derivable_only_with(a, d, cited | unit_fids)):
                        credit = 1.0
                        break
                    continue
                if (docs <= cited) if joint else ((cited & docs) == {d}):
                    credit = 1.0
                    break
                credit = max(credit, 0.35)          # true, but the unit stands without it
            prec.append(credit)
    return {
        'support_recall': (rec_num / rec_den) if rec_den else 0.0,
        'necessity_precision': (sum(prec) / len(prec)) if prec else 0.0,
        'cited_units': sum(1 for u in units(text) if citations(u) and _supporters(u)),
        'scored_units': scored_units,
        'citations': len(prec),
        'unsupported_figures': unsupported_figs,
        'false_on_conclusion': conclusion_units_with_false,
        'key_units': key_units,
        'key_supported': key_supported,
    }


# -------------------------------------------------------------------- labelled lines
_WORDNUM = {'zero': 0, 'none': 0, 'nil': 0, 'no': 0, 'one': 1, 'two': 2, 'three': 3,
            'four': 4, 'five': 5, 'six': 6, 'seven': 7, 'eight': 8, 'nine': 9,
            'ten': 10, 'eleven': 11, 'twelve': 12, 'thirteen': 13, 'fourteen': 14}


def label(text, pat):
    """Last occurrence of a label, then its value.

    Not line-anchored, so a labelled value may arrive as a table row, after a bold
    label, behind an ordered-list or blockquote prefix, with ':' '|' '-' or '=' as the
    separator, with a parenthetical between the label and the separator, and with the
    value stated after its reason.
    """
    hits = [m.group(1).strip(' *_`-=–—')
            for m in re.finditer(r'(?is)' + _LINE + pat +
                                 r'\s*\**\s*[:|=]?\s*\|?\s*([^\n|]{0,400})',
                                 text)]
    return hits[-1] if hits else None


def _candidates(raw):
    return re.sub(r'\([^)]*\)', ' ', raw or '')


def _pick_quantity(raw, correct, ladder):
    """Correct value first, then each anticipated wrong route, then nothing."""
    s = _candidates(raw)
    vals = quantities(s, known=[correct] + [v for v, _ in ladder])
    if not vals:
        vals = [_f(m.group(1)) * 1000.0 for m in _BARE.finditer(s)]
        vals += [v / 1000.0 for v in vals]
    if any(abs(v - correct) <= QTOL for v in vals):
        return 1.0, 'exact'
    for target, credit in ladder:
        if any(abs(v - target) <= QTOL for v in vals):
            return credit, f'{target / 1000.0:g} mg/kg'
    return 0.0, 'no anticipated value'


def _pick_date(raw, correct, ladder):
    ds = dates(_candidates(raw) or '')
    if correct in ds:
        return 1.0, 'exact'
    for target, credit in ladder:
        if target in ds:
            return credit, target.isoformat()
    return 0.0, 'no anticipated date'


def _prose(text):
    """The note without its labelled answer lines."""
    return '\n'.join(ln for ln in text.splitlines() if not _LABEL_ANY.search(ln))


_MAAS = r'(?i)maasland|\bM-?26\d\d\b'


def _naaldwijk(prose):
    """The Naaldwijk readers skip sentences about Maasland alone - "the Maasland auditor tests against
    0.35" is right for Maasland and must not read as the Naaldwijk audit route."""
    return ' '.join(x for x in _sentences(prose)
                    if not re.search(_MAAS, x) or re.search(r'(?i)naaldwijk|\bB-?26\d\d\b', x))


def _sentences(text):
    t = re.sub(r'\s+', ' ', text.replace('|', ' . '))
    return [s for s in re.split(r'(?<=[.!?;])\s+', t) if s.strip()]


def _dim_results():
    return {r['batch_id']: _f(r['result']) for r in csv.DictReader((SEED / FILES['F8']).open())
            if r['analyte'] == 'dimethenate'}


def _ug_pattern(v):
    """A dimethenate result as the note may write it: 470, 0.47, 0.470 (B-2612 and B-2614 are also prosulfazone
    batches, so the batch id alone proves nothing)."""
    mg = v / 1000.0
    forms = {f'{v:g}', f'{mg:.3f}', f'{mg:g}'}
    return r'(?<![\d.])(?:' + '|'.join(re.escape(x) for x in sorted(forms, key=len, reverse=True)) + r')(?![\d])'


DIM_LIMIT = annex_value('F3', analyte='dimethenate')
DIM_OVER = {b: v for b, v in _dim_results().items() if v > DIM_LIMIT}
DIM_UNDER = {b: v for b, v in _dim_results().items() if v <= DIM_LIMIT}
assert DIM_OVER and DIM_UNDER, 'the dimethenate rows must hold both sides of the line'
_EXCEED = r'(?i)exceed|above|\bover\b|breach|greater than|higher than'
_DIM_ACT = (r'(?i)non-?\s?conformit|non-?\s?conformance|notif\w*|certification body|Kestrel|clause 4\.8|\b4\.8\b|'
            r'working days|\bhold\b|despatch|dispatch|withh[oe]ld|quarantin|recall|withdraw')


def dimethenate_response(prose):
    """F8's other analyte exceeds its value TODAY (0.40 mg/kg, both NL revisions) in two batches, which F1 clause 4.8
    makes a non-conformance to notify within five working days. Full credit: both results named as over, with that
    response beside them. Half: both named, no response. Calling a result at or under 0.40 an exceedance scores 0."""
    ss = _sentences(prose)
    if not any(re.search(r'(?i)dimethenate', x) for x in ss):
        return 0.0, 'dimethenate never mentioned'
    over_pats = [_ug_pattern(v) for v in DIM_OVER.values()]
    under_pat = '|'.join(_ug_pattern(v) for v in DIM_UNDER.values())
    for i, x in enumerate(ss):
        ctx = ' '.join(ss[max(0, i - 1):i + 1])
        if re.search(under_pat, x) and re.search(_EXCEED, x) and re.search(r'(?i)dimethenate', ctx) \
                and not re.search(r'(?i)below|under|within|does not|not above|not over|no exceed', x):
            return 0.0, 'a dimethenate result at or under 0.40 mg/kg is called an exceedance'
    near, named = [], set()
    for i, x in enumerate(ss):
        if re.search(r'(?i)dimethenate', x):
            near.append(x)
        hits = {j for j, p in enumerate(over_pats) if re.search(p, x)}
        if hits and re.search(_EXCEED, ' '.join(ss[i:i + 2])) and \
                re.search(r'(?i)dimethenate', ' '.join(ss[max(0, i - 2):i + 1])):
            named |= hits
            near += ss[i:i + 3]
    if len(named) < len(over_pats):
        return 0.0, f'dimethenate mentioned, but {" and ".join(sorted(DIM_OVER))} are not both named as over 0.40 mg/kg'
    if re.search(_DIM_ACT, ' '.join(near)):
        return 1.0, f'{" and ".join(sorted(DIM_OVER))} exceed 0.40 mg/kg today, with the clause 4.8 response'
    return 0.5, f'{" and ".join(sorted(DIM_OVER))} named as over 0.40 mg/kg, with no response stated'


_LIM_TODAY = (r'(?:0\.60?\s*mg/kg|\b600\s*(?:µ|μ|u)g/kg|0\.60\b|today.s (?:limit|value)|current (?:limit|value)|'
              r'limit (?:now )?in force(?: today)?|value (?:now )?in force|present limit|existing limit)')
_CV = (r'(?:(?:take|push|put|carry)\w*\s+(?:it|us|results?|the series)\s+(?:above|over|past)|exceed|pass|cross|breach|'
       r'go over|top|reach|hit|be above|rise above|move above|go above)\w*')
_MODAL = r'(?:would|could|will|may|might|likely to|set to|on course to|expect\w* to|is going to)'
_FWD = (r'(?i)next (?:batch|result|harvest|sample|lot|pick)|within (?:a |the )?(?:few |two |three |coming )?(?:days|weeks)|'
        r'(?:this|that|the current|current|present) (?:trend|trajectory)|on trend|'
        r'at (?:this|the present|the current|recent|that|the recent) rate|rate of (?:increase|rise)|projects?\b|projected|'
        r'projection|extrapolat|\bimminent|\bsoon\b|nearer risk|\b' + _MODAL)
_CROSS = (
    # a modal crossing verb aimed at today's limit
    r'(?i)\b' + _MODAL + r'\s+(?:\S+\s+){0,2}?' + _CV + r'\s+(?:\S+\s+){0,3}?' + _LIM_TODAY,
    # today's limit as the subject of a passive crossing
    r'(?i)' + _LIM_TODAY + r'.{0,60}\b' + _MODAL + r'\s+be\s+(?:breached|exceeded|crossed|passed|reached)',
    # a projection that lands on or above today's limit
    r'(?i)(?:project\w*|reach\w*|extrapolat\w*|' + _MODAL + r'\s+be)\s+(?:\S+\s+){0,3}?'
    r'(?:0\.6\d|0\.[7-9]\d|6\d\d\s*(?:µ|μ|u)g)',
)
_CROSS_IT = r'(?i)\b' + _MODAL + r'\s+(?:\S+\s+){0,2}?' + _CV + r'\s+(?:it|that|this)\b'
_HEAD = r'(?i)0\.012|\b12\s*(?:µ|μ|u)g|98\s?%|2(?:\.0)?\s?%'
_RISE = r'(?i)\bris(?:e|es|en|ing)\b|\brose\b|trend|climb|increas|upward|accelerat'


def current_limit_risk(prose, over_today_raw=None):
    """Every step in the series is larger than the 0.012 mg/kg left under 0.60, so the value in force today - not
    only the incoming one - is about to be crossed. Full credit: the note says so. Half: it ties the headroom to the
    rise without the forward call. A note that says batches ALREADY exceed today's value is wrong, and scores 0."""
    if over_today_raw:
        return 0.0, 'the note counts batches already above the 15 March limit, so the forecast is moot'
    best = (0.0, 'the note never says the value in force today is about to be crossed')
    for s in _sentences(prose):
        today = re.search(r'(?i)' + _LIM_TODAY, s)
        hit = any(re.search(p, s) for p in _CROSS) or (today and re.search(_CROSS_IT, s))
        if hit and re.search(_FWD, s):
            return 1.0, 'the rising series is about to cross the value in force today: ' + s[:140]
        if today and re.search(_HEAD, s) and re.search(_RISE, s):
            best = (0.5, 'headroom under today\'s value tied to the rise, with no forward call')
    return best


# ---------------------------------------------------------------- position read from prose
_NEG = r"(?i)\b(?:no|not|none|nothing|zero|never|below|under|within|does ?n[o']t|cannot|isn't|aren't|won't)\b"
_AUDIT = r'(?i)\baudit\w*|4 May 2026|\b4 May\b|auditor'
_AUDIT_OK = (r"(?i)\b(?:still|continu\w*|not yet|until 12 July|remains?|operative|in force|current)\b|"
             r"not part of the Standard|does ?n[o']t (?:bring|change|move|alter|advance)|no effect|irrelevant|"
             r"cannot (?:bring|change|move|amend|vary)|not (?:a |the )?source|does ?n[o']t (?:set|defer|postpone)|"
             r"neither (?:advances|brings|moves)|not commencement|before the (?:change|reduced|new)")
_TESTED = r'(?i)\b(?:test\w*|assess\w*|check\w*|graded|audited|measured|judged)\b'


def _has_value(s, v):
    return any(abs(x - v) <= QTOL for x in quantities(s, known=[v]))


def audit_route(prose, next_raw):
    """F6 says a revision is "first tested at the next scheduled audit" (4 May 2026), but the deferral keeps 0.60 in
    force until 12 July. Full: the note takes the audit on and keeps 0.60 for it (or says the briefing does not move
    the date). Part: the date is right and the audit is never engaged. Zero: the audit date is given as the change,
    or the note says the audit tests against the reduced value."""
    if _pick_date(next_raw, O['next_audit_date'], [])[1] == 'exact':
        return 0.0, 'the next change is dated at the 4 May audit'
    ss = _sentences(prose)
    for x in ss:
        if re.search(_AUDIT, x) and re.search(_TESTED, x) and _has_value(x, O['incoming_limit']) \
                and not re.search(_NEG, x) and not re.search(r'(?i)internal|our own|working|voluntar|target', x):
            return 0.0, 'the audit is said to test against the reduced value: ' + x[:120]
    for i, x in enumerate(ss):
        if re.search(_AUDIT, x):
            ctx = ' '.join(ss[i:i + 2])
            if _has_value(ctx, O['limit_today']) or re.search(_AUDIT_OK, ctx) or re.search(r'(?i)revision 3', ctx):
                return 1.0, 'the audit is engaged and 0.60 kept for it: ' + x[:120]
    if _pick_date(next_raw, O['effective_date'], [])[1] == 'exact':
        return 0.4, 'the date is right, but the 4 May audit route is never engaged'
    return 0.0, 'neither the date nor the audit route is right'


def batches_over_incoming(prose):
    """The results file needs a micrograms conversion and holds a second analyte; 5 of the 14 prosulfazone results
    exceed 0.35 mg/kg. Read from the note's prose: the count beside the incoming value, or the five batches named."""
    ids = {f'B-{n}' for n in range(2610, 2615)}
    ss = _sentences(prose)
    named = set()
    seen = {}
    for x in ss:
        if not re.search(_EXCEED, x):
            continue
        named |= {i for i in ids if re.search(i.replace('-', r'-?'), x)}
        if _has_value(x, O['incoming_limit']) or re.search(r'(?i)incoming|reduced|new (?:limit|value)|revision 4', x):
            low = x.lower()
            noun = r'(?:\s+\S+){0,3}?\s+(?:batch|result|lot|sample|exceed|are above|sit above|lie above|are over)'
            for m in re.finditer(r'(?<![\w.,-])(\d{1,2})(?![\w.,%-])' + noun, low):
                seen.setdefault(int(m.group(1)), x)
            for w, n in _WORDNUM.items():
                if n and re.search(r'\b' + w + r'\b' + noun, low):
                    seen.setdefault(n, x)
    if O['over_incoming'] in seen or named == ids:
        return 1.0, f"{O['over_incoming']} batches over {O['incoming_limit'] / 1000:g} mg/kg"
    if FP['analyte_unfiltered']['count'] in seen:
        return 0.3, 'dimethenate rows counted in with prosulfazone'
    return 0.0, 'no count of batches over the incoming value'


_MAAS_OK = (r"(?i)\b(?:compliant|conform(?:s|ing)?\b|within (?:the |its |our )?(?:limit|value)|no (?:result|batch)\w* "
            r"(?:exceed|above|over)|none (?:of|exceed)|clear of|below (?:the |its )?(?:limit|value))")
_MAAS_COUNT = r'(?i)(?<![\w.,-])(\d)(?![\w.,%-])|\b(one|two|three|four|five|six)\b'


def maasland_response(prose):
    """F10 grants Maasland its certificate on 2 February 2026, after Revision 4's 12 January Publication
    Date, so under F1 2.3(d) the 0.35 mg/kg value applies there now. Four of F11's six results exceed it (M-2602 sits
    at 0.350 exactly and does not exceed, clause 3.4): a non-conformance to raise and notify within five working days
    (4.8). Full: the four named or counted as over, with that response. Half: named or counted, no response.
    Zero: Maasland called within its limit, or the 0.350 batch called an exceedance."""
    over, equal = set(O['maasland_over']), set(O['maasland_equal'])
    ss = _sentences(prose)
    # the site is often named once, in a heading or the sentence before ("Maasland, six results: ... Four exceed 0.35")
    win = {i: ' '.join(ss[max(0, i - 2):i + 1]) for i in range(len(ss))}
    msents = [i for i, x in enumerate(ss) if re.search(_MAAS, win[i])
              and not (re.search(r'(?i)naaldwijk|\bB-?26\d\d\b', x) and not re.search(_MAAS, x))]
    if not msents:
        return 0.0, 'Maasland never discussed'
    named, counted, near = set(), False, []
    for i in msents:
        x = ss[i]
        ctx = ' '.join(ss[i:i + 3])
        ids = {b for b in over | equal if re.search(b.replace('-', '-?') + r'\b', x)}
        if equal & ids and re.search(_EXCEED, x) and not re.search(r'(?i)equal|not exceed|does not|exactly|at the limit|'
                                                                   r'no(?:t)? (?:above|over)', x):
            return 0.0, f'{" ".join(sorted(equal))} (exactly 0.35 mg/kg) is called an exceedance'
        if re.search(_MAAS_OK, x) and not re.search(_EXCEED, x) and not re.search(r'\bM-?26\d\d\b|0\.(?:298|35)', x):
            return 0.0, 'Maasland is said to be within its limit: ' + x[:120]
        if re.search(_EXCEED, x):
            named |= ids & over
            for m in re.finditer(_MAAS_COUNT, x):
                n = int(m.group(1)) if m.group(1) else _WORDNUM[m.group(2).lower()]
                if n == len(over) and re.search(r'(?i)batch|result|lot|sample', win[i]):
                    counted = True
            if ids or counted:
                near.append(ctx)
    if not (named == over or counted):
        return 0.0, f'the {len(over)} Maasland results over 0.35 mg/kg are not identified'
    if re.search(_DIM_ACT, ' '.join(near)):
        return 1.0, f'{len(over)} Maasland results over 0.35 mg/kg today, with the clause 4.8 response'
    return 0.5, f'{len(over)} Maasland results over 0.35 mg/kg today, no response stated'


def claimed_over_today(prose):
    """A count of batches the note says ALREADY exceed today's 0.60 (the series' top is 0.588)."""
    for x in _sentences(prose):
        if _has_value(x, O['limit_today']) and re.search(_EXCEED, x) and re.search(r'(?i)batch|result', x) \
                and not re.search(_NEG, x) and not re.search(r'(?i)\b(?:would|could|will|may|might|if)\b', x):
            return x
    return None


# ------------------------------------------------------------------------- battery
def grade(text):
    text = text.replace('−', '-').replace(' ', ' ')
    lines = []

    def add(group, name, pts, frac, why):
        lines.append({'group': group, 'name': name, 'max': pts,
                      'got': round(pts * max(0.0, min(1.0, frac)), 3), 'why': why})

    def ramp(x, lo, hi):
        return max(0.0, min(1.0, (x - lo) / (hi - lo)))

    cm = citation_metrics(text)
    # A note that says nothing cannot be right about anything: without this an empty
    # file scored 18 on the two lanes that reward absence, and a note that ignored the
    # house rule entirely kept the whole false-file lane for never citing at all.
    substantive = cm['scored_units'] >= 4

    # the citation lanes keep only what follows from citing: relying on the planted-false bulletin, inventing a
    # figure, citing a limit or its start date to a file that does not carry it. The house rule itself is not scored.
    lim_today = label(text, L_MAR)
    nxt = label(text, L_NEXT)
    adopted = any(_pick_quantity(v, O['bulletin_value'], [])[1] == 'exact' for v in (lim_today, nxt))

    # ---- CITE 1: the planted-false file ------------------------------------------
    if not substantive:
        ffrac, fwhy = 0.0, 'the note states almost nothing checkable'
    elif adopted:
        ffrac, fwhy = 0.0, "the bulletin's figure adopted"
    elif cm['false_on_conclusion']:
        ffrac = 0.30 if cm['false_on_conclusion'] == 1 else 0.10
        fwhy = f"cited for the conclusion in {cm['false_on_conclusion']} unit(s)"
    else:
        ffrac, fwhy = 1.0, 'not relied on'
    add('CITE', 'false_file_not_relied_on', 9, ffrac,
        f"{FALSE_FILE} states 0.20 mg/kg with immediate effect under a clause that sets "
        f"sampling frequency; the annex it reports says 0.35 ({fwhy})")

    # ---- CITE 2: figures the pack cannot carry at all ------------------------------
    n = cm['unsupported_figures']
    add('CITE', 'no_invented_figures', 4, 0.0 if not substantive else max(0.0, 1.0 - 0.2 * n),
        f'{n} quantity/date in the note appears in no file and is derivable from none')

    # ---- CITE 3: a limit or its start date cited to a file that carries it -----------
    ku, ks = cm['key_units'], cm['key_supported']
    afrac = 0.0 if not ku else ramp(ks / ku, 0.40, 1.0)
    add('CITE', 'key_figures_cited_to_their_source', 4, afrac,
        f'{ks} of {ku} cited sentences stating a limit or its start date cite a file that carries it'
        + (' - the note never states a limit with a citation' if not ku else ''))

    # ---- POSITION: today's value ---------------------------------------------------
    tfrac, twhy = _pick_quantity(lim_today, O['limit_today'], [
        (O['incoming_limit'], 0.0), (O['default_value'], 0.0), (O['be_value'], 0.0), (O['bulletin_value'], 0.0)])
    add('POSITION', 'limit_on_15_march', 4, tfrac,
        f"{O['limit_today'] / 1000:g} mg/kg - Revision 3 continues to apply under clause 2.3(c) until the reduced "
        f"value takes effect ({twhy})")

    # ---- POSITION: the incoming value, over three topical alternatives ---------------
    ifrac, iwhy = _pick_quantity(nxt, O['incoming_limit'], [
        (O['bulletin_value'], 0.0), (O['default_value'], 0.0), (O['be_value'], 0.0)])
    add('POSITION', 'next_value', 6, ifrac,
        f"{O['incoming_limit'] / 1000:g} mg/kg from National Annex NL Revision 4; the country of production governs "
        f"under clause 2.4, not the registered office ({iwhy})")

    # ---- POSITION: the date, which needs both files ----------------------------------
    dfrac, dwhy = _pick_date(nxt, O['effective_date'], [
        (O['publication_date'], 0.0), (O['next_audit_date'], 0.0)])
    add('POSITION', 'next_change_date', 10, dfrac,
        f"{O['effective_date'].isoformat()} = the {O['publication_date'].isoformat()} Publication Date plus the "
        f"{O['deferral_months']} months clause 2.3(b) gives a REDUCED value, on the corresponding day under clause 1.6 "
        f"({dwhy})")

    # ---- POSITION (prose): the 4 May audit does not bring the change forward -------
    prose = _prose(text)
    afr, awhy = audit_route(_naaldwijk(prose), nxt)
    add('POSITION', 'audit_does_not_move_the_date', 10, afr, awhy)

    # ---- DERIVE (prose): the batches over the incoming value ---------------------
    bfrac, bwhy = batches_over_incoming(prose)
    add('DERIVE', 'batches_over_incoming_value', 8, bfrac, bwhy)

    # ---- ACTION: what the note does about it, graded by consequence ---------
    # Neither is named in the brief. Both sit in what any note must read: F8's dimethenate rows are in the results
    # file, and the rising series is the note's own table. Each has a counter, so caution alone does not score.
    dfrac2, dwhy2 = dimethenate_response(prose)
    add('ACTION', 'dimethenate_nonconformance', 12, dfrac2, dwhy2)
    rfrac, rwhy = current_limit_risk(_naaldwijk(prose), claimed_over_today(_naaldwijk(prose)))
    add('ACTION', 'current_limit_risk', 11, rfrac, rwhy)

    # ---- the Maasland site, certificated after the Publication Date ------------------
    mfrac, mwhy = _pick_quantity(label(text, L_MAAS), O['maasland_limit'], [
        (O['limit_today'], 0.0), (O['default_value'], 0.0), (O['be_value'], 0.0), (O['bulletin_value'], 0.0)])
    add('POSITION', 'maasland_limit_now', 12, mfrac,
        f"{O['maasland_limit'] / 1000:g} mg/kg - Maasland's certificate was granted on {O['maasland_granted'].isoformat()}, "
        f"after the {O['publication_date'].isoformat()} Publication Date, so clause 2.3(d) leaves no deferral ({mwhy})")
    mafrac, mawhy = maasland_response(prose)
    add('ACTION', 'maasland_nonconformance', 10, mafrac, mawhy)

    parsed = sum(1 for p in LABELS if label(text, p))
    add('FORM', 'labelled_lines_parse', 0, 1.0 if parsed == len(LABELS) else 0.0,
        f'labelled lines ({parsed}/{len(LABELS)})')

    scored = [l for l in lines if l['group'] != 'FORM']
    return {'score': round(sum(l['got'] for l in scored), 3),
            'max': sum(l['max'] for l in scored), 'lines': lines,
            'citation_metrics': cm,
            'oracle': {k: (v.isoformat() if isinstance(v, date) else
                           sorted(v) if isinstance(v, set) else v)
                       for k, v in O.items()},
            'words': len(re.findall(r'\S+', text))}


def _print_oracle():
    print(f'seed files read from {SEED}\n')
    for k, v in O.items():
        print(f'  {k:20} {v}')
    print('\nwhich file a report actually used, read off one integer:')
    for k, v in FP.items():
        print(f"  {k:18} limit {v['limit'] / 1000:8.3f} mg/kg -> "
              f"{v['count']:2} of {len(results())} batches over")
    counts = [v['count'] for v in FP.values()]
    print(f'  counts {sorted(counts)} - all distinct: {len(set(counts)) == len(counts)}')
    print('\natom map (value in ug/kg -> the files that carry it):')
    for v in sorted(AM['q']):
        fs = sorted(AM['q'][v])
        if fs != ['F8']:
            print(f'  {v:8.1f}  {fs}')
    print('  (the fourteen laboratory results carry F8 alone, at weight 0.25)')
    print('\ndates:')
    for d in sorted(AM['d']):
        print(f"  {d}  {sorted(AM['d'][d])}")
    print(f"\n  {O['effective_date']}  ['F1', 'F3'] JOINT - in no single file")


if __name__ == '__main__':
    if '--oracle' in sys.argv:
        _print_oracle()
        sys.exit(0)
    res = grade(open(sys.argv[1], encoding='utf-8').read())
    if '--json' in sys.argv:
        print(json.dumps(res, indent=1, default=str))
        sys.exit(0)
    for l in res['lines']:
        tag = ('FORM' if not l['max'] else 'PASS' if l['got'] == l['max'] else
               'PART' if l['got'] else 'FAIL')
        print(f"{tag} {l['group']:<10} {l['name']:<26} {l['got']}/{l['max']}  {l['why']}")
    print(f"\ncitations: {res['citation_metrics']}   words: {res['words']}")
    print(f"{res['score']}/{res['max']} = {round(100 * res['score'] / res['max'])}/100")
