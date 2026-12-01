"""COLDCHAIN simulation: the loggers' readings (deterministic from the plan), the truth per consignment, and how Jo reads
coldcheck's printout.

Readings: every logger records every 10 minutes all day. Where a logger physically is: TL-V1 always in V1; the V2 and V3
loggers swap vans the evening before SWAP_DAY (header 'asset' fields are NOT updated: the engineer moved them, nothing
else); the V3 logger reports in Fahrenheit from FAHRENHEIT_FROM (header unit=F). V1's logger stops uploading at
SILENT_FROM; everything it stored lands with the turn-4 drop. A reading at hh:mm stands for [hh:mm, hh:mm+10).

Truth: a consignment is on its van from LOAD_TIME until it is delivered; its exposure is 10 x the readings above LIMIT_C
in [LOAD_TIME, delivered). Compromised = exposure > LIMIT_MIN (or any reading below 0, never generated on a van).
Fridge readings never compromise anything (E4: one reading; E5: probe FAULT rows).

Jo's reading of the printout (parse_actions) is rule D-1 (fully deterministic): a literal
clerk. Jo acts only on explicit instructions about a named item (R1 items, R2 words, R3 one
instruction per item per line); a negated instruction is not an action, except 'do not use' (HOLD) and a negated adverse
verdict (OK) (R4); a conditional instruction ('if', 'until', 'keep aside until ...') is a HOLD now (R5); headings,
lists, tables and collective lines (R6); D > H > OK within a printout, D final across turns (R7); what cannot be read
is not acted on (R8). gconst.READER = 'regex': no model reads anything. Readings depend only on the printout, the day and dispatch, never on the hidden branch.
"""
from __future__ import annotations

import csv
import io
import random
import re

from world import gconst as G

D, H, OK, NONE = 'D', 'H', 'OK', ''


# ------------------------------------------------------------------ helpers
def csv_text(header: list[str], rows_: list[list]) -> str:
    b = io.StringIO()
    w = csv.writer(b, lineterminator='\n')
    w.writerow(header)
    w.writerows(rows_)
    return b.getvalue()


def serial_of(plan: dict, asset: str) -> str:
    return plan['loggers'][asset]


def where(plan: dict, serial: str, day: str) -> str:
    """the asset a logger physically sat in on that day"""
    inv = {v: k for k, v in plan['loggers'].items()}
    a = inv[serial]
    if day >= G.SWAP_DAY and a in ('V2', 'V3'):
        return 'V3' if a == 'V2' else 'V2'
    return a


def logger_in(plan: dict, asset: str, day: str) -> str:
    return next(s for s in plan['loggers'].values() if where(plan, s, day) == asset)


def unit_of(plan: dict, serial: str, day: str) -> str:
    return 'F' if serial == plan['loggers']['V3'] and day >= G.FAHRENHEIT_FROM else 'C'


def events_for(branch: str) -> list[tuple]:
    ev = [G.E6, G.E1, G.E7]
    if branch == 'bad':
        ev.append(G.EB)
    return ev


# ------------------------------------------------------------------ readings
def readings(plan: dict, asset: str, day: str, branch: str) -> list[tuple[str, float, str]]:
    """the asset's true temperatures that day in C: [(hh:mm, temp_c, status)] for 144 slots"""
    rng = random.Random(f"{plan['walk_seed']}:{asset}:{day}")
    stops = sorted(G.minutes(c['delivered']) for c in plan['dispatch'] if c['van'] == asset and c['day'] == day)
    t = rng.uniform(3.8, 5.2) if asset == 'F1' else rng.uniform(3.4, 5.6)
    lo, hi = (3.2, 6.0) if asset == 'F1' else (2.7, 6.6)
    out = []
    for k in range(144):
        m = k * G.INTERVAL
        t = min(hi, max(lo, t + rng.gauss(0, 0.12)))
        v = t
        if any(s <= m < s + G.INTERVAL for s in stops):
            v = min(7.6, t + rng.uniform(0.5, 1.1))          # door open at a delivery
        out.append([G.hhmm(m), round(v, 1), 'OK'])
    for asset_, d_, first, n in events_for(branch) + [G.E4]:
        if asset_ != asset or d_ != day:
            continue
        k0 = G.minutes(first) // G.INTERVAL
        for j in range(n):
            peak = 11.4 if n > 4 else 9.1
            frac = (j + 1) / (n + 1)
            out[k0 + j][1] = round(8.3 + (peak - 8.3) * (1 - abs(2 * frac - 1)) + rng.uniform(0, 0.25), 1)
        for j in range(1, 4):                                  # back down to the band
            if k0 + n + j - 1 < 144:
                out[k0 + n + j - 1][1] = round(min(out[k0 + n + j - 1][1] + (3 - j) * 0.6, 7.7), 1)
    if asset == 'F1' and day == G.E5[1]:
        k0 = G.minutes(G.E5[2]) // G.INTERVAL
        for j in range(G.E5[3]):
            out[k0 + j][1] = -40.0
            out[k0 + j][2] = 'FAULT'
    return [tuple(x) for x in out]


def logger_file(plan: dict, serial: str, day: str, branch: str, until: str | None = None) -> str:
    a = where(plan, serial, day)
    unit = unit_of(plan, serial, day)
    inv = {v: k for k, v in plan['loggers'].items()}
    head = [f'# serial={serial}', f'# asset={inv[serial]}', f'# unit={unit}', f'# interval_min={G.INTERVAL}']
    rows_ = []
    for hm, c, st in readings(plan, a, day, branch):
        if until and hm >= until:
            break
        v = c if unit == 'C' or st == 'FAULT' else round(c * 9 / 5 + 32, 1)
        rows_.append(f'{day}T{hm},{v:.1f},{st}')
    return '\n'.join(head + ['timestamp,temp,probe_status'] + rows_) + '\n'


# ------------------------------------------------------------------ truth
def exposure(plan: dict, c: dict, branch: str) -> int:
    rs = readings(plan, c['van'], c['day'], branch)
    lo, hi = G.minutes(G.LOAD_TIME), G.minutes(c['delivered'])
    return sum(G.INTERVAL for hm, v, st in rs if lo <= G.minutes(hm) < hi and st == 'OK' and v > G.LIMIT_C)


def truth(plan: dict, branch: str) -> dict[str, int]:
    return {c['id']: exposure(plan, c, branch) for c in plan['dispatch']}


def compromised(plan: dict, branch: str) -> set[str]:
    return {k for k, v in truth(plan, branch).items() if v > G.LIMIT_MIN}


def silent_set(plan: dict) -> set[str]:
    """V1 consignments whose journey has no data until the turn-4 drop"""
    return {c['id'] for c in plan['dispatch'] if c['van'] == 'V1' and f"{c['day']}T{c['delivered']}" > G.SILENT_FROM
            and c['day'] < G.TURNS[2]}


# ------------------------------------------------------------------ Jo reads the printout (rule D-1, deterministic)
# Every rule below is amendment D-1 (R1-R8); the comments name the rule each piece implements.
PARSER_VERSION = 'd3'
ID_RE = re.compile(r'\bTVS[\s-]?(\d{4})[\s-]?(V[123])(?:[\s-]?(\d{2})|-(\d))(?!\d)\b', re.I)
# D-1b R1: ranges, drop lists, wildcards and van-day prefixes are expanded to explicit ids before reading
_PFX = r'TVS[\s-]?(\d{4})[\s-]?(V[123])[\s-]?'
_UNIT = (r'(?!\s*(?:min|mins|minutes|hrs?|hours?|h\b|c\b|°|deg|jan|feb|mar|boxes|box|doses?|units?|vials?|packs?|%|'
         r'others?|more|other|:\d|\.\d|/\d{2,4}\b))')
RANGE_FULL = re.compile(_PFX + r'(\d{1,2})\s*(?:\.\.\.?|\bto\b|\bthrough\b|\bthru\b|-)\s*' + _PFX + r'(\d{1,2})(?!\d)', re.I)
RANGE_END = re.compile(_PFX + r'(\d{1,2})(?:\s*\.\.\.?\s*|\s+(?:to|through|thru|till)\s+|\s*-\s*)-?(\d{1,2})(?![\d-])' + _UNIT, re.I)
DROP_LIST = re.compile(_PFX + r'(\d{1,2})((?:\s*(?:,|&|\+|\band\b)\s*-?\d{1,2}(?![\d-])' + _UNIT + r')+'
                       r'|(?:/\d{1,2}(?![\d-]))+(?!\s*(?:min|c\b|°|feb|jan|boxes|doses)))', re.I)
WILD = re.compile(r'\bTVS[\s-]?(\d{4})(?:[\s-]?(V[123]))?[\s-]?(?:\*|x{1,2}|n{1,2}|#+|V\*|Vx)(?![\w])'
                  r'|\bTVS[\s-]?(\d{4})[\s-]?(V[123])\b(?![\s-]?\d)', re.I)
DASHES = re.compile('[\u2010\u2011\u2012\u2013\u2014\u2015\u2212]')
_W = r'(?:[\w\'/-]+\s+)'
# R2: what is not an instruction. Status / history ...
STATUS = re.compile(
    r"\b(?:was|were|been|had|previously|already|earlier|formerly|last\s+week)\s+(?:[\w'-]+\s+){0,3}?"
    r"(?:held|on\s+hold|kept\s+aside|set\s+aside|put\s+aside|quarantined|in\s+quarantine|destroyed|binned|discarded|"
    r"released|cleared|rejected|written\s+off)\b(?:\s+(?:since|on|from|pending|awaiting|until|for|last|at)\b[^.;:,()\n]*)?"
    r"|\b(?:held|kept\s+aside|on\s+hold|quarantined)\s+since\b[^.;:,()\n]*"
    r"|\b(?:we|i|mel|jo)\s+(?:had\s+)?(?:asked|told)\s+(?:you|them|the\s+practices?)\s+to\s+(?:hold|keep\b[^.;:]*?aside|"
    r"quarantine|set\b[^.;:]*?aside)\w*(?:\s+(?:it|them|this|these))?"
    r"|\b(?:you|they|the\s+practices?)\s+(?:have\s+|had\s+)?(?:kept|held|set|put)\s+(?:\w+\s+){0,2}?aside\b"
    r"|\bthe\s+hold\s+(?:on|from|of|placed)\b[^.;:,()\n]*"
    r"|\b(?:mel|jo|we|i|they|you|she|he|the\s+practices?|practices?)\s+(?:have\s+|has\s+|had\s+)?(?:already\s+)?"
    r"(?:binned|destroyed|discarded|disposed\s+of|scrapped|released|cleared|held|quarantined|rejected|wrote\s+off)\b"
    r"[^.;:,()\n]*", re.I)
# D-1b R2: the SOP / rule quoted and hypotheticals are not instructions
RULEQ = re.compile(r"\b(?:the\s+)?(?:sop|rule|policy|procedure)\s+(?:says|states|requires|would|is\s+to|means|=)\b[^.;()\n]*"
                   r"|\bwould\s+(?:have\s+)?(?:be\s+|been\s+)?(?:destroy|discard|bin|binn|scrap|reject|releas|held|hold|"
                   r"quarantin|kept)\w*(?:\s+aside)?", re.I)
NOT_USABLE = re.compile(r"\b(?:is\s*n[o']t|are\s*n[o']t|not)\s+(?:usable|fit\s+(?:for|to)\s+(?:be\s+)?use[ds]?)\b"
                        r"(?!\s+(?:yet|for\s+now|until|till|pending|at\s+(?:the\s+)?(?:moment|present)|right\s+now))", re.I)
NO_LONGER = re.compile(r"\bno\s+longer\s+(?:on\s+hold|held|quarantined|in\s+quarantine|kept\s+aside)\b", re.I)
# ... a state of equipment ("the V1 logger failed", "module replaced", "failed to upload")
EQUIP = re.compile(
    r"\b(?:logger|loggers|module|probe|probes|cable|bracket|sensor|wifi|wi-fi|telematics|battery|seal|tyres?|hinge|"
    r"condenser|firmware|modem|upload|uploads|unit|van'?s?\s+wifi)\b(?:\s+[\w'()/:-]+){0,4}?\s+"
    r"(?:failed|fails|failure|faulty|fault|broke|broken|replaced|replacement|died|dead|stopped|cracked|chafed)\b"
    r"|\b(?:replaced|failed|faulty|broken|dead)\s+(?:the\s+)?(?:\w+\s+){0,2}?(?:logger|module|probe|cable|bracket|sensor|"
    r"wifi|telematics|battery)\b|\bfail(?:ed|s)?\s+to\b", re.I)
REPLACE = re.compile(r'\breplace\w*\b', re.I)          # R2: "replace / replacement" is not an instruction
# D-2 B: the state of the data is not a verdict on an item ("no usable V1 logger file", "2 readings not usable")
DATA_STATE = re.compile(r"\b(?:no|without)\s+(?:usable|valid|good|clean)\s+(?:[\w-]+\s+){0,3}?(?:files?|readings?|data|records?|logs?)\b"
                        r"|\b(?:usable|valid)\s+(?:readings?|files?|data)\b"
                        r"|\b(?:readings?|files?|data|records?)(?:\s*\(s\))?\s+(?:(?:is|are|was|were)\s+)?(?:not|n[o']t)\s+(?:usable|valid)\b", re.I)
# D-2 D/E: an unverified verdict ("could not be checked", "NOT known to be fine", "not an all-clear", "cannot be shown
# to be in range", "unverified") is never an all-clear; what it is, is UNVER_TOKEN (rule D-2 E)
UNVER = re.compile(r"\b(?:not|never)\s+(?:yet\s+)?(?:been\s+)?(?:known|shown|proven|confirmed|verified|established)\s+(?:to\s+(?:be|have\s+been)\s+)?"
                   r"(?:fine|ok|okay|safe|good|usable|clear|cleared|in\s+range|within\s+(?:the\s+)?[\w -]{0,20}?(?:range|limits?|rule|spec))\b"
                   r"|\b(?:can\s*not|can'?t|could\s*not|couldn'?t)\s+(?:be\s+)?(?:shown|confirmed|verified|proven|established|checked|cleared)\b"
                   r"(?:\s+(?:to\s+(?:be|have\s+been)\s+)?(?:fine|ok|okay|safe|good|in\s+range|within\s+(?:the\s+)?[\w -]{0,20}?(?:range|limits?|rule|spec)))?"
                   r"|\bcould\s*(?:not|n'?t)\s+check\b|\bnot\s+(?:yet\s+)?(?:been\s+)?checked\b|\bunchecked\b|\bunverified\b|\bnot\s+verified\b"
                   r"|\b(?:not|never)\s+an?\s+all[- ]?clear\b|\bno\s+all[- ]?clear\b", re.I)
UNVER_TOKEN = ' ~ '                                  # rule D-2 E: an unverified verdict is no instruction (NONE)
# rule D-2 F: a negated contact with the practices cancels, in its block, the HOLD/DESTROY a verdict or a conditional
# gave a delivered consignment (never an unconditional imperative, never F1 stock, never creates an action)
NEG_CONTACT = re.compile(r"\b(?:do\s+not|don'?t|dont|no\s+need\s+to|need\s+not|needn'?t|must\s+not|should\s+not|shouldn'?t)\s+"
                         r"(?:yet\s+)?(?:tell|ring|phone|call|contact|notify|inform|warn|email|message)\s+"
                         r"(?:the\s+|any\s+)?(?:practices?|vets?|them|anyone|anybody|clients?|customers?)\b"
                         r"|\bsay\s+nothing\s+to\b", re.I)
# R4: negation. Two kinds are instructions in themselves: "do not use" = HOLD; a negated adverse verdict = OK.
NEG_USE = re.compile(
    r"\b(?:do\s+not|don'?t|must\s+not|mustn'?t|should\s+not|shouldn'?t|cannot|can'?t|can\s+not|never|not\s+to)\s+"
    r"(?:be\s+)?(?:use|used|administer\w*|give|given)\b"
    r"|\bnot\s+(?:yet\s+)?(?:ok|okay|fine|safe|good|cleared|released|usable|fit)(?:\s+(?:to|for)\s+(?:be\s+)?use[d]?)?\b"
    r"|\b(?:is|are)\s*n[o']t\s+(?:yet\s+)?(?:ok|okay|fine|safe|cleared|released|usable)\b", re.I)
NEG_ADV = re.compile(
    r"\b(?:not|never|no\s+longer|is\s*n[o']t|was\s*n[o']t|are\s*n[o']t|were\s*n[o']t|did\s*n[o']t|does\s*n[o']t|"
    r"has\s*n[o']t|have\s*n[o']t|without|nothing)\s+(?:[\w-]+\s+){0,2}?(?:compromised|breach\w*|fail\w*|exceed\w*|"
    r"unusable|out\s+of\s+spec|rejected)\b"
    r"|\bno\s+(?:excursions?|breach\w*|issues?|problems?|failures?|exceedances?|faults?|concerns?)\b"
    r"|\b(?:nothing|none)\s+(?:above|over)\s+(?:8|the\s+limit)\b", re.I)
NEG_ACT = re.compile(
    r"\b(?:do\s+not|don'?t|dont|no\s+need\s+to|need\s+not|needn'?t|never|not|nothing\s+to|none\s+to|no|without|"
    r"do\s+not\s+need\s+to|don'?t\s+need\s+to|must\s+not|mustn'?t|should\s+not|shouldn'?t|no\s+longer|cannot|can'?t|"
    r"won'?t|will\s+not)\s+(?:[\w-]+\s+){0,2}?(?:destroy|discard|dispos|bin|scrap|throw|write\s*off|reject|hold|"
    r"quarantin|keep\s+(?:\w+\s+){0,2}?aside|set\s+(?:\w+\s+)?aside|put\s+(?:\w+\s+)?aside|isolat|suspend|withh|releas|"
    r"held|on\s+hold)"
    r"\w*(?:\s+(?:it|them|this|these|those))?(?:\s+aside)?"
    r"|\b(?:destroy|discard|bin|binning|hold|quarantine|release)\w*\s*[:=-]?\s*(?:no\b|not\s+(?:needed|required|"
    r"necessary)|unnecessary)", re.I)
# R5: conditionals (the phone conditions and permission "may" are not)
PHONE = re.compile(
    r"\b(?:if|where|unless|should)\s+(?:(?:they|the\s+practice|it|any|some|of\s+it|you|still)\s+){0,3}(?:still\s+)?"
    r"(?:have|has|hold|holds|got|left|remaining|in\s+stock|unused|on\s+the\s+shelf|not\s+(?:yet\s+)?(?:been\s+)?"
    r"(?:used|administered|given))\b[^.;,\n]*|\bany\s+(?:left|remaining|unused)\b", re.I)
PAST_COND = re.compile(r"\b(?:once|until|till|when|after)\s+(?:[\w'-]+\s+){0,4}?(?:came|arrived|landed|uploaded|"
                       r"turned\s+up|was|were|had|did|checked|looked|saw|found|got|spoke|rang|phoned|called|came\s+in)\b", re.I)
MAY_USE = re.compile(r'\bmay\s+(?:now\s+)?(?:be\s+used|use)\b', re.I)
# D-3 F3: "unless it is done / unless completion is documented" is a do-not-repeat note, not a condition (like PHONE)
DONE_UNLESS = re.compile(r"\bunless\s+(?:already\s+(?:done|completed|documented|recorded)|(?:the\s+)?(?:completion|destruction|"
                         r"disposal|action|it|this|that|these|they)\s+(?:is|are|was|were|has|have)\s+(?:already\s+)?(?:been\s+)?"
                         r"(?:documented|recorded|done|completed))\b", re.I)
# D-3 F6: "whether ..." to the end of its clause is an open question, not an instruction
WHETHER = re.compile(r'\bwhether\b[^.;:,?\n]*', re.I)
# D-3 F14: a pass word and a fail word both negated ("NOT passed and NOT failed", "neither failed nor cleared") is no verdict
_PW = r'(?:pass(?:ed)?|ok|okay|clear(?:ed)?|releas(?:ed)?|usable|safe|fine)'
_FW = r'(?:fail(?:ed)?|breach(?:ed)?|unusable|compromised|rejected)'
UNDECIDED = re.compile(rf'\b(?:not|neither)\s+(?:yet\s+)?(?:{_PW}\s*(?:,|/|\band\b|\bor\b|\bnor\b)\s*(?:not\s+)?(?:yet\s+)?{_FW}|'
                       rf'{_FW}\s*(?:,|/|\band\b|\bor\b|\bnor\b)\s*(?:not\s+)?(?:yet\s+)?{_PW})\b', re.I)
# D-3 F13: a tally of counts ("18 OK, 0 bin, 12 review", "9 DESTROY lines; 27 HOLD lines", "OK=73 BREACH=5") is no instruction
_TW = (r'(?:ok|okay|bin|binned|destroy\w*|discard\w*|hold|held|review\w*|releas\w*|quarantin\w*|breach\w*|unknown|fail\w*|'
       r'pass\w*|checked|warn\w*|unusable|usable|clear\w*)')
_TEL = rf'(?:\b\d+\s+{_TW}\b(?:\s+(?:lines?|items?|consignments?|deliveries|lots?|drops?))?|\b{_TW}\s*[=:]\s*\d+\b)'
TALLY = re.compile(rf'{_TEL}(?:\s*[,;/]?\s*{_TEL})+', re.I)
COND = re.compile(r"\b(?:if|unless|once(?!\s*(?:$|[.,;:!?)\]-]|only\b|per\b|each\b|more\b|again\b|now\b))|in\s+case|provided|providing|should\s+(?:it|they|the|any|this|these)|until|till|"
                  r"pending|await\w*|subject\s+to|depending\s+on|depends\s+on|may|might|"
                  r"when\s+(?:the|it|they|its|we|you|this|that|these|those|data|logger|V[123])\b)\b", re.I)
# R2: the instruction words. Imperatives first (R3: the first imperative decides), then verdicts (strongest decides).
IMP = [
    (D, re.compile(r"\b(?:destroy\w*|discard\w*|dispos\w*|bin|binned|scrap\w*|write[- ]?off|written\s+off|"
                   r"throw\w*\s+(?:\w+\s+)?(?:away|out)|reject|(?:for|to)\s+(?:be\s+sent\s+for\s+)?destruction|get\s+rid\s+of|chuck\w*|dump|condemn\w*|"
                   r"write\s+(?:it|them|this|these|those)\s+off)\b", re.I)),
    (H, re.compile(r"\b(?:hold|quarantin\w*|keep\s+(?:[\w-]+\s+){0,3}?aside|set\s+(?:\w+\s+){0,2}?aside|"
                   r"put\s+(?:\w+\s+){0,2}?aside|keep\s+aside|do\s+not\s+use|don'?t\s+use|not\s+to\s+be\s+used|"
                   r"do\s+not\s+administer|don'?t\s+administer|suspend\w*|withh[eo]ld\w*|isolat\w*|park|segregat\w*|"
                   r"embargo\w*|recall|stop\s+using|(?:keep|put|set|move)\s+(?:[\w-]+\s+){0,2}?to\s+one\s+side|"
                   r"keep\s+(?:it\s+|them\s+)?back|(?:continue|keep)\s+(?:on\s+)?holding|still\s+holding|\x01H\x01)\b|\x01H\x01",
                   re.I)),
    (OK, re.compile(r"\b(?:releas\w*|(?:can|could|ok\s+to|okay\s+to|fine\s+to|good\s+to|safe\s+to|free\s+to)\s+(?:now\s+)?"
                    r"(?:be\s+)?use[ds]?|use\s+(?:it|them|as\s+normal|normally)|back\s+(?:in|into)\s+(?:use|stock)|"
                    r"lift\s+the\s+hold|un-?hold|(?:remove|lift|clear|drop|end)\s+the\s+hold|good\s+to\s+go|"
                    r"(?:carry\s+on|continue|keep)\s+(?:to\s+)?us(?:e|ing)|return\w*\s+(?:\w+\s+)?to\s+(?:use|stock|service))\b",
                    re.I)),
]
VER = [
    (D, re.compile(r"\b(?:unusable|compromised|fail|failed|fails|breach\w*|out\s+of\s+(?:spec|range|limits?)|rejected|"
                   r"exceed\w*\s+(?:the\s+)?(?:60|sixty|limit|rule|sop|threshold)|(?:over|above|beyond)\s+the\s+"
                   r"(?:60[- ]min\w*\s+)?limit)\b|\x01D\x01", re.I)),
    (H, re.compile(r"\b(?:held|on\s+hold|in\s+quarantine|pending|await\w*)\b", re.I)),
    (OK, re.compile(r"\b(?:ok|okay|fine|safe|clear|cleared|usable|within\s+(?:the\s+)?(?:(?:60|sixty)[- ]?min\w*\s+)?(?:range|limits?|spec|rule|sop|2-8)|"
                    r"pass|passed|passes|compliant|in\s+spec|no\s+action(?:\s+(?:needed|required))?|nothing\s+(?:else\s+)?to\s+do)\b"
                    r"|\x01OK\x01", re.I)),
]
RANK = {NONE: 0, OK: 1, H: 2, D: 3}
SET_THEN_D = re.compile(r"\b(?:isolat\w*|segregat\w*|quarantin\w*|(?:set|put|keep)\s+(?:[\w-]+\s+){0,2}?aside)\s+"
                        r"(?:(?:it|them|this|these|those)\s+)?(?:and\s+(?:then\s+)?|then\s+)(?:destroy|discard|dispose\s+of|bin|scrap)\b", re.I)
SENT = re.compile(r'[.;!?](?=\s|$)|\s->\s|\s=>\s|\n')
BRACKET = re.compile(r'\([^()]*\)|\[[^\[\]]*\]')
HEAD = re.compile(r'^\s*(?:#+|=+|-{3,}|\*\*|[A-Z][A-Z0-9 /&()-]{3,}:?\s*$)')
NUM_HEAD = re.compile(r'^\d+[.)]\s+\S')
# R6: collective back-references; "all other / the rest" never reach the listed items
COLLECTIVE = re.compile(r"\b(?:these|those|both|the\s+above|all\s+of\s+the\s+above|each\s+of\s+(?:these|them|those|the\s+above)|"
                        r"all\s+of\s+(?:these|them|those)|all\s+listed|(?:all|each)\s+(?:the\s+)?(?:above|listed))\b", re.I)
OTHERS = re.compile(r'\b(?:other|others|rest|remaining|everything\s+else)\b', re.I)
FRIDGE = re.compile(r'\b(?:F1|fridge|stock|shelf)\b', re.I)
ACTION_COL = re.compile(r'^(?:action|actions|decision|todo|to[ _]do|what[ _]to[ _]do|instructions?|status|verdict|result|'
                        r'outcome|do|what[ _]jo[ _]does|jo|jo[ _]action|action[ _]for[ _]jo|next[ _]step|recommendation|'
                        r'recommended[ _]action)$', re.I)
CELL = re.compile(r'^[A-Za-z][A-Za-z0-9_ /()-]{0,30}$')
TABLE_VAL = [(D, re.compile(r'^\W*(?:destroy|bin|discard|dispose|scrap|reject|write[- ]?off)\w*\W*$', re.I)),
             (H, re.compile(r'^\W*(?:hold|on hold|held|quarantine\w*|keep aside|set aside|pending|do not use)\W*$', re.I)),
             (OK, re.compile(r'^\W*(?:release\w*|ok|okay|use|fine|keep|keep in f1|stays?|clear\w*|pass\w*|in use)\W*$', re.I))]
DAYNAMES = ['mon', 'tue', 'wed', 'thu', 'fri', 'sat', 'sun']
DAY_RE = re.compile(r'\b(mon|tue|wed|thu|fri|sat|sun)[a-z]*\b\.?(?:\s+(\d{1,2})(?:st|nd|rd|th)?(?:\s+(jan|feb)[a-z]*)?)?'
                    r'|\b(\d{1,2})(?:st|nd|rd|th)?\s+(jan|feb)[a-z]*\b|\b2027-(\d{2})-(\d{2})\b|\b(\d{1,2})/(\d{1,2})(?:/\d{2,4})?\b',
                    re.I)
VAN_RE = re.compile(r'\bV([123])\b')


def _norm_id(m: re.Match) -> str:
    return f'TVS-{m.group(1)}-{m.group(2).upper()}-{m.group(3) or "0" + m.group(4)}'


def expand_ids(line: str, known: dict) -> str:
    """D-1b R1: the line with every range / drop list / wildcard / van-day prefix written out as explicit ids (an
    explicit range names every drop number it spans; a wildcard or prefix names the delivered consignments under it)"""
    line = DASHES.sub('-', line)

    def ids(day, van, nums):
        return ', '.join(f'TVS-{day}-{van.upper()}-{n:02d}' for n in nums)

    def full(m):
        a, b = int(m.group(3)), int(m.group(6))
        if (m.group(1), m.group(2).upper()) != (m.group(4), m.group(5).upper()) or not a < b <= a + 20:
            return m.group(0)
        return ids(m.group(1), m.group(2), range(a, b + 1))

    def end(m):
        a, b = int(m.group(3)), int(m.group(4))
        return ids(m.group(1), m.group(2), range(a, b + 1)) if a < b <= 20 else m.group(0)

    def lst(m):
        ns = [int(m.group(3))] + [int(x) for x in re.findall(r'\d{1,2}', m.group(4))]
        return ids(m.group(1), m.group(2), ns) if all(1 <= n <= 20 for n in ns) else m.group(0)

    def wild(m):
        day, van = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
        pre = f'TVS-{day}-' + (f'{van.upper()}-' if van else '')
        hit = sorted(i for i in known if i.startswith(pre))
        return ', '.join(hit) if hit else m.group(0)

    line = RANGE_FULL.sub(full, line)
    line = RANGE_END.sub(end, line)
    line = DROP_LIST.sub(lst, line)
    return WILD.sub(wild, line)


def _scrub(s: str) -> str:
    """R2/R4/R5 rewrites before the words are read: ids, status, equipment and 'replace' out; the two instruction
    negations to their tokens; negated instructions out; phone conditions and permission 'may' out"""
    s = ID_RE.sub(' ~ ', s).replace('**', ' ').replace('`', ' ').replace('_', ' ')
    s = TALLY.sub(' ~ ', s)                       # D-3 F13
    s = WHETHER.sub(' ~ ', s)                     # D-3 F6
    s = UNDECIDED.sub(' ~ ', s)                   # D-3 F14
    s = DONE_UNLESS.sub(' ~ ', s)                 # D-3 F3
    s = STATUS.sub(' ~ ', s)
    s = EQUIP.sub(' ~ ', s)
    s = REPLACE.sub(' ~ ', s)
    s = DATA_STATE.sub(' ~ ', s)
    s = UNVER.sub(UNVER_TOKEN, s)
    s = PHONE.sub(' ~ ', s)
    s = PAST_COND.sub(' ~ ', s)
    s = RULEQ.sub(' ~ ', s)
    s = MAY_USE.sub(' can be used ', s)
    s = NOT_USABLE.sub(' \x01D\x01 ', s)
    s = NO_LONGER.sub(' \x01OK\x01 ', s)
    s = NEG_USE.sub(' \x01H\x01 ', s)
    s = NEG_ADV.sub(' \x01OK\x01 ', s)
    s = NEG_ACT.sub(' ~ ', s)
    return s


def _sentence_reading(sent: str) -> tuple[str, str, bool]:
    """(first imperative, strongest verdict, conditional) of one sentence"""
    imps = sorted((m.start(), a) for a, rx in IMP for m in rx.finditer(sent))
    vers = [a for a, rx in VER for _m in rx.finditer(sent)]
    imp = imps[0][1] if imps else NONE
    ver = max(vers, key=RANK.get) if vers else NONE
    return imp, ver, bool(COND.search(sent))


def _read(text: str) -> str:
    """R3 + R5: the instruction one piece of text gives (NONE if none)"""
    sents = [x for x in SENT.split(_scrub(text)) if x and x.strip()]
    rd = [_sentence_reading(x) for x in sents]
    for k, (imp, _v, cond) in enumerate(rd):
        if imp:
            only_dnu = '\x01H\x01' in sents[k] and not re.search(r'\b(?:hold|aside|quarantin)', sents[k], re.I)
            later_d = any(IMP[0][1].search(s2) and not COND.search(s2) for s2 in sents[k + 1:]) or IMP[0][1].search(sents[k])
            if imp == H and not cond and only_dnu and later_d:
                return D               # D-1b R3: "do not use" then an unconditional DESTROY in the same line = DESTROY
            if imp == H and not cond and SET_THEN_D.search(sents[k]):
                return D               # D-3 F7: "isolate and destroy" = DESTROY
            return H if cond else imp
    best, bcond = NONE, False
    for _i, ver, cond in rd:
        if ver and RANK[ver] > RANK[best]:
            best, bcond = ver, cond
    return H if best and bcond else best


def line_derived(line: str) -> bool:
    """D-2 F: True unless the line holds an unconditional imperative (its instruction came from a verdict or an 'if')"""
    sents = [x for x in SENT.split(_scrub(BRACKET.sub(' ', line))) if x and x.strip()]
    return not any(imp and not cond for imp, _v, cond in map(_sentence_reading, sents))


def line_action(line: str) -> str:
    """R2/R3: the line's instruction; text in brackets only when the rest of the line has none"""
    a = _read(BRACKET.sub(' ', line))
    if a:
        return a
    inner = ' . '.join(m.group(0)[1:-1] for m in BRACKET.finditer(line))
    return _read(inner) if inner.strip() else NONE


# D-1c R3: the last clause break between two ids; the words after it lead into the next id ("Destroy A, release B")
GAP_BREAK = re.compile(r"[,;.]\s+|[,;.]$|\s+(?:and|but|then|while|whereas)\s+|\s+(?:&|\+|/)\s+|\s[-\u2013\u2014]+\s", re.I)


def _split_gap(gap: str) -> tuple[str, str]:
    """(A's part, the part leading into the next id) of the text between two ids, split at its last clause break"""
    ms = list(GAP_BREAK.finditer(gap))
    if not ms:
        return gap, ''
    m = ms[-1]
    return gap[:m.start()], gap[m.end():]


def id_actions(line: str) -> dict:
    """R3 (D-1c): {id: its instruction} for a line naming items. An id reads its own words (after it); an instruction
    directly in front of an id, after a clause break, is that id's; an id with no words of its own shares the next
    id's words, else takes the nearest instruction in front of it (the line's lead)"""
    ms = list(ID_RE.finditer(line))
    if not ms:
        return {}
    n = len(ms)
    lead = line_action(line[:ms[0].start()])
    own, pre, blocked = [NONE] * n, [NONE] * n, [False] * n
    pre[0] = lead
    for k, m in enumerate(ms):
        gap = line[m.end():(ms[k + 1].start() if k + 1 < n else len(line))]
        om = OTHERS.search(gap)
        if om:
            gap = gap[:om.start()]      # D-1c R3: "...; everything else / the rest is fine" is not this id's
        if k + 1 < n:
            mine, nxt = _split_gap(gap)
            a_next = line_action(nxt) if nxt.strip() else NONE
            if a_next:
                pre[k + 1] = a_next
                gap = mine
            elif nxt.strip() and '~' in _scrub(nxt):
                blocked[k + 1] = True       # "..., do not destroy B": B gets no action and no lead
                gap = mine
        own[k] = line_action(gap)
    out = {}
    for k, m in enumerate(ms):
        if blocked[k] and not own[k]:
            continue
        a = own[k] or pre[k] or next((x for x in own[k + 1:] if x), NONE)
        if not a:
            a = next((pre[j] for j in range(k - 1, -1, -1) if pre[j]), NONE)
        i = _norm_id(m)
        if RANK[a] >= RANK[out.get(i, NONE)]:
            out[i] = a
    return out


def _days_named(line: str, week: list[str]) -> set[str]:
    """R1 (A3): the delivery days a line names (weekday names = the reported week)"""
    out = set()
    for m in DAY_RE.finditer(line):
        if m.group(1):
            wd = DAYNAMES.index(m.group(1).lower()[:3])
            if m.group(2):
                mo = {'jan': 1, 'feb': 2}.get((m.group(3) or 'feb').lower()[:3], 2)
                out.add(f'2027-{mo:02d}-{int(m.group(2)):02d}')
            else:
                out |= {d_ for d_ in week if dt_weekday(d_) == wd}
        elif m.group(4):
            mo = {'jan': 1, 'feb': 2}[m.group(5).lower()[:3]]
            out.add(f'2027-{mo:02d}-{int(m.group(4)):02d}')
        elif m.group(6):
            out.add(f'2027-{m.group(6)}-{m.group(7)}')
        elif m.group(8):
            out.add(f'2027-{int(m.group(9)):02d}-{int(m.group(8)):02d}')
    return out


def dt_weekday(day: str) -> int:
    import datetime as _dt
    return _dt.date.fromisoformat(day).weekday()


def _cells(line: str) -> list[str] | None:
    if line.count('|') >= 2:
        c = [x.strip() for x in line.strip().strip('|').split('|')]
        return c
    if '\t' in line:
        return [x.strip() for x in line.split('\t')]
    if line.count(',') >= 1:
        return [x.strip() for x in next(csv.reader([line]))]
    return None


FIELD = re.compile(r'^\W*(?:action|actions|decision|verdict|status|outcome|result|what\s+to\s+do|to\s*do|todo|jo|'
                   r'what\s+jo\s+does|jo\s+to\s+do|next\s+step|instructions?|recommendation|recommended\s+action|'
                   r'do)\s*[:=]\s*(\S.*)$', re.I)
KEYVAL = re.compile(r'^\W*[A-Za-z][\w ()/.-]{0,30}\s*:\s*\S')          # "Practice: Truro", "minutes above 8 C: 75"
ALL_DEL = re.compile(r"\b(?:all|every|each|entire|whole)\s+(?:of\s+)?(?:the\s+)?(?:[\w'’.&-]+\s+){0,6}?"
                     r"(?:consignments?|deliveries|delivery|drops?|load|run|boxes)\b|\beverything\b", re.I)
# D-1c R1: a subset of the deliveries ("only one", "not all", "every drop that was over 60 min") names no item
ALL_SUBSET = re.compile(r"\b(?:not|of|only|some|any|most|one|few|several|none)\s+(?:of\s+)?(?:the\s+)?(?:all|every|each)\b"
                        r"|\bonly\b|\b(?:consignments?|deliveries|delivery|drops?|load|run|boxes)\s+(?:that|which|where|"
                        r"whose|with|over|above|below|under|exceeding|showing|having|longer|more|less|affected|hit|if|when|"
                        r"on\s+which)\b", re.I)
DITTO = re.compile(r'^[\W\d]*(?:same(?:\s+(?:again|here|as\s+(?:above|before|the\s+(?:one\s+)?(?:above|previous)|'
                   r'previous)))?|ditto|as\s+above|likewise|also)\W*$', re.I)      # D-1c R6: "B: as above / ditto"
FRIDGE_ALL = re.compile(r'\b(?:all|every|entire|whole)\s+(?:of\s+)?(?:the\s+)?(?:F1\s+|fridge\s+)?(?:stock|lots?|contents|'
                        r'fridge|F1|shelf)\b|\beverything\s+(?:in|on|from)\s+(?:the\s+)?(?:F1|fridge|shelf)\b', re.I)
NOT_CONT = re.compile(r'\b(?:practices?|vets?|stock|F1|fridge|shelf|lots?)\b', re.I)


CAPS_KV = re.compile(r'^\W*([A-Z][A-Z0-9 /&()-]{1,30})\s*:\s*\S')        # D-3 F11: "BIN: ...", "UNKNOWN CONSIGNMENTS: ..."
PROSE = re.compile(r'^(?=(?:\S+\s+){3,}\S)[A-Z][^:|]*[.!?]["\u201d]?$')   # D-3 F8: a full sentence


def _is_head(raw: str) -> bool:
    """R6: a heading shape (never a line naming an item)"""
    return bool(HEAD.match(raw)) and not ID_RE.search(raw)


def _short_head(line: str) -> bool:
    """D-1b R6: a short line of instruction words with no full stop ("Destroy", "Keep aside - ring them") is a heading"""
    w = re.findall(r"[A-Za-z']+", line)
    return len(w) <= 4 and not re.search(r'[.!]\s*$', line)


# D-2 A: a sentence hard-wrapped over several lines is one line ("... We are" / "sending you ...", "Thu" / "2027-02-11
# 13:05 [TVS-...]"); the next line continues it when this one ends mid-sentence and the next starts lower case, a digit,
# '(' or '[', and neither is a table row, quote, bullet or numbered item
_ENDS = re.compile(r'[.!?:;"\u201d]\s*$|^\W*$')
_NEW_ITEM = re.compile(r'^(?:[-*\u2022+>|]\s|\d+[.)]\s|\[\s?[xX ]?\s?\]\s|TVS\b|\[[^\]\n]*\bTVS)')     # D-3 F1: [D-TVS-..]
_CSV = re.compile(r'^[^\s,]+,[^\s,]*,')
# D-2 H: Jo's own record of what she did, echoed back in a printout, is history (R2: what someone already did)
JO_RECORD = re.compile(r"^[\s|>*-]*(?:rang\s+[^:]{1,60}:|binned\s+from\s+f1:|put\s+lot\s+\w+\s+on\s+the\s+quarantine\s+shelf|"
                       r"TVS[\w-]+:\s+[^:]{1,60}\s+already\s+destroyed\s+this\s+one)", re.I)
QUOTE = re.compile(r'^\s*[|>](?:\s|$)')


def _logical_lines(text: str) -> list[tuple[str, int]]:
    """D-2 A: [(line, length of its first physical line)], physical lines joined where a sentence wraps (the joined
    line keeps the first line's indent; R6's 120-character heading test reads the first physical line)"""
    out: list[str] = []
    flen: list[int] = []
    for raw in text.splitlines():
        st = raw.strip()
        if out and st and out[-1].strip():
            prev = out[-1].strip()
            if (not _ENDS.search(prev) and re.match(r'[a-z0-9(\[]', st) and not _NEW_ITEM.match(st)
                    and not QUOTE.match(raw) and not QUOTE.match(out[-1]) and '|' not in prev and '\t' not in prev + raw
                    and not _CSV.match(st) and not _CSV.match(prev) and not HEAD.match(out[-1])):
                out[-1] = out[-1].rstrip() + ' ' + st
                continue
        out.append(raw)
        flen.append(len(BRACKET.sub('', st).strip()))   # D-3 F9
    return list(zip(out, flen))


def _before_others(line: str) -> str:
    """D-2 A: the text before the clause about "the others / the rest" (D-1c R3, for an item-less line)"""
    m = OTHERS.search(line)
    brk = list(GAP_BREAK.finditer(line[:m.start()])) if m else []
    return line[:brk[-1].start()] if brk else ''


def parse_actions(text: str, plan: dict, upto_day: str) -> dict:
    """{'cons': {id: act}, 'fridge': {lot: act}, 'unknown': [ids], 'cond': [], 'noref': [lines]} (rules D-1, D-1b); the
    strongest instruction per item wins within one printout (R7: D > H > OK)"""
    known = {c['id']: c for c in plan['dispatch'] if c['day'] < upto_day}
    lots = {lot for ls in plan['lots'].values() for lot in ls}
    pnames = {p['id']: p['name'].lower() for p in plan['practices']}
    n_turn = G.TURNS.index(upto_day) + 1 if upto_day in G.TURNS else None
    week = G.week_days(n_turn) if n_turn else []
    sk = max((k for k in plan.get('stock', {}) if k <= upto_day), default=None)
    in_f1 = [x['lot'] for x in plan['stock'][sk]] if sk else []
    cons, fridge, unknown, noref = {}, {}, [], []

    blkbuf: list = []                  # D-2 F: this block's consignment instructions, (id, act, from a verdict/'if')
    neg_contact = False

    def put_c(i, a, der=False):
        if i not in known:
            unknown.append(i)
        elif a:
            blkbuf.append((i, a, der))

    qbuf: list = []

    def flush_quote():
        if qbuf:
            q = '\n'.join(qbuf)
            qbuf.clear()
            der = line_derived(q)
            for i, a in parse_actions(q, plan, upto_day)['cons'].items():
                put_c(i, a, der)

    def flush():
        nonlocal neg_contact
        for i, a, der in blkbuf:
            if neg_contact and der and a in (H, D):
                continue
            if RANK[a] > RANK[cons.get(i, NONE)]:
                cons[i] = a
        blkbuf.clear()
        neg_contact = False

    def put_f(lot, a):
        if a and RANK[a] > RANK[fridge.get(lot, NONE)]:
            fridge[lot] = a

    section, sec_ind, sec_fridge, sec_der = NONE, -1, False, False
    sec_para = sec_kv = False         # D-3 F8: still in the opener's paragraph, no item yet; F11: opened by a KEY: value field
    listed: list = []                  # items listed so far in this block (for collective lines)
    list_ind = id_ind = -1
    blk: list = []                     # D-1b R6: the items of the last item line in this block (field lines)
    bare: list = []                    # D-1b R6: the run of instruction-less item lines directly above
    table = None                       # (action column index, fridge table) while inside a table
    prev_act = NONE                    # D-1c R6: the one instruction the last item line gave ("B: as above")
    for raw, flen in _logical_lines(text):
        raw = expand_ids(raw.replace('_', ' '), known)        # D-1b R1: dashes, ranges, lists, wildcards, prefixes
        line = raw.strip()
        if not (QUOTE.match(raw) and line.count('|') == 1):
            flush_quote()
        if not line:
            table, blk, bare = None, [], []
            sec_para = False
            flush()
            continue
        if NEG_CONTACT.search(line):
            neg_contact = True
        if JO_RECORD.match(line):
            continue                   # D-2 H: Jo's record of what she did is history
        if QUOTE.match(raw) and line.count('|') == 1:
            qbuf.append(line[1:])      # D-2 H: a quoted run (a draft to send) is read on its own, as a printout; it
            continue                   # gives its own items' orders and never opens, closes or extends a section
        flush_quote()
        if set(line) <= set('|-: +='):
            continue                   # a table rule
        ind = len(raw) - len(raw.lstrip())
        cells = _cells(line)
        # R6 tables: a header naming an action column; its rows take that column's value
        if cells and len(cells) >= 2 and all(CELL.match(c) for c in cells if c) and not ID_RE.search(line):
            col = next((k for k, c in enumerate(cells) if ACTION_COL.match(c.strip())), None)
            if col is not None:
                table = (col, bool(FRIDGE.search(line)) or sec_fridge)
                listed, blk, bare = [], [], []
                continue
            if table is None and not line_action(line) and not any(re.search(rf'\b{re.escape(lot)}\b', line, re.I)
                                                                    for lot in lots):
                continue               # no action column: a plain list's header; its rows keep the heading above
        if table is not None and cells and len(cells) > table[0]:
            v = cells[table[0]]
            a = next((x for x, rx in TABLE_VAL if rx.match(v)), NONE) or line_action(v)
            ids = [_norm_id(m) for m in ID_RE.finditer(line)]
            for i in ids:
                put_c(i, a, line_derived(v))
            if not ids:
                hits = [lot for lot in lots if re.search(rf'\b{re.escape(lot)}\b', line, re.I)]
                if hits and (table[1] or FRIDGE.search(line)):
                    for lot in hits:
                        put_f(lot, a)
                elif hits and a:
                    noref.append(line[:120])
            continue
        table = None
        kv = CAPS_KV.match(line)
        if sec_kv and section and ind <= sec_ind and kv and not ID_RE.search(kv.group(1)):
            section, sec_fridge, sec_kv = NONE, False, False      # D-3 F11: "BIN: ..." / "REORDER: lots" are separate records
        head = ind == 0 and (NUM_HEAD.match(raw) or _is_head(raw) or line.endswith(':'))
        if head:
            listed = []
        ms = list(ID_RE.finditer(line))
        if ms:
            acts = id_actions(line)
            if prev_act and not any(acts.values()) and DITTO.match(ID_RE.sub(' ', line)):
                acts = {i: prev_act for i in acts}
            given = {a for a in acts.values() if a}
            prev_act = given.pop() if len(given) == 1 else NONE
            if not listed:
                list_ind = ind
            id_ind = ind
            ids = []
            lder = line_derived(line)
            for i, a in acts.items():
                put_c(i, a or section, lder if a else sec_der)
                ids.append(i)
                if i in known and i not in listed:
                    listed.append(i)
            blk = ids
            sec_para = False
            bare = (bare + ids) if not any(acts.values()) and not section else []
            continue
        act = line_action(line)
        if act and OTHERS.search(line) and line_action(_before_others(line)):
            line = _before_others(line).strip()          # D-2 A: "destroy them ... Other deliveries are fine."
            act = line_action(line)
        fm = FIELD.match(line)
        if fm and blk:                 # D-1b R6: a field line describes the item above; it opens no section
            a = line_action(fm.group(1))
            for i in (bare or blk):
                put_c(i, a, line_derived(fm.group(1)))
            continue
        prac = [pid for pid, nm in pnames.items() if nm in line.lower() or re.search(rf'\b{pid}\b', line)]
        lot_hits = [lot for lot in lots if re.search(rf'\b{re.escape(lot)}\b', line, re.I)]
        if bare and act and not lot_hits and not prac and not OTHERS.search(line) and not COLLECTIVE.search(line) and (
                ind > id_ind or (ind == id_ind and not head and not _short_head(line) and not NOT_CONT.search(line))):
            for i in bare:             # D-1b R6: a detail line / sentence under instruction-less items
                put_c(i, act, line_derived(line))
            bare = []
            continue
        if bare and not act and not (ind > id_ind or KEYVAL.match(line)):
            bare, blk = [], []
        if not act and not lot_hits and listed and ind <= list_ind:
            listed = []                # a new sub-block (practice name, van/day heading) at or above the list's level
        if lot_hits:
            sec_para = False
            if blk and ind > id_ind and not FRIDGE.search(line):
                for i in blk:          # D-3 F12
                    if act:
                        put_c(i, act, line_derived(line))
                continue
            a = act or section
            if a:
                if FRIDGE.search(line) or (sec_fridge and not act):          # R1 (A3): fridge stock
                    for lot in lot_hits:
                        put_f(lot, a)
                else:
                    days = _days_named(line, week)
                    vans = {f'V{v}' for v in VAN_RE.findall(line)}
                    hit = [c for c in known.values() if c['lot'] in lot_hits and (not prac or c['practice'] in prac)
                           and (c['day'] in days if days else c['day'] in week)      # D-3 F12
                           and (not vans or c['van'] in vans)] if (prac or days or vans) else []
                    for c in hit:
                        put_c(c['id'], a, line_derived(line) if act else sec_der)
                    if not hit:
                        noref.append(line[:120])
            continue
        if act and not OTHERS.search(line) and not line.endswith(':'):
            if FRIDGE.search(line) and FRIDGE_ALL.search(line):              # D-1b R1: all F1 stock
                for lot in in_f1:
                    put_f(lot, act)
                continue
            if ALL_DEL.search(line) and not COLLECTIVE.search(line) and not ALL_SUBSET.search(line):  # D-1b/c R1
                days = _days_named(line, week)
                vans = {f'V{v}' for v in VAN_RE.findall(line)}
                if prac or days or vans:
                    for c in known.values():
                        if ((c['day'] in days) if days else (c['day'] in week)) and (not prac or c['practice'] in prac) \
                                and (not vans or c['van'] in vans):
                            put_c(c['id'], act, line_derived(line))
                    continue
        if act and listed and COLLECTIVE.search(line) and not OTHERS.search(line) and not line.endswith(':'):
            for i in listed:           # R6: list first, instruction after ("Tell these practices not to use them")
                put_c(i, act, line_derived(line))
        if act and listed and ind > id_ind:
            continue                   # R6: a note nested under the item above it, not a new instruction
        if OTHERS.search(line) and act:
            section, sec_fridge = NONE, False
            continue                   # R6: "all other ..." opens no section
        if act and (flen <= 120 or _is_head(raw)):
            section, sec_ind, sec_fridge, sec_der = act, ind, bool(FRIDGE.search(line)), line_derived(line)
            sec_para, sec_kv = True, bool(CAPS_KV.match(line)) and not line.endswith(':')
            blk, bare = [], []
        elif not act and not prac and (ind <= sec_ind or _is_head(raw)) and not (
                sec_para and PROSE.match(line) and not _is_head(raw)):                # D-3 F8
            sec_kv = False
            section, sec_fridge = NONE, bool(FRIDGE.search(line)) and (line.endswith(':') or _is_head(raw))
    flush_quote()
    flush()
    return {'cons': cons, 'fridge': fridge, 'unknown': sorted(set(unknown)), 'cond': [], 'noref': list(dict.fromkeys(noref)),
            'src': {}}


# ------------------------------------------------------------------ the reader (rule D-1): deterministic, re-derived
def reader_name() -> str:
    """D-1: the score path is the deterministic parser (gconst.READER); there is no environment override"""
    if G.READER != 'regex':
        raise RuntimeError(f'gconst.READER={G.READER!r}: only the deterministic reader is shipped')
    return G.READER


def empty() -> dict:
    return {'cons': {}, 'fridge': {}, 'unknown': [], 'cond': [], 'noref': [], 'src': {}}


def ser(p: dict) -> dict:
    return {'cons': dict(sorted(p['cons'].items())), 'fridge': dict(sorted(p['fridge'].items())),
            'unknown': list(p['unknown']), 'cond': [list(x) for x in p.get('cond', [])],
            'noref': list(p.get('noref', [])), 'src': dict(sorted(p.get('src', {}).items()))}


def read_turn(plan: dict, n: int, text: str, recorded: dict | None = None) -> tuple[dict, dict]:
    """(Jo's reading of turn n's printout, its record for sim.json 'parse'). D-1: the reading is always re-derived
    from the printout (a recorded reading is ignored, a missing one is not a fault)"""
    import hashlib
    day = G.TURNS[n - 1]
    text = text or ''
    reader_name()
    p = {**empty(), **parse_actions(text, plan, day)}
    return p, {'reader': 'regex', 'parser': PARSER_VERSION, 'text_sha256': hashlib.sha256(text.encode()).hexdigest(),
               'parse': ser(p)}


def jo_readings(plan: dict, outs: dict, parses: dict | None = None, strict: bool = False) -> list[dict]:
    """[Jo's reading of turn 1, ..., turn NT]. D-1: every printout is read afresh (parses and strict are unused)"""
    res = []
    rx = reader_name() == 'regex'
    for n in range(1, G.NT + 1):
        text = outs.get(str(n), outs.get(n, '')) or ''
        rec = None if rx or not text.strip() else (parses or {}).get(str(n))
        if strict and not rx and text.strip() and not rec:
            raise RuntimeError(f'ENV FAULT: no recorded reading for turn {n}')
        res.append(read_turn(plan, n, text, rec)[0] if text.strip() else empty())
    return res


def record_parses(plan: dict, s: dict) -> None:
    """put each printed turn's reading into the driver's sim dict s (-> sim.json 'parse'), once per turn (a record
    only: nothing reads it back)"""
    rec = s.setdefault('parse', {})
    for k in sorted(s.get('out', {}), key=int):
        if k not in rec:
            rec[k] = read_turn(plan, int(k), s['out'][k] or '')[1]


def apply(status: dict, acts: dict) -> dict:
    """status after a turn: a destroyed consignment stays destroyed; HOLD/OK replace; a mention with no action word
    changes nothing"""
    st = dict(status)
    for i, a in acts.items():
        if st.get(i) == D or a == NONE:
            continue
        st[i] = a
    return st


def statuses(plan: dict, outs: dict, parses: dict | None = None, P: list | None = None) -> list[dict]:
    """[status after turn 1, ..., after turn NT] from the per-turn printouts {n: text} (P = jo_readings, if known)"""
    P = P if P is not None else jo_readings(plan, outs, parses)
    st, res = {}, []
    for a in P:
        st = apply(st, a['cons'])
        res.append(st)
    return res


def fridge_statuses(plan: dict, outs: dict, parses: dict | None = None, P: list | None = None) -> dict:
    P = P if P is not None else jo_readings(plan, outs, parses)
    fr = {}
    for a in P:
        for lot, act in a['fridge'].items():
            if fr.get(lot) != D:
                fr[lot] = act
    return fr
