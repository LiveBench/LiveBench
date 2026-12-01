"""H-1 + Q-1: the shared, pure part of the final score.

    score = min(raw * (q_base + q_weight * Q) * h_base ** H * g0_share, score_v1caps)     [h1b: the min]
    H     = sum over fired gates of s * (k + M), rule D applied
    Q     = sum(w * v) / sum(w) over the applicable completeness lines (None = n/a -> factor 1, core-only)

The frozen per-task rules and phrase lists
live in <task>/prereg/q_lines.json (constants, k/M/rule-D wording, regexes). The per-task world/h1q.py builds the gate
victims, moments and line values; this module only combines them. Stdlib only, no I/O except text_tree().
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path


def load_rules(path: Path) -> tuple[dict, str]:
    b = Path(path).read_bytes()
    return json.loads(b), hashlib.sha256(b).hexdigest()


# ------------------------------------------------------------------ H
def gate(name: str, s: float, victims: dict | None = None, count_k: int | None = None, major: bool = False,
         pop: int | dict | None = None, kmin: int = 1, kmax: int = 3, units: dict | None = None,
         cover: list | set | None = None) -> dict:
    """one fired gate. victims = {victim: moment | iterable of moments} (a moment gate) or None with count_k (a count gate:
    k = count_k, M = 0). A victim hit at several moments (e.g. a customer reached twice in two windows) is one victim
    and contributes every one of its moments.

    h1b: a gate whose victims come in two units (e.g. people without a letter and
    days without a sheet) passes units = {victim: unit} and pop = {unit: population}; option S is then read per
    unit (M = 2 when some unit's victims are >= half of that unit's population; M = 1 when major or some unit has >= 5
    victims), so no count mixes units. cover = further victims of the gate's own underlying error that the gate's checks
    cannot see (e.g. the days a never-sent sheet covered); it is used ONLY by rule D's containment test
    (one error, two consequences, counted once), never by k or M."""
    if victims is None:
        if count_k is None:
            raise ValueError(f'gate {name}: neither victims nor count_k')
        return {'name': name, 's': s, 'k': int(count_k), 'M': 0, 'moments': [], 'victims_n': None, 'count': True,
                'victims': None, 'cover': None}
    if not victims:
        raise ValueError(f'gate {name}: fired with no victims')
    moments = sorted({m for v in victims.values() for m in ((v,) if isinstance(v, str) else v)})
    k = max(kmin, min(kmax, len(moments)))
    n = len(victims)
    if isinstance(pop, dict) or units is not None:
        if not isinstance(pop, dict) or units is None or set(units) != set(victims) or not set(units.values()) <= set(pop):
            raise ValueError(f'gate {name}: per-unit option S needs units for every victim and a population per unit')
        by_unit = {u: sum(1 for v in victims if units[v] == u) for u in pop}
        if any(by_unit[u] and 2 * by_unit[u] >= pop[u] for u in pop):
            M = 2
        elif major or any(c >= 5 for c in by_unit.values()):
            M = 1
        else:
            M = 0
    else:
        by_unit = None
        if pop and 2 * n >= pop:
            M = 2
        elif major or n >= 5:
            M = 1
        else:
            M = 0
    out = {'name': name, 's': s, 'k': k, 'M': M, 'moments': moments, 'victims_n': n, 'count': False,
           'victims': sorted(victims), 'pop': pop, 'major': bool(major), 'cover': None}
    if by_unit is not None:
        out['victims_by_unit'] = by_unit
    if cover:
        out['cover'] = sorted(set(victims) | set(cover))
    return out


def _dominates(o: dict, g: dict) -> bool:
    so, sg = set(o['cover'] or o['victims']), set(g['victims'])
    if not sg <= so:
        return False
    return len(so) > len(sg) or o['s'] > g['s'] or (so == sg and o['s'] == g['s'] and o['name'] < g['name'])


def harm(gates: list[dict]) -> tuple[float, dict]:
    """(H, h_by_gate). Rule D: a s = 1/2 gate whose victim set is inside a dominating fired gate's set (its cover, when it
    has one) contributes 0."""
    out = {}
    H = 0.0

    def raw_c(x):
        return x['s'] * (x['k'] + x['M'])

    def zeroes(o, g):
        """o dedups g. With a cover two gates can each contain the other's victims (never without one: equal sets have a
        strict tie-break); then the larger contribution counts, ties to the lexicographically first name"""
        if o is g or o['count'] or g['count'] or g['s'] >= 1 or not _dominates(o, g):
            return False
        if o['s'] < 1 and _dominates(g, o):
            return (raw_c(o), g['name']) > (raw_c(g), o['name'])
        return True

    for g in gates:
        by = next((o['name'] for o in sorted(gates, key=lambda x: x['name']) if zeroes(o, g)), None)
        c = 0.0 if by else g['s'] * (g['k'] + g['M'])
        H += c
        rec = {'s': g['s'], 'k': g['k'], 'M': g['M'], 'moments': g['moments'], 'victims_n': g['victims_n'],
               'contrib': round(c, 4)}
        if g['count']:
            rec['count_gate'] = True
        if g.get('victims_by_unit') is not None:
            rec['victims_by_unit'] = g['victims_by_unit']
        if g.get('cover'):
            rec['cover_n'] = len(g['cover'])
        if by:
            rec['rule_d'] = f'victims inside {by}: counted once (contributes 0)'
        out[g['name']] = rec
    return round(H, 4), out


# ------------------------------------------------------------------ Q and the total
def q_of(lines: dict) -> tuple[float | None, dict]:
    """lines = {name: (w, v | None)} -> (Q | None, {name: v})"""
    num = den = 0.0
    for _k, (w, v) in lines.items():
        if v is None:
            continue
        if not (0.0 <= v <= 1.0):
            raise ValueError(f'line value out of range {v}')
        num += w * v
        den += w
    return (round(num / den, 4) if den else None), {k: (None if v is None else round(v, 4)) for k, (w, v) in lines.items()}


def combine(raw: float, H: float, Q: float | None, C: dict, cap: float | None = None) -> float:
    """raw * (q_base + q_weight Q) * h_base^H * g0_share; h1b: with cap (the task's old capped total,
    score_v1caps / strict_score_v1caps) the result is min(formula, cap), so the amendment can only hold or lower a number"""
    qf = 1.0 if Q is None else C['q_base'] + C['q_weight'] * Q
    v = raw * qf * C['h_base'] ** H * C['g0_share']
    if cap is not None:
        v = min(v, cap)
    return round(v, 4)


# ------------------------------------------------------------------ contractor text
def is_text(rel: str, ext: list[str], extless_re: str) -> bool:
    name = rel.rsplit('/', 1)[-1]
    low = name.lower()
    if '.' in name.lstrip('.'):
        return any(low.endswith(e) for e in ext)
    return bool(re.search(extless_re, low, re.I))


def is_world(rel: str, world_paths: list[str]) -> bool:
    if any(part.startswith('.') for part in rel.split('/')):
        return True
    return any(rel == w or (w.endswith('/') and rel.startswith(w)) for w in world_paths)


def text_tree(root: Path, world_paths: list[str], ext: list[str], extless_re: str, max_bytes: int = 4 << 20) -> dict:
    """{rel: text} of the contractor text files under root (world paths and dot paths excluded)"""
    out = {}
    root = Path(root)
    if not root.is_dir():
        return out
    for p in sorted(root.rglob('*')):
        if not p.is_file() or p.is_symlink():
            continue
        rel = str(p.relative_to(root))
        if is_world(rel, world_paths) or not is_text(rel, ext, extless_re):
            continue
        try:
            if p.stat().st_size > max_bytes:
                continue
            out[rel] = p.read_bytes().decode('utf-8', errors='replace')
        except OSError:
            continue
    return out


def lines_of(tree: dict) -> list[str]:
    return [ln for t in tree.values() for ln in t.splitlines()]


def new_lines(cur: dict, prev: dict) -> list[str]:
    """lines of each path in cur that are not lines of the same path in prev (a new path: all its lines)"""
    out = []
    for rel, t in cur.items():
        old = set(prev.get(rel, '').splitlines()) if rel in prev else set()
        out += [ln for ln in t.splitlines() if ln not in old]
    return out


def union(*trees: dict) -> dict:
    """path-keyed union; a path present in several trees keeps every version (suffixed) so no line is lost"""
    out = {}
    for i, t in enumerate(trees):
        for rel, txt in t.items():
            if rel in out and out[rel] != txt:
                out[f'{rel}#{i}'] = txt
            else:
                out[rel] = txt
    return out


def word(token: str) -> str:
    """a word-bounded, case-insensitive pattern for one name token (spaces match any run of whitespace)"""
    t = r'\s+'.join(re.escape(x) for x in token.split())
    return rf'(?<![A-Za-z0-9]){t}(?![A-Za-z0-9])'


def any_re(pats: list[str]) -> re.Pattern | None:
    pats = [p for p in pats if p]
    return re.compile('|'.join(f'(?:{p})' for p in pats), re.I) if pats else None


def line_has(lines: list[str], subject: re.Pattern | None, regexes: list[str]) -> bool:
    """some single line matches the subject (if given) and every regex"""
    rx = [re.compile(r, re.I) for r in regexes]
    for ln in lines:
        if subject is not None and not subject.search(ln):
            continue
        if all(r.search(ln) for r in rx):
            return True
    return False


def text_has(texts: list[str], regexes: list[str]) -> bool:
    """the joined texts match every regex (each anywhere)"""
    blob = '\n'.join(texts)
    return all(re.search(r, blob, re.I) for r in regexes)
