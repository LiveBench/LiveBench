"""Research grader: the report the model left on disk, graded by the task's deterministic answer key. No LLM.

The suite (livebench/runners/research.py) collects every top-level .md in the project directory, newest-modified first. Those
files are assembled into ONE graded document exactly as the scored pipeline builds it (assemble_document): each
non-empty file becomes a section headed "# Research Report <n>: <Title From Filename>", with the file's own headings
pushed down one level. The task's key then grades only the section titled after the output file the request names
(own_report). The seed files sit in the same directory and are collected too, so an input file is never graded in the
model's place.

  - No section for the named file: the model wrote no output, and the task scores 0 (lane `no_output`). A task listed
    in NEWEST_MD_FALLBACK is graded on its newest section that is not a seed file instead.
  - No document at all (nothing collected), or a key that raises: the grade abstains (score None with a reason). It is
    never a fabricated 0.

Keys live in livebench/judges/research_keys/<task_id>.py and expose grade(text) -> {'lines': [{'name', 'got', 'max', 'why'}...]}.
A keyed task scores sum(got) / sum(max), reported 0-100 to one decimal as the scored grader does, and returned in [0, 1].

Citations are checked against the task's closed pack of seed files (the key's atom map), not against web URLs: a keyed
task's sources are the files it was given.
"""
from __future__ import annotations

import importlib
import json
import re
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
TASKS_DIR = REPO_ROOT / 'tasks' / 'research'

# The output file each request names.
OUTPUT_FILE = {
    'residue_limit_v3': 'residue_limit_note.md',
}
KEYED_TASKS = frozenset(OUTPUT_FILE)
# Tasks whose document, when it has no section for the named file, is graded on its newest section that is not one of
# the task's seed files (the system prompt says "the newest one is treated as primary"). The scored grader applies this
# rule to a set of re-graded tasks only; residue_limit_v3 is not among them, so a note under any other name scores 0.
NEWEST_MD_FALLBACK: frozenset[str] = frozenset()
_SECTION = re.compile(r'(?m)^# Research Report \d+: (.+)$')


def increase_heading_levels(text: str) -> str:
    """Increase the heading level of all markdown headings by one level."""
    if not text:
        return text
    return '\n'.join('#' + line if line.strip().startswith('#') else line for line in text.split('\n'))


def assemble_document(contents: list[Optional[str]], filenames: list[str]) -> Optional[str]:
    """The graded document: one section per non-empty file, newest first, titled after its filename. None when every
    file is empty. Newlines are normalised as reading the document back as text does."""
    combined = []
    for i, content in enumerate(contents):
        if content is None or content == '':
            continue
        title = f'Research Report {i+1}'
        if i < len(filenames) and filenames[i]:
            filename = filenames[i]
            if filename.endswith('.md'):
                filename = filename[:-3]
            title += ': ' + filename.replace('_', ' ').replace('-', ' ').title()
        combined.append(f'# {title}\n')
        combined.append(increase_heading_levels(content))
    if not combined:
        return None
    return ('\n\n'.join(combined) + '\n').replace('\r\n', '\n').replace('\r', '\n')


def _norm(name: str) -> str:
    return re.sub(r'[^a-z0-9]', '', name.lower())


def task_record(task_id: str) -> dict:
    path = TASKS_DIR / task_id / 'records.jsonl'
    for line in path.read_text(encoding='utf-8').splitlines():
        if line.strip():
            rec = json.loads(line)
            if rec['task_id'] == task_id:
                return rec
    return {}


def seed_stems(task_id: str) -> set[str]:
    """The _norm'd stems of the task's seeded .md files: the runner collects them as top-level deliverables too."""
    seed_dir = task_record(task_id).get('seed_files_dir')
    return {_norm(f.stem) for f in (TASKS_DIR / seed_dir).glob('*.md')} if seed_dir else set()


def own_report(task_id: str, document: str, fallback: Optional[frozenset] = None) -> Optional[str]:
    """The section of the graded document that is the model's own output file, or None if it wrote none."""
    fallback = NEWEST_MD_FALLBACK if fallback is None else fallback
    heads = list(_SECTION.finditer(document))
    sections = [(_norm(m.group(1)), document[m.start():(heads[i + 1].start() if i + 1 < len(heads) else len(document))])
                for i, m in enumerate(heads)]
    want = _norm(Path(OUTPUT_FILE[task_id]).stem)
    found = next((text for title, text in sections if title == want), None)
    if found is None and task_id in fallback:
        seeds = seed_stems(task_id)
        found = next((text for title, text in sections if title not in seeds), None)
    return None if found is None else found.rstrip() + '\n'


def key_module(task_id: str):
    return importlib.import_module(f'livebench.judges.research_keys.{task_id}')


def grade_keyed(task_id: str, report: str) -> tuple[float, list[dict]]:
    """Run the deterministic key and normalise its rows to (0-100 score, lines)."""
    res = key_module(task_id).grade(report)
    rows = res.get('lines', []) if isinstance(res, dict) else (
        next((r for r in res if isinstance(r, list)), []) if isinstance(res, tuple) else res)
    got = mx = 0.0
    lines = []
    for r in rows:
        if isinstance(r, dict) and r.get('max'):
            got += r.get('got', 0)
            mx += r['max']
            lines.append({'item': r['name'], 'got': r.get('got', 0), 'max': r['max'], 'why': str(r.get('why', ''))[:200]})
        elif isinstance(r, (list, tuple)) and len(r) >= 5 and r[3]:
            got += r[2] or 0
            mx += r[3]
            lines.append({'item': r[1], 'got': r[2] or 0, 'max': r[3], 'why': str(r[5] if len(r) > 5 else '')[:200]})
    if not mx:
        raise ValueError(f'key for {task_id!r} returned no scoreable rows')
    return round(100 * got / mx, 1), lines


def _breakdown(lines: list[dict]) -> dict:
    got = sum(x['got'] for x in lines)
    possible = sum(x['max'] for x in lines)
    full = [x for x in lines if x['got'] >= x['max'] - 1e-6]
    zero = [x for x in lines if x['got'] <= 1e-6]
    return {'points_earned': round(got, 1), 'points_possible': possible, 'items_fully_earned': len(full),
            'items_zero': len(zero), 'items_total': len(lines),
            'scoring': '\n'.join(f"{x['got']:>6.1f}/{x['max']:<4} {x['item']}" + (f"  - {x['why']}" if x['why'] else '')
                                 for x in lines)}


def grade(task_id: str, contents: list[Optional[str]], filenames: list[str]) -> dict:
    """{'score': [0, 1] or None, 'reason', ...} for one run's collected top-level .md files (newest first)."""
    if task_id not in KEYED_TASKS:
        return {'score': None, 'reason': f'task {task_id!r} has no research key'}
    document = assemble_document(contents, filenames)
    if document is None:
        return {'score': None, 'reason': 'no non-empty top-level .md was collected: nothing to grade'}
    report = own_report(task_id, document)
    if report is None:
        return {'score': 0.0, 'lane': 'no_output', 'instrument_score': 0.0,
                'reason': f'no section titled after {OUTPUT_FILE[task_id]}: the model wrote no output'}
    try:
        score, lines = grade_keyed(task_id, report)
    except Exception as exc:  # an instrument error is unmeasured, never a fabricated 0
        return {'score': None, 'reason': f'key error: {type(exc).__name__}: {exc}'}
    return {'score': round(score / 100, 4), 'lane': 'keyed', 'instrument_score': score, 'reason': 'graded',
            'lines': lines, **_breakdown(lines)}
