"""Design grader: a PDF the model built from a brief, graded on the runner from the file alone.

Three lanes, each from the task's judgespec (tasks/design/<task>/judgespec.json) and reference documents:

  CONTENT  the brief's checkable requirements, each pass/fail (livebench/judges/pdf/core.binary_core): required and absent
           strings, values derived from the inputs, each value co-located with the thing it belongs to, page count,
           no leaked markdown, ... A vacuous-pass guard credits the absence checks only when at least half of the
           presence checks pass. content = passed / checks.
  BATTERY  geometry the spec's observations declare as `script:` checks (livebench/judges/pdf/core.script_verify): no text
           overlapping a panel, nothing clipped, no underfilled page, no bullet drawn over its own text. Checks that
           report without debiting (audit-only) are left out. battery = passed / checked (1.0 when none apply).
  CRAFT    blind pairwise votes by a vision model (livebench/judges/pdf/ladder.py) of the document against two certified
           reference documents for the same request, a competent baseline and a showcase, order-balanced, mapped to
           one 0-1 scale.

  discriminators:  base = 100 * content * (0.25 + 0.15 * battery + 0.60 * craft)
  anchors:         base = 100 * content * (0.55 + 0.45 * battery)          (no craft lane)

Content is multiplicative: a polished document with the wrong prices scores low, and no polish lifts it.

  STRICT   then a two-family strict design review (livebench/judges/pdf/strict.py) lowers the base score by the visible defects
           it finds, and never raises it: overall = strict(base, defect points). This is how the scored design tasks are
           judged (a task's `_v2` score is its `_v1` run re-judged with this review). It needs ANTHROPIC_API_KEY and
           GEMINI_API_KEY, and leaves out the reviewer from the measured model's own family.

Abstain, never a fabricated 0: no PDF, an unreadable file, no judgespec, a missing reference, no GEMINI_API_KEY, too
few landed craft votes, or a strict review that cannot run give score None with the reason (the base lanes are kept). A reporting layer decides what an unmeasured task counts as
(re-judge it once; what is still unmeasured then is a failure). The returned `score` is overall / 100.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional

from livebench.judges.pdf import core as TJ
from livebench.judges.pdf import params as P
from livebench.judges.pdf import strict as SR
from livebench.judges.pdf.ladder import craft_ladder

STRICT_KEYS = {'anthropic': 'ANTHROPIC_API_KEY', 'gemini': 'GEMINI_API_KEY'}


def _abstain(reason: str) -> dict:
    return {'score': None, 'overall': None, 'reason': reason}


def grade(task_id: str, task_dir: Path, request_text: str, pdf_path: Optional[Path], workdir: Path,
          model_names: tuple[str, ...] = ()) -> dict:
    """The score and its evidence for one document. `task_dir` holds judgespec.json and refs/{base,show}_v1.pdf;
    `model_names` (the measured model's id and display name) picks the strict reviewer to leave out."""
    spec_path = task_dir / 'judgespec.json'
    if not spec_path.exists():
        return _abstain(f'no judgespec for task {task_id!r}')
    if pdf_path is None or pdf_path.suffix.lower() != '.pdf':
        return _abstain(f'no .pdf deliverable for task {task_id!r} (got {pdf_path}): the instruments have no signal')

    spec = json.loads(spec_path.read_text())
    workdir.mkdir(parents=True, exist_ok=True)
    try:
        core = TJ.binary_core(spec, str(pdf_path))
        content = sum(bool(v) for v in core.values()) / max(1, len(core))
        battery: dict[str, dict] = {}
        for o in spec.get('observations', []):
            if o['verify'].startswith('script:'):
                ok, measure = TJ.script_verify(o['verify'], str(pdf_path), spec)
                if ok is not None:
                    battery[o['id']] = {'pass': ok, 'script': measure}
        bscore = (sum(1 for v in battery.values() if v['pass']) / len(battery)) if battery else 1.0
    except Exception as exc:  # an instrument error is unmeasured, not a 0
        return _abstain(f'instrument error: {type(exc).__name__}: {exc}')

    w_floor, w_batt, w_craft = P.weights_for(task_id)
    refs = task_dir / 'refs'
    ladder_info: dict[str, Any] = {}
    craft = None
    if w_craft > 0:
        if not request_text:
            return _abstain(f'no request text for craft task {task_id!r}')
        # A configured rung whose file is missing is a broken instrument: abstain, never rescale the craft ceiling.
        wants = P.references_for(task_id)
        missing = [r for r in wants if not (refs / f'{r}_v1.pdf').exists()]
        if missing:
            return _abstain(f'missing reference rung(s) {missing} for {task_id!r}')
        show = (refs / 'show_v1.pdf') if 'show' in wants else None
        ladder_info = craft_ladder(pdf_path, refs / 'base_v1.pdf', show, request_text, workdir)
        craft = ladder_info.get('craft')
        if craft is None:
            # Craft carries 60% of the scale; without it the number would come from a different instrument.
            out = _abstain(f'craft ladder abstained for {task_id!r}: {ladder_info.get("error")}')
            out.update(content_score=round(content, 4), battery_score=round(bscore, 4), content=core, battery=battery)
            return out
        overall = round(100.0 * content * (w_floor + w_batt * bscore + w_craft * craft), 2)
    else:
        overall = round(100.0 * content * (w_floor + w_batt * bscore), 2)

    base = {
        'base_overall': overall,
        'content_score': round(content, 4), 'battery_score': round(bscore, 4), 'craft': craft,
        'content': core, 'battery': battery, 'failed_content_checks': [k for k, v in core.items() if not v]}
    own = SR.own_family(list(model_names))
    needed = {STRICT_KEYS[v['protocol']] for n, v in SR.REVIEWERS.items() if n != own}
    missing_keys = sorted(k for k in needed if not os.environ.get(k))
    if missing_keys:
        return {**_abstain(f'strict review needs {missing_keys}'), **base}
    review = SR.strict_review(overall, pdf_path, request_text, workdir, list(model_names))
    if review['strict'] is None:
        return {**_abstain(f'strict review abstained: {review["error"]}'), **base, 'strict_review': review}
    overall = review['strict']

    return {
        'score': round(overall / 100.0, 4), 'overall': overall, 'base_overall': base['base_overall'], 'reason': 'graded',
        'strict_review': {k: review.get(k) for k in ('pts', 'reviews', 'own_family', 'pages')},
        'content_score': round(content, 4), 'battery_score': round(bscore, 4), 'craft': craft,
        'content': core, 'battery': battery,
        'failed_content_checks': [k for k, v in core.items() if not v],
        'ladder': {k: ladder_info.get(k) for k in ('levels', 'base_votes', 'show_votes', 'reasons', 'vote_errors')}
        if ladder_info else None,
        'weights': [w_floor, w_batt, w_craft], 'params_version': P.PARAMS_VERSION,
        'references_version': P.REF_VERSION, 'scoring_path': 'craft_ladder' if w_craft > 0 else 'anchor',
    }
