"""Strict design review: the last stage of the design score. It only ever lowers the base score.

The base score (livebench/judges/design.py: content x battery x craft ladder) can over-credit a document with visible defects. The
review lowers it by those defects. Two reviewer families each make one call per document: the document's sampled pages
(up to 6, evenly spaced, 1240px wide) plus the brief. Each returns a craft ceiling and a list of issues, each tiered
major or visible under strict_policy.md. The prompt and policy are verbatim from the scored grader.

  pts per family  = ceiling - max(30, ceiling - MAJOR schedule - min(24, 3 * VISIBLE))     schedule 10, 7, 6, then 5
  pts             = mean over families (the reviewer of the model's own family is left out and the other stands in,
                    shifted by the families' mean gap in points: REVIEWERS[...]['level'], pinned from the scored pool)
  strict          = min(old, max(30, old - max(0, pts - 0.5 * (95 - old))))

`old` is the base score x 100. The 0.5 * (95 - old) term is the overlap allowance: the craft votes have already marked a
low document down for some of the same defects. A document with no defects keeps its base score. Only defect points are
used. The review's absolute level (its ceiling) never raises or cuts a clean document.

Reviewers (provider ids; keys ANTHROPIC_API_KEY and GEMINI_API_KEY): claude-opus-5-5 with no thinking, and
gemini-3.8-flash at thinking level 'low'. Both run at temperature 0 with up to 8192 output tokens and 3 attempts.
A reviewer that cannot be called, or answers unparseable JSON three times, makes the review abstain. It never falls back
to the base score silently.
"""
from __future__ import annotations

import base64
import functools
import json
import re
import shutil
import statistics
import subprocess
from pathlib import Path
from typing import Callable, Optional

from livebench.harness.config import ModelConfig
from livebench.harness.llm.litellm_model import LitellmModel

POLICY = (Path(__file__).resolve().parent / 'strict_policy.md').read_text()
PROMPT = """You are a demanding human design reviewer judging the visual craft of ONE document (a PDF deliverable, or a Word document
rendered to PDF). You see its pages as images, in order; the label before each image is its real page number (long documents show up to 6
evenly spaced pages). The brief it was made from is below; use it only to tell deliberate/requested choices (mandated content, brand
colours, length) from defects, not to grade content.

Renderer note: Word documents were rendered on a machine lacking Georgia and most brand fonts, so they show fallback fonts (DejaVu,
Liberation). Never charge font substitution or "wrong font".

Severity policy (written for slides; apply it to document pages the same way):
---
{policy}
---

Step 1, ceiling: how polished is the overall design before defects? Anchors: 94-95 agency-polished, deliberate typographic system,
designed layout; 90-92 clearly designed and consistent; 87-89 tidy, some designed elements; 84-86 competent but plain (default-styled
Word/report look, little hierarchy or layout design); below 84 crude.
Step 2, issues a careful reader notices at normal full-page viewing. Look specifically for: a page mid-document whose content stops well
short of the bottom for no reason (not the end of a section or chapter), a one-page document (poster, one-pager, flyer) that leaves a large
unfilled band, or a footer band floating mid-page (the last page of a multi-page document ending partway down is normal: charge it only
when it holds a stray line or two that spilled over, as visible; a cover with deliberate generous whitespace is a design choice: charge a
cover only when it looks broken, not because it is sparse); collapsed or excessive word
spacing, rivers from justification; dangling punctuation or orphan words in titles and headings; table columns so narrow that cells wrap
into ragged 3+ line stacks; tables or boxes hanging outside the text margin or misaligned with the body; elements butting against each
other with no spacing (paragraph against table, box against heading); text jammed against band/box edges; content bleeding off the page;
inconsistent type (sizes, families, numbering) between sibling elements; low-contrast small text. A pattern repeated across pages is ONE
issue. Tiers: major = looks broken or amateur; visible = noticed at a glance; do not list ignorable items.

Return ONLY JSON: {{"ceiling": int, "issues": [{{"page": int, "kind": "short_snake_case", "tier": "major"|"visible", "what": "<=20 words"}}]}}

Brief:
{brief}"""

# family: the leaderboard name of the model each reviewer belongs to (left out on that model's own documents).
# level: the family's mean defect points over the scored calibration pool's documents (386 documents no family owns),
# which shifts the stand-in when one family is left out.
REVIEWERS = {
    'claude-opus-5-5': {'protocol': 'anthropic', 'effort': None, 'family': 'claude-opus-5.5', 'level': 12.867875647668393},
    'gemini-3.8-flash': {'protocol': 'gemini', 'effort': 'low', 'family': 'gemini-3.8-flash', 'level': 3.569948186528497},
}
REVIEW_MAX_OUTPUT_TOKENS = 8192
REVIEW_TIMEOUT_S = 400
REVIEW_ATTEMPTS = 3
REVIEW_PAGES = 6
REVIEW_PAGE_WIDTH = 1240
BRIEF_CHARS = 4000
SCHEDULE = [10, 7, 6]
OVERLAP, OVERLAP_K, FLOOR = 0.5, 95, 30


def sample_pages(n: int, k: int = REVIEW_PAGES) -> list[int]:
    """Up to k evenly spaced 1-based page numbers, first and last included."""
    return sorted({round(1 + i * (n - 1) / (k - 1)) for i in range(k)}) if n > k else list(range(1, n + 1))


def render_pages(pdf: Path, out: Path) -> list[Path]:
    """The sampled pages as NN.png (NN = the real page number), 1240px wide: pdftoppm, as the scored review rendered them,
    or PyMuPDF at the same width when poppler is not installed."""
    import fitz
    out.mkdir(parents=True, exist_ok=True)
    with fitz.open(pdf) as doc:
        n = doc.page_count
        pngs = []
        for p in sample_pages(n):
            o = out / f'{p:02d}'
            if shutil.which('pdftoppm'):
                subprocess.run(['pdftoppm', '-png', '-singlefile', '-f', str(p), '-l', str(p), '-scale-to-x',
                                str(REVIEW_PAGE_WIDTH), '-scale-to-y', '-1', str(pdf), str(o)], capture_output=True, timeout=120)
            if not o.with_suffix('.png').exists():
                page = doc[p - 1]
                page.get_pixmap(matrix=fitz.Matrix(REVIEW_PAGE_WIDTH / page.rect.width, REVIEW_PAGE_WIDTH / page.rect.width)
                                ).save(str(o.with_suffix('.png')))
            pngs.append(o.with_suffix('.png'))
    return pngs


@functools.cache
def _model(name: str) -> LitellmModel:
    r = REVIEWERS[name]
    cfg = ModelConfig(protocol=r['protocol'], model=name, display_name=name, temperature=0, effort=r['effort'],
                      max_output_tokens=REVIEW_MAX_OUTPUT_TOKENS, extra_kwargs={'timeout': REVIEW_TIMEOUT_S})
    return LitellmModel(cfg, max_retries=3)


def _ask(name: str, content: list[dict]) -> str:
    return _model(name).chat([{'role': 'user', 'content': content}], []).content or ''


def review(name: str, pngs: list[Path], brief: str, ask: Optional[Callable] = None) -> dict:
    """One reviewer's {'ceiling', 'issues'} for one document, or {'ERR': ...}."""
    content = [{'type': 'text', 'text': PROMPT.format(policy=POLICY, brief=brief[:BRIEF_CHARS] if brief else '(none)')}]
    for p in sorted(pngs):
        content += [{'type': 'text', 'text': 'Page %d:' % int(p.name[:2])},
                    {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(p.read_bytes()).decode()}}]
    err = ''
    for _ in range(REVIEW_ATTEMPTS):
        try:
            txt = (ask or _ask)(name, content)
            j = json.loads(txt[txt.find('{'): txt.rfind('}') + 1])
            return {'ceiling': int(j['ceiling']), 'issues': j.get('issues', [])}
        except Exception as exc:  # a failed attempt is retried; three failures abstain
            err = f'{type(exc).__name__}: {str(exc)[:150]}'
    return {'ERR': err}


def defect_points(ceiling: int, issues: list[dict]) -> int:
    tiers = [i.get('tier') for i in issues]
    major = sum(SCHEDULE[i] if i < len(SCHEDULE) else 5 for i in range(tiers.count('major')))
    return ceiling - max(FLOOR, ceiling - major - min(24, 3 * tiers.count('visible')))


def strict(old: float, pts: float) -> float:
    """Never raises a score; the floor applies only to scores above it."""
    return min(old, max(FLOOR, old - max(0, pts - OVERLAP * max(0, OVERLAP_K - old))))


def _norm(name: str) -> str:
    return re.sub(r'[^a-z0-9]', '', name.lower())


def own_family(model_names: list[str]) -> Optional[str]:
    """The reviewer whose family is the model under test, if any (matched on the model id or display name)."""
    names = {_norm(n) for n in model_names if n}
    return next((r for r, v in REVIEWERS.items() if _norm(v['family']) in names or _norm(r) in names), None)


def strict_review(old: float, pdf: Path, brief: str, workdir: Path, model_names: list[str],
                  ask: Optional[Callable] = None) -> dict:
    """{'strict': score 0-100 or None, 'pts', 'reviews', 'own_family', 'error'}."""
    pngs = render_pages(pdf, workdir / 'review_pages')
    if not pngs:
        return {'strict': None, 'error': 'no pages rendered'}
    own = own_family(model_names)
    reviews = {name: review(name, pngs, brief, ask) for name in REVIEWERS if name != own}
    bad = {n: r['ERR'] for n, r in reviews.items() if 'ERR' in r}
    if bad:
        return {'strict': None, 'error': f'review failed: {bad}', 'reviews': reviews, 'own_family': own}
    raw = {n: defect_points(r['ceiling'], r['issues']) for n, r in reviews.items()}
    stand_in = statistics.mean(raw[n] - REVIEWERS[n]['level'] for n in raw)
    pts = statistics.mean(raw[n] if n in raw else stand_in + REVIEWERS[n]['level'] for n in REVIEWERS)
    return {'strict': round(strict(old, pts), 2), 'pts': pts, 'reviews': reviews, 'own_family': own, 'error': None,
            'pages': [int(p.name[:2]) for p in pngs]}
