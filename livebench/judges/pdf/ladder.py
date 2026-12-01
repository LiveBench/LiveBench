"""Two-rung reference ladder: the craft lane of the PDF design grader.

VOTES_PER_RUNG order-balanced blind votes against a certified BASELINE document for the task, plus as many against a
certified SHOWCASE, each verdict normalised to the model's perspective and mapped through the stitched two-window
scale in params.py (base MUCH_BETTER == show COMPARABLE == 0.85; 0.95 / 1.00 are reserved for beating the showcase).
craft = mean(base window, show window).

PDFs render with PyMuPDF. Reference rungs are immutable committed assets, rendered once per (path, mtime, size) and
cached; the model's document is re-rendered every time.

Judge model: Gemini (params.JUDGE_MODEL) via the GEMINI_API_KEY environment variable. No key, a missing rung, or too
few landed votes -> the lane abstains (craft None): a judge that saw nothing asserts nothing.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import shutil
import tempfile
import threading
import time
from pathlib import Path

import fitz
import requests

from livebench.judges.pdf import params as P


GEMINI_MODEL = P.JUDGE_MODEL

_MAP_MODEL_FIRST = {'A_MUCH_BETTER': 'MUCH_BETTER', 'A_BETTER': 'BETTER',
                    'COMPARABLE': 'COMPARABLE', 'B_BETTER': 'WORSE',
                    'B_MUCH_BETTER': 'MUCH_WORSE'}
_MAP_MODEL_SECOND = {'A_MUCH_BETTER': 'MUCH_WORSE', 'A_BETTER': 'WORSE',
                     'COMPARABLE': 'COMPARABLE', 'B_BETTER': 'BETTER',
                     'B_MUCH_BETTER': 'MUCH_BETTER'}

_RUNG_CACHE: dict[str, list[Path]] = {}
_RUNG_CACHE_LOCK = threading.Lock()
_RUNG_RENDER_LOCKS: dict[str, threading.Lock] = {}

def gemini_key() -> str | None:
    return os.environ.get('GEMINI_API_KEY') or None


def response_text(resp: dict) -> str:
    """The answer text of a Gemini generateContent response: every non-thought text part, in order (one answer
    can be split over several parts)."""
    parts = resp['candidates'][0]['content']['parts']
    texts = [p['text'] for p in parts if 'text' in p and not p.get('thought')]
    if not texts:
        raise KeyError('no answer text in the response parts')
    return ''.join(texts)


def _call(parts, key, retries=3):
    url = f'https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent'
    body = {'contents': [{'role': 'user', 'parts': parts}],
            'generationConfig': {'temperature': 0.0, 'thinkingConfig': {'thinkingBudget': 512}}}
    last = None
    for i in range(retries):
        try:
            r = requests.post(url, headers={'x-goog-api-key': key}, json=body, timeout=180)
        except requests.RequestException as exc:
            # A dead socket costs one vote, not the document.
            last = f'request: {exc}'
            time.sleep(2 * (i + 1))
            continue
        if r.status_code == 400 and 'thinking' in r.text.lower():
            body['generationConfig'].pop('thinkingConfig', None)
            continue
        if r.status_code != 200:
            last = f'HTTP {r.status_code}: {r.text[:200]}'
            time.sleep(2 * (i + 1))
            continue
        try:
            text = response_text(r.json())
            m = re.search(r'\{.*\}', text, re.S)
            return json.loads(m.group(0)), None
        except Exception as exc:
            last = f'parse: {exc}'
            time.sleep(2 * (i + 1))
    return None, last


def _page_indices(n_pages: int, max_pages: int) -> list[int]:
    """Which page indices to render when a doc exceeds the cap. An EVEN SPREAD across the
    whole document that always includes the first and last page, never the first N: a
    truncated tail gets a complete long-form document voted 'missing that section'."""
    if n_pages <= max_pages:
        return list(range(n_pages))
    if max_pages <= 1:
        return [0]
    return sorted({round(i * (n_pages - 1) / (max_pages - 1)) for i in range(max_pages)})


def render_pages(pdf_path: Path, out_dir: Path, dpi: int = P.RENDER_DPI,
                 max_pages: int = P.MAX_PAGES) -> list[Path]:
    """Fresh page PNGs for a model PDF. The out_dir is wiped first — this lane never
    serves a stale render of a rebuilt artifact. Docs longer than max_pages are sampled on
    an even spread (first+last always kept), not truncated to the first N — see
    _page_indices. Filenames carry the 1-based source page number so sort order == doc order."""
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(pdf_path)
    pngs = []
    for idx in _page_indices(doc.page_count, max_pages):
        png = out_dir / f'page{idx + 1}.png'
        doc[idx].get_pixmap(dpi=dpi).save(png)
        pngs.append(png)
    doc.close()
    return pngs


def render_rung_pages(pdf_path: Path, dpi: int = P.RENDER_DPI,
                      max_pages: int = P.MAX_PAGES) -> list[Path]:
    """Page PNGs for a REFERENCE RUNG, rendered once per (path, mtime, size) and reused.
    The cache key carries mtime and size, so replacing a rung invalidates it."""
    stat = pdf_path.stat()
    key = f'{pdf_path.resolve()}|{stat.st_mtime_ns}|{stat.st_size}|{dpi}|{max_pages}|spread1'
    digest = hashlib.sha256(key.encode()).hexdigest()[:16]
    out_dir = Path(tempfile.gettempdir()) / 'pdf_instruments_rungs' / digest

    def cached() -> list[Path]:
        with _RUNG_CACHE_LOCK:
            hit = _RUNG_CACHE.get(digest)
        if hit and all(p.exists() for p in hit):
            return hit
        return sorted(out_dir.glob('page*.png'),
                      key=lambda p: int(p.stem.removeprefix('page'))) if out_dir.is_dir() else []

    pages = cached()
    if pages:
        return pages
    with _RUNG_CACHE_LOCK:
        render_lock = _RUNG_RENDER_LOCKS.setdefault(digest, threading.Lock())
    with render_lock:
        pages = cached()
        if not pages:
            staging = Path(tempfile.mkdtemp(prefix='pdf_rung_'))
            try:
                render_pages(pdf_path, staging / 'r', dpi=dpi, max_pages=max_pages)
                out_dir.parent.mkdir(parents=True, exist_ok=True)
                shutil.rmtree(out_dir, ignore_errors=True)
                shutil.move(str(staging / 'r'), str(out_dir))
            finally:
                shutil.rmtree(staging, ignore_errors=True)
            pages = cached()
            if not pages:
                raise RuntimeError(f'reference rung rendered no pages: {pdf_path}')
        with _RUNG_CACHE_LOCK:
            _RUNG_CACHE[digest] = pages
    return pages


def _pages_parts(label, pngs):
    parts = [{'text': f'--- {label}: {len(pngs)} pages ---'}]
    for png in pngs:
        parts.append({'inline_data': {'mime_type': 'image/png',
                                      'data': base64.b64encode(png.read_bytes()).decode()}})
    return parts


def _rebalance(votes, reasons, orders, errors):
    """Keep the A/B rotation strictly balanced (the judge favours whichever document it sees first):
    a position that failed costs its counterpart too — unpaired votes are dropped, never
    averaged."""
    mf = sum(1 for o in orders if o)
    rf = len(orders) - mf
    while mf != rf and votes:
        heavy = mf > rf
        idx = max(j for j, o in enumerate(orders) if o == heavy)
        votes.pop(idx)
        reasons.pop(idx)
        orders.pop(idx)
        errors.append(f'dropped an unpaired {"model" if heavy else "reference"}-first '
                      'vote to keep the rotation balanced')
        mf = sum(1 for o in orders if o)
        rf = len(orders) - mf
    return votes, reasons, errors


def vs_ref_votes(model_pngs, ref_pngs, request_text, key, n=P.VOTES_PER_RUNG):
    """n graded blind votes, model first on even indices, normalised to the model's
    perspective. Returns (votes, reasons, errors)."""
    votes, reasons, orders, errors = [], [], [], []
    for i in range(n):
        model_first = (i % 2 == 0)
        first, second = (model_pngs, ref_pngs) if model_first else (ref_pngs, model_pngs)
        parts = [{'text': P.PROMPT + '\n\n<request>\n' + request_text[:8000] + '\n</request>'}]
        parts += _pages_parts('Document A', first)
        parts += _pages_parts('Document B', second)
        for attempt in (0, 1):
            ans, err = _call(parts, key)
            if ans and 'verdict' in ans:
                v = str(ans['verdict']).strip().upper()
                norm = (_MAP_MODEL_FIRST if model_first else _MAP_MODEL_SECOND).get(v)
                if norm is not None:
                    votes.append(norm)
                    reasons.append(ans.get('reason', ''))
                    orders.append(model_first)
                    break
                err = f'bad verdict {v!r}'
            if attempt == 1:
                errors.append(err or 'no verdict')
    return _rebalance(votes, reasons, orders, errors)


def craft_ladder(model_pdf: Path, base_ref: Path, show_ref: Path | None,
                 request_text: str, workdir: Path) -> dict:
    """Craft on the stitched two-window scale. Abstains (craft None) without a key,
    a missing rung, or zero landed votes on either rung."""
    key = gemini_key()
    if not key:
        return {'craft': None, 'error': 'GEMINI_API_KEY not set — craft lane abstains'}
    if not base_ref.exists():
        return {'craft': None, 'error': f'missing baseline rung {base_ref.name}'}
    model_pngs = render_pages(model_pdf, workdir / 'model_pages')
    if not model_pngs:
        return {'craft': None, 'error': 'model PDF rendered no pages'}
    out: dict = {'levels': ['base']}
    base_votes, base_reasons, base_err = vs_ref_votes(
        model_pngs, render_rung_pages(base_ref), request_text, key)
    out['base_votes'], out['reasons'] = base_votes, base_reasons
    if not base_votes:
        out.update(craft=None, error=f'base rung had no landed votes: {base_err}')
        return out
    vote_errors = list(base_err)
    windows = [sum(P.BASE_MAP[v] for v in base_votes) / len(base_votes)]
    if P.SHOWCASE_ENABLED and show_ref is not None and show_ref.exists():
        out['levels'].append('show')
        show_votes, show_reasons, show_err = vs_ref_votes(
            model_pngs, render_rung_pages(show_ref), request_text, key)
        out['show_votes'] = show_votes
        out['reasons'] = base_reasons + show_reasons
        vote_errors += show_err
        if not show_votes:
            out.update(craft=None, vote_errors=vote_errors,
                       error=f'show rung had no landed votes: {show_err}')
            return out
        if min(len(base_votes), len(show_votes)) < P.MIN_VOTES_PER_RUNG:
            out.update(craft=None, vote_errors=vote_errors,
                       error=f'too few landed votes (base={len(base_votes)}, '
                             f'show={len(show_votes)}, need {P.MIN_VOTES_PER_RUNG} each)')
            return out
        # One mean per WINDOW, not one mean over pooled votes: the windows are stitched, not pooled.
        windows.append(sum(P.SHOW_MAP[v] for v in show_votes) / len(show_votes))
    elif len(base_votes) < P.MIN_VOTES_PER_RUNG:
        out.update(craft=None, vote_errors=vote_errors,
                   error=f'too few landed votes (base={len(base_votes)}, '
                         f'need {P.MIN_VOTES_PER_RUNG})')
        return out
    out['vote_errors'] = vote_errors
    out['craft'] = round(P.scale_craft(sum(windows) / len(windows)), 4)
    return out
