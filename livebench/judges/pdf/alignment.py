"""Grid alignment - the defect class behind "the logo isn't aligned properly",
"the last page doesn't have the same alignment as the rest", and the page-3 band
whose labels hung off the left edge while the page below sat on a 17mm column.

Three checks, deliberately narrow so that a centred title, a right-aligned folio
or an indented pull quote is not a violation:

  band_type_alignment   For every FULL-WIDTH band (a filled rect spanning the
                        page), the left edge of the type inside it must sit on one
                        of the page's dominant text edges. A band is the one
                        element that bleeds past the margin, so its type is the
                        thing that has to be re-aligned by hand - and the thing
                        that gets forgotten.
  stacked_strips        Two full-width bands within STACK_GAP pt of each other
                        must share their internal cell boundaries. A KPI strip
                        split on page width above cards split on content width is
                        the failure this catches.
  cross_page_grid       The content margin (dominant left/right) and the first
                        baseline must be identical on every page of a document,
                        within EDGE_Q. This is the last-page drift case.

Every threshold is here; nothing is tuned per document.
"""
from collections import Counter


EDGE_Q = 2.0          # pt: edges are quantised to this before comparison
BAND_MIN_W = 0.60     # fraction of page width for a rect to count as a band
BAND_MIN_H = 8.0      # pt: a rule is not a band
STACK_GAP = 30.0      # pt: bands closer than this are "stacked"
DOM_MIN = 2           # an edge must be used by this many elements to be dominant
SIG_W = 0.25          # fraction of page width for a text block to be significant


# ---- tiering, from a false-positive sweep ---------------------------
# Reference and model documents were swept before this was allowed to gate
# anything. Hit counts per class (reference / model):
#   band type            20 /  9   precise, matches the defect the human spotted
#   stacked bands         1 /  1   rare and specific
#   unique left edge     28 / 27   too noisy to gate: PyMuPDF merges paragraphs into
#                                  blocks, so multi-column and indented-list layouts
#                                  own unique lefts legitimately
#   cross-page margin     9 /  4   plausible, not yet eyeballed
#   baseline drift        8 /  2   plausible, not yet eyeballed
# So only the two precise classes GATE; the rest are reported at audit level until
# a human adjudication round says otherwise. An unadjudicated check never gates.
GATE_CLASSES = ('band at y=', 'stacked bands at y=')


def is_gating(line):
    return any(k in line for k in GATE_CLASSES)


def _q(v):
    return round(v / EDGE_Q) * EDGE_Q


def _page_facts(page):
    """(bands, text_blocks, dominant_lefts, dominant_rights) for one page."""
    W = page.rect.width
    blocks = []
    for b in page.get_text('dict')['blocks']:
        if b.get('type') != 0:
            continue
        x0, y0, x1, y1 = b['bbox']
        if (x1 - x0) >= SIG_W * W:
            blocks.append((x0, y0, x1, y1))
    bands = []
    for d in page.get_drawings():
        if not d.get('fill'):
            continue
        r = d['rect']
        if r.width >= BAND_MIN_W * W and r.height >= BAND_MIN_H:
            bands.append((r.x0, r.y0, r.x1, r.y1))
    lefts = Counter(_q(b[0]) for b in blocks)
    rights = Counter(_q(b[2]) for b in blocks)
    dom_l = {v for v, n in lefts.items() if n >= DOM_MIN}
    dom_r = {v for v, n in rights.items() if n >= DOM_MIN}
    return bands, blocks, dom_l, dom_r, lefts, rights


def _is_centred(b, ml, mr):
    """A centred block legitimately owns a unique left edge."""
    if mr is None:
        return False
    return abs((b[0] - ml) - (mr - b[2])) <= 6.0 and (b[0] - ml) > 6.0


def check(pdf, first_page_is_cover=True):
    """Return a list of violation strings (empty when the grid is consistent).

    Calibrated against 40 retired references and 199 model artifacts before it was
    allowed to gate anything. Three exclusions were needed and each
    was a real false-positive class, not a softening:
      - page 1 is exempt from cross-page comparison: a cover or an opener
        legitimately bleeds and starts its type low down the page.
      - the RIGHT margin is not compared across pages: ragged-right text has no
        stable right edge, so the dominant right moves with the copy.
      - centred and right-aligned blocks are exempt from the unique-edge rule,
        because owning a unique left edge is what centring IS.
    """
    import fitz
    doc = fitz.open(pdf)
    out = []
    page_grid = []
    for pno, page in enumerate(doc, 1):
        W = page.rect.width
        bands, blocks, dom_l, dom_r, lefts, rights = _page_facts(page)
        if not dom_l:
            page_grid.append(None)
            continue
        margin_l, margin_r = min(dom_l), max(dom_r) if dom_r else None
        first_baseline = min((b[1] for b in blocks), default=None)
        page_grid.append((margin_l, margin_r, first_baseline))

        # 0. the user's rule: significant edges must collapse to a small set, and
        #    an edge owned by exactly one element is a violation
        for b in blocks:
            l = _q(b[0])
            if lefts[l] > 1 or l in dom_l:
                continue
            if _is_centred(b, margin_l, margin_r):
                continue
            if margin_r is not None and _q(b[2]) in dom_r:
                continue          # right-aligned to the grid
            if (b[2] - b[0]) < 0.45 * W:
                continue          # a caption or a folio is not a grid element
            out.append(f'p{pno} block at y={b[1]:.0f} owns a unique left edge '
                       f'x={l:.0f}pt (page column x={margin_l:.0f}pt)')

        # 1. type inside a full-width band must sit on a dominant page edge
        for (bx0, by0, bx1, by1) in bands:
            inside = [b for b in blocks if by0 - 2 <= b[1] and b[3] <= by1 + 2]
            if not inside:
                continue
            tl = _q(min(b[0] for b in inside))
            if tl not in dom_l and abs(tl - margin_l) > EDGE_Q * 2:
                out.append(f'p{pno} band at y={by0:.0f}: its type starts at x={tl:.0f}pt '
                           f'while the page column starts at x={margin_l:.0f}pt')

        # 2. stacked full-width bands must share internal cell boundaries
        fw = sorted(bands, key=lambda b: b[1])
        for a, b in zip(fw, fw[1:]):
            if b[1] - a[3] > STACK_GAP:
                continue
            ca = sorted({_q(t[0]) for t in blocks if a[1] - 2 <= t[1] and t[3] <= a[3] + 2})
            cb = sorted({_q(t[0]) for t in blocks if b[1] - 2 <= t[1] and t[3] <= b[3] + 2})
            if len(ca) > 1 and len(cb) > 1 and ca != cb:
                out.append(f'p{pno} stacked bands at y={a[1]:.0f} and y={b[1]:.0f}: cell '
                           f'boundaries {ca} vs {cb}')

    # 3. the grid must be the same document-wide
    body = [g for g in (page_grid[1:] if first_page_is_cover else page_grid) if g]
    if len(body) > 1:
        vals = {g[0] for g in body if g[0] is not None}
        if len(vals) > 1:
            out.append(f'cross-page left margin differs between body pages: '
                       f'{sorted(vals)}')
        tops = [g[2] for g in body if g[2] is not None]
        if len(tops) > 2:
            c = Counter(_q(t) for t in tops)
            common, n = c.most_common(1)[0]
            odd = [t for t in tops if abs(t - common) > 6 * EDGE_Q]
            if n >= len(tops) - 1 and len(odd) == 1:
                out.append(f'cross-page first baseline drifts on one body page: '
                           f'{odd[0]:.0f}pt vs {common:.0f}pt on the rest')
    doc.close()
    return out


def gating_violations(pdf):
    """Only the classes whose false-positive rate has been measured low enough."""
    return [v for v in check(pdf) if is_gating(v)]
