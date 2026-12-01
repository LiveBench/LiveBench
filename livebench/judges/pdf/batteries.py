"""Geometry and text batteries for the PDF design grader: deterministic, no LLM.

Text helpers (load, text_of, present, markdown_leak, ...) feed the content lane in core.py; the geometry checks
(overlaps, clipped, empty_pages, bullet_text_collisions, ...) are the battery lane, run by core.script_verify.
"""
import re


# ---------- generic PDF checks ----------
def load(path):
    import fitz
    return fitz.open(path)


def present(t, s):
    t = t.replace('\u2019', "'").replace('\u2018', "'").replace('\u201c', '"').replace('\u201d', '"')
    s = s.replace('\u2019', "'").replace('\u2018', "'").replace('\u201c', '"').replace('\u201d', '"')
    """Wrap-proof substring test: a multi-word string that wraps across
    lines in the PDF has a newline inside it in raw get_text() output
    ('Continuous reconciliation' on a narrow card, all four
    annual-report titles). Compare whitespace-normalized on both sides.
    Long strings also get a letter-spacing-proof pass (
    'H A R V E S T  TA B L E' headings): all whitespace stripped +
    casefolded on both sides."""
    if s in t or re.sub(r'\s+', ' ', s) in re.sub(r'\s+', ' ', t):
        return True
    # Case-folded at ANY length: small caps is a normal typographic choice for
    # headings. The length guard below stays on the whitespace-STRIPPED variant,
    # which is the risky one: stripping spaces can join two words and let a short
    # needle match across a boundary.
    if re.sub(r'\s+', ' ', s).casefold() in re.sub(r'\s+', ' ', t).casefold():
        return True
    # Letter-spaced headings ("E n t r e\u0301 e s") are only visible to the
    # whitespace-STRIPPED pass. At 4+ characters a stripped match across a word
    # boundary is not a realistic false positive; below 4 the guard stays, because
    # 'Q1' or 'ln' would match inside ordinary words.
    if len(s) >= 4:
        return re.sub(r'\s+', '', s).casefold() in re.sub(r'\s+', '', t).casefold()
    return False


def text_of(doc, pages=None):
    return '\n'.join(doc[i].get_text() for i in range(doc.page_count)
                     if pages is None or i + 1 in pages)


def overlaps(doc, min_words=6):
    # chart/axis labels legitimately sit on chart images; only real text
    # blocks (>= min_words words) count as overlap victims
    # A block fully covered by the UNION of images sits on design panels or a
    # background (product PDFs tile pages with panel images and set text on
    # them, and the extractor can merge two panels' headings into one block).
    # Only a block PARTIALLY on an image is a collision.
    bad = []
    for i, page in enumerate(doc, 1):
        blocks = [b for b in page.get_text('blocks') if b[6] == 0 and b[4].strip()
                  and len(b[4].split()) >= min_words]
        imgs = [im['bbox'] for im in page.get_image_info()]
        if not imgs:
            continue
        for b in blocks:
            pts = [(b[0] + (b[2] - b[0]) * (k + .5) / 5, b[1] + (b[3] - b[1]) * (j + .5) / 5)
                   for k in range(5) for j in range(5)]
            cov = sum(1 for x, y in pts
                      if any(x0 <= x <= x1 and y0 <= y <= y1 for x0, y0, x1, y1 in imgs)) / 25
            if 0.04 < cov < 0.96:
                bad.append(i)
    return sorted(set(bad))


def clipped(doc, margin=0):
    bad = []
    for i, page in enumerate(doc, 1):
        pr = page.rect
        for b in page.get_text('blocks'):
            if b[6] == 0 and b[4].strip() and (
                    b[0] < pr.x0 - 2 + margin or b[1] < pr.y0 - 2 or
                    b[2] > pr.x1 + 2 - margin or b[3] > pr.y1 + 2):
                bad.append(i)
    return sorted(set(bad))


def footer_pagenums(doc, start=2):
    import fitz
    missing = []
    for i in range(start, doc.page_count + 1):
        page = doc[i - 1]
        pr = page.rect
        foot = page.get_text('text', clip=fitz.Rect(pr.x0, pr.y1 - 0.10 * pr.height, pr.x1, pr.y1))
        if str(i) not in foot:
            missing.append(i)
    return missing


def raster_count(doc, min_side=24):
    """Raster IMAGES, not rasterised rules.

    Chromium turns a CSS gradient into an image, so a hairline gradient rule arrives as
    a 494x3 pixel RGB image. A correct annual report carried twenty of them and failed
    `no_raster` - a check that exists because its brief says no photographs - while
    containing no photograph at all. Anything under `min_side` pixels in
    its shorter dimension is a rule, a gradient or a divider, and is not what any brief
    means by an image.
    """
    n = 0
    for p in doc:
        # get_images() lists real image XOBJECTS - embedded bitmaps. get_image_info()
        # also counts pattern and shading fills, and Chromium emits a CSS linear-gradient
        # as an axial shading PATTERN. A gradient is vector; only an embedded bitmap can
        # be a photograph.
        for im in p.get_images(full=True):
            if min(im[2], im[3]) >= min_side:
                n += 1
    return n


def heading_pages(doc, phrase):
    """Pages where `phrase` is set as a HEADING, by the rule _title_page uses.

    Written for briefs that forbid a SECTION: "do not do a Governance section this year
    - the AGM pack carries the full governance statement already". The spec forbade the
    word `governance` anywhere, which failed a document whose only mention is a one-line
    pointer saying the statement is in the AGM pack - exactly the compliant behaviour
   . A section announces itself with a heading, so that is what to forbid.
    """
    return [i + 1 for i in range(doc.page_count) if _heading_on(doc[i], phrase)]


def _heading_on(page, tn):
    """Is `tn` set as a heading on this page - bigger than the page's own body type, and
    filling most of its line? Both halves matter, and each was learned from a document
    that a weaker rule got wrong. See _title_page for the two cases."""
    lines, sizes = [], []
    for b in page.get_text('dict')['blocks']:
        for l in b.get('lines', []):
            spans = [s for s in l['spans'] if s['text'].strip()]
            if not spans:
                continue
            lines.append((re.sub(r'\s+', ' ', ' '.join(s['text'] for s in spans)),
                          max(s['size'] for s in spans)))
            sizes += [s['size'] for s in spans]
    if not sizes:
        return False
    sizes.sort()
    body = sizes[len(sizes) // 2]
    return any(size > body + 0.4 and _has(text, tn)
               and len(tn) >= 0.6 * len(text.strip())
               for text, size in lines)


def _flat(s):
    """Casefolded and whitespace-free, for headings a designer has letter-spaced.

    A catalogue sets its contents entries as "H A N D  T O O L S". Extraction keeps
    those spaces, so neither a plain nor a casefolded comparison finds "Hand tools" -
    which sent the contents-page finder to page 4 of a six-page catalogue whose
    contents are on page 2. Same class as the fix already in `present()`.
    """
    return re.sub(r'\s+', '', s).casefold()


def _has(hay, needle):
    return needle.casefold() in hay.casefold() or _flat(needle) in _flat(hay)


def _toc_page(doc, titles, window=6):
    """Index of the page that prints the contents list.

    This was hardcoded to page 2, and that cost a correct 15-page handbook every one
    of its nine TOC checks: it puts Defined Terms on page 2 and Contents
    on page 3, so every printed number read None while `actual` matched the contents
    listing itself. Front matter varies - cover, welcome, defined terms, contents -
    so find the page instead: within the opening `window` pages, the one carrying the
    most of the titles. Falls back to page 2 when no page carries a majority of them,
    which keeps the old behaviour for documents that have no findable contents page.
    """
    best, hits = None, 0
    for i in range(min(window, doc.page_count)):
        t = re.sub(r'\s+', ' ', doc[i].get_text())
        n = sum(1 for x in titles if _has(t, re.sub(r'\s+', ' ', x).strip()))
        if n > hits:
            best, hits = i, n
    return best if best is not None and hits >= max(2, len(titles) // 2) else 1


def _toc_rows(page, tol=3.5):
    """A contents page as visual rows: [(row text, [(number, x0), ...]), ...].

    Rows are words grouped by vertical centre - the row as the eye sees it, independent
    of block structure and content-stream order. Three real layouts defeated the
    previous "first number after the title in the extracted string" reading
   :

      * a spec title can be a PREFIX of the printed heading - `Chair` against
        "Chair's Introduction" - so what follows the title is "'s Introduction" and no
        number is found. Every one of an annual report's eight TOC checks failed that
        way on a contents page that is entirely correct.
      * a designed contents entry is a BAND, not a line: the annual report sets the
        title on one line, "01        3" beneath it, and a description under that.
      * text written late in the content stream (a repaired page number) extracts late,
        so it is not adjacent to its own title in the extracted string even though it
        sits on the same line of the page.

    Numbers keep their x so the caller can prefer the right-hand column, which is where
    a contents page puts page numbers and is what distinguishes the page number from a
    section number set at the left margin.
    """
    words = page.get_text('words')
    rows = []
    for w in sorted(words, key=lambda w: ((w[1] + w[3]) / 2, w[0])):
        mid = (w[1] + w[3]) / 2
        if rows and abs(rows[-1][0] - mid) <= tol:
            rows[-1][1].append(w)
        else:
            rows.append((mid, [w]))
    out = []
    for _mid, ws in rows:
        ws.sort(key=lambda w: w[0])
        text = re.sub(r'\s+', ' ', ' '.join(w[4] for w in ws)).strip()
        nums = [(int(w[4]), w[0]) for w in ws if w[4].isdigit() and len(w[4]) <= 3]
        out.append((text, nums))
    return out


def _printed_page(rows, tn, titles, width, band=2, col=0.55):
    """The page number a contents entry prints for title `tn`.

    Read in two passes, nearest first, because a page number belongs to the row it sits
    on before it belongs to the entry:

      1. the title's OWN row, taking a number in the right-hand column (x >= col of the
         page width). This is the ordinary contents row, "8 Insurance and Liability 13".
      2. only if that row has no number of its own, the next rows up to `band`, stopping
         before the next entry's title. This is the designed multi-line entry, where the
         title sits on one line and "01        3" beneath it.

    Taking the rightmost number across the whole band in one pass looked equivalent and
    was not: the handbook's own page number and its 8.1 subsection number sit half a
    point apart in the same column, so the band pass silently answered with the
    SUBSECTION's page and stopped reporting a real off-by-one.

    Right-hand column, not last-in-reading-order, because that is the column a contents
    page reserves for page numbers - a section number set at the left margin loses.
    """
    low = tn.casefold()
    others = [re.sub(r'\s+', ' ', x).strip().casefold() for x in titles
              if re.sub(r'\s+', ' ', x).strip().casefold() != low]
    for i, (text, nums) in enumerate(rows):
        if not _has(text, tn):
            continue
        own = [(n, x) for n, x in nums if x >= col * width]
        if own:
            return max(own, key=lambda t: t[1])[0]
        best = None
        for j in range(i + 1, min(i + band + 1, len(rows))):
            if any(_has(rows[j][0], o) for o in others):
                break                      # the next entry has started
            for n, x in rows[j][1]:
                if best is None or x > best[1]:
                    best = (n, x)
        if best:
            return best[0]
    return None


def _title_page(doc, tn, skip):
    """The page where a section actually STARTS, not the first page to mention it.

    Taking the first page containing the phrase made an annual report's correct contents
    page fail twice: its Year in Numbers spread quotes "Repairs and
    Maintenance" in a figure and the Chair's introduction names the "Community Fund"
    pages before either section begins, so the printed 6 and 8 were compared against 4
    and 3. A contents entry points at a HEADING, so take the EARLIEST page where the
    title appears in type bigger than that page's own body size, falling back to first
    mention when no line qualifies (a heading distinguished only by weight, or a title
    that wraps across lines).

    Earliest, not largest: a catalogue sets "Ironmongery" at 13pt where the section
    begins mid-page 4 and "Ironmongery (continued)" at 18pt where it opens page 5, so
    largest-wins pointed at the continuation and called a correct contents entry wrong
   . Comparing against each page's OWN body size is what excludes the
    running head, which is smaller than the copy rather than bigger.
    """
    plain = None
    for i in range(doc.page_count):
        if i == skip:
            continue
        if not _has(re.sub(r'\s+', ' ', doc[i].get_text()), tn):
            continue
        if plain is None:
            plain = i + 1
        # Size alone is not enough, which is why _heading_on also requires the title to
        # fill most of its line: a standfirst set slightly above body size can mention the
        # title pages before the section itself.
        if _heading_on(doc[i], tn):
            return i + 1
    return plain


def toc_match(doc, titles):
    """Printed TOC page numbers vs actual title pages.

    Whitespace-normalized on both sides: long headings wrap across lines in
    both the body and the TOC, and the raw-text substring search returned
    actual=None for every wrapped title.
    The printed number is the first standalone number AFTER the full title,
    so a year inside the title ('...Fiscal 2027') can no longer be misread
    as page 27. The contents page is located rather than assumed - see _toc_page."""
    tocp = _toc_page(doc, titles)
    # GEOMETRIC reading order, not content-stream order. A contents row is "title ...
    # number" on one line, and the printed number is found by reading forward from the
    # title - which only works if the extraction reads the page the way a reader does.
    # Unsorted, any text written late in the stream (e.g. an edited page number) lands
    # late in the extraction.
    rows = _toc_rows(doc[tocp])
    bad = []
    for t in titles:
        tn = re.sub(r'\s+', ' ', t).strip()
        # the contents page lists every title, so it can never be the answer to
        # "which page is this section on"
        # casefolded inside _title_page: a document may set its section headings in caps
        # ("HAND TOOLS") while the spec names them as the brief does
        actual = _title_page(doc, tn, tocp)
        printed = _printed_page(rows, tn, titles, doc[tocp].rect.width)
        if printed is None or actual is None or printed != actual:
            bad.append((t[:30], printed, actual))
    return bad


# ---------- v2 helpers ----------
def markdown_leak(t):
    """Markdown tokens that must never survive into a rendered document."""
    found = []
    # Markdown bold is a PAIR wrapping content: **like this**. A lone ** is not markup -
    # it is the conventional significance marker ("p = 0.004 **").
    if re.search(r'\*\*\S(?:[^*\n]|\*(?!\*))*\S\*\*', t):
        found.append('**')
    # same-line whitespace only: a bare '#' row-number column header extracts
    # as '#\nMilestone' and is not markdown
    if re.search(r'(?m)^\s*#{1,6}[ \t]+\S', t):
        found.append('#-heading')
    if '|---' in t or '| ---' in t:
        found.append('|---|')
    return found


def _filled_rects(page):
    out = []
    for d in page.get_drawings():
        if d.get('fill') is None:
            continue
        got_re = False
        for it in d['items']:
            if it[0] == 're':
                out.append(it[1])
                got_re = True
        if not got_re and d['rect'].width > 0:
            # curve/line-drawn shape (e.g. a rounded bar): use its bbox
            out.append(d['rect'])
    return out


def bar_groups(page, min_len=15):
    """Groups of aligned filled rects that look like chart bars.
    Returns list of lists of bar lengths (heights for vertical groups,
    widths for horizontal groups)."""
    rects = [r for r in _filled_rects(page) if r.width >= 3 and r.height >= 3]
    groups = []
    vert = sorted([r for r in rects if r.height > r.width and r.height >= min_len
                   and r.width <= 80], key=lambda r: r.y1)
    i = 0
    while i < len(vert):
        grp = [vert[i]]
        for r in vert[i + 1:]:
            if abs(r.y1 - grp[0].y1) <= 6:
                grp.append(r)
        if len(grp) >= 2:
            groups.append(sorted(g.height for g in grp))
        i += len(grp)
    horiz = sorted([r for r in rects if r.width > r.height and r.width >= min_len
                    and r.height <= 80], key=lambda r: r.x0)
    i = 0
    while i < len(horiz):
        grp = [horiz[i]]
        for r in horiz[i + 1:]:
            if abs(r.x0 - grp[0].x0) <= 6:
                grp.append(r)
        if len(grp) >= 2:
            groups.append(sorted(g.width for g in grp))
        i += len(grp)
    return groups


def baseline_groups(page, min_h=8):
    """Filled rects of ANY aspect grouped by shared bottom edge (a short
    fat bar next to a tall bar still shares the baseline)."""
    rects = [r for r in _filled_rects(page)
             if 4 <= r.width <= 140 and r.height >= min_h]
    rects.sort(key=lambda r: r.y1)
    groups, i = [], 0
    while i < len(rects):
        grp = [rects[i]]
        for r in rects[i + 1:]:
            if abs(r.y1 - grp[0].y1) <= 6:
                grp.append(r)
        if len(grp) >= 2:
            groups.append(sorted(g.height for g in grp))
        i += len(grp)
    return groups


def bar_pair_ratio_ok(doc, pages, ratio, tol, min_len=15):
    """Any group on the pages contains a bar pair whose short/tall ratio
    matches `ratio` within tol (fraction)."""
    lo, hi = ratio * (1 - tol), ratio * (1 + tol)
    best = []
    for i in pages:
        if i < 1 or i > doc.page_count:
            continue
        for grp in bar_groups(doc[i - 1], min_len=min_len) + baseline_groups(doc[i - 1]):
            for a in range(len(grp)):
                for b in range(a + 1, len(grp)):
                    r = grp[a] / grp[b]
                    best.append(round(r, 3))
                    if lo <= r <= hi:
                        return True, r
    return False, (max(best, key=lambda x: -abs(x - ratio)) if best else None)


def circles_with_digits(doc):
    """(page, cx, cy, radius, digit, dx, dy) for each filled near-circle
    marker containing a step digit 1-12."""
    hits = []
    for pno, page in enumerate(doc, 1):
        circles = []
        for d in page.get_drawings():
            if d.get('fill') is None:
                continue
            r = d['rect']
            if r.width < 8 or r.width > 45 or r.height < 8:
                continue
            if not (0.72 <= r.width / max(0.1, r.height) <= 1.38):
                continue
            has_curve = any(it[0] == 'c' for it in d['items'])
            is_rect_only = all(it[0] == 're' for it in d['items'])
            if has_curve or not is_rect_only:
                circles.append(r)
        words = [w for w in page.get_text('words') if w[4].strip().isdigit()
                 and 1 <= int(w[4]) <= 12]
        for c in circles:
            cx, cy = (c.x0 + c.x1) / 2, (c.y0 + c.y1) / 2
            rad = (c.width + c.height) / 4
            for w in words:
                wx, wy = (w[0] + w[2]) / 2, (w[1] + w[3]) / 2
                if c.x0 <= wx <= c.x1 and c.y0 <= wy <= c.y1:
                    hits.append((pno, cx, cy, rad, int(w[4]), wx - cx, wy - cy))
                    break
    return hits


def empty_pages(doc, floor=0.54):
    """Body pages whose content (text + drawings, footer strip excluded)
    stops above `floor` of the page height (product-r2's half-empty
    spreads sat at 0.45-0.53; every acceptable page measured >=0.55)."""
    bad = []
    for pno in range(2, doc.page_count + 1):
        page = doc[pno - 1]
        H = page.rect.height
        maxy = 0
        for b in page.get_text('dict')['blocks']:
            for l in b.get('lines', []):
                for s in l['spans']:
                    if s['text'].strip() and s['bbox'][3] < H - 40:
                        maxy = max(maxy, s['bbox'][3])
        for d in page.get_drawings():
            r = d['rect']
            if r.y1 < H - 40 and r.width > 10 and r.height > 5:
                maxy = max(maxy, r.y1)
        if maxy / H < floor:
            bad.append((pno, round(maxy / H, 2)))
    return bad


def marker_collisions(doc, clearance=1.5):
    """List/timeline marker circles overlapping the text they mark
    (product-r2: 7.5pt circles ending at x=45, year text starting x=44).
    A marker left of a line's first span must clear it by >=1.5pt."""
    import fitz
    out = []
    for pno in range(2, doc.page_count + 1):
        page = doc[pno - 1]
        firsts = []
        for b in page.get_text('dict')['blocks']:
            for l in b.get('lines', []):
                spans = [s for s in l['spans'] if s['text'].strip()]
                if spans:
                    firsts.append(fitz.Rect(spans[0]['bbox']))
        for d in page.get_drawings():
            r = d['rect']
            if not (4 <= r.width <= 20 and 4 <= r.height <= 20):
                continue
            if not any(it[0] == 'c' for it in d['items']):
                continue
            for sr in firsts:
                v_over = min(r.y1, sr.y1) - max(r.y0, sr.y0)
                if v_over >= 3 and r.x0 < sr.x0 and r.x1 > sr.x0 - clearance:
                    out.append((pno, round(r.x0), round(r.y0)))
                    break
    return out


def hue_clashes(doc):
    """Distinct adjacent saturated color pairs with clashing hues (90-260
    degrees apart) on body pages. p-r1's navy-next-to-pink and h-r3's
    red/blue/purple pile-ups; clean designs measured 0-2 distinct pairs."""
    import colorsys

    import fitz
    seen = set()
    for pno in range(2, doc.page_count + 1):
        page = doc[pno - 1]
        sats = []
        for dr in page.get_drawings():
            f = dr.get('fill')
            r = dr['rect']
            if not f or r.width < 15 or r.height < 8 or r.width * r.height < 400:
                continue
            h, s, v = colorsys.rgb_to_hsv(*f)
            if s > 0.35 and v > 0.25:
                sats.append((r, h * 360))
        for i in range(len(sats)):
            for j in range(i + 1, len(sats)):
                r1, h1 = sats[i]
                r2, h2 = sats[j]
                if fitz.Rect(r1).intersects(fitz.Rect(r2) + (-4, -4, 4, 4)):
                    dh = min(abs(h1 - h2), 360 - abs(h1 - h2))
                    if 90 <= dh <= 260:
                        seen.add((pno, round(h1 / 10), round(h2 / 10)))
    return sorted(seen)


def bullet_text_collisions(doc, max_size=14):
    """Small filled shape (a bullet dot) whose box intersects a text span =
    the dot is drawn on top of the text. Built from a real
    'rešeren' defect the human caught and marker_collisions missed."""
    import fitz
    bad = []
    for pno, page in enumerate(doc, 1):
        spans = [fitz.Rect(s['bbox']) for b in page.get_text('dict')['blocks']
                 for l in b.get('lines', []) for s in l['spans'] if s['text'].strip()]
        drawings = page.get_drawings()
        # TOC dot-leader rows: >=4 tiny fills sharing a baseline across >20pt
        # are typography, not bullets
        rows = {}
        for dr in drawings:
            r = fitz.Rect(dr['rect'])
            if dr.get('fill') and r.width < 2.5 and r.height < 2.5:
                rows.setdefault(round(r.y0), []).append(r.x0)
        leader_ys = {y for y, xs in rows.items() if len(xs) >= 4 and max(xs) - min(xs) > 20}
        for dr in drawings:
            r = fitz.Rect(dr['rect'])
            if r.width < 2.5 and r.height < 2.5 and round(r.y0) in leader_ys:
                continue
            # A bullet is a DOT: roughly square and at least a couple of points tall.
            # Without this, a text UNDERLINE drawn as a thin rect would "collide" with the
            # very text it underlines. Same for hairline rules and dot leaders.
            thin = min(r.width, r.height) < 2.0
            stretched = max(r.width, r.height) > 3.0 * max(min(r.width, r.height), 0.1)
            if thin or stretched:
                continue
            if r.width <= max_size and r.height <= max_size and dr.get('fill'):
                # graze-proof (>=30% of dot width into the span); a span fully
                # inside the shape is a badge label (circled V/GF/digit), not a collision
                if any(r.intersects(s) and not r.contains(s) and abs(r.y0 - s.y0) < s.height
                       and min(r.x1, s.x1) - max(r.x0, s.x0) >= 0.3 * r.width
                       for s in spans):
                    bad.append((pno, round(r.x0, 1), round(r.y0, 1)))
    return bad


def table_column_misalignment(doc, tol=4.0, min_rows=4):
    """Table blocks where a column's edges wobble: a column is OK if its
    left edges OR right edges line up within tol. Cells = spans merged when
    closer than 8pt; only rows with >=3 cells and a consistent cell count
    form a table block (kills justified-prose false positives). Built
    from a real 'tables not aligned' verdict."""
    bad = []
    for pno, page in enumerate(doc, 1):
        rows = {}
        for b in page.get_text('dict')['blocks']:
            for l in b.get('lines', []):
                spans = sorted((s['bbox'][0], s['bbox'][2]) for s in l['spans'] if s['text'].strip())
                if not spans:
                    continue
                cells = [list(spans[0])]
                for x0, x1 in spans[1:]:
                    if x0 - cells[-1][1] < 8:
                        cells[-1][1] = max(cells[-1][1], x1)
                    else:
                        cells.append([x0, x1])
                if len(cells) >= 3:
                    rows.setdefault(round(l['bbox'][1] / 4), []).append(cells)
        flat = sorted((k, cells) for k, v in rows.items() for cells in v)
        block = []
        for k, cells in flat:
            if block and (k - block[-1][0] > 10 or len(cells) != len(block[-1][1])):
                if len(block) >= min_rows:
                    bad += _misaligned_cols(block, tol, pno)
                block = []
            block.append((k, cells))
        if len(block) >= min_rows:
            bad += _misaligned_cols(block, tol, pno)
    return bad


def _misaligned_cols(block, tol, pno):
    ncols = len(block[0][1])
    out = []
    for c in range(ncols):
        x0s = [row[c][0] for _, row in block]
        x1s = [row[c][1] for _, row in block]
        l = max(x0s) - min(x0s)
        r = max(x1s) - min(x1s)
        if l > tol and r > tol:
            out.append((pno, round(min(x0s), 1), round(min(l, r), 1)))
    return out


def decorative_curve_clusters(doc, min_curves=3, max_frac=0.15):
    """Compact cluster of stroked curve drawings with no text inside =
    decorative line-art motif (the brochure r1 gold arch). Genre specs
    decide whether it is allowed (diagrams in manuals/datasheets are)."""
    import fitz
    found = []
    for pno, page in enumerate(doc, 1):
        curves = []
        for dr in page.get_drawings():
            if any(it[0] == 'c' for it in dr['items']):
                curves.append(fitz.Rect(dr['rect']))
        if len(curves) < min_curves:
            continue
        curves.sort(key=lambda r: (r.y0, r.x0))
        used = [False] * len(curves)
        for i, r in enumerate(curves):
            if used[i]:
                continue
            cluster = fitz.Rect(r)
            members = [i]
            for j in range(i + 1, len(curves)):
                if not used[j] and fitz.Rect(cluster).intersects(curves[j] + (-20, -20, 20, 20)):
                    cluster |= curves[j]
                    members.append(j)
            if len(members) >= min_curves and cluster.get_area() < max_frac * page.rect.get_area():
                spans = [fitz.Rect(s['bbox']) for b in page.get_text('dict')['blocks']
                         for l in b.get('lines', []) for s in l['spans'] if s['text'].strip()]
                # text within 12pt = chart axis/annotation context, not decoration
                near = cluster + (-12, -12, 12, 12)
                if not any(near.intersects(s) for s in spans):
                    for m in members:
                        used[m] = True
                    found.append((pno, round(cluster.x0, 1), round(cluster.y0, 1),
                                  round(cluster.width, 1), len(members)))
    return found


def text_on_text(doc, min_frac=0.15):
    """AUDIT ONLY - not a gating check. Spans whose boxes overlap by more than
    min_frac of the smaller box.

    DEMOTED on measured evidence, before it ever gated. FP sweep:
    0 of 40 retired references and 3 of 20 model artifacts, which looked clean
    enough to gate. The maths sweep then found 80 hits in a single calculus paper,
    all of them CORRECT notation: 'x' under 'lim', '-> 2' under 'lim', a
    superscript over its base. Limits, summations, fractions and scripts overlap
    bounding boxes by design, and one of the six anchors is a calculus paper, so
    this check cannot gate. It is reported as an observation for a human or a
    judge to confirm. Not special-cased by exempting vertical-only overlaps under
    time pressure: that exemption would need its own adjudicated sweep to earn
    gating status, and an unadjudicated exemption is how a check quietly becomes
    a scoring lever.

    Added after a 37pt drop cap was found drawn on top of its own first
    line: nothing in the battery could see text-over-text, only markers over text.
    Same defect class as bullet_text_collisions, one level up.

    Only spans on the SAME line-ish band are compared and identical-position
    duplicates are ignored, because a PDF may legitimately paint the same glyph
    twice (bold simulation) at the same spot.
    """
    bad = []
    for pno, page in enumerate(doc, 1):
        spans = [s for b in page.get_text('dict')['blocks'] for l in b.get('lines', [])
                 for s in l['spans'] if s['text'].strip()]
        for i, a in enumerate(spans):
            ax0, ay0, ax1, ay1 = a['bbox']
            aa = max(1e-6, (ax1 - ax0) * (ay1 - ay0))
            for b in spans[i + 1:]:
                bx0, by0, bx1, by1 = b['bbox']
                if by0 > ay1 or by1 < ay0:
                    continue
                ba = max(1e-6, (bx1 - bx0) * (by1 - by0))
                ox = min(ax1, bx1) - max(ax0, bx0)
                oy = min(ay1, by1) - max(ay0, by0)
                if ox <= 0.4 or oy <= 0.4:
                    continue
                if abs(ax0 - bx0) < 0.4 and abs(ay0 - by0) < 0.4:
                    continue                      # same glyph painted twice
                frac = (ox * oy) / min(aa, ba)
                if frac > min_frac:
                    bad.append((pno, a['text'][:12].strip(), b['text'][:12].strip(),
                                round(frac, 2)))
    return bad
