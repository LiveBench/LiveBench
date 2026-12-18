"""Content lane of the PDF design grader: the deterministic checks a task's judgespec declares.

binary_core(spec, pdf) runs the spec's content checks (required and absent strings, derived regexes, co-location of
a value with its anchor, section order, tables, page counts, markdown leaks, ...) and returns {check: passed}.
script_verify(kind, pdf, spec) runs one geometry check of the battery lane (overlaps, clipping, page fill, ...);
it returns (passed, measure), or (None, measure) for a check that reports without debiting.
"""
import re

from livebench.judges.pdf import batteries as B


EVIDENCE_FLOOR = 0.5  # vacuous-pass guard, see binary_core


# Mathematical Alphanumeric Symbols (U+1D400-U+1D7FF) folded to ASCII. A document
# that sets its algebra properly writes f(x) with U+1D453 and U+1D465, not with the
# letters f and x; without folding, every maths check is a false negative against
# exactly the documents that did the typesetting right.
def _fold_math(t):
    out = []
    for ch in t:
        o = ord(ch)
        if 0x1D400 <= o <= 0x1D7FF:
            for base, start in ((0x41, 0x1D400), (0x61, 0x1D41A)):
                pass
            # map by unicode decomposition where available, else leave the char
            import unicodedata
            n = unicodedata.normalize('NFKC', ch)
            out.append(n if n.isascii() else ch)
        else:
            out.append(ch)
    return ''.join(out)


def norm(t):
    """Whitespace/quote-folded text for counting and co-location."""
    t = (t.replace('\u2019', "'").replace('\u2018', "'")
          .replace('\u201c', '"').replace('\u201d', '"')
          .replace('\u2013', '-').replace('\u2014', '-')
          .replace('\u2212', '-'))   # U+2212 MINUS, what a maths font sets
    t = _fold_math(t)
    t = re.sub(r'\s+', ' ', t)
    # THOUSANDS SEPARATORS. Print convention sets a thousands group with a thin space as
    # readily as with a comma ("68 083"). Normalising here fixes every spec at once: "68 083"
    # and "68,083" both become 68083, which `68,?083` still matches, and the forbidden-value
    # strings still catch a wrong total in either form.
    t = re.sub(r'(?<=\d)[\s\u00a0\u2009\u202f,](?=\d{3}(?!\d))', '', t)
    return t


def count_of(t, s):
    """Occurrences of s, wrap-proof and case-insensitive (present() casefolds,
    so a counting check must too or an ALL-CAPS heading reads as absent)."""
    return norm(t).casefold().count(norm(s).casefold())


def colocated(t, anchor, needle, window=160):
    """needle within `window` chars after any occurrence of anchor.

    Menu-class checks need this: '11.00' is live as the terrine price and dead as
    the nougat price, so a global presence test cannot express the requirement.
    Window measured on normalised text (a fixed [^.]{0,160} window broke on
    the decimal point inside money)."""
    nt, na, nn = norm(t).casefold(), norm(anchor).casefold(), norm(needle).casefold()
    for m in re.finditer(re.escape(na), nt):
        if nn in nt[m.end():m.end() + window]:
            return True
    return _spaced_out(nt, na, window, lambda seg: norm(needle).casefold() in seg
                       or re.sub(r'\s+', '', nn) in seg)


def regex_near(t, anchor, rx, window=160):
    """A regex match within `window` chars after any occurrence of anchor."""
    nt, na = norm(t), norm(anchor).casefold()
    for m in re.finditer(re.escape(na), nt.casefold()):
        if re.search(rx, nt[m.end():m.end() + window]):
            return True
    return _spaced_out(nt.casefold(), na, window, lambda seg: bool(re.search(rx, seg)))


def _spaced_out(nt, na, window, hit):
    """Retry an anchored search with ALL whitespace stripped from both sides.

    A designer letter-spaces display capitals, so the PDF carries
    "M E N U  D E G U S T A T I O N" and a literal anchor cannot see it - the same
    class `present()` handles with its whitespace-STRIPPED pass. Guarded at 4+
    characters like present(), because stripping spaces can join two words and let a
    short anchor match across a boundary.
    """
    if len(na.strip()) < 4:
        return False
    fa, ft = re.sub(r'\s+', '', na), re.sub(r'\s+', '', nt)
    return any(hit(ft[m.end():m.end() + window]) for m in re.finditer(re.escape(fa), ft))


# Per-task Python graders are deliberately capped. A check earns its place only if
# it traces to a sentence in the request AND a plausible model could fail it;
# anything a generic spec kind can express stays in the spec. Empty by design - add
# an entry only when a request sentence genuinely cannot be expressed above, and say
# why here.
HOOKS = {}


def in_order(t, titles):
    """Every title present, and in this order (first occurrence of each).

    Two passes, because headings are typeset. The first compares whitespace-folded,
    casefolded text. The second strips whitespace entirely on both sides, which is
    the only way to see a LETTER-SPACED heading: one model's rebranded handbook sets its
    section titles as "W e l c o m e", so a folded comparison finds nothing while
    batteries.present() finds them all - the two checks disagreed on the same page,
    which is how this surfaced.
    """
    nt = norm(t).casefold()
    at = [nt.find(norm(x).casefold()) for x in titles]
    if all(i >= 0 for i in at):
        return at == sorted(at)
    st = re.sub(r'\s+', '', nt)
    at = [st.find(re.sub(r'\s+', '', norm(x).casefold())) for x in titles]
    return all(i >= 0 for i in at) and at == sorted(at)


def table_rows_present(doc, rows, min_matched=None):
    """rows found inside a DETECTED table, not merely somewhere in the text.

    'The opening times have to stay a table' is not satisfied by prose that
    contains the same words."""
    want = [norm(r).casefold() for r in rows]
    hit = set()
    for page in doc:
        try:
            tables = page.find_tables()
        except Exception:
            continue
        for tb in tables.tables:
            flat = norm(' '.join(
                str(c) for row in (tb.extract() or []) for c in row if c)).casefold()
            for i, r in enumerate(want):
                if r in flat:
                    hit.add(i)
    need = min_matched if min_matched is not None else len(want)
    return len(hit) >= need


def table_count(doc):
    """Tables per document, best of both detection strategies.

    'lines' misses a borderless table and 'text' merges adjacent ones, so a
    zebra-striped table with no rules read as zero tables while being plainly a
    table on the page."""
    n = 0
    for page in doc:
        best = 0
        for strategy in (None, 'text', 'lines_strict'):
            try:
                tb = (page.find_tables() if strategy is None
                      else page.find_tables(strategy=strategy))
                best = max(best, len(tb.tables))
            except Exception:
                pass
        n += best
    return n


# Frequent English function words; a Spanish/French document that contains these
# outside a whitelisted proper noun has leaked language.
EN_STOPWORDS = ('the', 'and', 'with', 'from', 'that', 'this', 'have', 'will',
                'your', 'their', 'which', 'about', 'these', 'there', 'where',
                'page', 'contents', 'chapter', 'opening', 'times')


def english_leak(t, allow=()):
    words = re.findall(r"[A-Za-z][A-Za-z'-]+", norm(t))
    kept = norm(t)
    for a in allow:
        kept = kept.replace(norm(a), ' ')
    words = [w.casefold() for w in re.findall(r"[A-Za-z][A-Za-z'-]+", kept)]
    return sorted({w for w in words if w in EN_STOPWORDS})


def body_words(t):
    return len(re.findall(r"[A-Za-zÀ-ſ][\w'À-ſ-]*", t))


def binary_core(spec, pdf):
    """Content-lane checks for one artifact.

    Every check traces to a sentence in the request and is
    expressed in the task's judgespec. Two classes:

      POSITIVE  evidence the document was actually attempted - required strings,
                derived values, counts, co-location, section order, tables,
                word floors, chart geometry.
      NEGATIVE  format and absence checks, which a do-nothing document satisfies
                for free: page count, no-markdown, no-raster, forbidden strings,
                absent strings, word ceilings, language purity.

    Vacuous-pass guard : the negative class is credited
    only when at least EVIDENCE_FLOOR of the positive checks pass. Below that the
    document is not the requested document and collects nothing for its format.
    Found by the null-floor gate: a decoy scored up to 0.40 on the old specs.
    """
    doc = B.load(pdf)
    t = B.text_of(doc)
    # every regex check runs on WHITESPACE-NORMALISED text: raw PDF text puts a
    # newline wherever a column or line broke, so a phrase wrapped mid-line would
    # otherwise read as absent.
    nt = norm(t)
    core = spec['binary_core']
    positive, negative = {}, {}
    for s in core.get('required_strings', []):
        positive[f'string:{s[:28]}'] = B.present(t, s)
    for name, rx in core.get('derived_regexes', {}).items():
        positive[f'derived:{name}'] = bool(re.search(rx, nt))
    for s, n in core.get('required_counts', {}).items():
        positive[f'count:{s[:20]}>={n}'] = count_of(t, s) >= n
    for c in core.get('colocated', []):
        positive[f'near:{c["anchor"][:18]}~{c["needle"][:14]}'] = colocated(
            t, c['anchor'], c['needle'], c.get('window', 160))
    # The positive twin of forbid_regex_near. With many prices on a page, "23.50 appears
    # somewhere" says almost nothing, while "23.50 appears within 200 chars of Truite" is
    # the actual requirement. The needle is a regex because a French document may set the
    # decimal as a comma.
    for c in core.get('regex_near', []):
        positive[f'rx_near:{c["anchor"][:18]}~{c["rx"][:12]}'] = regex_near(
            t, c['anchor'], c['rx'], c.get('window', 160))
    if core.get('section_order'):
        positive['section_order'] = in_order(t, core['section_order'])
    ns = core.get('numbered_sections')
    if ns:
        # Ordered NUMBERED headings, matched on whitespace-STRIPPED text. A heading
        # may be letter-spaced ("W e l c o m e"), and a bare heading word may
        # legitimately occur earlier (a contract defines "Services" in clause 1 before
        # the Services clause). Requiring the NUMBER beside the heading fixes both.
        st = re.sub(r'\s+', '', nt).casefold()
        gap = r'[\s\S]{0,%d}' % ns.get('max_gap', 20000)
        rx = gap.join(
            rf'{i}[^a-z0-9]{{0,6}}{re.escape(re.sub(r"[\s]+", "", h).casefold())}'
            for i, h in enumerate(ns['headings'], 1))
        positive['numbered_sections'] = bool(re.search(rx, st))
    if core.get('min_tables'):
        positive['min_tables'] = table_count(doc) >= core['min_tables']
    tr = core.get('table_rows')
    if tr:
        positive['rows_in_a_table'] = table_rows_present(
            doc, tr['rows'], tr.get('min_matched'))
    if core.get('toc_true'):
        positive['toc_true'] = not B.toc_match(doc, core.get('toc_titles', []))
    if core.get('footer_page_numbers'):
        positive['footer_page_numbers'] = not B.footer_pagenums(
            doc, start=core['footer_page_numbers'])
    wb = core.get('word_band')
    if wb:
        ok = (wb[0] or 0) <= body_words(t) <= (wb[1] or 10 ** 9)
        (positive if wb[0] else negative)['word_band'] = ok
    bp = core.get('bar_pair')
    if bp:
        passed, _ = B.bar_pair_ratio_ok(doc, bp['pages'], bp['ratio'], bp['tol'])
        positive['bar_pair_to_scale'] = passed
    if core.get('circle_steps'):
        positive['circle_steps'] = len(B.circles_with_digits(doc)) >= core['circle_steps']
    for op in core.get('on_page', []):
        pno = op['page'] if op['page'] > 0 else len(doc) + 1 + op['page']
        pt = B.text_of(doc, pages=[pno])
        for s in op['strings']:
            positive[f'p{op["page"]}:{s[:20]}'] = B.present(pt, s)
    for op in core.get('page_regexes', []):
        pno = op['page'] if op['page'] > 0 else len(doc) + 1 + op['page']
        pt = norm(B.text_of(doc, pages=[pno])) if 1 <= pno <= len(doc) else ''
        positive[f'p{op["page"]}:{op["name"]}'] = bool(re.search(op['regex'], pt))
    ps = core.get('preserve_sentences')
    if ps:
        kept = sum(1 for s in ps['sentences'] if B.present(t, s))
        positive['sentences_preserved'] = (
            kept / max(1, len(ps['sentences'])) >= ps.get('min_fraction', 0.95))
        positive['_preserved_detail'] = f'{kept}/{len(ps["sentences"])}'
        # detail string is informational; drop it from scoring
        positive.pop('_preserved_detail')

    if core.get('page_count'):
        negative['page_count'] = (len(doc) == core['page_count'])
    if core.get('page_count_max'):
        negative['page_count_max'] = (len(doc) <= core['page_count_max'])
    pr = core.get('page_count_range')
    if pr:
        negative['page_count_range'] = (pr[0] <= len(doc) <= pr[1])
    if core.get('min_images'):
        negative['min_images'] = (B.raster_count(doc) >= core['min_images'])
    if core.get('no_raster'):
        negative['no_raster'] = (B.raster_count(doc) == 0)
    if core.get('no_markdown_leak'):
        negative['no_markdown_leak'] = not B.markdown_leak(t)
    for name, rx in core.get('forbidden_regexes', {}).items():
        negative[f'forbidden:{name}'] = not re.search(rx, nt)
    # A brief that forbids a SECTION ("do not do a Governance section this year - the
    # AGM pack carries the full governance statement already") is not a brief that
    # forbids the word: a compliant document may point the reader to where the section
    # lives. Forbid the HEADING, which is how a section announces itself.
    for s in core.get('forbidden_headings', []):
        negative[f'no_heading:{s[:26]}'] = not B.heading_pages(doc, s)
    for s in core.get('absent_strings', []):
        negative[f'absent:{s[:26]}'] = not B.present(t, s)
    for s, n in core.get('max_counts', {}).items():
        negative[f'count:{s[:20]}<={n}'] = count_of(t, s) <= n
    for c in core.get('forbid_colocated', []):
        negative[f'not_near:{c["anchor"][:16]}~{c["needle"][:14]}'] = not colocated(
            t, c['anchor'], c['needle'], c.get('window', 160))
    for c in core.get('forbid_regex_near', []):
        negative[f'no_rx_near:{c["anchor"][:16]}:{c["name"]}'] = not regex_near(
            t, c['anchor'], c['regex'], c.get('window', 160))
    fs = core.get('forbid_english')
    if fs:
        leak = english_leak(t, fs.get('allow', ()))
        negative['no_english_leak'] = not leak

    hook = HOOKS.get(spec.get('task'))
    if hook:
        for name, (ok, is_positive) in hook(doc, t).items():
            (positive if is_positive else negative)[name] = ok

    doc.close()
    evidence = (sum(bool(v) for v in positive.values()) / len(positive)) if positive else 1.0
    if evidence < EVIDENCE_FLOOR:
        negative = {k: False for k in negative}
    return {**positive, **negative}


def script_verify(kind, pdf, spec):
    doc = B.load(pdf)
    try:
        if kind == 'script:hue_clashes':
            # AUDIT ONLY. Where a request does not constrain the palette, debiting the
            # model's choice scores taste rather than the brief; and the detector cannot
            # tell a clash from a COMPLEMENT (it fires on adjacent saturated fills 90-260
            # degrees apart, the definition of a complementary scheme). A detector gates
            # only with an established false-positive rate. Where a brief DOES constrain
            # colour, that belongs in the task's own content checks.
            v = B.hue_clashes(doc)
            return None, f'AUDIT hue_clashes={v}'
        if kind == 'script:overlaps':
            v = B.overlaps(doc)
            return (not v), f'overlaps={v}'
        if kind == 'script:bar_ratio':
            bp = spec['binary_core']['bar_pair']
            verdict = B.bar_pair_ratio_ok(doc, bp['pages'], bp['ratio'], bp['tol'])
            return verdict[0], f'bar_ratio_ok={verdict}'
        if kind == 'script:page_fill':
            v = B.empty_pages(doc)
            return (not v), f'underfilled_pages={v}'
        if kind == 'script:bullet_collisions':
            v = B.bullet_text_collisions(doc)
            return (not v), f'bullet_collisions={v}'
        if kind == 'script:curve_clusters':
            # AUDIT ONLY. The detector cannot tell a logo or chart (a labelled donut, a
            # brand mark) from a pile-up of meaningless curves, and a check gates only
            # with an established false-positive rate. It keeps reporting, without
            # debiting.
            v = B.decorative_curve_clusters(doc)
            return None, f'AUDIT curve_clusters={v}'
        if kind == 'script:toc':
            v = B.toc_match(doc, spec['binary_core'].get('toc_titles', []))
            return (not v), f'toc_mismatches={v}'
        if kind == 'script:clipped':
            v = B.clipped(doc)
            return (not v), f'clipped_pages={v}'
        if kind == 'script:text_on_text':
            # audit only: returns None so the battery neither credits nor debits it
            v = B.text_on_text(doc)
            return None, f'AUDIT text_on_text={len(v)} overlaps {v[:2]}'
        if kind == 'script:grid_alignment':
            from livebench.judges.pdf import alignment as AL
            v = AL.gating_violations(pdf)
            return (not v), f'alignment={v[:2]}'
        if kind == 'script:table_align':
            v = B.table_column_misalignment(doc)
            return (not v), f'misaligned_columns={v}'
        if kind == 'script:marker_collisions':
            v = B.marker_collisions(doc)
            return (not v), f'marker_collisions={v}'
    finally:
        doc.close()
    return None, 'no verifier'
