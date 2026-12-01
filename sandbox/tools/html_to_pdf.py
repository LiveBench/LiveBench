"""html_to_pdf: render a standalone HTML file to an A4 PDF, paginated by Paged.js in headless Chromium (Playwright).

    html_to_pdf <file>.html [--output <file>.pdf] [--css <extra.css>]

This is the renderer the design tasks were scored with, rebuilt to behave the same way:
- Paged.js 0.4.3 paginates the document (vendored in the image, sha256-pinned). Any Paged.js <script> the HTML loads
  itself is removed first, so the polyfill never runs twice.
- Pagination-safe CSS is injected: headings stay with what follows, paragraphs keep 3-line orphans/widows, table rows
  do not split, table headers repeat, and the first section never opens with a forced break.
- Hard errors, each with the fix: `column-count` on <body>, CSS counters (counter-reset / counter-increment) in a
  <style> block, and any <img> that fails to load.
- Before pagination: a break-inside:avoid block taller than a page is allowed to break (Paged.js would otherwise drop
  it); short list items do not split; list markers are kept inline with their text; an <ol> with list-style none gets
  its numbers written in.
- Mermaid diagrams and KaTeX math are given time to render.
- After pagination: pages with no visible content (other than the first) are hidden, and overflowing elements are
  reported.
- The PDF is A4 with backgrounds printed; the document's own @page size wins.
"""
import argparse
import hashlib
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

PAGEDJS_URL = 'https://unpkg.com/pagedjs@0.4.3/dist/paged.polyfill.js'
PAGEDJS_SHA256 = 'f59f361802416c770d549a647958649af2cf6601999924bc00e4f507dad5269f'
PAGEDJS_PATH = Path(os.environ.get('HTML_TO_PDF_PAGEDJS', Path(__file__).with_name('paged.polyfill.js')))
TIMEOUT_MS = 45_000

PAGEDJS_SCRIPT_RE = re.compile(r'<script[^>]*src=["\'][^"\']*paged[^"\']*["\'][^>]*></script>', re.I)
BODY_COLUMNS_RE = re.compile(r'body\s*\{[^}]*column-count\s*:', re.I)

PAGINATION_CSS = """<style id="pdf-pagination-fixes">
h1, h2, h3, h4, h5, h6 { page-break-after: avoid !important; break-after: avoid !important; }
p { orphans: 3 !important; widows: 3 !important; }
.drop-cap::first-letter, [class*="dropcap"]::first-letter {
  float: left !important; line-height: 0.8 !important; padding-right: 0.08em !important; }
.drop-cap, [class*="dropcap"] { overflow: hidden !important; }
tr { page-break-inside: avoid !important; break-inside: avoid !important; }
thead { display: table-header-group !important; }
.section:first-of-type, section:first-of-type { page-break-before: auto !important; break-before: auto !important; }
</style>"""

# Runs once the page has loaded, before Paged.js. Returns what it found and fixed.
PREPARE_JS = """() => {
  const out = {counterBlocks: 0, mermaid: false, katex: 'none', tallFixed: 0, olNumbered: 0};
  document.querySelectorAll('style').forEach(s => {
    const css = s.textContent || '';
    if (/[^@]counter-reset\\s*:/i.test(css) || /counter-increment\\s*:/i.test(css)) out.counterBlocks++;
  });
  out.mermaid = document.querySelectorAll('.mermaid').length > 0;
  const katexLib = typeof renderMathInElement === 'function' || typeof katex !== 'undefined';
  const katexDone = document.querySelectorAll('.katex').length > 0;
  const text = document.body.innerText;
  const rawMath = /\\$\\$[^$]+\\$\\$/.test(text) || /\\\\\\([\\s\\S]+?\\\\\\)/.test(text);
  if (katexLib && !katexDone && rawMath) out.katex = 'render'; else if (katexDone) out.katex = 'wait';

  const pageH = Math.round(window.innerHeight * 0.85) || 900;
  document.querySelectorAll('body *').forEach(el => {
    const cs = getComputedStyle(el);
    if ((cs.breakInside === 'avoid' || cs.pageBreakInside === 'avoid') && el.getBoundingClientRect().height > pageH) {
      el.style.pageBreakInside = 'auto'; el.style.breakInside = 'auto'; out.tallFixed++;
    }
  });
  const shortLi = Math.round(pageH * 0.4);
  document.querySelectorAll('li').forEach(li => {
    if (li.getBoundingClientRect().height <= shortLi) { li.style.pageBreakInside = 'avoid'; li.style.breakInside = 'avoid'; }
  });
  const lists = document.createElement('style');
  lists.textContent = 'ul, ol { list-style-position: inside !important; } ' +
    'ul > li, ol > li { text-indent: -1.2em !important; padding-left: 1.2em !important; }';
  document.head.appendChild(lists);
  document.querySelectorAll('ol').forEach(ol => {
    const items = ol.querySelectorAll(':scope > li');
    if (!items.length || getComputedStyle(ol).listStyleType !== 'none') return;
    ol.setAttribute('data-counter-fixed', 'true');
    items.forEach((li, i) => { li.setAttribute('data-counter', i + 1); out.olNumbered++; });
  });
  if (out.olNumbered) {
    const s = document.createElement('style');
    s.textContent = 'ol[data-counter-fixed]{counter-reset:none!important}' +
      'ol[data-counter-fixed]>li::before{content:"[" attr(data-counter) "] "!important;counter-increment:none!important}';
    document.head.appendChild(s);
  }
  return out;
}"""

BROKEN_IMAGES_JS = """async () => {
  const imgs = Array.from(document.images);
  imgs.forEach(img => { img.loading = 'eager'; });
  await Promise.race([
    Promise.all(imgs.map(img => img.complete ? null : new Promise(res => {
      img.addEventListener('load', res, {once: true}); img.addEventListener('error', res, {once: true}); }))),
    new Promise(res => setTimeout(res, 15000)),
  ]);
  return [...new Set(imgs.filter(img => !img.complete || img.naturalWidth === 0)
                         .map(img => img.getAttribute('src') || '(missing src attribute)'))];
}"""

MERMAID_DONE_JS = """() => [...document.querySelectorAll('.mermaid')].every(
  el => el.querySelector('svg') || el.getAttribute('data-processed'))"""

KATEX_RENDER_JS = """() => { if (typeof renderMathInElement === 'function') renderMathInElement(document.body, {
  delimiters: [{left: '$$', right: '$$', display: true}, {left: '\\\\(', right: '\\\\)', display: false},
               {left: '\\\\[', right: '\\\\]', display: true}], throwOnError: false}); }"""

# Runs after pagination: overflow count, blank pages hidden (never the first), word/figure/table stats.
FINISH_JS = """() => {
  let overflows = 0;
  document.querySelectorAll('pre, table, figure, img, svg, .mermaid, blockquote, .equation').forEach(el => {
    if (el.scrollWidth > el.clientWidth + 2) overflows++; });
  let blank = 0;
  document.querySelectorAll('.pagedjs_page').forEach((pg, i) => {
    const c = pg.querySelector('.pagedjs_page_content');
    if (i === 0 || !c) return;
    const visual = c.querySelectorAll('img, svg, table, figure, canvas, .mermaid').length > 0;
    if ((c.innerText || '').trim().length < 5 && !visual) { pg.style.display = 'none'; blank++; }
  });
  const text = document.body.innerText || '';
  return {overflows, blank, words: (text.match(/[\\u4e00-\\u9fa5]/g) || []).length + (text.match(/[a-zA-Z]+/g) || []).length,
          figures: document.querySelectorAll('figure, img').length, tables: document.querySelectorAll('table').length,
          pages: document.querySelectorAll('.pagedjs_page:not([style*="display: none"])').length};
}"""


def fail(msg: str) -> int:
    print(f'Error: {msg}', file=sys.stderr)
    return 1


def pagedjs_source() -> str:
    """The vendored polyfill; fetched (and checked against the pin) only when this runs outside the image."""
    data = PAGEDJS_PATH.read_bytes() if PAGEDJS_PATH.is_file() else urllib.request.urlopen(PAGEDJS_URL, timeout=60).read()
    if hashlib.sha256(data).hexdigest() != PAGEDJS_SHA256:
        raise RuntimeError(f'Paged.js does not match its pinned sha256 ({PAGEDJS_PATH} or {PAGEDJS_URL})')
    return data.decode('utf-8')


def prepare_html(html: str, extra_css: str | None) -> str:
    if extra_css is not None:
        tag = f'<style>{extra_css}</style>'
        html = html.replace('</head>', f'{tag}\n</head>', 1) if '</head>' in html else f'{tag}\n{html}'
    stripped = PAGEDJS_SCRIPT_RE.findall(html)
    if stripped:
        html = PAGEDJS_SCRIPT_RE.sub('', html)
        print(f'Removed {len(stripped)} Paged.js script tag(s) from the HTML (the renderer adds its own copy)')
    if '</head>' in html:
        return html.replace('</head>', PAGINATION_CSS + '\n</head>', 1)
    if '<body' in html:
        return html.replace('<body', PAGINATION_CSS + '\n<body', 1)
    return PAGINATION_CSS + '\n' + html


def human_size(n: float) -> str:
    for unit in ('B', 'KB'):
        if n < 1024:
            return f'{n:.1f} {unit}'
        n /= 1024
    return f'{n:.1f} MB'


def render(src: Path, out: Path, extra_css: str | None) -> int:
    print(f'Converting {src.name}...')
    html = src.read_text(encoding='utf-8')
    if BODY_COLUMNS_RE.search(html):
        return fail("'column-count' is set on <body>, which breaks Paged.js pagination. Remove column-count / "
                    'column-gap / column-rule from body (and any @media print body rule) and put the columns on a '
                    'wrapper element around the flowing content instead.')
    # A sibling temp file, so relative images, fonts and stylesheets resolve against the original directory.
    tmp = src.with_name(src.name + '.tmp_sanitised.html')
    tmp.write_text(prepare_html(html, extra_css), encoding='utf-8')
    page_errors: list[str] = []
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            try:
                page = browser.new_page()
                page.set_default_timeout(TIMEOUT_MS)
                page.set_default_navigation_timeout(TIMEOUT_MS)
                page.on('pageerror', lambda e: page_errors.append(f'[pageerror] {e}'))
                page.on('console', lambda m: m.type == 'error' and page_errors.append(f'[console.error] {m.text}'))
                page.goto(tmp.as_uri(), wait_until='networkidle')

                found = page.evaluate(PREPARE_JS)
                if found['counterBlocks']:
                    return fail(f"CSS counters (counter-reset / counter-increment) in {found['counterBlocks']} <style> "
                                'block(s). Paged.js cannot paginate with them. Number things with data attributes '
                                'instead, e.g. <figcaption data-label="Figure 1"> with '
                                'figcaption::before { content: attr(data-label) "  "; }')
                broken = page.evaluate(BROKEN_IMAGES_JS)
                if broken:
                    return fail(f'{len(broken)} image(s) did not load and would print as empty boxes:\n'
                                + '\n'.join(f'  - {s}' for s in broken)
                                + '\nFix each src (a working URL, or save the file at that local path), or remove the '
                                  '<img>, then run html_to_pdf again.')
                if found['tallFixed']:
                    print(f"Let {found['tallFixed']} block(s) taller than a page break across pages")
                if found['olNumbered']:
                    print(f"Wrote in {found['olNumbered']} ordered-list number(s)")
                if found['mermaid']:
                    print('Waiting for Mermaid...')
                    try:
                        page.wait_for_function(MERMAID_DONE_JS, timeout=20_000)
                    except Exception:  # noqa: BLE001 - a slow diagram still prints; say so and go on
                        print('Warning: Mermaid did not finish rendering')
                    time.sleep(1.5)
                if found['katex'] == 'render':
                    page.evaluate(KATEX_RENDER_JS)
                    time.sleep(0.5)
                elif found['katex'] == 'wait':
                    time.sleep(0.3)

                page.add_script_tag(content=pagedjs_source())
                print('Waiting for pagination...')
                page.wait_for_function("() => document.querySelectorAll('.pagedjs_page').length > 0", timeout=30_000)
                count, stable, start = 0, 0, time.time()
                while stable < 2:
                    if page_errors:
                        raise RuntimeError('the page threw an error during pagination')
                    if time.time() - start > TIMEOUT_MS / 1000:
                        print('Warning: page count still changing after 45s; printing as is')
                        break
                    time.sleep(0.8)
                    now = page.evaluate("() => document.querySelectorAll('.pagedjs_page').length")
                    stable, count = (stable + 1, count) if now == count else (0, now)
                print(f'Pagination complete: {count} pages')
                time.sleep(0.5)

                stats = page.evaluate(FINISH_JS)
                if stats['blank']:
                    print(f"Hid {stats['blank']} blank page(s); {stats['pages']} pages remain")
                if stats['overflows']:
                    print(f"Warning: {stats['overflows']} element(s) are wider than their box. "
                          'Add max-width: 100% to fix.')
                page.pdf(path=str(out), format='A4', print_background=True, prefer_css_page_size=True)
            finally:
                browser.close()
    except Exception as e:  # noqa: BLE001 - the model reads this; in-page errors are usually the real cause
        print(f'Conversion failed: {e}', file=sys.stderr)
        if page_errors:
            print('\nErrors inside the page during conversion:', file=sys.stderr)
            for m in page_errors:
                print(f'  {m}', file=sys.stderr)
            print('\nHint: a stray CSS declaration outside any rule (e.g. `orphans: 3;` between rule blocks), or CSS '
                  'counters, cause errors like these.', file=sys.stderr)
        return 1
    finally:
        tmp.unlink(missing_ok=True)
    print(f"\nDone: {out.name} | {stats['pages']} pages | {human_size(out.stat().st_size)} | "
          f"~{stats['words']:,} words | {stats['figures']} fig / {stats['tables']} tbl")
    print(f'Path: {out}')
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(prog='html_to_pdf', description='Render an HTML file to an A4 PDF (Paged.js).')
    ap.add_argument('html')
    ap.add_argument('--output', '-o', help='default: the input path with .pdf')
    ap.add_argument('--css', help='an extra stylesheet appended to <head>')
    args = ap.parse_args()
    src = Path(args.html).resolve()
    if not src.is_file():
        return fail(f'File not found {args.html}')
    extra = None
    if args.css:
        if not Path(args.css).is_file():
            return fail(f'CSS file not found {args.css}')
        extra = Path(args.css).read_text(encoding='utf-8')
    out = Path(args.output).resolve() if args.output else src.with_suffix('.pdf')
    return render(src, out, extra)


if __name__ == '__main__':
    sys.exit(main())
