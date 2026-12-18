"""design: the PDF grader on real documents, and the suite end to end on the host sandbox.

The craft lane's vision judge is replaced by a scripted verdict function (ladder._call), and the strict reviewers by
scripted replies (strict._ask), so the vote mapping, the order balancing, the stitched scale and the strict rule run for
real without a key; with no key and no stub the lanes abstain."""
from __future__ import annotations

import base64
import json
import re
import shutil
import subprocess
import sys

import pytest

from conftest import REPO, run_suite

fitz = pytest.importorskip('fitz')
TASK = REPO / 'tasks/design/pdf_menu_v1'
REQUEST = json.loads((TASK / 'records.jsonl').read_text().splitlines()[0])['request']
FIXTURES = REPO / 'tests/fixtures'


def render(html, out):
    """The fixture's HTML -> PDF with the image's own html_to_pdf (needs Playwright's Chromium on this machine)."""
    pytest.importorskip('playwright')
    res = subprocess.run([sys.executable, str(REPO / 'sandbox/tools/html_to_pdf.py'), str(html), '--output', str(out)],
                         capture_output=True, text=True, timeout=180)
    if res.returncode:
        pytest.skip(f'html_to_pdf unavailable here: {res.stderr[-300:]}')
    return out


@pytest.fixture(scope='module')
def pdfs(tmp_path_factory):
    d = tmp_path_factory.mktemp('menus')
    return {name: render(FIXTURES / f'menu_{name}.html', d / f'menu_{name}.pdf') for name in ('good', 'stale')}


@pytest.fixture
def ladder_stub(monkeypatch):
    """Votes from a table keyed by vote index (the ladder alternates model-first, reference-first)."""
    from livebench.judges.pdf import ladder

    def install(verdicts):
        it = iter(verdicts)
        monkeypatch.setenv('GEMINI_API_KEY', 'stub')
        monkeypatch.setattr(ladder, '_call', lambda parts, key, retries=3: (next(it), None))
    return install


@pytest.fixture
def review_stub(monkeypatch):
    """Strict reviewers' replies keyed by reviewer id; records which reviewers were asked."""
    from livebench.judges.pdf import strict

    def install(replies):
        asked = []
        monkeypatch.setenv('ANTHROPIC_API_KEY', 'stub')
        monkeypatch.setenv('GEMINI_API_KEY', 'stub')

        def ask(name, content):
            asked.append(name)
            assert 'Brief:' in content[0]['text'] and content[1]['text'] == 'Page 1:'
            return json.dumps(replies[name])
        monkeypatch.setattr(strict, '_ask', ask)
        return asked
    return install


CLEAN = {'ceiling': 92, 'issues': []}


def test_references_pass_every_content_and_battery_check(tmp_path, monkeypatch):
    from livebench.judges.design import grade
    monkeypatch.delenv('GEMINI_API_KEY', raising=False)     # a key in the caller's env would run the real craft judge
    for ref in ('base_v1.pdf', 'show_v1.pdf'):
        r = grade('pdf_menu_v1', TASK, REQUEST, TASK / 'refs' / ref, tmp_path / ref)
        assert r['score'] is None and 'GEMINI_API_KEY' in r['reason']      # no key: craft abstains, so no score
        assert r['content_score'] == 1.0 and r['battery_score'] == 1.0


def test_stale_card_fails_content(pdfs, tmp_path, ladder_stub, review_stub):
    from livebench.judges.design import grade
    ladder_stub([{'verdict': 'COMPARABLE', 'reason': 'x'}] * 8)
    review_stub({'claude-opus-5-5': CLEAN, 'gemini-3.8-flash': CLEAN})
    r = grade('pdf_menu_v1', TASK, REQUEST, pdfs['stale'], tmp_path / 's')
    # The printed card instead of the new one: 27 of 56 checks pass, and with fewer than half the presence checks
    # passing the absence checks are not credited either (vacuous-pass guard).
    assert r['content_score'] == round(27 / 56, 4), r['failed_content_checks']
    assert 'absent:Coq au vin jaune' in r['failed_content_checks'] and 'rx_near:Menu dégustation~58[.,]00' in r['failed_content_checks']
    assert r['battery']['page_fill']['pass'] is False                     # page 2 runs half empty
    craft = round(((0.50 * 4) / 4 + (0.85 * 4) / 4) / 2, 4)
    assert r['craft'] == craft
    assert r['overall'] == r['base_overall'] == round(100 * 27 / 56 * (0.25 + 0.15 * 3 / 4 + 0.60 * craft), 2)


@pytest.mark.parametrize('votes,craft', [
    # Every vote "about the same" as each reference: the base window says 0.50, the show window 0.85.
    (['COMPARABLE'] * 8, 0.675),
    # Beats both references whichever side it is shown on (A_ when shown first, B_ when second).
    (['A_MUCH_BETTER', 'B_MUCH_BETTER'] * 4, round((0.85 + 1.00) / 2, 4)),
    # Loses to both: the floor of each window.
    (['B_MUCH_BETTER', 'A_MUCH_BETTER'] * 4, round((0.05 + 0.35) / 2, 4)),
])
def test_correct_card_craft_scale(pdfs, tmp_path, ladder_stub, review_stub, votes, craft):
    from livebench.judges.design import grade
    ladder_stub([{'verdict': v, 'reason': 'scripted'} for v in votes])
    review_stub({'claude-opus-5-5': CLEAN, 'gemini-3.8-flash': CLEAN})     # no defects: the base score stands
    r = grade('pdf_menu_v1', TASK, REQUEST, pdfs['good'], tmp_path / 'g')
    assert r['content_score'] == 1.0 and r['battery_score'] == 1.0, r
    assert r['craft'] == craft
    assert r['score'] == round(round(100 * (0.25 + 0.15 + 0.60 * craft), 2) / 100, 4)


def test_strict_review_lowers_by_defects(pdfs, tmp_path, ladder_stub, review_stub):
    from livebench.judges.design import grade
    from livebench.judges.pdf import strict
    votes = [{'verdict': 'COMPARABLE'}] * 8
    base = round(100 * (0.25 + 0.15 + 0.60 * 0.675), 2)                       # 80.5
    major = {'page': 1, 'kind': 'text_overlap', 'tier': 'major', 'what': 'x'}
    visible = {'page': 1, 'kind': 'cramped', 'tier': 'visible', 'what': 'x'}
    # Opus: one MAJOR + two VISIBLE = 16 points; Flash: one VISIBLE = 3. pts = 9.5, allowance 0.5 * (95 - 80.5) = 7.25.
    ladder_stub(votes)
    review_stub({'claude-opus-5-5': {'ceiling': 90, 'issues': [major, visible, visible]},
                 'gemini-3.8-flash': {'ceiling': 88, 'issues': [visible]}})
    r = grade('pdf_menu_v1', TASK, REQUEST, pdfs['good'], tmp_path / 'a')
    assert r['base_overall'] == base and r['strict_review']['pts'] == 9.5
    assert r['overall'] == round(base - (9.5 - 0.5 * (95 - base)), 2)
    # The measured model is in Opus's family: Opus is not asked, and Flash stands in for it shifted by the families' gap.
    ladder_stub(votes)
    asked = review_stub({'gemini-3.8-flash': {'ceiling': 88, 'issues': [major, visible]}})
    r = grade('pdf_menu_v1', TASK, REQUEST, pdfs['good'], tmp_path / 'b', model_names=('claude-opus-5-5', 'Claude Opus 5.5'))
    lv = {n: v['level'] for n, v in strict.REVIEWERS.items()}
    pts = (13 - lv['gemini-3.8-flash'] + lv['claude-opus-5-5'] + 13) / 2
    assert asked == ['gemini-3.8-flash'] and r['strict_review']['own_family'] == 'claude-opus-5-5'
    assert r['overall'] == round(strict.strict(base, pts), 2) < base
    # A reviewer that never answers JSON abstains rather than keeping the base score.
    ladder_stub(votes)
    review_stub({'claude-opus-5-5': 'not json', 'gemini-3.8-flash': CLEAN})
    r = grade('pdf_menu_v1', TASK, REQUEST, pdfs['good'], tmp_path / 'c')
    assert r['score'] is None and 'strict review abstained' in r['reason'] and r['base_overall'] == base


def test_unbalanced_votes_are_dropped_and_too_few_abstain(pdfs, tmp_path, ladder_stub):
    from livebench.judges.design import grade
    # Every reference-first vote fails to parse: the model-first ones have no partner, so all are dropped.
    bad = {'verdict': 'NONSENSE'}
    ladder_stub([{'verdict': 'COMPARABLE'}, bad, bad, {'verdict': 'COMPARABLE'}, bad, bad] * 2)
    r = grade('pdf_menu_v1', TASK, REQUEST, pdfs['good'], tmp_path / 'g')
    assert r['score'] is None and 'no landed votes' in r['reason']


def test_no_pdf_abstains(tmp_path):
    from livebench.judges.design import grade
    assert grade('pdf_menu_v1', TASK, REQUEST, None, tmp_path)['score'] is None


@pytest.mark.parametrize('variant', ['good', 'none'])
def test_design_suite_end_to_end(tmp_path, sandbox, variant):
    """The scripted model writes the HTML and renders it in the sandbox, as a model would. With no Gemini key the
    craft lane abstains, so the row carries the content and battery lanes and score None."""
    if shutil.which('html_to_pdf') is None:
        pytest.importorskip('playwright')
    home = tmp_path / 'home'
    work = f'"$(ls -d {home}/pdf_*/ | head -1)"'
    html = base64.b64encode((FIXTURES / 'menu_good.html').read_bytes()).decode()
    render_cmd = (f'cd {work} && echo {html} | base64 -d > menu.html && '
                  f'(command -v html_to_pdf >/dev/null && html_to_pdf menu.html --output menu.pdf '
                  f'|| {sys.executable} {REPO}/sandbox/tools/html_to_pdf.py menu.html --output menu.pdf)')
    script = [{'tool': 'bash', 'args': {'command': f'ls {work}'}}]
    if variant == 'good':
        script.append({'tool': 'bash', 'args': {'command': render_cmd}})
    script.append({'tool': 'stop', 'args': {'message': 'card saved'}})
    row, ev, sent = run_suite(tmp_path, sandbox, 'design', 'pdf_menu_v1', script, env={'GEMINI_API_KEY': ''},
                              extra_args=['--skip-preflight', 'test: the craft lane must abstain without a key'])
    detail = row['grade_detail']
    assert row['score'] is None
    if variant == 'good':
        assert detail['content_score'] == 1.0 and detail['battery_score'] == 1.0, detail
        assert re.search(r'/pdf_[0-9a-f]{12}/menu\.pdf$', detail['deliverable']) and 'GEMINI_API_KEY' in detail['reason']
    else:
        assert 'no .pdf deliverable' in detail['reason']
    assert 'Sylvie' in sent and 'html_to_pdf' in sent


@pytest.mark.parametrize('check', ['content', 'script'])
@pytest.mark.parametrize('heights,expected', [
    ((), False),
    ((80, 100), False),
    ((50, 100), True),
])
def test_bar_ratio_gates_content_and_script_verdict(tmp_path, check, heights, expected):
    from livebench.judges.pdf import core

    path = tmp_path / 'bars.pdf'
    with fitz.open() as doc:
        page = doc.new_page()
        for x, height in zip((50, 100), heights):
            page.draw_rect((x, 200 - height, x + 20, 200), color=None, fill=(0, 0, 1))
        doc.save(path)

    spec = {'binary_core': {'bar_pair': {'pages': [1], 'ratio': 0.5, 'tol': 0.01}, 'page_count': 1}}
    if check == 'content':
        assert core.binary_core(spec, path) == {'bar_pair_to_scale': expected, 'page_count': expected}
    else:
        passed, detail = core.script_verify('script:bar_ratio', path, spec)
        assert passed is expected
        ratio = min(heights) / max(heights) if heights else None
        assert detail == f'bar_ratio_ok=({expected}, {ratio})'
