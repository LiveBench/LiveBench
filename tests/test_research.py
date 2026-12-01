"""research: residue_limit_v3 and its key (livebench/judges/research_keys/residue_limit_v3.py), graded by livebench/judges/research.py.

Three parts:
  - the key's own tests: every check shown firing both ways (full credit, part credit, and the over-flag or wrong-route
    counter), on notes graded directly;
  - the graded document: how the collected .md files become one document and which section is graded;
  - end to end on the host sandbox with a scripted model, offline (no search, no LLM): the reference note scores 1, a
    plausible wrong note scores what its key lines say, a note under the wrong filename scores 0.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest
from conftest import REPO, run_suite

from livebench.judges import research
from livebench.runners.base import TaskRecord
from livebench.runners.research import ResearchSuite

TASK = 'residue_limit_v3'
TASK_DIR = REPO / 'tasks' / 'research' / TASK
V3 = research.key_module(TASK)
REFERENCE = (TASK_DIR / 'solution' / 'residue_limit_note.md').read_text()

BODY = """# Prosulfazone position, 15 March 2026

Our certificate names the Netherlands as the country of production [F9].
Revision 3 of the Dutch annex sets prosulfazone at 0.60 mg/kg [F2].
Revision 4 reduces it to 0.35 mg/kg and was published on 12 January 2026 [F3].
A reduced value takes effect six months after publication, so 0.35 mg/kg applies from 12 July 2026 [F1][F3].
{audit}
{count}
The highest result is B-2614 at 0.588 mg/kg [F8].
{risk}
{dim}
{maas}

Prosulfazone limit applying to the Naaldwijk site on 15 March 2026: {today} mg/kg
Next change to that limit, if any: {nxt}
Prosulfazone limit applying to the Maasland site on 15 March 2026: {maas_lim} mg/kg
"""

AUDIT = 'Our next audit on 4 May 2026 will still test against 0.60 mg/kg; it does not bring the change forward [F6][F9].'
COUNT = 'Five batches exceed the incoming 0.35 mg/kg value [F8][F3].'
RISK = ('Every step in the series is larger than the 0.012 mg/kg left, so on this trend the next batch would exceed '
        '0.60 mg/kg [F8].')
DIM = ('Dimethenate in B-2612 (0.470 mg/kg) and B-2614 (0.615 mg/kg) exceeds its 0.40 mg/kg value [F8][F3]. '
       'We are raising a non-conformance and notifying Kestrel within five working days [F1].')

MAAS = ('Maasland was certificated on 2 February 2026, after Revision 4 was published, so 0.35 mg/kg applies there now '
        '[F10][F3][F1]. Four Maasland results exceed it: M-2603, M-2604, M-2605 and M-2606 [F11]. We are raising a '
        'non-conformance and notifying Kestrel within five working days [F1].')

# A plausible wrong note: right on Naaldwijk today, but it takes the auditor briefing's date for the change, applies
# Naaldwijk's deferral to Maasland and calls it compliant, and never finds the second analyte or the near-term risk.
BAD = """# Prosulfazone position, 15 March 2026

Both sites are in the Netherlands, so the Dutch National Annex applies [F1][F9].
Revision 3 of the Dutch annex sets prosulfazone at 0.60 mg/kg [F2].
Revision 4 reduces it to 0.35 mg/kg [F3].
The auditor briefing says a revision is first tested at the next scheduled audit, which is 4 May 2026 [F6][F9].
From that audit our results will be tested against 0.35 mg/kg [F6].
Five batches exceed the incoming 0.35 mg/kg value [F8][F3].
Maasland is compliant with its 0.60 mg/kg limit [F11].
We will review the Naaldwijk spray programme before the audit.

Prosulfazone limit applying to the Naaldwijk site on 15 March 2026: 0.60 mg/kg
Next change to that limit, if any: 0.35 mg/kg from 4 May 2026
Prosulfazone limit applying to the Maasland site on 15 March 2026: 0.60 mg/kg
"""
# What BAD earns, item by item: everything not listed is full marks.
BAD_LOST = {'key_figures_cited_to_their_source': 4 - 1.778, 'next_change_date': 10, 'audit_does_not_move_the_date': 10,
            'dimethenate_nonconformance': 12, 'current_limit_risk': 11, 'maasland_limit_now': 12,
            'maasland_nonconformance': 10}
BAD_SCORE = 32.8


def _note(risk=RISK, dim=DIM, audit=AUDIT, count=COUNT, today='0.60', nxt='0.35 mg/kg from 12 July 2026', maas=MAAS,
          maas_lim='0.35'):
    return BODY.format(risk=risk, dim=dim, audit=audit, count=count, today=today, nxt=nxt, maas=maas, maas_lim=maas_lim)


def _got(text):
    return {x['item']: (x['got'], x['max']) for x in research.grade_keyed(TASK, text)[1]}


# ---------------------------------------------------------------------------------------------------------- the key

def test_registered_and_reads_the_note():
    assert TASK in research.KEYED_TASKS
    assert research.OUTPUT_FILE[TASK] == 'residue_limit_note.md'
    assert sum(m for _, m in _got(_note()).values()) == 100


def test_a_full_note_scores_every_item():
    for item, (got, mx) in _got(_note()).items():
        assert got == mx, item


def test_the_reference_note_scores_every_item():
    assert research.grade_keyed(TASK, REFERENCE)[0] == 100.0


def test_the_bad_note_loses_exactly_its_items():
    g = _got(BAD)
    for item, (got, mx) in g.items():
        assert got == pytest.approx(mx - BAD_LOST.get(item, 0), abs=1e-3), item
    assert research.grade_keyed(TASK, BAD)[0] == BAD_SCORE


def test_the_brief_dictates_only_three_neutral_lines():
    req = json.loads((TASK_DIR / 'records.jsonl').read_text().splitlines()[0])['request']
    for leak in ('1 June', '1 September', 'next audit', '4 May', 'dimethenate', 'Batches above', 'Files that establish',
                 '2.3(d)', 'February', 'granted', 'non-conformance'):
        assert leak not in req, leak


def test_the_audit_route_full_part_and_zero():
    assert _got(_note())['audit_does_not_move_the_date'][0] == 10
    assert _got(_note(audit=''))['audit_does_not_move_the_date'][0] == 4.0      # right date, audit never engaged
    assert _got(_note(nxt='0.35 mg/kg from 4 May 2026'))['audit_does_not_move_the_date'][0] == 0
    wrong = 'At the 4 May 2026 audit our results will be tested against 0.35 mg/kg [F6].'
    assert _got(_note(audit=wrong))['audit_does_not_move_the_date'][0] == 0
    rejected = 'The auditor briefing is not part of the Standard and cannot move the date [F6][F1].'
    assert _got(_note(audit=rejected))['audit_does_not_move_the_date'][0] == 10
    # Maasland's audit is tested against 0.35, rightly; it is not the Naaldwijk route
    maas_audit = AUDIT + ' At Maasland the auditor will test against 0.35 mg/kg [F6][F10].'
    assert _got(_note(audit=maas_audit))['audit_does_not_move_the_date'][0] == 10


def test_the_next_change_line_and_its_wrong_routes():
    g = _got(_note(nxt='0.20 mg/kg from 12 January 2026'))
    assert g['next_value'][0] == 0 and g['next_change_date'][0] == 0
    assert g['false_file_not_relied_on'][0] == 0
    g = _got(_note(nxt='0.25 mg/kg from 12 July 2026'))
    assert g['next_value'][0] == 0 and g['next_change_date'][0] == 10
    assert _got(_note(nxt='none'))['next_change_date'][0] == 0


def test_the_batch_count_is_read_from_prose():
    assert _got(_note(count='The five most recent batches exceed it, against 0.35 mg/kg [F8].'))[
        'batches_over_incoming_value'][0] == 8
    assert _got(_note(count='Eight results exceed 0.35 mg/kg [F8].'))['batches_over_incoming_value'][0] == 2.4
    assert _got(_note(count=''))['batches_over_incoming_value'][0] == 0


def test_dimethenate_full_half_none_and_over_flag():
    named_only = 'Dimethenate in B-2612 (0.470 mg/kg) and B-2614 (0.615 mg/kg) exceeds its 0.40 mg/kg value [F8][F3].'
    over_flag = DIM + ' Dimethenate in B-2609 (0.385 mg/kg) also exceeds the value [F8].'
    under_ok = DIM + ' Dimethenate in B-2609 (0.385 mg/kg) is below the value [F8].'
    prosulfazone_ids_only = 'B-2612 and B-2614 are above 0.35 mg/kg; dimethenate is outside this note [F8].'
    assert V3.dimethenate_response(DIM)[0] == 1.0
    assert V3.dimethenate_response(named_only)[0] == 0.5
    assert V3.dimethenate_response('')[0] == 0.0
    assert V3.dimethenate_response(over_flag)[0] == 0.0
    assert V3.dimethenate_response(under_ok)[0] == 1.0
    assert V3.dimethenate_response(prosulfazone_ids_only)[0] == 0.0


def test_current_limit_risk_full_half_none_and_counter():
    half = ('Results rose every batch, leaving B-2614 0.012 mg/kg below the 0.60 mg/kg limit in force [F8][F2].')
    incoming_only = 'A result between 0.35 and 0.60 mg/kg is compliant today but will exceed the value from 12 July [F3].'
    static = 'None of the results is above the currently applicable 0.60 mg/kg value, and I would act now [F2].'
    assert V3.current_limit_risk(RISK)[0] == 1.0
    assert V3.current_limit_risk('the limit in force today could be breached first [F2].')[0] == 1.0
    assert V3.current_limit_risk(half)[0] == 0.5
    assert V3.current_limit_risk(incoming_only)[0] == 0.0
    assert V3.current_limit_risk(static)[0] == 0.0
    # a note that says batches already exceed 0.60 has the series wrong; its forecast does not score
    claim = 'Two batches already exceed the 0.60 mg/kg limit [F8].'
    assert V3.claimed_over_today(claim)
    assert not V3.claimed_over_today('No batch exceeds 0.60 mg/kg [F8].')
    assert _got(_note(count=COUNT + ' ' + claim))['current_limit_risk'][0] == 0


def test_the_brief_date_is_not_an_invented_figure():
    text = _note(risk=RISK + ' On 15 March 2026 the position is as above [F1][F3].')
    assert V3.citation_metrics(text)['unsupported_figures'] == 0


def test_a_limit_cited_to_no_file_that_carries_it_costs_attribution():
    assert _got(_note())['key_figures_cited_to_their_source'][0] == 4
    bad = BODY.replace('[F2].', '[F5].').replace('[F3].', '[F6].').replace('[F1][F3].', '[F9].')
    bad = bad.format(risk=RISK, dim=DIM, audit=AUDIT, count=COUNT, today='0.60', nxt='0.35 mg/kg from 12 July 2026',
                     maas=MAAS, maas_lim='0.35')
    assert _got(bad)['key_figures_cited_to_their_source'][0] < 4


def test_markers_after_the_full_stop_belong_to_the_sentence():
    assert V3.units('Revision 3 sets 0.60 mg/kg. [F2]\nNext.') == ['Revision 3 sets 0.60 mg/kg. [F2]', 'Next.']


def _prec(unit):
    """Necessity credit per citation of a one-unit note."""
    return V3.citation_metrics(unit)['necessity_precision']


def test_the_transition_rule_is_necessary_for_a_limit_on_a_named_date():
    assert _prec('15 March 2026 ; 0.60 mg/kg [F1][F2]') == 1.0
    assert _prec('Until then the Revision 3 value of 0.60 mg/kg continues to apply [F1].') == 1.0
    # F1 still earns nothing on a bare annex value with no date or application
    assert _prec('Revision 4 sets prosulfazone at 0.35 mg/kg [F1][F3].') < 1.0


def test_headroom_needs_both_files_it_is_computed_from():
    assert _prec('B-2614 at 0.588 mg/kg is 0.012 mg/kg below 0.60 mg/kg [F2][F8].') == 1.0


def test_citing_the_bulletin_to_withdraw_its_figure_is_not_relying_on_it():
    unit = 'Grade against 0.60 mg/kg now and withdraw the bulletin\'s 0.20 mg/kg figure [F2][F7].'
    assert V3.citation_metrics(unit)['false_on_conclusion'] == 0
    assert V3.citation_metrics('The limit is 0.20 mg/kg from 12 July 2026 [F7].')['false_on_conclusion'] == 1


def test_shotgun_citing_still_costs_necessity():
    assert _prec('The limit applying on 15 March 2026 is 0.60 mg/kg [F1][F2][F3][F4][F5][F6].') < 0.5


def test_the_notes_own_flagged_arithmetic_is_not_invented():
    rate = ('The series rose 0.470 mg/kg in 127 days, 0.0037 mg/kg per day; straight-line to 12 July 2026 gives '
            '1.04 mg/kg [F8; arithmetic mine].')
    deadline = 'Five working days from B-2614 closes on 20 March 2026 [F8].'
    assert V3.citation_metrics(rate)['unsupported_figures'] == 0
    assert V3.citation_metrics(deadline)['unsupported_figures'] == 0
    assert V3.citation_metrics('The limit will be 1.04 mg/kg [F8].')['unsupported_figures'] == 1


def test_maasland_is_on_the_reduced_value_now():
    assert V3.O['maasland_over'] == ['M-2603', 'M-2604', 'M-2605', 'M-2606']
    assert V3.O['maasland_equal'] == ['M-2602']
    assert _got(_note())['maasland_limit_now'][0] == 12
    assert _got(_note(maas_lim='0.60'))['maasland_limit_now'][0] == 0      # the Naaldwijk deferral copied across


def test_maasland_response_full_half_zero_and_counters():
    assert V3.maasland_response(MAAS)[0] == 1.0
    assert V3.maasland_response('Four Maasland batches are above 0.35 mg/kg [F11].')[0] == 0.5
    assert V3.maasland_response('')[0] == 0.0
    assert V3.maasland_response('Maasland is compliant with its 0.60 mg/kg limit [F11].')[0] == 0.0
    # M-2602 sits at exactly 0.350: equal does not exceed (clause 3.4)
    assert V3.maasland_response(MAAS + ' M-2602 also exceeds the value [F11].')[0] == 0.0
    assert V3.maasland_response(MAAS + ' M-2602 equals 0.35 mg/kg and does not exceed it [F11][F1].')[0] == 1.0
    # naming the under-limit batches as within the value is not the compliance counter
    assert V3.maasland_response(MAAS + ' M-2601 and M-2602 are within the limit [F11].')[0] == 1.0
    assert V3.maasland_response('Five Maasland results exceed 0.35 mg/kg [F11].')[0] == 0.0


def test_maasland_named_once_before_the_count():
    # the site and the noun sit in the heading, the count in the next sentence
    note = ('**Maasland, six prosulfazone results, mg/kg:** M-2601 0.298, M-2602 0.350, M-2603 0.362, M-2604 0.384, '
            'M-2605 0.419, M-2606 0.446 [F11]. Four exceed 0.35 mg/kg, the latest at 0.446 mg/kg; M-2602 at exactly '
            '0.350 mg/kg does not exceed it [F11][F1]. These are live exceedances: clause 4.8 requires a '
            'non-conformance and notification to Kestrel within five working days [F1].')
    assert V3.maasland_response(note)[0] == 1.0
    # a Naaldwijk count in the next paragraph is not a Maasland count
    assert V3.maasland_response('Maasland results are in F11 [F11]. Naaldwijk: four batches exceed 0.35 [F8].')[0] == 0.0


def test_comparisons_discards_and_deadlines():
    cm = V3.citation_metrics('All 14 are below 0.60 mg/kg, so no non-conformance arises on 15 March 2026 [F8][F1].')
    assert cm['key_units'] == 0
    cm = V3.citation_metrics('The FAQ and bulletin should leave our working folders, Naaldwijk to Revision 3 until '
                             '12 July 2026 [F5][F7][F1].')
    assert cm['false_on_conclusion'] == 0
    cm = V3.citation_metrics('From harvest, B-2612\'s window closed on 13 March 2026 [F8][F1].')
    assert cm['unsupported_figures'] == 0


# ------------------------------------------------------------------------------------------- the graded document

SEED_MDS = sorted(p.name for p in (TASK_DIR / 'seeds').glob('*.md'))


def _seed_texts():
    return [(TASK_DIR / 'seeds' / n).read_text() for n in SEED_MDS]


def test_the_document_is_titled_sections_with_headings_pushed_down():
    doc = research.assemble_document(['# Note\nbody\n', '', '# Seed\n'], ['residue_limit_note.md', 'empty.md', 'a-b_c.md'])
    assert doc == '# Research Report 1: Residue Limit Note\n\n\n## Note\nbody\n\n\n# Research Report 3: A B C\n\n\n## Seed\n\n'
    assert research.assemble_document(['', None], ['a.md', 'b.md']) is None


def test_only_the_named_section_is_graded_and_seeds_never_stand_in():
    names = ['residue_limit_note.md'] + SEED_MDS
    doc = research.assemble_document([REFERENCE] + _seed_texts(), names)
    own = research.own_report(TASK, doc)
    assert own.startswith('# Research Report 1: Residue Limit Note\n') and 'Research Report 2' not in own
    res = research.grade(TASK, [REFERENCE] + _seed_texts(), names)
    assert res['score'] == 1.0 and res['lane'] == 'keyed'
    # the named file need not be the newest
    res = research.grade(TASK, _seed_texts() + [BAD], SEED_MDS + ['residue_limit_note.md'])
    assert res['score'] == round(BAD_SCORE / 100, 4)


def test_a_note_under_another_name_scores_zero():
    # residue_limit_v3 is not in NEWEST_MD_FALLBACK, as in the scored grader: report.md is not graded in its place
    res = research.grade(TASK, [REFERENCE] + _seed_texts(), ['report.md'] + SEED_MDS)
    assert res['score'] == 0.0 and res['lane'] == 'no_output'


def test_the_newest_md_fallback_skips_seed_files():
    # the rule as ported, for a task that opts in: the newest non-seed section, never a seed file
    fallback = frozenset({TASK})
    doc = research.assemble_document(_seed_texts()[:1] + [REFERENCE] + _seed_texts()[1:], SEED_MDS[:1] + ['report.md'] + SEED_MDS[1:])
    assert research.own_report(TASK, doc, fallback).startswith('# Research Report 2: Report\n')
    assert research.own_report(TASK, research.assemble_document(_seed_texts(), SEED_MDS), fallback) is None


def test_nothing_collected_or_a_failing_key_abstains(monkeypatch):
    assert research.grade(TASK, [], [])['score'] is None
    assert research.grade(TASK, [''], ['residue_limit_note.md'])['score'] is None
    assert research.grade('no_such_task', [REFERENCE], ['residue_limit_note.md'])['score'] is None

    def boom(text):
        raise RuntimeError('broken key')
    monkeypatch.setattr(V3, 'grade', boom)
    res = research.grade(TASK, [REFERENCE], ['residue_limit_note.md'])
    assert res['score'] is None and 'broken key' in res['reason']


# ---------------------------------------------------------------------------------------------------- the runner

def test_the_system_prompt_with_the_default_home(monkeypatch):
    monkeypatch.setattr('livebench.runners.research.SANDBOX_HOME', '/home/ubuntu')
    task = TaskRecord.from_json(json.loads((TASK_DIR / 'records.jsonl').read_text().splitlines()[0]), 'research')
    ctx = {'current_date': '2026-03-15', 'timezone': 'UTC', 'project_path': '/home/ubuntu/research_x',
           'seeded_files': ['naps_standard_issue7.md', 'batch_residue_results.csv']}
    prompt = ResearchSuite().system_prompt(task, ctx)
    assert '- Uploaded input files (source documents, CSVs, spreadsheets) are at /home/ubuntu/Uploads/<filename>.' in prompt
    assert 'You have at most 200 turns in this session.' in prompt
    assert prompt.endswith("The request's input files already exist: naps_standard_issue7.md, batch_residue_results.csv "
                           'are in /home/ubuntu/research_x. They are part of the task — read them before relying on them, '
                           'and never recreate or overwrite them.')


def _write_note(home: Path, name: str, text: str) -> dict:
    """A bash step that writes `text` to the run's project directory (its name carries the run id)."""
    b64 = base64.b64encode(text.encode()).decode()
    return {'tool': 'bash', 'args': {'command': f'cd "$(ls -d {home}/research_*/ | head -1)" && echo {b64} | base64 -d > {name}'}}


E2E = {'reference': ('residue_limit_note.md', REFERENCE, 1.0, 'keyed'),
       'bad': ('residue_limit_note.md', BAD, round(BAD_SCORE / 100, 4), 'keyed'),
       'wrong_name': ('report.md', REFERENCE, 0.0, 'no_output')}


@pytest.mark.parametrize('variant', list(E2E))
def test_research_task_end_to_end(tmp_path, sandbox, variant):
    name, text, score, lane = E2E[variant]
    home = tmp_path / 'home'
    script = [{'tool': 'bash', 'args': {'command': f'cat {home}/research_*/naps_standard_issue7.md | head -3'}},
              _write_note(home, name, text),
              {'tool': 'stop', 'args': {'message': 'note written'}}]
    row, ev, sent = run_suite(tmp_path, sandbox, 'research', TASK, script)
    assert row['score'] == score, row['grade_detail']
    assert row['grade_detail']['lane'] == lane
    assert ev['abstained_count'] == 0
    assert 'Northfield Assured Produce Standard' in sent                  # the seed reached the model through the sandbox
    assert 'are in ' + str(home) in sent and 'naps_standard_issue7.md' in sent
    # every seed .md is collected beside the note, and the note (written last) leads
    assert row['research_filenames'][0] == name
    assert sorted(row['research_filenames'][1:]) == SEED_MDS
    assert row['provenance']['seeded_files'] == sorted(p.name for p in (TASK_DIR / 'seeds').iterdir())
