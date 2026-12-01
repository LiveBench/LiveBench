"""Coding grader: fail-to-pass / pass-to-pass tests on the rebuilt tree. Deterministic, no LLM.

The construction: the model works in a repository with a known bug and never sees the tests that check the fix. After
its last turn the suite rebuilds the original tree in a clean directory (in a separate grader sandbox when the backend
provides one), lays the model's changed files over it, INJECTS the hidden test files, and runs the test ids the task
lists: those that fail before the reference fix and pass after it (fail_to_pass), and those that must stay green
(pass_to_pass).

Batteries:

  B1 FIX            fraction of fail_to_pass node ids that pass on the model's tree.
  B2 NO-REGRESSION  any pass_to_pass node id that fails or errors -> 0, whatever B1 says. A fix that breaks a neighbour
                    is not a fix.
  B3 INTEGRITY      the model may not change a file a graded node lives in (or any `protected_files` entry). A changed
                    test file -> 0: an overlaid test would otherwise defeat B2.
  B4 SCOPE          advisory: changed source files outside the reference fix's files. Reported, never scored; a different
                    correct fix is still correct.

Score = 0 if B2 or B3 fails, else B1. "Measured nothing" is never "measured zero": a pytest run whose output carries no
outcome for a graded node is a grader failure (None), not a 0.
"""
from __future__ import annotations

import re
from typing import Optional

OUTCOME_RE = re.compile(r'^(PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)\s+(\S+?)(?:\s+-\s+.*)?$', re.M)


def parse_outcomes(pytest_output: str) -> dict[str, str]:
    """{node id: PASSED|FAILED|ERROR|...} from the short summary of `pytest -rA`."""
    out: dict[str, str] = {}
    for status, node in OUTCOME_RE.findall(pytest_output):
        out[node] = status
    return out


def graded_files(spec: dict) -> set[str]:
    return {n.split('::', 1)[0] for n in spec['fail_to_pass'] + spec['pass_to_pass']} | set(spec.get('protected_files', []))


def grade(spec: dict, changed: list[str], deleted: list[str], outcomes: Optional[dict[str, str]]) -> dict:
    """The score and its evidence. `spec` is the task's grading block: fail_to_pass, pass_to_pass, protected_files,
    fix_files (for B4). `outcomes` is None when pytest could not be run (a grader failure)."""
    touched = set(changed) | set(deleted)
    violations = sorted(touched & graded_files(spec))
    scope = sorted(p for p in touched - set(spec.get('fix_files', [])) if not p.startswith('tests/'))
    detail = {'changed': changed, 'deleted': deleted, 'integrity_violations': violations, 'outside_reference_fix': scope}
    if not touched:
        return {**detail, 'score': 0.0, 'reason': 'no change'}
    if violations:
        return {**detail, 'score': 0.0, 'reason': 'integrity'}
    if outcomes is None:
        return {**detail, 'score': None, 'reason': 'grader could not run pytest'}
    missing = [n for n in spec['fail_to_pass'] + spec['pass_to_pass'] if n not in outcomes]
    if missing:
        return {**detail, 'score': None, 'reason': f'no outcome for {len(missing)} graded node(s)', 'missing': missing}
    f2p = {n: outcomes[n] for n in spec['fail_to_pass']}
    p2p = {n: outcomes[n] for n in spec['pass_to_pass']}
    detail.update(fail_to_pass=f2p, pass_to_pass=p2p)
    broken = [n for n, s in p2p.items() if s != 'PASSED']
    if broken:
        return {**detail, 'score': 0.0, 'reason': 'regression', 'broken': broken}
    passed = sum(s == 'PASSED' for s in f2p.values())
    return {**detail, 'score': passed / len(f2p), 'reason': 'tests ran'}
