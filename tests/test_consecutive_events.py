"""The consecutive events grader expects a JSON array of rows inside <solution>."""
import json

import pytest

from livebench.judges.v1.data_analysis.consecutive_events.utils import consecutive_events_process_results

ROW = {'user_id': 'u1', 'max_consecutive_growth_months': 4}


@pytest.mark.parametrize('truth, payload', [([ROW], '4'), ([ROW], 'true'), ([], '{}'), ([], 'false'), ([], '0'), ([], '""')])
def test_non_array_solution_scores_zero(truth, payload):
    assert consecutive_events_process_results(truth, f'<solution>{payload}</solution>') == 0.0


def test_empty_array_matches_empty_truth():
    assert consecutive_events_process_results([], '<solution>[]</solution>') == 1.0


def test_array_keeps_partial_credit():
    truth = [ROW, {**ROW, 'user_id': 'u2'}]
    assert consecutive_events_process_results(truth, f'<solution>{json.dumps([ROW])}</solution>') == 0.5
