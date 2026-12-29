"""Line breaks inside a zebra puzzle solution should not change its score."""
import pytest

from livebench.judges.v1.common import score_answer


@pytest.mark.parametrize('answer, expected', [
    ('<solution>red,cat</solution>', 1.0),
    ('<solution>\nred,cat\n</solution>', 1.0),
    ('<solution>red,\r\ndog</solution>', 0.25),
    ('<solution>red,cat</solution>\n<solution>\nblue,dog\n</solution>', 0.0),
    ('Use <solution> to report red,cat.\n<solution>blue,dog</solution>', 0.0),
    ('</solution>\nred,cat\n</solution>', 1.0),
])
def test_zebra_puzzle_multiline_solution(answer, expected):
    question = {'turns': ['Which color and pet?'], 'ground_truth': 'red,cat', 'livebench_release_date': '2024-11-25'}
    assert score_answer('zebra_puzzle', question, answer) == (expected, None)
