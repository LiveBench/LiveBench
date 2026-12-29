"""Regression tests for the Logic with Navigation coordinate parser."""

import pytest

from livebench.judges.v1.common import score_answer


@pytest.mark.parametrize(
    ("solution", "expected"),
    [
        ("(-1.25, -34)", 0),  # the fractional part is not the x coordinate
        ("25, -34.5", 0),  # the integer part is not the y coordinate
        ("1.125, -34", 0),  # don't retry inside a longer run of digits
        ("25, -345.6", 0),
        ("(25, -34)", 1),
        ("25, -34", 1),
        ("Final position: 25, -34.", 1),
    ],
)
def test_navigation_scores_whole_coordinates(solution, expected):
    question = {"turns": ["Where do you end up?"], "ground_truth": [25, -34]}
    answer = f"<solution>{solution}</solution>"
    assert score_answer("logic_with_navigation", question, answer) == (expected, None)
