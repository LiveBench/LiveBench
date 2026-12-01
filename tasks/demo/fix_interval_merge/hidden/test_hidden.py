import copy

import pytest

from intervals import merge_intervals


def test_simple_overlap():
    assert merge_intervals([[1, 3], [2, 6], [8, 10]]) == [[1, 6], [8, 10]]


def test_unsorted_input():
    assert merge_intervals([[8, 10], [1, 3], [2, 6]]) == [[1, 6], [8, 10]]


def test_touching_intervals_merge():
    assert merge_intervals([[1, 2], [2, 4]]) == [[1, 4]]


def test_contained_interval_keeps_outer_end():
    assert merge_intervals([[1, 10], [2, 3]]) == [[1, 10]]


def test_input_not_modified():
    data = [[1, 3], [2, 6]]
    before = copy.deepcopy(data)
    merge_intervals(data)
    assert data == before


def test_empty():
    assert merge_intervals([]) == []


def test_invalid_interval_raises():
    with pytest.raises(ValueError):
        merge_intervals([[5, 1]])
