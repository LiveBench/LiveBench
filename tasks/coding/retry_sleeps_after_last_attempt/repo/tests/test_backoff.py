import random

import pytest

from retrykit import backoff_delays, delay_for


def test_grows_exponentially():
    assert [delay_for(n, base=1, factor=2, cap=100) for n in (1, 2, 3, 4)] == [1, 2, 4, 8]


def test_capped():
    assert delay_for(10, base=1, factor=2, cap=5) == 5


def test_attempt_is_one_based():
    with pytest.raises(ValueError):
        delay_for(0)


def test_schedule_length():
    assert len(list(backoff_delays(4, base=1))) == 3


def test_jitter_adds_at_most_the_fraction():
    rng = random.Random(7)
    for n in range(1, 4):
        d = delay_for(n, base=1, factor=2, cap=100, jitter=0.5, rng=rng)
        assert 2 ** (n - 1) <= d <= 1.5 * 2 ** (n - 1)
