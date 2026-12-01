import random

import pytest

from retrykit import RetryError, delay_for, retry


def failing():
    raise ConnectionError('down')


def test_no_sleep_after_final_attempt():
    slept = []
    with pytest.raises(RetryError):
        retry(failing, attempts=3, base=1, factor=2, sleep=slept.append)
    assert slept == [1, 2]


def test_single_attempt_never_sleeps():
    slept = []
    with pytest.raises(RetryError):
        retry(failing, attempts=1, sleep=slept.append)
    assert slept == []


def test_jittered_delay_never_exceeds_cap():
    rng = random.Random(3)
    for attempt in range(1, 12):
        assert delay_for(attempt, base=1, factor=2, cap=5, jitter=0.9, rng=rng) <= 5


def test_sleeps_between_attempts_that_are_retried():
    calls = {'n': 0}

    def flaky():
        calls['n'] += 1
        if calls['n'] < 3:
            raise ConnectionError('again')
        return 'ok'

    slept = []
    assert retry(flaky, attempts=5, base=1, factor=3, sleep=slept.append) == 'ok'
    assert slept == [1, 3]
