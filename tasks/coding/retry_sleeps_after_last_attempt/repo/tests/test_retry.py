import pytest

from retrykit import RetryError, retry


class Flaky:
    def __init__(self, failures, exc=ConnectionError):
        self.failures, self.exc, self.calls = failures, exc, 0

    def __call__(self):
        self.calls += 1
        if self.calls <= self.failures:
            raise self.exc(f'failure {self.calls}')
        return 'ok'


def test_returns_first_success():
    fn = Flaky(0)
    assert retry(fn, attempts=3, sleep=lambda s: None) == 'ok'
    assert fn.calls == 1


def test_retries_until_success():
    fn = Flaky(2)
    assert retry(fn, attempts=3, sleep=lambda s: None) == 'ok'
    assert fn.calls == 3


def test_gives_up_with_last_exception():
    fn = Flaky(5)
    with pytest.raises(RetryError) as info:
        retry(fn, attempts=3, sleep=lambda s: None)
    assert info.value.attempts == 3
    assert str(info.value.last) == 'failure 3'


def test_other_exceptions_propagate():
    fn = Flaky(1, exc=KeyError)
    with pytest.raises(KeyError):
        retry(fn, attempts=3, retry_on=(ConnectionError,), sleep=lambda s: None)
    assert fn.calls == 1
