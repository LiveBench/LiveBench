"""Call a function until it succeeds or the attempts run out."""
from __future__ import annotations

import time
from typing import Callable, Optional, TypeVar

from retrykit.backoff import delay_for

T = TypeVar('T')


class RetryError(Exception):
    """Every attempt failed. `last` is the exception the final attempt raised."""

    def __init__(self, attempts: int, last: BaseException):
        super().__init__(f'gave up after {attempts} attempt(s): {last!r}')
        self.attempts = attempts
        self.last = last


def retry(fn: Callable[[], T], attempts: int = 3, retry_on: tuple = (Exception,),
          sleep: Callable[[float], None] = time.sleep, on_retry: Optional[Callable[[int, BaseException], None]] = None,
          **backoff) -> T:
    """Call `fn` up to `attempts` times, sleeping per the backoff schedule between failed attempts.

    Exceptions not in `retry_on` propagate at once. When every attempt fails, raises RetryError from the last exception.
    `on_retry(attempt, exc)` is called after each failed attempt that will be retried.
    """
    if attempts < 1:
        raise ValueError('attempts must be >= 1')
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except retry_on as exc:
            last = exc
            if attempt == attempts:
                break
            if on_retry is not None:
                on_retry(attempt, exc)
            sleep(delay_for(attempt, **backoff))
    raise RetryError(attempts, last) from last
