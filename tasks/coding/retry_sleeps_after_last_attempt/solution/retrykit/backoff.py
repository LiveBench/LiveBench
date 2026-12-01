"""Backoff schedules."""
from __future__ import annotations

import random
from typing import Iterator, Optional


def delay_for(attempt: int, base: float = 0.5, factor: float = 2.0, cap: float = 30.0,
              jitter: float = 0.0, rng: Optional[random.Random] = None) -> float:
    """Seconds to wait after failed attempt number `attempt` (1-based).

    The delay grows as base * factor ** (attempt - 1) and never exceeds `cap`. With `jitter` > 0 a random amount of up
    to `jitter` * delay is added, so that many clients retrying together spread out.
    """
    if attempt < 1:
        raise ValueError('attempt is 1-based')
    delay = min(cap, base * factor ** (attempt - 1))
    if jitter:
        delay = min(cap, delay + (rng or random).uniform(0, jitter * delay))
    return delay


def backoff_delays(attempts: int, **kwargs) -> Iterator[float]:
    """The delays between `attempts` tries: one fewer than the number of attempts."""
    for attempt in range(1, attempts):
        yield delay_for(attempt, **kwargs)
