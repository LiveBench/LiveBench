# retrykit

Small helpers for retrying flaky calls with exponential backoff.

```python
from retrykit import retry, backoff_delays

result = retry(fetch_page, attempts=4, base=0.5, cap=8.0)
```

Run the tests with `python3 -m pytest -q`.
