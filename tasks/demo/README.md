# tasks/demo

Three small, fully public tasks that exercise every part of the harness in a few minutes. Not part of the board.

| Task | What the model does | Graded by |
|------|---------------------|-----------|
| `catalog_lookup/` | Finds the cheapest in-stock Outdoor item on a product site served from `seed/site/`, using the browser | The submitted SKU |
| `fix_interval_merge/` | Fixes `merge_intervals` in the `seed/intervals` package to match its docstring | `hidden/test_hidden.py`, run by `hidden/grade.sh` |
| `log_triage/` | Summarises `seed/access.log` into `report.json` with fixed keys | `hidden/check.py` against `hidden/expected.json` |

```bash
python -m livebench.harness.run --suite demo --model models/<key>.json --docker --image livebench-sandbox:dev --judge
```
