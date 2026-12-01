# tasks/design

`pdf_menu_v1/`. A restaurant menu card built as a PDF from the brief in `records.jsonl`. `livebench/judges/design.py`
multiplies the brief's content checks (`judgespec.json`) by a geometry battery and blind vision-model votes against
`refs/`, then a two-family strict review (`livebench/judges/pdf/strict.py`) lowers the score by the visible defects it
finds. The leaderboard lists this as `pdf_menu_v2` (the same run with the strict review). Grading needs
`GEMINI_API_KEY` and `ANTHROPIC_API_KEY`, and the model's search tools need a search provider (root `README.md`).

```bash
python -m livebench.harness.run --suite design --model models/<key>.json --docker --image livebench-sandbox:dev --judge
```
