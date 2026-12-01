# tasks/data_analysis

`tablereformat/`: a LiveBench v1 Data Analysis question, unchanged. The model gets a CSV table and must return it as
JSON. It has no tools; the answer is its reply.

```bash
python -m livebench.runners.quiz --suite data_analysis --model models/<key>.json
```

Graded by v1's own scorer (`livebench/judges/v1/`) against the record's `ground_truth`. Deterministic.
