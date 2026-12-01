# tasks/reasoning

`spatial/`: a LiveBench v1 Reasoning question, unchanged: how many triangles at most two parallel cuts leave in an
equilateral triangle. The model has no tools and answers in bold.

```bash
python -m livebench.runners.quiz --suite reasoning --model models/<key>.json
```

Graded by v1's own scorer (`livebench/judges/v1/`) against the record's `ground_truth`. Deterministic.
