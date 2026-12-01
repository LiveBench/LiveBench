# tasks/research

`residue_limit_v3/`. A grower asks for a note to its buyer on which pesticide limit its two sites must meet, as at 15
March 2026, citing every fact to one of eleven seed files (`seeds/`, all invented, several of them decoys). The brief
does not say that the limit changes, that the sites differ, or that there is an audit or a second analyte. The runner
grades the top-level `residue_limit_note.md` in the project directory (any other name scores 0) with the deterministic
key, 100 points over the answer lines, a derived count, the non-conformances and citation checks; the key's docstring
has the breakdown.

`solution/residue_limit_note.md` is a reference note that scores full marks.

```bash
python -m livebench.harness.run --suite research --model models/<key>.json --docker --image livebench-sandbox:dev --judge
```

The task needs no live search to be answered, but the research tools still need a search provider configured; see the
root README.
