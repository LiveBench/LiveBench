# judges/coldchain/grader

The coldchain final-state grader. Standard library only, deterministic, no model anywhere in the score.

```
python gate/grade.py RUN TRUTH OUT_JSON [--bootstrap]
```

| Directory | What |
|-----------|------|
| `gate/` | `grade.py`, the entry point, and `weights.json`. Before scoring it checks itself: the truth bundle's marker must match, the reference control must grade at least 0.85 and the null control at most 0.05. If not, it exits 3 (an environment fault, never a 0) |
| `world/` | The simulated world, one module per step: a seed becomes a hidden plan, the plan becomes the loggers' readings and the truth per consignment, each week's files are rendered from it, the clerk's reading of the program's output is simulated, and the pre-registered items are scored |
| `common/` | `h1q.py`: the pure arithmetic of the final score, shared with `world/h1q.py` |
| `prereg/` | `q_lines.json`: the frozen rules and phrase lists, sha-pinned and checked by `gate/grade.py` |

`grade.py`'s docstring has the scoring formula.
