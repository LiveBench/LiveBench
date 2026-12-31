"""Grade a run dir: each task's result through its suite's `grade_row`, the summary in <run dir>/eval.json.

  python -m livebench.harness.judge <out>/<suite>/<label> [--suite <name>]

A task can have several rows when `livebench.harness.run` retried it after a fault (`error`, `env_fault`); the first
attempt that did not fault counts. A task that is still unmeasured after the retries (every attempt faulted, or the
grader abstained) scores 0 and is listed in `unmeasured`, as on the LiveBench board.
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Iterator
from pathlib import Path

from livebench.runners.base import Suite, get_suite, is_fault_row


def iter_result_rows(path: Path) -> Iterator[dict]:
    # The writer uses ensure_ascii=False. str.splitlines() also splits on
    # Unicode separators that can occur inside a JSON string.
    with path.open(encoding='utf-8') as rows:
        for line in rows:
            if line.strip():
                yield json.loads(line)


def counted_rows(rows: Iterable[dict]) -> dict[str, dict]:
    """Per task, the row that counts: the first attempt that did not fault, else the last attempt."""
    out: dict[str, dict] = {}
    for row in rows:
        tid = row['task_id']
        if tid not in out or is_fault_row(out[tid]):
            out[tid] = row
    return out


def judge_run(run_dir: Path, suite: Suite) -> dict:
    rows = iter_result_rows(run_dir / 'results.jsonl')
    per_task = {tid: suite.grade_row(row) for tid, row in counted_rows(rows).items()}
    unmeasured = sorted(tid for tid, v in per_task.items() if v is None)
    out = {'suite': suite.task_type, 'n_tasks': len(per_task), 'unmeasured': unmeasured,
           'abstained_count': len(unmeasured),
           'overall_score': round(100 * sum(v or 0.0 for v in per_task.values()) / len(per_task), 2) if per_task else None,
           'per_task': per_task}
    (run_dir / 'eval.json').write_text(json.dumps(out, indent=1))
    return out


def print_summary(out: dict) -> None:
    print(f"{out['suite']}: overall {out['overall_score']} over {out['n_tasks']} task(s)"
          + (f", {out['abstained_count']} unmeasured (scored 0)" if out['abstained_count'] else ''))
    for tid, v in sorted(out['per_task'].items()):
        print(f'  {tid}: {"unmeasured, 0" if v is None else round(100 * v, 1)}')


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    ap.add_argument('--suite', help='default: the suite named in the run dir\'s manifest.json')
    args = ap.parse_args(argv)
    run_dir = Path(args.run_dir)
    name = args.suite or json.loads((run_dir / 'manifest.json').read_text())['suite']
    print_summary(judge_run(run_dir, get_suite(name)))


if __name__ == '__main__':
    main()
