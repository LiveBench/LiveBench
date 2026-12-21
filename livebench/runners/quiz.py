"""quiz: LiveBench v1's one-shot question banks (Data Analysis, Reasoning) run on this harness's model layer.

A quiz task is one chat call with no system prompt, no tools and no sandbox: the question's `turns[0]` is the only
message, exactly as v1's gen_api_answer.get_answer sends it (a question may name a `system_prompt`; none of the active
ones do). The reply is graded by judges.v1_common.score_answer, which reproduces v1's play_a_match_gt, so a model run here
gets the number the v1 repo would have given it.

    python3 -m livebench.runners.quiz --suite reasoning --model <key> [--task-id spatial/<qid> ...] [--concurrency 8]
    python3 -m livebench.runners.quiz --suite data_analysis --model models/<key>.json --label <label> --out runs
    python3 -m livebench.runners.quiz --suite data_analysis --regrade runs/data_analysis/<label>      # re-score saved answers, no model call

`harness.run` is NOT the driver for these suites: its loop opens every conversation with a system message and needs a
sandbox pod, neither of which v1 has. QuizSuite is still a `Suite` (runners.base.get_suite knows 'data_analysis' and
'reasoning'), so the task banks load and result rows are shaped the usual way; `system_prompt`/`tools` refuse, pointing
here. Output layout matches harness.run: <out>/<suite>/<label>/{manifest.json,results.jsonl,summary.json} plus one
<task>/<question_id>.json per question (the request, the reply, the usage).

Request parameters, as v1 sends them: `max_tokens` is the model config's max_output_tokens (required: v1 never ran a board
model without an explicit cap); temperature is 0 unless the model config sets one or the model is a reasoning model (v1's
thinking-model configs override the 0 default -- Anthropic to 1, others leave it to the provider). `--max-tokens` and
`--temperature` override both for one run and are recorded in the manifest and every row's provenance.

eval_status, as v1 records it on the answer row: `api_error` when the call still fails after LitellmModel's retries (the
answer is empty), `token_exhaustion` when the provider stopped on length and returned no text. Both score 0 before the
scorer runs. A reply cut on length that still carries text is graded as it stands, as in v1.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import logging
import os
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

from livebench.harness import litellm_pin
from livebench.harness.config import ModelConfig
from livebench.harness.loop import LoopStats
from livebench.judges.v1.common import ACTIVE_TASKS, EVAL_ERROR, score_answer
from livebench.runners.base import Suite, TaskRecord, task_files

REPO_ROOT = Path(__file__).resolve().parents[2]
CATEGORIES = tuple(ACTIVE_TASKS)      # ('data_analysis', 'reasoning')
NOT_THE_DRIVER = ('{suite} runs with `python3 -m livebench.runners.quiz --suite {suite} ...`, not harness.run: v1 sends the question '
                  'with no system prompt, no tools and no sandbox, and this suite reproduces that')


class QuizSuite(Suite):
    """One v1 category (data_analysis or reasoning): every tasks/<category>/<task>/records.jsonl, one question per task."""
    iteration_limit = 1
    uses_images = False
    resumable = False

    def __init__(self, category: str):
        if category not in CATEGORIES:
            raise ValueError(f'unknown quiz category {category!r}; expected one of {CATEGORIES}')
        self.category = category
        self.task_type = category
        self.task_file = f'tasks/{category}'

    # --- tasks ---
    def load_tasks(self, repo_root: Path, task_file: str = '') -> list[TaskRecord]:
        """Each record is a v1 question row verbatim (question_id, turns, ground_truth, task, livebench_release_date, ...).
        task_id is '<task dir>/<question_id>' so the banks of a category never collide and a row names its bank."""
        path = repo_root / (task_file or self.task_file)
        files = task_files(path)
        if not files:
            raise FileNotFoundError(f'{self.task_type}: no records under {path}')
        tasks = []
        for f in files:
            bank = f.parent.name
            for line in f.read_text(encoding='utf-8').splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get('enabled') is False:
                    continue
                turns = list(rec['turns'])
                t = TaskRecord(task_id=f'{bank}/{rec["question_id"]}', task_type=self.task_type, request=turns[0],
                               category=rec.get('category', self.category), eval=None, raw=rec, turns=turns)
                t.source = f
                tasks.append(t)
        return tasks

    @staticmethod
    def bank_of(task: TaskRecord) -> str:
        return task.task_id.split('/', 1)[0]

    def messages(self, task: TaskRecord) -> list[dict]:
        """The request v1 sends: an optional question-level system prompt (no active question has one), then turns[0]."""
        msgs = []
        if 'system_prompt' in task.raw:
            msgs.append({'role': 'system', 'content': task.raw['system_prompt']})
        msgs.append({'role': 'user', 'content': task.turns[0]})
        return msgs

    def grade(self, task: TaskRecord, answer_text: str, eval_status: Optional[str]) -> tuple[float, Optional[str]]:
        return score_answer(self.bank_of(task), task.raw, answer_text, eval_status)

    # --- Suite hooks: harness.run is not the driver (see module docstring) ---
    def system_prompt(self, task: TaskRecord, ctx: dict) -> str:
        raise RuntimeError(NOT_THE_DRIVER.format(suite=self.task_type))

    def tools(self, sandbox, ctx: dict) -> list:
        raise RuntimeError(NOT_THE_DRIVER.format(suite=self.task_type))

    def result_row(self, task: TaskRecord, ctx: dict, stats: LoopStats, transcript_path: Optional[Path]) -> dict:
        """ctx carries what the driver recorded for the call: answer, reasoning, usage, finish_reason, eval_status, error.
        score/eval_status come from grade() unless ctx already holds them (the driver grades once, then builds the row)."""
        answer = ctx.get('answer') or ''
        if 'score' in ctx:
            score, status = ctx['score'], ctx.get('eval_status')
        else:
            score, status = self.grade(task, answer, ctx.get('eval_status'))
        return {
            'task_id': task.task_id, 'task_type': self.task_type, 'question_id': task.raw['question_id'],
            'task': self.bank_of(task), 'v1_task': task.raw.get('subtask') or task.raw.get('task'), 'category': task.category,
            'score': score, 'eval_status': status,
            'answer': answer, 'reasoning': ctx.get('reasoning'),
            'usage': ctx.get('usage') or {}, 'duration': stats.duration, 'finish_reason': stats.finish_reason,
            # The successful call alone (chat()'s turn.latency). `duration` is wall clock from before chat(), so it also holds
            # every 429 wait chat() sat through, which on a rate-limited account can be minutes per question.
            'llm_s': round(stats.llm_latency, 3),
            'error': stats.error, 'model': ctx.get('model_name'),
            'provenance': {'livebench_release_date': task.raw.get('livebench_release_date'), **(ctx.get('provenance') or {})},
        }


# --- the driver -----------------------------------------------------------------------------------------------------

def request_config(model: ModelConfig, max_tokens: Optional[int] = None, temperature: Optional[float] = None) -> ModelConfig:
    """The model config with v1's request parameters applied: an explicit max_tokens cap and temperature 0 for a
    non-reasoning model that sets none. Overrides win; a missing cap is an error (v1 never ran without one)."""
    cfg = dataclasses.replace(model)
    # One call, no history: nothing to compact. A server_compaction endpoint would otherwise refuse to build a client
    # without an agentic run's mask trigger (LitellmModel), failing every row as api_error before a call.
    cfg.server_compaction = False
    if max_tokens is not None:
        # 0 = send no cap: a host that rejects max_output_tokens runs at its own ceiling
        cfg.max_output_tokens = max_tokens or None
    elif cfg.max_output_tokens is None:
        raise ValueError(f'{model.display_name}: max_output_tokens is not set; v1 always sent an explicit cap (--max-tokens N, or 0 for the host ceiling)')
    if temperature is not None:
        cfg.temperature = temperature
    elif cfg.temperature is None and not cfg.resolved_is_reasoning():
        cfg.temperature = 0
    return cfg


def answer_one(model, suite: QuizSuite, task: TaskRecord) -> dict:
    """One chat call -> {answer, reasoning, usage, finish_reason, eval_status, error, latency}."""
    msgs = suite.messages(task)
    t0 = time.time()
    try:
        turn = model.chat(msgs, tools=[])
    except Exception as e:  # noqa: BLE001 -- v1: all retries failed -> eval_status api_error, answer empty
        return {'answer': '', 'reasoning': None, 'usage': {}, 'finish_reason': 'error', 'eval_status': 'api_error',
                'error': f'{type(e).__name__}: {str(e)[:500]}', 'latency': time.time() - t0, 'messages': msgs}
    text = turn.content or ''
    status = None
    if not text.strip() and turn.finish_reason == 'length':
        status = 'token_exhaustion'      # v1: finish_reason=length + empty content, whatever reasoning was returned
    return {'answer': text, 'reasoning': turn.reasoning, 'usage': turn.usage, 'finish_reason': turn.finish_reason or 'stop',
            'eval_status': status, 'error': None, 'latency': turn.latency, 'messages': msgs}


def run_quiz(model: ModelConfig, suite: QuizSuite, tasks: list[TaskRecord], out_dir: Path, label: str,
             concurrency: int = 1, max_tokens: Optional[int] = None, temperature: Optional[float] = None,
             resume: bool = False) -> list[dict]:
    from livebench.harness.llm.litellm_model import LitellmModel
    lite = litellm_pin.check(what='livebench.runners.quiz')   # raises off the pin unless main() (or the caller) set the override
    cfg = request_config(model, max_tokens, temperature)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / 'results.jsonl'
    start_path = out_dir / 'manifest.json'
    model_record = cfg.record()
    start = None
    if results_path.exists() or start_path.exists():
        if not resume:
            raise ValueError(f'{out_dir}: quiz run already exists, use --resume or use a different --label')
        if not start_path.exists():
            raise ValueError(f'{out_dir}: quiz run has no manifest, use a different --label')
        start = json.loads(start_path.read_text(encoding='utf-8'))
        if start.get('model') != model_record:
            raise ValueError(f'{out_dir}: quiz model or request settings differ, use a different --label')
    done = _done_ids(out_dir) if resume else set()
    tasks = [t for t in tasks if t.task_id not in done]
    manifest = {'suite': suite.task_type, 'label': label, 'model': model_record, 'tasks': [t.task_id for t in tasks],
                'resumed_over': sorted(done), 'request': {'max_tokens': cfg.max_output_tokens, 'temperature': cfg.temperature,
                                                          'system_prompt': False}, 'litellm': lite, 'started_at': time.time()}
    if start is not None:
        # Never overwrite the start manifest on a resume: this one goes next to it, and a litellm record that differs from
        # the start one is appended to it (litellm_resumes), as harness.run does.
        (out_dir / f'manifest.resume-{int(time.time())}.json').write_text(json.dumps(manifest, indent=1))
        if lite != start.get('litellm'):
            start.setdefault('litellm_resumes', []).append(lite)
            start_path.write_text(json.dumps(start, indent=1))
    else:
        with start_path.open('x', encoding='utf-8') as stream:
            json.dump(manifest, stream, indent=1)
    logging.info(f'run {label}: {len(tasks)} question(s), concurrency {concurrency}, out {out_dir}')
    lock = threading.Lock()
    # One model object per run: usage totals accumulate there; the per-row usage comes from the turn itself.
    llm = LitellmModel(cfg)
    provenance = {'model': model_record, 'run_label': label, 'request': manifest['request'], 'litellm': lite}

    def one(task: TaskRecord) -> dict:
        stats = LoopStats()
        got = answer_one(llm, suite, task)
        stats.llm_calls = 1
        stats.llm_latency = got['latency']
        stats.finish_reason = got['finish_reason']
        stats.error = got['error']
        stats.ended_at = time.time()
        score, status = suite.grade(task, got['answer'], got['eval_status'])
        ctx = {**got, 'score': score, 'eval_status': status, 'model_name': model.display_name, 'provenance': provenance}
        row = suite.result_row(task, ctx, stats, None)
        task_dir = out_dir / suite.bank_of(task)
        task_dir.mkdir(parents=True, exist_ok=True)
        (task_dir / f'{task.raw["question_id"]}.json').write_text(json.dumps(
            {'task_id': task.task_id, 'messages': got['messages'], 'answer': got['answer'], 'reasoning': got['reasoning'],
             'usage': got['usage'], 'finish_reason': got['finish_reason'], 'eval_status': status, 'score': score, 'error': got['error']},
            ensure_ascii=False, indent=1, default=str), encoding='utf-8')
        with lock:
            with results_path.open('a', encoding='utf-8') as f:
                f.write(json.dumps(row, ensure_ascii=False, default=str) + '\n')
        logging.info(f'[{task.task_id}] score={score} eval_status={status} finish={got["finish_reason"]} '
                     f'out_tokens={got["usage"].get("completion_tokens")} {got["latency"]:.0f}s')
        return row

    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        rows = list(ex.map(one, tasks))
    summary = summarize(results_path)
    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=1))
    logging.info(f'{suite.task_type}: {summary["category_mean"]} over {len(summary["tasks"])} task(s) '
                 f'({summary["n"]} rows, {summary["api_error"]} api_error, {summary["token_exhaustion"]} token_exhaustion, '
                 f'{summary["eval_error"]} eval_error); usage {llm.total_usage}')
    return rows


def regrade(suite: QuizSuite, tasks: list[TaskRecord], run_dir: Path) -> dict:
    """Re-score a finished run dir's answers with the current scorers: no model call, the answers are what the model gave.
    A row the scorer failed on (eval_error) is scored again; token_exhaustion / api_error keep their status. Rewrites
    results.jsonl, the per-question files and summary.json; the first regrade keeps the original as results.jsonl.pre-regrade."""
    by_id = {t.task_id: t for t in tasks}
    results_path = run_dir / 'results.jsonl'
    rows = [json.loads(ln) for ln in results_path.read_text(encoding='utf-8').splitlines() if ln.strip()]
    changed = 0
    for r in rows:
        task = by_id.get(r['task_id'])
        if task is None:
            raise ValueError(f"{run_dir}: row {r['task_id']} is not in {suite.task_type}'s task bank")
        prior = r.get('eval_status')
        score, status = suite.grade(task, r.get('answer') or '', None if prior == EVAL_ERROR else prior)
        if (score, status) != (r.get('score'), prior):
            changed += 1
        r['score'], r['eval_status'] = score, status
        qfile = run_dir / suite.bank_of(task) / f'{task.raw["question_id"]}.json'
        if qfile.exists():
            q = json.loads(qfile.read_text(encoding='utf-8'))
            q['score'], q['eval_status'] = score, status
            qfile.write_text(json.dumps(q, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    backup = run_dir / 'results.jsonl.pre-regrade'
    if not backup.exists():
        backup.write_text(results_path.read_text(encoding='utf-8'), encoding='utf-8')
    results_path.write_text(''.join(json.dumps(r, ensure_ascii=False, default=str) + '\n' for r in rows), encoding='utf-8')
    summary = summarize(results_path)
    (run_dir / 'summary.json').write_text(json.dumps(summary, indent=1))
    return {**summary, 'changed': changed}


def summarize(results_path: Path) -> dict:
    """Per-bank means and the category mean (the mean of the bank means, as the v1 board computes a category), in 0-100."""
    rows = [json.loads(ln) for ln in results_path.read_text(encoding='utf-8').splitlines() if ln.strip()]
    by_task: dict[str, list[float]] = {}
    for r in rows:
        by_task.setdefault(r['task'], []).append(float(r['score']))
    tasks = {t: {'n': len(v), 'mean': round(100 * statistics.fmean(v), 3)} for t, v in sorted(by_task.items())}
    return {'n': len(rows), 'tasks': tasks,
            'category_mean': round(statistics.fmean(t['mean'] for t in tasks.values()), 3) if tasks else None,
            'api_error': sum(r.get('eval_status') == 'api_error' for r in rows),
            'token_exhaustion': sum(r.get('eval_status') == 'token_exhaustion' for r in rows),
            'eval_error': sum(r.get('eval_status') == 'eval_error' for r in rows)}


def _done_ids(out_dir: Path) -> set[str]:
    results_path = out_dir / 'results.jsonl'
    if not results_path.exists():
        return set()
    return {json.loads(ln)['task_id'] for ln in results_path.read_text(encoding='utf-8').splitlines() if ln.strip()}


def _continues_its_run(out_dir: Path, tasks: list[TaskRecord]) -> bool:
    """A quiz --resume needs no checkpoint (every selected question without a row is answered), so it is held to its run's
    recorded litellm (litellm_pin.check_resume) only when it continues what that run started: the run has rows, and every
    question it would answer is one of the start manifest's. Anything else is a fresh run (the plain pin check)."""
    manifest_path = out_dir / 'manifest.json'
    done = _done_ids(out_dir)
    if not done or not manifest_path.exists():
        return False
    started = set(json.loads(manifest_path.read_text()).get('tasks') or [])
    return all(t.task_id in started for t in tasks if t.task_id not in done)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--suite', required=True, choices=CATEGORIES)
    ap.add_argument('--model', help='a key under models/, a config path, or inline JSON (not with --regrade)')
    ap.add_argument('--task-id', nargs='*', help='<task>/<question_id> ids, or bare <task> names to run whole banks')
    ap.add_argument('--task-file', help='a records file, a task dir or a category dir (default tasks/<suite>)')
    ap.add_argument('--max-tasks', type=int)
    ap.add_argument('--concurrency', type=int, default=4)
    ap.add_argument('--label')
    ap.add_argument('--out', default=str(REPO_ROOT / 'runs'))
    ap.add_argument('--max-tokens', type=int, help="override the model config's max_output_tokens for this run; 0 sends no cap")
    ap.add_argument('--temperature', type=float, help='override the temperature policy (0 for non-reasoning models, else unset)')
    ap.add_argument('--resume', action='store_true', help='skip questions that already have a row in results.jsonl of --label')
    ap.add_argument('--regrade', metavar='RUN_DIR', help="re-score a finished run dir's answers with the current scorers (no model call)")
    ap.add_argument('--allow-unpinned-litellm', metavar='REASON',
                    help='run although the installed litellm is not the pin in constraints.txt (a deliberate '
                    'experiment); the reason is recorded in manifest.json and the rows\' provenance. Without it the run refuses')
    args = ap.parse_args(argv)
    if args.regrade:
        suite = QuizSuite(args.suite)
        out = regrade(suite, suite.load_tasks(REPO_ROOT, args.task_file or ''), Path(args.regrade))
        print(json.dumps(out, indent=1))
        return 0
    if not args.model:
        ap.error('--model is required (unless --regrade)')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    for noisy in ('httpx', 'LiteLLM', 'urllib3'):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    model = ModelConfig.load(args.model)
    label = args.label or f"{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d-%H%M%S')}-{args.suite}-{model.display_name}"
    suite = QuizSuite(args.suite)
    tasks = suite.load_tasks(REPO_ROOT, args.task_file or '')
    if args.task_id:
        wanted = set(args.task_id)
        tasks = [t for t in tasks if t.task_id in wanted or suite.bank_of(t) in wanted]
    if args.max_tasks:
        tasks = tasks[:args.max_tasks]
    if not tasks:
        print('no tasks selected', file=sys.stderr)
        return 2
    # Before any model call: a run off the pinned litellm is not comparable (livebench/harness/litellm_pin.py).
    out_dir = Path(args.out) / args.suite / label
    try:
        lite = (litellm_pin.check_resume(json.loads((out_dir / 'manifest.json').read_text()).get('litellm'),
                                         args.allow_unpinned_litellm, what='livebench.runners.quiz')
                if args.resume and _continues_its_run(out_dir, tasks) else
                litellm_pin.check(args.allow_unpinned_litellm, what='livebench.runners.quiz'))
    except litellm_pin.UnpinnedLitellm as e:
        print(f'error: {e}', file=sys.stderr)
        return 4
    if lite.get('unpinned_override'):
        os.environ[litellm_pin.OVERRIDE_ENV] = lite['unpinned_override']   # LitellmModel's own check
    try:
        run_quiz(model, suite, tasks, out_dir, label, concurrency=args.concurrency,
                 max_tokens=args.max_tokens, temperature=args.temperature, resume=args.resume)
    except (ValueError, FileExistsError) as e:
        print(f'error: {e}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
