# Copyright LiveBench authors (https://github.com/LiveBench/LiveBench), derived from FastChat (lm-sys/FastChat).
# Licensed under the Apache License, Version 2.0; see LICENSE and NOTICE. Modified: import paths and documentation.
"""LiveBench v1 grading, shared by the Data Analysis and Reasoning scorers.

Two things live here, both carried over from the v1 harness (LiveBench/livebench) so that an answer graded in this repo
gets the number v1's `gen_ground_truth_judgment.py` gives it:

1. `last_boxed_only_string`, `remove_boxed`, `levenshtein_distance`: `livebench/process_results/util.py`, verbatim. The
   per-task scorers under livebench/judges/v1/data_analysis/<task>/utils.py and livebench/judges/v1/reasoning/<task>/utils.py import them from
   here. The tablereformat scorer also uses explicit checks so Python optimization cannot remove them.

2. `score_answer`: the grading policy of `play_a_match_gt` (gen_ground_truth_judgment.py), for the active tasks of the two
   categories. Same order of operations as v1: strip `<think>...</think>`; an answer whose eval_status is api_error or
   token_exhaustion scores 0 before any scorer runs; route on the question's `subtask`/`task` to the scorer with the
   arguments v1 passes (tablereformat takes the prompt text and a parser version chosen by livebench_release_date; the
   zebra scorer is chosen by release date; tablejoin takes the prompt text); a scorer exception scores 0 with eval_status
   `eval_error`. The scorers print diagnostics to stdout exactly as v1's do.
"""
from __future__ import annotations

import re
from typing import Optional

# ---- livebench/process_results/util.py (verbatim) -------------------------------------------------------------------


def last_boxed_only_string(string: str) -> Optional[str]:
    idx = string.rfind("\\boxed")

    if "\\boxed " in string:
        return "\\boxed " + string.split("\\boxed ")[-1].split("$")[0]
    if idx < 0:
        idx = string.rfind("\\fbox")
        if idx < 0:
            return None

    i = idx
    right_brace_idx = None
    num_left_braces_open = 0
    while i < len(string):
        if string[i] == "{":
            num_left_braces_open += 1
        if string[i] == "}":
            num_left_braces_open -= 1
            if num_left_braces_open == 0:
                right_brace_idx = i
                break
        i += 1

    if right_brace_idx is None:
        retval = None
    else:
        retval = string[idx : right_brace_idx + 1].replace("$", "").replace("fbox","boxed")

    return retval


def remove_boxed(s: str) -> str:
    if "\\boxed " in s:
        left = "\\boxed "
        assert s[: len(left)] == left
        return s[len(left) :]

    left = "\\boxed{"

    assert s[: len(left)] == left
    assert s[-1] == "}"

    return s[len(left) : -1]


def levenshtein_distance(a, b):
    """Edit distance between two sequences (lists, tuples, or strings).

    Pure-Python so it has NO dependency on the ``Levenshtein``/``python-Levenshtein``
    package, whose accepted input types vary by version: the legacy C extension
    accepted lists of ints, but modern ``Levenshtein`` (>=0.21, rapidfuzz-based)
    accepts only str/bytes. Comparing elements with ``==`` means this works directly
    on the integer token sequences the olympiad scorer builds, on any environment.
    """
    n, m = len(a), len(b)
    # dp[i][j] = edit distance between a[:i] and b[:j].
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    # Base cases: transforming to/from an empty sequence costs one op per element.
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(n + 1):
        dp[i][0] = i
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if a[i - 1] == b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]          # tokens match: no cost
            else:
                dp[i][j] = 1 + min(dp[i - 1][j],     # deletion
                                   dp[i][j - 1],     # insertion
                                   dp[i - 1][j - 1]) # substitution
    return dp[n][m]


# ---- gen_ground_truth_judgment.play_a_match_gt, for the data_analysis + reasoning tasks ------------------------------

# An answer row with one of these statuses scores 0 without being parsed (v1 FAILURE_EVAL_STATUSES).
FAILURE_EVAL_STATUSES = {"api_error", "token_exhaustion"}
# The scorer-side status for an exception raised while grading (v1 writes eval_status "eval_error" + error_msg).
EVAL_ERROR = 'eval_error'

# The v1 scorer names of each category. A question row names its scorer in `task` (or `subtask`); a bank directory
# (tasks/<category>/<dir>) whose rows carry none is routed by its directory name, so name such a bank after its scorer.
ACTIVE_TASKS = {
    'data_analysis': {'consecutive_events': 'consecutive_events', 'tablejoin': 'tablejoin', 'tablereformat': 'tablereformat'},
    'reasoning': {'logic_with_navigation': 'logic_with_navigation', 'spatial': 'spatial', 'theory_of_mind': 'theory_of_mind',
                  'zebra_puzzle': 'zebra_puzzle'},
}


def strip_think(llm_answer: str) -> str:
    """v1: `re.sub(f"<think>.*?<\\/think>", "", llm_answer, flags=re.DOTALL)`. The same regex (`\\/` matches `/`), written
    as a raw string so Python does not warn about the escape."""
    return re.sub(r"<think>.*?</think>", "", llm_answer, flags=re.DOTALL)


def route(task_or_subtask: str, question: dict, question_text: str, ground_truth, llm_answer: str, debug: bool = False):
    """The scorer call v1 makes for a data_analysis / reasoning task, with the same arguments. Raises NotImplementedError
    for a task outside the two categories, as v1 does (the caller turns that into score 0 / eval_error, also as v1 does)."""
    task = question.get('task', task_or_subtask)
    if task_or_subtask == "cta":
        from livebench.judges.v1.data_analysis.cta.utils import cta_process_results
        return cta_process_results(ground_truth, llm_answer, debug)
    elif task_or_subtask == "tablereformat":
        from livebench.judges.v1.data_analysis.tablereformat.utils import table_process_results
        if question["livebench_release_date"] >= "2025-04-25":
            version = "v2"
        else:
            version = "v1"
        return table_process_results(question_text, ground_truth, llm_answer, version, debug)
    elif task_or_subtask == "tablejoin":
        from livebench.judges.v1.data_analysis.tablejoin.utils import joinmap_process_results
        return joinmap_process_results(question_text, ground_truth, llm_answer, debug)
    elif task_or_subtask == "consecutive_events":
        from livebench.judges.v1.data_analysis.consecutive_events.utils import consecutive_events_process_results
        return consecutive_events_process_results(ground_truth, llm_answer, debug)
    elif 'zebra_puzzle' in task_or_subtask:
        from livebench.judges.v1.reasoning.zebra_puzzle.utils import get_zebra_puzzle_evaluator
        zebra_evaluator = get_zebra_puzzle_evaluator(question["livebench_release_date"])
        return zebra_evaluator(ground_truth, llm_answer, debug)
    elif task_or_subtask == "spatial":
        from livebench.judges.v1.reasoning.spatial.utils import spatial_process_results
        return spatial_process_results(ground_truth, llm_answer, debug)
    elif task_or_subtask == "theory_of_mind":
        from livebench.judges.v1.reasoning.theory_of_mind.utils import theory_of_mind_process_results
        return theory_of_mind_process_results(ground_truth, llm_answer, debug)
    elif task_or_subtask == "logic_with_navigation":
        from livebench.judges.v1.reasoning.logic_with_navigation.utils import logic_with_navigation_process_results
        return logic_with_navigation_process_results(ground_truth, llm_answer, debug)
    raise NotImplementedError(f"This task ({task_or_subtask}) has not been implemented yet.")


def score_answer(task: str, question: dict, answer_text: str, eval_status: Optional[str] = None,
                 debug: bool = False) -> tuple[float, Optional[str]]:
    """(score, eval_status) for one answer, as v1's play_a_match_gt records them in judgment.jsonl.

    `task` is the bank directory the question came from; it names the scorer only when the row carries no
    `task`/`subtask` of its own. `question` is the row as written in tasks/<category>/<task>/records.jsonl. `answer_text`
    is the model's final text (v1: choices[0].turns[-1]); `eval_status` is the answer row's status (None, api_error,
    token_exhaustion). The returned status is `eval_error` when the scorer raised, else `eval_status` unchanged.
    `score` is a plain float in [0, 1] (tablejoin's numpy rounding and zebra's half-credit included)."""
    if "ground_truth" not in question:
        raise ValueError("Questions must have ground_truth to run gen_ground_truth_judgment.")
    task_or_subtask = question["subtask"] if "subtask" in question.keys() else question.get("task", ACTIVE_TASKS_FLAT.get(task, task))
    question_text = question["turns"][0]
    ground_truth = question.get("ground_truth", None)
    llm_answer = strip_think(answer_text or '')
    score = 0
    eval_error = None
    try:
        if eval_status in FAILURE_EVAL_STATUSES:
            score = 0
        else:
            score = route(task_or_subtask, question, question_text, ground_truth, llm_answer, debug)
    except Exception as e:  # noqa: BLE001 -- v1 records any scorer failure as score 0 + eval_error
        eval_error = f"{type(e).__name__}: {e}"
        score = 0
    status = EVAL_ERROR if eval_error else (eval_status or None)
    return float(score), status


ACTIVE_TASKS_FLAT = {d: t for cat in ACTIVE_TASKS.values() for d, t in cat.items()}
