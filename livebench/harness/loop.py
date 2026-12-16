"""The benchmark agent loop.

Every benchmarked model gets the same contract: one static system prompt, one fixed tool inventory,
one tool call per turn, an iteration cap the model is told about, no compaction or summarization, and
a deterministic observation-masking policy (epoch-quantized, oldest tool results first).

The loop knows nothing about a suite: a Suite supplies the prompt, the tools, and the terminal
condition (a tool that sets `terminate`).
"""
from __future__ import annotations

import json
import logging
import re
import time
import dataclasses
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Callable, Optional

import litellm

from livebench.harness.llm.litellm_model import REASONING_REPLAY_KEYS, RESPONSES_OUTPUT_KEY, AssistantTurn, LitellmModel, ToolCall
from livebench.harness.sandbox.client import is_unreachable
from livebench.harness.tools.base import Tool, ToolEnvironmentFault, ToolResult

# Consecutive tool calls that must fail with an unreachable sandbox before the loop gives up. A
# dead sandbox otherwise looks to the model like an ordinary tool error, so it keeps talking to it
# at full LLM cost. Five in a row cannot happen on a healthy run; a single blip resets the count.
ENV_FAULT_LIMIT = 5


class EnvironmentFault(RuntimeError):
    """The sandbox stopped answering. Not the model's failure, and not a gradeable run."""

# Uniform context policy: the same numbers for every model whose window can hold them (see ContextBudget).
MASK_TRIGGER_TOKENS = 200_000
MASK_KEEP_RECENT = 10
MASK_BATCH = 20
MAX_CONTEXT_TOKENS = 235_000
# The ceiling rail fires AT MAX_CONTEXT_TOKENS but drops down to this, not to just under the
# ceiling -- see truncate_to_ceiling for why that difference is worth a constant.
TRUNCATE_TARGET_TOKENS = 200_000
# Marks the user message that opens turn 2, 3, ... of a multi-turn task. The ceiling rail never drops a
# marked message (see ceiling_cut) and apply_cut sends the kept tickets as one user message; strip_internal_keys
# removes the key before a request is sent.
TICKET_KEY = '_turn'
ELIDED_STUB = '[elided by the harness: old tool output. Re-run the tool or re-read the file if you need it again.]'
# A provider tokenises an image at a roughly fixed cost; count that, NOT the base64 length, or a
# ~300KB screenshot reads as ~75k tokens and the context math is nonsense (masking never fires on
# real text, or fires constantly). Screenshots are also hard-capped to the most recent few, per
# browser act, so the request payload is bounded no matter how long the run is.
IMAGE_TOKEN_COST = 1600
MASK_KEEP_IMAGES = 12
# The three numbers above are in approx_tokens units (chars/4). Providers count the same payload at roughly
# 1.3-1.8x that on code/JSON-heavy histories. A model with a smaller DECLARED window
# (ModelConfig.context_length) gets the same policy scaled down to fit, and nothing else changes.
REAL_TOKENS_PER_ESTIMATED = 2.0
# A provider that rejects a request as too long is answered by shrinking this run's budget to fit
# the counts it reported (or by this factor when it reports none) and re-sending. Bounded per run.
OVERFLOW_SHRINK = 0.7
OVERFLOW_HEADROOM = 0.9
MAX_OVERFLOW_RETRIES = 4
# A shrunk ceiling never goes below this: the system prompt, the task and one tool round must still fit, or the
# loop sends the brief alone on every later call. A provider that rejects a prompt this small is misreporting
# something else (e.g. a max_tokens limit worded as a context overflow).
OVERFLOW_FLOOR_TOKENS = 24_000
# Anthropic / Fireworks / OpenAI / xAI / Gemini wordings of the same refusal.
_OVERFLOW_TEXT = re.compile(r'prompt is too long|maximum context length|maximum prompt length|context length exceeded|context window'
                            r'|exceeds the maximum number of tokens|too many tokens', re.IGNORECASE)
IMAGE_ELIDED_STUB = '[old screenshot elided by the harness — act on the latest screenshot; re-open the page if you need this view again.]'

# Wind-down reminder: appended as the last user message once the iteration cap is reached; tool
# calls are disabled for that final completion.
WIND_DOWN_REMINDER = ('\n\n---\n<system_reminder>\nThis turn has reached its effort limit (tool-call/credit budget) and tool calls are now '
                      'disabled — do not attempt one. Using only the information already gathered, reply now with your best-effort answer: what you '
                      'found, what is complete, and what remains. Do not ask the user whether to continue — that offer is appended automatically.\n'
                      '</system_reminder>')
PARALLEL_NOTE = ('\n\nNote: You attempted to call {n} additional tool(s) ({names}) in parallel, but parallel tool calls are not supported. '
                 'Only the first tool call was executed. Please retry the remaining tool call(s) sequentially, one at a time.')
DEFAULT_WRAP_UP_TEXT = 'You are close to the turn limit. Finish now: submit or write out what you have. Do not start new work.'
# The tool result a resumed run (run.py --resume) records for a call that was running when the harness died. Its effect
# on the sandbox is unknown, so it is neither re-run (it may have half-happened) nor re-sampled (the model already chose
# it); the model is told, as it is told about any other tool error, and decides what to check.
INTERRUPTED_TOOL_NOTE = ('Error running tool {name}: the benchmark harness restarted while this call was running. It may or may not '
                         'have taken effect; check the current state before repeating it.')
# A reply the PROVIDER cut at the output cap (finish_reason 'length') with no tool call is not the model choosing to
# stop: it spent the whole output budget thinking. One nudge per cut streak, in every suite and on top of the suite's
# bare_text_reprompts; a second cut in a row ends the turn. The cut message is not replayed (its thinking block is
# unsigned/incomplete and it carries no decision).
LENGTH_CUT_REPROMPTS = 1
LENGTH_CUT_NUDGE = ('Your previous reply was cut off at the output token limit before you called any tool, so nothing was done. '
                    'Keep your reasoning short and act now: call a tool with the next concrete step.')
# Opt-in per-turn wall-time limit (AgentLoop.turn_wall_limit_s; set from a task record's turn_wall_limit_s). Appended
# ONCE per turn to the first tool result after which no more than WALL_WARNING_S, or WALL_WARNING_FRACTION of the limit,
# whichever is smaller, remains. The turn then ends like the iteration limit ends it, minus the wind-down call.
# On the clock: model time (_timed_chat) and tool time. The limit is checked only after a reply's tool call has run: a
# reply whose model call crossed the limit still has its tool call run to completion (bounded by the tool's own
# timeout), and the turn ends before the next model call. So a turn can overrun the limit by one tool call.
WALL_WARNING_NOTE = ('\n\nNote: about {remaining} of working time remain for this message. Finish and save what you have '
                     'now; do not start new work.')
WALL_WARNING_S = 300
WALL_WARNING_FRACTION = 0.15
BARE_TEXT_NUDGE = ('You ended your message without calling any tool. If you have fully finished the task and committed your work, call the `stop` tool to end. Otherwise do not just describe what you will do -- continue now by calling tools to make and verify the changes.')


def _is_image_carrier(m: dict) -> bool:
    return '_image_for' in m


def strip_internal_keys(messages: list[dict]) -> list[dict]:
    """Drop harness-internal keys (any underscore-prefixed, e.g. the `_image_for` masking marker)
    before a request goes to the provider. The marker has to survive on self.messages so
    mask_old_screenshots can find it, but a strict OpenAI-schema provider (Fireworks) rejects the
    extra field: `Extra inputs are not permitted, field: messages[i]._image_for`. Non-mutating --
    builds fresh dicts so self.messages keeps its markers."""
    return [{k: v for k, v in m.items() if not k.startswith('_')} for m in messages]


def join_adjacent_users(messages: list[dict]) -> list[dict]:
    """Send back-to-back user messages as one user message, in order.

    The loop can put a user note straight after another user message: a wrap-up or wind-down note
    after a screenshot carrier (browser, wrap-up at call 130), or a rail cut leaving a later
    user message right after the head. Anthropic and Gemini get them merged by litellm anyway; some
    OpenAI-compatible providers reject consecutive user messages. Two text contents join with a blank
    line; otherwise the contents' parts are concatenated, as litellm's own merge does. Returns the SAME
    list when no two user messages are adjacent, so every other request is sent byte-identical, and
    never mutates its input."""
    if not any(a.get('role') == b.get('role') == 'user' for a, b in pairwise(messages)):
        return messages
    out: list[dict] = []
    for m in messages:
        if out and m.get('role') == 'user' and out[-1].get('role') == 'user':
            out[-1] = {**out[-1], 'content': _join_contents(out[-1].get('content'), m.get('content'))}
        else:
            out.append(m)
    return out


def _join_contents(a, b):
    if isinstance(a, str) and isinstance(b, str):
        return f'{a}\n\n{b}'
    def parts(c):
        return [{'type': 'text', 'text': c}] if isinstance(c, str) else list(c or [])
    return parts(a) + parts(b)


def _has_live_image(m: dict) -> bool:
    return isinstance(m.get('content'), list) and any(
        isinstance(p, dict) and p.get('type') == 'image_url' for p in m['content'])


# litellm stores a Gemini thought signature (~0.3-20k chars of base64) up to three times: appended to the tool-call id
# (`call_<id>__thought__<sig>`), again on the answering tool message's tool_call_id, and in
# provider_specific_fields.thought_signatures. On the pinned litellm (constraints.txt) the wire carries it
# once, as the part's thoughtSignature. The estimate leaves every copy out of a message's chars (_without_thought_signatures).
#
# Google does not bill a signature by its length. Replaying a signed turn makes Google restore that turn's thoughts and
# bill them as prompt tokens (the turn's own thoughtsTokenCount):
#   Gemini 4:   billed = count(body without the thought-summary text) + thoughts + 8 per replayed turn
#   Gemini 3.x: billed = count(body as sent, summary text included) + thoughts
# The default estimate counts the visible parts only, so a thinking-heavy Gemini history can reach Google's 1,048,576
# limit while the estimate reads far less.
#
# ContextBudget.count_replayed_thoughts (run.py --count-replayed-thoughts; opt-in, off by default) counts each signed
# assistant turn at what the provider reported for it (USAGE_KEY, written by the loop from AssistantTurn.replay_usage):
# its completion tokens (visible output + thoughts) + REPLAYED_TURN_OVERHEAD_TOKENS on Gemini 4, or + its summary chars/4
# on Gemini 3.x. One provider token is counted as one approx unit, as replayed thinking text already is for providers
# that return it as text. A signed turn without USAGE_KEY (a checkpoint from before the switch, a response without
# usage) falls back to its visible chars/4 + REPLAYED_THOUGHT_FALLBACK_PER_SIGNATURE_CHAR x its signature chars.
# Thoughts per signature char vary widely by turn, so no per-char constant is right; the provider's own number is.
_THOUGHT_SIG = re.compile(r'__thought__[A-Za-z0-9+/=_-]+')
_THOUGHT_SEP = '__thought__'
# The harness-internal key on a stored assistant message: what replaying that turn costs, as the provider reported it
# ({'completion_tokens', 'reasoning_tokens'[, 'summary_billed': True]}). Underscore-prefixed, so strip_internal_keys keeps
# it off the wire; it rides in self.messages, the checkpoint and messages.json. Written only with the switch on.
USAGE_KEY = '_usage'
REPLAYED_TURN_OVERHEAD_TOKENS = 8
# Thought tokens per signature char, for a signed turn that has no USAGE_KEY only: a rough estimate (the ratio varies
# by about 2x between runs). Never used for a turn the provider reported.
REPLAYED_THOUGHT_FALLBACK_PER_SIGNATURE_CHAR = 0.40
# Recorded in manifest.json and each row's provenance when the switch is on; the default estimate records nothing.
CONTEXT_ESTIMATOR_VERSION = 'gemini-replayed-thoughts-1'


def _without_thought_signatures(m: dict) -> dict:
    if m.get('role') == 'tool' and '__thought__' in str(m.get('tool_call_id') or ''):
        m = {**m, 'tool_call_id': _THOUGHT_SIG.sub('', m['tool_call_id'])}
    tcs = m.get('tool_calls')
    if tcs and '__thought__' in json.dumps(tcs, default=str):
        m = {**m, 'tool_calls': json.loads(_THOUGHT_SIG.sub('', json.dumps(tcs, default=str)))}
    psf = m.get('provider_specific_fields')
    if isinstance(psf, dict) and 'thought_signatures' in psf:
        m = {**m, 'provider_specific_fields': {k: v for k, v in psf.items() if k != 'thought_signatures'}}
    return m


def _thought_signatures(m: dict) -> set[str]:
    """The Gemini thought signatures a stored message carries, wherever litellm put them (see _THOUGHT_SIG)."""
    sigs: set[str] = set()
    if m.get('role') == 'tool' and _THOUGHT_SEP in str(m.get('tool_call_id') or ''):
        sigs.update(s[len(_THOUGHT_SEP):] for s in _THOUGHT_SIG.findall(m['tool_call_id']))
    tcs = m.get('tool_calls')
    if tcs:
        dumped = json.dumps(tcs, default=str)
        if _THOUGHT_SEP in dumped:
            sigs.update(s[len(_THOUGHT_SEP):] for s in _THOUGHT_SIG.findall(dumped))
    psf = m.get('provider_specific_fields')
    if isinstance(psf, dict):
        sigs.update(s for s in psf.get('thought_signatures') or [] if isinstance(s, str) and s)
    return sigs


def _estimation_view(m: dict) -> dict:
    """The message as the estimate should see it: each payload counted ONCE.

    litellm's replayed assistant message carries the same thinking twice for Anthropic --
    `thinking_blocks` at top level AND again inside `provider_specific_fields`, each with its ~8k-char
    signature -- plus `reasoning_content`, the same thinking text flattened. Counting every copy put
    the estimate at ~2x the provider's real prompt_tokens on thinking runs, so the ceiling rail fired
    at roughly half the real context for Anthropic only. The replay keeps all three (Gemini needs
    provider_specific_fields); only the estimate de-duplicates. Gemini's thought signatures and USAGE_KEY are left out
    of the view, so a history that carries USAGE_KEY counts exactly as one that does not (see _THOUGHT_SIG).

    A Responses-API turn goes on the wire as its stored output items and nothing else
    (litellm_model._convert_messages_replaying_output); its content, tool_calls, reasoning_content and
    reasoning_items are local copies of the same data. Counting them all put the reasoning in three times
    where the provider returns it as a summary: on one third-party /responses host the
    estimate reached ~1.8x the real input_tokens by turn 5, so masking and the ceiling rail cut at about
    half the intended context (far more often than for the
    same model first-party, whose reasoning arrives as content and was counted once)."""
    if m.get(RESPONSES_OUTPUT_KEY):
        return {'role': m.get('role'), RESPONSES_OUTPUT_KEY: m[RESPONSES_OUTPUT_KEY]}
    if USAGE_KEY in m:
        m = {k: v for k, v in m.items() if k != USAGE_KEY}
    m = _without_thought_signatures(m)
    psf = m.get('provider_specific_fields')
    dup_psf = isinstance(psf, dict) and any(k in m for k in psf)
    dup_reasoning = bool(m.get('thinking_blocks')) and 'reasoning_content' in m
    if not (dup_psf or dup_reasoning):
        return m
    view = {k: v for k, v in m.items() if not (dup_reasoning and k == 'reasoning_content')}
    if dup_psf:
        view['provider_specific_fields'] = {k: v for k, v in psf.items() if k not in m}
    return view


def _view_tokens(m: dict) -> int:
    """chars/4 of one message's _estimation_view, IMAGE_TOKEN_COST per image."""
    content = m.get('content')
    if isinstance(content, list):
        total = 0
        for part in content:
            if isinstance(part, dict) and part.get('type') == 'image_url':
                total += IMAGE_TOKEN_COST
            else:
                total += len(json.dumps(part, ensure_ascii=False, default=str)) // 4
        return total + len(json.dumps({k: v for k, v in m.items() if k != 'content'}, ensure_ascii=False, default=str)) // 4
    return len(json.dumps(m, ensure_ascii=False, default=str)) // 4


def _thought_summary(m: dict) -> str:
    """The thought-summary text a stored Gemini turn carries (thinking_blocks, else reasoning_content)."""
    blocks = m.get('thinking_blocks')
    if isinstance(blocks, list) and blocks:
        return ''.join(str(b.get('thinking') or '') for b in blocks if isinstance(b, dict))
    return str(m.get('reasoning_content') or '')


def replayed_turn_tokens(m: dict) -> Optional[int]:
    """What replaying a signed Gemini assistant turn costs, in approx units; None for any other message (see _THOUGHT_SIG).

    With USAGE_KEY: its completion tokens + REPLAYED_TURN_OVERHEAD_TOKENS (Gemini 4) or + its summary chars/4 (Gemini 3.x,
    `summary_billed`), regardless of its signature length or its chars. Without: the documented fallback."""
    if m.get('role') != 'assistant':
        return None
    sigs = _thought_signatures(m)
    if not sigs:
        return None
    u = m.get(USAGE_KEY)
    if isinstance(u, dict) and isinstance(u.get('completion_tokens'), int):
        extra = len(_thought_summary(m)) // 4 if u.get('summary_billed') else REPLAYED_TURN_OVERHEAD_TOKENS
        return u['completion_tokens'] + extra
    return _view_tokens(_estimation_view(m)) + int(sum(map(len, sigs)) * REPLAYED_THOUGHT_FALLBACK_PER_SIGNATURE_CHAR)


def fallback_turns(messages: list[dict]) -> int:
    """Signed assistant turns the switch counts at the fallback rate (no USAGE_KEY): recorded in the row's provenance."""
    return sum(1 for m in messages if m.get('role') == 'assistant' and _thought_signatures(m)
               and not (isinstance(m.get(USAGE_KEY), dict) and isinstance(m[USAGE_KEY].get('completion_tokens'), int)))


def approx_tokens(messages: list[dict], replayed_thoughts: bool = False) -> int:
    """The policy's size estimate of a request: chars/4 over each message's _estimation_view, IMAGE_TOKEN_COST per image.

    `replayed_thoughts` (ContextBudget.count_replayed_thoughts) counts each signed Gemini assistant turn at what replaying
    it costs (replayed_turn_tokens) instead of its chars. Every other message, and every message when it is off, counts
    exactly as before the switch existed."""
    total = 0
    for m in messages:
        replay = replayed_turn_tokens(m) if replayed_thoughts else None
        total += _view_tokens(_estimation_view(m)) if replay is None else replay
    return total


def mask_old_screenshots(messages: list[dict]) -> list[dict]:
    """Keep only the most recent MASK_KEEP_IMAGES screenshots live; degrade older carriers to a text
    stub. HARD cap (not gated on the token trigger) so the image payload is bounded per browser act —
    an unmaskable screenshot pile-up is what makes truncate_to_ceiling amputate the task start, which
    reads as a model that forgot its instructions. Masks by the _image_for marker AND a live image, so
    a misspelled marker cannot make this silently keep every image (the test asserts a bound)."""
    carriers = [i for i, m in enumerate(messages) if _is_image_carrier(m) and _has_live_image(m)]
    if len(carriers) <= MASK_KEEP_IMAGES:
        return messages
    stale = set(carriers[:-MASK_KEEP_IMAGES])
    out = list(messages)
    for i in stale:
        out[i] = {**out[i], 'content': [{'type': 'text', 'text': IMAGE_ELIDED_STUB}]}
    logging.info(f'context policy: elided {len(stale)} of {len(carriers)} screenshots (keep {MASK_KEEP_IMAGES})')
    return out


@dataclass(frozen=True)
class ContextBudget:
    """The context policy's three thresholds, in approx_tokens units, and how that estimate is taken."""
    mask_trigger: int = MASK_TRIGGER_TOKENS
    ceiling: int = MAX_CONTEXT_TOKENS
    target: int = TRUNCATE_TARGET_TOKENS
    # approx_tokens(..., replayed_thoughts=True) for every decision the policy makes: masking, the ceiling rail and the
    # overflow shrink (run.py --count-replayed-thoughts; off by default, see _THOUGHT_SIG). It rides on the budget so
    # every derived budget (at/scaled, shrink_for_overflow, the window guard) and a resumed run keep it.
    count_replayed_thoughts: bool = False
    # The provider's prompt window in its own tokens, for the window guard (AgentLoop._guard; 0 = no guard). Set with
    # the switch, for the Gemini protocol only (budget_for, run.py).
    provider_window: int = 0

    def scaled(self, ceiling: float) -> ContextBudget:
        """The same policy with its ceiling at `ceiling`; the other thresholds keep their ratio to it."""
        return self.at(min(ceiling, self.ceiling))

    def at(self, ceiling: float) -> ContextBudget:
        """The same policy with its ceiling at `ceiling`, larger or smaller; the other thresholds keep their ratio to it."""
        f = ceiling / self.ceiling
        return dataclasses.replace(self, mask_trigger=int(self.mask_trigger * f), ceiling=int(self.ceiling * f),
                                   target=int(self.target * f))

    def state(self) -> dict:
        """The checkpointed form. The switch and the window are written only when set, so a default run's checkpoint is
        unchanged."""
        st = dataclasses.asdict(self)
        for k in ('count_replayed_thoughts', 'provider_window'):
            if not st[k]:
                del st[k]
        return st

    @classmethod
    def from_state(cls, st: dict) -> ContextBudget:
        """state() read back. A checkpoint in an earlier format spells the switch `count_thought_signatures`."""
        st = dict(st)
        if 'count_thought_signatures' in st:
            st['count_replayed_thoughts'] = bool(st.pop('count_thought_signatures'))
        return cls(**st)


UNIFORM_BUDGET = ContextBudget()


def budget_for(context_length: Optional[int], max_output_tokens: Optional[int] = None,
               ceiling: Optional[int] = None, count_replayed_thoughts: bool = False, provider_window: int = 0) -> ContextBudget:
    """The policy's budget, unless the declared window cannot hold it: then that budget scaled to fit.

    `ceiling` is the policy's ceiling (run.py --context-ceiling: set per run by the caller;
    None = the uniform 235k): the same policy with its ceiling there, mask trigger and truncation target keeping
    their ratio to it. A model with no declared window, or one big enough, gets exactly that budget.

    `count_replayed_thoughts` (run.py --count-replayed-thoughts) makes the policy's estimate count each replayed Gemini
    turn at its reported tokens (ContextBudget.count_replayed_thoughts), and `provider_window` (with it only) turns on the
    window guard; the thresholds are the same either way.
    """
    base = UNIFORM_BUDGET.at(ceiling) if ceiling else UNIFORM_BUDGET
    if count_replayed_thoughts:
        base = dataclasses.replace(base, count_replayed_thoughts=True, provider_window=int(provider_window or 0))
    if not context_length:
        return base
    fits = (context_length - (max_output_tokens or 0)) / REAL_TOKENS_PER_ESTIMATED
    return base if fits >= base.ceiling else base.scaled(fits)


def is_context_overflow(e: BaseException) -> bool:
    """The provider refused the request as longer than the model's window (not any other 400)."""
    return isinstance(e, litellm.exceptions.ContextWindowExceededError) or bool(_OVERFLOW_TEXT.search(str(e)))


def shrink_for_overflow(budget: ContextBudget, sent: int, message: str) -> ContextBudget:
    """A budget whose ceiling fits a window the provider just said `sent` estimated tokens overflowed.

    Both providers seen so far report the real count and the limit ('350607 tokens > 200000 maximum',
    'The prompt is too long: 429111, model maximum context length: 262141'): the ratio of the two scales
    the estimate that was sent. Without them, shrink by OVERFLOW_SHRINK. Always strictly smaller.
    """
    # Only standalone decimal numbers count: a hex request id carries digit runs that are not token counts, and
    # read as (count, limit) they would shrink the ceiling below the system prompt + task.
    counts = sorted({int(n) for n in re.findall(r'(?<![0-9A-Za-z_])\d{5,}(?![0-9A-Za-z_])', message)})
    ratio = counts[0] / counts[-1] if len(counts) >= 2 else OVERFLOW_SHRINK
    if not 0.2 <= ratio < 1:   # not a (limit, count) pair -- e.g. a request id or timestamp in the text
        ratio = OVERFLOW_SHRINK
    ceiling = min(sent * ratio * OVERFLOW_HEADROOM, budget.ceiling * OVERFLOW_HEADROOM)
    return budget.scaled(max(ceiling, min(OVERFLOW_FLOOR_TOKENS, budget.ceiling)))


# The window guard (switch on, Gemini only). After each call the loop keeps an anchor: that request's
# billed prompt P (the first chunk's on a CONTINUATION fold: the folded row is a sum), its completion c, and where the
# reply sits in self.messages. Before the next send, U = P + c + REPLAYED_TURN_OVERHEAD_TOKENS + 1 token per char of every
# message added since (4 x their visible approx units) + GUARD_SLACK_TOKENS bounds the next billed prompt: masking and the
# rail only remove, and the reply is billed at most its completion (+8). When U passes GUARD_FIRE_FRACTION of the window
# the budget shrinks so the request lands near GUARD_TARGET_FRACTION of it, once per anchor; a provider overflow uses
# the same ratio instead of the blind OVERFLOW_SHRINK, since Gemini's refusal carries only its limit.
GUARD_FIRE_FRACTION = 0.85
# Gemini's prompt limit, as its overflow error states it ("input token count exceeds the maximum number of tokens allowed
# 1048576"), for every Gemini id, which do not all declare a context_length.
GEMINI_PROMPT_WINDOW = 1_048_576
GUARD_TARGET_FRACTION = 0.75
GUARD_SLACK_TOKENS = 512


def reply_anchor(turn: AssistantTurn, history: list[dict]) -> Optional[dict]:
    """The window guard's anchor for `turn`, about to be appended to `history`: its billed prompt (a fold's first chunk)
    and completion, and where the reply lands, so guard_bound counts the reply's own text too. None without a prompt count."""
    prompt = turn.prompt_tokens_first if turn.prompt_tokens_first is not None else (turn.usage or {}).get('prompt_tokens')
    if not prompt:
        return None
    return {'prompt': int(prompt), 'completion': int((turn.usage or {}).get('completion_tokens') or 0), 'at': len(history)}


def guard_bound(anchor: dict, messages: list[dict]) -> int:
    """U for the next request (see GUARD_FIRE_FRACTION): `anchor` as AgentLoop keeps it, `messages` the loop's history."""
    return (anchor['prompt'] + anchor['completion'] + REPLAYED_TURN_OVERHEAD_TOKENS + 4 * approx_tokens(messages[anchor['at']:])
            + GUARD_SLACK_TOKENS)


def shrink_to_window(budget: ContextBudget, sent: int, bound: int) -> ContextBudget:
    """A budget under which a request whose estimate is `sent` and whose billed prompt is bounded by `bound` lands near
    GUARD_TARGET_FRACTION of the provider window: the ceiling scaled by GUARD_TARGET_FRACTION x window / bound. Never
    larger, never below OVERFLOW_FLOOR_TOKENS."""
    ceiling = sent * GUARD_TARGET_FRACTION * budget.provider_window / bound
    return budget.scaled(max(ceiling, min(OVERFLOW_FLOOR_TOKENS, budget.ceiling)))


def mask_old_tool_results(messages: list[dict], trigger: int = MASK_TRIGGER_TOKENS,
                          replayed_thoughts: bool = False) -> list[dict]:
    """Copy-on-write tool-result masking for OpenAI-format histories."""
    if approx_tokens(messages, replayed_thoughts) <= trigger:
        return messages
    result_indices = [i for i, m in enumerate(messages) if m.get('role') == 'tool']
    masked_count = max(0, (len(result_indices) - MASK_KEEP_RECENT) // MASK_BATCH * MASK_BATCH)
    if not masked_count:
        return messages
    out = list(messages)
    n = 0
    for i in result_indices[:masked_count]:
        if out[i].get('content') != ELIDED_STUB:
            out[i] = {**out[i], 'content': ELIDED_STUB}
            n += 1
    if n:
        logging.info(f'context policy: masked {n} of {len(result_indices)} tool results (approx_tokens={approx_tokens(messages, replayed_thoughts)})')
    return out


CLEAR_TOOL_USES = 'clear_tool_uses_20250919'
CLEAR_THINKING = 'clear_thinking_20251015'


def fold_screenshots(messages: list[dict], masked_carriers: dict[str, dict]) -> list[dict]:
    """The wire copy with each screenshot carrier folded into the tool result it belongs to (its `_image_for` id).

    Server-side clearing works on tool results, so a screenshot that rides as its own user message could never be
    cleared there; inside its tool result it clears with it. Only the request is folded: self.messages and the
    checkpoint keep the carriers. A carrier whose tool result the rail cut away is sent as the client policy sends it
    (`masked_carriers`, keyed by `_image_for`), so it is still capped. Never mutates its input."""
    tool_at = {m['tool_call_id']: i for i, m in enumerate(messages) if m.get('role') == 'tool' and m.get('tool_call_id')}
    out, folded = list(messages), set()
    for i, m in enumerate(messages):
        if not _is_image_carrier(m):
            continue
        j = tool_at.get(m['_image_for'])
        if j is None:
            out[i] = masked_carriers.get(m['_image_for'], m)
            continue
        text = out[j].get('content')
        parts = ([{'type': 'text', 'text': text}] if text else []) if isinstance(text, str) else list(text or [])
        out[j] = {**out[j], 'content': parts + list(m.get('content') or [])}
        folded.add(i)
    return [m for i, m in enumerate(out) if i not in folded]


def _has_image(content) -> bool:
    return isinstance(content, list) and any(isinstance(p, dict) and p.get('type') == 'image_url' for p in content)


def _text_tokens(content) -> int:
    if isinstance(content, str):
        return len(content) // 4
    return sum(len(p.get('text') or '') // 4 for p in content or [] if isinstance(p, dict) and p.get('type') == 'text')


@dataclass(frozen=True)
class ServerEdit:
    """One request's server-side clear: the oldest `clear` of the tool results not in `exclude` are cleared."""
    clear: int
    keep: int
    exclude: tuple[str, ...]
    divergence: int     # approx tokens the server's set differs from the client policy's (both directions)
    over: int           # ... of which the server clears and the client policy would have kept

    def context_management(self) -> dict:
        edits: list[dict] = [{'type': CLEAR_THINKING, 'keep': 'all'}]
        if self.clear:
            edit = {'type': CLEAR_TOOL_USES, 'trigger': {'type': 'input_tokens', 'value': 1},
                    'keep': {'type': 'tool_uses', 'value': self.keep}}
            if self.exclude:
                edit['exclude_tools'] = list(self.exclude)
            edits.append(edit)
        return {'edits': edits}


def choose_server_edit(sent: list[dict], text_cleared: set[str], image_cleared: set[str]) -> ServerEdit:
    """The single clear_tool_uses edit (the API takes one per request) closest to what the client policy would send.

    `sent` is the folded wire copy; `text_cleared` / `image_cleared` are the tool_call ids whose output / screenshot the
    client policy (mask_old_tool_results / mask_old_screenshots) would replace with a stub. The server clears a tool
    result whole -- text and screenshot -- oldest first, among the tools not excluded. Every candidate (no exclusions,
    or every tool that returned no screenshot excluded; any count) is costed in approx tokens: what it clears that the
    client would have kept, plus what it keeps that the client would have cleared. The cheapest wins, the smaller clear
    on a tie. A history with no screenshots has an exact candidate (the policy masks the oldest tool results, which is
    a prefix) so its divergence is 0; with screenshots the two policies can need different prefixes and the best one is
    logged with its divergence."""
    results = [m for m in sent if m.get('role') == 'tool']
    if not results:
        return ServerEdit(0, 0, (), 0, 0)
    imaged = {m.get('name') for m in results if _has_image(m.get('content'))}
    candidates = [()] + ([tuple(sorted({m.get('name') for m in results} - imaged))] if imaged else [])
    best: Optional[ServerEdit] = None
    for exclude in candidates:
        eligible = [m for m in results if m.get('name') not in exclude]
        # over[i]: cost of the server clearing result i; under[i]: cost of it keeping result i
        over, under = [], []
        for m in eligible:
            tid, c = m.get('tool_call_id'), m.get('content')
            text, img = _text_tokens(c), IMAGE_TOKEN_COST if _has_image(c) else 0
            over.append((0 if tid in text_cleared else text) + (0 if tid in image_cleared else img))
            under.append((text if tid in text_cleared else 0) + (img if tid in image_cleared else 0))
        # excluded tools are never cleared server-side: whatever the client would clear there is kept
        fixed = sum((_text_tokens(m.get('content')) if m.get('tool_call_id') in text_cleared else 0)
                    + (IMAGE_TOKEN_COST if m.get('tool_call_id') in image_cleared and _has_image(m.get('content')) else 0)
                    for m in results if m.get('name') in exclude)
        o, u = 0, sum(under)
        for c in range(len(eligible) + 1):
            cost = o + u + fixed
            if best is None or cost < best.divergence:
                best = ServerEdit(c, len(eligible) - c, exclude if c else (), cost, o)
            if c < len(eligible):
                o += over[c]
                u -= under[c]
    return best


COMPACTION_ITEM = 'compaction'


# A compaction item the provider itself cannot read back (400 invalid_encrypted_content on replay). The item is dropped
# from the history and the request falls back to the previous item (or the whole history, which the provider then
# compacts again). Bounded per run.
MAX_BAD_COMPACTION_ITEMS = 3
_BAD_COMPACTION_RE = re.compile(r'item (cmp_[A-Za-z0-9_-]+) could not be verified|invalid_encrypted_content')


def bad_compaction_item(e: BaseException, messages: list[dict]) -> str | None:
    """The id of a replayed compaction item the provider rejected as unreadable (invalid_encrypted_content), when the
    error names one that `messages` carry; else None."""
    text = str(e)
    if not _BAD_COMPACTION_RE.search(text):
        return None
    named = {m.group(1) for m in re.finditer(r'(cmp_[A-Za-z0-9_-]+)', text)}
    for m in messages:
        for it in (m.get(RESPONSES_OUTPUT_KEY) or []) if m.get('role') == 'assistant' else []:
            if isinstance(it, dict) and it.get('type') == 'compaction' and (not named or it.get('id') in named):
                return it.get('id')
    return None


def drop_compaction_item(messages: list[dict], item_id: str) -> bool:
    """Remove the compaction item `item_id` from the assistant message that carries it (in place); True when found."""
    for m in messages:
        items = m.get(RESPONSES_OUTPUT_KEY) if m.get('role') == 'assistant' else None
        if items and any(isinstance(it, dict) and it.get('id') == item_id for it in items):
            m[RESPONSES_OUTPUT_KEY] = [it for it in items if not (isinstance(it, dict) and it.get('id') == item_id)]
            return True
    return False


def compaction_start(messages: list[dict]) -> int:
    """ModelConfig.server_compaction: the index of the newest assistant message that carries a Responses-API `compaction`
    output item, else 0. The item is the server's summary of everything before it (OpenAI: "the latest compaction item
    carries the necessary context to continue the conversation"), so the request starts at that message: the system
    prompt, then the turn with the item and everything after it, verbatim. Earlier messages stay in the history for the
    transcript and the checkpoint. Nothing before the item is edited, so the reasoning items after it keep their prefix."""
    for i in range(len(messages) - 1, 0, -1):
        m = messages[i]
        if m.get('role') == 'assistant' and any(isinstance(it, dict) and it.get('type') == COMPACTION_ITEM
                                                for it in m.get(RESPONSES_OUTPUT_KEY) or []):
            return i
    return 0


def _pinned_tickets(messages: list[dict], cut: int) -> list[dict]:
    """The turn-opening user messages inside the cut span. The rail keeps them in the head."""
    return [m for m in messages[2:2 + cut] if TICKET_KEY in m]


def ceiling_cut(messages: list[dict], cut: int = 0, budget: ContextBudget = UNIFORM_BUDGET, force: bool = False) -> int:
    """Final rail: how many of the oldest non-head messages to drop. Never drops the system message,
    the first user message, or the user message that opened any later turn (marked TICKET_KEY).

    The head used to be only messages[:2]. On a multi-turn task that is the system prompt and the turn-1
    ticket, so once a later turn's own history passed the target the rail dropped THAT turn's ticket,
    and the model worked the rest of the turn without the request it was answering. A turn's ticket is
    as underivable as the turn-1 brief, so it is pinned the same way. Messages the rail passes over
    still count toward `cut`; a pinned one simply moves into the head instead of being discarded.
    Tickets are a few hundred tokens and are only added at turn boundaries, so pinning them leaves the
    budget and the prompt-prefix stability below unchanged. A single-turn run has no marked messages
    and behaves exactly as before.

    `cut` is the previous request's cut and the rail only ever moves it FORWARD. The loop keeps it
    between calls: a stateless rail re-derived its cut from the whole history, so once the history
    passed MAX_CONTEXT_TOKENS it fired on EVERY call and the cut crept forward each time -- consecutive
    requests then shared only the two head messages and the prompt cache was lost for the rest of the
    run. Masking is index-preserving, so a cut into the masked list is a cut into self.messages.

    It fires AT MAX_CONTEXT_TOKENS but drops down to TRUNCATE_TARGET_TOKENS, not to just under the
    ceiling. Dropping the minimum makes the rail fire again on the very next turn, and every firing
    changes the prompt PREFIX, which discards the provider-side prompt cache for every remaining
    call. Masking is already cache-safe for exactly this reason: `masked_count` is quantised to
    MASK_BATCH, so the prefix is stable between mask events. This gives the ceiling rail the same
    property -- it fires rarely, in batches, and leaves a stable prefix in between.
    """
    head, rest = messages[:2] + _pinned_tickets(messages, cut), messages[2 + cut:]
    sigs = budget.count_replayed_thoughts
    if not force and approx_tokens(head + rest, sigs) <= budget.ceiling:
        return cut
    # `force` (the server-edit path re-sizing a cut it has already decided on, AgentLoop._request_messages): the caller
    # knows a cut is due; drop at least one turn, then on down to the target as always.
    first = force
    while rest and (first or approx_tokens(head + rest, sigs) > budget.target):
        first = False
        # drop a whole assistant+tool pair so tool_call ids stay consistent
        dropped = rest.pop(0)
        cut += 1
        if TICKET_KEY in dropped:
            head.append(dropped)
            continue
        while rest and rest[0].get('role') == 'tool' and dropped.get('role') == 'assistant':
            rest.pop(0)
            cut += 1
    logging.warning(f'context ceiling rail fired: dropped oldest turns (cut={cut})')
    return cut


TICKET_JOIN = '\n\n---\n\n'


def _join_user(msgs: list[dict]) -> dict:
    """One user message holding `msgs`' contents in order. Text-only contents join into one string;
    otherwise every content becomes a parts list and the parts are concatenated."""
    contents = [m.get('content') for m in msgs]
    if all(isinstance(c, str) for c in contents):
        return {'role': 'user', 'content': TICKET_JOIN.join(contents)}
    parts: list = []
    for c in contents:
        if parts:
            parts.append({'type': 'text', 'text': TICKET_JOIN})
        parts.extend([{'type': 'text', 'text': c}] if isinstance(c, str) else list(c or []))
    return {'role': 'user', 'content': parts}


def apply_cut(messages: list[dict], cut: int) -> list[dict]:
    """The request after the rail's cut: the head, any pinned tickets, then everything after the cut.

    On a multi-turn task the head user message, the pinned tickets and any user message the cut leaves
    at the front of the remainder (a later ticket, or a wind-down / wrap-up note) would sit back to
    back. Some OpenAI-compatible providers reject consecutive user messages, so they are sent as ONE
    user message, in order. A single-turn request is unchanged, including its own pre-existing case of
    a wind-down note left at the front of the remainder."""
    if not cut:
        return messages
    pinned, rest = _pinned_tickets(messages, cut), messages[2 + cut:]
    multi_turn = bool(pinned) or any(TICKET_KEY in m for m in rest)
    if not multi_turn or not (pinned or (rest and rest[0].get('role') == 'user')):
        return messages[:2] + rest
    lead = 0
    while lead < len(rest) and rest[lead].get('role') == 'user':
        lead += 1
    return messages[:1] + [_join_user([messages[1], *pinned, *rest[:lead]])] + rest[lead:]


def truncate_to_ceiling(messages: list[dict]) -> list[dict]:
    """One-shot form of the rail (no carried cut)."""
    return apply_cut(messages, ceiling_cut(messages))


@dataclass
class LoopStats:
    iterations: int = 0
    tool_calls: list[tuple[str, float]] = field(default_factory=list)   # (tool name, seconds)
    llm_calls: int = 0
    llm_latency: float = 0.0
    length_cuts: int = 0            # replies the provider cut at the output cap with no tool call (nudged or turn-ending)
    finish_reason: str = 'unknown'
    error: Optional[str] = None
    started_at: float = field(default_factory=time.time)
    ended_at: Optional[float] = None
    turn_wall_s: Optional[float] = None   # the current turn's clock under a turn_wall_limit_s (None: no limit)

    def tool_count(self, *names: str) -> int:
        return sum(1 for n, _ in self.tool_calls if n in names)

    @property
    def duration(self) -> float:
        return (self.ended_at or time.time()) - self.started_at


class AgentLoop:
    def __init__(self, model: LitellmModel, tools: list[Tool], system_prompt: str, iteration_limit: int,
                 wrap_up_at: Optional[int] = None, wrap_up_text: str = DEFAULT_WRAP_UP_TEXT,
                 transcript_cb: Optional[Callable[[dict], None]] = None, supports_images: bool = False,
                 bare_text_reprompts: int = 0, bare_text_nudge: Optional[str] = None, budget: ContextBudget = UNIFORM_BUDGET,
                 fresh_context_per_turn: bool = False, checkpoint_cb: Optional[Callable[[], None]] = None,
                 server_context_editing: bool = False, server_compaction: int = 0,
                 turn_wall_limit_s: Optional[float] = None, clock: Callable[[], float] = time.monotonic):
        self.model = model
        # Opt-in per-turn wall-time limit (None: no limit). The clock counts only the time the turn
        # is actually running -- each answered LLM attempt and each tool call -- so a suspend (provider outage, resume
        # gap) and the boundary driver between turns never count. Kept as elapsed seconds in state(), never a start time.
        self.turn_wall_limit_s = turn_wall_limit_s
        self.clock = clock
        self._turn_elapsed = 0.0
        self._wall_warned = False
        self._call_charge = 0.0
        # ModelConfig.server_compaction: no client-side edit at all; the request starts at the newest compaction item.
        # The value is the provider's compaction threshold (ModelConfig.compact_threshold_for the run's mask trigger), 0 = off.
        self.server_compaction = int(server_compaction or 0)
        self._compaction_at = 0     # index in self.messages of the newest compaction item's turn (derived, never checkpointed)
        self._bad_compaction_items = 0   # compaction items the provider rejected and the loop dropped (MAX_BAD_COMPACTION_ITEMS)
        # ModelConfig.server_context_editing. _context_management is derived per request (never checkpointed).
        self.server_context_editing = server_context_editing
        self._context_management: Optional[dict] = None
        self._last_server_edit: Optional[tuple] = None
        # Server mode after a rail cut: the kept turns' thinking blocks were signed against the prefix the cut removed, so
        # they are invalid. Letting the API drop them (block_binding drop_block) can make the model's next turns refuse,
        # so the wire copy strips the thinking of every assistant turn that existed at the cut (the documented no-beta
        # recovery), and later turns keep theirs. Index into the context at the cut.
        self._rail_strip = 0
        # Called with the loop in a resumable state (see state()): before every model call, and after the model's
        # turn is recorded but before its tool runs. run.py writes the checkpoint; a crash between two calls loses
        # at most the in-flight call, which a resume re-sends exactly like a provider retry.
        self.checkpoint_cb = checkpoint_cb or (lambda: None)
        self._pending_tool: Optional[dict] = None
        self.last_error: Optional[BaseException] = None
        self.fresh_context_per_turn = fresh_context_per_turn
        self._context_start = 1     # index in self.messages where the context sent to the model begins
        self.budget = budget
        self._overflow_retries = 0
        self.supports_images = supports_images
        self.tools = {t.name: t for t in tools}
        self.tool_schemas = [t.schema() for t in tools]
        self.system_prompt = system_prompt
        self.iteration_limit = iteration_limit
        self.wrap_up_at = wrap_up_at
        self.wrap_up_text = wrap_up_text
        self.bare_text_reprompts = bare_text_reprompts
        self.bare_text_nudge = bare_text_nudge or BARE_TEXT_NUDGE   # a suite whose finishing tool is not `stop` words its own
        self._bare_text_used = 0
        self._length_cut_used = 0
        self.transcript_cb = transcript_cb or (lambda ev: None)
        self.messages: list[dict] = []
        self.stats = LoopStats()
        self.terminated = False
        self.turns_sent = 0
        self._turn_start_iterations = 0
        self._unreachable_streak = 0
        self._rail_cut = 0
        # The window guard's anchor (guard_bound): the last reply's billed prompt and completion and its index in
        # self.messages, plus 'fired' once the guard shrank for it. Kept only when budget.provider_window is set.
        self._anchor: Optional[dict] = None

    def state(self) -> dict:
        """Everything _drive() reads, as JSON-native data. restore() on a fresh AgentLoop (same model, tools, prompt and
        limits) continues the conversation exactly where this left off."""
        # turn_wall_s is left out when no limit is set, so such a checkpoint matches one written without the feature.
        # restore() below takes either.
        stats = {k: v for k, v in dataclasses.asdict(self.stats).items() if not (k == 'turn_wall_s' and v is None)}
        st = {'messages': self.messages, 'stats': stats, 'terminated': self.terminated,
              'turns_sent': self.turns_sent, 'turn_start_iterations': self._turn_start_iterations,
              'bare_text_used': self._bare_text_used, 'length_cut_used': self._length_cut_used, 'context_start': self._context_start, 'rail_cut': self._rail_cut, 'rail_strip': self._rail_strip,
              'budget': self.budget.state(), 'overflow_retries': self._overflow_retries,
              'unreachable_streak': self._unreachable_streak, 'pending_tool': self._pending_tool,
              **({'turn_elapsed_s': self._turn_elapsed, 'wall_warned': self._wall_warned}
                 if self.turn_wall_limit_s is not None else {})}
        if self._anchor is not None:     # window guard only: a default run's checkpoint is unchanged
            st['context_anchor'] = self._anchor
        return st

    def restore(self, st: dict) -> None:
        self.messages = st['messages']
        stats = dict(st['stats'])
        stats['tool_calls'] = [tuple(t) for t in stats['tool_calls']]
        self.stats = LoopStats(**stats)
        self.terminated = st['terminated']
        self.turns_sent = st['turns_sent']
        self._turn_start_iterations = st['turn_start_iterations']
        self._bare_text_used = st['bare_text_used']
        self._length_cut_used = st.get('length_cut_used', 0)
        self._context_start = st['context_start']
        self._rail_cut = st['rail_cut']
        self._rail_strip = st.get('rail_strip', 0)
        self.budget = ContextBudget.from_state(st['budget'])
        self._anchor = st.get('context_anchor')
        self._overflow_retries = st['overflow_retries']
        self._unreachable_streak = st['unreachable_streak']
        self._turn_elapsed = st.get('turn_elapsed_s', 0.0)
        self._wall_warned = st.get('wall_warned', False)
        pending = st.get('pending_tool')
        if pending:
            # The harness died while this tool call ran: answer it (and any parallel extras) the way _drive would
            # have, with an honest interrupted-call error in place of the lost result.
            content = INTERRUPTED_TOOL_NOTE.format(name=pending['name'])
            if pending.get('extra'):
                content += PARALLEL_NOTE.format(n=len(pending['extra']), names=', '.join(e['name'] for e in pending['extra']))
            self.messages.append({'role': 'tool', 'tool_call_id': pending['id'], 'name': pending['name'], 'content': content})
            for e in pending.get('extra') or []:
                self.messages.append({'role': 'tool', 'tool_call_id': e['id'], 'name': e['name'], 'content': 'Not executed: parallel tool calls are not supported.'})
            self.stats.tool_calls.append((pending['name'], 0.0))
            self._emit('tool_result', iteration=self.stats.iterations, name=pending['name'], content=content, terminate=False, interrupted=True)
        self._pending_tool = None

    def resume(self) -> LoopStats:
        """Continue the current turn of a restored loop. A turn that had already ended is not driven again."""
        if self.stats.finish_reason != 'unknown':
            return self.stats
        self.stats.ended_at = None
        return self._drive()

    def _emit(self, kind: str, **data):
        self.transcript_cb({'kind': kind, 't': time.time(), **data})

    def _turn_iterations(self) -> int:
        """Iterations spent on the CURRENT turn. Single-turn runs: identical to stats.iterations."""
        return self.stats.iterations - self._turn_start_iterations

    def _context(self) -> list[dict]:
        """The conversation the model sees: everything, or (fresh_context_per_turn) the system prompt
        plus the current turn only. self.messages always keeps the whole run for the transcript."""
        if self._context_start <= 1:
            return self.messages
        return self.messages[:1] + self.messages[self._context_start:]

    def _kept(self) -> list[dict]:
        """The plain path's last request before strip_internal_keys (no side effects: the carried cut as it stands)."""
        context = self._context()
        masked = mask_old_screenshots(mask_old_tool_results(context, self.budget.mask_trigger, self.budget.count_replayed_thoughts))
        return apply_cut(masked, self._rail_cut)

    def _request_messages(self) -> list[dict]:
        context = self._context()
        if self.server_compaction:
            return self._server_compaction_request(context)
        if self.server_context_editing:
            # Measure what will be sent. After a rail cut the wire copy carries no thinking for the turns that existed at
            # the cut (_rail_strip); the history still does. Measuring the history kept the rail firing on thinking that
            # was no longer sent: each cut left the request at a quarter to a half of the one before it, against three
            # quarters or more on every other path, and it fired again while the real request was far under the ceiling.
            context = self._wire_view(context)
        masked = mask_old_screenshots(mask_old_tool_results(context, self.budget.mask_trigger, self.budget.count_replayed_thoughts))
        cut_before = self._rail_cut
        self._rail_cut = ceiling_cut(masked, self._rail_cut, self.budget)
        if not self.server_context_editing:
            kept = apply_cut(masked, self._rail_cut)
            if self._guard(kept):
                return self._request_messages()
            return strip_internal_keys(kept)
        if self._rail_cut > cut_before:
            # The cut invalidates the thinking of every turn it keeps, so the wire copy drops that too. Size the cut on
            # the request as it will go out, not on the one that still carried the thinking: sized on the latter it took
            # the history down to the target and the strip then took out as much again.
            self._rail_strip = len(context)
            context = self._wire_view(context)
            masked = mask_old_screenshots(mask_old_tool_results(context, self.budget.mask_trigger, self.budget.count_replayed_thoughts))
            self._rail_cut = ceiling_cut(masked, cut_before, self.budget, force=True)
            logging.info(f'context policy (server-side): the rail cut invalidates the kept turns\' thinking; stripping it from the '
                         f'{len(context)} messages that exist now (later turns keep theirs)')
        return self._server_edit_request(context, masked)

    def _guard(self, kept: list[dict]) -> bool:
        """The window guard (GUARD_FIRE_FRACTION): True when it shrank the budget for this anchor, and the request must be
        rebuilt. `kept` is the request about to go out, internal keys still on (its `_usage` feeds the estimate)."""
        a, window = self._anchor, self.budget.provider_window
        if not window or a is None or a.get('fired'):
            return False
        bound = guard_bound(a, self.messages)
        if bound <= GUARD_FIRE_FRACTION * window:
            return False
        a['fired'] = True
        sent = approx_tokens(kept, self.budget.count_replayed_thoughts)
        before = self.budget.ceiling
        self.budget = shrink_to_window(self.budget, sent, bound)
        logging.warning(f'context guard: the next prompt is bounded by {bound} provider tokens, over {GUARD_FIRE_FRACTION:.0%} '
                        f'of the {window} window (anchor prompt {a["prompt"]}); ceiling {before} -> {self.budget.ceiling}')
        self._emit('context_guard', bound=bound, window=window, anchor_prompt=a['prompt'], sent=sent,
                   ceiling_before=before, ceiling=self.budget.ceiling)
        return self.budget.ceiling < before

    def _record_reply(self, turn: AssistantTurn) -> None:
        """Append the model's reply to self.messages, with what the replayed-thoughts estimate and the guard need."""
        if self.budget.count_replayed_thoughts and turn.replay_usage:
            turn.raw_message[USAGE_KEY] = dict(turn.replay_usage)     # stripped from the wire (strip_internal_keys)
        if self.budget.provider_window:
            self._anchor = reply_anchor(turn, self.messages) or self._anchor
        self.messages.append(turn.raw_message)

    def _server_compaction_request(self, context: list[dict]) -> list[dict]:
        """ModelConfig.server_compaction: the history unedited, from the newest compaction item on (compaction_start).

        The provider trims the context, so the client policy's masking and screenshot elision are off: either would edit
        the prefix of every reasoning item after it, which the API answers by dropping that reasoning. The ceiling rail
        stays as the last resort for a history the provider did not compact: a cut edits the prefix too, so it is logged
        as the warning it already is, and it is computed fresh on the sent list (the carried cut indexes the masked copy)."""
        start = compaction_start(context)
        if start and start != self._compaction_at:
            self._compaction_at = start
            logging.info(f'context policy (server compaction): request starts at message {start} of {len(context)} '
                         f'(the newest compaction item); {start - 1} earlier messages are carried by the item')
            self._emit('server_compaction', start=start, history=len(context))
        sent = context[:1] + context[start:] if start else context
        # The rail measures the VISIBLE history. A Responses-API turn replays the provider's own output items
        # (RESPONSES_OUTPUT_KEY), including encrypted reasoning blobs the provider does not count as input;
        # counted, they would fire the rail long before the provider's compaction point.
        visible = [{k: v for k, v in m.items() if k != RESPONSES_OUTPUT_KEY} for m in sent]
        # ... and it sits ABOVE the provider's compaction point, or it pre-empts the compaction it is the fallback for.
        # Twice the threshold leaves the provider its compaction and still bounds a history it never compacts.
        rail = self.budget.at(max(self.budget.ceiling, 2 * self.server_compaction))
        return strip_internal_keys(apply_cut(sent, ceiling_cut(visible, 0, rail)))

    def _wire_view(self, context: list[dict]) -> list[dict]:
        """`context` as the server-edit path sends it: the assistant turns that existed at the last rail cut without
        their thinking (_rail_strip), everything else the same objects. Idempotent; the history itself is untouched.

        litellm's replayed message carries the thinking a second time inside `provider_specific_fields`. The Anthropic
        request is built from the top-level `thinking_blocks` alone, so that copy never reaches the wire, but the size
        estimate de-duplicates it only while the top-level key is there (_estimation_view): left in place, a stripped
        turn measured exactly as an unstripped one. The copy is removed with the original so the view is what is sent."""
        if not self._rail_strip:
            return context
        out = []
        for i, m in enumerate(context):
            psf = m.get('provider_specific_fields')
            dup = isinstance(psf, dict) and any(k in psf for k in REASONING_REPLAY_KEYS)
            if i < self._rail_strip and m.get('role') == 'assistant' and (dup or any(k in m for k in REASONING_REPLAY_KEYS)):
                m = {k: v for k, v in m.items() if k not in REASONING_REPLAY_KEYS}
                if dup:
                    rest = {k: v for k, v in psf.items() if k not in REASONING_REPLAY_KEYS}
                    m = {**m, 'provider_specific_fields': rest} if rest else {k: v for k, v in m.items() if k != 'provider_specific_fields'}
            out.append(m)
        return out

    def _server_edit_request(self, context: list[dict], masked: list[dict]) -> list[dict]:
        """ModelConfig.server_context_editing: the request with nothing before the rail's cut edited client-side.

        Every decision is the uniform policy's, made on the client-masked copy exactly as for any other model: the rail
        fires at the same size and cuts the same messages. What would be masked is sent intact and the API is asked to
        clear it (choose_server_edit), so the thinking blocks that history carries stay valid. Masking is
        index-preserving, so `masked[i]` is the client's view of `context[i]`."""
        text_cleared = {m.get('tool_call_id') for m, o in zip(masked, context)
                        if m.get('role') == 'tool' and m is not o and m.get('content') == ELIDED_STUB}
        masked_carriers = {o['_image_for']: m for m, o in zip(masked, context) if _is_image_carrier(o)}
        image_cleared = {k for k, m in masked_carriers.items() if not _has_live_image(m)}
        context = self._wire_view(context)
        sent = strip_internal_keys(fold_screenshots(apply_cut(context, self._rail_cut), masked_carriers))
        edit = choose_server_edit(sent, text_cleared, image_cleared)
        self._context_management = edit.context_management()
        sig = (edit.clear, edit.keep, edit.exclude, edit.divergence)
        if sig != self._last_server_edit:
            self._last_server_edit = sig
            logging.info(f'context policy (server-side): clear {edit.clear} tool results, keep {edit.keep}'
                         f'{f", excluding {list(edit.exclude)}" if edit.exclude else ""}; client policy masks {len(text_cleared)} '
                         f'outputs + {len(image_cleared)} screenshots; divergence ~{edit.divergence} tokens ({edit.over} over-cleared)')
            self._emit('server_context_edit', clear=edit.clear, keep=edit.keep, exclude=list(edit.exclude), divergence=edit.divergence,
                       over_cleared=edit.over, client_masked_outputs=len(text_cleared), client_masked_screenshots=len(image_cleared))
        return sent

    def run(self, user_message: str) -> LoopStats:
        self._rail_cut = 0
        self._rail_strip = 0
        self._context_start = 1
        self._anchor = None
        self.messages = [{'role': 'system', 'content': self.system_prompt}, {'role': 'user', 'content': user_message}]
        self._emit('system', content=self.system_prompt)
        self._emit('user', content=user_message)
        self.turns_sent = 1
        self._turn_start_iterations = 0
        self._bare_text_used = 0
        self._length_cut_used = 0
        self._start_turn_clock()
        return self._drive()

    def continue_with(self, user_message: str) -> LoopStats:
        """Send a follow-up turn on the SAME conversation and keep going.

        A multi-turn task (coding's seven chains) is one conversation with several user
        messages, each sent once the previous turn has terminated. History and sandbox carry over --
        that continuity is the thing being measured -- but the iteration budget is per turn, as in
        the product, so a long first turn cannot starve the rest of the chain.

        A turn that ended in a harness error is not continued: the follow-ups would be answered from
        a broken state and the run would look like a model failure.
        """
        if self.stats.finish_reason == 'error':
            return self.stats
        self.terminated = False
        self.turns_sent += 1
        self._turn_start_iterations = self.stats.iterations
        self._bare_text_used = 0
        self._length_cut_used = 0
        self._start_turn_clock()
        # The row records how the LAST turn ended; leaving the previous turn's terminal reason in
        # place would also suppress this turn's wind-down, which is gated on 'unknown'.
        self.stats.finish_reason = 'unknown'
        if self.fresh_context_per_turn:
            # Opt-in, off by default: this turn is a NEW conversation (system prompt + this ticket).
            # Only the sandbox carries over, so anything the model wants to keep it must write down.
            self._context_start = len(self.messages)
            self._rail_cut = 0
            self._rail_strip = 0
        self.messages.append({'role': 'user', 'content': user_message, TICKET_KEY: self.turns_sent})
        self._emit('user', content=user_message, turn=self.turns_sent)
        return self._drive()

    def _start_turn_clock(self) -> None:
        self._turn_elapsed = 0.0
        self._wall_warned = False
        self.stats.turn_wall_s = 0.0 if self.turn_wall_limit_s is not None else None

    def _charge(self, seconds: float) -> None:
        if self.turn_wall_limit_s is not None:
            self._turn_elapsed += max(0.0, seconds)
            self.stats.turn_wall_s = round(self._turn_elapsed, 3)

    def _wall_spent(self) -> bool:
        return self.turn_wall_limit_s is not None and self._turn_elapsed >= self.turn_wall_limit_s

    def _timed_chat(self, request_messages: list[dict], **kw) -> AssistantTurn:
        """_chat, charged to the turn's clock: every request of the call that the provider answered -- each answered
        attempt inside model.chat (turn.attempts_s: an empty reply re-sent, a content-filter fallback's first attempt) and
        each request _chat re-sends after a context overflow -- but not the backoff sleeps between provider retries
        (_model_seconds). A call that fails is charged nothing (it ends the turn as an error or a suspend), and the
        checkpoint a resume continues from was saved before it."""
        self._call_charge = 0.0
        turn = self._chat(request_messages, **kw)
        self._charge(self._call_charge)
        return turn

    def _model_seconds(self, t0: float, turn: Optional[AssistantTurn] = None) -> None:
        """Add one model.chat request to the call's charge (only under a turn_wall_limit_s). Answered: its answered
        attempts (attempts_s, else the answering attempt's latency, else the wall time), never more than the wall time.
        Refused (a context overflow _chat re-sends): the wall time."""
        if self.turn_wall_limit_s is None:
            return
        dt = self.clock() - t0
        answered = (turn.attempts_s or turn.latency) if turn is not None else 0.0
        self._call_charge += min(dt, answered) if answered else dt

    def _wall_warning(self) -> str:
        """The one-time note for this turn's tool result, once little enough of the limit remains; else ''."""
        if self.turn_wall_limit_s is None or self._wall_warned:
            return ''
        remaining = self.turn_wall_limit_s - self._turn_elapsed
        if not 0 < remaining <= min(WALL_WARNING_S, WALL_WARNING_FRACTION * self.turn_wall_limit_s):
            return ''
        self._wall_warned = True
        minutes = -(-remaining // 60)
        return WALL_WARNING_NOTE.format(remaining=f'{minutes:.0f} minute{"" if minutes == 1 else "s"}' if remaining >= 60
                                        else f'{remaining:.0f} seconds')

    def _drive(self) -> LoopStats:
        try:
            while self._turn_iterations() < self.iteration_limit and not self.terminated:
                if self._wall_spent():
                    break   # no new LLM call once the turn's clock is spent
                self.checkpoint_cb()
                self.stats.iterations += 1
                request_messages = self._request_messages()
                if self.wrap_up_at and self._turn_iterations() == self.wrap_up_at:
                    request_messages = request_messages + [{'role': 'user', 'content': self.wrap_up_text}]
                    self.messages.append({'role': 'user', 'content': self.wrap_up_text})
                turn = self._timed_chat(request_messages)
                self.stats.llm_calls += 1
                self.stats.llm_latency += turn.latency
                self._record_reply(turn)
                self._emit('assistant', iteration=self.stats.iterations, content=turn.content, reasoning=turn.reasoning,
                           tool_calls=[{'id': tc.id, 'name': tc.name, 'arguments': tc.arguments} for tc in turn.tool_calls],
                           usage=turn.usage, finish_reason=turn.finish_reason, latency=turn.latency)
                if not turn.tool_calls:
                    if turn.finish_reason == 'length':
                        self.stats.length_cuts += 1
                        if self._length_cut_used < LENGTH_CUT_REPROMPTS and self._turn_iterations() < self.iteration_limit:
                            self._length_cut_used += 1
                            self.messages.pop()          # the cut reply: unsigned thinking, no decision; the transcript keeps it
                            self.messages.append({'role': 'user', 'content': LENGTH_CUT_NUDGE})
                            self._emit('user', content=LENGTH_CUT_NUDGE, length_cut_nudge=self._length_cut_used)
                            continue
                    if self._bare_text_used < self.bare_text_reprompts and self._turn_iterations() < self.iteration_limit:
                        # Work-until-done suites hand the model an explicit `stop` tool, so a bare-text turn is
                        # usually a PLANNING PREAMBLE ('I'll trace the force law, then...'), not a completion
                        # signal -- some reasoning models narrate a plan and stop. Nudge (bounded, reset on any
                        # tool call) to call `stop` if done, else act.
                        self._bare_text_used += 1
                        if not turn.content.strip():
                            # A thinking-only or empty reply carries nothing worth replaying, and some APIs
                            # reject an assistant message with neither content nor tool_calls. Nudge without
                            # it in the history; the transcript above keeps the turn.
                            self.messages.pop()
                        self.messages.append({'role': 'user', 'content': self.bare_text_nudge})
                        self._emit('user', content=self.bare_text_nudge, bare_text_nudge=self._bare_text_used)
                        continue
                    # A text-only assistant turn ends the run (no final-confirmation nudge).
                    self.stats.finish_reason = 'assistant_text' if turn.content.strip() else 'empty_response'
                    break
                # One tool call per turn is the contract; extra calls are answered with an error so
                # the tool_call ids stay balanced in the history.
                first, extra = turn.tool_calls[0], turn.tool_calls[1:]
                self._pending_tool = {'id': first.id, 'name': first.name, 'extra': [{'id': tc.id, 'name': tc.name} for tc in extra]}
                self.checkpoint_cb()
                t0 = self.clock()
                result = self._run_tool(first)   # an in-flight call always finishes (bounded by its own timeout)
                self._charge(self.clock() - t0)
                self._pending_tool = None
                self._bare_text_used = 0
                self._length_cut_used = 0
                content = result.content
                if extra:
                    content += PARALLEL_NOTE.format(n=len(extra), names=', '.join(tc.name for tc in extra))
                if not result.terminate:
                    content += self._wall_warning()
                self.messages.append({'role': 'tool', 'tool_call_id': first.id, 'name': first.name, 'content': content})
                for tc in extra:
                    # keep tool_call ids balanced for providers that require a result per call. Before the screenshot:
                    # every call's result must follow the assistant message with no user message in between, or some
                    # providers answer 400 (a provider may ignore parallel_tool_calls=false, so a turn can carry
                    # two calls).
                    self.messages.append({'role': 'tool', 'tool_call_id': tc.id, 'name': tc.name, 'content': 'Not executed: parallel tool calls are not supported.'})
                if result.image_b64 and self.supports_images:
                    # Rides as a trailing user message (OpenAI rejects image_url in a tool role;
                    # litellm translates a user image_url to the right block for Anthropic/Gemini).
                    # AFTER the tool results of this turn, marked so masking can find and cap it.
                    self.messages.append({'role': 'user', '_image_for': first.id, 'content': [
                        {'type': 'text', 'text': 'Screenshot after the action above:'},
                        {'type': 'image_url', 'image_url': {'url': f'data:image/png;base64,{result.image_b64}'}}]})
                self._emit('tool_result', iteration=self.stats.iterations, name=first.name, content=content[:20000], terminate=result.terminate)
                if result.terminate:
                    self.terminated = True
                    self.stats.finish_reason = f'tool:{first.name}'
            if not self.terminated and self.stats.finish_reason == 'unknown' and self._wall_spent():
                # The turn's clock ran out: it ends as the iteration limit ends it, but without the wind-down call (no
                # LLM call starts after the limit). Whatever the model filed is what the boundary sees.
                self.stats.finish_reason = 'wall_limit'
                self._emit('wall_limit', iteration=self.stats.iterations, elapsed_s=round(self._turn_elapsed, 3),
                           limit_s=self.turn_wall_limit_s)
            elif not self.terminated and self._turn_iterations() >= self.iteration_limit and self.stats.finish_reason == 'unknown':
                # Wind-down: one final completion with tool calls disabled.
                request_messages = self._request_messages()
                request_messages = request_messages + [{'role': 'user', 'content': WIND_DOWN_REMINDER.strip()}]
                self.messages.append({'role': 'user', 'content': WIND_DOWN_REMINDER.strip()})
                turn = self._timed_chat(request_messages, tool_choice='none')
                self.stats.llm_calls += 1
                self._record_reply(turn)
                self._emit('assistant', iteration=self.stats.iterations, content=turn.content, reasoning=turn.reasoning, tool_calls=[], usage=turn.usage,
                           finish_reason=turn.finish_reason, latency=turn.latency, wind_down=True)
                self.stats.finish_reason = 'iteration_limit'
        except EnvironmentFault as e:
            # Distinct from 'error' on purpose: the run tells us nothing about the model, so it
            # must not be graded and must not be read as a score of zero.
            self.last_error = e
            self._pending_tool = None
            logging.error(f'environment fault: {e}')
            self.stats.error = str(e)
            self.stats.finish_reason = 'env_fault'
        except Exception as e:  # noqa: BLE001
            logging.exception('loop failed')
            self.last_error = e
            self._pending_tool = None
            self.stats.error = f'{type(e).__name__}: {e}'
            self.stats.finish_reason = 'error'
        self.stats.ended_at = time.time()
        if self.stats.finish_reason not in ('error', 'env_fault'):
            # The ended turn, so a crash in a turn boundary or in grading does not re-drive it. A failed turn keeps
            # the checkpoint from before its failing call: that is the state a resume continues from.
            self.checkpoint_cb()
        return self.stats

    def _chat(self, request_messages: list[dict], tool_choice: str = 'auto') -> AssistantTurn:
        """model.chat, re-sent within a smaller budget when the provider says the request overflowed its window.

        A wrap-up or wind-down message is appended to self.messages as well as to the request, so
        self._request_messages() rebuilds the same request under the smaller budget.
        """
        while True:
            t0 = self.clock() if self.turn_wall_limit_s is not None else 0.0
            try:
                if self.server_context_editing:
                    turn = self.model.chat(join_adjacent_users(request_messages), self.tool_schemas, tool_choice=tool_choice,
                                           context_management=self._context_management)
                else:
                    turn = self.model.chat(join_adjacent_users(request_messages), self.tool_schemas, tool_choice=tool_choice)
                self._model_seconds(t0, turn)
                return turn
            except Exception as e:  # re-raised unless it is a context overflow the budget can still shrink for
                if self.server_compaction and self._bad_compaction_items < MAX_BAD_COMPACTION_ITEMS \
                        and (bad := bad_compaction_item(e, self.messages)):
                    # the provider cannot read its own compaction item back: drop it and replay from the previous one
                    self._bad_compaction_items += 1
                    drop_compaction_item(self.messages, bad)
                    self._compaction_at = 0
                    logging.warning(f'context policy (server compaction): the provider rejected its compaction item {bad} '
                                    f'({str(e)[:200]}); dropped it, replaying from the previous item or the whole history '
                                    f'({self._bad_compaction_items}/{MAX_BAD_COMPACTION_ITEMS})')
                    self._emit('bad_compaction_item', item=bad, error=str(e)[:500])
                    self._model_seconds(t0)
                    request_messages = self._request_messages()
                    continue
                if not is_context_overflow(e) or self._overflow_retries >= MAX_OVERFLOW_RETRIES:
                    raise
                self._overflow_retries += 1
                # With the switch on, the request as the policy estimated it: request_messages lost its `_usage` on the
                # way out. The switch is Gemini-only, so the plain path built it (no server editing or compaction).
                sent = approx_tokens(self._kept() if self.budget.count_replayed_thoughts else request_messages,
                                     self.budget.count_replayed_thoughts)
                if self.budget.provider_window and self._anchor is not None:
                    # Gemini's refusal carries its limit only; the guard's bound says how far over it the request was.
                    bound = max(guard_bound(self._anchor, self.messages), self.budget.provider_window + 1)
                    self._anchor['fired'] = True
                    self.budget = shrink_to_window(self.budget, sent, bound)
                else:
                    self.budget = shrink_for_overflow(self.budget, sent, str(e))
                logging.warning(f'context overflow at ~{sent} estimated tokens; budget ceiling now {self.budget.ceiling} '
                                f'(retry {self._overflow_retries}/{MAX_OVERFLOW_RETRIES})')
                self._emit('context_overflow', sent=sent, ceiling=self.budget.ceiling, error=str(e)[:500])
                self._model_seconds(t0)
                request_messages = self._request_messages()

    def _run_tool(self, tc: ToolCall) -> ToolResult:
        tool = self.tools.get(tc.name)
        if tool is None:
            return ToolResult(content=f'Error: unknown tool {tc.name!r}. Available tools: {", ".join(self.tools)}')
        if '__malformed_json__' in tc.arguments:
            return ToolResult(content=f'Error: tool arguments were not valid JSON: {tc.arguments["__malformed_json__"][:500]}')
        t0 = time.time()
        try:
            args = tool.coerce_params(tc.arguments)
            err = tool.validate(args)
            if err:
                result = ToolResult(content=f'Error: {err}')
            else:
                result = tool.run(args)
            self._unreachable_streak = 0
        except ToolEnvironmentFault as e:
            self.stats.tool_calls.append((tc.name, time.time() - t0))
            raise EnvironmentFault(f'tool {tc.name}: {e}') from e
        except Exception as e:  # noqa: BLE001
            logging.exception(f'tool {tc.name} raised')
            self._unreachable_streak = self._unreachable_streak + 1 if is_unreachable(e) else 0
            if self._unreachable_streak >= ENV_FAULT_LIMIT:
                self.stats.tool_calls.append((tc.name, time.time() - t0))
                raise EnvironmentFault(f'sandbox unreachable on {self._unreachable_streak} consecutive tool calls: {type(e).__name__}: {e}') from e
            result = ToolResult(content=f'Error running tool {tc.name}: {type(e).__name__}: {e}')
        self.stats.tool_calls.append((tc.name, time.time() - t0))
        return result
