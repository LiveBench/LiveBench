"""One LLM entry point for the benchmark loop, on litellm.

Message history is kept in OpenAI chat format (system / user / assistant(+tool_calls) / tool).
The model is pinned: no endpoint rotation, no model switching, no fallbacks. A provider error is
retried a bounded number of times and then raised, so a harness fault never silently becomes a
different model's score.
"""
from __future__ import annotations

import contextlib
import json
import logging
import queue
import random
import threading
import time
from dataclasses import dataclass, field

import httpx
import litellm
from litellm.llms.custom_httpx.http_handler import HTTPHandler
from litellm.completion_extras.litellm_responses_transformation.transformation import LiteLLMResponsesTransformationHandler as _ResponsesBridge
from litellm.main import responses_api_bridge_check
from litellm.responses.litellm_completion_transformation.transformation import LiteLLMCompletionResponsesConfig as _ResponsesConfig

from livebench.harness.config import ModelConfig
from livebench.harness import litellm_pin
from livebench.harness.llm import bedrock_auth

litellm.drop_params = True
litellm.suppress_debug_info = True

RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


def _provider_status(e: Exception) -> int | None:
    """The HTTP status of a failed litellm call, corrected where litellm mislabels a Gemini rate limit.

    litellm's Vertex/Gemini exception mapper tests `"403" in error_str`, and Google's quota 429 says "Please retry in
    16.304038811s": whenever those digits contain 403 the rate limit arrives as a BadRequestError with status 403, which
    is not retryable. The body still says RESOURCE_EXHAUSTED with code 429, so that is what decides."""
    status = getattr(e, 'status_code', None)
    text = str(e)
    if status != 429 and '"status": "RESOURCE_EXHAUSTED"' in text and '"code": 429' in text:
        return 429
    return status

# How long `chat()` may spend in total before it stops retrying. This bounds a provider that accepts
# the request and never answers: at REQUEST_TIMEOUT_S per attempt, five retried timeouts would stall a
# run for hours. It is a budget on the WHOLE call rather than a shorter per-attempt deadline, because a
# single legitimate completion can run very long; only the second and later attempts are cut.
CHAT_RETRY_BUDGET_S = 3600
# A reply with no text, no tool call and zero completion tokens is re-sent this many times before
# it is handed to the loop (which ends the run as `empty_response`). Bounded so a provider that
# always answers nothing still fails fast.
EMPTY_REPLY_RETRIES = 2

# The per-attempt HTTP deadline, passed on EVERY call: litellm ignores `litellm.request_timeout` unless it
# was explicitly configured and falls back to 600s, which cuts long max-effort completions that are still
# generating. A deadline below a real call is strictly slower (the attempt is regenerated), so this sits
# just above the longest calls. A config whose provider runs longer sets `timeout` in `extra_kwargs`.
REQUEST_TIMEOUT_S = 1500

# A streamed call whose provider stops sending for this long is a hung connection, not a slow turn (the
# per-attempt deadline does not bound a silent stream). Streaming providers send reasoning deltas as they
# are produced, so a long thinking turn still delivers chunks inside this window. The cut raises a
# retryable Timeout. A config whose provider buffers whole turns sets `stream_idle_timeout` in `extra_kwargs`.
STREAM_IDLE_S = 900

# The Responses API takes an OpenAI-style effort enum. 'max' is a harness-level tier that litellm's
# responses transform drops silently, so a config labelled 'max' would run at the default.
RESPONSES_API_EFFORTS = ('minimal', 'low', 'medium', 'high', 'xhigh')

# A Responses-API turn is replayed as the provider's own output items, verbatim, not as litellm's
# reconstruction of them. litellm's rebuild is lossy: it drops item ids, status and a message item's
# `phase`. Reasoning models on this API write a preamble before each tool call with phase='commentary';
# rebuilt without `phase`, every past preamble reads as a final answer and the model starts ending turns
# on a preamble.
#
# `_parse` stores the items on the replay message under this key; the patched converter emits them as-is.
# A function_call's `call_id` is normalised exactly as litellm derives the chat tool_call id from it, so
# the tool result litellm emits (`function_call_output`, keyed on that id) still pairs with the call.
RESPONSES_OUTPUT_KEY = 'responses_output'


def _dump_output_item(item) -> dict:
    return item.model_dump(exclude_none=True) if hasattr(item, 'model_dump') else dict(item)


_bridge_transform_response = _ResponsesBridge.transform_response
_bridge_convert_messages = _ResponsesBridge.convert_chat_completion_messages_to_responses_api


def _transform_response_keeping_output(self, model, raw_response, model_response, *args, **kwargs):
    out = _bridge_transform_response(self, model, raw_response, model_response, *args, **kwargs)
    hidden = out._hidden_params or {}
    hidden[RESPONSES_OUTPUT_KEY] = [_dump_output_item(i) for i in (raw_response.output or [])]
    out._hidden_params = hidden
    return out


def _convert_messages_replaying_output(self, messages):
    items, instructions = [], None
    for msg in messages:
        raw = msg.get(RESPONSES_OUTPUT_KEY) if msg.get('role') == 'assistant' else None
        if raw:
            for item in raw:
                item = dict(item)
                if item.get('type') == 'function_call':
                    item['call_id'] = _ResponsesConfig._tool_call_id_from_responses_item(item.get('id'), item.get('call_id'))
                items.append(item)
            continue
        part, instr = _bridge_convert_messages(self, [msg])
        items.extend(part)
        if instr:   # the bridge joins several system prompts with a space; keep that
            instructions = f'{instructions} {instr}' if instructions else instr
    return items, instructions


_ResponsesBridge.transform_response = _transform_response_keeping_output
_ResponsesBridge.convert_chat_completion_messages_to_responses_api = _convert_messages_replaying_output

# Anthropic caches nothing unless the request marks breakpoints; OpenAI, DeepSeek and Gemini cache a
# repeated prefix on their own. Without these every Anthropic call re-bills the whole history as
# fresh input.
#
# Two breakpoints. The system message covers tools + system (Anthropic's prefix order is tools ->
# system -> messages). The LAST message covers the whole history, so the next turn reads it back and
# pays fresh input only for the new assistant turn and tool result.
#
# The default 5-minute TTL, not '1h': consecutive calls are rarely more than 300s apart, while a 1h
# write bills every turn's delta at 2x base instead of 1.25x.
#
# litellm's AnthropicCacheControlHook applies these to a deep copy, so the stored history is never
# modified (tests/test_anthropic_prompt_caching.py pins both the placement and the non-mutation).
ANTHROPIC_CACHE_CONTROL = {'type': 'ephemeral'}
ANTHROPIC_CACHE_POINTS = [
    {'location': 'message', 'role': 'system', 'control': ANTHROPIC_CACHE_CONTROL},
    {'location': 'message', 'index': -1, 'control': ANTHROPIC_CACHE_CONTROL},
]

# Gemini returns a long generation in capped chunks: with maxOutputTokens above the per-response cap
# (32768), each chunk ends with finishReason=CONTINUATION plus a continuationToken, and resending the
# same request with that token resumes the generation. litellm knows no CONTINUATION key and drops the
# token, so the first chunk (often only thought tokens) would parse as an empty 'stop' turn.
GEMINI_MAX_CHUNKS = 40
# Gemini thinking levels litellm 1.105 cannot map from reasoning_effort; sent natively by _base_kwargs.
GEMINI_NATIVE_ONLY_LEVELS = ('xhigh',)
GEMINI_CHUNK_ATTEMPTS = 3
GEMINI_USAGE_KEYS = ('promptTokenCount', 'candidatesTokenCount', 'thoughtsTokenCount', 'cachedContentTokenCount', 'totalTokenCount')


class GeminiContinuationClient(HTTPHandler):
    """litellm's sync HTTP client for Gemini, following finishReason=CONTINUATION.

    litellm's Gemini handler sends `generateContent` through `client.post(...)` and parses the reply
    with its own transform. Wrapping the transport changes nothing else. Request building, tool
    calls, thought signatures and replay all stay litellm's. The chunks are folded into ONE
    generateContent response:
    - every chunk's non-empty parts, in order;
    - the last chunk's candidate fields (finishReason etc.);
    - usage summed. Each continuation re-reads the prompt plus everything generated so far, and is
      billed for it.

    A reply without CONTINUATION passes through untouched. So does a non-generateContent call. A
    model that never returns CONTINUATION behaves exactly as before.

    `last_fold` describes the last generateContent call: None when it was not folded, else
    {'chunks', 'prompt_tokens_first'}. The folded promptTokenCount is a sum over chunks; the first
    chunk's is what the request itself was billed (loop.py's window guard anchors on it).
    """
    last_fold: dict | None = None

    def post(self, url, *args, **kwargs):
        resp = super().post(url, *args, **kwargs)
        body = kwargs.get('json')
        if kwargs.get('stream') or not isinstance(body, dict) or ':generateContent' not in url:
            return resp
        self.last_fold = None
        data = resp.json()
        cand = (data.get('candidates') or [{}])[0]
        if cand.get('finishReason') != 'CONTINUATION':
            return resp
        first_prompt = (data.get('usageMetadata') or {}).get('promptTokenCount')
        parts, usage, chunks = [], {}, 0
        while True:
            chunks += 1
            parts += [p for p in (cand.get('content') or {}).get('parts') or [] if self._carries_something(p)]
            for k in GEMINI_USAGE_KEYS:
                usage[k] = usage.get(k, 0) + ((data.get('usageMetadata') or {}).get(k) or 0)
            if cand.get('finishReason') != 'CONTINUATION':
                break
            if chunks >= GEMINI_MAX_CHUNKS:
                raise litellm.exceptions.APIError(status_code=500, message=f'Gemini still continuing after {chunks} chunks', llm_provider='gemini', model=url)
            if not cand.get('continuationToken'):
                # A CONTINUATION chunk can arrive with NO token (e.g. a very large functionCall), and
                # resending reproduces it. Nothing can be followed, so report it as the output cap it is
                # (finish_reason 'length'); raising would burn retries on a deterministic failure.
                logging.warning(f'gemini CONTINUATION without continuationToken after {chunks} chunk(s); treating as MAX_TOKENS')
                cand = {**cand, 'finishReason': 'MAX_TOKENS'}
                break
            data = self._next_chunk(url, args, kwargs, {**body, 'continuationToken': cand['continuationToken']})
            cand = (data.get('candidates') or [{}])[0]
        logging.info(f'gemini generation folded from {chunks} CONTINUATION chunks '
                     f'(thoughts={usage["thoughtsTokenCount"]}, candidates={usage["candidatesTokenCount"]})')
        merged = dict(data)
        merged['candidates'] = [{**{k: v for k, v in cand.items() if k != 'continuationToken'},
                                 'content': {**(cand.get('content') or {}), 'role': 'model', 'parts': parts}}]
        merged['usageMetadata'] = {**(data.get('usageMetadata') or {}), **{k: v for k, v in usage.items() if v}}
        self.last_fold = {'chunks': chunks, 'prompt_tokens_first': first_prompt}
        return httpx.Response(200, json=merged, request=resp.request)

    @staticmethod
    def _carries_something(part: dict) -> bool:
        """The intermediate chunks carry `{'text': ''}` placeholders. Folded in, they would add empty
        text parts to the turn."""
        return any(k != 'text' for k in part) or bool(part.get('text'))

    def _next_chunk(self, url, args, kwargs, body) -> dict:
        """One continuation chunk. A transient failure is retried HERE, because a chunk is minutes of
        generation and the chunks before it would otherwise be regenerated from scratch by chat()'s
        retry."""
        for attempt in range(1, GEMINI_CHUNK_ATTEMPTS + 1):
            try:
                return super().post(url, *args, **{**kwargs, 'json': body}).json()
            except Exception as e:  # noqa: BLE001 - classify like chat() does
                status = getattr(e, 'status_code', None) or getattr(getattr(e, 'response', None), 'status_code', None)
                retryable = status in RETRYABLE_STATUS or isinstance(e, (httpx.TransportError, litellm.exceptions.Timeout))
                if not retryable or attempt == GEMINI_CHUNK_ATTEMPTS:
                    raise
                logging.warning(f'gemini continuation chunk failed (attempt {attempt}/{GEMINI_CHUNK_ATTEMPTS}): {type(e).__name__}: {str(e)[:200]}')
                time.sleep(15 * attempt)


def _is_content_filter(e: Exception) -> bool:
    """The host refused the input itself (Alibaba DataInspectionFailed): resending it, with or without reasoning, is pointless."""
    return isinstance(e, litellm.exceptions.ContentPolicyViolationError) or 'DataInspectionFailed' in str(e)


def _stream_failure(ev: dict, err, what: str, provider: str, model: str) -> Exception:
    """The exception for a failure event inside a 200 stream, by what its error says (seen on Alibaba-hosted models):
      a rate limit or quota (Alibaba: `response.failed` code rate_limit_exceeded "Request rate increased too quickly"; an
        `event: error` whose body is {"code": "Throttling.AllocationQuota", ...}) -> RateLimitError, waited out by chat();
      a content filter on the input (Alibaba DataInspectionFailed, "Input text data may contain inappropriate content", the
        first event of the stream) -> ContentPolicyViolationError: the host refuses the input, so resending it is pointless;
        the same filter later in the stream is on the output, and a resample can pass, so that one is retried;
      anything else -> a retryable 500."""
    err = err if isinstance(err, dict) else {}
    seq = ev.get('sequence_number') or 0
    message = f'{what} at event {seq}: {json.dumps(err)[:400]} | {json.dumps(ev)[:300]}'
    said = f"{err.get('code') or ''} {err.get('type') or ''} {err.get('message') or ''}".lower()
    if any(w in said for w in ('rate_limit', 'throttl', 'quota')):
        cls, status = litellm.exceptions.RateLimitError, 429
    elif ('datainspectionfailed' in said or 'inappropriate content' in said) and not seq:
        cls, status = litellm.exceptions.ContentPolicyViolationError, 400
    else:
        # Includes the host filtering the model's OUTPUT mid-generation: a resample can pass, so it is retried
        # like a 500.
        cls, status = litellm.exceptions.InternalServerError, 500
    # InternalServerError's constructor drops the response it is given, so it is set again after construction
    return _carry(cls(message=message, llm_provider=provider, model=model, response=_carrying(message, status, provider)), message, status)


def _carry(e: Exception, message: str, status: int) -> Exception:
    """The exception with a `.response` carrying its message (for the litellm classes whose constructor takes none)."""
    e.response = _carrying(message, status)
    return e


def _carrying(message: str, status: int, provider: str = 'openai') -> httpx.Response:
    """A response for a stream client's exception. litellm re-raises a client exception from its `.response` (status and
    text); without one the message was lost ("OpenAIException - " with nothing after it in the run logs)."""
    return httpx.Response(status, text=message, request=httpx.Request('POST', f'https://{provider}.stream'))


class ResponsesStreamClient(HTTPHandler):
    """litellm's sync HTTP client for the Responses API that streams a call litellm sends non-streamed.

    Fireworks' gateway cuts a non-streamed generation at ~600 s, and a max-effort agentic turn runs longer.
    The SSE stream of POST /responses ends with a terminal event whose `response` is the complete response
    object, the same body the non-streamed call returns (the same output items -- reasoning, function_call,
    message -- and usage). That object is handed back to
    litellm as an ordinary 200, so request building, the bridge, the verbatim replay (RESPONSES_OUTPUT_KEY)
    and `_parse` are all unchanged; only the transport streams. The per-read timeout now bounds a silent
    gap in the stream, not the whole generation.

    A stream that closes without a terminal event is a dropped connection, never an empty turn. Fireworks closes every
    `/responses` stream at 600 s but keeps generating, and stores the finished response under the id from `response.created`:
    GET
    `/responses/<id>` answers 404 while it runs, then the complete body. So a cut stream is recovered by polling for that
    stored response, not by regenerating: the turn is the one the model already produced (no re-sample) and nothing is
    paid twice. Only when there is no id, or nothing is stored within RECOVER_BUDGET_S, is it a retryable
    APIConnectionError. `response.failed` and `error` events raise a retryable 500, or a RateLimitError when their error
    says rate limit (_stream_failure).

    A host whose `response.created` says `store: false` keeps nothing to recover (e.g. DeepSeek: stateless,
    GET /responses/<id> is 404 for good), so a cut stream there is retried at once instead of
    polling 404s for RECOVER_BUDGET_S.
    """

    TERMINAL_OK = ('response.completed', 'response.incomplete')
    RECOVER_POLL_S = 15
    RECOVER_BUDGET_S = 1800     # a 131k-token generation under load finishes well inside this after a 600 s cut

    def __init__(self, *args, recover: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.recover = recover   # ModelConfig.recover_cut_stream: only a host that stores a cut generation can serve it

    def post(self, url, *args, **kwargs):
        body = kwargs.get('json')
        if kwargs.get('stream') or not isinstance(body, dict) or body.get('stream') or not str(url).rstrip('/').endswith('/responses'):
            return super().post(url, *args, **kwargs)
        model = str(body.get('model'))
        resp = super().post(url, *args, **{**kwargs, 'json': {**body, 'stream': True}, 'stream': True})
        final, events, rid, cut, stored, sse_event = None, 0, None, None, True, None
        try:
            for line in resp.iter_lines():
                if line.startswith('event:'):   # Alibaba's gateway errors carry their kind only here (no `type` in the data)
                    sse_event = line[6:].strip()
                    continue
                if not line.startswith('data:'):
                    continue
                payload = line[5:].strip()
                if not payload or payload == '[DONE]':
                    continue
                events += 1
                ev = json.loads(payload)
                kind = ev.get('type') or sse_event
                if kind == 'response.created':
                    rid = (ev.get('response') or {}).get('id')
                    stored = (ev.get('response') or {}).get('store') is not False
                elif kind in self.TERMINAL_OK:
                    final = ev.get('response')
                elif kind in ('response.failed', 'error'):
                    err = (ev.get('response') or {}).get('error') or ev.get('error') or (ev if 'code' in ev else None)
                    raise _stream_failure(ev, err, f'responses stream {kind}', 'openai', model)
        except httpx.TimeoutException as e:
            msg = f'responses stream silent past the read timeout after {events} events: {e}'
            cut = _carry(litellm.exceptions.Timeout(message=msg, model=model, llm_provider='openai'), msg, 408)
        except httpx.TransportError as e:
            msg = f'responses stream broke after {events} events: {type(e).__name__}: {e}'
            cut = _carry(litellm.exceptions.APIConnectionError(message=msg, llm_provider='openai', model=model), msg, 500)
        finally:
            resp.close()
        if final:
            return httpx.Response(200, json=final, request=resp.request)
        if rid and stored and self.recover:
            logging.warning(f'responses stream for {rid} cut after {events} events ({cut or "closed without a terminal event"}); '
                            f'fetching the stored response instead of regenerating')
            stored = self._recover(url, kwargs.get('headers') or {}, rid, model)
            if stored:
                return httpx.Response(200, json=stored, request=resp.request)
        msg = f'responses stream closed after {events} events without a terminal event'
        raise cut or _carry(litellm.exceptions.APIConnectionError(message=msg, llm_provider='openai', model=model), msg, 500)

    def _recover(self, url: str, headers: dict, rid: str, model: str) -> dict | None:
        """Poll GET <url>/<id> until the provider has stored the finished response; None if it never does."""
        get_headers = {k: v for k, v in headers.items() if k.lower() != 'content-type'}
        deadline = time.time() + self.RECOVER_BUDGET_S
        polls = 0
        while time.time() < deadline:
            time.sleep(self.RECOVER_POLL_S)
            polls += 1
            try:
                r = self.client.get(f'{str(url).rstrip("/")}/{rid}', headers=get_headers, timeout=60)
            except httpx.TransportError as e:
                logging.warning(f'responses recover {rid}: poll {polls} failed ({type(e).__name__}); retrying')
                continue
            if r.status_code == 404:          # still generating (Fireworks stores the response only when it is done)
                continue
            if r.status_code != 200:
                logging.warning(f'responses recover {rid}: HTTP {r.status_code} {r.text[:200]}')
                continue
            d = r.json()
            status = d.get('status')
            if status in ('completed', 'incomplete'):
                logging.info(f'responses recover {rid}: {status} after {polls} poll(s), '
                             f'{(d.get("usage") or {}).get("output_tokens")} output tokens')
                return d
            if status in ('failed', 'cancelled'):
                raise litellm.exceptions.InternalServerError(message=f'responses {rid} {status}: {str(d.get("error"))[:300]}',
                                                             llm_provider='openai', model=model)
        logging.warning(f'responses recover {rid}: nothing stored after {self.RECOVER_BUDGET_S}s; the call will be retried')
        return None


def rate_limit_headers(resp) -> dict:
    """The provider's rate-limit LIMIT headers on one reply, without litellm's `llm_provider-` prefix: Anthropic
    `anthropic-ratelimit-{input-tokens,output-tokens,requests}-limit`, OpenAI `x-ratelimit-limit-{tokens,requests}`. {} when
    the provider sends none (Gemini). Only the limits, not remaining/reset, so the value is the same on every call and
    a scheduler can read a model's real limits off any recorded run."""
    h = (getattr(resp, '_hidden_params', None) or {}).get('additional_headers') or {}
    out = {}
    for k, v in h.items():
        k = str(k).lower().removeprefix('llm_provider-')
        if 'ratelimit' in k and (k.endswith('-limit') or '-limit-' in k):
            out[k] = str(v)
    return out


class AnthropicStreamClient(HTTPHandler):
    """litellm's sync HTTP client for the Anthropic Messages API that streams a call litellm sends non-streamed.

    Some hosts (e.g. MiniMax) close a non-streamed /v1/messages call after ~640 s, and a max-effort turn runs longer.
    litellm's own streamed reassembly drops signed thinking blocks, so litellm never sees the stream.
    Here the SSE events are folded back into the
    Message object the non-streamed call returns and handed to litellm as an ordinary 200. Request building, the
    signed-thinking replay and `_parse` stay unchanged; only the transport streams. The per-read timeout now bounds a
    silent gap in the stream, not the whole generation.

    A stream that ends without `message_stop` is a dropped connection, never an empty turn: a retryable APIConnectionError.
    An `error` event (overloaded mid-stream) is a retryable 500, a RateLimitError when it says rate limit. A delta type this fold does not know raises, because
    dropping it would hand the loop a turn the model did not produce.
    """

    TEXT_DELTAS = {'text_delta': 'text', 'thinking_delta': 'thinking', 'signature_delta': 'signature'}
    # ModelConfig.fallbacks: set by chat() on the one retry of a refused call, cleared after. The body gains
    # `fallbacks: [{model}, ...]` and the header the beta; the folded reply keeps the API's `fallback` block out of what
    # litellm sees (it does not know the type) and applies the docs' echo table (refusals-and-fallback, "Continuing the
    # conversation"): blocks before the final fallback block are dropped except text; blocks after it are kept.
    fallbacks: list[str] | None = None
    last_message: dict | None = None      # the folded Message as the API sent it (model, usage.iterations, every block)

    def post(self, url, *args, **kwargs):
        raw = kwargs.get('data') if kwargs.get('data') is not None else kwargs.get('json')
        body = json.loads(raw) if isinstance(raw, (str, bytes)) else raw
        if kwargs.get('stream') or not isinstance(body, dict) or body.get('stream') or not str(url).rstrip('/').endswith('/v1/messages'):
            return super().post(url, *args, **kwargs)
        model = str(body.get('model'))
        kwargs = {k: v for k, v in kwargs.items() if k not in ('data', 'json', 'stream')}
        if self.fallbacks:
            body = {**body, 'fallbacks': [{'model': m} for m in self.fallbacks]}
            headers = dict(kwargs.get('headers') or {})
            betas = [b for b in (headers.get('anthropic-beta') or '').split(',') if b.strip()]
            if FALLBACK_BETA not in betas:
                headers['anthropic-beta'] = ','.join([*betas, FALLBACK_BETA])
            kwargs['headers'] = headers
        resp = super().post(url, *args, **kwargs, data=json.dumps({**body, 'stream': True}), stream=True)
        msg, blocks, partial_json, events, done, cut = None, {}, {}, 0, False, None
        try:
            for line in resp.iter_lines():
                if not line.startswith('data:'):
                    continue
                payload = line[5:].strip()
                if not payload:
                    continue
                events += 1
                ev = json.loads(payload)
                kind = ev.get('type')
                if kind == 'message_start':
                    msg = dict(ev['message'])
                elif kind == 'content_block_start':
                    blocks[ev['index']] = dict(ev['content_block'])
                    if blocks[ev['index']].get('type') in ('tool_use', 'server_tool_use'):
                        partial_json[ev['index']] = []
                elif kind == 'content_block_delta':
                    block, delta = blocks[ev['index']], ev['delta']
                    if delta.get('type') in self.TEXT_DELTAS:
                        key = self.TEXT_DELTAS[delta['type']]
                        block[key] = (block.get(key) or '') + delta[key]
                    elif delta.get('type') == 'input_json_delta':
                        partial_json[ev['index']].append(delta['partial_json'])
                    elif delta.get('type') == 'citations_delta':
                        block.setdefault('citations', []).append(delta['citation'])
                    else:
                        raise RuntimeError(f'anthropic stream: unknown delta {json.dumps(delta)[:300]}; refusing to reassemble a turn without it')
                elif kind == 'content_block_stop':
                    if ev['index'] in partial_json:
                        text = ''.join(partial_json.pop(ev['index']))
                        blocks[ev['index']]['input'] = json.loads(text) if text.strip() else {}
                elif kind == 'message_delta':
                    msg.update({k: v for k, v in (ev.get('delta') or {}).items()})
                    msg['usage'] = {**(msg.get('usage') or {}), **{k: v for k, v in (ev.get('usage') or {}).items() if v is not None}}
                elif kind == 'message_stop':
                    done = True
                elif kind == 'error':
                    raise _stream_failure(ev, ev.get('error'), 'anthropic stream error', 'anthropic', model)
        except httpx.TimeoutException as e:
            cut = litellm.exceptions.Timeout(message=f'anthropic stream silent past the read timeout after {events} events: {e}',
                                             model=model, llm_provider='anthropic')
        except httpx.TransportError as e:
            cut = litellm.exceptions.APIConnectionError(message=f'anthropic stream broke after {events} events: {type(e).__name__}: {e}',
                                                        llm_provider='anthropic', model=model)
        finally:
            resp.close()
        if done and msg is not None:
            msg['content'] = [blocks[i] for i in sorted(blocks)]
            self.last_message = msg
            msg = {**msg, 'content': fallback_echo(msg['content'])}
            # litellm keeps neither: a refusal's category is the only way to tell a classifier verdict from an empty
            # turn, and the drops are what the preserved-thinking check did to the history we sent.
            if msg.get('stop_reason') == 'refusal':
                logging.warning(f'anthropic refusal: {json.dumps(msg.get("stop_details"))[:400]}')
            dropped = [t for t in msg.get('input_transformations') or [] if t.get('type') == 'thinking_dropped']
            if dropped:
                logging.warning(f'anthropic dropped {len(dropped)} thinking block(s) from the sent history '
                                f'({dropped[0].get("reason")}, first at {dropped[0].get("path")})')
            # the rate-limit headers ride along (litellm puts them in _hidden_params; rate_limit_headers reads them)
            keep = {k: v for k, v in resp.headers.items() if 'ratelimit' in k.lower()}
            return httpx.Response(200, json=msg, headers=keep, request=resp.request)
        raise cut or litellm.exceptions.APIConnectionError(
            message=f'anthropic stream closed after {events} events without message_stop', llm_provider='anthropic', model=model)


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict
    raw_arguments: str = ''


@dataclass
class AssistantTurn:
    content: str
    tool_calls: list[ToolCall]
    reasoning: str | None
    raw_message: dict            # provider-shaped assistant message, appended to history verbatim
    usage: dict = field(default_factory=dict)
    finish_reason: str | None = None
    latency: float = 0.0          # the attempt that answered
    # Every answered attempt of this chat() call: an empty reply re-sent, a content-filter step re-sent to a fallback, and
    # the answer. Backoff sleeps and attempts that raised are not in it. What a turn_wall_limit_s charges (loop._timed_chat).
    attempts_s: float = 0.0
    # Gemini only (else empty / None), for loop.py's replayed-thoughts estimate and window guard, never the transcript:
    # what this turn costs when it is replayed (loop.replayed_turn_tokens) and, on a CONTINUATION fold, the first
    # chunk's prompt tokens (usage['prompt_tokens'] is then a sum over chunks).
    replay_usage: dict = field(default_factory=dict)
    prompt_tokens_first: int | None = None


REASONING_REPLAY_KEYS = ('reasoning_content', 'thinking_blocks', 'reasoning_items')
# ModelConfig.server_context_editing: the opt-in that makes a thinking block whose preceding content changed get dropped
# rather than fail the request, and the adaptive thinking config it rides on (the shape litellm 1.105 sends).
THINKING_BINDING_BETA = 'thinking-binding-controls-2026-08-01'
FALLBACK_BETA = 'server-side-fallback-2026-06-01'


def fallback_echo(content: list[dict]) -> list[dict]:
    """The content blocks to keep from a reply the fallback model served (the docs' echo table): everything after the
    final `fallback` block, text before it, nothing else before it (the declining model's thinking, redacted thinking and
    client tool calls are dropped), and not the `fallback` block itself: litellm does not know the type, and with no
    thinking echoed from before the boundary its position has nothing to validate. A reply without the block is unchanged."""
    last = max((i for i, b in enumerate(content) if b.get('type') == 'fallback'), default=None)
    if last is None:
        return content
    return [b for i, b in enumerate(content) if i > last or (i < last and b.get('type') == 'text')]


CLIENT_FALLBACK_MAX_TOKENS = 64_000     # claude-haiku-4-5's output cap; a rescue step never needs more
_CLIENT_FALLBACK_DROP_BETAS = ('context-management-', 'thinking-binding-controls-', 'server-side-fallback-')


def client_fallback_kwargs(kw: dict, fallback_model: str) -> dict:
    """The litellm kwargs of a client-side fallback re-send: the same request to `fallback_model` (same provider prefix),
    without the measured model's thinking, effort, context management or their beta headers, through litellm's plain client,
    at min(max_tokens, CLIENT_FALLBACK_MAX_TOKENS). The history goes as it is: thinking blocks another model wrote are
    dropped by the API, unbilled."""
    out = {k: v for k, v in kw.items() if k not in ('reasoning_effort', 'thinking', 'context_management', 'client')}
    prefix = kw['model'].rsplit('/', 1)[0] + '/' if '/' in kw['model'] else ''
    out['model'] = prefix + fallback_model
    out['max_tokens'] = min(int(out.get('max_tokens') or CLIENT_FALLBACK_MAX_TOKENS), CLIENT_FALLBACK_MAX_TOKENS)
    headers = dict(out.get('extra_headers') or {})
    betas = [b for b in (headers.get('anthropic-beta') or '').split(',') if b.strip() and not b.strip().startswith(_CLIENT_FALLBACK_DROP_BETAS)]
    if betas:
        headers['anthropic-beta'] = ','.join(betas)
    else:
        headers.pop('anthropic-beta', None)
    out['extra_headers'] = headers
    body = {k: v for k, v in (out.get('extra_body') or {}).items() if k not in ('output_config', 'context_management', 'thinking')}
    if body:
        out['extra_body'] = body
    else:
        out.pop('extra_body', None)
    return out


def fallback_info(msg: dict | None, requested_model: str | None = None) -> dict:
    """What a folded Message says about a fallback. `served_model` is the model that produced the reply: the final
    `fallback` block's `to`, else the `fallback_message` iteration's model, else the message's `model` when it is not the
    requested one (a decline before any output on a stream: message_start already names the fallback model), else None --
    which means the measured model served the reply itself (a retry the classifier let through; the model field can still
    name the requested model on a step the
    fallback model served). `category` is the refusal's, when the message is a refusal."""
    msg = msg or {}
    blocks = [b for b in msg.get('content') or [] if b.get('type') == 'fallback']
    iterations = (msg.get('usage') or {}).get('iterations') or []
    served = next(((b.get('to') or {}).get('model') for b in reversed(blocks) if (b.get('to') or {}).get('model')), None)
    served = served or next((it.get('model') for it in iterations if it.get('type') == 'fallback_message' and it.get('model')), None)
    if not served and msg.get('model') and requested_model and msg['model'] != requested_model:
        served = msg['model']
    return {'served_model': served, 'blocks': blocks, 'iterations': iterations, 'stop_details': msg.get('stop_details'),
            'category': (msg.get('stop_details') or {}).get('category')}


ANTHROPIC_DROP_BLOCK_THINKING = {'type': 'adaptive', 'display': 'summarized', 'block_binding': {'prefix_mismatch_behavior': 'drop_block'}}


def _without_reasoning(messages: list[dict]) -> list[dict]:
    """The same history with the replayed reasoning removed from every assistant message (copies; the loop's history is untouched)."""
    out = []
    for m in messages:
        if m.get('role') == 'assistant' and any(k in m for k in REASONING_REPLAY_KEYS):
            m = {k: v for k, v in m.items() if k not in REASONING_REPLAY_KEYS}
        out.append(m)
    return out


def _no_empty_assistant_text(messages: list[dict]) -> list[dict]:
    """The same history with a tool-call turn's empty text sent as None (copies; the loop's history is untouched).

    litellm's Anthropic converter (anthropic_messages_pt) rewrites an empty or whitespace text block to "[System: Empty
    message content sanitised to satisfy protocol]", whatever modify_params says. Every tool-call-only turn the harness
    replays then carries that line as the model's own words, and models copy it, sometimes ending a task on a garbled
    copy with no tool call. With content None the turn is its tool_use (and thinking) blocks only."""
    return [{**m, 'content': None} if m.get('role') == 'assistant' and m.get('tool_calls') and isinstance(m.get('content'), str)
            and not m['content'].strip() else m for m in messages]


def _drop_empty_assistant_turns(messages: list[dict]) -> list[dict]:
    """The history without assistant messages that carry neither text nor a tool call (ModelConfig.drop_empty_assistant_turns).

    Two user messages left back to back (a wrap-up or nudge note after the dropped turn) are joined, as loop.join_adjacent_users
    does, since some OpenAI-compatible hosts reject consecutive user messages. Copies; the loop's history is untouched."""
    kept = [m for m in messages if not (m.get('role') == 'assistant' and not m.get('tool_calls')
                                        and not (m.get('content') if isinstance(m.get('content'), list) else (m.get('content') or '').strip()))]
    if len(kept) == len(messages):
        return messages
    out: list[dict] = []
    for m in kept:
        if out and out[-1].get('role') == m.get('role') == 'user' and isinstance(out[-1].get('content'), str) and isinstance(m.get('content'), str):
            out[-1] = {**out[-1], 'content': out[-1]['content'] + '\n\n' + m['content']}
        else:
            out.append(m)
    return out


def _is_empty_reply(turn: AssistantTurn) -> bool:
    """No text, no tool call, and the provider billed no completion tokens: nothing was generated.
    A turn that spent completion tokens on reasoning alone is NOT empty by this test; that is the
    model's own stop and is returned as it came."""
    if (turn.content or '').strip() or turn.tool_calls:
        return False
    return not (turn.usage or {}).get('completion_tokens')


class LitellmModel:
    def __init__(self, cfg: ModelConfig, max_retries: int = 5, session_key: str | None = None,
                 compact_threshold: int | None = None):
        # A model call runs on the pinned litellm (livebench/harness/litellm_pin.py): another version builds different requests.
        # run.py checks first and records it; this catches every other entry point. Overridden only by OVERRIDE_ENV.
        # The verdict is the process's start-up one (litellm_pin._STARTUP): a pin bump on disk mid-run never fails it.
        self.litellm = litellm_pin.check(what=f'a model call ({cfg.display_name})')
        self.cfg = cfg
        self.max_retries = max_retries
        # ModelConfig.server_compaction: the provider's compaction point for THIS run, in its input tokens: run.py passes
        # ModelConfig.compact_threshold_for(the run's mask trigger), so the release's ceiling sets it; a construction
        # without it (probes, tests) falls back to the endpoint's pinned compact_threshold.
        self.compact_threshold = compact_threshold if compact_threshold is not None else (cfg.compact_threshold or 0)
        # One key per task run (run.py passes the task's run_id): see ModelConfig.session_affinity / prompt_cache_key.
        self.session_key = session_key if cfg.resolved_session_affinity() else None
        on_responses = cfg.protocol == 'openai' and cfg.resolved_use_responses_api()
        self.prompt_cache_key = session_key if cfg.prompt_cache_key and on_responses else None
        # auth: bedrock -- the key is minted from this host's AWS credentials and read from the shared cache per call (it
        # expires; harness/llm/bedrock_auth.py).
        self._tokens = bedrock_auth.role_token_cache(cfg.base_url) if cfg.auth == 'bedrock' else None
        self.api_key = None if self._tokens else cfg.resolve_api_key()
        if not self.api_key and self._tokens is None:
            raise ValueError(f'no API key resolved for {cfg.display_name}: set api_key_ref, auth: bedrock, or the provider env var')
        self.total_usage = {'prompt_tokens': 0, 'completion_tokens': 0, 'cached_tokens': 0, 'cache_creation_tokens': 0, 'calls': 0}
        self._exemption_logged = False
        self._tool_choice_auto_only = False
        self._strip_reasoning = False
        self.uses_responses_api = cfg.protocol == 'openai' and cfg.resolved_use_responses_api()
        if self.uses_responses_api:
            self._enable_responses_api()
        if cfg.adaptive_thinking:
            self._declare_adaptive_thinking()
        # Gemini's sync generateContent goes through this client, which follows CONTINUATION chunks
        # (GeminiContinuationClient). litellm skips its own timeout when handed a client, so the
        # per-attempt deadline is set on the client itself.
        self._gemini_client = GeminiContinuationClient(timeout=httpx.Timeout(float(cfg.extra_kwargs.get('timeout') or REQUEST_TIMEOUT_S), connect=30.0)) if cfg.protocol == 'gemini' else None
        # Responses API + stream: the transport streams, litellm sees the non-streamed body (ResponsesStreamClient).
        self._responses_stream_client = (ResponsesStreamClient(timeout=httpx.Timeout(float(cfg.extra_kwargs.get('timeout') or REQUEST_TIMEOUT_S), connect=30.0),
                                                               recover=cfg.resolved_recover_cut_stream())
                                         if self.uses_responses_api and cfg.stream else None)
        # Anthropic + stream: the same, for /v1/messages (AnthropicStreamClient).
        self._anthropic_stream_client = (AnthropicStreamClient(timeout=httpx.Timeout(float(cfg.extra_kwargs.get('timeout') or REQUEST_TIMEOUT_S), connect=30.0))
                                         if cfg.protocol == 'anthropic' and cfg.stream else None)

    @property
    def _provider_qualified_model(self) -> str:
        m = self.cfg.model
        if '/' in m:
            return m
        if self.cfg.protocol == 'openai':
            return f'openai/{m}'
        if self.cfg.protocol == 'anthropic':
            return f'anthropic/{m}'
        return f'gemini/{m}'

    @property
    def litellm_model(self) -> str:
        return self._provider_qualified_model

    def _enable_responses_api(self):
        """Honour `use_responses_api` by routing this model through litellm's Responses bridge.

        The flag used to be inert -- read only by `ModelConfig.record()`, which stamped it into every
        results row while the request went to /chat/completions regardless. litellm chooses the
        endpoint from its own registry: `responses_api_bridge_check` (litellm/main.py) uses the
        bridge when the model's registry info says `mode == 'responses'`. The bridge translates
        chat-format messages into `input` and the reply back into chat shape, so the loop, the tool
        plumbing and `_parse` are unchanged -- only the endpoint moves.

        Registering the mode is what works for both registry-known and unknown models. A `responses/`
        name prefix is the other route litellm offers, but it only takes effect when the registry has
        no mode for the model at all, so it silently does nothing for a registry-KNOWN model like
        gpt-5-mini -- precisely the class whose results row would keep lying. Existing registry info
        is merged, not replaced, so cost and capability lookups (the same ones
        `_params_litellm_would_drop` reads) survive.

        The entry is read from `litellm.model_cost` directly rather than via `get_model_info()`,
        which is LRU-cached; `register_model` invalidates those caches itself, so no manual clearing
        is needed (verified -- a cache primed with mode='chat' before registration still resolves to
        'responses' afterwards, and tests/test_responses_api.py pins that litellm behaviour).

        The result is VERIFIED below rather than assumed: this method has several plausible-looking
        implementations that quietly do nothing, and a silent no-op here restores the exact defect it
        exists to fix.

        A config with an effort also declares `supports_reasoning`. litellm 1.105's OpenAI Responses
        config drops `reasoning` (under drop_params) for any model whose registry entry does not declare
        it, and the entry registered here is exactly such an entry: some OpenAI-compatible
        models all lost `reasoning.effort` on the wire (DeepSeek echoed `effort: null`
        and ran at its default), while unregistered names and OpenAI's own models kept it.
        """
        info = dict(litellm.model_cost.get(self._provider_qualified_model) or {})
        wants_reasoning = bool(self.cfg.effort) and not info.get('supports_reasoning')
        if info.get('mode') != 'responses' or wants_reasoning:     # else litellm already routes this model there itself
            info['mode'] = 'responses'
            info.setdefault('litellm_provider', self.cfg.protocol)
            if self.cfg.effort:
                info['supports_reasoning'] = True
            litellm.register_model({self._provider_qualified_model: info})
        mode = responses_api_bridge_check(model=self.cfg.model, custom_llm_provider=self.cfg.protocol)[0].get('mode')
        if mode != 'responses':
            raise RuntimeError(
                f'{self.cfg.display_name}: use_responses_api is set but litellm still resolves '
                f'mode={mode!r} for {self.cfg.model!r}, so the request would go to /chat/completions '
                f'while the results row claims otherwise. Refusing to run rather than record a false endpoint.')

    def _declare_adaptive_thinking(self):
        """Register this model in litellm's map as an adaptive-thinking Anthropic model (ModelConfig.adaptive_thinking).

        litellm picks the thinking shape from the map. `supports_adaptive_thinking` makes it send thinking
        {type: adaptive} plus output_config {effort}; without the flag it sends thinking {type: enabled, budget_tokens}.
        `supports_<max|xhigh>_reasoning_effort` gets those tiers past its effort check, which otherwise drops
        output_config under drop_params. `supports_reasoning` lists reasoning_effort as supported, so
        _apply_param_exemptions does not force a raw copy into the /v1/messages body. Verified after registering, as in
        _enable_responses_api: a registration that silently does nothing would bring the defect back.
        """
        from litellm.llms.anthropic.common_utils import AnthropicModelInfo
        info = dict(litellm.model_cost.get(self._provider_qualified_model) or {})
        info.update(litellm_provider='anthropic', mode='chat', supports_reasoning=True, supports_adaptive_thinking=True)
        if self.cfg.effort in ('max', 'xhigh'):
            info[f'supports_{self.cfg.effort}_reasoning_effort'] = True
        litellm.register_model({self._provider_qualified_model: info})
        if not AnthropicModelInfo._is_adaptive_thinking_model(self._provider_qualified_model, 'anthropic'):
            raise RuntimeError(f'{self.cfg.display_name}: adaptive_thinking is set but litellm still sees '
                               f'{self._provider_qualified_model!r} as a budget-thinking model, so effort={self.cfg.effort!r} '
                               f'would go out as thinking.budget_tokens. Refusing to run.')

    def _params_litellm_would_drop(self, names: list[str]) -> list[str]:
        """Which of these parameters would litellm silently discard for this model?

        `litellm.drop_params = True` (set at import) makes litellm drop any parameter its per-model
        registry does not list as supported, with no warning. The registry does not carry private or
        preview model names, nor custom provider deployments, so for exactly those models a
        parameter the harness set just evaporates:

        - `reasoning_effort` gone => the arm runs at the provider DEFAULT while the results row
          still says 'max'. A VOID arm wearing a plausible label.
        - `tool_choice` gone => the wind-down turn in loop.py, which disables tools to force a final
          text answer, silently becomes 'auto'. The model can keep calling tools instead of
          answering, and the empty tail reads as a model failure rather than a harness one.
        """
        try:
            supported = set(litellm.get_supported_openai_params(model=self.litellm_model) or [])
        except Exception:  # noqa: BLE001 - an unknown model is exactly the case that needs the exemption
            return list(names)
        return [n for n in names if n not in supported]

    def _apply_param_exemptions(self, kw: dict):
        """Force through any parameter litellm would otherwise drop for this model.

        `allowed_openai_params` is litellm's own exemption: the parameter is kept AND still runs
        through the provider transform, so each protocol gets its correct shape.

        Applied ONLY to parameters the registry would actually drop. Exempting unconditionally also
        leaks a raw `reasoning_effort` into the Anthropic /v1/messages body next to the real
        `thinking` block, and Anthropic rejects unknown body params -- that variant breaks every
        Anthropic arm. The conditional is what keeps the strongest models working.
        """
        dropped = self._params_litellm_would_drop([n for n in ('reasoning_effort', 'tool_choice') if n in kw])
        if not dropped:
            return
        kw['allowed_openai_params'] = dropped
        if not self._exemption_logged:
            forced = ', '.join(f'{n}={kw[n]!r}' for n in dropped)
            logging.info(f'{self.cfg.display_name}: litellm does not register {dropped} for '
                         f'{self.litellm_model!r}; forcing {forced} through allowed_openai_params')
            self._exemption_logged = True

    def _base_kwargs(self) -> dict:
        api_key = self._tokens.get_token() if self._tokens is not None else self.api_key
        kw = {'model': self.litellm_model, 'api_key': api_key, 'timeout': REQUEST_TIMEOUT_S}
        if self.cfg.base_url:
            kw['api_base'] = self.cfg.base_url
        if self.cfg.effort:
            kw['reasoning_effort'] = self.cfg.effort
        if self.cfg.protocol == 'gemini' and self.cfg.effort in GEMINI_NATIVE_ONLY_LEVELS:
            # litellm maps reasoning_effort to thinkingLevel only up to 'high' and raises on 'xhigh', a real level
            # on newer Gemini models. litellm builds its thinkingConfig from 'high' and the generationConfig in
            # extra_body then replaces it whole (_pop_and_merge_extra_body), so the wire carries the native level;
            # the API answers an unknown level with a loud 400, never a silent default.
            kw['reasoning_effort'] = 'high'
            body = dict(kw.get('extra_body') or {})
            body['generationConfig'] = {**(body.get('generationConfig') or {}),
                                        'thinkingConfig': {'thinkingLevel': self.cfg.effort, 'includeThoughts': True}}
            kw['extra_body'] = body
        if self.cfg.max_output_tokens:
            kw['max_tokens'] = self.cfg.max_output_tokens
        if self.cfg.temperature is not None:
            kw['temperature'] = self.cfg.temperature
        kw.update(self.cfg.extra_kwargs)
        kw.pop('stream_idle_timeout', None)   # harness-only (see STREAM_IDLE_S), never sent to the provider
        if self.session_key:
            kw['extra_headers'] = {**(kw.get('extra_headers') or {}), 'x-session-affinity': self.session_key}
        if self.prompt_cache_key:
            # ModelConfig.prompt_cache_key: through extra_body, as server_compaction below, so it reaches /responses verbatim.
            kw['extra_body'] = {**(kw.get('extra_body') or {}), 'prompt_cache_key': self.prompt_cache_key}
        if self.cfg.server_compaction:
            # ModelConfig.server_compaction: the Responses API's threshold compaction. extra_body reaches the /responses
            # body verbatim through litellm's bridge (as the native effort below does); litellm 1.105 types the parameter
            # (ResponsesAPIOptionalRequestParams.context_management) and the pinned openai SDK the `compaction` output
            # item, which the bridge ignores when folding the reply and the replay (RESPONSES_OUTPUT_KEY) sends back as-is.
            if not self.compact_threshold:
                raise ValueError(f'{self.cfg.display_name}: server_compaction without a threshold: construct LitellmModel with '
                                 'compact_threshold=ModelConfig.compact_threshold_for(budget.mask_trigger) (run.py) or pin '
                                 'compact_threshold on the endpoint')
            body = dict(kw.get('extra_body') or {})
            body['context_management'] = [{'type': 'compaction', 'compact_threshold': int(self.compact_threshold)}]
            kw['extra_body'] = body
        if self.uses_responses_api and self.cfg.effort and self.cfg.effort not in RESPONSES_API_EFFORTS:
            # litellm's Responses transform DROPS an effort outside the OpenAI-style enum, so 'max' (real for some
            # hosts, e.g. DeepSeek) would vanish silently. Inject it provider-natively instead, which litellm forwards
            # verbatim; a host that rejects it answers with a loud 400 rather than running at the default.
            body = dict(kw.get('extra_body') or {})
            reasoning = dict(body.get('reasoning') or {})
            reasoning.setdefault('effort', self.cfg.effort)
            body['reasoning'] = reasoning
            kw['extra_body'] = body
        return kw

    def chat(self, messages: list[dict], tools: list[dict], tool_choice: str = 'auto',
             context_management: dict | None = None) -> AssistantTurn:
        """messages: full history incl. the system message. tools: OpenAI function-tool dicts.
        context_management: the Messages API's server-side edits (ModelConfig.server_context_editing), or None."""
        kw = self._base_kwargs()
        if context_management is not None:
            # litellm adds the context-management beta itself. The thinking config is sent whole because litellm
            # rebuilds it from the effort and drops anything passed in extra_body; this is the shape litellm 1.105 sends
            # for an adaptive model, plus drop_block: a thinking block the ceiling rail's cut invalidates is dropped by
            # the API instead of failing the request (which would strip reasoning for the rest of the run).
            kw['context_management'] = context_management
            kw['thinking'] = dict(ANTHROPIC_DROP_BLOCK_THINKING)
            headers = dict(kw.get('extra_headers') or {})
            betas = [b for b in (headers.get('anthropic-beta') or '').split(',') if b.strip()]
            headers['anthropic-beta'] = ','.join([*betas, THINKING_BINDING_BETA])
            kw['extra_headers'] = headers
        kw['messages'] = _without_reasoning(messages) if self._strip_reasoning else messages
        if self.cfg.protocol == 'anthropic':
            kw['messages'] = _no_empty_assistant_text(kw['messages'])
            kw['cache_control_injection_points'] = ANTHROPIC_CACHE_POINTS
        if self.cfg.protocol == 'openai' and self.cfg.drop_empty_assistant_turns:
            kw['messages'] = _drop_empty_assistant_turns(kw['messages'])
        if self._gemini_client is not None:
            kw['client'] = self._gemini_client
        if self._responses_stream_client is not None:
            kw['client'] = self._responses_stream_client
        if self._anthropic_stream_client is not None:
            kw['client'] = self._anthropic_stream_client
        if tools:
            kw['tools'] = tools
            kw['tool_choice'] = 'auto' if self._tool_choice_auto_only else tool_choice
            if self.cfg.send_parallel_tool_calls is not False:   # ModelConfig.send_parallel_tool_calls
                kw['parallel_tool_calls'] = False
        self._apply_param_exemptions(kw)
        last_err = None
        started = time.time()
        empty_replies = 0
        client_fallback_done = False
        rate_limited = 0
        reauthed = False
        attempt = -1
        answered_s = 0.0      # AssistantTurn.attempts_s
        while attempt + 1 < self.max_retries:
            attempt += 1
            if self._tokens is not None:
                # Every attempt asks the cache, which re-mints ahead of expiry: one read per chat() call could send an
                # expired key after a long rate-limit wait.
                kw['api_key'] = self._tokens.get_token()
            t0 = time.time()
            try:
                resp = (self._stream(kw, self._stream_idle_s) if self.cfg.stream and self.cfg.protocol == 'openai' and not self.uses_responses_api
                        else litellm.completion(**kw))
                turn = self._parse(resp, time.time() - t0)
                answered_s += turn.latency
                if seen := rate_limit_headers(resp):   # the measured model's own reply: a fallback's limits are not its
                    self.total_usage['rate_limit_headers'] = seen
                if turn.finish_reason == 'content_filter' and self.cfg.fallbacks and self.cfg.fallback_mode == 'client' and not client_fallback_done:
                    # ModelConfig.fallback_mode 'client': the API has no server-side fallback for this model, so the harness
                    # re-sends the declined step itself, once, to the first fallback model (plain request: no thinking, no
                    # context management, that model's output cap) and marks the step like a server-side fallback step.
                    client_fallback_done = True
                    requested = self.cfg.model.split('/')[-1]
                    fb = self.cfg.fallbacks[0]
                    last = self._anthropic_stream_client.last_message if self._anthropic_stream_client is not None else None
                    info = fallback_info(last, requested)
                    logging.warning(f'{self.cfg.display_name}: refusal {json.dumps(info.get("category"))}; re-sending this step to {fb} '
                                    f'client-side ({requested} has no server-side fallback)')
                    t1 = time.time()
                    resp2 = litellm.completion(**client_fallback_kwargs(kw, fb))
                    turn2 = self._parse(resp2, time.time() - t1)
                    answered_s += turn2.latency
                    if turn2.finish_reason == 'content_filter':
                        logging.warning(f'{self.cfg.display_name}: {fb} declined the step too')
                    else:
                        turn = turn2
                        turn.usage['served_model'] = fb
                        turn.usage['fallback'] = {'blocks': [], 'iterations': [], 'stop_details': info.get('stop_details'), 'client_side': True}
                        for k in REASONING_REPLAY_KEYS:
                            turn.raw_message.pop(k, None)
                        turn.raw_message['_served_by'] = fb
                        self.total_usage['fallback_calls'] = self.total_usage.get('fallback_calls', 0) + 1
                        self.total_usage['fallback_prompt_tokens'] = self.total_usage.get('fallback_prompt_tokens', 0) + int(turn.usage.get('prompt_tokens') or 0)
                        self.total_usage['fallback_completion_tokens'] = self.total_usage.get('fallback_completion_tokens', 0) + int(turn.usage.get('completion_tokens') or 0)
                        logging.warning(f'{self.cfg.display_name}: step served by {fb} (client-side fallback)')
                if (turn.finish_reason == 'content_filter' and self.cfg.fallbacks and self.cfg.fallback_mode != 'client'
                        and self._anthropic_stream_client is not None and not self._anthropic_stream_client.fallbacks):
                    # ModelConfig.fallbacks: the classifier declined this step. Re-send it once with the fallback list; the
                    # API runs the step on the first fallback model that accepts it. Only this request carries the
                    # parameter, so the next step is the measured model's again (no sticky routing).
                    requested = self.cfg.model.split('/')[-1]
                    info = fallback_info(self._anthropic_stream_client.last_message, requested)
                    logging.warning(f'{self.cfg.display_name}: refusal {json.dumps(info.get("category"))}; '
                                    f're-sending this step with fallbacks {self.cfg.fallbacks}')
                    self._anthropic_stream_client.fallbacks = list(self.cfg.fallbacks)
                    try:
                        t1 = time.time()
                        resp = litellm.completion(**kw)
                        turn = self._parse(resp, time.time() - t1)
                        answered_s += turn.latency
                    finally:
                        self._anthropic_stream_client.fallbacks = None
                    info = fallback_info(self._anthropic_stream_client.last_message, requested)
                    served = info.get('served_model')
                    if turn.finish_reason == 'content_filter':
                        logging.warning(f'{self.cfg.display_name}: the retry was declined too ({json.dumps(info.get("category"))})')
                    elif not served:
                        # the retry went through on the measured model itself: an ordinary step, nothing to mark or strip
                        logging.warning(f'{self.cfg.display_name}: the retry was served by the model itself (no fallback ran)')
                    else:
                        # the fallback model's step: replayed as text + tool calls only (its thinking is bound to it, and the
                        # measured model would only drop it), marked for the transcript and the history
                        turn.usage['served_model'] = served
                        turn.usage['fallback'] = {'blocks': info.get('blocks') or [], 'iterations': info.get('iterations') or [],
                                                  'stop_details': info.get('stop_details')}
                        for k in REASONING_REPLAY_KEYS:
                            turn.raw_message.pop(k, None)
                        turn.raw_message['_served_by'] = served
                        self.total_usage['fallback_calls'] = self.total_usage.get('fallback_calls', 0) + 1
                        fb_it = [it for it in info.get('iterations') or [] if it.get('type') == 'fallback_message']
                        # the API's per-model split when it came; else the whole call's usage (the declining attempt produced
                        # nothing billable before the handoff) stands in for the fallback model's tokens
                        fin = sum(int(it.get('input_tokens') or 0) for it in fb_it) if fb_it else int(turn.usage.get('prompt_tokens') or 0)
                        fout = sum(int(it.get('output_tokens') or 0) for it in fb_it) if fb_it else int(turn.usage.get('completion_tokens') or 0)
                        self.total_usage['fallback_prompt_tokens'] = self.total_usage.get('fallback_prompt_tokens', 0) + fin
                        self.total_usage['fallback_completion_tokens'] = self.total_usage.get('fallback_completion_tokens', 0) + fout
                        logging.warning(f'{self.cfg.display_name}: step served by {served} (fallback)')
                if _is_empty_reply(turn) and empty_replies < EMPTY_REPLY_RETRIES:
                    # A reply with no text, no tool call and zero completion tokens is the provider
                    # returning nothing, not the model choosing silence, so re-send a bounded number of
                    # times first. A thinking-only stop (reasoning tokens billed, no text) is the model's
                    # own turn and is returned as it came.
                    empty_replies += 1
                    logging.warning(f'{self.cfg.display_name}: empty reply (0 completion tokens, no tool call); '
                                    f're-sending ({empty_replies}/{EMPTY_REPLY_RETRIES})')
                    time.sleep(min(30, 5 * empty_replies))
                    continue
                turn.attempts_s = answered_s
                return turn
            except Exception as e:  # noqa: BLE001 - classify below
                status = _provider_status(e)
                if (self._tokens is not None and not reauthed
                        and (status == 401 or isinstance(e, litellm.exceptions.AuthenticationError))):
                    # A key the cache still held as valid was refused (expired early): drop it, mint a fresh one and
                    # re-send once without spending an attempt. A second 401 is a real auth fault and raises.
                    logging.warning(f'{self.cfg.display_name}: {self.cfg.auth} key refused ({str(e)[:160]}); '
                                    f're-sending with a freshly minted key')
                    self._tokens.invalidate()
                    reauthed = True
                    attempt -= 1
                    continue
                if self._rejects_tool_choice(e, kw):
                    # Some OpenAI-compatible hosts accept ONLY tool_choice='auto' and answer 'none' with a
                    # 400. The only non-auto caller is the wind-down turn, whose reminder already tells the
                    # model tools are disabled, so 'auto' is the closest request the host will take.
                    logging.warning(f'{self.cfg.display_name}: provider rejects tool_choice={kw["tool_choice"]!r}; '
                                    f"retrying with 'auto' and using 'auto' for the rest of this run")
                    self._tool_choice_auto_only = True
                    kw['tool_choice'] = 'auto'
                    continue
                if self._rejects_reasoning(e, kw):
                    # Some hosts answer 400 to certain reasoning text replayed on an assistant turn that
                    # carries a tool call (the same request with reasoning_content emptied succeeds).
                    # Re-send without the replayed reasoning, and keep it out for the rest of this run,
                    # since the trigger text stays in the history.
                    logging.warning(f'{self.cfg.display_name}: provider 400 on a history that replays reasoning ({str(e)[:400]}); '
                                    f're-sending without reasoning_content and dropping it for the rest of this run')
                    self._strip_reasoning = True
                    kw['messages'] = _without_reasoning(kw['messages'])
                    continue
                retryable = status in RETRYABLE_STATUS or isinstance(e, (litellm.exceptions.Timeout, litellm.exceptions.APIConnectionError, litellm.exceptions.RateLimitError, litellm.exceptions.ServiceUnavailableError, litellm.exceptions.InternalServerError))
                last_err = e
                elapsed = time.time() - started
                if (status == 429 or isinstance(e, litellm.exceptions.RateLimitError)) and elapsed < CHAT_RETRY_BUDGET_S:
                    # A per-minute limit shared by every job of a run clears within a minute, which a few quick
                    # attempts do not outlast. Wait it out inside the call's budget without spending an attempt;
                    # jitter spreads the jobs that were limited together.
                    rate_limited += 1
                    wait = min(60, 5 * rate_limited) + random.uniform(0, 5)
                    logging.warning(f'{self.cfg.display_name}: rate limited ({rate_limited}x, {elapsed:.0f}s elapsed in this chat call); '
                                    f'waiting {wait:.0f}s: {str(e)[:200]}')
                    time.sleep(wait)
                    attempt -= 1
                    continue
                logging.warning(f'llm call failed (attempt {attempt + 1}/{self.max_retries}, retryable={retryable}, '
                                f'{elapsed:.0f}s elapsed in this chat call): {type(e).__name__}: {str(e)[:300]}')
                if not retryable:
                    raise
                if elapsed >= CHAT_RETRY_BUDGET_S:
                    # Raise rather than keep trying. The caller sees the provider's own exception,
                    # so it is still classified as a provider fault and not as a model result.
                    logging.error(f'llm retry budget exhausted after {elapsed:.0f}s '
                                  f'(limit {CHAT_RETRY_BUDGET_S:.0f}s) on attempt {attempt + 1}; '
                                  f'not retrying -- a further attempt would outlive the run')
                    raise
                if attempt < self.max_retries - 1:
                    # Only back off when another attempt will actually follow; sleeping after the
                    # last one just delays the raise.
                    time.sleep(min(60, 2 ** attempt * 3))
        raise last_err

    @property
    def _stream_idle_s(self) -> float:
        return float(self.cfg.extra_kwargs.get('stream_idle_timeout') or STREAM_IDLE_S)

    @staticmethod
    def _stream(kw: dict, idle_s: float = STREAM_IDLE_S):
        """The same completion, streamed and reassembled into one response for _parse.

        A gateway that times out a long generation (Fireworks, ~600s) counts time to the first byte; a
        stream sends reasoning tokens as they are produced, so a turn that thinks for 20 minutes arrives.
        A failure mid-stream raises here, inside chat()'s retry classification, like a non-streamed one.
        An empty stream is a connection that closed after the headers, not a model that said nothing, so
        it raises a retryable transport error rather than becoming an empty turn.

        The chunks are read on a helper thread so a stream that goes silent for `idle_s` (STREAM_IDLE_S)
        is abandoned with a retryable Timeout instead of waiting for the gateway to close the socket;
        the helper, blocked in a read on the dead connection, is a daemon and dies with the process.
        """
        it = litellm.completion(**kw, stream=True, stream_options={'include_usage': True})
        q: queue.Queue = queue.Queue()

        def pump():
            try:
                for c in it:
                    q.put(('chunk', c))
                q.put(('end', None))
            except BaseException as e:  # noqa: BLE001 - re-raised on the calling thread
                q.put(('error', e))

        threading.Thread(target=pump, name='llm-stream', daemon=True).start()
        chunks = []
        while True:
            try:
                kind, v = q.get(timeout=idle_s)
            except queue.Empty:
                with contextlib.suppress(Exception):   # best effort; the daemon thread owns the socket
                    getattr(it, 'completion_stream', it).close()
                raise litellm.exceptions.Timeout(message=f'provider stream silent for {idle_s:.0f}s after {len(chunks)} chunks',
                                                 model=kw['model'], llm_provider='unknown')
            if kind == 'chunk':
                chunks.append(v)
            elif kind == 'error':
                raise v
            else:
                break
        if not chunks:
            raise litellm.exceptions.APIConnectionError(message='provider stream closed with no chunks', llm_provider='unknown', model=kw['model'])
        if not any(c.finish_reason for ch in chunks for c in (getattr(ch, 'choices', None) or [])):
            # A finished generation always ends in a chunk with a finish_reason; a stream that stops without one was cut
            # by the host (e.g. under a rate limit). Read as a reply it is an empty turn the model never produced; as a
            # transport failure it is retried like any other.
            raise litellm.exceptions.APIConnectionError(message=f'provider stream ended without a finish_reason after {len(chunks)} chunks',
                                                        llm_provider='unknown', model=kw['model'])
        return litellm.stream_chunk_builder(chunks, messages=kw['messages'])

    @staticmethod
    def _rejects_reasoning(e: Exception, kw: dict) -> bool:
        """A 400 (not about tool_choice, not a content filter) on a history that replays assistant reasoning."""
        if getattr(e, 'status_code', None) != 400 or 'tool_choice' in str(e) or _is_content_filter(e):
            return False
        return any(m.get('role') == 'assistant' and any(m.get(k) for k in REASONING_REPLAY_KEYS) for m in kw.get('messages') or [])

    @staticmethod
    def _rejects_tool_choice(e: Exception, kw: dict) -> bool:
        """A 400 that names `tool_choice`, for a request whose tool_choice is not already 'auto'."""
        if kw.get('tool_choice') in (None, 'auto'):
            return False
        return getattr(e, 'status_code', None) == 400 and 'tool_choice' in str(e)

    @staticmethod
    def _fold_choices(resp):
        """Collapse a multi-choice response into one. Returns `(message, finish_reason)`.

        litellm's Responses->chat conversion emits a SEPARATE choice per `message` output item and
        then ONE trailing choice holding every accumulated `function_call`:

            choices[0]   content='I will start by...'   finish_reason='stop'        tool_calls=None
            choices[1]   content=None                   finish_reason='tool_calls'  tool_calls=[...]

        Reading `choices[0]` -- correct for every single-choice provider -- therefore DISCARDS the
        tool calls and reports `stop`. The loop sees a model that narrated and quit, the task ends
        at iteration 1 with an empty workspace, and the run scores zero for a reason that has
        nothing to do with the task. Recognisable signature: zero tool calls, zero file writes,
        about one second of duration.

        Note the direction -- this destroys work, so it manufactures false ZEROS and can never
        inflate a score.

        Why it hid: a SHORT answer carries no `message` item, so the output is
        `['reasoning', 'function_call']`, litellm emits a single choice, and the calls land at
        index 0 by luck. Every toy smoke test passed while every real brief scored nothing. A
        parse that indexes `[0]` into a provider-shaped list is a latent version of this bug
        wherever it appears.

        A single-choice response takes the path it always did -- the fold over one element is that
        element -- so nothing changes for any other provider.
        """
        choices = list(resp.choices or [])
        if not choices:
            raise ValueError('provider returned a response with no choices')
        msg = choices[0].message
        if len(choices) == 1:
            return msg, choices[0].finish_reason
        texts, calls, reasoning_items = [], [], []
        for ch in choices:
            if ch.message.content:
                texts.append(ch.message.content)
            calls.extend(ch.message.tool_calls or [])
            reasoning_items.extend(getattr(ch.message, 'reasoning_items', None) or [])
        msg.content = '\n'.join(texts)
        msg.tool_calls = calls or None
        if reasoning_items:   # the bridge may hang them on any choice; the replay reads them off the folded one
            msg.reasoning_items = reasoning_items
        # A turn that produced calls IS a tool-call turn whatever any single choice said; the loop
        # branches on exactly this.
        return msg, ('tool_calls' if calls else choices[-1].finish_reason)

    def _parse(self, resp, latency: float) -> AssistantTurn:
        msg, finish_reason = self._fold_choices(resp)
        raw = msg.model_dump(exclude_none=True) if hasattr(msg, 'model_dump') else dict(msg)
        tool_calls, replay_args = [], []
        for tc in (msg.tool_calls or []):
            raw_args = tc.function.arguments or ''
            try:
                args = json.loads(raw_args) if raw_args else {}
                # Scalars and arrays parse as JSON but cannot be used as named tool arguments.
                if not isinstance(args, dict):
                    raise ValueError('expected a JSON object for tool arguments')
                replay_args.append(raw_args or '{}')
            except ValueError:
                args = {'__malformed_json__': raw_args}
                # Replay malformed arguments as a JSON object that carries them: some hosts reject the whole
                # next request when a replayed call's arguments are not JSON.
                replay_args.append(json.dumps(args))
            tool_calls.append(ToolCall(id=tc.id, name=tc.function.name, arguments=args, raw_arguments=raw_args))
        usage = {}
        if getattr(resp, 'usage', None):
            u = resp.usage
            details = getattr(u, 'prompt_tokens_details', None)
            usage = {'prompt_tokens': u.prompt_tokens or 0, 'completion_tokens': u.completion_tokens or 0,
                     'cached_tokens': (getattr(details, 'cached_tokens', 0) or 0),
                     'cache_creation_tokens': (getattr(details, 'cache_creation_tokens', 0) or 0)}
            for k in ('prompt_tokens', 'completion_tokens', 'cached_tokens', 'cache_creation_tokens'):
                self.total_usage[k] += usage[k]
        self.total_usage['calls'] += 1
        replay_usage, prompt_first = {}, None
        if usage and self.cfg.protocol == 'gemini':
            # Replayed, a signed Gemini turn is billed its completion again (Google restores the turn's thoughts):
            # + 8 tokens on Gemini 4, + the thought summary on 3.x (loop.py, the replayed-thoughts estimate).
            ctd = getattr(resp.usage, 'completion_tokens_details', None)
            replay_usage = {'completion_tokens': usage['completion_tokens'],
                            'reasoning_tokens': int(getattr(ctd, 'reasoning_tokens', 0) or 0)}
            if self.cfg.resolved_thought_summary_billed():
                replay_usage['summary_billed'] = True
            fold = self._gemini_client.last_fold if self._gemini_client else None
            if fold and fold.get('prompt_tokens_first') is not None:
                prompt_first = int(fold['prompt_tokens_first'])
        reasoning = raw.get('reasoning_content') or None
        # Keep only the fields a provider accepts back on replay. `reasoning_items` is how litellm's Responses
        # bridge carries a Responses-API model's reasoning (the item id, plus encrypted content when returned), and
        # the only field it replays reasoning from.
        replay = {'role': 'assistant', 'content': msg.content or ''}
        if msg.tool_calls:
            replay['tool_calls'] = [{'id': tc.id, 'type': 'function', 'function': {'name': tc.function.name, 'arguments': a}} for tc, a in zip(msg.tool_calls, replay_args)]
        for k in ('reasoning_content', 'thinking_blocks', 'reasoning_items', 'provider_specific_fields'):
            if raw.get(k):
                replay[k] = raw[k]
        output_items = (getattr(resp, '_hidden_params', None) or {}).get(RESPONSES_OUTPUT_KEY)
        if output_items:   # Responses API only: replay the provider's own items (see RESPONSES_OUTPUT_KEY)
            replay[RESPONSES_OUTPUT_KEY] = output_items
            if not reasoning:
                # litellm fills reasoning_content from a reasoning item's `summary` only; some providers return
                # their chain of thought as `content` parts (reasoning_text) and no summary. Transcript only: the
                # replay is the items above, unchanged.
                reasoning = '\n'.join(p['text'] for i in output_items if i.get('type') == 'reasoning'
                                      for p in i.get('content') or [] if isinstance(p, dict) and p.get('text')) or None
        return AssistantTurn(content=msg.content or '', tool_calls=tool_calls, reasoning=reasoning, raw_message=replay,
                             usage=usage, finish_reason=finish_reason, latency=latency, replay_usage=replay_usage,
                             prompt_tokens_first=prompt_first)
