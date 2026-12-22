"""Run and model configuration.

ModelConfig describes the model under test: protocol, model, base_url, credential reference, effort,
API surface, and capability overrides, plus the litellm-side fields the harness needs.
"""
from __future__ import annotations

import dataclasses
import json
import os
import re
from pathlib import Path
from typing import Optional

VALID_PROTOCOLS = ('openai', 'anthropic', 'gemini')
VALID_EFFORTS = ('minimal', 'low', 'medium', 'high', 'xhigh', 'max')
VALID_AUTHS = ('bedrock',)
REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = REPO_ROOT / 'models'
# Registry endpoint fields that are not ModelConfig fields.
# rate_limits: the provider's limits for this key, for an external scheduler; the harness does not read them.
ENDPOINT_META = ('id', 'status', 'from', 'until', 'labels', 'api', 'note', 'pool', 'pool_weight', 'rate_limits')
# Pool members must agree on these: one model measured the same way, only the host / region / key differs.
POOL_SAME = ('protocol', 'api', 'model', 'effort', 'max_output_tokens', 'supports_image_input', 'stream', 'adaptive_thinking',
             'coordinate_grid', 'server_context_editing', 'server_compaction', 'compact_threshold', 'fallbacks', 'fallback_mode')


def pool_key(field: str, value):
    """What pool members must agree on for one POOL_SAME field. `model` compares its last path segment: the same model reached
    through another router names it with that router's prefixes (`openai/glm-5.4` direct, `openai/z-ai/glm-5.4` on OpenRouter)."""
    return value.rsplit('/', 1)[-1] if field == 'model' and isinstance(value, str) else value


def active_endpoints(entry: dict) -> list[dict]:
    """The entry's active endpoints: one, or the members of one pool (equivalent endpoints with their own key or region, so
    a large run can use several providers' quota at once; a scheduler pins each job to one member)."""
    active = [e for e in entry.get('endpoints') or [] if e.get('status', 'active') == 'active']
    if len(active) > 1:
        pools = {e.get('pool') for e in active}
        if len(pools) != 1 or None in pools:
            raise ValueError(f"{entry.get('key')}: {len(active)} active endpoints {[e.get('id') for e in active]} and not one pool; "
                             f"name one with #<id> or give them the same `pool`")
        for f in POOL_SAME:
            if len({json.dumps(pool_key(f, e.get(f))) for e in active}) > 1:
                raise ValueError(f"{entry.get('key')}: pool {active[0]['pool']!r} members differ in {f}: {[e.get(f) for e in active]}")
    return active


@dataclasses.dataclass
class ModelConfig:
    protocol: str
    model: str
    display_name: Optional[str] = None
    base_url: Optional[str] = None
    api_key: Optional[str] = None
    api_key_ref: Optional[str] = None
    # 'bedrock': an Amazon Bedrock API key minted from the host's AWS credentials per call (harness/llm/bedrock_auth.py),
    # for base_url https://bedrock-runtime.<region>.amazonaws.com/openai/v1; no api_key_ref. None: the key comes from the environment.
    auth: Optional[str] = None
    effort: Optional[str] = None
    use_responses_api: Optional[bool] = None
    supports_image_input: Optional[bool] = None
    is_reasoning: Optional[bool] = None
    context_length: Optional[int] = None
    max_output_tokens: Optional[int] = None
    temperature: Optional[float] = None
    # Stream the completion and reassemble it. Transport only: the parsed turn is the same. For
    # OpenAI-compatible hosts whose gateway cuts a long non-streamed generation (Fireworks answers
    # GATEWAY_TIMEOUT at ~600s). On /chat/completions the chunks go through litellm.stream_chunk_builder;
    # on the Responses API the HTTP client reads the SSE stream and hands litellm the `response.completed`
    # event's response object, which is the non-streamed body (litellm_model.ResponsesStreamClient). On Anthropic
    # /v1/messages the HTTP client folds the SSE events back into the non-streamed Message (AnthropicStreamClient):
    # litellm's own streamed reassembly drops signed thinking blocks.
    stream: Optional[bool] = None
    # Send a per-task routing key so every call of one conversation lands on the same replica of a
    # multi-replica deployment. Fireworks caches prompts per replica; without the key the calls of one
    # task alternate replicas and re-prefill the whole history. Transport only. Default: on for Fireworks.
    session_affinity: Optional[bool] = None
    # Responses API: send the same per-task key as `prompt_cache_key`, the host's documented routing hint for its prompt
    # cache. Meta's /responses caches automatically but per backend: without a key, the same long prompt sent twice can miss
    # both times; with one, it hits. One key per task, not per model: a single key would route every task to one backend.
    # Off unless declared.
    prompt_cache_key: Optional[bool] = None
    # Responses API + stream: when the host cuts a long stream (Fireworks closes /responses streams at ~600 s), poll
    # GET /responses/<id> for the finished response instead of regenerating. Only a host that keeps generating after the
    # cut and stores the result can serve it: a Fireworks DEDICATED deployment does; serverless Fireworks aborts the
    # generation on the cut and stores nothing, so there the cut is retried at once.
    # Default: on for `.../deployments/...`.
    recover_cut_stream: Optional[bool] = None
    # Gemini protocol: a replayed signed turn is billed its thought summary again, not only a few tokens (the loop's
    # replayed-thoughts estimate and window guard). Default: on for a model id starting `gemini-3` (resolved_*); declare it
    # for a 3.x model served under another id, or a newer family that bills the same way.
    thought_summary_billed: Optional[bool] = None
    # Anthropic protocol: the model takes the Messages API's adaptive thinking, the effort sent as output_config.effort.
    # litellm reads that from its model map, which lists only Claude ids. For any other model on an Anthropic-compatible
    # host it converts the effort to thinking.budget_tokens (max -> 16384) and, the model being unregistered, also leaks a
    # raw reasoning_effort into the body. True registers the model as adaptive
    # (LitellmModel._declare_adaptive_thinking), so the effort goes on the wire as the Messages API defines it.
    adaptive_thinking: Optional[bool] = None
    # Anthropic models whose thinking blocks are bound to the exact conversation they were made in (preserved thinking):
    # any client-side edit of an earlier message -- the uniform policy's tool-result masking, screenshot elision, the
    # ceiling rail -- makes the next request a 400 ('Invalid `signature` in `thinking` block ... Content before this block
    # differs'), and the reasoning-replay fallback then strips ALL reasoning for the rest of the run. Some models enforce
    # it for every account, others only for newer accounts, so check the model's documentation. True sends the history unedited and has the API
    # apply the same policy server-side (context_management clear_tool_uses, which never invalidates thinking), with
    # screenshots folded into their tool results so they clear the same way (AgentLoop._server_edit_request). The rail
    # stays client-side and asks the API to drop, not reject, the thinking blocks its cut invalidates.
    server_context_editing: Optional[bool] = None
    # OpenAI Responses API models whose reasoning items are bound to the history before them (OpenAI's preserved
    # reasoning: "if you edit, shorten, or insert a message in that prefix, the API drops the affected reasoning", silently,
    # no error). The uniform policy's client-side masking is such an edit, so after the first mask the model loses every
    # earlier reasoning item. The API has no tool-result clearing; its only server-side trimming is compaction
    # (`context_management: [{type: compaction, compact_threshold: N}]`): past N input tokens the server summarizes the
    # history into an opaque `compaction` output item and continues. True sends that parameter, sends the history unedited
    # (no masking, no screenshot elision; the ceiling rail stays as the last resort) and, once a turn carries a compaction
    # item, starts the request at that turn (AgentLoop.compaction_start): the item carries the earlier context.
    server_compaction: Optional[bool] = None
    # The provider's input-token count at which it compacts (server_compaction). Default: the run's mask trigger
    # (compact_threshold_for), so the run's context ceiling sets it (340k at the 400k ceiling, 200k at 235k).
    compact_threshold: Optional[int] = None
    # Anthropic: the server-side refusal fallback, per step. A call the model's safety classifier declines (stop_reason
    # refusal) is re-sent ONCE with `fallbacks: [{model: m}, ...]` (beta server-side-fallback-2026-06-01): the API re-runs
    # that one request on the first fallback model that accepts it, and the loop's next step goes to the measured model
    # again (the parameter is sent only on the retry, so Anthropic's sticky routing never pins the conversation to the
    # fallback). The step's turn is recorded as served by the fallback model (`served_model`, `fallback` in its usage) and
    # replayed as text + tool calls only. A row with this set is a labelled variant ("<model> with <fallback> fallback");
    # its score mixes the two models wherever the classifier fired, and the transcript says where.
    fallbacks: Optional[list] = None
    # How the fallback runs: 'server' (default; the API's server-side fallback parameter) or 'client' for a model the API
    # gives no server-side fallback (some models answer "does not support the `fallbacks` parameter"): the
    # harness re-sends the declined step itself to fallbacks[0], without thinking or context management, at that model's
    # output cap, and marks it exactly as a server-side fallback step.
    fallback_mode: Optional[str] = None
    # Browser: the model points on an N x N grid over the screenshot instead of in its pixels. Some models (e.g. the
    # Nemotron 3.5 Super VL family) click on a 0-1000 grid although told pixels. Set, browser_act and the system prompt
    # describe that grid and the sandbox rescales from display_dims [N, N].
    coordinate_grid: Optional[int] = None
    # With tools the harness sends `parallel_tool_calls: false` (the loop runs one call per turn). A host that refuses the
    # parameter outright gets it omitted: Cohere's Compatibility API answers 422 'parallel_tool_calls is not supported',
    # which litellm turns into a None response. Default: send it.
    send_parallel_tool_calls: Optional[bool] = None
    # OpenAI protocol: an assistant turn with no text and no tool call (a reasoning-only stop, or a reply the provider
    # cut) is kept in the loop's history but left out of the wire copy. Cohere's Compatibility API refuses such a turn
    # on replay (400 'must have non-empty content or tool calls'). Default: send the history as it is.
    drop_empty_assistant_turns: Optional[bool] = None
    # Extra kwargs passed straight to litellm.completion / responses (provider-specific knobs).
    extra_kwargs: dict = dataclasses.field(default_factory=dict)
    # Set when the config came from the model registry (models/<key>.json): the row key and the endpoint id, so every
    # manifest and results row names the registry entry it ran on.
    registry_key: Optional[str] = None
    endpoint_id: Optional[str] = None

    def __post_init__(self):
        if self.protocol not in VALID_PROTOCOLS:
            raise ValueError(f'unknown protocol {self.protocol!r}; expected one of {VALID_PROTOCOLS}')
        if not self.model:
            raise ValueError('model is required')
        if self.auth is not None and self.auth not in VALID_AUTHS:
            raise ValueError(f'unknown auth {self.auth!r}; expected one of {VALID_AUTHS}')
        if self.effort and self.effort not in VALID_EFFORTS:
            raise ValueError(f'unknown effort {self.effort!r}')
        if self.stream and self.protocol == 'gemini':
            raise ValueError('stream is supported only for protocols "openai" (/chat/completions or the Responses API) and "anthropic"')
        if self.adaptive_thinking and self.protocol != 'anthropic':
            raise ValueError('adaptive_thinking is an Anthropic Messages API setting (protocol "anthropic")')
        if self.server_context_editing and not (self.protocol == 'anthropic' and self.adaptive_thinking):
            raise ValueError('server_context_editing is an Anthropic Messages API setting for adaptive-thinking models '
                             '(protocol "anthropic", adaptive_thinking: true)')
        if self.server_compaction and not (self.protocol == 'openai' and self.resolved_use_responses_api()):
            raise ValueError('server_compaction is an OpenAI Responses API setting (protocol "openai", api: responses)')
        if self.compact_threshold is not None and (not self.server_compaction or isinstance(self.compact_threshold, bool)
                                                   or not isinstance(self.compact_threshold, int) or self.compact_threshold < 1000):
            raise ValueError(f'compact_threshold needs server_compaction and an int >= 1000 (the API minimum), got {self.compact_threshold!r}')
        if self.fallbacks is not None and (self.protocol != 'anthropic' or not isinstance(self.fallbacks, list)
                                           or not self.fallbacks or not all(isinstance(m, str) and m for m in self.fallbacks)):
            raise ValueError(f'fallbacks is an Anthropic Messages API setting: a non-empty list of model ids, got {self.fallbacks!r}')
        if self.fallback_mode is not None and (self.fallback_mode not in ('server', 'client') or not self.fallbacks):
            raise ValueError(f"fallback_mode is 'server' or 'client' and needs fallbacks, got {self.fallback_mode!r}")
        if self.coordinate_grid is not None and (isinstance(self.coordinate_grid, bool) or not isinstance(self.coordinate_grid, int)
                                                 or self.coordinate_grid <= 0):
            raise ValueError(f'coordinate_grid must be a positive integer (the grid size, e.g. 1000), got {self.coordinate_grid!r}')
        if self.model.startswith('fireworks_ai/') and self.resolved_use_responses_api():
            # litellm has no Responses config for fireworks_ai: the bridge falls back to /chat/completions and
            # carries `reasoning` in the body, which Fireworks rejects (400 "Extra inputs are not permitted").
            # `openai/<model>` + the Fireworks base_url reaches
            # https://api.fireworks.ai/inference/v1/responses with reasoning.effort on the wire.
            raise ValueError(f'{self.model!r}: use_responses_api with a fireworks_ai/ model never reaches /responses; '
                             f'use "openai/{self.model[len("fireworks_ai/"):]}" with base_url https://api.fireworks.ai/inference/v1')
        if self.base_url:
            self.base_url = self.base_url.rstrip('/')
        if not self.display_name:
            self.display_name = self.model.replace('/', '_')

    @classmethod
    def from_dict(cls, data: dict) -> 'ModelConfig':
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f'unknown model config fields {sorted(unknown)}')
        return cls(**data)

    @classmethod
    def load(cls, spec: str) -> 'ModelConfig':
        """A model config, as one of:
          <key>              a registry key: models/<key>.json, its active endpoint
          <key>#<endpoint>   a registry key and one of its endpoint ids (the only way to run a deprecated endpoint)
          <path>             a JSON file: a registry file (with `endpoints`, `#<endpoint>` allowed) or a plain config
          <json>             inline JSON of either shape
        """
        if spec.lstrip().startswith('{'):
            # A '#' inside a JSON string is data. Only a suffix after the complete object selects an endpoint.
            text = spec.lstrip()
            data, end = json.JSONDecoder().raw_decode(text)
            suffix = text[end:].lstrip()
            if suffix and not suffix.startswith('#'):
                raise json.JSONDecodeError('Extra data', text, end)
            name, endpoint = 'inline JSON', suffix[1:]
        else:
            name, _, endpoint = spec.partition('#')
            p = Path(name)
            if not p.exists() and re.fullmatch(r'[a-z0-9][a-z0-9.-]*', name) and (MODELS_DIR / f'{name}.json').exists():
                p = MODELS_DIR / f'{name}.json'
            text = p.read_text() if p.exists() else name
            data = json.loads(text)
        if 'endpoints' in data:
            return cls.from_registry(data, endpoint or None)
        if endpoint:
            raise ValueError(f'{name}: not a registry entry, so #{endpoint} selects nothing')
        return cls.from_dict(data)

    @classmethod
    def from_registry(cls, entry: dict, endpoint_id: Optional[str] = None) -> 'ModelConfig':
        """The ModelConfig for one endpoint of a registry entry. Without an id, the single active endpoint; a deprecated or
        retired endpoint runs only when named, so a provider change can never silently move a measurement."""
        eps = entry.get('endpoints') or []
        if endpoint_id:
            ep = next((e for e in eps if e.get('id') == endpoint_id), None)
            if ep is None:
                raise ValueError(f"{entry.get('key')}: no endpoint {endpoint_id!r}; have {[e.get('id') for e in eps]}")
        else:
            active = active_endpoints(entry)
            if not active:
                raise ValueError(f"{entry.get('key')}: 0 active endpoints {[e.get('id') for e in eps]}; name one with #<id>")
            ep = active[0]   # a pool's first member; name a member with #<id> to pick one explicitly
        if ep.get('api') == 'product' or not ep.get('protocol'):
            raise ValueError(f"{entry.get('key')}#{ep.get('id')}: not a runnable endpoint ({ep.get('note') or ep.get('api')})")
        fields = {k: v for k, v in ep.items() if k not in ENDPOINT_META and v is not None}
        if ep['protocol'] == 'openai':
            fields['use_responses_api'] = ep.get('api') == 'responses'
        fields['display_name'] = entry['key']
        fields['registry_key'] = entry['key']
        fields['endpoint_id'] = ep['id']
        return cls.from_dict(fields)

    def resolve_api_key(self) -> Optional[str]:
        if self.api_key:
            return self.api_key
        if self.api_key_ref:
            return os.environ.get(self.api_key_ref)
        env_by_protocol = {'openai': 'OPENAI_API_KEY', 'anthropic': 'ANTHROPIC_API_KEY', 'gemini': 'GEMINI_API_KEY'}
        return os.environ.get(env_by_protocol[self.protocol])

    def resolved_use_responses_api(self) -> bool:
        if self.use_responses_api is not None:
            return self.use_responses_api
        if self.protocol != 'openai':
            return False
        if (self.base_url or '').startswith('https://api.openai.com'):
            return True
        m = self.model.lower()
        return 'deepseek-v4' in m or 'deepseek-flash' in m   # any other host: set use_responses_api explicitly

    def resolved_session_affinity(self) -> bool:
        if self.session_affinity is not None:
            return self.session_affinity
        return 'fireworks' in (self.base_url or '') + self.model

    def resolved_recover_cut_stream(self) -> bool:
        if self.recover_cut_stream is not None:
            return self.recover_cut_stream
        return '/deployments/' in self.model

    def compact_threshold_for(self, mask_trigger: int) -> int:
        """The provider's compaction point for a run whose context policy masks at `mask_trigger` (approx_tokens): an explicit
        `compact_threshold`, else the trigger itself (on the OpenAI rows the provider's count matches the visible estimate
        within a few percent); 0 = the endpoint does not compact."""
        if not self.server_compaction:
            return 0
        return self.compact_threshold or int(mask_trigger)

    def resolved_thought_summary_billed(self) -> bool:
        if self.thought_summary_billed is not None:
            return self.thought_summary_billed
        return self.model.startswith('gemini-3')

    def resolved_is_reasoning(self) -> bool:
        return self.is_reasoning if self.is_reasoning is not None else bool(self.effort)

    def record(self) -> dict:
        """Provenance record for results rows: never carries key material."""
        d = dataclasses.asdict(self)
        d.pop('api_key', None)
        d['use_responses_api'] = self.resolved_use_responses_api()
        return {k: v for k, v in d.items() if v not in (None, {}, '')}


@dataclasses.dataclass
class RunConfig:
    suite: str
    model: ModelConfig
    run_label: str
    out_dir: Path
    kubeconfig: Optional[str]
    sandbox_image: str
    task_ids: Optional[list[str]] = None
    max_tasks: Optional[int] = None
    concurrency: int = 1
    namespace: str = 'livebench'
    keep_sandbox: bool = False
    sandbox_url: Optional[str] = None      # attached mode (runner pod with a sandbox sidecar)
    sandbox_auth: Optional[str] = None
    # Diagnostic-only early stop for a multi-turn task. The runner still commits the boundary for
    # this completed turn, but does not advance to or send the following user message.
    stop_after_turn: Optional[int] = None
    # Run-level override of the sandbox pod's memory LIMIT (None = SandboxSpec's default). Suites may only move
    # requests (tests/suite_sandbox_requests_test.py): the limit is the OOM line a task runs against, so changing it is a
    # decision about the whole run, made on the command line and written into manifest.json, never a suite default.
    sandbox_memory_limit: Optional[str] = None
    # Explicit context ceiling for every task of the run, in approx_tokens units (loop.budget_for); None = each task's own
    # policy (the uniform default). Recorded in manifest.json, so results run under different ceilings are never mixed.
    context_ceiling: Optional[int] = None
    # livebench/harness/litellm_pin.check(): the installed litellm, the pin, and the --allow-unpinned-litellm reason when it is not the
    # pin. Recorded in manifest.json and in each row's provenance.
    litellm: Optional[dict] = None
    # The context policy's estimate counts each replayed Gemini turn at its reported tokens, with the window guard
    # (run.py --count-replayed-thoughts; loop.budget_for, ContextBudget.count_replayed_thoughts). Off by default; when on
    # the estimator version is recorded in manifest.json and in each row's provenance. Not a default.
    count_replayed_thoughts: bool = False
    # Recorded in a resumed task's provenance (run.py --resume --resume-reason).
    resume_reason: str = ''
    # A provider fault (an outage that outlives chat()'s retry budget, or the provider refusing our account) suspends
    # the task (sandbox + checkpoint kept, exit 75) instead of failing it; it is relaunched with --resume. On by default.
    suspend_on_provider_fault: bool = True
