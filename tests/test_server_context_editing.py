"""ModelConfig.server_context_editing: the uniform context policy applied by the API instead of by editing the history.

Some Anthropic models bind every thinking block to the exact content before it. The policy's client-side edits (tool-result masking,
screenshot elision) made the next request a 400, and the reasoning-replay fallback then stripped all reasoning for the
rest of the run. In server mode nothing before the rail's cut is edited on the client; the
API is asked to clear what the client policy would have masked. These tests hold the two policies to the same decisions.
"""
from __future__ import annotations

import pytest

from livebench.harness.config import ModelConfig
from livebench.harness.llm import litellm_model
from livebench.harness.llm.litellm_model import LitellmModel, ToolCall
from livebench.harness.loop import (CLEAR_THINKING, CLEAR_TOOL_USES, ELIDED_STUB, IMAGE_ELIDED_STUB, MASK_KEEP_IMAGES, AgentLoop,
                          ContextBudget, approx_tokens, choose_server_edit, fold_screenshots)
from livebench.harness.tools.base import Tool, ToolResult

PNG = 'iVBORw0KGgo='
DEFAULT_BUDGET = ContextBudget().at(30_000)


class Turn:
    def __init__(self, cid, name):
        self.tool_calls = [ToolCall(id=cid, name=name, arguments={})]
        self.content, self.reasoning, self.usage, self.latency = '', None, {}, 0.0
        self.finish_reason = 'tool_calls'
        self.raw_message = {'role': 'assistant', 'content': '', 'thinking_blocks': [{'type': 'thinking', 'thinking': cid, 'signature': 's'}],
                            'tool_calls': [{'id': cid, 'type': 'function', 'function': {'name': name, 'arguments': '{}'}}]}


class Model:
    """Calls `script[i]` on request i, then stops. Records every request and the loop's rail cut at that moment."""

    def __init__(self, script):
        self.script, self.sent, self.cm, self.cuts, self.loop = script, [], [], [], None

    def chat(self, messages, tools, tool_choice=None, **kw):
        self.sent.append(messages)
        self.cm.append(kw.get('context_management'))
        self.cuts.append(self.loop._rail_cut)
        i = len(self.sent) - 1
        return Turn(f'call_{i:03d}', self.script[i] if i < len(self.script) else 'done')


class Read(Tool):
    name, description, parameters = 'read', 'big text output', []

    def run(self, params):
        return ToolResult(content='x' * 4000)


class Shoot(Tool):
    name, description, parameters = 'shoot', 'browser action with a screenshot', []

    def run(self, params):
        return ToolResult(content='clicked', image_b64=PNG)


class Done(Tool):
    name, description, parameters = 'done', 'terminal', []

    def run(self, params):
        return ToolResult(content='done', terminate=True)


def _run(script, server, budget=DEFAULT_BUDGET, images=False):
    model = Model(script)
    loop = AgentLoop(model, [Read(None, {}), Shoot(None, {}), Done(None, {})], 'sys', len(script) + 2, supports_images=images,
                     budget=budget, server_context_editing=server)
    loop._emit = lambda *a, **k: None
    model.loop = loop
    loop.run('task')
    return model, loop


def _server_cleared(sent, cm):
    """The tool_call ids the API clears for this request (oldest first among the non-excluded tools)."""
    edit = next((e for e in cm['edits'] if e['type'] == CLEAR_TOOL_USES), None)
    if edit is None:
        return set()
    eligible = [m for m in sent if m.get('role') == 'tool' and m.get('name') not in (edit.get('exclude_tools') or [])]
    return {m['tool_call_id'] for m in eligible[:len(eligible) - edit['keep']['value']]}


def test_text_suite_clears_exactly_what_the_client_policy_masks():
    script = ['read'] * 60
    # A budget whose masking starts long before the rail, so the comparison covers many masked requests.
    budget = ContextBudget(mask_trigger=10_000, ceiling=60_000, target=50_000)
    client, _ = _run(script, server=False, budget=budget)
    server, _ = _run(script, server=True, budget=budget)
    assert len(client.sent) == len(server.sent)
    # The two paths make the same decisions for as long as they send the same history: up to and including the server
    # path's first rail cut. From then on the server path's wire copy carries no thinking for the turns the cut kept
    # (the client path's does), and each policy is applied to the request it actually sends
    # (test_the_rail_measures_the_request_it_sends_after_a_cut).
    first_cut = next((i for i, c in enumerate(server.cuts) if c), len(server.sent))
    masked_any = False
    for i, (c_req, s_req, cm) in enumerate(zip(client.sent, server.sent, server.cm)):
        assert not any(m.get('content') == ELIDED_STUB for m in s_req)   # nothing masked on the wire
        assert cm['edits'][0] == {'type': CLEAR_THINKING, 'keep': 'all'}
        if i >= first_cut:
            continue
        client_masked = {m['tool_call_id'] for m in c_req if m.get('role') == 'tool' and m['content'] == ELIDED_STUB}
        masked_any |= bool(client_masked)
        assert _server_cleared(s_req, cm) == client_masked
        assert [m.get('tool_call_id') for m in c_req] == [m.get('tool_call_id') for m in s_req]   # same rail cut
    assert masked_any


def test_requests_only_append_between_rail_cuts():
    """The property preserved thinking needs: request N+1 starts with request N unchanged, unless the rail moved."""
    server, loop = _run(['read'] * 60, server=True)
    assert loop._rail_cut > 0, 'scenario should exercise the rail too'
    for i in range(1, len(server.sent)):
        if server.cuts[i] != server.cuts[i - 1]:
            continue
        prev, cur = server.sent[i - 1], server.sent[i]
        assert cur[:len(prev)] == prev, f'request {i} edited an earlier message'


def test_history_and_checkpoint_keep_full_content():
    server, loop = _run(['shoot'] * 20, server=True, images=True)
    carriers = [m for m in loop.messages if '_image_for' in m]
    assert len(carriers) == 20 and all(m['content'][1]['type'] == 'image_url' for m in carriers)
    assert '_image_for' in str(loop.state()['messages'])
    assert all('_image_for' not in m for req in server.sent for m in req)


def test_screenshots_fold_into_their_tool_results_and_clear_to_the_cap():
    server, _ = _run(['shoot'] * 20, server=True, images=True)
    last, cm = server.sent[-1], server.cm[-1]
    assert not any(m['role'] == 'user' and isinstance(m['content'], list) for m in last[2:])   # no carrier messages left
    shots = [m for m in last if m['role'] == 'tool' and isinstance(m['content'], list)]
    assert len(shots) == 20 and shots[0]['content'][0] == {'type': 'text', 'text': 'clicked'}
    edit = cm['edits'][1]
    assert edit['type'] == CLEAR_TOOL_USES and edit['keep'] == {'type': 'tool_uses', 'value': MASK_KEEP_IMAGES}
    assert len(_server_cleared(last, cm)) == 20 - MASK_KEEP_IMAGES


def test_screenshot_edit_excludes_text_only_tools():
    script = ['read', 'shoot'] * 15
    server, _ = _run(script, server=True, images=True, budget=ContextBudget())   # no text masking at this size
    edit = server.cm[-1]['edits'][1]
    assert edit['exclude_tools'] == ['read'] and edit['keep']['value'] == MASK_KEEP_IMAGES


def test_orphan_carrier_is_sent_as_the_client_policy_sends_it():
    msgs = [{'role': 'system', 'content': 's'}, {'role': 'user', '_image_for': 'gone', 'content': [
        {'type': 'text', 'text': 'Screenshot after the action above:'}, {'type': 'image_url', 'image_url': {'url': 'data:,'}}]}]
    stub = {**msgs[1], 'content': [{'type': 'text', 'text': IMAGE_ELIDED_STUB}]}
    assert fold_screenshots(msgs, {'gone': stub})[1] is stub


def test_no_tool_results_means_no_clear_edit():
    edit = choose_server_edit([{'role': 'system', 'content': 's'}, {'role': 'user', 'content': 'u'}], set(), set())
    assert edit.context_management() == {'edits': [{'type': CLEAR_THINKING, 'keep': 'all'}]}


def test_client_mode_requests_are_unchanged():
    client, _ = _run(['read'] * 60, server=False)
    assert all(cm is None for cm in client.cm)


def _cfg(**kw):
    return ModelConfig(display_name='f', protocol='anthropic', model='anthropic/claude-example', effort='max', api_key='k',
                       adaptive_thinking=True, **kw)


def test_rail_cut_strips_the_kept_turns_thinking_and_later_turns_keep_theirs():
    """After a rail cut every thinking block the request still carries was signed against the removed prefix: the API
    would drop them all, and the model's next turns then refused. The wire copy strips the
    thinking of the assistant turns that existed at the cut; turns produced after it keep theirs."""
    model, loop = _run(['read'] * 60 + ['done'], server=True, budget=ContextBudget().at(30_000))
    cuts = [i for i, c in enumerate(model.cuts) if i and c > model.cuts[i - 1]]
    assert cuts, 'the script never reached the rail'
    k = cuts[0]
    assert all('thinking_blocks' in m for sent in model.sent[:k] for m in sent if m.get('role') == 'assistant')
    after = model.sent[k]
    stripped = [m for m in after if m.get('role') == 'assistant' and 'thinking_blocks' not in m]
    kept = [m for m in after if m.get('role') == 'assistant' and 'thinking_blocks' in m]
    assert stripped and not kept                      # at the cut, every kept turn existed before it
    later = model.sent[k + 2]
    assert [m for m in later if m.get('role') == 'assistant' and 'thinking_blocks' in m]       # new turns keep theirs
    assert [m for m in later if m.get('role') == 'assistant' and 'thinking_blocks' not in m]   # the old ones stay stripped
    assert loop.messages[-2].get('thinking_blocks')   # the history itself is untouched
    st = loop.state()
    assert st['rail_strip'] == loop._rail_strip > 0
    fresh = AgentLoop(model, [Read(None, {}), Shoot(None, {}), Done(None, {})], 'sys', 70, budget=ContextBudget().at(30_000), server_context_editing=True)
    fresh.restore(st)
    assert fresh._rail_strip == loop._rail_strip


class ThinkingTurn(Turn):
    """A turn whose thinking block is as heavy as a real one (a long signature), so stripping it changes the request's size."""

    def __init__(self, cid, name):
        super().__init__(cid, name)
        blocks = [{'type': 'thinking', 'thinking': cid, 'signature': 's' * 6000}]
        # as litellm returns it: the same blocks again under provider_specific_fields
        self.raw_message = {**self.raw_message, 'thinking_blocks': blocks, 'provider_specific_fields': {'citations': None, 'thinking_blocks': blocks}}


class ThinkingModel(Model):
    def chat(self, messages, tools, tool_choice=None, **kw):
        turn = super().chat(messages, tools, tool_choice=tool_choice, **kw)
        return ThinkingTurn(turn.tool_calls[0].id, turn.tool_calls[0].name)


def test_the_rail_measures_the_request_it_sends_after_a_cut():
    """After a rail cut the wire copy carries no thinking for the turns that existed at the cut, but the history does. The
    rail measured the history, so it kept firing on thinking that was no longer sent: every later cut came while the real
    request was far under the ceiling and left it at a fraction of the one before. The rail must fire only when the request that would go out is
    over the ceiling, and a cut must leave it near the target, as on the client path."""
    budget = ContextBudget().at(30_000)
    model = ThinkingModel(['read'] * 150 + ['done'])
    loop = AgentLoop(model, [Read(None, {}), Shoot(None, {}), Done(None, {})], 'sys', 160, budget=budget, server_context_editing=True)
    loop._emit = lambda *a, **k: None
    model.loop = loop
    loop.run('task')
    def policy_view(k):
        """Request k as the policy measures it: what is sent, with the tool results the API is asked to clear as stubs."""
        cleared = _server_cleared(model.sent[k], model.cm[k])
        return [{**m, 'content': ELIDED_STUB} if m.get('role') == 'tool' and m['tool_call_id'] in cleared else m for m in model.sent[k]]

    def on_the_wire(m):
        """The Anthropic request is built from the top-level thinking_blocks alone: a turn without them sends no thinking,
        whatever provider_specific_fields still holds."""
        if m.get('role') != 'assistant' or 'thinking_blocks' in m or 'provider_specific_fields' not in m:
            return m
        return {x: v for x, v in m.items() if x != 'provider_specific_fields'}

    def size(k):
        return approx_tokens([on_the_wire(m) for m in policy_view(k)], budget.count_replayed_thoughts)

    def size_without_thinking(k):
        return approx_tokens([{x: v for x, v in m.items() if x not in ('thinking_blocks', 'provider_specific_fields')} for m in policy_view(k)],
                             budget.count_replayed_thoughts)

    cuts = [i for i, c in enumerate(model.cuts) if i and c > model.cuts[i - 1]]
    assert len(cuts) >= 2, 'the script must reach the rail more than once'
    assert all(size(k) <= budget.ceiling for k in range(len(model.sent)))
    for k in cuts:
        # the request before a cut was close to the ceiling: the rail did not fire on thinking that was no longer sent
        assert size(k - 1) > 0.85 * budget.ceiling, (k, size(k - 1), budget.ceiling)
        # the cut took no more than it had to: the request is near the target, or near all there was once the thinking
        # the cut invalidates is gone
        assert size(k) > 0.85 * min(budget.target, size_without_thinking(k - 1)), (k, size(k), size_without_thinking(k - 1))

def test_wire_kwargs_carry_drop_block_and_beta(monkeypatch):
    seen = {}

    def completion(**kw):
        seen.update(kw)
        raise RuntimeError('stop')

    monkeypatch.setattr(litellm_model.litellm, 'completion', completion)
    model = LitellmModel(_cfg(server_context_editing=True))
    model.max_retries = 1
    cm = {'edits': [{'type': CLEAR_THINKING, 'keep': 'all'}]}
    with pytest.raises(Exception):
        model.chat([{'role': 'system', 'content': 's'}, {'role': 'user', 'content': 'u'}], [], context_management=cm)
    assert seen['context_management'] == cm
    assert seen['thinking']['block_binding'] == {'prefix_mismatch_behavior': 'drop_block'}
    assert 'thinking-binding-controls-2026-08-01' in seen['extra_headers']['anthropic-beta']


def test_flag_needs_anthropic_adaptive_thinking():
    with pytest.raises(ValueError):
        ModelConfig(display_name='f', protocol='openai', model='openai/x', server_context_editing=True)
    with pytest.raises(ValueError):
        ModelConfig(display_name='f', protocol='anthropic', model='anthropic/x', server_context_editing=True)
