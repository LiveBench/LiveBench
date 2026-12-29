"""Tool argument errors should reach the model without ending the task."""

import json

import pytest
from litellm import ModelResponse

from livebench.harness.config import ModelConfig
from livebench.harness.llm.litellm_model import LitellmModel
from livebench.harness.loop import AgentLoop
from livebench.harness.tools.base import Tool, ToolResult


class Probe(Tool):
    name = 'probe'

    def run(self, args):
        return ToolResult(content='ok')


@pytest.mark.parametrize('raw', ['null', 'false', '3', '[]', '"text"', '{"truncated":'])
def test_invalid_arguments_return_a_tool_error_and_replay_as_an_object(raw):
    model = LitellmModel(ModelConfig(display_name='test', protocol='openai', model='openai/test', api_key='test'))
    loop = AgentLoop(model, [Probe(None)], system_prompt='', iteration_limit=2)
    calls = [{'id': str(i), 'type': 'function', 'function': {'name': 'probe', 'arguments': args}}
             for i, args in enumerate([raw, '{}'])]
    response = ModelResponse(choices=[{'message': {'role': 'assistant', 'content': '', 'tool_calls': calls},
                                       'finish_reason': 'tool_calls', 'index': 0}])

    turn = model._parse(response, latency=0)
    bad, good = turn.tool_calls
    assert loop._run_tool(bad).content.startswith('Error:')
    assert loop._run_tool(good).content == 'ok'
    assert bad.raw_arguments == raw
    replay, valid = turn.raw_message['tool_calls']
    assert json.loads(replay['function']['arguments']) == {'__malformed_json__': raw}
    assert valid['function']['arguments'] == '{}'
