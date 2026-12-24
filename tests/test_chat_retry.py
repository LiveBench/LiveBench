"""Preserve the last provider exception when a compatibility resend runs out of attempts."""

import pytest

from livebench.harness import litellm_pin
from livebench.harness.config import ModelConfig
from livebench.harness.llm import litellm_model as LM


class ToolChoiceError(Exception):
    status_code = 400


class Unavailable(Exception):
    status_code = 503


@pytest.mark.parametrize(('attempts', 'transient', 'choices'), [
    (1, False, ['none']),
    (2, False, ['none', 'auto']),
    (2, True, ['none', 'none']),
])
def test_tool_choice_resend_raises_last_error(monkeypatch, attempts, transient, choices):
    monkeypatch.setenv(litellm_pin.OVERRIDE_ENV, 'unit test, no model call reaches a provider')
    model = LM.LitellmModel(ModelConfig(protocol='openai', model='m', api_key='not-a-key'), max_retries=attempts)
    seen = []
    errors = []

    def completion(**kw):
        seen.append(kw.get('tool_choice'))
        if transient and len(seen) == 1:
            raise Unavailable()
        errors.append(ToolChoiceError("Invalid value for 'tool_choice': this model supports only 'auto'"))
        raise errors[-1]

    monkeypatch.setattr(LM.litellm, 'completion', completion)
    monkeypatch.setattr(LM.time, 'sleep', lambda _: None)
    with pytest.raises(ToolChoiceError) as caught:
        model.chat([{'role': 'user', 'content': 'hi'}], [{'type': 'function', 'function': {'name': 'stop'}}],
                   tool_choice='none')

    assert caught.value is errors[-1]
    assert seen == choices
