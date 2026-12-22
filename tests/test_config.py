import json

import pytest

from livebench.harness.config import ModelConfig


def test_inline_config_keeps_hash_in_string():
    model = ModelConfig.load('  {"protocol":"openai","model":"local","display_name":"run #2"}')
    assert model.display_name == 'run #2'


def test_inline_registry_endpoint_selector(tmp_path):
    entry = {'key': 'local', 'endpoints': [
        {'id': 'current', 'protocol': 'openai', 'model': 'new'},
        {'id': 'old', 'protocol': 'openai', 'model': 'old', 'status': 'deprecated', 'note': 'trial #1'},
    ]}
    text = json.dumps(entry)
    path = tmp_path / 'registry.json'
    path.write_text(text)
    assert ModelConfig.load(text + '#old') == ModelConfig.load(f'{path}#old')
    assert ModelConfig.load(text).model == 'new'
    with pytest.raises(json.JSONDecodeError):
        ModelConfig.load(text + ' trailing data')
