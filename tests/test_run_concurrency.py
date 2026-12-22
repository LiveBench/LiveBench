from unittest.mock import Mock

import pytest

from livebench.harness import run
from livebench.harness.config import ModelConfig
from livebench.harness.llm import litellm_model
from livebench.runners import quiz


@pytest.mark.parametrize('workers', [0, -1])
def test_quiz_rejects_invalid_concurrency_before_writing_a_run(tmp_path, monkeypatch, workers):
    model = ModelConfig(protocol='openai', model='scripted')
    monkeypatch.setattr(quiz.litellm_pin, 'check', Mock(return_value={}))
    client = Mock()
    monkeypatch.setattr(litellm_model, 'LitellmModel', client)
    destination = tmp_path / 'run'

    with pytest.raises(ValueError, match='concurrency must be at least 1'):
        quiz.run_quiz(model, quiz.QuizSuite('reasoning'), [], destination, 'label', concurrency=workers)

    assert not destination.exists()
    client.assert_not_called()


@pytest.mark.parametrize('main, options', [(run.main, ['--suite', 'demo', '--docker']),
                                          (quiz.main, ['--suite', 'reasoning'])])
def test_cli_rejects_zero_concurrency_before_loading_model(tmp_path, monkeypatch, capsys, main, options):
    load = Mock(side_effect=AssertionError('an invalid command must fail before loading the model'))
    monkeypatch.setattr(ModelConfig, 'load', load)

    with pytest.raises(SystemExit) as error:
        main([*options, '--model', 'unused', '--out', str(tmp_path / 'out'), '--concurrency', '0'])

    assert error.value.code == 2
    assert '--concurrency must be at least 1' in capsys.readouterr().err
    assert not (tmp_path / 'out').exists()
    load.assert_not_called()
