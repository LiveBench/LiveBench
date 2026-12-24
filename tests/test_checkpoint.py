"""Keep coding checkpoints resumable when the grader sandbox is active."""
from __future__ import annotations

from types import SimpleNamespace

from livebench.harness import run as R
from livebench.harness.config import ModelConfig
from livebench.harness.sandbox.client import SandboxClient
from livebench.runners.coding import CodingSuite


def _bound(tmp_path):
    cfg = SimpleNamespace(model=ModelConfig(protocol='openai', model='m'), sandbox_image='img:1', sandbox_url=None)
    ckpt = R.Checkpointer(tmp_path, CodingSuite(), cfg)
    ctx = {'task_id': 't', 'out_dir': tmp_path, 'turn_index': 2, '_counter': 4,
           'sandbox': {'pod': 'task-pod'},
           'side_sandboxes': {'grader': 'grader-pod'},
           # What open_side_sandboxes puts in ctx: a live client the runner re-creates on every resume.
           '_side_sandboxes': {'grader': (SandboxClient('http://sandbox', 'auth'), 'grader-pod')}}
    ckpt.bind(ctx, SimpleNamespace(state=lambda: {'messages': [], 'turns_sent': 2}),
              SimpleNamespace(total_usage={'calls': 3, 'prompt_tokens': 17}))
    return ckpt, ctx


def test_coding_checkpoint_keeps_state_but_not_side_sandbox_handles(tmp_path):
    ckpt, ctx = _bound(tmp_path)
    ckpt.save()

    saved = R.load_checkpoint(tmp_path, ckpt.cfg)
    assert saved is not None
    restored = R._from_json(saved['ctx'])
    assert '_side_sandboxes' not in restored
    assert '_side_sandboxes' in ctx
    assert restored['side_sandboxes'] == {'grader': 'grader-pod'}
    assert restored['_counter'] == 4
    assert restored['turn_index'] == 2
    assert saved['pod'] == 'task-pod'
    assert saved['loop']['turns_sent'] == 2
    assert saved['usage']['calls'] == 3


def test_unsupported_suite_state_still_disables_checkpoint(tmp_path):
    ckpt, ctx = _bound(tmp_path)
    ctx['_driver'] = object()
    ckpt.save()

    assert not ckpt.enabled and not ckpt.path.exists()
    assert ctx['provenance']['checkpoint'].startswith('disabled: ')
