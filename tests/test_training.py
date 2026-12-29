from types import SimpleNamespace

import pytest

from gain.inkling import FREE, messages, prompt, renderer, reply
from gain.rl import training_batch
from gain.training import datum

pytest.importorskip("tinker_cookbook")


def test_official_renderer_and_advantages():
    r = renderer(FREE)
    obs = {"actions": []}
    d = datum(r, obs, {"outgoing_bar": 4})
    w = d.loss_fn_inputs["weights"].data
    assert 0 < sum(w) < len(w) and w[-1] == 1
    context, parser = prompt(r, messages(obs))
    tokens = d.loss_fn_inputs["target_tokens"].data[context.length - 1 :]
    assert "outgoing_bar" in reply(parser, tokens)
    seq = SimpleNamespace(
        tokens=tokens, logprobs=[-1.0] * len(tokens), sequence_id=None, stop_reason="stop"
    )
    assert training_batch([[(context, seq, 0.0)], [(context, seq, 0.0)]]) == []
    batch = training_batch([[(context, seq, 0.0)], [(context, seq, 1.0)]])
    assert [d.loss_fn_inputs["advantages"].data[-1] for d in batch] == [-0.5, 0.5]
    assert batch[0].loss_fn_inputs["advantages"].data[0] == 0
    multistep = training_batch([[(context, seq, 0.5), (context, seq, 1.0)], [(context, seq, -1.0)]])
    assert len(multistep) == 3
    assert multistep[0].loss_fn_inputs["advantages"].data[-1] == 1.25


def test_dpo_gradient():
    import torch

    from gain.dpo import objective

    r = renderer(FREE)
    batch = [datum(r, {"actions": []}, {"outgoing_bar": i}) for i in (1, 2)]
    policy = [torch.zeros(d.model_input.length, requires_grad=True) for d in batch]
    loss, metrics = objective(batch, policy, [p.detach() for p in policy])
    loss.backward()
    assert metrics["dpo_loss"] == pytest.approx(0.693147, abs=0.0001)
    assert policy[0].grad[-1] < 0 < policy[1].grad[-1]
    assert policy[0].grad[0] == 0


def test_native_encoding(pair):
    from gain.audio_prompt import audio_messages
    from gain.environment import Episode, situations
    from gain.inkling import SMALL

    s = next(situations({t.id: t for t in pair}))
    actions = Episode(s).actions[:1]
    with pytest.raises(ValueError):
        audio_messages(s, actions, "audio", FREE)
    context, _ = prompt(renderer(SMALL), audio_messages(s, actions, "both", SMALL))
    import tinker

    assert sum(isinstance(c, tinker.DmelChunk) for c in context.chunks) == 2
