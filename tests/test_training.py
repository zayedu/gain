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


def test_truncated_validation_is_counted_without_parsing(monkeypatch):
    from concurrent.futures import Future

    from gain.inkling import MAX_REPLY, Budget
    from gain.training import validate, workload

    r = renderer(FREE)
    rows = [{"observation": {"actions": []}}]
    assert workload("sft", [], r, 1, rows)[1] == 2 * MAX_REPLY
    # Supply only a length termination. Parsing an incomplete response would
    # confound a generation limit with an invalid decision.
    future = Future()
    future.set_result(None)
    client = SimpleNamespace(save_weights_and_get_sampling_client=lambda: future)
    cut = SimpleNamespace(stop_reason="length", tokens=[0] * MAX_REPLY)
    monkeypatch.setattr("gain.training.submit", lambda *args, **kwargs: None)
    monkeypatch.setattr("gain.training.collect", lambda *args: [cut])
    monkeypatch.setattr("gain.training.reply", lambda *_: pytest.fail("parsed truncated text"))
    scores, cases = validate(client, r, rows, Budget(), 0)
    assert scores["truncated"] == len(cases) == 1
    assert scores["reply_tokens"] == MAX_REPLY
    assert scores["legal"] == scores["structured"] == 0


def test_rollout_requests_distinct_seeds(monkeypatch):
    from concurrent.futures import Future

    from gain import rl
    from gain.inkling import Budget

    class Submitted(Exception):
        pass

    def collect(*_):
        raise Submitted

    seeds = []
    future = Future()
    future.set_result(None)
    client = SimpleNamespace(save_weights_and_get_sampling_client=lambda: future)
    monkeypatch.setattr(rl, "episode", lambda *_: None)
    monkeypatch.setattr(rl, "submit", lambda *args, **_: seeds.append(args[4]))
    monkeypatch.setattr(rl, "collect", collect)
    row = {"observation": {"actions": []}}
    for step in (0, 1):
        with pytest.raises(Submitted):
            rl.rollout(client, renderer(FREE), [row, row], Budget(), 4, step, False)
    assert len(set(seeds)) == len(seeds) == 16
