import pytest

from gain.environment import Episode, situations
from gain.inkling import MINI, Budget, parse_action


def test_boundaries(pair):
    s = next(situations({t.id: t for t in pair}))
    env = Episode(s, 3)
    options = env.actions
    assert parse_action(options[0].model_dump_json(), options) == options[0]
    for bad in [
        "bad text",
        "{}",
        options[0].model_copy(update={"target_bpm": 111.0}).model_dump_json(),
    ]:
        with pytest.raises(ValueError):
            parse_action(bad, options)
    assert Episode(s).step(None)[0].value == -1
    reward, done = env.step(options[0])
    assert reward.value > 0 and done and env.observe() is None
    with pytest.raises(ValueError):
        env.step(options[0])


def test_spending():
    with pytest.raises(ValueError):
        Budget(MINI)
    budget = Budget(MINI, True, 0.001)
    with pytest.raises(ValueError):
        budget.reserve(train=10000)
    assert budget.spent == 0


def test_multistep(tmp_path):
    from examples.pulses import pulse
    from gain.library import scan

    for i in range(3):
        pulse(tmp_path / f"{i}.flac", 120, 16, 330 + i * 10)
    state = next(situations(scan(tmp_path)))
    state.remaining = state.duration = 100
    env = Episode(state, limit=2)
    act = min(env.actions, key=lambda a: a.incoming_bar + a.transition_bars)
    _, done = env.step(act)
    assert not done and all(a.track_id not in env.state.history for a in env.actions)
    assert env.step(env.actions[0])[1]
