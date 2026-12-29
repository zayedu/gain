import pytest

from gain.policy import State, candidates, shortlist
from gain.rewards import aggregate, evaluate


def test_components(pair):
    a, b = pair
    s = State({a.id: a, b.id: b}, [a.id], 0, 123, 60, 60, "", "rise")
    acts = shortlist(s, candidates(s))
    results = [evaluate(s, act) for act in acts]
    assert all(0 <= r.value <= 1 for r in results)
    assert {r.components["downbeat"] for r in results} == {1}
    assert len({r.components["bass"] for r in results}) > 1
    assert evaluate(s, acts[0].model_copy(update={"track_id": a.id})).value == -1
    assert evaluate(s, acts[0], True).metrics["peak"] <= 0.951
    assert aggregate({"foo": 0.5}, {"foo": 2}) == 0.5
    with pytest.raises(ValueError):
        aggregate({"foo": 0.5}, {"foo": -1})


def test_simulation_tracks_rendered_loudness_and_bass(pair):
    a, b = pair
    s = State({a.id: a, b.id: b}, [a.id], 0, 123, 60, 60, "", "rise")
    for act in shortlist(s, candidates(s)):
        fast, slow = evaluate(s, act).metrics, evaluate(s, act, True).metrics
        assert fast["loudness_delta_lu"] == pytest.approx(slow["loudness_delta_lu"], abs=2)
        assert fast["bass_buildup_db"] == pytest.approx(slow["bass_buildup_db"], abs=3)
