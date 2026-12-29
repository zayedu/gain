import pytest

from gain.policy import State, candidates, shortlist
from gain.rewards import aggregate, bass_changes, evaluate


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
    # Unmeasured alignment is unknown, not perfect.
    assert {r.components["beat"] for r in results} == {0.5}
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


def test_bass_changes_compare_the_mix_with_its_songs():
    flat = [1, 1, 1, 1]
    assert bass_changes(flat, flat, flat) == pytest.approx((0, 0), abs=1e-4)
    assert bass_changes([1, 2, 1, 1], flat, flat)[0] == pytest.approx(3.01, abs=0.01)
    assert bass_changes([1, 0.25, 1, 1], flat, flat)[1] == pytest.approx(6.02, abs=0.01)
    # A break written into the incoming song is not a mixing fault.
    assert max(bass_changes([1, 1, 0.01, 1], flat, [1, 1, 0.01, 1])) <= 1e-4
