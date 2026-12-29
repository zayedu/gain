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
