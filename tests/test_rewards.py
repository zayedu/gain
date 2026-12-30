from dataclasses import replace

import pytest

from gain.policy import State, candidates, landings, shortlist
from gain.rewards import WEIGHTS, aggregate, bass_changes, early_taste, evaluate
from gain.transitions import transition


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
    # Unmeasured alignment stays out of the reward.
    assert all("beat" not in r.components for r in results)
    known = results[0].components
    assert aggregate(known | {"beat": 0.0}) < aggregate(known) <= aggregate(known | {"beat": 1.0})
    assert aggregate({"foo": 0.5}, {"foo": 2}) == 0.5
    with pytest.raises(ValueError):
        aggregate({"foo": 0.5}, {"foo": -1})


def test_options_include_landing_on_a_section_change(pair):
    a, b = pair
    # The new song changes only at bar 12, so an eight-bar blend must enter at bar 4.
    energy = [0.3 if i < 12 else 0.9 for i in range(b.bars)]
    flat = [[1 / 3] * 3] * b.bars
    b = replace(b, energy=energy, bands=flat, flux=[0.1] * b.bars, mix_in=[0])
    assert landings(b)[8] == [4] and landings(b)[16] == []
    s = State({a.id: a, b.id: b}, [a.id], 0, 123, 60, 60, "", "rise")
    acts = shortlist(s, candidates(s))
    assert any((x.incoming_bar, x.transition_bars) in {(4, 8), (8, 4)} for x in acts)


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


def test_an_audible_fault_outweighs_good_parts():
    good = dict.fromkeys(WEIGHTS, 1.0)
    assert aggregate(good) == 1
    assert aggregate(good | {"beat": 0.0}) < 0.5
    assert aggregate(good | {"stretch": 0.0}) > 0.9


def test_taste_rewards_hearing_the_next_song_before_the_bass_swap(pair):
    a, b = pair
    swap, tease = (early_taste(a, b, transition(a, b, 8, x)) for x in ("bass_swap", "tease"))
    assert 0 <= swap < tease <= 1
