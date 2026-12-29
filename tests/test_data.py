import json

import pytest

from examples.pulses import pulse
from gain.data import (
    best,
    demonstrations,
    disjoint,
    episode,
    imported,
    load,
    measure,
    prepare,
    restore,
    split,
    validate,
)
from gain.environment import Episode
from gain.transitions import Action


def test_roundtrip(pair):
    row = next(demonstrations({t.id: t for t in pair}))
    assert (
        restore(validate(json.loads(json.dumps(row)))).current.id
        == row["observation"]["current"]["id"]
    )
    with pytest.raises(ValueError, match="Missing candidate"):
        validate(row | {"tracks": row["tracks"][:1]})


def test_splits():
    rows = [{"tracks": [i], "mix": i} for i in "abcdef"]
    rows += [{"tracks": ["a", "b"]}, {"tracks": ["b", "c"]}, {"tracks": ["d"], "mix": "e"}]
    parts = split(rows)
    assert all(parts.values())
    disjoint(*parts.values())
    with pytest.raises(ValueError, match="leakage"):
        disjoint(rows[:1], rows[6:])


def test_import(tmp_path):
    path = tmp_path / "data.json"
    path.write_text('[{"id":"m","tracklist":[{"id":"a"},{"id":null},{"id":"b"}]}]')
    assert list(imported(path, "djmix"))[0]["tracks"] == ["a", "b"]
    path.write_text('[{"track_id":"x","mix_id":"m","mixin_time_track":0}]')
    assert list(imported(path, "raveform"))[0]["source"] == "estimated"


def test_raveform_human_beats(tmp_path):
    path = tmp_path / "0019.ABC.beat.csv"
    path.write_text("time,downbeat,section\n0.2,1,intro\n0.7,2,intro\n")
    [row] = imported(path, "raveform")
    assert row["source"] == "human" and row["tracks"] == ["ABC"]
    path = tmp_path / "segments.json"
    path.write_text('[{"id":"ABC","sections":[{"start":0,"end":8,"name":"intro"}]}]')
    [row] = imported(path, "raveform")
    assert row["source"] == "human" and row["license"] == "CC-BY-4.0"


def test_measured_rewards_replay_without_audio(pair):
    row = next(demonstrations({t.id: t for t in pair}))
    live = episode(row, rendered=True)
    row = validate(measure(row)) | {"paths": {}}
    replay = episode(row)
    for action in replay.actions:
        expected = Episode(live.state, 1, True).step(action)[0].value
        assert replay.step(action)[0].value == pytest.approx(expected)
    assert replay.step(None)[0].value == -1
    top = max(r["value"] for r in row["rewards"])
    assert replay.step(Action(**best(row)["answer"]))[0].value == top
    with pytest.raises(ValueError, match="one measured reward"):
        validate(row | {"rewards": row["rewards"][:1]})


def test_prepare_keeps_artists_together(tmp_path):
    music = tmp_path / "music"
    music.mkdir()
    listing = []
    for i in range(8):
        pulse(music / f"{i}.wav", 120 + i % 4, hz=300 + 40 * i)
        listing.append({"file_name": f"{i}.wav", "artist": f"artist {i // 2}"})
    (music / "metadata.jsonl").write_text("\n".join(map(json.dumps, listing)))
    prepare(music, tmp_path / "out", 0, extra=2)
    parts = [load(tmp_path / "out" / f"{x}.jsonl") for x in ("train", "validation", "test")]
    disjoint(*parts)
    assert all(row["artists"] for part in parts for row in part)
    assert all(row["cluster"].startswith("artist") for part in parts for row in part)
    # Extra situations change the remaining time and energy target, so they are not copies.
    states = [json.dumps(row["observation"], sort_keys=True) for part in parts for row in part]
    assert len(set(states)) == len(states) > 8
    assert all(restore(row) for row in parts[0])
