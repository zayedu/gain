import json

import pytest

from gain.data import demonstrations, disjoint, imported, restore, split, validate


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
