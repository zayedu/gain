import random

import numpy as np
import pytest

from gain.analysis import loudness
from gain.data import load
from gain.environment import situations
from gain.preferences import VOTES, app, comparison, preferences, vote
from gain.transitions import SR


def test_comparison(pair, tmp_path):
    s = next(situations({t.id: t for t in pair}))
    rng = random.Random(5)
    result = next(
        x for _ in range(10) if (x := comparison(s, rng, ["heuristic", "random"], {}, "train"))
    )
    record, clips = result
    assert abs(loudness(clips[0], SR) - loudness(clips[1], SR)) < 0.1
    assert not np.array_equal(*clips)
    for choice in VOTES:
        vote(record, choice, tmp_path / "votes.jsonl")
    rows = load(tmp_path / "votes.jsonl")
    assert preferences(rows, tmp_path / "pairs.jsonl") == {"exported": 2, "excluded": 2}
    a, b = load(tmp_path / "pairs.jsonl")
    assert a["chosen"] == b["rejected"]


def test_interface(tmp_path):
    pytest.importorskip("gradio")
    ui = app([], ["random", "heuristic"], {}, tmp_path / "feedback", "test", 0)
    assert ui.title == "Gain listening test"
