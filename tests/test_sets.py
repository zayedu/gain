import pytest
import soundfile as sf

from examples.pulses import pulse
from gain.library import scan
from gain.sets import Plan, plan, render
from gain.transitions import SR


def test_end_to_end(tmp_path):
    for i in range(3):
        pulse(tmp_path / f"{i}.wav", 120, 16, 220 + i * 110)
    tracks = scan(tmp_path)
    p = plan(tracks, 66, "building energy")
    assert len(p.tracks) == 3 and p.curve == "rise"
    assert len(set(t.id for t in p.tracks)) == 3
    path = tmp_path / "set.wav"
    render(p, path, True)
    saved = Plan.model_validate_json(path.with_suffix(".json").read_text())
    render(saved, tmp_path / "copy.wav")
    assert path.read_bytes() == (tmp_path / "copy.wav").read_bytes()
    info = sf.info(path)
    assert info.frames == 66 * SR and info.channels == 2
    pulse(tmp_path / "0.wav", 130)
    with pytest.raises(ValueError, match="changed"):
        saved.verify()
    with pytest.raises(ValueError, match="without repeats"):
        plan(tracks, 1000)
