import numpy as np
import pytest
import soundfile as sf

from examples.pulses import pulse
from gain.library import inspect, library, scan


@pytest.mark.parametrize("bpm", [110, 115, 120, 126, 132, 140])
def test_grid(tmp_path, bpm):
    track = inspect(pulse(tmp_path / "a.wav", bpm))
    assert track.bpm == pytest.approx(bpm, abs=0.04)
    assert track.time(0) == pytest.approx(0.1, abs=0.01)
    assert track.time(8) == pytest.approx(0.1 + 8 * 240 / bpm, abs=0.02)
    assert track.bars == 16
    assert np.allclose(np.sum(track.bands, axis=1), 1)


def test_cache(tmp_path, monkeypatch):
    path = pulse(tmp_path / "file.wav")
    original = inspect(path)
    with monkeypatch.context() as patch:
        patch.setattr("gain.library.analyze", lambda *_: pytest.fail("cache miss"))
        assert inspect(path) == original
    pulse(path, 128)
    assert scan(tmp_path).keys() != {original.id}
    assert library()[0].bpm == pytest.approx(128, abs=0.04)


def test_unusable(tmp_path):
    path = tmp_path / "empty.wav"
    sf.write(path, np.zeros(160000), 16000)
    track = inspect(path)
    assert not track.bars and track.lufs is None
    assert not inspect(pulse(path, bars=1)).bars
    other = tmp_path / "bad.txt"
    other.touch()
    with pytest.raises(ValueError, match="Unsupported"):
        inspect(other)


def test_metadata(pair):
    from dataclasses import replace

    for bad in [
        {"bpm": 0.0},
        {"sample_rate": 0},
        {"lufs": float("nan")},
        {"duration": 1.0},
        {"key_confidence": float("inf")},
    ]:
        with pytest.raises(ValueError):
            replace(pair[0], **bad)


@pytest.mark.parametrize("pulses_per_beat", [0.5, 2])
def test_octave_errors(pulses_per_beat):
    from gain.analysis import fit_grid

    y = np.zeros(48 * 8000)
    y[:: round(4000 / pulses_per_beat)] = 1
    assert fit_grid(y)[0] == pytest.approx(120, abs=0.05)


def test_cache_version(tmp_path, monkeypatch):
    path = pulse(tmp_path / "file.wav")
    inspect(path)
    monkeypatch.setattr("gain.library.VERSION", 999)

    def fail(*args):
        raise ValueError("new analysis")

    monkeypatch.setattr("gain.library.analyze", fail)
    with pytest.raises(ValueError, match="new analysis"):
        inspect(path)


def test_mp3_when_available(tmp_path):
    if "MP3" not in sf.available_formats():
        pytest.skip("libsndfile lacks MP3")
    path = pulse(tmp_path / "track.mp3")
    assert inspect(path).bpm == pytest.approx(120, abs=0.2)
