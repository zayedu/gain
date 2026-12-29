import pytest

from examples.pulses import pulse
from gain.library import inspect


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("GAIN_HOME", str(tmp_path / "cache"))


@pytest.fixture
def pair(tmp_path):
    return inspect(pulse(tmp_path / "a.wav")), inspect(
        pulse(tmp_path / "b.flac", 126, hz=660, stereo=True)
    )
