import pytest
import soundfile as sf

from examples.pulses import pulse
from gain.cli import parser, run
from gain.transitions import SR


def test_commands(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "library"
    folder.mkdir()
    for i in range(3):
        pulse(folder / f"{i}.wav", 120, 16, 330 + 50 * i)

    def cli(*args):
        return run(parser().parse_args(args))

    assert len(cli("analyze", "library")) == len(cli("library")) == 3
    assert cli("inspect", "library/0.wav")["bars"] == 16
    assert cli("transition", "library/0.wav", "library/1.wav", "--bars", "4")["seconds"] == 8
    result = cli("mix", "library", "--duration", "1m")
    assert result["seconds"] == 60
    cli("render", "set.json", "--output", "second.wav")
    assert sf.info("second.wav").frames == 60 * SR
    assert cli("evaluate", "--library", "library") == cli("compare")
    monkeypatch.delenv("TINKER_API_KEY", raising=False)
    with pytest.raises(ValueError, match="TINKER_API_KEY"):
        cli("mix", "library", "--policy", "inkling")
    with pytest.raises(ValueError, match="Paid model"):
        cli("mix", "library", "--policy", "inkling", "--model", "thinkingmachines/Inkling-Small")
