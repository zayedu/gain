import numpy as np
import soundfile as sf

from gain.playback import BLOCK, Player, play
from gain.sets import plan, render


def test_controls(pair, tmp_path):
    p = plan({t.id: t for t in pair}, 40)
    player = Player(p)
    out = np.empty((BLOCK, 2), dtype="float32")
    player.callback(out, BLOCK, None, None)
    assert player.underruns == 1
    render(p, tmp_path / "mix.wav")
    with sf.SoundFile(tmp_path / "mix.wav") as f:
        player.fill(f)
        player.command("pause", f)
        player.callback(out, BLOCK, None, None)
        assert not np.any(out)
        player.command("play", f)
        player.callback(out, BLOCK, None, None)
        assert np.any(out)
        player.command("skip", f)
        assert player.position == p.starts[1] and player.status()["upcoming"] is None
    status = play(p, True)
    assert status["underruns"] == 0 and status["played_s"] == 40
