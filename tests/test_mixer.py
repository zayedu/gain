import numpy as np
import pytest
from pydantic import ValidationError

from gain.mixer import kick_offset, measure_alignment, read, render_transition
from gain.transitions import (
    SR,
    STYLES,
    Action,
    crossfade,
    eq,
    filtered,
    protect,
    samples,
    transition,
)


@pytest.mark.parametrize("style", STYLES)
def test_render(pair, style):
    a, b = pair
    act = transition(a, b, 8, style)
    x, report = render_transition(a, b, act)
    assert x.shape == (round(SR * 8 * 240 / 123), 2)
    assert 0 < report["peak"] <= 0.951
    assert report["beat_error_ms"] < 20
    assert np.array_equal(x, render_transition(a, b, act)[0])
    assert x.dtype == np.float32


def test_pitch(pair):
    a, _ = pair
    n = samples(4, 126)
    x = read(a, 0, 126, n)
    freq = np.argmax(abs(np.fft.rfft(x[:, 0]))) * SR / n
    assert freq == pytest.approx(440, abs=1)


def test_filters(pair):
    act = transition(*pair, 4, "crossfade")
    x = np.ones((act.frames, 2), np.float32)
    y = crossfade(x, x * 0, act)
    assert np.allclose(y[[0, -1], 0], [1, 0], atol=1e-6)
    assert np.allclose(y**2 + y[::-1] ** 2, 1, atol=1e-6)
    assert np.allclose(eq(x), x)
    assert abs(filtered(x, 180, "highpass")[2000:]).max() < 0.001
    assert abs(protect(x * 2)).max() <= 0.951


def test_invalid(pair):
    a, b = pair
    action = transition(a, b, 4, "bass_swap").model_dump()
    for bad in [
        {"extra": 2},
        {"target_bpm": float("nan")},
        {"target_bpm": float("inf")},
        {"transition_bars": 5},
        {"outgoing_bar": -1},
        {"outgoing_bar": 13},
        {"track_id": "bad"},
        {"target_bpm": 140},
        {"bass_swap_bar": 4},
    ]:
        with pytest.raises((ValueError, ValidationError)):
            Action(**(action | bad)).check(a, b)


def test_no_late_drift(tmp_path):
    from examples.pulses import pulse
    from gain.library import inspect

    a, b = [inspect(pulse(tmp_path / f"{bpm}.wav", bpm, 20)) for bpm in (120, 124)]
    x = read(a, 0, 122, samples(16, 122))[:, 0]
    y = read(b, 0, 122, samples(16, 122))[:, 0]
    k = round(60 * 60 * SR / 122)
    assert (
        abs(abs(x[k - 3000 : k + 3000]).argmax() - abs(y[k - 3000 : k + 3000]).argmax()) < 0.01 * SR
    )


def test_sweep_and_impulse():
    from scipy.signal import chirp

    t = np.arange(SR) / SR
    sweep = chirp(t, 30, 1, 12000)
    x = np.stack((sweep, sweep), axis=1).astype("float32")
    assert np.std(filtered(x, 300, "lowpass")[-SR // 4 :]) < 0.01
    x.fill(0)
    x[100, 0] = 1
    response = filtered(x, 180, "highpass")
    assert response[:100].max() == 0 and not np.any(response[:, 1])


def test_bass_cut_removes_the_kick_and_spares_the_mids():
    t = np.arange(SR * 4) / SR
    left = {}
    for f in (60, 1000):
        x = np.column_stack([np.sin(2 * np.pi * f * t)] * 2).astype("float32")
        left[f] = np.std(eq(x, low=0)[SR:-SR]) / np.std(x)
    assert left[60] < 0.02
    assert left[1000] == pytest.approx(1, abs=0.01)


def test_tease_brings_the_next_song_in_early_without_bass():
    t = np.arange(SR * 16) / SR
    low, high = (np.column_stack([0.3 * np.sin(2 * np.pi * f * t)] * 2) for f in (50, 1000))
    act = dict(track_id="b", outgoing_bar=0, incoming_bar=0, transition_bars=8, target_bpm=120.0)
    power = {}
    for style in ("bass_swap", "tease"):
        action = Action(**act, style=style, bass_swap_bar=4)
        # Only the incoming deck plays, so the output is its gain.
        out = [crossfade(np.zeros_like(z), z.astype("float32"), action) for z in (low, high)]
        power[style] = [[float(np.std(o[a * SR : (a + 2) * SR])) for a in (2, 14)] for o in out]
    assert power["tease"][1][0] > 1.5 * power["bass_swap"][1][0]
    assert power["tease"][0][0] < 0.05 * power["tease"][0][1]
    assert power["tease"][1][1] == pytest.approx(0.3 / 2**0.5, rel=0.03)


@pytest.mark.parametrize("shift_ms", [0, 10, 25, 60, 200])
def test_alignment_recovers_known_shift_in_busy_audio(shift_ms):
    def deck(delay, seed, hits=150):
        rng = np.random.default_rng(seed)
        x = np.zeros(SR * 16)
        t = np.arange(SR // 4) / SR
        for i in range(30):
            start = round((0.05 + i * 60 / 124 + delay / 1000) * SR)
            x[start : start + len(t)] += 0.6 * np.sin(2 * np.pi * 50 * t) * np.exp(-t * 14)
        # Louder unrelated hits defeat a search for the nearest attack.
        for start in rng.integers(0, SR * 15, hits):
            x[start : start + len(t)] += np.sin(2 * np.pi * 900 * t) * np.exp(-t * 40)
        return np.column_stack([x, x]).astype("float32")

    assert measure_alignment(deck(0, 1), deck(shift_ms, 2), 124) == pytest.approx(shift_ms, abs=2)
    offsets = [kick_offset(deck(d, seed, 75), 124) for d, seed in ((0, 1), (shift_ms, 2))]
    # Offsets wrap at half a beat.
    lag = (offsets[1] - offsets[0]) % (60 / 124)
    assert 1000 * min(lag, 60 / 124 - lag) == pytest.approx(shift_ms, abs=2)


def test_noise_has_no_kick_position():
    noise = [np.random.default_rng(s).normal(0, 0.1, (SR * 16, 2)) for s in range(20)]
    assert sum(kick_offset(x, 124) is not None for x in noise) <= 2
