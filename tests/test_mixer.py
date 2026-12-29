import numpy as np
import pytest
from pydantic import ValidationError

from gain.mixer import read, render_transition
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
