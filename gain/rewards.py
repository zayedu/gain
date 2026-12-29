from dataclasses import dataclass

import numpy as np

from .analysis import loudness
from .mixer import bass_power, gain_db, render_transition
from .policy import State, check, harmony, region
from .transitions import SR, Action, tease_gains

# Equal importance by default. Diagnostics with no controllable variance are excluded.
WEIGHTS = dict.fromkeys(
    (
        "beat",
        "phrase",
        "harmony",
        "continuity",
        "loudness",
        "masking",
        "bass",
        "stretch",
        "trajectory",
        "activity",
    ),
    1.0,
)

# Chosen on synthetic house tracks. Zero means unrelated bass, one means identical bass.
COHERENCE = 0.5


@dataclass
class Reward:
    value: float
    components: dict[str, float]
    metrics: dict


def aggregate(components, weights=None):
    w = WEIGHTS if weights is None else weights
    if (
        not w
        or not all(k in components and v >= 0 and np.isfinite(v) for k, v in w.items())
        or not sum(w.values())
    ):
        raise ValueError("Use nonnegative finite weights with a positive total")
    return float(sum(components[k] * v for k, v in w.items()) / sum(w.values()))


def invalid(repeated=False):
    return Reward(-1.0, {"valid": 0.0, "novel": float(not repeated)}, {})


def bass_changes(low, x, y):
    """Return bass stacked above the louder song and removed below the quieter one, in dB.

    Comparing each bar with the source songs leaves their own breaks and drops unpenalized.
    """
    low, x, y = (np.asarray(v) + 1e-6 for v in (low, x, y))
    return (
        float(10 * np.log10(low / np.maximum(x, y)).max()),
        float(10 * np.log10(np.minimum(x, y) / low).max()),
    )


def levels(track, cue, bars):
    # Undo the energy feature to recover normalized low, mid and high power per bar.
    part = slice(cue, cue + bars)
    db = (np.array(track.energy[part]) - 0.2 * np.array(track.flux[part])) * 36 - 24
    return 10 ** ((db + track.lufs + gain_db(track)) / 10)[:, None] * np.array(track.bands[part])


def predict(a, b, act: Action):
    """Estimate bass changes and endpoint loudness change in dB from bar features."""
    n = act.transition_bars
    t = (np.arange(n) + 0.5) / n
    # Rows are bars, columns are low, mid and high power gains.
    x_gain = np.repeat(np.cos(t * np.pi / 2)[:, None] ** 2, 3, axis=1)
    y_gain = np.repeat(np.sin(t * np.pi / 2)[:, None] ** 2, 3, axis=1)
    if act.style in ("bass_swap", "tease"):
        if act.style == "tease":
            left, right = tease_gains(t, act.bass_swap_bar / n)
            x_gain, y_gain = (np.repeat(g[:, None] ** 2, 3, axis=1) for g in (left, right))
        swap = np.clip((t - act.bass_swap_bar / n) * n * 4 + 0.5, 0, 1)
        x_gain[:, 0], y_gain[:, 0] = (1 - swap) ** 2, swap**2
    elif act.style == "filter":
        x_gain[:, 0] *= (1 - t) ** 2
        y_gain[:, 2] *= t**2
    source_x, source_y = levels(a, act.outgoing_bar, n), levels(b, act.incoming_bar, n)
    x, y = source_x * x_gain, source_y * y_gain
    out = x + y
    # Beat-matched kicks partly add in amplitude, unlike unrelated material.
    out[:, 0] += 2 * COHERENCE * np.sqrt(x[:, 0] * y[:, 0])
    # Approximate K-weighting, which favors treble over sub-bass.
    heard = out @ [0.7, 1.0, 2.5] + 1e-10
    bass = bass_changes(out[:, 0], source_x[:, 0], source_y[:, 0])
    return bass, float(10 * np.log10(heard[-1] / heard[0]))


def evaluate(s: State, action: Action, render=False, weights=None):
    try:
        check(s, action)
    except ValueError:
        return invalid(action.track_id in s.history)
    a, b = s.current, s.tracks[action.track_id]
    i, j, n = action.outgoing_bar, action.incoming_bar, action.transition_bars
    e, x = region(a, i, n)
    f, y = region(b, j, n)
    speeds = [s.bpm / t.bpm for t in (a, b)]
    bass, delta = predict(a, b, action)
    err = abs(region(b, j, min(b.bars - j, n + 8))[0] - s.target)
    metrics = {
        "loudness_delta_lu": delta,
        "beat_error_ms": None,
        "unprotected_peak": None,
        "speed": speeds,
        "energy_error": err,
        "bars": n,
    }
    if render:
        audio, report = render_transition(a, b, action)
        window = min(len(audio) // 2, SR * 2)
        start, end = (loudness(part, SR) for part in (audio[:window], audio[-window:]))
        delta = 30.0 if None in (start, end) else end - start
        # Measuring the output includes phase cancellation between the decks.
        bass = bass_changes(bass_power(audio, n), *report["source_bass"])
        metrics.update(
            beat_error_ms=report["beat_error_ms"],
            loudness_delta_lu=delta,
            unprotected_peak=report["unprotected_peak"],
            peak=report["peak"],
        )
    metrics["bass_buildup_db"], metrics["bass_dropout_db"] = bass
    lag = metrics["beat_error_ms"]
    c = {
        "valid": 1.0,
        "novel": 1.0,
        "beat": 0.5 if lag is None else max(0.0, 1 - lag / 50),
        "downbeat": 1.0,
        "phrase": 0.5 * ((i in a.phrases) + (j in b.phrases)),
        "harmony": harmony(a, b),
        "continuity": 1 - abs(e - f),
        "loudness": max(0.0, 1 - abs(delta) / 6),
        "masking": 1 - float(x[1:] @ y[1:]),
        "bass": 1 - float(np.clip(max(bass) / 6, 0, 1)),
        "stretch": max(0.0, 1 - max(abs(r - 1) for r in speeds) / 0.08),
        "clipping": float((metrics["unprotected_peak"] or 0) <= 1),
        "trajectory": 1 - err,
        "activity": float(min(e, f) > 0.08),
    }
    return Reward(aggregate(c, weights), c, metrics)
