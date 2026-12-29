from dataclasses import dataclass

import numpy as np

from .analysis import loudness
from .mixer import bass_power, gain_db, render_transition
from .policy import State, check, harmony, region
from .transitions import SR, Action, tease_gains

# Hand-set, not fitted to listeners. Phrase and activity barely vary among legal actions.
# Masking ignores the blend. Key labels are unreliable, so harmony counts for half.
WEIGHTS = {
    "beat": 1.0,
    "loudness": 1.0,
    "bass": 1.0,
    "continuity": 1.0,
    "trajectory": 1.0,
    "stretch": 1.0,
    "harmony": 0.5,
    "taste": 0.5,
}
# The worst of these is half of the reward, so good parts cannot hide an audible fault.
FAULTS = ("beat", "loudness", "bass")

# Chosen on synthetic house tracks. Zero means unrelated bass, one means identical bass.
COHERENCE = 0.5


@dataclass
class Reward:
    value: float
    components: dict[str, float]
    metrics: dict


def aggregate(components, weights=None):
    w = dict(WEIGHTS if weights is None else weights)
    # Most transitions have no measurable beat error. Leave the part out rather than guess.
    if "beat" not in components:
        w.pop("beat", None)
    if (
        not w
        or not all(k in components and v >= 0 and np.isfinite(v) for k, v in w.items())
        or not sum(w.values())
    ):
        raise ValueError("Use nonnegative finite weights with a positive total")
    mean = sum(components[k] * v for k, v in w.items()) / sum(w.values())
    faults = [components[k] for k in FAULTS if w.get(k)]
    return float((mean + min(faults)) / 2 if faults else mean)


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


def blend(a, b, act: Action):
    """Return source power and power gain for both songs, by bar and by band."""
    n = act.transition_bars
    t = (np.arange(n) + 0.5) / n
    left, right = np.cos(t * np.pi / 2), np.sin(t * np.pi / 2)
    if act.style == "tease":
        left, right = tease_gains(t, act.bass_swap_bar / n)
    x_gain, y_gain = (np.repeat(g[:, None] ** 2, 3, axis=1) for g in (left, right))
    if act.style in ("bass_swap", "tease"):
        swap = np.clip((t - act.bass_swap_bar / n) * n * 4 + 0.5, 0, 1)
        x_gain[:, 0], y_gain[:, 0] = (1 - swap) ** 2, swap**2
    elif act.style == "filter":
        x_gain[:, 0] *= (1 - t) ** 2
        y_gain[:, 2] *= t**2
    return levels(a, act.outgoing_bar, n), levels(b, act.incoming_bar, n), x_gain, y_gain


def predict(a, b, act: Action):
    """Estimate bass changes and endpoint loudness change in dB from bar features."""
    source_x, source_y, x_gain, y_gain = blend(a, b, act)
    x, y = source_x * x_gain, source_y * y_gain
    out = x + y
    # Beat-matched kicks partly add in amplitude, unlike unrelated material.
    out[:, 0] += 2 * COHERENCE * np.sqrt(x[:, 0] * y[:, 0])
    # Approximate K-weighting, which favors treble over sub-bass.
    heard = out @ [0.7, 1.0, 2.5] + 1e-10
    bass = bass_changes(out[:, 0], source_x[:, 0], source_y[:, 0])
    return bass, float(10 * np.log10(heard[-1] / heard[0]))


def early_taste(a, b, act: Action):
    """Score how clearly the next song is heard before it takes over the bass, up to four bars.

    Quiet intros count for less: each bar is weighted by its rank within the next song.
    """
    source_x, source_y, x_gain, y_gain = blend(a, b, act)
    x, y = (source_x * x_gain)[:, 1:], (source_y * y_gain)[:, 1:]
    ratio = 10 * np.log10((y + 1e-9) / (x + 1e-9)).max(1)
    whole = np.sort(levels(b, 0, b.bars)[:, 1:].sum(1))
    rank = np.searchsorted(whole, source_y[:, 1:].sum(1), "right") / len(whole)
    before = y_gain[:, 0] < x_gain[:, 0]
    return float(min(1, (np.clip((ratio + 15) / 10, 0, 1) * rank)[before].sum() / 4))


def ramp(value, good, bad):
    return float(np.clip((bad - value) / (bad - good), 0, 1))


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
        "downbeat": 1.0,
        "phrase": 0.5 * ((i in a.phrases) + (j in b.phrases)),
        "harmony": harmony(a, b),
        "continuity": 1 - abs(e - f),
        "loudness": ramp(delta, 1, 5) if delta > 0 else ramp(-delta, 1, 8),
        "masking": 1 - float(x[1:] @ y[1:]),
        "bass": 1 - float(np.clip(max(bass) / 6, 0, 1)),
        "stretch": 0.5 + 0.5 * ramp(max(abs(r - 1) for r in speeds), 0.05, 0.08),
        "taste": early_taste(a, b, action),
        "clipping": float((metrics["unprotected_peak"] or 0) <= 1),
        "trajectory": 1 - err,
        "activity": float(min(e, f) > 0.08),
    }
    if lag is not None:
        c["beat"] = ramp(lag, 10, 35)
    return Reward(aggregate(c, weights), c, metrics)
