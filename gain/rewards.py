from dataclasses import dataclass

import numpy as np

from .analysis import loudness
from .mixer import gain_db, render_transition
from .policy import State, check, harmony, region
from .transitions import SR, Action, filtered

# Equal importance by default. Diagnostics with no controllable variance are excluded.
WEIGHTS = dict.fromkeys(
    (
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
    delta = float((b.lufs + gain_db(b)) - (a.lufs + gain_db(a)))
    err = abs(region(b, j, min(b.bars - j, n + 8))[0] - s.target)
    metrics = {
        "loudness_delta_lu": delta,
        "beat_error_ms": None,
        "unprotected_peak": None,
        "speed": speeds,
        "energy_error": err,
        "bars": n,
    }
    # Fast proxy for simultaneous bass at the crossover. Score a fixed beat
    # around a swap, so extending the surrounding fade earns no extra credit.
    bass_risk = float(min(x[0], y[0])) * (1 / 3 if action.style == "bass_swap" else 1)
    if render:
        audio, report = render_transition(a, b, action)
        window = min(len(audio) // 2, SR * 2)
        start, end = (loudness(part, SR) for part in (audio[:window], audio[-window:]))
        delta = 30.0 if None in (start, end) else end - start
        # Compare the loudest interior bar with the louder endpoint bar.
        # This observes buildup in the output, including phase cancellation.
        low = filtered(audio, 180, "lowpass")
        powers = np.array([np.mean(bar**2) for bar in np.array_split(low, n)])
        excess_db = float(
            10 * np.log10((max(powers[1:-1]) + 1e-10) / (max(powers[0], powers[-1]) + 1e-10))
        )
        bass_risk = float(np.clip(excess_db / 6, 0, 1))
        metrics.update(
            bass_buildup_db=excess_db,
            beat_error_ms=report["beat_error_ms"],
            loudness_delta_lu=delta,
            unprotected_peak=report["unprotected_peak"],
            peak=report["peak"],
        )
    lag = metrics["beat_error_ms"]
    c = {
        "valid": 1.0,
        "novel": 1.0,
        "beat": 1.0 if lag is None else max(0.0, 1 - lag / 50),
        "downbeat": 1.0,
        "phrase": 0.5 * ((i in a.phrases) + (j in b.phrases)),
        "harmony": harmony(a, b),
        "continuity": 1 - abs(e - f),
        "loudness": max(0.0, 1 - abs(delta) / 6),
        "masking": 1 - float(x[1:] @ y[1:]),
        "bass": 1 - bass_risk,
        "stretch": max(0.0, 1 - max(abs(r - 1) for r in speeds) / 0.08),
        "clipping": float((metrics["unprotected_peak"] or 0) <= 1),
        "trajectory": 1 - err,
        "activity": float(min(e, f) > 0.08),
    }
    return Reward(aggregate(c, weights), c, metrics)
