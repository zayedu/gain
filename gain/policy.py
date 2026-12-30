import math
import random
from dataclasses import dataclass

import numpy as np

from .analysis import NOTES, Track, section_changes
from .transitions import LENGTHS, STYLES, Action


def curve_for(vibe: str, curve: str | None):
    if curve:
        return curve
    if any(word in vibe.lower() for word in ("peak", "cool", "arc")):
        return "peak"
    return (
        "rise" if any(word in vibe.lower() for word in ("rise", "build", "increas")) else "constant"
    )


def desired(progress: float, curve: str, vibe: str):
    base = 0.65
    if any(s in vibe.lower() for s in ("calm", "soft", "chill", "mellow")):
        base -= 0.12
    if any(s in vibe.lower() for s in ("hard", "intense", "driving")):
        base += 0.12
    p = min(1.0, max(0.0, progress))
    return (
        base
        + {"constant": 0, "rise": 0.24 * (p - 0.5), "peak": 0.22 * math.sin(math.pi * p) - 0.1}[
            curve
        ]
    )


def harmony(a: Track, b: Track):
    if not a.key or not b.key:
        return 0.5

    def major(track):
        note, mode = track.key.split()
        return (NOTES.index(note) + (3 if mode == "minor" else 0)) % 12

    fifths = (7 * (major(a) - major(b))) % 12
    return 1 - min(fifths, 12 - fifths) / 6


def region(t: Track, i: int, n: int):
    return float(np.mean(t.energy[i : i + n])), np.mean(t.bands[i : i + n], axis=0)


@dataclass
class State:
    tracks: dict[str, Track]
    history: list[str]
    position: int
    bpm: float
    remaining: float
    duration: float
    vibe: str
    curve: str

    @property
    def current(self):
        return self.tracks[self.history[-1]]

    @property
    def target(self):
        horizon = min(self.remaining, (self.current.bars - self.position + 8) * 240 / self.bpm)
        return desired(1 - (self.remaining - horizon) / self.duration, self.curve, self.vibe)

    def advance(self, act: Action):
        check(self, act)
        elapsed = (act.outgoing_bar + act.transition_bars - self.position) * 240 / self.bpm
        return State(
            self.tracks,
            [*self.history, act.track_id],
            act.incoming_bar + act.transition_bars,
            self.bpm,
            max(0.0, self.remaining - elapsed),
            self.duration,
            self.vibe,
            self.curve,
        )


def check(s: State, act: Action):
    if act.track_id not in s.tracks or act.track_id in s.history:
        raise ValueError("Unknown or already played track")
    act.check(s.current, s.tracks[act.track_id], s.position)
    if (
        act.target_bpm != s.bpm
        or (act.outgoing_bar + act.transition_bars - s.position) * 240 / s.bpm > s.remaining + 1e-6
    ):
        raise ValueError("Action violates set tempo or remaining time")


def landings(b: Track):
    """Map each length to entries, up to bar 32, that end the blend on a section change.

    Real DJs do this about twice as often as chance. See docs/hillclimb.md.
    """
    changes = section_changes(b.energy, b.bands, b.flux)
    return {n: [i - n for i in changes if 0 < i - n <= 32][:2] for n in LENGTHS}


def candidates(s: State, *, reserve=False):
    a = s.current
    available = [
        b
        for b in s.tracks.values()
        if b.id not in s.history
        and b.bars >= 8
        and b.lufs is not None
        and b.bpm
        and abs(s.bpm / b.bpm - 1) <= 0.080001
    ]
    available.sort(
        key=lambda t: (
            abs(s.bpm - t.bpm) / 10 + abs(np.mean(t.energy) - s.target) - 0.25 * harmony(a, t),
            t.id,
        )
    )
    remaining_bars = s.remaining * s.bpm / 240
    capacity = sum(t.bars - 4 for t in available)
    actions = []
    for b in available[:6]:
        lands = landings(b)
        for n in LENGTHS:
            latest = min(a.bars, math.floor(s.position + remaining_bars + 1e-6)) - n
            if latest < s.position:
                continue
            outgoing = sorted({i for i in a.mix_out if s.position <= i <= latest}, reverse=True)[:2]
            if not outgoing or latest - outgoing[0] >= 4:
                outgoing.insert(0, latest // 4 * 4 if latest // 4 * 4 >= s.position else latest)
            if reserve and latest not in outgoing:
                outgoing.append(latest)
            for i in outgoing:
                for j in sorted({*sorted({0, *b.mix_in})[:3], *lands[n]}):
                    if (
                        j + n > b.bars
                        or max(b.energy[j : j + n]) <= 0.02
                        or max(a.energy[i : i + n]) <= 0.02
                    ):
                        continue
                    if (
                        reserve
                        and i - s.position + b.bars - j + capacity - (b.bars - 4)
                        < remaining_bars - 1e-6
                    ):
                        continue
                    if (
                        reserve
                        and i - s.position + b.bars - j < remaining_bars - 1e-6
                        and b.bars - j - n < 4
                    ):
                        continue
                    for style in STYLES:
                        actions.append(
                            Action(
                                track_id=b.id,
                                outgoing_bar=i,
                                incoming_bar=j,
                                transition_bars=n,
                                target_bpm=s.bpm,
                                style=style,
                                bass_swap_bar=n // 2 if style in ("bass_swap", "tease") else None,
                            )
                        )
    return actions


def score(s: State, act: Action):
    a, b = s.current, s.tracks[act.track_id]
    i, j, n = act.outgoing_bar, act.incoming_bar, act.transition_bars
    ea, x = region(a, i, n)
    eb, y = region(b, j, n)
    overlap = float(x @ y)
    bass = min(x[0], y[0])
    history = sum(harmony(s.tracks[k], b) for k in s.history[-3:]) / min(len(s.history), 3)
    return (
        1.2 * harmony(a, b)
        + 0.25 * history
        - abs(a.bpm - b.bpm) / 12
        - 5 * abs(s.bpm / b.bpm - 1)
        - 3 * abs(np.mean(b.energy[j:]) - s.target)
        - abs(ea - eb)
        + 0.3 * ((i in a.phrases) + (j in b.phrases))
        + 0.15 * ((i >= a.outro[0]) + (j <= b.intro[1]))
        - 0.4 * overlap
        + {
            "bass_swap": bass - 0.18,
            "crossfade": 0.1 - overlap * 0.25,
            "filter": overlap * 0.36 - 0.14,
            # The rules have no opinion on teasing yet, so they never prefer it.
            "tease": -1.0,
        }[act.style]
        - 0.12 * abs(math.log2(n / 16))
        - 0.012 * (a.bars - i - n + j)
        - 0.6 * (j + n >= b.bars)
    )


def shortlist(s: State, options: list[Action]):
    # Preserve alternative styles and lengths without sending the entire grid.
    ranked = sorted(options, key=lambda a: score(s, a), reverse=True)
    lands = {k: landings(s.tracks[k]) for k in {a.track_id for a in options}}
    best = {}
    for a in ranked:
        best.setdefault((a.track_id, a.style), a)
        best.setdefault(("length", a.transition_bars), a)
        if a.incoming_bar in lands[a.track_id][a.transition_bars]:
            best.setdefault(("landing", a.track_id), a)
    return sorted(dict.fromkeys([*best.values(), *ranked[:8]]), key=lambda a: a.model_dump_json())


def choose(s: State, options: list[Action], policy: str, rng: random.Random):
    if policy == "random":
        return rng.choice(options)
    if policy != "heuristic":
        raise ValueError(f"Unknown policy: {policy}")
    return max(options, key=lambda a: score(s, a))


def effects(s: State, act: Action):
    from .rewards import early_taste, predict

    b = s.tracks[act.track_id]
    (buildup, dropout), loudness = predict(s.current, b, act)
    return [round(x, 1) for x in (loudness, buildup, dropout)] + [
        round(harmony(s.current, b), 2),
        round(early_taste(s.current, b, act), 2),
    ]


def observation(s: State, actions: list[Action]):
    def compact(t):
        d = t.summary()
        return {
            k: d[k]
            for k in (
                "id",
                "bpm",
                "key",
                "key_confidence",
                "lufs",
                "bars",
                "mean_energy",
                "grid_confidence",
            )
        }

    def features(track, i):
        e, bands = region(track, i, 4)
        return {
            "energy": round(e, 3),
            "bands": bands.round(3).tolist(),
            "phrase": i in track.phrases,
        }

    tracks = {a.track_id: s.tracks[a.track_id] for a in actions}
    cues = {}
    for a in actions:
        for t, i in [(s.current, a.outgoing_bar), (tracks[a.track_id], a.incoming_bar)]:
            cues.setdefault(t.id, {})[str(i)] = features(t, i)
    return {
        "vibe": s.vibe,
        "current": compact(s.current),
        "position": s.position,
        "energy": features(s.current, min(s.position, s.current.bars - 1))["energy"],
        "target_energy": s.target,
        "history": s.history,
        "remaining_seconds": s.remaining,
        "candidates": [compact(t) for t in tracks.values()],
        "cues": cues,
        "actions": [a.model_dump() for a in actions],
        # Estimates from cached features, in the same order as actions.
        "effects": {
            "columns": [
                "loudness_change_db",
                "bass_buildup_db",
                "bass_dropout_db",
                "harmony",
                "early_taste",
            ],
            "rows": [effects(s, a) for a in actions],
        },
    }
