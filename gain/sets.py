import random
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from pydantic import BaseModel, ConfigDict, Field

from .analysis import VERSION, Track
from .library import digest
from .mixer import read
from .policy import State, candidates, choose, curve_for, desired, shortlist
from .transitions import SR, Action, crossfade, protect, samples


class Plan(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    version: int = 1
    analysis_version: int = VERSION
    sample_rate: int = SR
    bpm: float = Field(ge=110, le=140)
    frames: int = Field(gt=0)
    vibe: str
    curve: str
    seed: int
    policy: str
    model: str | None
    tracks: list[Track] = Field(min_length=1)
    actions: list[Action]
    starts: list[int]
    decisions: list[dict]

    def validate_timing(self):
        if (self.version, self.analysis_version, self.sample_rate) != (1, VERSION, SR):
            raise ValueError("Incompatible plan version")
        if (
            len(self.tracks) != len(self.actions) + 1
            or len(self.starts) != len(self.tracks)
            or self.starts[0] != 0
        ):
            raise ValueError("Inconsistent plan")
        if len({t.id for t in self.tracks}) != len(self.tracks):
            raise ValueError("Repeated track")
        cue = earliest = 0
        for i, a in enumerate(self.actions):
            a.check(self.tracks[i], self.tracks[i + 1], earliest)
            start = self.starts[i] + samples(a.outgoing_bar - cue, self.bpm)
            if (
                a.target_bpm != self.bpm
                or start != self.starts[i + 1]
                or start + a.frames > self.frames
            ):
                raise ValueError("Inconsistent transition timing")
            cue = a.incoming_bar
            earliest = cue + a.transition_bars
        final = self.tracks[-1]
        if (
            not final.bpm
            or abs(self.bpm / final.bpm - 1) > 0.080001
            or self.frames - self.starts[-1] > samples(final.bars - cue, self.bpm)
        ):
            raise ValueError("Insufficient final track")

    def verify(self):
        self.validate_timing()
        for t in self.tracks:
            if digest(Path(t.path)) != t.id:
                raise ValueError(f"Audio changed since planning: {t.path}")


def plan(
    tracks: dict[str, Track],
    duration: float | None = None,
    vibe="",
    curve=None,
    seed=0,
    policy="heuristic",
    model=None,
):
    usable = [t for t in tracks.values() if t.bars >= 8 and t.mix_in and t.lufs is not None]
    if not usable:
        raise ValueError("No tracks with at least eight usable bars and a stable tempo")
    curve = curve_for(vibe, curve)

    def cluster(bpm):
        return [t for t in usable if abs(bpm / t.bpm - 1) <= 0.080001]

    central = float(np.median([t.bpm for t in usable]))
    bpm = max(
        [central, *[t.bpm for t in usable], *range(110, 141)],
        key=lambda b: (sum(t.bars - 4 for t in cluster(b)), -abs(b - central)),
    )
    pool = cluster(bpm)
    capacity = (sum(t.bars - 4 for t in pool) + 4) * 240 / bpm
    seconds = (
        duration
        if duration is not None
        else min(1800.0, sum(t.bars for t in pool) * 0.65 * 240 / bpm)
    )
    if not 0 < seconds <= capacity:
        raise ValueError(
            f"Requested duration unavailable without repeats. At most {capacity:.2f}s at {bpm:g} BPM."
        )
    rng = random.Random(seed)
    first = min(
        pool,
        key=lambda t: abs(np.mean(t.energy) - desired(0, curve, vibe)) + 0.5 * abs(bpm / t.bpm - 1),
    )
    if policy == "random":
        first = rng.choice(pool)
    state = State(tracks, [first.id], 0, bpm, seconds, seconds, vibe, curve)
    p = Plan(
        bpm=bpm,
        frames=round(seconds * SR),
        vibe=vibe,
        curve=curve,
        seed=seed,
        policy=policy,
        model=model.identifier if model else None,
        tracks=[first],
        actions=[],
        starts=[0],
        decisions=[],
    )
    cue = 0
    while p.starts[-1] + samples(state.current.bars - cue, bpm) < p.frames:
        choices = shortlist(state, candidates(state, reserve=True))
        if not choices:
            raise ValueError("No feasible transition. Shorten the set or add compatible tracks.")
        before = time.perf_counter()
        act = model.choose(state, choices) if model else choose(state, choices, policy, rng)
        p.decisions.append(
            {"latency_s": time.perf_counter() - before, **(model.last if model else {})}
        )
        p.starts.append(p.starts[-1] + samples(act.outgoing_bar - cue, bpm))
        p.actions.append(act)
        p.tracks.append(tracks[act.track_id])
        cue = act.incoming_bar
        state = state.advance(act)
    p.validate_timing()
    return p


def blocks(p: Plan):
    # One stretch per played track. Retain only the outgoing overlap between decks.
    p.validate_timing()
    previous = None
    for i, t in enumerate(p.tracks):
        incoming = p.actions[i - 1] if i else None
        end = p.starts[i + 1] + p.actions[i].frames if i < len(p.actions) else p.frames
        audio = read(
            t, incoming.incoming_bar if incoming else 0, p.bpm, end - p.starts[i], cache=False
        )
        if incoming:
            n = incoming.frames
            audio[:n] = crossfade(previous, audio[:n], incoming)
        else:
            audio[: min(256, len(audio))] *= np.linspace(0, 1, min(256, len(audio)))[:, None]
        if i < len(p.actions):
            n = p.actions[i].frames
            previous = audio[-n:].copy()
            audio = audio[:-n]
        else:
            audio[-256:] *= np.linspace(1, 0, min(256, len(audio)))[:, None]
        for pos in range(0, len(audio), 65536):
            yield protect(audio[pos : pos + 65536])


def render(p: Plan, output: Path, save=False):
    p.verify()
    if output.resolve() in [Path(t.path) for t in p.tracks] or output.suffix.lower() != ".wav":
        raise ValueError("Choose a separate WAV output")
    output.parent.mkdir(parents=True, exist_ok=True)
    with sf.SoundFile(output, "w", SR, 2, subtype="PCM_24") as f:
        for block in blocks(p):
            f.write(block)
        if f.tell() != p.frames:
            raise RuntimeError("Rendered sample count differs from plan")
    if save:
        output.with_suffix(".json").write_text(p.model_dump_json(indent=2))
        lines = [
            f"{start / SR:10.3f}  {Path(t.path).stem}"
            for start, t in zip(p.starts, p.tracks, strict=True)
        ]
        output.with_name("tracklist.txt").write_text("\n".join(lines) + "\n")
    return {"output": str(output), "seconds": p.frames / SR, "tracks": len(p.tracks), "bpm": p.bpm}
