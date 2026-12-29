from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy.signal import butter, sosfilt, sosfiltfilt

from .analysis import Track

SR = 44100
STYLES = ("crossfade", "bass_swap", "filter", "tease")
LENGTHS = (4, 8, 16, 32)
LIMIT = 0.95


class Action(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    track_id: str
    outgoing_bar: int = Field(ge=0)
    incoming_bar: int = Field(ge=0)
    transition_bars: Literal[4, 8, 16, 32]
    target_bpm: float = Field(ge=110, le=140)
    style: Literal["crossfade", "bass_swap", "filter", "tease"]
    bass_swap_bar: int | None = None

    def check(self, a: Track, b: Track, earliest: int = 0):
        if self.track_id != b.id or a.id == b.id:
            raise ValueError("Unknown or repeated track")
        if self.outgoing_bar < earliest:
            raise ValueError("Cue would overlap an earlier transition")
        n = self.transition_bars
        for track, cue in ((a, self.outgoing_bar), (b, self.incoming_bar)):
            if (
                not track.bpm
                or track.lufs is None
                or cue + n > track.bars
                or track.time(cue + n) > track.duration + 1e-6
            ):
                raise ValueError(f"Insufficient usable audio at bar {cue} for {n} bars")
            if abs(self.target_bpm / track.bpm - 1) > 0.080001:
                raise ValueError("Tempo change exceeds 8%")
        if self.style in ("bass_swap", "tease"):
            if self.bass_swap_bar is None or not 0 < self.bass_swap_bar < n:
                raise ValueError("Bass swap must be inside transition")
        elif self.bass_swap_bar is not None:
            raise ValueError("This style does not accept bass_swap_bar")

    @property
    def frames(self):
        return samples(self.transition_bars, self.target_bpm)


def samples(bars: int, bpm: float) -> int:
    return round(bars * 240 * SR / bpm)


def transition(a: Track, b: Track, bars: int, style: str, target: float | None = None):
    latest = a.bars - bars
    out = max((i for i in a.mix_out if i <= latest), default=max(0, latest // 4 * 4))
    cue = next((i for i in b.mix_in if i + bars <= b.bars), 0)
    act = Action(
        track_id=b.id,
        outgoing_bar=out,
        incoming_bar=cue,
        transition_bars=bars,
        target_bpm=target if target is not None else round((a.bpm + b.bpm) / 2, 3),
        style=style,
        bass_swap_bar=bars // 2 if style in ("bass_swap", "tease") else None,
    )
    act.check(a, b)
    return act


def filtered(x: np.ndarray, cutoff: float, kind: str):
    return sosfilt(butter(2, cutoff, btype=kind, fs=SR, output="sos"), x, axis=0).astype("float32")


def eq(x: np.ndarray, low=1.0, mid=1.0, high=1.0):
    # Zero phase makes the bands subtract cleanly. A causal low-pass leaves a 60 Hz kick
    # only 6 dB quieter after a full bass cut, instead of 38 dB.
    bass, treble = (
        sosfiltfilt(butter(2, cutoff, btype=kind, fs=SR, output="sos"), x, axis=0).astype("float32")
        for cutoff, kind in ((180, "lowpass"), (3000, "highpass"))
    )
    return mid * x + (low - mid) * bass + (high - mid) * treble


def tease_gains(t, pivot):
    """Return outgoing and incoming amplitude above the bass at each point in the overlap.

    The incoming song enters early at about -6 dB without bass, waits for the swap, then
    takes over while the outgoing song leaves over all of the remaining time. A faster exit
    is heard as a cut when the incoming song is sparse.
    """
    rise = np.clip(t / (0.25 * pivot), 0, 1)
    leave = np.clip((t - pivot) / (1 - pivot), 0, 1)
    return np.cos(leave * np.pi / 2), 0.5 * rise + (1 - 0.5 * rise) * np.sin(leave * np.pi / 2)


def crossfade(x: np.ndarray, y: np.ndarray, act: Action):
    if x.shape != y.shape or x.shape != (act.frames, 2):
        raise ValueError("Expected two equal stereo transition windows")
    t = np.linspace(0, 1, len(x), dtype="float32")[:, None]
    left, right = np.cos(t * np.pi / 2), np.sin(t * np.pi / 2)
    if act.style in ("bass_swap", "tease"):
        pivot = act.bass_swap_bar / act.transition_bars
        swap = np.clip((t - pivot) * act.transition_bars * 4 + 0.5, 0, 1)
        if act.style == "tease":
            left, right = tease_gains(t, pivot)
        # Complementary decomposition reconstructs the dry signal at both ends.
        return eq(x, 1 - swap, left, left) + eq(y, swap, right, right)
    if act.style == "filter":
        x = x * (1 - t) + filtered(x, 500, "highpass") * t
        y = y * t + filtered(y, 1600, "lowpass") * (1 - t)
    return left * x + right * y


def protect(x: np.ndarray):
    # Continuous slope through the knee, independent of block boundaries.
    excess = np.maximum(abs(x) - 0.85, 0)
    return x + np.sign(x) * (0.1 * np.tanh(excess / 0.1) - excess)
