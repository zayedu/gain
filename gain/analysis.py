from dataclasses import asdict, dataclass
from functools import lru_cache
from math import gcd
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy import signal

VERSION = 3
NOTES = "C C# D D# E F F# G G# A A# B".split()


@dataclass(frozen=True)
class Track:
    id: str
    path: str
    duration: float
    sample_rate: int
    channels: int
    peak: float
    lufs: float | None
    bpm: float
    beats: list[float]
    downbeats: list[float]
    grid_confidence: float
    key: str | None
    key_confidence: float
    energy: list[float]
    bands: list[list[float]]
    flux: list[float]
    phrases: list[int]
    intro: list[int]
    outro: list[int]
    mix_in: list[int]
    mix_out: list[int]

    def __post_init__(self):
        n = len(self.energy)
        if (
            not self.id
            or self.channels not in (1, 2)
            or self.sample_rate < 8000
            or not 0 < self.duration < float("inf")
            or not 0 <= self.peak < float("inf")
            or not (self.bpm == 0 or 110 <= self.bpm <= 140)
            or (self.lufs is not None and not np.isfinite(self.lufs))
            or not 0 <= self.grid_confidence <= 1.000001
            or not 0 <= self.key_confidence <= 2
            or (n and not self.bpm)
            or any(not 0 <= e <= 1 for e in self.energy)
            or (
                n
                and self.downbeats
                and self.downbeats[0] + n * 240 / self.bpm > self.duration + 1e-6
            )
            or len(self.bands) != n
            or len(self.flux) != n
            or len(self.downbeats) < n
            or any(len(row) != 3 or not np.isfinite(row).all() for row in self.bands)
            or not np.isfinite(self.energy + self.beats + self.downbeats + self.flux).all()
            or any(i < 0 or i >= n for i in self.mix_in + self.mix_out + self.phrases)
            or any(
                np.any(np.diff(times) <= 0)
                or (times and (times[0] < 0 or times[-1] > self.duration))
                for times in (self.beats, self.downbeats)
            )
        ):
            raise ValueError("Invalid audio metadata or bar grid")

    @property
    def bars(self):
        return len(self.energy)

    def time(self, bar: int) -> float:
        if not 0 <= bar <= self.bars or not self.bpm:
            raise ValueError(f"Bar {bar} outside track")
        return self.downbeats[0] + bar * 240 / self.bpm

    def summary(self):
        return {
            k: v
            for k, v in asdict(self).items()
            if k not in ("path", "beats", "downbeats", "energy", "bands", "flux", "phrases")
        } | {
            "bars": self.bars,
            "mean_energy": round(float(np.mean(self.energy)), 3) if self.bars else 0,
        }


def resample(audio: np.ndarray, source: int, target: int):
    if source == target:
        return audio
    d = gcd(source, target)
    return signal.resample_poly(audio, target // d, source // d, axis=0).astype("float32")


def loudness(audio: np.ndarray, sr: int) -> float | None:
    if len(audio) < sr * 0.4 or not np.any(audio):
        return None
    with np.errstate(divide="ignore", invalid="ignore"):
        value = pyln.Meter(sr).integrated_loudness(audio)
    return float(value) if np.isfinite(value) else None


@lru_cache(maxsize=1)
def detector(checkpoint: str, mtime_ns: int):
    from beat_this.inference import Audio2Beats

    return Audio2Beats(checkpoint_path=checkpoint, device="cpu")


def attacks(y):
    level = abs(y[: len(y) // 8 * 8]).reshape(-1, 8).mean(1)
    return np.maximum(0, np.diff(level, prepend=level[:1]))


def kick_profile(y, period, part=None):
    """Fold attacks into one beat, in milliseconds.

    A kick's low end peaks about 30 ms after its click. The low band alone reads late, and
    the full band alone also follows hats, so multiply both folded profiles.
    Soft kicks without a click can still read about 25 ms late.
    Part 0 or 1 keeps only even or odd bars.
    """
    low = signal.sosfiltfilt(signal.butter(2, 150, fs=8000, output="sos"), y)
    size = round(period * 1000)
    result = np.ones(size)
    for attack in (attacks(low), attacks(y) ** 2):
        beats = np.arange(len(attack)) / 1000 / period
        if part is not None:
            # Select after finding attacks. Cutting the audio would add clicks at bar lines.
            attack = attack * (beats // 4 % 2 == part)
        position = (beats % 1 * size).astype(int) % size
        profile = np.bincount(position, attack, size)
        padded = np.r_[profile[-10:], profile, profile[:10]]
        result *= np.convolve(padded, np.hanning(9), "same")[10:-10]
    return result


def kick_phase(y, period, part=None):
    """Return the beat phase in seconds and its share of a perfectly regular pulse."""
    profile = kick_profile(y, period, part)
    peak = float(profile.max() / (profile.sum() + 1e-30))
    return profile.argmax() / len(profile) * period, peak


def lock_to_kicks(y, period, phase):
    """Refine a beat period and phase against kicks over the whole track."""
    low = signal.sosfiltfilt(signal.butter(2, 150, fs=8000, output="sos"), y)
    attack = attacks(low)
    t = np.flatnonzero(attack > attack.max() * 0.05)
    if len(t) < 16:
        return period, phase
    weights, t = attack[t], t / 1000
    # A long track resolves tempo finely: one cycle over its full duration.
    step = period**2 / (t[-1] - t[0] + period) / 8
    periods = np.arange(0.99 * period, 1.01 * period + step, step)
    score = [sum(abs(np.exp(2j * np.pi * k * t / p) @ weights) for k in (1, 2, 4)) for p in periods]
    period = periods[np.argmax(score)]
    phase, _ = kick_phase(y, period)
    attack = attacks(y) ** 2
    t = np.flatnonzero(attack > np.quantile(attack, 0.9))
    weights, t = attack[t], t / 1000
    for window in (0.03, 0.015):
        number = np.rint((t - phase) / period)
        keep = abs(t - phase - number * period) < window
        if len(np.unique(number[keep])) < 8:
            break
        period, phase = np.polyfit(number[keep], t[keep], 1, w=weights[keep] ** 0.5)
    # The fit averages over each attack. Take the position from its peak.
    return period, kick_phase(y, period)[0]


def fit_grid(y: np.ndarray, checkpoint: str | None = None):
    # 5 ms onset envelope. Score several multiples of the beat to prefer a
    # stable pulse even when alternate kicks are weak or missing.
    if len(y) < 8 * 8000 or not np.any(y):
        return 0.0, 0.0, 0.0
    rms = np.sqrt(np.mean(y[: len(y) // 40 * 40].reshape(-1, 40) ** 2, axis=1))
    onset = np.maximum(np.diff(rms, prepend=0), 0)
    peaks = signal.find_peaks(np.r_[0, onset, 0], distance=30, height=np.max(onset) * 0.09)[0] - 1
    times = peaks / 200
    weights = onset[peaks]
    down = []
    if checkpoint:
        detected, down = detector(checkpoint, Path(checkpoint).stat().st_mtime_ns)(y, 8000)
        if len(detected) >= 6:
            times = np.asarray(detected)
            weights = np.ones(len(times))
    if len(times) < 5 or not np.any(weights):
        return 0.0, 0.0, 0.0
    env = np.zeros(len(rms) + 2)
    np.add.at(env, np.minimum(np.rint(times * 200).astype(int), len(env) - 1), weights)
    env = np.convolve(env, [0.25, 0.6, 1, 0.6, 0.25], "same")
    ac = signal.correlate(env, env, method="fft")[len(env) - 1 :]
    periods = np.linspace(60 / 140, 60 / 110, 600)
    score = sum(np.interp(periods * 200 * k, np.arange(len(ac)), ac) for k in (1, 2, 4, 8))
    period = periods[np.argmax(score)]
    # Refine against actual onsets, avoiding rounded-lag drift on long files.
    for _ in range(3):
        ph = times / period % 1
        bins = np.bincount(np.rint(ph * 32).astype(int) % 32, weights=weights, minlength=32)
        phase = np.argmax(bins + np.roll(bins, 1) + np.roll(bins, -1)) / 32 * period
        number = np.rint((times - phase) / period)
        keep = abs(times - phase - number * period) < 0.055
        if keep.sum() < 4:
            return 0.0, 0.0, 0.0
        period, phase = np.polyfit(number[keep], times[keep], 1, w=weights[keep] ** 0.5)
    if not checkpoint:
        period, phase = lock_to_kicks(y, period, phase)
        number = np.rint((times - phase) / period)
        keep = abs(times - phase - number * period) < 0.055
        if keep.sum() < 4:
            return 0.0, 0.0, 0.0
    # Use the simplest tempo that stays within 5 ms of the fit over the whole track.
    exact = float(60 / period)
    drift = [abs(round(exact, d) / exact - 1) * len(y) / 8000 for d in range(4)]
    bpm = round(exact, next((d for d, x in enumerate(drift) if x < 0.005), 4))
    if not 109.7 <= bpm <= 140.3:
        return 0.0, 0.0, 0.0
    bpm = min(140.0, max(110.0, bpm))
    strength = np.bincount(number[keep].astype(int) % 4, weights=weights[keep], minlength=4)
    first = np.argmax(strength)
    if len(down):
        first = np.argmax(np.bincount(np.rint((np.asarray(down) - phase) / period).astype(int) % 4))
    start = float((phase + first * period + 0.01) % (4 * period) - 0.01)
    confidence = float(weights[keep].sum() / weights.sum())
    return bpm, max(0.0, start), confidence


def pitch_classes(y):
    # Expects 8 kHz audio. One-hertz bins separate semitones down to bass notes.
    size = 8192
    if len(y) < size:
        return np.zeros(12)
    freq = np.fft.rfftfreq(size, 1 / 8000)
    keep = (freq >= 60) & (freq <= 2000)
    pitches = np.rint(69 + 12 * np.log2(freq[keep] / 440)).astype(int) % 12
    frames = np.lib.stride_tricks.sliding_window_view(y, size)[::size]
    power = (abs(np.fft.rfft(frames * np.hanning(size))[:, keep]) ** 2).mean(axis=0)
    return np.bincount(pitches, weights=np.sqrt(power), minlength=12)


def estimate_key(chroma):
    if not np.any(chroma) or np.std(chroma) < 1e-10:
        return None, 0.0
    profiles = [
        [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
        [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
    ]
    scores = sorted(
        (float(np.corrcoef(chroma, np.roll(profile, i))[0, 1]), f"{note} {mode}")
        for profile, mode in zip(profiles, ("major", "minor"), strict=True)
        for i, note in enumerate(NOTES)
    )
    margin = scores[-1][0] - scores[-2][0]
    return (scores[-1][1] if margin > 0.04 and scores[-1][0] > 0.45 else None), margin


def section_changes(energy, bands, flux):
    """Return the bars where the sound changes most between four-bar blocks."""
    n = len(energy)
    features = np.column_stack((energy, bands, flux))
    novelty = {
        i: np.linalg.norm(features[i : i + 4].mean(0) - features[i - 4 : i].mean(0))
        for i in range(4, n - 3, 4)
    }
    if not novelty:
        return []
    limit = max(0.12, np.median(list(novelty.values())) * 1.5)
    return [i for i, v in novelty.items() if v > limit]


def structure(energy, bands, flux):
    n = len(energy)
    if not n:
        return [], [], [], [], []
    changes = section_changes(energy, bands, flux)
    phrases = sorted(set(range(0, n, 8)) | set(changes))
    left = next((i for i in changes if i <= 32), min(n, 16))
    right = next((i for i in reversed(changes) if i >= n - 32), max(0, n - 16))
    active = [i for i in phrases if max(energy[i : i + 4]) > 0.02]
    return (
        phrases,
        [0, left],
        [right, n],
        [i for i in active if i <= left],
        [i for i in active if i >= right - 32],
    )


def analyze(path: Path, track_id: str, checkpoint: str | None = None) -> Track:
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    if not len(audio) or audio.shape[1] > 2 or sr < 8000 or not np.isfinite(audio).all():
        raise ValueError(f"{path}: expected finite mono/stereo audio, sample rate >= 8000")
    duration = len(audio) / sr
    peak = float(np.abs(audio).max())
    lufs = loudness(audio, sr)
    mono = audio.mean(axis=1)
    y = resample(mono, sr, 8000)
    bpm, start, confidence = fit_grid(y, checkpoint)
    beats = []
    downbeats = []
    energy, bands, flux = [], [], []
    chroma = np.zeros(12)
    if bpm:
        beats = np.arange(start, duration, 60 / bpm).tolist()
        downbeats = beats[::4]
        n = int((duration - start) * bpm / 240 + 1e-7)
        chroma = pitch_classes(y)
        freq = np.fft.rfftfreq(4096, 1 / sr)
        win = np.hanning(4096)
        prev = np.zeros(len(freq))
        for i in range(n):
            bar = mono[
                round((start + i * 240 / bpm) * sr) : round((start + (i + 1) * 240 / bpm) * sr)
            ]
            frames = np.lib.stride_tricks.sliding_window_view(bar, 4096)[::2048]
            mag = abs(np.fft.rfft(frames * win))
            power = (mag**2).mean(axis=0)
            sums = [
                power[freq < 180].sum(),
                power[(freq >= 180) & (freq < 3000)].sum(),
                power[freq >= 3000].sum(),
            ]
            bands.append((sums / (power.sum() + 1e-14)).tolist())
            norm = mag / (mag.sum(axis=1, keepdims=True) + 1e-10)
            flux.append(
                float(np.maximum(0, np.diff(norm, axis=0, prepend=prev[None])).sum(1).mean())
            )
            prev = norm[-1]
            db = 20 * np.log10(float(np.sqrt(np.mean(bar**2))) + 1e-10)
            energy.append(float(np.clip((db - (lufs or -18) + 24) / 36 + flux[-1] * 0.2, 0, 1)))
    return Track(
        track_id,
        str(path),
        duration,
        sr,
        audio.shape[1],
        peak,
        lufs,
        bpm,
        beats,
        downbeats,
        confidence,
        *estimate_key(chroma),
        energy,
        bands,
        flux,
        *structure(energy, bands, flux),
    )
