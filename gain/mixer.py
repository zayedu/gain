from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
from pedalboard import time_stretch

from .analysis import Track, loudness, resample
from .transitions import SR, Action, crossfade, filtered, protect


def gain_db(track: Track):
    if track.lufs is None or not track.peak:
        raise ValueError("Cannot normalize silence")
    return min(-16 - track.lufs, -3 - 20 * np.log10(track.peak), 12.0)


def read(track: Track, cue: int, bpm: float, frames: int, *, cache=True):
    loader = _window if cache else _window.__wrapped__
    return loader(
        track.id,
        track.path,
        round(track.time(cue) * track.sample_rate),
        bpm,
        frames,
        track.sample_rate,
        track.bpm,
        gain_db(track),
    )


def convert(audio, sr, speed, frames, db):
    audio = resample(audio, sr, SR)
    if abs(speed - 1) > 1e-7:
        # Rubber Band R2 preserved transient positions better on our pulse tests.
        audio = time_stretch(np.ascontiguousarray(audio.T), SR, speed, high_quality=False).T
    if audio.ndim == 1:
        audio = audio[:, None]
    if audio.shape[1] == 1:
        audio = audio.repeat(2, axis=1)
    if len(audio) < frames:
        if frames - len(audio) > 128:
            raise ValueError("Unexpected time-stretch output length")
        audio = np.pad(audio, ((0, frames - len(audio)), (0, 0)))
    return audio[:frames] * np.float32(10 ** (db / 20))


@lru_cache(maxsize=4)
def _window(identity, path, start, bpm, frames, sr, source_bpm, db):
    # Scalar keys keep arrays and metadata out of the cache key.
    speed = bpm / source_bpm
    count = round(frames * speed * sr / SR)
    audio, rate = sf.read(path, start=start, frames=count, dtype="float32", always_2d=True)
    if abs(len(audio) - count) > 1 or rate != sr:
        raise ValueError(f"Source changed: {path}")
    return convert(audio, sr, speed, frames, db)


def beat_profile(x, bpm):
    """Average low-frequency attack strength at each millisecond of the beat."""
    mono = abs(filtered(x, 150, "lowpass")).mean(axis=1)
    level = mono[: len(mono) // 44 * 44].reshape(-1, 44).mean(1)
    attack = np.maximum(0, np.diff(level, prepend=level[:1]))
    beat = 60 * SR / bpm / 44
    size = round(beat)
    position = (np.arange(len(attack)) / beat % 1 * size).astype(int)
    totals = np.bincount(position, weights=attack, minlength=size)
    profile = totals / np.maximum(np.bincount(position, minlength=size), 1)
    # Smooth across the beat boundary, then normalize for correlation.
    profile = np.convolve(np.r_[profile[-10:], profile, profile[:10]], np.hanning(9), "same")
    profile = profile[10:-10] - profile.mean()
    return profile / (np.linalg.norm(profile) + 1e-12)


def measure_alignment(x, y, bpm):
    # Lag between the repeating low-frequency patterns, up to half a beat.
    # None means that the decks share no clear pattern.
    a, b = beat_profile(x, bpm), beat_profile(y, bpm)
    match = np.fft.irfft(np.fft.rfft(a).conj() * np.fft.rfft(b), len(a))
    lag = int(match.argmax())
    return min(lag, len(a) - lag) * 44000 / SR if match[lag] > 0.5 else None


def bass_power(audio, bars):
    low = filtered(audio, 180, "lowpass")
    return [float(np.mean(bar**2)) for bar in np.array_split(low, bars)]


def render_transition(a: Track, b: Track, act: Action):
    act.check(a, b)
    x = read(a, act.outgoing_bar, act.target_bpm, act.frames)
    y = read(b, act.incoming_bar, act.target_bpm, act.frames)
    raw = crossfade(x, y, act)
    audio = protect(raw)
    error = measure_alignment(x, y, act.target_bpm)
    left, right = loudness(x, SR), loudness(y, SR)
    problems = []
    if error is None or error > 20:
        problems.append("Weak or misaligned transients")
    if min(a.grid_confidence, b.grid_confidence) < 0.5:
        problems.append("Uncertain beat grid")
    if not a.key or not b.key:
        problems.append("Uncertain key")
    if np.max(abs(raw)) > 0.85:
        problems.append("Peak protection active")
    if None in (left, right):
        problems.append("Silent cue region")
    return audio, {
        "action": act.model_dump(),
        "source_bpm": [a.bpm, b.bpm],
        "speed": [act.target_bpm / a.bpm, act.target_bpm / b.bpm],
        "cue_seconds": [a.time(act.outgoing_bar), b.time(act.incoming_bar)],
        "seconds": len(audio) / SR,
        "beat_error_ms": error,
        "source_bass": [bass_power(z, act.transition_bars) for z in (x, y)],
        "loudness_delta_lu": None if None in (left, right) else right - left,
        "peak": float(np.max(abs(audio))),
        "unprotected_peak": float(np.max(abs(raw))),
        "problems": problems,
    }


def write_wav(path: Path, audio: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, audio, SR, subtype="PCM_24", format="WAV")
