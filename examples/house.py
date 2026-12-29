"""Synthesize arranged four-on-the-floor tracks with known tempo, downbeat and key.

These are engineering fixtures, not music. truth.json records the generating values.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from gain.analysis import NOTES

SR = 22050


def tone(freqs, seconds, decay, harmonics=4):
    t = np.arange(round(seconds * SR)) / SR
    x = sum(np.sin(2 * np.pi * f * k * t) / k for f in freqs for k in range(1, harmonics + 1))
    return x * np.exp(-t * decay) * np.minimum(1, t * 200) / len(freqs)


def track(rng):
    bpm = round(float(rng.uniform(118, 130)), 2)
    root, minor = int(rng.integers(12)), bool(rng.integers(2))
    offset = float(rng.uniform(0.05, 1.5))
    beat = 60 / bpm
    # Eight-bar sections. Each row switches kick, hats, bass and chords.
    middle = [(1, 1, 1, 0), (1, 1, 1, 1), (0, 1, 0, 1), (1, 1, 1, 1), (1, 0, 1, 1), (0, 0, 1, 1)]
    layout = [(1, 0, 0, 0), (1, 1, 0, 0)][: int(rng.integers(1, 3))]
    layout += [middle[i] for i in rng.integers(len(middle), size=int(rng.integers(5, 8)))]
    layout += [(1, 1, 1, 0), (1, 1, 0, 0)][int(rng.integers(2)) :]
    levels = rng.uniform((0.5, 0.05, 0.15, 0.08), (0.8, 0.2, 0.45, 0.25))

    def hz(semitone, octave):
        return 440 * 2 ** ((root + semitone - 9) / 12 + octave - 4)

    third = 3 if minor else 4
    progression = [(0, third, 7), (5, 5 + third, 12), (0, third, 7), (7, 7 + third, 14)]
    t = np.arange(round(0.25 * SR)) / SR
    kick = np.sin(2 * np.pi * (48 * t + 5 * (1 - np.exp(-t * 35)))) * np.exp(-t * 14)
    noise = rng.normal(size=round(0.06 * SR))
    hat = np.diff(noise, prepend=0) * np.exp(-np.arange(len(noise)) / SR * 70)
    clap = noise * np.exp(-np.arange(len(noise)) / SR * 45)
    bass = [tone([hz(chord[0], 1)], beat * 0.45, 4) for chord in progression]
    pads = [tone([hz(n, 3) for n in chord], beat * 1.5, 1.5) for chord in progression]
    x = np.zeros(round((offset + len(layout) * 32 * beat + 1) * SR))

    def add(sound, bar, position, gain):
        start = round((offset + (bar * 4 + position) * beat) * SR)
        x[start : start + len(sound)] += gain * sound

    for bar in range(len(layout) * 8):
        on = levels * layout[bar // 8]
        for i in range(4):
            add(kick, bar, i, on[0])
            add(hat, bar, i + 0.5, on[1])
            add(bass[bar % 4], bar, i + 0.5, on[2])
        for i in (1, 3):
            add(clap, bar, i, on[1])
        for i in (0, 1.5):
            add(pads[bar % 4], bar, i, on[3])
    x *= rng.uniform(0.4, 0.9) / abs(x).max()
    key = f"{NOTES[root]} {'minor' if minor else 'major'}"
    return x, {"bpm": bpm, "downbeat": offset, "key": key, "bars": len(layout) * 8}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"Refusing to overwrite {args.output}")
    args.output.mkdir(parents=True)
    truth = {}
    for i in range(args.count):
        audio, truth[f"{i:03}.wav"] = track(np.random.default_rng([args.seed, i]))
        sf.write(args.output / f"{i:03}.wav", audio, SR)
    (args.output / "truth.json").write_text(json.dumps(truth, indent=2))
