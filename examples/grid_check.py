"""Compare each estimated beat grid with the kicks in the recording.

Reports milliseconds relative to the grid. Drift compares early and late sections.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from gain.library import inspect
from gain.mixer import beat_profile, read
from gain.transitions import samples


def phase(track, cue, bars=16):
    audio = read(track, cue, track.bpm, samples(bars, track.bpm), cache=False)
    profile = beat_profile(audio, track.bpm)
    lag = int(profile.argmax())
    return (lag if lag <= len(profile) / 2 else lag - len(profile)), float(profile.max())


def check(path):
    track = inspect(path)
    if track.bars < 40 or track.lufs is None:
        return None
    # Use the bass-heaviest early and late windows, where kicks are likely.
    low = np.array(track.energy) * np.array(track.bands)[:, 0]
    score = np.convolve(low, np.ones(16), "valid")
    half = len(score) // 2
    cues = int(score[:half].argmax()), half + int(score[half:].argmax())
    (early, a), (late, b) = (phase(track, cue) for cue in cues)
    beat = 60000 / track.bpm
    drift = (late - early + beat / 2) % beat - beat / 2
    return {
        "file": path.name,
        "bpm": track.bpm,
        "confidence": round(track.grid_confidence, 3),
        "early_ms": early,
        "late_ms": late,
        "drift_ms": round(drift, 1),
        "drift_ms_per_minute": round(drift / ((cues[1] - cues[0]) * 4 * beat / 60000), 2),
        "peak": round(min(a, b), 3),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = sorted(p for p in args.folder.rglob("*") if p.suffix in (".mp3", ".wav"))
    with ProcessPoolExecutor() as pool:
        rows = [r for r in pool.map(check, paths) if r]
    args.output.write_text("".join(json.dumps(r) + "\n" for r in rows))
    for key in ("early_ms", "drift_ms"):
        values = np.abs([r[key] for r in rows])
        print(key, "absolute quantiles", np.quantile(values, [0.25, 0.5, 0.75, 0.9]).round(1))
