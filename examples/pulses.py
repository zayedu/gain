"""Generate six non-musical pulse trains for local smoke tests."""

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf


def pulse(path: Path, bpm=120, bars=16, hz=440, sr=16000, offset=0.1, stereo=False):
    t = np.arange(round((bars * 240 / bpm + offset + 0.2) * sr)) / sr
    x = 0.035 * np.sin(2 * np.pi * t * hz)
    for i in range(bars * 4):
        pos = round((offset + i * 60 / bpm) * sr)
        s = np.arange(sr // 15) / sr
        x[pos : pos + len(s)] += (
            (0.7 if i % 4 == 0 else 0.35) * np.exp(-s * 55) * np.cos(2 * np.pi * s * 90)
        )
    sf.write(path, np.column_stack([x, x * 0.9]) if stereo else x, sr)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    folder = parser.parse_args().output
    folder.mkdir(exist_ok=True, parents=True)
    for idx, bpm in enumerate([120, 124, 126, 122, 128, 118]):
        path = folder / f"{idx}.wav"
        if path.exists():
            raise SystemExit(f"Refusing to overwrite {path}")
        pulse(path, bpm, 40, 330 + 70 * idx)
