"""Compare two ways to measure beat alignment on random transitions between recordings.

There is no ground truth here. Report coverage, agreement between separate halves of a passage,
and agreement between the methods.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from gain.analysis import analyze
from gain.mixer import kick_offset, measure_alignment, read
from gain.transitions import samples


def load(path):
    try:
        track = analyze(path, path.stem)
    except Exception as exc:
        print("skipped", path.name, exc)
        return None
    return track if track.bars >= 48 and track.lufs is not None else None


def milliseconds(x, y, bpm):
    a, b = kick_offset(x, bpm), kick_offset(y, bpm)
    if a is None or b is None:
        return None
    beat = 60 / bpm
    return 1000 * abs((b - a + beat / 2) % beat - beat / 2)


def compare(job):
    a, b, i, j = job
    bpm = (a.bpm + b.bpm) / 2
    frames = samples(16, bpm)
    x, y = (read(t, cue, bpm, frames, cache=False) for t, cue in ((a, i), (b, j)))
    half = frames // 2
    parts = (slice(None), slice(None, half), slice(half, None))
    row = {"files": [a.path, b.path], "cues": [i, j], "bpm": bpm}
    for name, method in (("old", measure_alignment), ("new", milliseconds)):
        row[name] = [method(x[p], y[p], bpm) for p in parts]
    row["offsets"] = [kick_offset(z, bpm) for z in (x, y)]
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = sorted(p for p in args.folder.rglob("*") if p.suffix in (".mp3", ".wav"))
    rng = np.random.default_rng(0)
    with ProcessPoolExecutor() as pool:
        tracks = [t for t in pool.map(load, paths) if t]
        jobs = []
        for _ in range(100 * args.count):
            a, b = (tracks[k] for k in rng.choice(len(tracks), 2, replace=False))
            if abs(a.bpm / b.bpm - 1) < 0.08 and len(jobs) < args.count:
                jobs.append((a, b, *(int(rng.integers(0, (t.bars - 16) // 4)) * 4 for t in (a, b))))
        rows = list(pool.map(compare, jobs))
    args.output.write_text("".join(json.dumps(r) + "\n" for r in rows))
    for name in ("old", "new"):
        whole = np.array([np.nan if r[name][0] is None else r[name][0] for r in rows])
        halves = [abs(r[name][1] - r[name][2]) for r in rows if None not in r[name][1:]]
        known = whole[~np.isnan(whole)]
        print(
            name,
            f"measured {len(known) / len(rows):.2f}",
            f"halves measured {len(halves) / len(rows):.2f}",
            f"halves within 5 ms {np.mean(np.array(halves) < 5):.2f}",
            f"under 20 ms {np.mean(known < 20):.2f} over 100 ms {np.mean(known > 100):.2f}",
        )
    both = [(r["old"][0], r["new"][0]) for r in rows if None not in (r["old"][0], r["new"][0])]
    gap = np.abs(np.diff(both, axis=1))
    print("both", len(both), f"methods within 5 ms {np.mean(gap < 5):.2f}")
