import csv
import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
from pathlib import Path

from .environment import Episode, Replay, situations, variations
from .library import inspect, scan
from .policy import State, score
from .rewards import evaluate
from .transitions import Action

SPLITS = ("train", "validation", "test")
SOURCES = {"human", "estimated", "synthetic", "heuristic", "rendered", "preference", "metadata"}


def dump(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")


def validate(row):
    if (
        row["source"] not in SOURCES
        or not isinstance(row["tracks"], list)
        or not row["tracks"]
        or not all(isinstance(t, str) and t for t in row["tracks"])
    ):
        raise ValueError("Expected provenance and nonempty track IDs")
    json.dumps(row, allow_nan=False)
    if "observation" in row:
        obs = row["observation"]
        if "actions" in obs:
            options = [Action.model_validate(a) for a in obs["actions"]]
            if not options or not {
                obs["current"]["id"],
                *obs["history"],
                *(a.track_id for a in options),
                *(t["id"] for t in obs["candidates"]),
            } <= set(row["tracks"]):
                raise ValueError("Missing candidate track IDs")
            for key in ("answer", "chosen", "rejected"):
                if key in row and Action.model_validate(row[key]) not in options:
                    raise ValueError("Label is outside candidate list")
            if "rewards" in row and len(row["rewards"]) != len(options):
                raise ValueError("Expected one measured reward per action")
        if "chosen" in row and (
            row["source"] != "preference"
            or row.get("purpose") != "train"
            or row["chosen"] == row["rejected"]
        ):
            raise ValueError("Invalid pair")
    return row


def load(path: Path):
    rows = []
    with path.open() as f:
        for i, line in enumerate(f, 1):
            try:
                rows.append(validate(json.loads(line)))
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{i}: invalid example: {exc}") from exc
    if not rows:
        raise ValueError(f"Empty dataset: {path}")
    return rows


def summary(rows):
    return {
        "rows": len(rows),
        "tracks": len({t for r in rows for t in r["tracks"]}),
        "sources": dict(Counter(r["source"] for r in rows)),
    }


def keys(row):
    yield from ("track:" + s for s in row["tracks"])
    yield from ("artist:" + s.casefold() for s in row.get("artists", []))
    if row.get("mix"):
        yield "mix:" + row["mix"]


def disjoint(*parts):
    seen = set()
    for rows in parts:
        current = {k for r in rows for k in keys(r)}
        if seen & current:
            raise ValueError(f"Split leakage: {min(seen & current)}")
        seen.update(current)


def split(rows, seed=0):
    # Connected components prevent indirect leaks through shared mixes or artists.
    parents = {}

    def root(k):
        parents.setdefault(k, k)
        while parents[k] != k:
            parents[k] = parents[parents[k]]
            k = parents[k]
        return k

    for row in rows:
        first, *others = keys(row)
        for k in others:
            parents[root(k)] = root(first)
    groups = defaultdict(list)
    for row in rows:
        groups[root(next(keys(row)))].append(row)
    blocks = list(groups.values())
    random.Random(seed).shuffle(blocks)
    if len(blocks) < 3:
        raise ValueError(
            "Need three disjoint components. Split the raw library before making observations."
        )
    parts = {s: [] for s in SPLITS}
    for block in sorted(blocks, key=len, reverse=True):
        partition = min(
            SPLITS, key=lambda label: len(parts[label]) / (0.7 if label == "train" else 0.15)
        )
        parts[partition].extend(block)
    disjoint(*parts.values())
    return parts


def episode_row(s, actions):
    from .policy import observation

    obs = observation(s, actions)
    ids = sorted({*s.history, *(a.track_id for a in actions)})
    return {
        "tracks": ids,
        "observation": obs,
        "paths": {k: s.tracks[k].path for k in ids},
        "bpm": s.bpm,
        "duration": s.duration,
        "curve": s.curve,
    }


def restore(row):
    obs = row["observation"]
    tracks = {k: inspect(Path(row["paths"][k])) for k in row["tracks"]}
    if any(t.id != k for k, t in tracks.items()):
        raise ValueError("Dataset audio changed")
    s = State(
        tracks,
        obs["history"],
        obs["position"],
        row["bpm"],
        obs["remaining_seconds"],
        row["duration"],
        obs["vibe"],
        row["curve"],
    )
    from .policy import observation

    selected = [Action.model_validate(a) for a in obs["actions"]]
    legal = Episode(s).actions
    if not set(selected) <= set(legal) or observation(s, selected) != obs:
        raise ValueError("Stale observation. Regenerate with this analyzer and policy.")
    return s


def episode(row, limit=1, rendered=False):
    if "rewards" in row and limit == 1:
        actions = [Action.model_validate(a) for a in row["observation"]["actions"]]
        return Replay(actions, row["rewards"])
    return Episode(restore(row), limit, rendered)


def measure(row):
    s = restore(row)
    rewards = []
    for a in row["observation"]["actions"]:
        fast, slow = (evaluate(s, Action(**a), render) for render in (False, True))
        rewards.append(
            {"value": slow.value, "components": slow.components, "simulated": fast.value}
        )
    return row | {"rewards": rewards}


def best(row):
    # Label with the highest measured reward. This is a proxy optimum, not an expert choice.
    i = max(range(len(row["rewards"])), key=lambda i: row["rewards"][i]["value"])
    return row | {"source": "rendered", "answer": row["observation"]["actions"][i]}


def measure_all(rows, workers=None):
    with ProcessPoolExecutor(workers) as pool:
        yield from pool.map(measure, rows)


def demonstrations(tracks, vibe="", curve="rise", extra=0, seed=0):
    for s in chain(situations(tracks, vibe, curve), variations(tracks, extra, seed, vibe)):
        options = Episode(s).actions
        answer = max(options, key=lambda a: score(s, a))
        yield episode_row(s, options) | {"source": "heuristic", "answer": answer.model_dump()}


def prepare(folder: Path, output: Path, seed: int, vibe="", curve="rise", extra=0, holdout=0.15):
    if not 0 < holdout < 0.5:
        raise ValueError("Holdout must be between 0 and 0.5 for each evaluation split")
    tracks = scan(folder)
    if len(tracks) < 6:
        raise ValueError("Need at least six distinct tracks for three two-track splits")
    # An optional metadata.jsonl with file_name and artist keeps artists in one split.
    listing = folder / "metadata.jsonl"
    names = {
        str((folder / r["file_name"]).resolve()): r["artist"]
        for r in (read_records(listing) if listing.exists() else [])
    }
    artists = {k: names[t.path] for k, t in tracks.items() if t.path in names}
    groups = defaultdict(list)
    for k in sorted(tracks):
        groups[artists.get(k, k).casefold()].append(k)
    blocks = list(groups.values())
    random.Random(seed).shuffle(blocks)
    n = max(2, round(holdout * len(tracks)))
    subsets = {label: [] for label in SPLITS}
    for block in blocks:
        label = next((x for x in ("validation", "test") if len(subsets[x]) < n), "train")
        subsets[label].extend(block)
    parts = {}
    for label, subset in subsets.items():
        rows = list(demonstrations({k: tracks[k] for k in subset}, vibe, curve, extra, seed))
        for row in rows:
            if known := sorted({artists[k] for k in row["tracks"] if k in artists}):
                row["artists"] = known
            # Situations that share a playing artist are not independent.
            current = row["observation"]["current"]["id"]
            row["cluster"] = artists.get(current, current)
        if not rows:
            raise ValueError(
                f"No compatible pairs for {label}. Try a larger library or another seed."
            )
        parts[label] = rows
    disjoint(*parts.values())
    for label, rows in parts.items():
        dump(output / f"{label}.jsonl", rows)
    return {k: summary(v) for k, v in parts.items()}


def read_records(path):
    if path.suffix == ".jsonl":
        with path.open() as f:
            for line in f:
                yield json.loads(line)
    else:
        data = json.loads(path.read_text())
        if isinstance(data, dict) and ("id" in data or "track_id" in data):
            yield data
        else:
            yield from data if isinstance(data, list) else data.values()


def imported(path: Path, dataset: str):
    provenance = {
        "dataset": dataset,
        "file": path.name,
        "license": "CC-BY-4.0" if dataset == "raveform" else "unspecified",
    }
    if dataset == "raveform" and path.name.endswith(".beat.csv"):
        identity = path.name.removesuffix(".beat.csv").split(".")[-1]
        with path.open() as f:
            beats = [
                {"time": float(r["time"]), "downbeat": int(r["downbeat"]), "section": r["section"]}
                for r in csv.DictReader(f)
            ]
        yield provenance | {"tracks": [identity], "source": "human", "annotation": beats}
        return
    for item in read_records(path):
        base = provenance | {"annotation": item}
        if "tracklist" in item:
            ids = [t["id"] for t in item["tracklist"] if t.get("id")]
            if ids:
                yield base | {"tracks": ids, "mix": item["id"], "source": "metadata"}
        elif dataset == "raveform" and "mixin_time_track" in item:
            yield base | {
                "tracks": [item["track_id"]],
                "mix": item["mix_id"],
                "source": "estimated",
            }
        elif dataset == "raveform" and "beats" in item and "track_id" in item:
            yield base | {"tracks": [item["track_id"]], "source": "estimated"}
        elif dataset == "raveform" and "id" in item:
            yield base | {
                "tracks": [item["id"]],
                "source": "human" if "sections" in item else "metadata",
            }
        else:
            raise ValueError(f"Unrecognized {dataset} schema in {path}")
