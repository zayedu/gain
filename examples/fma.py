"""Fetch CC BY and CC0 dance tracks from the Free Music Archive.

Run with `uv run --with huggingface_hub python examples/fma.py data/fma`.
The default pool is house and techno. `--pool electronic` selects other electronic tracks at
similar tempos by artists who are absent from the default pool.
metadata.jsonl keeps the artist, license and source link needed for attribution.
"""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import soundfile

from gain.library import inspect

SOURCES = {
    "Lucasgitguy-co/FMA-CC-BY-Text-to-Music": "a016b4627b903ee95a44b362fd584810bc903b67",
    "Lucasgitguy-co/FMA-CC0-Text-to-Music": "c0db247d55ca7fe6c07dfbd7890c95569210aefc",
}


def fetch(repo, name, folder):
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            repo, name, repo_type="dataset", revision=SOURCES[repo], local_dir=folder, token=False
        )
    )


def select(rows, pool="house"):
    core = {"House", "Techno"}
    known = {r["artist"].casefold() for r in rows if core & set(r["genres"])}
    if pool == "electronic":
        rows = [r for r in rows if r["artist"].casefold() not in known]
        genres, low, high, per_artist = {"Electronic", "Dance"}, 115, 135, 4
    else:
        genres, low, high, per_artist = core, 108, 142, 10
    counts = Counter()
    for row in sorted(rows, key=lambda r: r["fma_track_id"]):
        bpm = row.get("bpm")
        if (
            genres & set(row["genres"])
            and 150 <= row["duration_s"] <= 720
            and (low <= bpm <= high if bpm else pool == "house")
            and counts[row["artist"]] < per_artist
        ):
            counts[row["artist"]] += 1
            yield row


def analyzed(path):
    try:
        track = inspect(path)
        return track.summary() | {"phrases": track.phrases}
    except (ValueError, soundfile.LibsndfileError) as exc:
        # Unsupported or corrupt files would stop a library scan. Report and skip them.
        path.unlink()
        return {"error": str(exc)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pool", choices=("house", "electronic"), default="house")
    parser.add_argument("--list", action="store_true", help="select without downloading audio")
    args = parser.parse_args()
    rows = []
    for repo in SOURCES:
        listing = fetch(repo, "metadata.jsonl", args.output / "listing" / repo.split("/")[1])
        rows += [json.loads(x) | {"source": repo} for x in listing.read_text().splitlines()]
    rows = list(select(rows, args.pool))
    print(len(rows), "tracks by", len({r["artist"] for r in rows}), "artists")
    if args.list:
        raise SystemExit
    with ThreadPoolExecutor(8) as pool:
        paths = list(pool.map(lambda r: fetch(r["source"], r["file_name"], args.output), rows))
    with ProcessPoolExecutor() as pool:
        reports = list(pool.map(analyzed, paths))
    for label, good in (("metadata.jsonl", True), ("skipped.jsonl", False)):
        kept = [
            json.dumps(r | {"analysis": a}, ensure_ascii=False)
            for r, a in zip(rows, reports, strict=True)
            if ("error" not in a) == good
        ]
        (args.output / label).write_text("".join(x + "\n" for x in kept))
        print(label, len(kept))
