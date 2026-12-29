import hashlib
import json
import os
import sqlite3
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

from .analysis import VERSION, Track, analyze

EXTENSIONS = {".wav", ".flac", ".mp3"}


def digest(path: Path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def connect():
    folder = Path(os.environ.get("GAIN_HOME", Path.home() / ".gain"))
    folder.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(folder / "library.sqlite")
    db.execute("CREATE TABLE IF NOT EXISTS tracks(path PRIMARY KEY, hash, params, result)")
    return db


def inspect(path: Path, checkpoint: Path | None = None) -> Track:
    path = path.expanduser().resolve(strict=True)
    if path.suffix.lower() not in EXTENSIONS:
        raise ValueError(f"Unsupported format: {path}. Use WAV, FLAC or MP3.")
    identity = digest(path)
    params = f"{VERSION}:{digest(checkpoint) if checkpoint else 'onset'}"
    with closing(connect()) as db:
        row = db.execute(
            "SELECT result FROM tracks WHERE path=? AND hash=? AND params=?",
            (str(path), identity, params),
        ).fetchone()
        if row:
            return Track(**json.loads(row[0]))
        track = analyze(path, identity, str(checkpoint.resolve()) if checkpoint else None)
        db.execute(
            "INSERT OR REPLACE INTO tracks VALUES (?,?,?,?)",
            (str(path), identity, params, json.dumps(asdict(track), allow_nan=False)),
        )
        db.commit()
        return track


def library():
    with closing(connect()) as db:
        return [
            Track(**json.loads(row[0]))
            for row in db.execute("SELECT result FROM tracks ORDER BY path")
        ]


def scan(folder: Path, checkpoint: Path | None = None, exclude: Path | None = None):
    if not folder.is_dir():
        raise ValueError(f"Not a directory: {folder}")
    items = {}
    for path in sorted(folder.rglob("*")):
        if path.suffix.lower() in EXTENSIONS and path.is_file() and path.resolve() != exclude:
            track = inspect(path, checkpoint)
            items.setdefault(track.id, track)
    if not items:
        raise ValueError(f"No WAV, FLAC or MP3 files in {folder}")
    return items
