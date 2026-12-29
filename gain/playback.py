import bisect
import select
import sys
import tempfile
import time
from collections import deque
from pathlib import Path

import numpy as np
import soundfile as sf

from .sets import Plan, render
from .transitions import SR

BLOCK = 2048
DEPTH = 48


class Player:
    def __init__(self, p: Plan):
        self.plan = p
        self.queue = deque(maxlen=DEPTH)
        self.position = 0
        self.paused = False
        self.underruns = 0
        self.stopped = False

    @property
    def index(self):
        return bisect.bisect_right(self.plan.starts, self.position) - 1

    def status(self):
        tracks = self.plan.tracks
        i = self.index
        return {
            "current": Path(tracks[i].path).stem,
            "upcoming": Path(tracks[i + 1].path).stem if i + 1 < len(tracks) else None,
            "played_s": self.position / SR,
            "underruns": self.underruns,
            "paused": self.paused,
            "decision_s": [d["latency_s"] for d in self.plan.decisions],
        }

    def fill(self, source):
        while len(self.queue) < DEPTH:
            x = source.read(BLOCK, dtype="float32", always_2d=True)
            if not len(x):
                break
            self.queue.append(x)

    def command(self, key, source):
        if key in ("pause", "resume", "play"):
            self.paused = key == "pause"
        elif key == "skip":
            if self.index + 1 == len(self.plan.starts):
                self.stopped = True
                return
            paused = self.paused
            self.paused = True
            self.position = self.plan.starts[self.index + 1]
            self.queue.clear()
            source.seek(self.position)
            self.fill(source)
            self.paused = paused
        elif key == "quit":
            self.stopped = True
        return self.status()

    def callback(self, out, frames, clock, status):
        if status:
            self.underruns += 1
        if self.paused or self.stopped or not self.queue:
            out.fill(0)
            if not self.paused and not self.stopped:
                self.underruns += 1
            return
        block = self.queue.popleft()
        n = len(block)
        out[:n] = block
        if n < frames:
            out[n:].fill(0)
        self.position += n
        if self.position >= self.plan.frames:
            self.stopped = True


def play(p: Plan, virtual=False):
    player = Player(p)
    # Precompute every decision and stretch before opening PortAudio, so model
    # or disk latency during rendering cannot interrupt playback.
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "mix.wav"
        render(p, path)
        with sf.SoundFile(path) as source:
            player.fill(source)
            if virtual:
                out = np.empty((BLOCK, 2), dtype="float32")
                while not player.stopped:
                    player.callback(out, BLOCK, None, None)
                    player.fill(source)
            else:
                import sounddevice as sd

                print("Commands: pause, resume, skip, status, quit", file=sys.stderr)
                with sd.OutputStream(
                    samplerate=SR,
                    blocksize=BLOCK,
                    channels=2,
                    dtype="float32",
                    callback=player.callback,
                ) as stream:
                    try:
                        while not player.stopped:
                            if not stream.active:
                                raise RuntimeError("Audio stream stopped unexpectedly")
                            player.fill(source)
                            if sys.stdin.isatty() and select.select([sys.stdin], [], [], 0)[0]:
                                print(player.command(input().strip(), source), file=sys.stderr)
                            time.sleep(0.015)
                    except (KeyboardInterrupt, EOFError):
                        player.stopped = True
    return player.status()
