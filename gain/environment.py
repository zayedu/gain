import random
from dataclasses import dataclass

from .policy import State, candidates, observation, shortlist
from .rewards import Reward, aggregate, evaluate, invalid
from .transitions import Action


@dataclass
class Episode:
    state: State
    limit: int = 1
    rendered: bool = False
    steps: int = 0

    @property
    def actions(self):
        if self.steps >= self.limit or self.state.remaining <= 0:
            return []
        return shortlist(self.state, candidates(self.state))

    def observe(self):
        options = self.actions
        return observation(self.state, options) if options else None

    def step(self, action: Action | None, weights=None) -> tuple[Reward, bool]:
        options = self.actions
        if not options:
            raise ValueError("Episode already terminated")
        if action not in options:
            self.steps = self.limit
            return invalid(action is not None and action.track_id in self.state.history), True
        result = evaluate(self.state, action, self.rendered, weights)
        self.state = self.state.advance(action)
        self.steps += 1
        return result, not self.actions


@dataclass
class Replay:
    """Single decision with rendered rewards measured in advance, so it needs no audio."""

    actions: list[Action]
    rewards: list[dict]

    def step(self, action: Action | None, weights=None) -> tuple[Reward, bool]:
        if action not in self.actions:
            return invalid(), True
        components = self.rewards[self.actions.index(action)]["components"]
        return Reward(aggregate(components, weights), components, {}), True


def situations(tracks, vibe="", curve="rise"):
    for a in sorted(tracks.values(), key=lambda t: t.id):
        if not a.mix_out or a.lufs is None:
            continue
        duration = a.duration * 2
        s = State(tracks, [a.id], 0, a.bpm, duration, duration, vibe, curve)
        if candidates(s):
            yield s


def variations(tracks, count, seed, vibe=""):
    """Yield other libraries, positions and energy targets for each opening track."""
    for a in sorted(tracks.values(), key=lambda t: t.id):
        if not a.mix_out or a.lufs is None:
            continue
        rng = random.Random(f"{seed}:{a.id}")
        others = sorted(tracks.keys() - {a.id})
        for _ in range(count):
            pool = rng.sample(others, min(len(others), max(2, round(len(others) * 0.6))))
            duration = a.duration * rng.uniform(2, 6)
            s = State(
                {k: tracks[k] for k in [a.id, *pool]},
                [a.id],
                rng.randrange(0, max(1, a.bars // 2), 8),
                a.bpm,
                duration * rng.uniform(0.4, 1),
                duration,
                vibe,
                rng.choice(["rise", "peak", "constant"]),
            )
            if candidates(s):
                yield s
