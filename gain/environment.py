from dataclasses import dataclass

from .policy import State, candidates, observation, shortlist
from .rewards import Reward, evaluate, invalid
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


def situations(tracks, vibe="", curve="rise"):
    for a in sorted(tracks.values(), key=lambda t: t.id):
        if not a.mix_out or a.lufs is None:
            continue
        duration = a.duration * 2
        s = State(tracks, [a.id], 0, a.bpm, duration, duration, vibe, curve)
        if candidates(s):
            yield s
