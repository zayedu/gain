import json
import random
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from .analysis import loudness
from .data import dump, episode_row
from .environment import Episode
from .mixer import render_transition
from .policy import choose
from .transitions import SR

VOTES = ("A is better", "B is better", "Tie", "Both are bad")


def match(clips):
    levels = [loudness(x, SR) for x in clips]
    if None in levels:
        raise ValueError("Cannot compare silent clips")
    target = min(-18.0, *levels)
    return [
        x * np.float32(10 ** ((target - level) / 20))
        for x, level in zip(clips, levels, strict=True)
    ]


def comparison(state, rng, policies, models, purpose):
    options = Episode(state).actions
    # Identical bar count and outgoing cue keep listening time and context matched.
    groups = {}
    for a in options:
        groups.setdefault((a.outgoing_bar, a.transition_bars), []).append(a)
    eligible = [v for v in groups.values() if len(v) > 1]
    if not eligible:
        return None
    options = rng.choice(eligible)
    pairs = []
    for name in policies:
        model = models.get(name)
        act = model.choose(state, options) if model else choose(state, options, name, rng)
        if model and model.last["fallback"]:
            raise ValueError("Model fell back. Discarding comparison.")
        pairs.append(
            {
                "policy": name,
                "model": model.identifier if model else None,
                "action": act.model_dump(),
            }
        )
    if pairs[0]["action"] == pairs[1]["action"]:
        return None
    rng.shuffle(pairs)
    audio = []
    for pair in pairs:
        act = next(a for a in options if a.model_dump() == pair["action"])
        audio.append(render_transition(state.current, state.tracks[act.track_id], act)[0])
    record = episode_row(state, options) | {
        "source": "preference",
        "pair": pairs,
        "purpose": purpose,
    }
    return record, match(audio)


def vote(record, choice, path: Path):
    if choice not in VOTES or not record:
        raise ValueError("Select a preference for the current pair")
    path.parent.mkdir(parents=True, exist_ok=True)
    row = record | {"vote": choice, "timestamp": datetime.now(UTC).isoformat()}
    with path.open("a") as f:
        f.write(json.dumps(row, allow_nan=False) + "\n")


def preferences(rows, output):
    examples = []
    for row in rows:
        if row["purpose"] != "train" or row["vote"] not in VOTES[:2]:
            continue
        idx = VOTES.index(row["vote"])
        examples.append(
            row | {"chosen": row["pair"][idx]["action"], "rejected": row["pair"][1 - idx]["action"]}
        )
    dump(output, examples)
    return {"exported": len(examples), "excluded": len(rows) - len(examples)}


def app(states, policies, models, path, purpose, seed):
    import gradio as gr

    rng = random.Random(seed)
    states = list(states)
    rng.shuffle(states)

    def next_pair():
        while states:
            pair = comparison(states.pop(), rng, policies, models, purpose)
            if pair:
                record, clips = pair
                # Only numeric PCM crosses into browser-visible components.
                return record, *[(SR, np.rint(x * 32767).astype(np.int16)) for x in clips], ""
        return None, None, None, "No more distinct pairs."

    def submit(record, choice):
        if record is None or choice is None:
            raise gr.Error("Load a pair and select an answer.")
        vote(record, choice, path)
        return *next_pair(), None

    with gr.Blocks(analytics_enabled=False, title="Gain listening test") as ui:
        state = gr.State()
        gr.Markdown("Listen to both transitions at the same volume.")
        left = gr.Audio(label="A", interactive=False, buttons=[])
        right = gr.Audio(label="B", interactive=False, buttons=[])
        choice = gr.Radio(list(VOTES), label="Which transition do you prefer?")
        submit_button = gr.Button("Save and continue")
        status = gr.Markdown()
        ui.load(next_pair, outputs=[state, left, right, status], api_visibility="private")
        submit_button.click(
            submit, [state, choice], [state, left, right, status, choice], api_visibility="private"
        )
    return ui
