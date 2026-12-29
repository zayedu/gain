"""Compare logged training runs on one measured validation file."""

import argparse
import json
from pathlib import Path

import numpy as np

from gain.data import load


def interval(diff, seed=0):
    picks = np.random.default_rng(seed).integers(len(diff), size=(5000, len(diff)))
    return np.quantile(diff[picks].mean(1), [0.025, 0.975])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measured", type=Path)
    parser.add_argument("logs", type=Path, nargs="*")
    args = parser.parse_args()
    rows = load(args.measured)
    tables = [
        {json.dumps(a, sort_keys=True): r["value"] for a, r in zip(o, row["rewards"], strict=True)}
        for row in rows
        for o in [row["observation"]["actions"]]
    ]
    base = np.array(
        [t[json.dumps(r["answer"], sort_keys=True)] for t, r in zip(tables, rows, strict=True)]
    )
    policies = {
        "random (expected)": (np.array([np.mean(list(t.values())) for t in tables]), ""),
        "heuristic": (base, ""),
        "best rendered": (np.array([max(t.values()) for t in tables]), ""),
    }
    if all("simulated" in r for row in rows for r in row["rewards"]):
        # The strongest baseline without a language model: trust the fast estimate.
        chosen = [max(row["rewards"], key=lambda r: r["simulated"])["value"] for row in rows]
        policies["simulator argmax"] = (np.array(chosen), "")
    for path in args.logs:
        for line in path.read_text().splitlines():
            entry = json.loads(line)
            if "phase" not in entry:
                continue
            cases = entry["cases"]
            if len(cases) != len(rows):
                raise SystemExit(f"{path} used a different validation file")
            # Unusable replies fall back to the heuristic, as they do when mixing.
            values = [
                t[json.dumps(c["action"], sort_keys=True)] if "action" in c else b
                for t, c, b in zip(tables, cases, base, strict=True)
            ]
            legal = np.mean([c["legal"] for c in cases])
            exact = np.mean([c["exact"] for c in cases])
            # Fallbacks flatter a policy that rarely answers, so also score its own choices.
            own = [v - b for v, b, c in zip(values, base, cases, strict=True) if "action" in c]
            note = f"legal {legal:.2f} copies heuristic {exact:.2f}"
            note += f" own choices {np.mean(own):+.4f}" if own else ""
            policies[f"{path.stem} {entry['phase']}"] = (np.array(values), note)
    width = max(map(len, policies))
    for name, (values, note) in policies.items():
        low, high = interval(values - base)
        print(
            f"{name:{width}} {values.mean():.4f}  vs heuristic "
            f"{(values - base).mean():+.4f} [{low:+.4f}, {high:+.4f}]  {note}"
        )
