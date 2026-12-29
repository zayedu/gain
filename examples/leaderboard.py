"""Score logged training runs on one measured validation file and draw the leaderboard.

A score of 0 is a random legal choice and 100 is the best rendered action every time.
Logs named NAME-s1.jsonl, NAME-s2.jsonl and so on count as seeds of one policy.
"""

import argparse
import json
import re
from collections import defaultdict
from html import escape
from pathlib import Path

import numpy as np

from gain.data import load


def key(action):
    return json.dumps(action, sort_keys=True)


def bootstrap(clusters, seed=0, count=5000):
    # Resample whole artists. Their situations share recordings and mastering.
    members = np.array([clusters == c for c in np.unique(clusters)], dtype=float)
    picks = np.random.default_rng(seed).integers(len(members), size=(count, len(members)))
    return members[picks].sum(1)


def scores(measured, logs, skip=0):
    rows = load(measured)
    clusters = np.array([r.get("cluster", r["observation"]["current"]["id"]) for r in rows])
    tables = [
        {
            key(a): r["value"]
            for a, r in zip(row["observation"]["actions"], row["rewards"], strict=True)
        }
        for row in rows
    ]
    chance = np.array([np.mean(list(t.values())) for t in tables])
    best = np.array([max(t.values()) for t in tables])
    policies = {
        "Heuristic": [np.array([t[key(r["answer"])] for t, r in zip(tables, rows, strict=True)])]
    }
    if all("simulated" in r for row in rows for r in row["rewards"]):
        policies["Best estimate"] = [
            np.array([max(r["rewards"], key=lambda x: x["simulated"])["value"] for r in rows])
        ]
    baselines = list(policies)
    legal = defaultdict(list)
    for path in logs:
        for entry in map(json.loads, path.read_text().splitlines()):
            if "phase" not in entry:
                continue
            # Training validates on several sets in one file. Score one of them.
            cases = entry["cases"][skip : skip + len(rows)]
            if len(cases) != len(rows) or any(
                "action" in c and key(c["action"]) not in t
                for c, t in zip(cases, tables, strict=True)
            ):
                raise SystemExit(f"{path} used a different validation file")
            name = f"{re.sub(r'-s[0-9]+$', '', path.stem)} {entry['phase']}"
            # An unusable reply earns the random expectation.
            values = [
                t[key(c["action"])] if "action" in c else x
                for t, c, x in zip(tables, cases, chance, strict=True)
            ]
            policies.setdefault(name, []).append(np.array(values))
            legal[name].append(np.mean([c["legal"] for c in cases]))
    weights = bootstrap(clusters)
    span = best - chance
    bar = np.mean(policies[baselines[-1]], axis=0)
    result = []
    for name, seeds in policies.items():
        # Seeds are repeats of a situation, not additional situations.
        values = np.mean(seeds, axis=0)

        def score(x):
            draws = 100 * (weights @ x) / (weights @ span)
            return [float(100 * x.sum() / span.sum()), *np.quantile(draws, [0.025, 0.975])]

        result.append(
            {
                "name": name,
                "trained": name not in baselines,
                "seeds": len(seeds),
                "legal": float(np.mean(legal[name])) if name in legal else 1.0,
                "reward": float(values.mean()),
                "score": score(values - chance),
                "lead": score(values - bar),
            }
        )
    result.sort(key=lambda r: -r["score"][0])
    return result, len(rows), len(set(clusters)), baselines[-1]


def draw(result, situations, artists, title):
    left, right, top, step = 250, 70, 118, 44
    width, height = 960, top + step * len(result) + 78
    low = min(0, 10 * np.floor(min(r["score"][1] for r in result) / 10))
    high = max(100, 10 * np.ceil(max(r["score"][2] for r in result) / 10))

    def x(v):
        return left + (v - low) / (high - low) * (width - left - right)

    base = top + step * len(result)
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="system-ui, -apple-system, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="24" y="38" font-size="21" font-weight="600" fill="#191919">{escape(title)}</text>',
        f'<text x="24" y="61" font-size="13" fill="#666666">Gain transition score. 0 = random '
        f"legal choice, 100 = best rendered choice. {situations} situations, {artists} held-out "
        "artists or tracks.</text>",
    ]
    for i, (label, color) in enumerate((("Trained model", "#257de0"), ("Baseline", "#9c9c9c"))):
        out.append(
            f'<rect x="{24 + 130 * i}" y="80" width="12" height="12" rx="3" fill="{color}"/>'
            f'<text x="{42 + 130 * i}" y="90.5" font-size="12.5" fill="#666666">{label}</text>'
        )
    out.append(
        '<path d="M266 86h22M266 81v10M288 81v10" stroke="#191919" stroke-width="1.5"/>'
        '<text x="296" y="90.5" font-size="12.5" fill="#666666">95% interval over artists</text>'
    )
    for tick in np.arange(low, high + 1, 20):
        color = "#c2c2c2" if tick == 0 else "#e7e7e7"
        out.append(
            f'<path d="M{x(tick):.1f} {top - 6}V{base}" stroke="{color}"/>'
            f'<text x="{x(tick):.1f}" y="{base + 18}" font-size="12" fill="#666666" '
            f'text-anchor="middle">{tick:.0f}</text>'
        )
    for i, r in enumerate(result):
        middle = top + step * i + step / 2
        value, lower, upper = r["score"]
        start, end = sorted((x(0), x(value)))
        color = "#257de0" if r["trained"] else "#9c9c9c"
        detail = f"{r['seeds']} seed{'s' * (r['seeds'] > 1)}, {r['legal']:.0%} usable"
        if not r["trained"]:
            detail = "no language model"
        out.append(
            f'<text x="{left - 14}" y="{middle - 1:.1f}" font-size="14" fill="#191919" '
            f'text-anchor="end">{escape(r["name"])}</text>'
            f'<text x="{left - 14}" y="{middle + 14:.1f}" font-size="11" fill="#666666" '
            f'text-anchor="end">{detail}</text>'
            f'<rect x="{start:.1f}" y="{middle - 11:.1f}" width="{end - start:.1f}" height="22" '
            f'rx="4" fill="{color}"/>'
            f'<path d="M{x(lower):.1f} {middle:.1f}H{x(upper):.1f}M{x(lower):.1f} '
            f'{middle - 5:.1f}v10M{x(upper):.1f} {middle - 5:.1f}v10" stroke="#191919" '
            'stroke-width="1.5"/>'
            f'<text x="{max(x(upper), end) + 9:.1f}" y="{middle + 5:.1f}" font-size="14" '
            f'font-weight="600" fill="#191919">{value:.0f}</text>'
        )
    out.append(
        f'<text x="24" y="{height - 16}" font-size="11.5" fill="#666666">Engineered audio reward, '
        "not listener preference. Unusable replies score as random.</text></svg>"
    )
    return "\n".join(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measured", type=Path)
    parser.add_argument("logs", type=Path, nargs="*")
    parser.add_argument("--skip", type=int, default=0, help="logged cases before this file's")
    parser.add_argument("--chart", type=Path, help="write an SVG")
    parser.add_argument("--label", action="append", default=[], help="NAME=Shown name")
    parser.add_argument("--title", default="Which policy picks the best DJ transition?")
    args = parser.parse_args()
    result, situations, artists, bar = scores(args.measured, args.logs, args.skip)
    print(f"{situations} situations, {artists} artists or tracks. Lead is against {bar}.")
    width = max(len(r["name"]) for r in result)
    for r in result:
        value, low, high = r["score"]
        lead, below, above = r["lead"]
        print(
            f"{r['name']:{width}} score {value:5.1f} [{low:5.1f}, {high:5.1f}]  "
            f"lead {lead:+5.1f} [{below:+5.1f}, {above:+5.1f}]  reward {r['reward']:.4f}  "
            f"usable {r['legal']:.0%}  seeds {r['seeds']}"
        )
    labels = dict(x.split("=", 1) for x in args.label)
    result = [r | {"name": labels.get(r["name"], r["name"])} for r in result]
    if args.chart:
        args.chart.parent.mkdir(parents=True, exist_ok=True)
        args.chart.write_text(draw(result, situations, artists, args.title))
