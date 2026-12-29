import itertools
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from .data import dump, load
from .environment import Episode
from .policy import choose
from .preferences import VOTES
from .rewards import WEIGHTS, aggregate, evaluate


def mean(xs):
    numbers = [x for x in xs if x is not None]
    return float(np.mean(numbers)) if numbers else None


def interval(xs, seed):
    if len(xs) < 2:
        return None
    rng = np.random.default_rng(seed)
    # Resample matched observations together for a difference interval.
    return np.quantile(
        [np.mean(rng.choice(xs, len(xs))) for _ in range(1000)], [0.025, 0.975]
    ).tolist()


def benchmark(
    states, policies, models, output: Path, seed=0, rendered=False, weights=None, feedback=None
):
    rng = random.Random(seed)
    records = []
    for idx, s in enumerate(states):
        options = Episode(s).actions
        for name in policies:
            model = models.get(name)
            start = time.perf_counter()
            act = model.choose(s, options) if model else choose(s, options, name, rng)
            latency = time.perf_counter() - start
            fast = evaluate(s, act, weights=weights)
            result = evaluate(s, act, True, weights) if rendered else fast
            log = model.last if model else {}
            records.append(
                {
                    "case": idx,
                    "current": s.current.id,
                    "policy": name,
                    "seed": seed,
                    "model_id": model.identifier if model else None,
                    "action": act.model_dump(),
                    "target": s.target,
                    "latency_s": latency,
                    "simulated": fast.value,
                    "reward": result.value,
                    "components": result.components,
                    "metrics": result.metrics,
                    "rendered": rendered,
                    "first_valid": not log.get("invalid"),
                    "fallback": False,
                    "cost_usd": 0.0,
                    **log,
                }
            )
    if not records:
        raise ValueError("No eligible benchmark situations")
    dump(output, records)
    result = compare(records, feedback)
    output.with_suffix(".summary.json").write_text(json.dumps(result, indent=2))
    return result


def compare(records, feedback=None):
    groups = defaultdict(dict)
    seed = records[0]["seed"]
    for r in records:
        groups[r["policy"]][r["case"]] = r
    summary = {}
    for name, rows in groups.items():
        rows = list(rows.values())
        reward = [r["reward"] for r in rows]
        speed = [v for r in rows for v in r["metrics"]["speed"]]
        peaks = [r["metrics"]["unprotected_peak"] for r in rows]
        summary[name] = {
            "n": len(rows),
            "first_valid": mean([r["first_valid"] for r in rows]),
            "fallback": mean([r["fallback"] for r in rows]),
            "mean_reward": mean(reward),
            "reward_ci95": interval(reward, seed),
            "std": float(np.std(reward)),
            "reward_quantiles": np.quantile(reward, [0.1, 0.5, 0.9]).tolist(),
            "components": {
                k: mean([r["components"][k] for r in rows]) for k in rows[0]["components"]
            },
            "beat_error_ms": mean([r["metrics"]["beat_error_ms"] for r in rows]),
            "loudness_abs_lu": mean([abs(r["metrics"]["loudness_delta_lu"]) for r in rows]),
            "clipping_before_protection": mean([x > 1 for x in peaks if x is not None]),
            "speed_min_median_max": np.quantile(speed, [0, 0.5, 1]).tolist(),
            "energy_mae": mean([r["metrics"]["energy_error"] for r in rows]),
            "distinct_targets": len({r["action"]["track_id"] for r in rows}),
            "decision_ms": mean([r["latency_s"] * 1000 for r in rows]),
            "inference_usd": sum(r["cost_usd"] for r in rows),
            "mean_prompt_tokens": mean([r.get("prompt_tokens") for r in rows]),
            "simulation_mae": mean(
                [abs(r["simulated"] - r["reward"]) for r in rows if r["rendered"]]
            ),
        }
    paired = {}
    for a, b in itertools.combinations(groups, 2):
        common = sorted(groups[a].keys() & groups[b].keys())
        diffs = [groups[a][i]["reward"] - groups[b][i]["reward"] for i in common]
        paired[f"{a} minus {b}"] = {
            "n": len(diffs),
            "mean": mean(diffs),
            "ci95": interval(diffs, seed),
        }
    return {
        "policies": summary,
        "paired": paired,
        "human": wins(load(feedback)) if feedback else {},
    }


def wins(rows):
    counts = defaultdict(Counter)
    for row in rows:
        if row["purpose"] != "test":
            continue
        for i, candidate in enumerate(row["pair"]):
            choice = VOTES.index(row["vote"])
            counts[candidate["policy"]][
                (
                    "tie"
                    if choice == 2
                    else "both_bad"
                    if choice == 3
                    else "win"
                    if i == choice
                    else "loss"
                )
            ] += 1
    return {
        k: dict(c)
        | {"decisive_rate": c["win"] / (c["win"] + c["loss"]) if c["win"] + c["loss"] else None}
        for k, c in counts.items()
    }


def audit(states, rendered=False):
    rows = []
    ranks, regrets = [], []
    changes = Counter()
    cases = 0
    for s in states:
        acts = Episode(s).actions
        if not acts:
            continue
        cases += 1
        scores = [evaluate(s, a) for a in acts]
        best = int(np.argmax([x.value for x in scores]))
        for k in WEIGHTS:
            perturbed = WEIGHTS | {k: 0.0}
            changes[k] += int(
                np.argmax([aggregate(r.components, perturbed) for r in scores]) != best
            )
        actual = [evaluate(s, a, True) if rendered else None for a in acts]
        rows.extend(zip(acts, scores, actual, strict=True))
        if rendered:
            fast, slow = ([r.value for r in rs] for rs in (scores, actual))
            regrets.append(max(slow) - slow[best])
            if np.ptp(fast) > 1e-9 and np.ptp(slow) > 1e-9:
                ranks.append(float(spearmanr(fast, slow).statistic))
    if not rows:
        raise ValueError("No candidates to audit")
    values = [x.value for _, x, _ in rows]
    actual = [y.value for _, _, y in rows if y]
    return {
        "cases": cases,
        "actions": len(rows),
        "reward_quantiles": np.quantile(values, [0, 0.25, 0.5, 0.75, 1]).tolist(),
        "component_variance": {
            k: float(np.var([x.components[k] for _, x, _ in rows if k in x.components]))
            for k in rows[0][1].components
        },
        "winner_changes_without_component": dict(changes),
        "mean_by_length": {
            n: mean([x.value for a, x, _ in rows if a.transition_bars == n]) for n in (4, 8, 16, 32)
        },
        "silent_regions": sum(x.components["activity"] == 0 for _, x, _ in rows),
        "rendered_mae": mean([abs(x.value - y.value) for _, x, y in rows if y]),
        "pearson": float(np.corrcoef(values, actual)[0, 1])
        if actual and np.std(actual) * np.std(values) > 0
        else None,
        # Policies choose within a situation, so pooled correlation is not enough.
        "within_case_spearman": mean(ranks),
        "simulated_winner_regret": mean(regrets),
        "simulated_winner_agreement": mean([r < 1e-9 for r in regrets]),
    }


def table(report):
    lines = ["policy               n   valid  fallback   reward   energy MAE    ms/decision"]
    for k, m in report["policies"].items():
        lines.append(
            f"{k:18} {m['n']:3} {m['first_valid']:7.2%} {m['fallback']:9.2%} "
            f"{m['mean_reward']:8.4f} {m['energy_mae']:12.4f} {m['decision_ms']:14.2f}"
        )
    return "\n".join(lines)
