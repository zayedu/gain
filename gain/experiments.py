import json
import sys
from pathlib import Path

from .benchmark import audit, benchmark, compare, table
from .data import disjoint, load, restore
from .environment import Episode, situations
from .inkling import MAX_REPLY, Budget, Inkling, policy_prompt, price, renderer
from .library import inspect, library, scan
from .preferences import app, preferences


def states_for(args):
    if args.dataset:
        rows = load(args.dataset)
        if args.against:
            disjoint(rows, load(args.against))
        return [restore(row) for row in rows]
    tracks = (
        scan(args.library)
        if args.library
        else {
            t.id: t
            for past in library()
            if Path(past.path).exists()
            for t in [inspect(Path(past.path))]
        }
    )
    if args.against:
        disjoint([{"tracks": list(tracks)}], load(args.against))
    return list(situations(tracks, args.vibe, args.curve))


def estimate(args, names, states):
    if any(
        n not in ("heuristic", "random", "inkling", "audio", "both", "sft", "rl", "dpo")
        for n in names
    ):
        raise ValueError("Unknown policy")
    remote = [n for n in names if n not in ("heuristic", "random")]
    if not remote:
        return {"cases": len(states), "estimated_usd_upper": 0.0}
    # Cost preview has no service client. A paid run still requires explicit flags.
    r = renderer(args.model)
    estimates = {}
    for name in remote:
        mode = name if name in ("audio", "both") else args.mode
        lengths = [
            policy_prompt(r, s, Episode(s).actions, mode, args.model)[0].length for s in states
        ]
        counts = [sum(lengths) * 2, MAX_REPLY * len(states) * 2, 0]
        estimates[name] = {"tokens_upper": counts, "estimated_usd_upper": price(args.model, counts)}
    return {
        "cases": len(states),
        "model": args.model,
        "policies": estimates,
        "estimated_usd_upper": sum(v["estimated_usd_upper"] for v in estimates.values()),
    }


def policy_models(args, names):
    budget = Budget(args.model, args.allow_paid, args.budget_usd)
    models = {}
    for name in names:
        if name in ("random", "heuristic"):
            continue
        if name in ("sft", "rl", "dpo"):
            weights = getattr(args, name + "_weights")
            if not weights:
                raise ValueError(f"Provide --{name}-weights for {name}")
        elif name in ("inkling", "audio", "both"):
            weights = args.weights
        else:
            raise ValueError(f"Unknown policy {name}")
        mode = name if name in ("audio", "both") else args.mode
        models[name] = Inkling(budget, args.seed, weights, mode)
    return models


def experiment(args):
    if args.cmd == "export":
        return preferences(load(args.feedback), args.output)
    if args.cmd == "compare":
        rows = [json.loads(x) for x in args.results.read_text().splitlines()]
        if not rows:
            raise ValueError("Empty benchmark")
        result = compare(rows, args.feedback)
        print(table(result), file=sys.stderr)
        return result
    states = states_for(args)
    if not states:
        raise ValueError("Provide two or more compatible analyzed tracks or a prepared --dataset")
    if args.cmd == "audit":
        return audit(states, args.rendered)
    names = args.policies.split(",")
    if len(set(names)) != len(names):
        raise ValueError("Provide distinct policies")
    if args.cmd == "evaluate":
        preview = estimate(args, names, states)
        if args.dry_run:
            return preview
        if preview["estimated_usd_upper"]:
            print(json.dumps(preview), file=sys.stderr, flush=True)
            if preview["estimated_usd_upper"] > args.budget_usd:
                raise ValueError("Benchmark exceeds estimated token budget")
    models = policy_models(args, names)
    if args.cmd == "listen":
        if len(names) != 2:
            raise ValueError("Choose two policies")
        ui = app(states, names, models, args.feedback, args.purpose, args.seed)
        ui.launch(server_name="127.0.0.1", share=False, footer_links=[], enable_monitoring=False)
        return None
    weights = json.loads(args.reward_weights.read_text()) if args.reward_weights else None
    result = benchmark(
        states, names, models, args.output, args.seed, args.rendered, weights, args.feedback
    )
    print(table(result), file=sys.stderr)
    return result
