import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .library import inspect, library, scan
from .mixer import render_transition, write_wav
from .transitions import LENGTHS, STYLES, transition


def duration(value):
    return (
        float(value[:-1]) * {"s": 1, "m": 60, "h": 3600}[value[-1]]
        if value[-1:] in ("s", "m", "h")
        else float(value)
    )


def model_flags(p, *, training=False):
    from .inkling import FREE

    p.add_argument("--model", default=FREE)
    p.add_argument("--allow-paid", action="store_true")
    p.add_argument("--budget-usd", type=float, default=0.0)
    if training:
        return
    p.add_argument("--weights", help="Tinker sampler path")
    p.add_argument("--mode", choices=["features", "audio", "both"], default="features")


def parser():
    root = argparse.ArgumentParser(
        prog="gain",
        description="Analyze local recordings, render DJ sets and evaluate transition policies.",
    )
    commands = root.add_subparsers(dest="cmd", required=True)
    commands.add_parser("library", help="list cached tracks")
    for name, help_text in (
        ("analyze", "scan and cache a directory"),
        ("inspect", "print features for a file"),
        ("transition", "render one two-track overlap"),
    ):
        p = commands.add_parser(name, help=help_text)
        p.add_argument("path", type=Path)
        p.add_argument("--checkpoint", type=Path, help="local Beat This! checkpoint")
    p.add_argument("other", type=Path)
    p.add_argument("--bars", choices=LENGTHS, type=int, default=16)
    p.add_argument("--style", choices=STYLES, default="bass_swap")
    p.add_argument("--target-bpm", type=float)
    p.add_argument("--output", type=Path, default=Path("transition.wav"))
    p = commands.add_parser("render", help="replay a saved set plan")
    p.add_argument("plan", type=Path)
    p.add_argument("--output", type=Path, required=True)
    for name in ("mix", "live"):
        configure_mix(
            commands.add_parser(
                name, help="plan and export a set" if name == "mix" else "play a precomputed set"
            ),
            name,
        )
    for name in ("listen", "evaluate", "audit"):
        p = commands.add_parser(
            name,
            help={
                "listen": "collect blind A/B votes",
                "evaluate": "benchmark matched decisions",
                "audit": "check reward sensitivity",
            }[name],
        )
        group = p.add_mutually_exclusive_group()
        group.add_argument("--dataset", type=Path)
        group.add_argument("--library", type=Path)
        p.add_argument("--against", type=Path, help="reject overlap with training data")
        p.add_argument("--vibe", default="")
        p.add_argument("--curve", choices=["rise", "peak", "constant"], default="rise")
        if name != "listen":
            p.add_argument("--rendered", action="store_true")
        if name == "audit":
            continue
        p.add_argument("--policies", default="heuristic,random")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument(
            "--feedback", type=Path, default=Path("data/votes.jsonl") if name == "listen" else None
        )
        model_flags(p)
        for method in ("sft", "rl", "dpo"):
            p.add_argument(f"--{method}-weights")
        if name == "listen":
            p.add_argument("--purpose", choices=["train", "test"], default="train")
        else:
            p.add_argument("--dry-run", action="store_true")
            p.add_argument("--output", type=Path, default=Path("runs/benchmark.jsonl"))
            p.add_argument("--reward-weights", type=Path)
    p = commands.add_parser("compare", help="summarize a benchmark JSONL file")
    p.add_argument("--results", type=Path, default=Path("runs/benchmark.jsonl"))
    p.add_argument("--feedback", type=Path)
    p = commands.add_parser("export", help="convert decisive training votes to DPO pairs")
    p.add_argument("--feedback", type=Path, default=Path("data/votes.jsonl"))
    p.add_argument("--output", type=Path, default=Path("data/pairs.jsonl"))
    configure_data(commands)
    return root


def configure_mix(p, name):
    if name == "live":
        p.add_argument("--virtual", action="store_true")
    else:
        p.add_argument("--output", type=Path, default=Path("set.wav"))
    p.add_argument("path", type=Path)
    p.add_argument("--duration", type=duration)
    p.add_argument("--curve", choices=["rise", "peak", "constant"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--vibe", default="")
    p.add_argument("--policy", choices=["heuristic", "random", "inkling"], default="heuristic")
    p.add_argument("--checkpoint", type=Path)
    model_flags(p)


def configure_data(commands):
    p = commands.add_parser("data", help="prepare, import, split, validate or measure JSONL")
    p.add_argument(
        "operation", choices=["prepare", "import", "split", "validate", "measure", "best"]
    )
    p.add_argument("path", type=Path)
    p.add_argument("--output", type=Path, default=Path("data"))
    p.add_argument("--format", choices=["djmix", "raveform"], default="raveform")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--vibe", default="")
    p.add_argument("--extra", type=int, default=0, help="varied situations per opening track")
    p.add_argument("--holdout", type=float, default=0.15, help="share of tracks per held-out split")
    p = commands.add_parser("train", help="run or preview a Tinker experiment")
    p.add_argument("method", choices=["sft", "rl", "dpo"])
    p.add_argument("--dataset", type=Path, default=Path("data/train.jsonl"))
    p.add_argument("--validation", type=Path)
    p.add_argument("--log", type=Path, default=Path("runs/train.jsonl"))
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--start-step", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=1, help="situations per update")
    p.add_argument("--sft-steps", type=int, default=0, help="supervised updates before rl")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--episode-steps", type=int, default=1)
    p.add_argument("--reward-weights", type=Path)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--skip-before", action="store_true", help="skip validating starting weights")
    p.add_argument("--rendered", action="store_true")
    p.add_argument("--resume")
    p.add_argument("--save", action="store_true", help="save remote checkpoints for 24 hours")
    model_flags(p, training=True)


def run(args):
    from .inkling import Budget, Inkling
    from .sets import Plan, plan, render

    if args.cmd in ("evaluate", "listen", "compare", "audit", "export"):
        from .experiments import experiment

        return experiment(args)
    if args.cmd == "data":
        from .data import best, dump, imported, load, measure_all, prepare, split, summary, validate

        if args.operation == "prepare":
            return prepare(
                args.path,
                args.output,
                args.seed,
                args.vibe,
                extra=args.extra,
                holdout=args.holdout,
            )
        if args.operation == "import":
            rows = [validate(r) for r in imported(args.path, args.format)]
            dump(args.output / f"{args.format}.jsonl", rows)
            return summary(rows)
        rows = load(args.path)
        if args.operation == "measure":
            rows = list(measure_all(rows))
            dump(args.output / args.path.name, rows)
        if args.operation == "best":
            rows = [best(row) for row in rows]
            dump(args.output / args.path.name, rows)
        if args.operation == "split":
            parts = split(rows, args.seed)
            for label, part in parts.items():
                dump(args.output / f"{label}.jsonl", part)
            return {k: summary(v) for k, v in parts.items()}
        return summary(rows)
    if args.cmd == "train":
        from .training import train

        return train(args)
    if args.cmd == "render":
        return render(Plan.model_validate_json(args.plan.read_text()), args.output)
    if args.cmd in ("mix", "live"):
        tracks = scan(
            args.path, args.checkpoint, args.output.resolve() if args.cmd == "mix" else None
        )
        model = None
        if args.policy == "inkling":
            model = Inkling(
                Budget(args.model, args.allow_paid, args.budget_usd),
                args.seed,
                args.weights,
                args.mode,
            )
        p = plan(tracks, args.duration, args.vibe, args.curve, args.seed, args.policy, model)
        if args.cmd == "live":
            from .playback import play

            return play(p, args.virtual)
        return render(p, args.output, True)
    if args.cmd == "library":
        return [t.summary() | {"path": t.path} for t in library()]
    if args.cmd == "analyze":
        return [t.summary() | {"path": t.path} for t in scan(args.path, args.checkpoint).values()]
    if args.cmd == "inspect":
        track = inspect(args.path, args.checkpoint)
        return asdict(track) | {"bars": track.bars}
    if args.cmd == "transition":
        a, b = inspect(args.path, args.checkpoint), inspect(args.other, args.checkpoint)
        act = transition(a, b, args.bars, args.style, args.target_bpm)
        audio, report = render_transition(a, b, act)
        if args.output.suffix.lower() != ".wav" or args.output.resolve() in (
            args.path.resolve(),
            args.other.resolve(),
        ):
            raise ValueError("Choose a separate output file")
        write_wav(args.output, audio)
        args.output.with_suffix(".json").write_text(json.dumps(report, indent=2))
        return report


def main():
    root = parser()
    try:
        result = run(root.parse_args())
        if result is not None:
            print(json.dumps(result, indent=2, allow_nan=False))
    except ModuleNotFoundError as exc:
        extra = {"gradio": "listen", "sounddevice": "live", "beat_this": "beats"}.get(
            exc.name, "train"
        )
        root.error(f"{exc}. Install the optional dependencies with uv sync --extra {extra}")
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        root.error(str(exc))
