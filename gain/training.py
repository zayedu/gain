import json
import random
import sys

import numpy as np

from .data import disjoint, episode, load, restore
from .inkling import (
    MAX_REPLY,
    Budget,
    collect,
    messages,
    parse_action,
    price,
    prompt,
    renderer,
    reply,
    service,
    submit,
    verify_weights,
)
from .rewards import evaluate
from .transitions import Action


def datum(r, obs, answer):
    import torch
    from tinker_cookbook.supervised.common import datum_from_model_input_weights
    from tml_renderers.tinker import training_example_to_tinker_model_input_and_weights

    [example] = r.render_for_sft(messages(obs, answer))
    inputs, weights = training_example_to_tinker_model_input_and_weights(example)
    if not 0 < sum(weights) < len(weights) or inputs.length > 65536:
        raise ValueError("Invalid assistant loss mask or example exceeds context")
    return datum_from_model_input_weights(inputs, torch.tensor(weights))


def loss(batch, result):
    weighted = tokens = 0.0
    for d, out in zip(batch, result.loss_fn_outputs, strict=True):
        weights = np.array(d.loss_fn_inputs["weights"].data)
        weighted -= np.dot(weights, out["logprobs"].data)
        tokens += weights.sum()
    return float(weighted / tokens)


def validate(client, r, rows, budget, seed):
    sampler = client.save_weights_and_get_sampling_client().result()
    results = []
    prompts = [prompt(r, messages(row["observation"])) for row in rows]
    # Queue every case before waiting for the first reply.
    pending = [submit(sampler, r, c, budget, seed, temperature=0.0) for c, _ in prompts]
    for row, (_, parser), future in zip(rows, prompts, pending, strict=True):
        obs = row["observation"]
        [seq] = collect(future, budget)
        answer = row.get("answer", row.get("chosen"))
        metrics = {
            "structured": 0.0,
            "legal": 0.0,
            "exact": 0.0,
            "truncated": float(seq.stop_reason == "length"),
            "reply_tokens": len(seq.tokens),
        }
        if answer is not None:
            batch = [datum(r, obs, answer)]
            budget.reserve(train=batch[0].model_input.length)
            metrics["loss"] = loss(batch, client.forward(batch, "cross_entropy").result())
        if seq.stop_reason == "length":
            results.append(metrics)
            continue
        try:
            text = reply(parser, seq.tokens)
            if "actions" not in obs:
                obj = json.loads(text)
                metrics.update(
                    structured=float(isinstance(obj, dict)),
                    exact=float(obj == answer),
                    legal=float(isinstance(obj, dict) and obj.keys() == answer.keys()),
                )
            else:
                Action.model_validate_json(text)
                metrics["structured"] = 1.0
                act = parse_action(text, [Action(**a) for a in obs["actions"]])
                metrics.update(legal=1.0, exact=float(act.model_dump() == answer))
        except ValueError:
            pass
        else:
            # Audio or dataset failures should fail the run, not disappear as
            # malformed model replies.
            if "actions" in obs:
                metrics["action"] = act.model_dump()
                if "rewards" in row:
                    metrics["rendered_reward"] = episode(row).step(act)[0].value
                elif "paths" in row:
                    metrics["rendered_reward"] = evaluate(restore(row), act, True).value
        results.append(metrics)
    # The reward averages legal decisions only. Compare it alongside the legal fraction.
    keys = sorted(set().union(*results) - {"action"})
    return {k: float(np.mean([m[k] for m in results if k in m])) for k in keys}, results


def workload(method, rows, r, group, validation, limit=1, weights=None):
    counts = [0, 0, 0]
    for row in rows:
        if "observation" not in row:
            raise ValueError("Raw annotations require a curated observation and task label first")
        obs = row["observation"]
        if method == "rl":
            env = episode(row, limit)
            while True:
                if not env.actions:
                    raise ValueError("No valid environment action")
                reward, done = env.step(env.actions[0], weights)
                if reward.value < 0:
                    raise ValueError("Invalid transition in training observation")
                if done:
                    break
            # Future prompts depend on sampled actions. Bound each by the context limit.
            extra = group * (limit - 1)
            counts[0] += (65536 - MAX_REPLY) * extra
            counts[1] += MAX_REPLY * extra
            counts[2] += 65536 * extra
            length = prompt(r, messages(obs))[0].length
            counts[0] += length * group
            counts[1] += MAX_REPLY * group
            counts[2] += (length + MAX_REPLY) * group
        else:
            keys = ("answer",) if method == "sft" else ("chosen", "rejected")
            for key in keys:
                if key not in row or not isinstance(row[key], dict):
                    raise ValueError(f"Expected {key} object for {method}")
                n = datum(r, obs, row[key]).model_input.length
                counts[2] += n
                if method == "dpo":
                    counts[0] += n + 1
    # Validation runs before and after training.
    for row in validation * 2:
        obs = row["observation"]
        counts[0] += prompt(r, messages(obs))[0].length
        counts[1] += MAX_REPLY
        answer = row.get("answer", row.get("chosen"))
        if answer is not None:
            counts[2] += datum(r, obs, answer).model_input.length
    return counts


def train(args):
    import tinker

    from .inkling import FREE

    if min(args.steps, args.batch_size) < 1 or args.sft_steps < 0:
        raise ValueError("Need positive steps and batch size")
    if args.sft_steps and args.method != "rl":
        raise ValueError("--sft-steps applies to rl")
    if args.method == "dpo" and args.batch_size > 1:
        raise ValueError("DPO uses one pair per update")
    if args.group_size < 2 or not 0 < args.lr < 1 or args.start_step < 0:
        raise ValueError("Need positive steps, valid learning rate and group size >= 2")
    r = renderer(args.model)
    rows = load(args.dataset)
    validation = load(args.validation) if args.validation else []
    disjoint(rows, validation)
    random.Random(args.seed).shuffle(rows)
    size = args.batch_size

    def batches(start, count):
        return [
            [rows[i % len(rows)] for i in range(step * size, (step + 1) * size)]
            for step in range(start, start + count)
        ]

    # Reinforcement learning can follow supervised updates in the same session.
    warmup = batches(args.start_step, args.sft_steps)
    chosen = batches(args.start_step + args.sft_steps, args.steps)
    if args.episode_steps < 1:
        raise ValueError("Provide a positive episode length")
    weights = json.loads(args.reward_weights.read_text()) if args.reward_weights else None
    counts = workload(
        args.method, sum(chosen, []), r, args.group_size, validation, args.episode_steps, weights
    )
    if warmup:
        extra = workload("sft", sum(warmup, []), r, args.group_size, validation[:0])
        for row in validation:
            context = prompt(r, messages(row["observation"]))[0].length
            extra = [
                extra[0] + context,
                extra[1] + MAX_REPLY,
                extra[2] + (datum(r, row["observation"], row["answer"]).model_input.length),
            ]
        counts = [a + b for a, b in zip(counts, extra, strict=True)]
    report = {
        "method": args.method,
        "model": args.model,
        "steps": args.steps,
        "sft_steps": args.sft_steps,
        "batch_size": size,
        "episode_steps": args.episode_steps,
        "weights_config": weights,
        "rendered": args.rendered,
        "seed": args.seed,
        "train_rows": len(rows),
        "validation_rows": len(validation),
        "max_reply_tokens": MAX_REPLY,
        "tokens_upper": counts,
        "estimated_usd_upper": price(args.model, counts),
        "dry_run": args.dry_run,
    }
    if args.dry_run:
        return report
    if args.save:
        print(
            "Checkpoint storage for 24h is billed separately on paid storage plans.",
            file=sys.stderr,
        )
    print(json.dumps(report), file=sys.stderr, flush=True)
    budget = Budget(args.model, args.allow_paid, args.budget_usd)
    if args.model != FREE and report["estimated_usd_upper"] > budget.limit:
        raise ValueError("Run exceeds token budget")
    remote = service()
    if args.resume:
        verify_weights(remote, args.resume, args.model)
        client = remote.create_training_client_from_state_with_optimizer(
            args.resume, base_model=args.model
        ).result()
    else:
        client = remote.create_lora_training_client(
            base_model=args.model, rank=16, seed=args.seed
        ).result()
    if args.method == "dpo":
        reference = remote.create_sampling_client(base_model=args.model).result()
    args.log.parent.mkdir(parents=True, exist_ok=True)
    with args.log.open("a") as log:
        print(
            json.dumps(
                report
                | {
                    "lr": args.lr,
                    "dataset": str(args.dataset),
                    "resume": args.resume,
                    "start_step": args.start_step,
                    "group": args.group_size,
                }
            ),
            file=log,
            flush=True,
        )

        def measure(phase):
            report[phase], cases = validate(client, r, validation, budget, args.seed)
            print(json.dumps({"phase": phase, "cases": cases}), file=log, flush=True)
            print(json.dumps({phase: report[phase]}), file=sys.stderr, flush=True)

        if validation and not args.skip_before:
            measure("before")
        schedule = [("sft", b) for b in warmup] + [(args.method, b) for b in chosen]
        for step, (method, group) in enumerate(schedule, args.start_step):
            if validation and warmup and step == args.start_step + len(warmup):
                measure("warm")
            if method == "sft":
                batch = [datum(r, row["observation"], row["answer"]) for row in group]
                budget.reserve(train=sum(d.model_input.length for d in batch))
                result = client.forward_backward(batch, loss_fn="cross_entropy").result()
                metrics = {"loss": loss(batch, result)}
            elif method == "rl":
                from .rl import rollout

                metrics = rollout(
                    client,
                    r,
                    group,
                    budget,
                    args.group_size,
                    args.seed + step,
                    args.rendered,
                    args.episode_steps,
                    weights,
                )
            else:
                from .dpo import update

                metrics = update(client, reference, r, group[0], budget)
            if not metrics.get("skipped"):
                client.optim_step(tinker.AdamParams(learning_rate=args.lr)).result()
            entry = {
                "step": step + 1,
                "method": method,
                **metrics,
                "tokens": budget.tokens,
                "estimated_usd": budget.spent,
            }
            print(json.dumps(entry), file=log, flush=True)
            print(json.dumps(entry), file=sys.stderr, flush=True)
        if validation:
            measure("after")
        if args.save:
            name = f"gain-{args.method}-{step + 1}"
            report["state"] = client.save_state(name, ttl_seconds=86400).result().path
            report["weights"] = (
                client.save_weights_for_sampler(name, ttl_seconds=86400).result().path
            )
        report.update(estimated_usd=budget.spent, tokens=budget.tokens)
        print(json.dumps(report), file=log)
    return report
