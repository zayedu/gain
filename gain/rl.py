from dataclasses import replace

import numpy as np

from .data import episode
from .inkling import collect, messages, parse_action, prompt, reply, sample, submit


def training_batch(paths):
    from tinker_cookbook.completers import TokensWithLogprobs
    from tinker_cookbook.rl.data_processing import assemble_training_data, compute_advantages
    from tinker_cookbook.rl.types import Trajectory, TrajectoryGroup, Transition

    trajectories = []
    for path in paths:
        transitions = []
        for idx, (context, seq, reward) in enumerate(path):
            ac = TokensWithLogprobs(
                list(seq.tokens), list(seq.logprobs), seq.stop_reason, seq.sequence_id
            )
            transitions.append(Transition(context, ac, float(reward), idx == len(path) - 1))
        trajectories.append(Trajectory(transitions, transitions[-1].ob))
    group = TrajectoryGroup(trajectories, [0.0] * len(paths), [{} for _ in paths])
    if np.ptp(group.get_total_rewards()) < 1e-8:
        return []
    batch, _ = assemble_training_data(
        [group], compute_advantages([group]), include_provenance=False
    )
    # Cookbook adds a diagnostics mask. The importance-sampling kernel expects
    # targets, behavior logprobs and advantages only.
    return [
        replace(d, loss_fn_inputs={k: v for k, v in d.loss_fn_inputs.items() if k != "mask"})
        for d in batch
    ]


def rollout(client, r, rows, budget, group_size, seed, rendered, limit=1, weights=None):
    sampler = client.save_weights_and_get_sampling_client().result()
    groups = []
    for i, row in enumerate(rows):
        context, parser = prompt(r, messages(row["observation"]))
        first = (seed * len(rows) + i) * 1000
        # A seeded request returns identical copies when num_samples exceeds one.
        pending = [
            submit(sampler, r, context, budget, first + k, temperature=1.0)
            for k in range(group_size)
        ]
        groups.append((row, context, parser, first + group_size, pending))
    batch, rewards, spreads, results, logprobs = [], [], [], [], []
    for row, first_context, first_parser, next_seed, pending in groups:
        start = episode(row, limit, rendered)
        paths = []
        for future in pending:
            [seq] = collect(future, budget)
            env = replace(start)
            path = []
            context, parser = first_context, first_parser
            while True:
                try:
                    act = parse_action(reply(parser, seq.tokens), env.actions)
                except ValueError:
                    act = None
                result, done = env.step(act, weights)
                results.append(result)
                logprobs.extend(seq.logprobs)
                path.append((context, seq, result.value))
                if done:
                    break
                context, parser = prompt(r, messages(env.observe()))
                [seq] = sample(sampler, r, context, budget, next_seed, 1, 1.0)
                next_seed += 1
            paths.append(path)
        returns = [sum(step[2] for step in path) for path in paths]
        rewards.extend(returns)
        spreads.append(float(np.std(returns)))
        batch.extend(training_batch(paths))
    metrics = {
        "reward": float(np.mean(rewards)),
        "group_std": float(np.mean(spreads)),
        "varied_groups": float(np.mean([x > 1e-8 for x in spreads])),
        "transitions": len(results),
        "invalid_rate": sum(x.value < 0 for x in results) / len(results),
        "skipped": not batch,
        "sample_nll": -float(np.mean(logprobs)),
        "components": {
            k: float(np.mean([x.components[k] for x in results if k in x.components]))
            for k in set().union(*(x.components for x in results))
        },
    }
    if batch:
        budget.reserve(train=sum(d.model_input.length for d in batch))
        client.forward_backward(batch, loss_fn="importance_sampling").result()
    return metrics
