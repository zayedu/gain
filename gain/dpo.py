from .training import datum


def objective(data, policy, reference, beta=0.1):
    import torch
    from tinker_cookbook.preference.train_dpo import compute_dpo_loss

    weights = [torch.tensor(d.loss_fn_inputs["weights"].data, dtype=torch.float32) for d in data]

    def sums(logprobs):
        return [torch.dot(lp.float(), w) for lp, w in zip(logprobs, weights, strict=True)]

    p, q = sums(policy), sums(reference)
    return compute_dpo_loss(p[::2], p[1::2], q[::2], q[1::2], beta)


def update(client, reference, r, row, budget):
    import torch

    batch = [datum(r, row["observation"], row[k]) for k in ("chosen", "rejected")]
    lengths = sum(d.model_input.length for d in batch)
    budget.reserve(prefill=lengths + 2, train=lengths)
    logprobs = []
    for d in batch:
        full = d.model_input.append_int(int(d.loss_fn_inputs["target_tokens"].data[-1]))
        logprobs.append(torch.tensor(reference.compute_logprobs(full).result()[1:]))

    def loss(data, policy):
        return objective(data, policy, logprobs)

    return client.forward_backward_custom(batch, loss).result().metrics
