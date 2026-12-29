# Autonomous improvement loop

Instructions and state for whoever continues the search, human or agent.

## Goal

Beat the heuristic on rendered reward for real house and techno tracks. The reward is an engineered proxy. A higher score does not prove that listeners prefer the mix.

## Rules

- Spend $0. Use only `thinkingmachines/Inkling-2-Mini:peft:65536:free`. Recheck its price before a new batch of runs.
- Never pass `--save`. This account pays $0.10 per GB per month for checkpoint storage.
- Choose between experiments on validation. Evaluate the test split once, for the final configuration.
- Repeat a promising result with at least two more seeds before calling it an improvement.
- Record every run in the table below, including failures. Never commit data, logs, keys or recordings.
- Keep `main` passing `ruff check`, `ruff format --check` and `pytest`. Commit and push at each milestone.

## Setup

```sh
uv sync --all-extras
gh workflow run fma.yml   # only if no artifact from the last 3 days exists
gh run download --name fma --dir data/fma
```

The artifact holds `data/measured/{train,validation,test}.jsonl`, with rendered rewards for every legal action, and `data/fma/fma/metadata.jsonl` with attribution. In the commands below `MEASURED` is `data/fma/measured`. Training needs no audio. Remote runs need `TINKER_API_KEY` from the environment or `.env.tinker`.

If the artifact cannot be downloaded, rebuild it locally. This needs `huggingface.co` and `*.hf.co`, about 1.3 GB of disk and roughly ten minutes on four cores. The recordings are CC BY or CC0.

```sh
uv run --with huggingface_hub python examples/fma.py data/fma/fma
gain data prepare data/fma/fma --seed 7 --output data/fma/raw
for split in validation test train; do gain data measure data/fma/raw/$split.jsonl --output data/fma/measured; done
```

In a cloud session the key may be added to requests by a proxy, with a placeholder in `TINKER_API_KEY`. Check access with one short free run before queueing several. If it is rejected, stop and ask the user. Do not look for the key elsewhere.

## In flight

Started from a laptop on 2026-12-28, all with rate 1e-4, batch 8 and seed 7 on the real tracks. Their results will be pushed to this file. Do not repeat them unless they are still missing after a few hours.

- `sft-heuristic`: 20 SFT updates on heuristic labels.
- `sft-best`: 20 SFT updates on best rendered actions.
- `rl-a`: 5 SFT updates, then 20 RL updates with group size 8.

Work that does not overlap: check reward sensitivity to filter transitions, improve downbeat and key estimation, and prepare more seeds.

## One experiment

```sh
gain train rl --dataset MEASURED/train.jsonl --validation MEASURED/validation.jsonl \
    --sft-steps 5 --steps 20 --batch-size 8 --group-size 8 --lr 1e-4 --seed 7 --log runs/fma/NAME.jsonl
python examples/leaderboard.py MEASURED/validation.jsonl runs/fma/*.jsonl
```

Watch `varied_groups`. When it falls toward zero, the policy has stopped exploring and updates are skipped. Try fewer supervised steps, a lower learning rate or a larger group.

`gain data best MEASURED/train.jsonl --output data/fma/best` relabels training rows with the best rendered action. Use it for `train sft`. Keep validation unchanged, because the leaderboard reads the heuristic's choice from it.

## Findings so far

These come from synthetic tracks with 15 validation cases.

| Run | Usable replies | Reward, heuristic fallback | Difference from heuristic, 95% interval |
| --- | ---: | ---: | --- |
| Random, expected | 15/15 | 0.8716 | −0.0291 [−0.0376, −0.0216] |
| Heuristic | 15/15 | 0.9007 | |
| Best rendered action | 15/15 | 0.9277 | +0.0270 [+0.0204, +0.0334] |
| Untrained model | 8/15 | 0.8534 | −0.0474 [−0.0765, −0.0187] |
| 20 SFT updates, batch 1, rate 1e-4 | 15/15 | 0.8908 | −0.0099 [−0.0234, +0.0009] |

SFT cut the mean reply from 3,235 to 106 tokens. An earlier RL run was discarded because a seeded request returned identical samples. A two-update RL check after three SFT updates worked, and the sampled negative log likelihood fell from 0.67 to 0.01 in one update.

Real tracks: 137 FMA recordings with no shared artists between splits. There are 82 training, 25 validation and 30 test situations.

| Run | Usable replies | Reward, heuristic fallback | Difference from heuristic, 95% interval |
| --- | ---: | ---: | --- |
| Random, expected | 25/25 | 0.8573 | −0.0402 [−0.0541, −0.0255] |
| Heuristic | 25/25 | 0.8974 | |
| Best rendered action | 25/25 | 0.9287 | +0.0312 [+0.0191, +0.0470] |

Estimated tempo agreed within 1% of the source dataset's automatic estimate on 95% of 110 tracks. Estimated key agreed on 56% of the 39 tracks where both gave one. Neither source is ground truth, and tracks were preselected by listed tempo.

The best rendered action used a filter transition in 27 of 82 training cases. The heuristic chose one once. Filters remove bass from the outgoing deck, so check by ear whether the reward overrates them.

## Open problems

- The bar started on the wrong beat for 9 of 40 synthetic tracks. Check real tracks too.
- Validation is small. Differences below about 0.01 are hard to resolve.
- Phrase and activity scores are nearly constant, so they add no learning signal.
