# Running experiments

## Timing contract

All bar numbers are zero-based. A bar contains four beats. The outgoing bar belongs to the current deck and the incoming bar to the selected track. The overlap includes its first sample and excludes the endpoint. A swap bar is relative to the beginning of that overlap.

```json
{"track_id":"a73f","outgoing_bar":96,"incoming_bar":8,"transition_bars":16,"target_bpm":126.0,"style":"bass_swap","bass_swap_bar":8}
```

Actual identifiers are full SHA-256 file hashes. A source bar starts at `first_downbeat + bar * 240 / source_bpm` seconds. The speed ratio is `target_bpm / source_bpm`. Divide source elapsed time by speed to get elapsed output time. For a track entering at bar J and global frame F, bar K maps to `F + round((K-J) * 240 * 44100 / target_bpm)`. Each overlap uses `round(transition_bars * 240 * 44100 / target_bpm)` frames. Stored starts are authoritative. Grid rounding can differ by one frame between adjacent intervals.

The schema rejects extra fields and nonfinite values. Execution checks identities, tempo, remaining audio, swap bounds, reuse and overlap with previous transitions. Each set has a fixed BPM. Gain chooses a high-capacity compatible cluster and reserves enough remaining material assuming four-bar minimum overlaps. The search is greedy, so it can miss a feasible plan.

Loudness normalization targets −16 LUFS with a −3 dB sample-peak allowance and at most 12 dB boost. The output knee starts at 0.85 and approaches 0.95. This is sample-peak protection. Intersample peaks and device behavior remain unmeasured.

## Data

```sh
gain data prepare ~/Music/house --seed 7 --output data
gain data validate data/train.jsonl
gain data import /path/to/djmix-dataset.json --format djmix --output data/raw
gain data import /path/to/mix0001.align.jsonl --format raveform --output data/raw
gain data split data/raw/djmix.jsonl --seed 7 --output data/partitions
```

`gain data prepare` reads an optional `metadata.jsonl` in the music folder. Each line needs `file_name` and `artist`. It then keeps every artist in one split.

`gain data measure data/train.jsonl --output data/measured` renders every legal action and stores its reward in the row. Single-step training and validation then replay those rewards without the recordings. The [FMA workflow](../.github/workflows/fma.yml) does this on GitHub for 137 openly licensed house and techno tracks chosen by `examples/fma.py`. It uploads features, rewards and attribution, never audio.

Each import writes one file named after the dataset in the output directory. Use separate output directories for different annotation files. Raveform also accepts mixes or tracks JSONL, track beat JSON, structure JSON and individual human beat CSV files. Imported rows retain the original annotation, filename, dataset, license, known IDs and provenance. Some large connected datasets cannot be split without discarding links. The splitter rejects fewer than three disjoint groups.

Each JSONL line is one object. Use `source` from `human`, `estimated`, `synthetic`, `heuristic`, `rendered`, `metadata` or `preference`. Include all exposed track IDs in `tracks`, including negatives and history. Optional `artists` and `mix` join related rows into the same partition. Local preparation partitions byte-identical files before generating candidates. It cannot recognize alternate encodings, artists or remasters by itself. Supply canonical IDs and artist groups when available.

| Row type | Additional fields |
| --- | --- |
| Raw annotation | `annotation`, `dataset`, `file`, `license`. Curate the task before training. |
| Full decision | `observation` contains current track, position, energy target, history, candidates, cues and legal `actions`. `answer` equals one action. |
| Replayable episode | Add `paths` mapping IDs to authorized local files, `bpm`, `duration` in seconds and `curve`. Generated rows have these fields. The trainer verifies hashes and regenerated features. |
| Cue-only SFT | Give a task-specific observation without `actions` and label only known fields in `answer`. |
| Preference | Store blind `pair`, `purpose`, `vote` and timestamp. Export adds `chosen` and `rejected` action objects. |

For example, this synthetic cue-only row illustrates the format.

```json
{"source":"synthetic","tracks":["fixture"],"observation":{"task":"choose the outgoing bar","candidate_bars":[8,16],"energy_after":[0.7,0.2]},"answer":{"outgoing_bar":16}}
```

## Training

Use `uv sync --extra train --extra listen`. Set `TINKER_API_KEY` in the environment for remote work. The commands below only prepare local inputs and estimates.

```sh
gain train sft --dataset data/train.jsonl --validation data/validation.jsonl --steps 10 --seed 7 --dry-run
gain train rl --dataset data/train.jsonl --validation data/validation.jsonl --steps 10 --group-size 8 --dry-run
gain train dpo --dataset data/pairs.jsonl --steps 5 --dry-run
```

Remove `--dry-run` to submit. Check the storage rate with `tinker billing checkpoint-storage` before using `--save`. A paid storage plan bills every checkpoint, including those from the free model. Use `--save` to persist both an optimizer checkpoint and sampler weights with a 24-hour TTL. Use `--resume tinker://...` with the state path and `--start-step N` for the dataset offset. Supply the same model, dataset and seed. Use the sampler path with `gain mix --policy inkling --weights tinker://...`. Gain checks checkpoint base model identity before use. The default log is `runs/train.jsonl`. Use a separate `--log` for each run. The final entry records token counts, estimated training-run spend including validation, and any checkpoint paths.

- **SFT** trains rank-16 LoRA on one shuffled example per update, cycling deterministically. The official renderer masks the prompt and trains the assistant response and stop token. Validation reports token loss, structured and legal fractions, exact label match and rendered reward on valid replayable examples. Matching a heuristic measures imitation.

  Validation uses one greedy sample per example. It runs before and after the updates in one session, so you can compare trained weights with the starting model without saving a checkpoint. The log keeps every decision under `cases`. `rendered_reward` averages legal decisions only. `reply_tokens` is the mean generated length, including reasoning, and `truncated` is the fraction stopped at the 4,096-token limit. Truncated replies count against validity. When interpreting rendered rewards, check how many samples were legal. A run with zero legal actions has no rendered score.
- **RL** can continue from supervised updates in one session with `--sft-steps`, which needs no stored checkpoint. `--batch-size` sets the situations per update. It samples a group from a fresh policy snapshot, with temperature 1. The Cookbook centers total returns within that group and constructs per-token training data. Gain submits one importance-sampling update, skipping constant-return groups. This is group-relative policy gradient without PPO clipping, a KL penalty or a full GRPO implementation. Sample negative log likelihood estimates on-policy surprisal. `--episode-steps 2` allows subsequent state-dependent decisions using the same frozen sampler. Returns sum over steps, so monitor episode length. `--rendered` measures audio during training. Dry runs step the local simulator and reserve full context for uncertain future prompts.
- **DPO** uses the Cookbook DPO loss at beta 0.1 with a frozen base-model reference, even on resume. It sums masked action log probabilities and submits gradients via `forward_backward_custom`. Reference scoring uses the full shifted sequence. Only decisive training votes are exported.

## Reward audit

Every legal transition has components in [0, 1]. Invalid actions terminate the episode at −1. Repetition is illegal. Beat alignment (linear to zero at 50 ms), bar alignment, pre-protection clipping, validity and novelty are diagnostics excluded from the default mean. An unmeasured beat lag is null in metrics. Its grid score assumes nominal alignment.

| Default component | Definition |
| --- | --- |
| Phrase, harmony | Fraction of cues on inferred phrases, and distance on the circle of fifths after mapping relative minors. Unknown key scores 0.5. |
| Continuity, trajectory | One minus absolute difference of normalized bar activity across decks, or between incoming activity and the desired curve. Activity combines RMS relative to track loudness with flux. |
| Loudness | One minus absolute LU difference divided by six, floored at zero. Simulation estimates the first and last bar from cached band power. Rendering compares the first and last two seconds. |
| Masking | One minus the dot product of mid and high spectral power shares. Bands split at 180 and 3,000 Hz. |
| Bass | The larger of low-frequency buildup above the louder endpoint bar and dropout below the quieter one, scored from 0 to 6 dB. Rendering measures low-passed audio. Simulation applies the fade gains to cached band power and assumes partly coherent kicks. |
| Stretch | One minus the larger relative speed change divided by 0.08. |
| Activity | Both cue windows must exceed 0.08 mean activity for this point. |

Default weights are equal for inspection. Supply a nonnegative JSON map such as `{"trajectory":2,"harmony":1,"loudness":1}` with `--reward-weights` for evaluation or RL. Omitted keys have zero weight. Run `gain audit --dataset data/test.jsonl --rendered` to see dispersion, leave-one-component-out winner changes, length bias, silent windows and simulation agreement. `within_case_spearman` and `simulated_winner_regret` matter most, because a policy chooses among actions for one situation. Look for repeated near-duplicates, flat energy, silence and long overlaps. A high proxy score cannot establish listener preference.

## Comparisons

```sh
gain evaluate --dataset data/test.jsonl --against data/train.jsonl --policies random,heuristic,inkling --rendered
gain evaluate --dataset data/test.jsonl --policies heuristic,sft,rl,dpo --sft-weights "$SFT" --rl-weights "$RL" --dpo-weights "$DPO" --rendered
gain evaluate --dataset data/test.jsonl --policies inkling,audio,both --model thinkingmachines/Inkling-Small --dry-run
gain listen --dataset data/test.jsonl --against data/train.jsonl --purpose test --policies heuristic,inkling
gain compare --feedback data/votes.jsonl
```

Use a single model tier per invocation. The three audio conditions retain identical action lists, task and history. Audio-only omits feature summaries but retains legal numeric controls. Every unique cue contributes three seconds starting on its downbeat. The official encoder runs locally. Remove `--dry-run` only with permission to transmit excerpts. Paid sampling or training requires `--allow-paid --budget-usd 1` or another explicit dollar limit. Estimates use uncached catalog rates, upper-bound completion lengths, and two attempts per model decision. They exclude separate storage fees, pricing changes and provider-side billing adjustments. There is no automatic paid upgrade.

Model decisions get one retry on malformed or illegal replies, then a logged heuristic fallback. The benchmark reports first-try validity, fallback frequency and executed reward separately. RL scores invalid samples directly. The benchmark uses single-transition situations with each eligible track as opener. It reports decision latency, technical metrics and 1,000 resampled paired mean differences. Use independently held-out libraries for generalization claims. A full-library run is exploratory.

The Gradio UI binds to loopback. It matches outgoing bar and duration, skips identical decisions, attenuates to a shared integrated loudness and randomizes A/B order. Collect training and test feedback on disjoint track splits. The win-rate denominator includes decisive test votes only. Ties and double rejections are counted separately. The local JSONL contains file paths and model identities for replay. Keep it private.
