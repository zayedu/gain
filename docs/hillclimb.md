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
gh run download RUN_ID --dir data/parts   # one folder per shard
mkdir -p data/fma/measured
for split in validation test train; do cat data/parts/fma-$split-*/measured/*.jsonl > data/fma/measured/$split.jsonl; done
```

The merged files hold rendered rewards for every legal action. Each shard includes `fma/metadata.jsonl` with attribution. The validation shard also has `fma/grid.jsonl`, which compares beat grids with kicks. In the commands below `MEASURED` is `data/fma/measured`. Training needs no audio. Remote runs need `TINKER_API_KEY` from the environment or `.env.tinker`.

If the artifact cannot be downloaded, rebuild it locally. This needs `huggingface.co` and `*.hf.co`, about 1.3 GB of disk and roughly ten minutes on four cores. The recordings are CC BY or CC0.

```sh
uv run --with huggingface_hub python examples/fma.py data/fma/fma
gain data prepare data/fma/fma --seed 7 --extra 3 --output data/fma/raw
for split in validation test train; do gain data measure data/fma/raw/$split.jsonl --output data/fma/measured; done
```

In a cloud session the key may be added to requests by a proxy, with a placeholder in `TINKER_API_KEY`. Check access with one short free run before queueing several. If it is rejected, stop and ask the user. Do not look for the key elsewhere.

## Status

The search continues in the original laptop session. Do not start a second loop without checking with the user.

The bass reward changed on 2026-12-28. It used to penalize buildup only, so it favored transitions that thin out the bass. With track, cues and length held fixed, filter transitions beat bass swaps by 0.07 on that component. It now penalizes dropouts too. Artifacts from workflow run 52441255886 predate the change, and so do the real-track scores below. Two runs trained on the old reward, `sft-best` and `rl-a`, were stopped before their first result.

## One experiment

```sh
gain train rl --dataset MEASURED/train.jsonl --validation MEASURED/validation.jsonl \
    --sft-steps 5 --steps 20 --batch-size 8 --group-size 8 --lr 1e-4 --seed 7 --skip-before --log runs/fma/NAME.jsonl
python examples/leaderboard.py MEASURED/validation.jsonl runs/fma/*.jsonl
```

`--skip-before` avoids repeating the slow, deterministic test of the untrained model. Watch `varied_groups`. When it falls toward zero, the policy has stopped exploring and updates are skipped. Try fewer supervised steps, a lower learning rate or a larger group.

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

Real tracks with the corrected bass reward, workflow run 52443566802:

| Run | Usable replies | Reward, heuristic fallback | Difference from heuristic, 95% interval |
| --- | ---: | ---: | --- |
| Random, expected | 25/25 | 0.8259 | −0.0449 [−0.0585, −0.0312] |
| Heuristic | 25/25 | 0.8708 | |
| Best rendered action | 25/25 | 0.9045 | +0.0337 [+0.0231, +0.0459] |
| Untrained model | 5/25 | 0.8668 | −0.0040 [−0.0088, +0.0000], mostly fallback |
| 20 SFT updates on heuristic labels, batch 8, rate 1e-4, seed 7 | 25/25 | 0.8569 | −0.0139 [−0.0321, +0.0030] |
| 20 SFT updates on best rendered actions, batch 8, rate 1e-4, seed 7 | 25/25 | 0.8701 | −0.0007 [−0.0160, +0.0135] |
| Simulator argmax, no language model | 25/25 | 0.8773 | +0.0065 [−0.0050, +0.0181] |

Both trained rows used the narrower observation. The best-action model copied the heuristic in 28% of cases. Simulator argmax comes from workflow run 52446379857, whose actions and rewards match the earlier run.

Filter transitions are now the best rendered action in 2 of 82 training cases, down from 27.

### Superseded scores

Real tracks with the old reward: 137 FMA recordings with no shared artists between splits. There are 82 training, 25 validation and 30 test situations.

| Run | Usable replies | Reward, heuristic fallback | Difference from heuristic, 95% interval |
| --- | ---: | ---: | --- |
| Random, expected | 25/25 | 0.8573 | −0.0402 [−0.0541, −0.0255] |
| Heuristic | 25/25 | 0.8974 | |
| Best rendered action | 25/25 | 0.9287 | +0.0312 [+0.0191, +0.0470] |

Estimated tempo agreed within 1% of the source dataset's automatic estimate on 95% of 110 tracks. Estimated key agreed on 56% of the 39 tracks where both gave one. Neither source is ground truth, and tracks were preselected by listed tempo.

The best rendered action used a filter transition in 27 of 82 training cases. The heuristic chose one once. Filters remove bass from the outgoing deck, so check by ear whether the reward overrates them.

## Observation change

The model used to see features for the first four bars at each cue. The loudness score also depends on the last bar of the overlap, so the prompt lacked information the reward uses. Observations now include `effects`, an estimate of loudness change, bass buildup, bass dropout and harmony for every action. Runs before this change used the narrower observation.

The estimates come from the fast simulator. `simulator argmax` in the leaderboard picks its favorite without a language model. A trained policy must beat that baseline too, or the language model adds nothing.

## Evaluation change

- Each opening track now has up to four situations with different positions, energy targets and libraries, so validation has about 100 cases instead of 25. Splits and artists are unchanged.
- Confidence intervals resample whole artists. Validation has only six, so the intervals are wide.
- The old beat lag took the loudest attack within 60 ms of each beat. On busy audio a true lag of 200 ms read as about 50 ms. The new measure correlates low-frequency patterns over the whole overlap and recovers known shifts from 0 to 200 ms within 2 ms.

## Success criterion

Fixed on 2026-12-28, before any policy was scored on the larger validation set or the test set.

- **Claim:** the trained policy earns a higher rendered reward than `simulator argmax` on real tracks by unseen artists.
- **Score:** 0 is the expected reward of a random legal choice and 100 is the best rendered action in every situation. An unusable reply earns the random expectation, so failures never borrow the heuristic's score.
- **Unit:** a situation. Average the seeds within a situation first. Resample artists for the interval.
- **Selection:** choose one configuration on validation using at least three seeds.
- **Confirmation:** score that configuration once on test. The claim holds only if the 95% interval of the paired difference excludes zero.
- **Limit:** passing shows a gain on an engineered reward. Only blind listening can show that the mixes sound better.

## RL results on the first 25 validation situations

Scores use the 0 to 100 scale above. Intervals resample 6 artists. No row meets the success criterion.

| Policy | Score | 95% interval |
|---|---:|---|
| Simulator argmax | 65.4 | 44.7 to 78.0 |
| Best-action SFT 20, then RL 20, with effects, mean of seeds 7 and 8 | 61.7 | 37.2 to 73.3 |
| Heuristic | 57.1 | 52.0 to 63.3 |
| Best-action SFT 20, without effects | 56.2 | 50.4 to 67.3 |
| Heuristic SFT 5, then RL 20, without effects | 49.1 | 36.8 to 57.1 |
| Heuristic SFT 20 | 39.4 | 13.0 to 60.6 |

The two seeds went from 38.2 to 53.5 (seed 7) and from 51.8 to 69.9 (seed 8). Their mean trails simulator argmax by 3.7 (-11.2 to +9.3). Seed 8 alone looked like a lead, and seed 7 did not repeat it.

Paired leads for seed 8 after RL: +4.6 over simulator argmax (-5.2 to +20.3), +12.8 over the heuristic (+4.5 to +19.9), and +18.2 over its own warm-up (-0.8 to +54.4). The lead over the heuristic comes mainly from the bass component (0.804 against 0.639). No listener has judged that component.

## Reward revision 3

All scores above use revision 2 and are superseded. Training on revision 2 has stopped.

- **Bass:** 16% of training actions scored zero, and about 93% of those were estimated dropouts. One quiet bar in a song's own arrangement was enough. Each bar is now compared with the two source songs, so only bass that the mix adds or removes counts.
- **Beat:** alignment now counts toward the reward. A transition whose alignment cannot be measured scores 0.5 instead of 1.
- **Beat grids:** an earlier check put only 30% of 137 real grids within 20 ms of the kicks. That check used the low band alone, which peaks about 33 ms after the kick on synthetic tracks, so its offsets are not reliable. Analysis version 3 refits tempo over the whole track and places the beat with both the low and full bands. It is within 2 ms on 56 synthetic tracks with known beats. `grid.yml` compares both versions on the real tracks.

No listening data shows that revision 3 is better.

## Evidence for the next reward

Findings from a literature review. Thresholds from other genres may not transfer to house.

- **Beat:** listeners detected kick and snare offsets near 19 ms in funk ([Câmara](https://www.uio.no/ritmo/english/projects/JND%20Groove/index.html)). The current ramp still awards 0.6 at 20 ms.
- **Selection:** drum and bass listeners preferred style-matched tracks 17 of 18 times ([Vande Veire and De Bie](https://biblio.ugent.be/publication/8577611/file/8577612.pdf)). No component measures style similarity.
- **Harmony:** minimum roughness was rated most pleasant, and one key detector agreed with an expert on 6 of 20 excerpts ([Gebhardt](https://www.mdpi.com/2076-3417/6/5/123/pdf)). Key labels deserve less weight.
- **Tempo:** in Raveform house and techno mixes, 81% of plays changed tempo by 3% or less and 98.5% by 8% or less ([dataset](https://mir-aidj.github.io/raveform/), our calculation).
- **Masking:** the component ignores gain curves, so it cannot tell one blend style from another.
- **Combination:** averaging can hide an audible fault. Test gates and a worst-fault term.

The `tease` style brings the next song in early without bass, then swaps the bass. No published listening test of teasing was found.

On 134 real tracks, analysis version 3 raised the share of grids that are within 20 ms and drift less than 20 ms from 25% to 49%. Both versions were measured with the same kick finder that version 3 uses, so this is not independent evidence.

## Reward revision 4

Scores from earlier revisions are not comparable. Every constant is hand-set.

- **Faults:** the reward averages the weighted mean with the worst of beat, loudness and bass.
- **Beat:** full marks up to 10 ms and none from 35 ms. Alignment now uses the low and full bands together.
- **Loudness:** rises lose marks faster than falls.
- **Stretch:** no penalty up to 5%, then down to half marks at 8%.
- **Harmony:** half weight, because key labels are unreliable.
- **Taste:** a half-weight bonus for hearing the next song before the bass swap, capped at four bars.
- **Removed from the reward:** phrase, activity and masking. They are still reported.
- **Missing:** style similarity and vocal clashes.
- **Mixer:** a full bass cut now removes 38 dB at 60 Hz instead of 6 dB, so bass swaps no longer keep two basslines. In a tease, the outgoing song leaves over the whole second half.

### Evaluation sets

- **House and techno:** 137 tracks by 29 artists, with four situations for each opening track.
- **Electronic:** 240 tracks by 98 other artists, with one situation for each opening track. Broader genres at 115 to 135 BPM. Validation and test each hold 30% of tracks.

Artists never cross splits within a set or appear in both sets. Report the sets separately. House remains the primary set for the success criterion.

## Open problems

- The bar started on the wrong beat for 9 of 40 synthetic tracks. Check real tracks too.
- Validation is small. Differences below about 0.01 are hard to resolve.
- Phrase and activity scores are nearly constant, so they add no learning signal.

## Reward revision 5

Revision 4 scored all 18 shards on 2026-12-29 (run 52556069994). It is superseded and no policy trained on it.

- **Fault:** 69% of actions had no beat reading. Each earned 0.5, which then counted as the worst fault. Choosing by the beat reading alone scored 69 on house validation, above the best-estimate formula at 48. Policies cannot foresee which mixes are measurable, so the reward paid for luck.
- **Old measure:** on 300 random real transitions (run 52560230970) it gave a reading for 36%. The two halves of a passage agreed within 5 ms in 56% of the cases where both had a reading.
- **New measure:** it finds each deck's kick and requires even and odd bars to agree. It accepts 40% of real decks, and 73% of those kicks lie within 10 ms of the grid. Both decks are readable in only 16% of transitions. It accepted 4 of 100 noise clips.
- **Reward:** beat counts only with a reading. Otherwise it is left out of both the mean and the worst fault. Most transitions therefore have no beat check at all.
- **Watch:** with beat removed from revision 4, loudness alone scores 76 on house and 80 on electronic validation. A policy can do well mostly by matching loudness.

### Trained policy, three seeds

40 supervised updates, then 40 on-policy updates, on 416 training situations from both sets. Validation scores with 95% intervals over artists:

| Policy | House | Electronic |
|---|---:|---:|
| Best-estimate formula | 68.1 [53.6, 81.2] | 59.0 [45.0, 71.6] |
| After reinforcement, mean of seeds 7, 8, 9 | 42.2 [26.5, 61.6] | 14.1 [-5.4, 33.7] |
| Before reinforcement, mean of seeds 7, 8, 9 | 37.6 [23.9, 56.0] | -1.6 [-17.7, 13.5] |
| Heuristic | 36.5 [23.3, 55.0] | 9.2 [-5.2, 22.8] |

| Seed | House, before and after | Electronic, before and after |
|---|---:|---:|
| 7 | 30.6, 43.2 | 2.0, 19.7 |
| 8 | 37.5, 44.9 | -3.7, 4.7 |
| 9 | 44.8, 38.4 | -3.3, 17.9 |

The success criterion is not met. The policy trails the formula by 25.9 points [17.4, 32.5] on house and 44.9 [26.4, 62.9] on electronic. Reinforcement lowered the house score for seed 9, so its benefit there is not consistent. No test situation was scored.

### Can any policy beat the best-estimate formula?

Run 52565691426 measured both sets with revision 5. Ordinary regression was trained on the same 416 training situations, using the fields shown to the language model plus the estimated reward and its parts. Validation scores:

| Policy | House, 6 artists | Electronic, 28 artists |
|---|---:|---:|
| Best-estimate formula | 68.1 | 59.0 |
| Ridge regression | 68.8 | 44.1 |
| Boosted trees | 72.0 | 57.0 |
| Formula plus boosted-tree correction | 67.1 | 58.9 |

None beats the formula on both sets. This is evidence, not proof, that the current observation holds little predictable reward beyond the formula. The reward is itself hand-set from similar quantities, so the formula has a built-in advantage. A language model can show added value only on a target the formula does not define, such as listener votes or choices made by real DJs.

### Comparison with real DJ mixes

Raveform (CC BY 4.0, Kim et al. 2026) gives automatic alignments between DJ mixes and their tracks. We used 6,501 pairs of consecutive tracks from house and techno mixes, each with a match rate of at least 0.8. The timings are estimates, and a quiet entry may be detected late. Gain figures cover the 92 house validation situations.

| | Real DJs | Actions offered by Gain |
|---|---:|---:|
| New song enters at bar, median and 90th percentile | 8 and 24 | 0 and 4 |
| Old song ends at share of its length, median | 0.95 | 0.98 |
| Pairs with a detected overlap | 70% | 100% |

Where songs overlapped, 59% of overlaps lasted 8 to 32 bars. Gain offers 4, 8, 16 or 32. Exit points and lengths look similar. Entry points do not: Gain rarely offers to skip into the new song. This compares habits and does not show that listeners prefer later entries.

### Do real DJs follow song sections and style?

Raveform labels the sections of 1,423 songs. These tests use alignments with a match rate of at least 0.8.

- **Landing:** in 408 overlaps, the old song left within a bar of a later section change in the new song 20% of the time. Shifting the exit by 8 or 16 bars gives 10%, a difference of 6 to 13 points (95%, resampling mixes). Changes into a breakdown account for most of it. The automatic aligner may lose the old song when the new one changes, which would inflate this.
- **Entries and exits:** 72% of entries fall in an intro and 63% of exits in an outro. Section edges themselves are only slightly preferred: 27% against 22% for entries and 33% against 30% for exits.
- **Agreement:** two DJs playing the same song enter within a bar of each other 15% of the time, and leave within a bar 16% of the time. Matching one DJ's exact cue is therefore a poor evaluation target.
- **Style:** in 477 mixes, neighbouring songs share a genre label 75% of the time and songs three or more apart 68%. The mean within-mix difference is 4 to 11 points. Tempo gaps do not differ.

Gain now also offers entries that end the blend on a section change in the new song. On 57 analysed songs, the share of offered actions that land this way rose from 33% to 43%. The reward does not credit landing, and no listener has compared it.

Run 52656925035 rescored both sets with these entries. Validation scores, comparable only within this action set:

| Policy | House | Electronic |
|---|---:|---:|
| Best-estimate formula | 69.4 [53.6, 83.3] | 56.0 [41.2, 69.5] |
| Heuristic | 34.6 [22.6, 50.5] | 8.3 [-4.9, 21.7] |

On training situations, we compared entries at bar 8 or later with bar 0, holding the songs, exit, length and style fixed. The reward changed by 0.011 [-0.002, 0.023] on house (869 comparisons, 16 artists) and 0.041 [0.013, 0.070] on electronic (232 comparisons, 36 artists). On house, most of the difference comes from the hand-set taste bonus. Later entries do not cost technical reward on average. Whether they sound better is untested, and no policy has trained on this data.
