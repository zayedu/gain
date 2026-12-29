# Smoke tests

## Local audio and policy checks

Apple Silicon, Python 3.12, seed 0. The six generated files contain steady pulse trains plus isolated sine tones. No songs, listening votes or learned policies were used.

```sh
python examples/pulses.py data/pulses
gain transition data/pulses/0.wav data/pulses/1.wav --bars 16 --style bass_swap --output outputs/pair.wav
gain mix data/pulses --duration 3m --vibe "building energy" --output outputs/set.wav
gain render outputs/set.json --output outputs/copy.wav
cmp outputs/set.wav outputs/copy.wav
gain evaluate --library data/pulses --policies heuristic,random --rendered
gain data prepare data/pulses
gain evaluate --dataset data/test.jsonl --against data/train.jsonl --policies heuristic,random --rendered --output runs/test.jsonl
gain audit --dataset data/test.jsonl --rendered
```

The 120 to 124 BPM overlap lasted 31.4754 seconds at 122 BPM. Median local onset lag was 19.0 ms with Pedalboard's high-quality mode and 1.0 ms with R2. The R2 sample peak was 0.929. The three-minute mix used four tracks at 123 BPM and replayed byte-for-byte. Virtual playback consumed 100 seconds with zero simulated underruns. Hardware playback was not measured.

| Policy | Situations | Valid | Rendered reward | Onset lag | Absolute loudness change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Heuristic | 6 | 6/6 | 0.8392 | 1.16 ms | 0.69 LU |
| Random valid | 6 | 6/6 | 0.8247 | 1.50 ms | 0.54 LU |

The difference was +0.0145 with a descriptive paired bootstrap 95% interval of [−0.0069, +0.0413]. Situations share tracks. On just the two held-out openers both means rounded to 0.8174. These numbers give no evidence of a subjective quality advantage.

The first simulator diluted bass overlap by transition length. Removing that component changed both held-out winners. We changed it to a fixed swap penalty and measured low-frequency buildup from rendered bars. Across 22 shortlisted actions on the two test tracks, mean absolute score error was 0.0227 and Pearson correlation was −0.336. Several components had zero variance. Small aggregate errors can still reverse rankings. Use rendered measurements and listening tests before optimizing this proxy.

The public DJ Mix Dataset metadata importer processed 5,040 mixes and 63,038 distinct non-null track IDs. Raveform checks used schema fixtures. Local Tinker checks exercised official tokenization, loss masks, group centering, zero-variance skipping, DPO gradients and native DMel encoding. A two-case Inkling-Small dry run estimated at most $0.0211 across all three modalities with the original 512-token response limit. Run a new estimate before using the higher limit.

## Reward simulator and analysis on arranged synthetic tracks

`examples/house.py` synthesizes arranged tracks with kick, hats, bass, chords and section changes. It records the true tempo, downbeat and key. These are engineering fixtures, not music, and they say nothing about listening quality.

On 40 tracks (seed 0), tempo error was at most 0.01 BPM and the median beat phase error was 1.2 ms. The bar started on the wrong beat for 9 of 40 tracks. This is unresolved. The original key estimate was exact for 7 tracks, wrong for 19 and withheld for 14. Its FFT was too coarse to separate bass semitones. Using 8,192 samples at 8 kHz gave 22 exact, 6 wrong and 12 withheld. We picked this setting on the same 40 tracks.

The original simulator scored loudness from whole-track LUFS and bass from spectral shares. The replacement applies the fade gains to cached per-bar band power. Each row covers all shortlisted actions for eight openers, with six candidate tracks per opener.

| Simulator | Tracks | Pearson | Within-case Spearman | Regret of simulated winner |
| --- | --- | ---: | ---: | ---: |
| Original | Development, seed 0 | 0.376 | 0.257 | 0.0300 |
| Replacement | Development, seed 0 | not recomputed | 0.788 | 0.0228 |
| Replacement | Held out, seed 1 | not recomputed | 0.852 | 0.0150 |

The original row used the old key estimates, so its harmony scores differ slightly. Regret is the rendered reward lost by taking the simulator's favorite. Picking at random lost about 0.06. The simulator found the best rendered action in 1 of 8 development cases and 3 of 8 held-out cases, so use rendered rewards when feasible. Phrase and activity scores were constant across every action, so they add no learning signal here.

## Inkling 2 Mini on Tinker

Gain ran supervised fine-tuning on `thinkingmachines/Inkling-2-Mini:peft:65536:free`. The input consisted of structured features and legal actions derived from the six synthetic tracks above. The recordings stayed local. Each split contained two distinct tracks. Each validation case had 11 actions for a single possible next track. This tests cue, duration and style selection. It cannot test which track to play next.

Each run started from the base model and used two rank-16 LoRA updates, one heuristic demonstration per update, Adam with learning rate 0.00001 and seed 0. Validation used temperature zero, one sample per case, no retries and no fallback. We also sampled the untrained model with identical validation prompts and sampling settings.

With the original 512-token limit, both models used the entire budget on both cases and returned zero legal actions. Increasing the limit to 4,096 allowed the base model to complete both decisions in 1,873 and 4,035 tokens. [Inkling's effort setting](https://tinker-docs.thinkingmachines.ai/cookbook/inkling/thinking-effort/) influences reasoning length even when set to zero. It cannot enforce a fixed response length.

| Model at 4,096 tokens | Legal decisions | Exact heuristic matches | Mean generated tokens | Mean rendered reward |
| --- | ---: | ---: | ---: | ---: |
| Base | 2/2 | 0/2 | 2,954 | 0.8523 |
| Two SFT updates | 2/2 | 2/2 | 2,634 | 0.8083 |

The repeat run logged training losses of 0.5453 and 0.5369 on different examples and mean validation loss of 0.5149. Neither validation sample was truncated. The fine-tuned model copied both heuristic decisions, which scored lower on the rendered proxy than the base model's choices. The heuristic and reward use different objectives. Two synthetic cases cannot establish an improvement in musical quality or generalization.

Both runs used the free model with a zero-dollar token budget. Gain estimated $0.00 for training and sampling. Persistent checkpoints were disabled. No human feedback or test-set labels were used in training.

To repeat the SFT run after generating the pulse files, use the same split seed and a local credential file. This command submits work to Tinker.

```sh
gain data prepare data/pulses --output data/smoke --seed 0
uv run --extra train --env-file .env.tinker gain train sft \
    --dataset data/smoke/train.jsonl --validation data/smoke/validation.jsonl \
    --steps 2 --seed 0 --budget-usd 0 --log runs/smoke/sft.jsonl
```
