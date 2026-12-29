# Gain

Gain turns a local directory of house or techno tracks into a continuous stereo DJ set. It analyzes the recordings, selects cue points and writes a WAV, a replayable plan and a tracklist. The default policy is deterministic and runs offline on a CPU.

The research code lets you give a language model the same candidate transitions, train it with Tinker and compare its decisions with the baseline. No trained Gain checkpoint is included.

## Quickstart

Use Python 3.11+ and [uv](https://docs.astral.sh/uv/). The development environment pins Python 3.12.

```sh
uv sync
source .venv/bin/activate
gain analyze ~/Music/house
gain mix ~/Music/house --duration 30m --vibe "groovy house, gradually building energy" --output set.wav
gain render set.json --output reproduced.wav
```

Use recordings you are authorized to process. Keep generated sets outside the input directory. Gain accepts mono or stereo WAV, FLAC and MP3 when supported by libsndfile. Output is 44.1 kHz, 24-bit stereo PCM. Paths in plans are absolute. Replay checks the source hashes.

For a smoke test without music, a network connection after installation, or an API key, generate pulse trains and test tones. Keep playback volume low.

```sh
python examples/pulses.py data/pulses
gain inspect data/pulses/0.wav
gain transition data/pulses/0.wav data/pulses/1.wav --bars 16 --style bass_swap --output outputs/pair.wav
gain mix data/pulses --duration 3m --curve rise --output outputs/set.wav
gain render outputs/set.json --output outputs/copy.wav
cmp outputs/set.wav outputs/copy.wav
gain live data/pulses --duration 100s --virtual
```

`gain library` lists cached tracks. Analysis uses a content hash and analyzer version in `~/.gain/library.sqlite`. Set `GAIN_HOME` to isolate experiments. For Beat This!, install the `beats` extra and pass `--checkpoint /path/to/local.ckpt` to analyze, inspect, transition, mix or live. The default detector needs no weights.

## How it works

- **Analysis** estimates a steady 4/4 grid, key, loudness, band energy and structural changes. It proposes candidate regions. A missing key means the chroma estimate was ambiguous.
- **Policy** ranks legal combinations of tracks, bars, lengths and styles. The heuristic uses tempo, harmonic distance, phrase position, energy, history and spectral overlap. Choose `--curve rise`, `peak` or `constant`. Free text drives a small keyword mapping locally and is included in model prompts.
- **Execution** stretches each played track once. The engine mixes 4, 8, 16 or 32 bars using `crossfade`, `bass_swap`, `filter` or `tease`. It writes blocks while holding a track and overlap in memory. [Timing and rewards](docs/experiments.md) describes the action contract.

A set uses one tempo in 110–140 BPM, limits speed changes to 8% and never repeats an identical file. A request shorter than the opening track can produce a single-track set. A library with too little compatible material produces an error. Silence, rubato, irregular meter and long beatless introductions can defeat the grid estimator. There is no source separation or vocal clash detection.

## Experiments

```sh
gain data prepare data/pulses --output data
gain evaluate --dataset data/test.jsonl --against data/train.jsonl --policies heuristic,random --rendered
gain compare
gain audit --dataset data/test.jsonl --rendered
```

Preparation requires at least six distinct compatible tracks. It generates **heuristic** labels. Use a larger authorized library for research. Results go to `runs/benchmark.jsonl` and `runs/benchmark.summary.json`.

Install only the extras you need. After syncing, invoke `gain` from the activated environment. Plain `uv run` may remove extras unless you include them in the command.

```sh
uv sync --extra train --extra listen --extra live
gain train sft --dataset data/train.jsonl --validation data/validation.jsonl --steps 2 --dry-run
gain train rl --dataset data/train.jsonl --steps 2 --group-size 4 --dry-run
gain listen --dataset data/train.jsonl --policies heuristic,random
gain export --output data/pairs.jsonl
gain train dpo --dataset data/pairs.jsonl --dry-run
gain live ~/Music/house --duration 10m
```

DPO requires decisive votes. Live playback renders a temporary set before starting the device. Enter `pause`, `resume`, `skip`, `status` or `quit` in the terminal. Linux may need PortAudio installed separately.

Remote sampling and training require `TINKER_API_KEY`. The default model is `thinkingmachines/Inkling-2-Mini:peft:65536:free`. Use `gain mix ~/Music/house --policy inkling` for structured input. Paid models require both `--allow-paid` and `--budget-usd`. Audio experiments send excerpts to Tinker. Only use data you may share for that purpose. See [experiment instructions](docs/experiments.md) for training, budgets, checkpoints and blind evaluation.

### First free-tier training run

Create a key in the [Tinker console](https://tinker.thinkingmachines.ai/keys?new_key=true). Check [free-tier requirements](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/) first. Prepaid accounts need a positive balance. The free model can be rate limited. Stop if the console requires a payment you do not want to make.

In the checkout, save `TINKER_API_KEY=your-key` in a private `.env.tinker` file. This file is ignored by Git. Use `chmod 600 .env.tinker` to restrict access. Load it only for commands that need credentials. After preparing the synthetic splits above, try two updates with validation.

```sh
uv run --extra train gain train sft --dataset data/train.jsonl --validation data/validation.jsonl --steps 2 --dry-run
uv run --extra train --env-file .env.tinker gain train sft --dataset data/train.jsonl --validation data/validation.jsonl --steps 2
```

The second command submits a remote run. It sends structured observations and heuristic actions. It leaves persistent checkpoint saving off. Verify the training and validation log before moving on to authorized music.

## Evidence and development

On six synthetic situations, the rendered reward averaged 0.8392 for the heuristic and 0.8247 for seeded random selection. The paired interval included zero.

In a separate free-tier Tinker run, Inkling 2 Mini matched both heuristic validation labels after two LoRA updates. Its rendered reward was lower than the base model's on those two cases. The [smoke-test results](docs/results.md) cover the response limit, training metrics and limitations. Human listening quality remains untested. [Research notes](docs/research.md) link the source projects, datasets and papers.

```sh
uv run --all-extras ruff format --check .
uv run --all-extras ruff check .
uv run --all-extras pytest -q
```

Gain is licensed under [GPL-3.0-only](LICENSE). Dataset, recording and model rights are separate.
