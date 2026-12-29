# Research notes

Checked 2026-12-28. The lockfile records the installed versions. Source checks were followed by local API and numerical tests where possible.

## Audio

| Project | Finding and consequence |
| --- | --- |
| [Beat This!](https://github.com/CPJKU/beat_this/blob/main/beat_this/inference.py) | `Audio2Beats(checkpoint_path=..., device="cpu")(signal, sr)` returns beat and downbeat times. Code and published weights are [MIT](https://github.com/CPJKU/beat_this#license). This optional path needs PyTorch and a local checkpoint. A checkpoint was unavailable for this run. |
| [Pedalboard](https://github.com/spotify/pedalboard/blob/master/pedalboard/TimeStretch.h) | GPLv3. The native Rubber Band binding accepts channels-first float32, a speed ratio and an independent semitone shift. R2 (`high_quality=False`) had less pulse drift in our test. Gain adopts GPLv3 and needs no separate stretch executable. |
| [librosa](https://github.com/librosa/librosa/blob/main/librosa/beat.py) | ISC. Its beat tracker combines onset strength, tempo estimation and dynamic programming. For the constrained meter and tempo range, NumPy and SciPy cover the needed onset, spectral and correlation operations without adding librosa and its dependencies. |
| [SoundFile](https://github.com/bastibe/python-soundfile/blob/master/soundfile.py) | BSD-3-Clause wrapper over LGPL libsndfile. Reads frames by offset, uses frames-first arrays and supports incremental WAV writes. Decoder availability varies by build. |
| [pyloudnorm](https://github.com/csteinmetz1/pyloudnorm/blob/master/pyloudnorm/meter.py) | MIT. Use the gated integrated BS.1770 meter on float samples. Short or silent inputs have no usable LUFS value. |
| [sounddevice](https://python-sounddevice.readthedocs.io/en/latest/api/streams.html) | MIT Python bindings to PortAudio. Fill the supplied output buffer, keep decoding and scheduling outside the callback, and count underflows. |

## Decisions and evaluation

- [From raw audio to a seamless mix](https://doi.org/10.1186/s13636-018-0134-8) integrates downbeats, segmentation and song selection for drum and bass. Its genre assumptions motivate a separate house and techno baseline.
- [Automatic Detection of Cue Points](https://direct.mit.edu/comj/article/46/3/67/117159/Automatic-Detection-of-Cue-Points-for-the) studies EDM switch points using novelty and expert labels. [Barwise Music Structure Analysis](https://doi.org/10.5334/tismir.167) models similarity across bars. Gain uses a simpler four-bar neighborhood comparison and an eight-bar prior. Neither is a ground-truth switch label.
- [Mix-to-track subsequence alignment](https://archives.ismir.net/ismir2020/paper/000352.pdf) infers mix boundaries and timing. Boundary accuracy and a listener's preference for the transition are separate outcomes.
- [MosaikBox](https://archives.ismir.net/ismir2024/paper/000093.pdf) combines grid estimation, compatibility and stem modification. This motivates inspecting the rendered signal and testing blind preferences even when grid metrics look good.
- [A Scalable Framework for Automatic Playlist Continuation](https://doi.org/10.1145/3539618.3591628) treats suitability for the existing playlist and candidate retrieval as distinct concerns. Gain bounds retrieval before presenting actions. This can hide musically interesting alternatives. Compare policies on identical shortlists and report their coverage.

## Tinker

The [catalog](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/) lists free 64K training and sampling for `thinkingmachines/Inkling-2-Mini:peft:65536:free`, subject to rate limits and a positive balance for prepaid accounts. [Checkpoint storage](https://tinker-docs.thinkingmachines.ai/administration/checkpoint-storage-pricing/) has its own plan. Recheck pricing before enabling paid runs.

The [Inkling guide](https://tinker-docs.thinkingmachines.ai/cookbook/inkling/), [audio guide](https://tinker-docs.thinkingmachines.ai/cookbook/inkling/audio/) and [Cookbook model table](https://github.com/thinking-machines-lab/tinker-cookbook/blob/0602d28/tinker_cookbook/model_info.py) distinguish generation 2 vision models from audio-capable Inkling-Small. The client decodes WAV, FLAC or MP3 and sends quantized mel features. No separate per-clip duration maximum was specified in the audio guide. Gain uses three seconds of mono 16 kHz WAV per unique cue and verifies the encoded context length.

The installed [Cookbook](https://github.com/thinking-machines-lab/tinker-cookbook) 0.9.0 is Apache-2.0. Gain uses Tinker 0.43.0 and tml-renderers 0.5.3. The official renderer supplies tokens, stop rules, parser and assistant loss weights. The [RL utilities](https://github.com/thinking-machines-lab/tinker-cookbook/blob/0602d28/tinker_cookbook/rl/data_processing.py) center returns within a group. The [preference recipe](https://tinker-docs.thinkingmachines.ai/cookbook/preferences/) and [DPO implementation](https://github.com/thinking-machines-lab/tinker-cookbook/blob/0602d28/tinker_cookbook/preference/train_dpo.py) use paired completion log probabilities relative to a frozen reference.

## Metadata

[Raveform](https://mir-aidj.github.io/raveform/) separates tracklists, automatic beat and alignment estimates, and human structure annotations for a subset. Its [dataset card](https://huggingface.co/datasets/taejunkim/raveform) declares CC BY 4.0. Attribute [Kim et al., 2026](https://doi.org/10.5334/tismir.288) and document transformations. The GitHub software license is separate. The download contains links and annotations. It does not grant rights to recordings.

The [DJ Mix Dataset](https://github.com/mir-aidj/djmix-dataset) stores a JSON array of mixes with ordered tracklists. Some track IDs are null. The repository did not specify a license for general reuse. Check permissions before training or redistributing. Gain reads local metadata and never calls either dataset's audio download helpers. Neither importer infers EQ automation or transition style.
