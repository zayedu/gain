# Local smoke tests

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

The public DJ Mix Dataset metadata importer processed 5,040 mixes and 63,038 distinct non-null track IDs. Raveform checks used schema fixtures. Local Tinker checks exercised official tokenization, loss masks, group centering, zero-variance skipping, DPO gradients and native DMel encoding. A two-case Inkling-Small dry run estimated at most $0.0211 across all three modalities at the checked rates. There was no remote sampling, optimizer update, human evaluation or charge.
