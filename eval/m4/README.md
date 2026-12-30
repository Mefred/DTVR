# M4 · Phonetic conditioning experiment

This experiment uses original English prompts in [corpus.json](corpus.json) with the [pinned Piper model](../models.tsv). The [model card](https://huggingface.co/rhasspy/piper-voices/blob/b35e8d70c72a6e090b48d2886a80bce91d8a9593/en/en_US/libritts/high/MODEL_CARD) credits LibriTTS train-clean-360 (Zen et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). All speech is synthesized locally. No reader recordings are redistributed. Voice IDs do not establish demographic diversity or consent for human studies.

The training set crosses 12 voices with 12 prompts. Four separate probe voices read six separate sentences. No speaker IDs overlap the M3 test or calibration sets. The probe uses new prompts so that the network cannot rely on memorizing the training text. The M3 synthetic evaluation is a regression suite, not an untouched validation set.

## Generate

Use the pinned assets from the [M3 protocol](../README.md). Keep generated audio outside the repository. Use a separate Python 3.12 environment for alignment to isolate ONNX's protobuf dependency from Seed-VC.

```bash
export M4_WORK=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1
uv run --no-project --python 3.12 --with numpy==1.26.4 --with scipy==1.13.1 --with piper-tts==1.3.0 --with onnxruntime==1.32.0 --with onnx==1.17.0 python eval/m4/generate.py
```

The generator checks the model and configuration digests, appends the existing VITS duration output to the in-memory ONNX graph, and saves audio with token IDs and frame durations. These are approximate synthetic phone boundaries. Use an empty work directory after any manifest change.

## Train and probe

Run `python eval/m4/train.py` in the M3 environment with the same M4_WORK and M3_MODELS. It writes the model, class order, metrics and inference vectors to `models/phones*`. The script uses 3,000 Adam steps, batches of 128 and seed 497. Each input is the current 32 ms window plus one ending 20 ms earlier. Each window contributes 64 normalized log magnitude bands. A training-only random smooth equalization curve is shared across each frame pair. The network uses tanh layers of 64 and 48 units and a 32-way softmax. The weights are little-endian float32 ordered by output unit with biases after each matrix.

Assign each nonsilent frame to its nearest labeled segment center within 55 ms. Group similar IPA symbols and skip intervening blanks and stress marks. The classifier reached 33.1% frame accuracy on 7,432 probe frames versus 7.5% for the most frequent training class. Training used 48,166 frames. This is approximate phone classification, not word recognition.

The speaker probe fits a ridge classifier to identify four speakers from the first three prompts each. It reports mean per-speaker frame accuracy on the last three different prompts. Raw spectral pairs scored 90.9% and phone probabilities scored 42.2%, with chance at 25%. The converter also uses spectral information outside the classifier, so lower probe accuracy alone does not establish reduced identification in the final audio.

## Evaluate

Use the same generated M3 fixture directory and the original M3 Python environment. Release mode is important. Start with no phonetic outputs in the fixture directory.

```bash
cargo build --release --locked --no-default-features
bin="${CARGO_TARGET_DIR:-target}/release/dtvr"
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python eval/m4/compare.py "$bin"
python eval/report.py --m4
python eval/m4/confirm.py prepare
python eval/m4/confirm.py "$bin"
python eval/blind.py --m4
```

The report combines fresh Phonetic measurements with the frozen [M3 baseline scores](../scores.json). The calibration threshold must agree within 0.0001. To regenerate just the report from the stored measurements, run `M3_MODELS=/tmp M3_WORK=eval/m4 python eval/report.py --m4`. Read the [M3 protocol](../README.md) for the metrics and limitations. The bootstrap intervals reuse the four paired source clusters.

The separate [confirmation set](confirmation.json) contains four additional Piper voices, new enrollment and reference text and one new test sentence per voice. Each source is tested clean and with deterministic white noise at 20 dB signal-to-noise ratio. It reuses the separate M3 calibration speakers. Its small size and shared synthesis system limit generalization. It compares the three Rust engines only.

The new blinded design generates 16 shuffled kits of three trials each. Each kit uses three different prompts, source pairs and engines. Across all kits each of the 48 conversion conditions appears once. Distribute one kit per consenting participant and keep the organizer key separate. Listening judgments and familiar-listener identification remain outstanding.

## Decision

Keep Neural as the default. Phonetic is an opt-in experiment in the GPUI selector and CLI (`--phonetic`). A target profile stores the probability-squared weighted mean log spectrum for each phone. During synthesis, the converter mixes the current spectral envelope with these templates, downweights weakly supported classes, and applies less mixing on unvoiced consonants. Running pitch normalization starts with the available voiced frames. Energy is averaged over 20 ms of past input while silent blocks still release immediately. The waveform uses new pulse and noise excitation.

On the [M3 regression suite](RESULTS.md), Phonetic reduced Whisper errors to 6/88 from 46/88 for Neural and 25/88 for DSP. All 24 Neural and DSP WAVs were byte-identical to the M3 fixtures. Mean pitch correlation improved slightly over Neural (0.301 vs 0.284). Energy drift increased from 7.1 to 11.5 ms, source cosine rose from 0.130 to 0.329, and target cosine fell from 0.121 to 0.117. Zero of 12 target matches passed verification. Retaining more source information can improve transcription while undermining the identity goal.

A follow-up experiment combined stronger target weighting, running spectral equalization and a limited pitch-dependent frequency warp. It reduced source cosine to 0.270 but also reduced target cosine to 0.101 and raised errors to 9/88. That combination was discarded. The M3 suite informed this choice, which is why the additional voices were evaluated only after selection.

The release smoke test processed 1,440 Phonetic blocks at 0.039 ms median and 0.058 ms p95 on one shared Linux CPU run. This excludes device latency, resampling and profile creation. Physical microphone testing and human listening remain open.

## Additional voices

Reproduce the table with `python eval/m4/summarize.py eval/m4/confirm.json`. These [trial records](confirm.json) contain a single new seven-word prompt repeated by four synthetic voices under two conditions. Source similarity remained high relative to Neural despite the transcription improvement. On noisy unconverted speech the verifier accepted only one of four genuine speakers, so failed matches under noise provide especially weak evidence of anonymity.

| Audio | Mode | Errors | WER | Source cosine | Target cosine | Source accepts | Target accepts |
|---|---|---:|---:|---:|---:|---:|---:|
| clean | input | 0/28 | 0.0% | 0.713 | 0.181 | 4/4 | 0/4 |
| clean | neural | 12/28 | 42.9% | 0.115 | 0.160 | 0/4 | 0/4 |
| clean | dsp | 6/28 | 21.4% | 0.169 | 0.163 | 0/4 | 0/4 |
| clean | phonetic | 0/28 | 0.0% | 0.447 | 0.118 | 0/4 | 0/4 |
| noisy | input | 0/28 | 0.0% | 0.623 | 0.198 | 1/4 | 0/4 |
| noisy | neural | 23/28 | 82.1% | 0.006 | 0.077 | 0/4 | 0/4 |
| noisy | dsp | 16/28 | 57.1% | 0.009 | 0.054 | 0/4 | 0/4 |
| noisy | phonetic | 2/28 | 7.1% | 0.331 | 0.087 | 0/4 | 0/4 |
