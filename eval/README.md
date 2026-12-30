# M3 evaluation protocol

[Synthetic pilot results](RESULTS.md) · [Implementation issue](https://github.com/Mefred/DTVR/issues/3)

This pilot tests the measurement pipeline. The unit is one generated English sentence from one source converted toward a different synthetic voice. It cannot establish human voice quality, anonymity, or which system listeners prefer.

## Reproduce the synthetic pilot

Use a fresh disposable directory outside the checkout, Linux x86-64, Python 3.12, Git, curl, Rust and uv. Allow several GB of free space. Fetching weights and dependencies requires network access. Inference uses local files. Review the [pinned asset list](models.tsv), model licenses and upstream code before running. The GPL Seed-VC checkout is an external evaluation program. Neither it nor its models are bundled with DTVR.

From the DTVR repository root, run the following in Bash.

```bash
set -eu
base=$(mktemp -d)
export M3_MODELS="$base/models" M3_WORK="$base/pilot"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
uv venv --python 3.12 "$base/venv"
source "$base/venv/bin/activate"
uv pip install --extra-index-url https://download.pytorch.org/whl/cpu -r eval/requirements.txt
git clone https://github.com/Plachtaa/seed-vc.git "$base/seed"
git -C "$base/seed" checkout --detach 51383efd921027683c89e5348211d93ff12ac2a8
python eval/fetch.py > "$base/downloads"
cmp eval/assets.sha256 "$base/downloads"
export HF_HUB_OFFLINE=1
cargo build --locked --release --no-default-features
python eval/test_metrics.py
python eval/prepare.py "${CARGO_TARGET_DIR:-target}/release/dtvr"
python eval/seed.py "$base/seed"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python eval/score.py
python eval/report.py > "$base/report.md"
python eval/blind.py
echo "$base"
```

To regenerate the report from the published trial records alone, use Python with NumPy and run `M3_MODELS=/tmp M3_WORK=eval python eval/report.py` from the project root. Numeric results may vary across CPU and library builds. Use a fresh work directory for each run. The Seed runner skips completed clips to allow resuming the same interrupted run.

## Data and controls

- [Manifest](pilot.json) contains all prompts and pairs. Piper en_US-libritts-high synthesizes new speech with noise and duration noise set to zero. Its [model card](https://huggingface.co/rhasspy/piper-voices/blob/b35e8d70c72a6e090b48d2886a80bce91d8a9593/en/en_US/libritts/high/MODEL_CARD) credits LibriTTS train-clean-360 (Zen et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). This is a generated test set, distinct from the Flite training data. The dataset license does not establish personal consent. No original reader recordings or private material are part of this benchmark.
- Voices 0–3 form a directed cycle of four source/target pairs. Every pair uses three identical test prompts. Enrollment uses a fourth sentence. Conversion references and calibration probes have separate prompts. Voices 10–17 are reserved for verifier calibration. Test audio is short, about 1.2–2 seconds. References are about 3.5–3.9 seconds, below DTVR's recommended 10–30 seconds. All systems receive identical mono 16 kHz PCM inputs and references.
- Both DTVR modes use release code at 47a7867. Seed-VC v1 uses the Whisper-small 22.05 kHz checkpoint with BigVGAN, 10 diffusion steps, guidance 0.7, length 1.0, no pitch conditioning or shift, seeds 100–111 in manifest order. The upstream CPU path uses its default Whisper half precision even with diffusion fp16 disabled. The loader reports skipped input position and F0 embedding weights. The estimator recreates its position cache and this run disables F0 conditioning. Upstream also warns about an implicit feature-extractor rate. Its input is explicitly resampled to 16 kHz. These settings benchmark one offline configuration. No matched hardware latency claim is made.
- Score all outputs at 16 kHz. Baseline input rows expose ASR and verifier errors before conversion. No clip selection or time warping occurs after conversion.

## Reading the measures

- **WER** pools substitutions, insertions and deletions over reference words, using greedy Whisper tiny.en with basic text normalization. This measures one recognizer's transcription errors. Speaker or vocoder artifacts can affect ASR differently from human comprehension.
- **F0 r** averages per-clip Pearson correlations of log pitch on co-voiced 10 ms grid points from Praat (65–450 Hz). Require ten common voiced points and nonconstant pitch. Report voiced recall alongside correlation. Exclude undefined values and report their count.
- **Rhythm** is the 1D Wasserstein distance in milliseconds between normalized 10 ms RMS envelopes. It captures energy redistribution and timing shifts, including those due to timbre. It does not directly measure syllable boundary error. Raw duration changes are also recorded.
- **Source and target cosine** use independent SpeechBrain ECAPA-TDNN VoxCeleb embeddings from sentence-mean-centered 80-bin filterbanks. Compare each clip to separate enrollment samples, never to the target conversion prompt. Pick the threshold minimizing mean false-accept and false-reject rates on 8 same-speaker and 56 different-speaker calibration scores. Prefer the stricter threshold in ties. Accept when cosine is at least the threshold. Zero source accepts can reflect severe distortion. Neither the threshold nor the observed error rates establish a privacy guarantee.
- **Intervals** enumerate all 256 ordered bootstrap resamples of four source clusters with replacement. Keep paired conditions and the three sentences together. Use 2.5th and 97.5th percentiles with a fixed fitted threshold. The speakers also recur as targets and prompts repeat, so the intervals are descriptive and can be overly narrow. No population or significance claim follows.

## Listening study gate

The synthetic pilot produces twelve randomized ZIP kits in `$M3_WORK/blind`. Each has one sample per prompt, one per engine, and a different pair for each trial. All 36 conditions appear once per set of kits. The script standardizes file format and playback level, removes engine names and uses random kit IDs. Keep the key separate. Each consenting listener receives one kit. Collect transcriptions and 1–5 ratings for naturalness, intelligibility and target match before decoding the assignments. Do not reuse listeners across kits containing repeated prompts. Do not upload raw responses.

A human study still requires explicitly authorized source, enrollment and target recordings with disjoint text, a predeclared panel and consent for each use. Keep consent records and the speaker mapping outside Git. Verify speaker separation and repeat automated scoring with independently calibrated human thresholds. Use separate listeners familiar with the source for identification. Present balanced source-present and source-absent trials before any reference audio, allow “unknown”, and record hit and false alarm rates. Freeze exclusion rules and panel size before unblinding. Report listener- and speaker-clustered intervals, failures and participant counts. Synthetic kits cannot answer familiar-listener identification.
