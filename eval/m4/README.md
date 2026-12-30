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
