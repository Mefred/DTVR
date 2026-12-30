"""Run the upstream Seed-VC v1 inference routine with pinned local assets on CPU."""
import argparse
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

from common import SPEC, MODELS, WORK, clip, trials

repo = Path(sys.argv[1]).resolve()
revision = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
options = SPEC["seed_vc"].copy()
if revision != options.pop("commit"):
    raise ValueError("Incorrect Seed-VC revision")
os.chdir(repo)
sys.path.insert(0, str(repo))
import inference

base = MODELS / "Plachta/Seed-VC"
config = yaml.safe_load((base / "config_dit_mel_seed_uvit_whisper_small_wavenet.yml").read_text())
for section in ("speech_tokenizer", "vocoder"):
    part = config["model_params"][section]
    part["name"] = str(MODELS / part["name"])
local_config = WORK / "seed.yml"
local_config.write_text(yaml.safe_dump(config))
inference.load_custom_model_from_hf = lambda repo_id, model_filename, config_filename: str(
    MODELS / repo_id / model_filename)
inference.device = torch.device("cpu")
args = argparse.Namespace(**options, checkpoint=str(base / "DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned.pth"),
                          config=str(local_config), output=str(WORK))
# Upstream CLI loads the same weights on every call. Keep one model resident.
models = inference.load_models(args)
inference.load_models = lambda _: models
for index, (src, target, prompt, name) in enumerate(trials()):
    dest = WORK / f"{name}-seed.wav"
    if dest.exists():
        continue
    random.seed(100 + index)
    np.random.seed(100 + index)
    torch.manual_seed(100 + index)
    args.source = str(clip(src, prompt))
    args.target = str(clip(target, "reference"))
    print(name, flush=True)
    inference.main(args)
    path, = WORK.glob(f"vc_{src}-{prompt}_{target}-reference_*.wav")
    path.rename(dest)
