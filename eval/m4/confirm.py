"""Matched clean/noisy stress test on additional, disjoint Piper voices."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from piper import PiperVoice, SynthesisConfig
from piper.config import PiperConfig
from scipy.signal import resample_poly
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common

hold = json.loads((HERE / "confirmation.json").read_text())
training = json.loads((HERE / "corpus.json").read_text())
reserved = set(training["train"]+training["probe"]+common.SPEC["calibration"]).union(*common.SPEC["pairs"])
speakers = set().union(*hold["pairs"])
assert not speakers.intersection(reserved)
assert not set(hold["sentences"].values()).intersection(
    training["sentences"]+training["probe_sentences"]+list(common.SPEC["sentences"].values()))
base = common.WORK
common.WORK = base / "confirmation"
common.SPEC.update(hold)
modes = ("neural", "dsp", "phonetic")


def prepare():
    common.WORK.mkdir(exist_ok=False)
    for speaker in common.SPEC["calibration"]:
        for key in ("enroll","calibration"):
            path = common.clip(speaker, key)
            shutil.copyfile(base / path.name, path)
    model = common.MODELS / common.SPEC["generator"]
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    voice = PiperVoice(session=ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"]),
                      config=PiperConfig.from_dict(json.loads(Path(str(model)+".json").read_text())))
    for s in sorted(speakers):
        for key in ("enroll", "reference", "clean"):
            cfg = SynthesisConfig(speaker_id=s, noise_scale=0., noise_w_scale=0., volume=.8)
            chunk, = voice.synthesize(hold["sentences"][key], cfg)
            x = resample_poly(chunk.audio_float_array, 320, 441)
            sf.write(common.clip(s, key), x, 16000)
            if key == "clean":
                noise = np.random.default_rng(s).normal(size=len(x))
                noise *= np.linalg.norm(x) / np.linalg.norm(noise) * 10**(-hold["snr_db"]/20)
                sf.write(common.clip(s, "noisy"), x+noise, 16000)
        print("prepared", s, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    else:
        from score import run
        for src, target, prompt, name in common.trials():
            for mode in modes:
                subprocess.run([sys.argv[1], "--"+mode, common.clip(target,"reference"),
                                common.clip(src,prompt), common.WORK/f"{name}-{mode}.wav"],check=True)
        run(("input", *modes), "confirm.json")
