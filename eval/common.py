import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "pilot.json").read_text())
MODELS = Path(os.environ["M3_MODELS"]).resolve()
WORK = Path(os.environ["M3_WORK"]).resolve()
WORK.mkdir(exist_ok=True, parents=True)
ENGINES = ("neural", "dsp", "seed")


def trials():
    for src, target in SPEC["pairs"]:
        for prompt in SPEC["trials"]:
            yield src, target, prompt, f"{src}-{target}-{prompt}"


def clip(speaker, prompt):
    return WORK / f"{speaker}-{prompt}.wav"
