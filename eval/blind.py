"""Build local, counterbalanced synthetic listening kits without engine labels."""
import csv
import io
import random
import secrets
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

from common import ENGINES, SPEC, WORK, clip


def schedule(rng):
    pairs = SPEC["pairs"]
    prompts = SPEC["trials"]
    assert len(prompts) == len(ENGINES)
    blocks = []
    for first in range(len(pairs)):
        for offset in range(len(ENGINES)):
            block = []
            for i, prompt in enumerate(prompts):
                s, t = pairs[(first+i) % len(pairs)]
                block.append((s, t, prompt, ENGINES[(offset+i) % len(ENGINES)]))
            rng.shuffle(block)
            blocks.append(block)
    rng.shuffle(blocks)
    return blocks


def render(path):
    x, rate = sf.read(path)
    if rate != 16000:
        x = resample_poly(x, 16000, rate)
    rms = np.sqrt(np.mean(x*x))
    if not np.isfinite(rms) or rms < 1e-6:
        raise ValueError(f"Invalid audio in {path}")
    x *= min(0.075/rms, .95/max(abs(x)))
    buf = io.BytesIO()
    sf.write(buf, x, 16000, format="WAV", subtype="PCM_16")
    return buf.getvalue()


INSTRUCTIONS = """Synthetic voice listening pilot

Only participate if you agreed to this listening test. Stop at any time.
Use headphones at a comfortable volume. Do not include personal information.
For each numbered trial, listen to sample first. Write what you heard.
Rate naturalness (1 very artificial, 5 very natural) and intelligibility
(1 nothing understood, 5 all words clear). Next listen to the reference.
Rate target voice resemblance (1 completely different, 5 same voice).
Intermediate ratings 2 through 4 are allowed. Complete only your assigned
kit and return ratings.csv to the study organizer through the agreed channel.
"""


def build():
    output = WORK / "blind"
    output.mkdir(exist_ok=False)
    with (output / "private-key.csv").open("w", newline="") as f:
        key = csv.writer(f)
        key.writerow(["kit","item","source","target","prompt","engine"])
        for block in schedule(random.SystemRandom()):
            kit = secrets.token_hex(6)
            with ZipFile(output / f"{kit}.zip", "x", ZIP_DEFLATED) as z:
                z.writestr("instructions.txt", INSTRUCTIONS)
                answers = io.StringIO()
                csv_out = csv.writer(answers)
                csv_out.writerow(["kit","item","transcript","naturalness","intelligibility","target"])
                for i,(s,t,p,e) in enumerate(block, 1):
                    key.writerow([kit,i,s,t,p,e])
                    csv_out.writerow([kit,i,"","","",""])
                    z.writestr(f"{i}-sample.wav", render(WORK / f"{s}-{t}-{p}-{e}.wav"))
                    z.writestr(f"{i}-reference.wav", render(clip(t, "reference")))
                z.writestr("ratings.csv", answers.getvalue())


if __name__ == "__main__":
    build()
