"""Generate disjoint calibration, reference, enrollment and test clips."""
import subprocess
import sys
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from piper import PiperVoice, SynthesisConfig
from common import MODELS, SPEC, WORK, clip, trials

voice = PiperVoice.load(MODELS / SPEC["generator"])
speakers = {s for pair in SPEC["pairs"] for s in pair}
assert not speakers.intersection(SPEC["calibration"])
for speaker in sorted(speakers.union(SPEC["calibration"])):
    prompts = (["enroll", "reference"] + SPEC["trials"] if speaker in speakers
               else ["enroll", "calibration"])
    for prompt in prompts:
        cfg = SynthesisConfig(speaker_id=speaker, noise_scale=0., noise_w_scale=0., volume=0.8)
        chunks = voice.synthesize(SPEC["sentences"][prompt], cfg)
        audio = np.concatenate([chunk.audio_float_array for chunk in chunks])
        sf.write(clip(speaker, prompt), resample_poly(audio, 320, 441), 16000)
        print(speaker, prompt, round(len(audio)/22050, 2), flush=True)

for src, target, prompt, name in trials():
    for mode in ("neural", "dsp"):
        subprocess.run([sys.argv[1], "--" + mode, clip(target, "reference"),
                        clip(src, prompt), WORK / f"{name}-{mode}.wav"], check=True)
