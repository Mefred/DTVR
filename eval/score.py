"""Offline ASR and independent ECAPA evaluation on the synthetic manifest."""
import json
from functools import lru_cache

import jiwer
import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from speechbrain.lobes.features import Fbank
from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from common import WORK, MODELS, SPEC, ENGINES, trials, clip
from metrics import calibrate, compare

torch.set_grad_enabled(False)
asr_dir = MODELS / "openai/whisper-tiny.en"
processor = WhisperProcessor.from_pretrained(asr_dir)
asr = WhisperForConditionalGeneration.from_pretrained(asr_dir).eval()
fbank = Fbank(n_mels=80)
ecapa = ECAPA_TDNN(input_size=80, channels=[1024,1024,1024,1024,3072],
                   kernel_sizes=[5,3,3,3,1], dilations=[1,2,3,4,1],
                   attention_channels=128, lin_neurons=192)
ecapa.load_state_dict(torch.load(MODELS / "speechbrain/spkrec-ecapa-voxceleb/embedding_model.ckpt",
                                 map_location="cpu", weights_only=True))
ecapa.eval()


@lru_cache(None)
def audio(path):
    x, rate = sf.read(path)
    if rate != 16000:
        x = resample_poly(x, 16000, rate)
    if x.ndim != 1 or not np.all(np.isfinite(x)) or np.max(abs(x)) < .001:
        raise ValueError(f"Invalid clip {path}")
    return x


@lru_cache(None)
def embedding(path):
    features = fbank(torch.tensor(audio(path), dtype=torch.float32)[None])
    vector = ecapa(features - features.mean(dim=1, keepdim=True)).flatten()
    return vector / vector.norm()


def similarity(path, speaker):
    return float(embedding(path) @ embedding(clip(speaker, "enroll")))


def recognize(x):
    inputs = processor(x.astype("f"), sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
    ids = asr.generate(inputs.input_features, attention_mask=inputs.attention_mask, do_sample=False, num_beams=1, max_new_tokens=48)
    return processor.batch_decode(ids, skip_special_tokens=True)[0].strip()


def run(engines=("input", *ENGINES), filename="scores.json"):
    same, other = [], []
    for a in SPEC["calibration"]:
        for b in SPEC["calibration"]:
            (same if a == b else other).append(similarity(clip(a, "calibration"), b))
    calibration = calibrate(same, other)
    print(calibration, flush=True)
    rows = []
    for engine in engines:
        for src, target, prompt, name in trials():
            source = audio(clip(src, prompt))
            path = clip(src, prompt) if engine == "input" else WORK / f"{name}-{engine}.wav"
            x = audio(path)
            hyp = recognize(x)
            normalize = processor.tokenizer.basic_normalize
            ref = normalize(SPEC["sentences"][prompt])
            sub = jiwer.process_words(ref, normalize(hyp))
            row = dict(source=src, target=target, prompt=prompt, engine=engine,
                       hypothesis=hyp, errors=sub.substitutions+sub.deletions+sub.insertions,
                       words=len(ref.split()), **compare(source, x))
            for role, identity in [("source", src), ("target", target)]:
                score = similarity(path, identity)
                row[role+"_cos"] = score
                row[role+"_match"] = int(score >= calibration["threshold"])
            rows.append(row)
            print(name, engine, hyp, flush=True)
    result = dict(calibration=dict(**calibration, same=same, different=other), trials=rows)
    (WORK / filename).write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    run()
