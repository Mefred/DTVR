"""Create aligned synthetic supervision. Expose VITS durations in memory only."""
import json
import os
from pathlib import Path
import hashlib

import numpy as np
import onnx
import onnxruntime as ort
from piper import PiperVoice
from piper.config import PiperConfig
from scipy.signal import resample_poly

HERE = Path(__file__).resolve().parent
spec = json.loads((HERE / "corpus.json").read_text())
pilot = json.loads((HERE.parent / "pilot.json").read_text())
train, probe = map(set, (spec["train"], spec["probe"]))
reserved = set(pilot["calibration"]).union(*pilot["pairs"])
assert not (train & probe or (train | probe) & reserved)
assert not set(pilot["sentences"].values()).intersection(spec["sentences"] + spec["probe_sentences"])
out = Path(os.environ["M4_WORK"])
out.mkdir(exist_ok=True, parents=True)
root = Path(os.environ["M3_MODELS"])
path = root / pilot["generator"]
checksums = {line.split()[1]: line.split()[0] for line in
             (HERE.parent / "assets.sha256").read_text().splitlines()}
for file in [path, Path(str(path)+".json")]:
    assert hashlib.sha256(file.read_bytes()).hexdigest() == checksums[str(file.relative_to(root))]
graph = onnx.load(path)
graph.graph.output.append(onnx.helper.make_tensor_value_info(
    "w_ceil", onnx.TensorProto.FLOAT, [1, 1, None]))
options = ort.SessionOptions()
options.intra_op_num_threads = 2
session = ort.InferenceSession(graph.SerializeToString(), options, providers=["CPUExecutionProvider"])
config = PiperConfig.from_dict(json.loads(Path(str(path)+".json").read_text()))
voice = PiperVoice(session=session, config=config)
for speaker in spec["train"] + spec["probe"]:
    sentences = spec["sentences"] if speaker in train else spec["probe_sentences"]
    for index, text in enumerate(sentences):
        dest = out / f"{speaker}-{index}.npz"
        if dest.exists():
            continue
        phones, = voice.phonemize(text)
        ids = np.array(voice.phonemes_to_ids(phones), dtype=np.int64)
        raw, durations = session.run(None, dict(input=ids[None], input_lengths=np.array([len(ids)]),
                                              scales=np.array([0., 1., 0.], 'f'), sid=np.array([speaker])))
        durations = durations.flatten().astype(int)
        assert len(durations) == len(ids) and len(raw.flatten()) == durations.sum()*256
        x = resample_poly(raw.flatten(), 320, 441)
        np.savez(dest, audio=x * (.8 / np.max(np.abs(x))), ids=ids, durations=durations)
        print(speaker, index, len(x), flush=True)
