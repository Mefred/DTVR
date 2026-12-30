"""Train a causal phone classifier and test held-out speaker decodability."""
import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "models"
DATA = Path(os.environ["M4_WORK"])
SPEC = json.loads((HERE / "corpus.json").read_text())
PILOT = json.loads((HERE.parent / "pilot.json").read_text())
CONFIG = Path(os.environ["M3_MODELS"]) / (PILOT["generator"] + ".json")
MAP = json.loads(CONFIG.read_text())["phoneme_id_map"]
# Pool rare and acoustically similar IPA symbols. Treat stress, length and
# blank tokens as unlabeled time between adjacent segment centers.
GROUPS = ["i", "ɪᵻ", "ɛe", "æ", "aɑɐ", "ɔo", "uʊ", "ʌə", "ɜɚ",
          "p", "b", "t", "d", "ɾ", "k", "ɡg", "f", "v", "θ", "ð", "s", "z",
          "ʃ", "ʒ", "h", "m", "n", "ŋ", "l", "ɹr", "w", "j"]
LABELS = {MAP[c][0]: i for i, group in enumerate(GROUPS) for c in group if c in MAP}


def example(speaker, index):
    with np.load(DATA / f"{speaker}-{index}.npz") as row:
        x, ids, durations = row["audio"], row["ids"], row["durations"]
    labels = np.array([LABELS.get(i, -1) for i in ids])
    centers = (np.cumsum(durations) - durations/2) * (256/22050)
    frames = np.lib.stride_tricks.sliding_window_view(x, 512)[::80]
    times = (np.arange(len(frames))*80+256)/16000
    distance = abs(times[:, None] - centers[None])
    distance[:, labels < 0] = np.inf
    mask = (np.mean(frames**2, axis=1) > .003**2) & (distance.min(axis=1) < .055)
    power = abs(np.fft.rfft(frames * np.hanning(513)[:-1])[:, :256])**2
    bands = power.reshape(-1, 64, 4).sum(axis=2)
    bands = 0.5 * np.log(bands/(bands.sum(axis=1, keepdims=True)+1e-12) + 1e-7)
    prior = np.vstack((np.repeat(bands[:1], 4, axis=0), bands[:-4]))
    features = np.hstack((bands, prior))
    return features[mask].astype("f"), labels[distance.argmin(axis=1)][mask]


def dataset(voices, sentences):
    rows = []
    for speaker in voices:
        for i in range(len(sentences)):
            x, y = example(speaker, i)
            rows.append((x, y, np.full(len(x), voices.index(speaker)), np.full(len(x), i)))
    return tuple(np.concatenate(parts) for parts in zip(*rows))


def forward(x, layers):
    states = [(x+4)/3]
    for i, (w, b) in enumerate(layers):
        z = states[-1] @ w.T + b
        if i == len(layers)-1:
            z = np.exp(z-z.max(axis=1, keepdims=True))
            states.append(z/z.sum(axis=1, keepdims=True))
        else:
            states.append(np.tanh(z))
    return states


def fit(x, y):
    rng = np.random.default_rng(497)
    dims = [128, 64, 48, 32]
    layers = [(rng.normal(0, a**-.5, (b, a)).astype("f"), np.zeros(b, "f"))
              for a, b in zip(dims, dims[1:])]
    params = [p for layer in layers for p in layer]
    m, v = [[np.zeros_like(p) for p in params] for _ in range(2)]
    for step in range(1, 3001):
        batch = rng.integers(len(x), size=128)
        # Apply the same smooth random channel coloration to both frames.
        tilt = rng.normal(0, .32, (128, 8)).astype("f")
        left = np.arange(64)//8
        weight = (np.arange(64)%8 / 8).astype("f")
        curve = tilt[:, left]*(1-weight) + tilt[:, np.minimum(left+1, 7)]*weight
        states = forward(x[batch] + np.tile(curve, (1, 2)), layers)
        grad = states[-1]
        grad[np.arange(len(batch)), y[batch]] -= 1
        grad /= len(batch)
        grads = []
        for i in reversed(range(len(layers))):
            grads[0:0] = [grad.T @ states[i], grad.sum(axis=0)]
            if i:
                grad = (grad @ layers[i][0]) * (1-states[i]**2)
        lr = .002 if step < 2500 else .0005
        for j, (p, g) in enumerate(zip(params, grads)):
            m[j] = .9*m[j] + .1*g
            v[j] = .999*v[j] + .001*g**2
            p -= lr * (m[j]/(1-.9**step)) / (np.sqrt(v[j]/(1-.999**step))+1e-8)
    return layers


def probe(features, speakers, prompts):
    # Train a fresh ridge classifier on 3 prompts per held-out speaker.
    # Score the other 3. This is a diagnostic, never an anonymity guarantee.
    train = prompts < 3
    x = features.astype(float)
    x = (x-x[train].mean(axis=0)) / (x[train].std(axis=0)+1e-5)
    y = np.eye(4)[speakers]
    weights = np.linalg.solve(x[train].T@x[train] + np.eye(x.shape[1])*10,
                              x[train].T@y[train])
    predicted = x @ weights
    acc = [np.mean(predicted[(speakers==s)&~train].argmax(axis=1)==s) for s in range(4)]
    return float(np.mean(acc))


if __name__ == "__main__":
    x, y, _, _ = dataset(SPEC["train"], SPEC["sentences"])
    tx, ty, speaker, prompt = dataset(SPEC["probe"], SPEC["probe_sentences"])
    layers = fit(x, y)
    post = forward(tx, layers)[-1]
    metrics = dict(training_frames=len(x), held_out_frames=len(tx),
                   phone_accuracy=float(np.mean(post.argmax(axis=1)==ty)),
                   majority_baseline=float(np.mean(ty==np.bincount(y).argmax())),
                   raw_speaker_accuracy=probe(tx, speaker, prompt),
                   posterior_speaker_accuracy=probe(post, speaker, prompt))
    print(metrics)
    assert metrics["phone_accuracy"] > metrics["majority_baseline"]
    weights = np.concatenate([p.ravel() for layer in layers for p in layer]).astype("<f4")
    (OUT / "phones.bin").write_bytes(weights.tobytes())
    np.savetxt(OUT / "phones-reference.txt", np.hstack((tx,post))[::700], fmt="%.8g")
    (OUT / "phones.json").write_text(json.dumps(dict(groups=GROUPS, **metrics),
                                                indent=2, ensure_ascii=False)+"\n")
