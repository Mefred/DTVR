"""Train the DTVR v1 neural source-filter model on locally generated speech."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
from pathlib import Path
import subprocess
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "models"
TRAIN = """
A small red boat slipped past the lighthouse before dawn.
Send the package to the third floor and ring the bell twice.
Seven children were playing chess in the shade of a large oak tree.
Where did you leave the keys to the old blue truck?
I thought we might take the train through the mountains this summer.
Fresh bread and butter make a fine breakfast on a cold day.
A quiet breeze moved across the lake and shook the yellow leaves.
Please check the weather forecast before you close the windows.
She chose a bright orange scarf and a pair of warm gloves.
The musician gently placed his violin back inside the case.
Which road leads to the station near the south end of town?
The doctor asked me to breathe slowly and count from one to ten.
We watched a flock of geese fly over the frozen field.
This narrow bridge has carried heavy traffic for fifty years.
The shopkeeper weighed the apples and wrote the price on a paper bag.
Turn the volume down a little so we can hear each other clearly.
I forgot to put the silver spoons back in the kitchen drawer.
The judges examined each photograph very carefully.
There was a sudden flash of lightning followed by a long low rumble.
Would you like another cup of tea before we begin?
"""
TEST = """
An empty glass stood beside the purple vase on my desk.
Our train arrived just minutes after sunset.
How much farther do we have to walk along this winding path?
The chef chopped vegetables while the soup simmered.
"""


def data(voice, sentences):
    phrase = " ".join(sentences.split())
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"flite=text='{phrase}':voice={voice}",
        "-ar", "16000", "-f", "f32le", "-"
    ])
    frames = np.lib.stride_tricks.sliding_window_view(np.frombuffer(raw, "<f4"), 512)[::160]
    frames = frames[np.mean(frames**2, axis=1) >= 0.002**2]
    power = abs(np.fft.rfft(frames * np.hanning(513)[:-1])[:, :256])**2
    power /= power.sum(axis=1, keepdims=True)

    def bands(width):
        return 0.5 * np.log(power.reshape(len(frames), -1, width).sum(axis=2) + 1e-7)

    # Spectral flatness gives a continuous noise control for pulse excitation.
    flat = np.exp(np.log(power * 256 + 1e-8).mean(axis=1, keepdims=True))
    return bands(8), np.concatenate((bands(4), np.sqrt(flat) * 10), axis=1)


def forward(x, layers):
    states = [x]
    for i, (w, b) in enumerate(layers):
        z = states[-1] @ w.T + b
        states.append(np.tanh(z) if i < len(layers) - 1 else z)
    return states


def train():
    rng = np.random.default_rng(1729)
    x, y = [np.vstack(t).astype("f") for t in zip(*(data(v, TRAIN) for v in ("awb", "rms", "slt")))]
    tx, ty = data("kal16", TEST)
    # Affine scales are fixed and mirrored in src/neural.rs.
    x, y = (x + 4) / 3, (y + 4) / 3
    dims = [32, 48, 16, 48, 65]
    layers = [(rng.normal(0, a**-0.5, (b, a)).astype("f"), np.zeros(b, "f"))
              for a, b in zip(dims, dims[1:])]
    params = [p for layer in layers for p in layer]
    m, v = [[np.zeros_like(p) for p in params] for _ in range(2)]
    for step in range(1, 6001):
        batch = rng.integers(len(x), size=128)
        states = forward(x[batch], layers)
        grad = (states[-1] - y[batch]) / len(batch)
        grads = []
        for i in reversed(range(len(layers))):
            grads[0:0] = [grad.T @ states[i], grad.sum(axis=0)]
            grad = (grad @ layers[i][0]) * (1 - states[i]**2)
        lr = 0.003 if step < 5000 else 0.0006
        for j, (p, g) in enumerate(zip(params, grads)):
            m[j] = 0.9 * m[j] + 0.1 * g
            v[j] = 0.999 * v[j] + 0.001 * g**2
            p -= lr * (m[j] / (1 - 0.9**step)) / (np.sqrt(v[j] / (1 - 0.999**step)) + 1e-8)

    states = forward((tx + 4) / 3, layers)
    pred = states[-1] * 3 - 4
    def error(a):
        return np.mean(abs(a[..., :64] - ty[:, :64])) * 20 / np.log(10)
    baseline = error(y.mean(axis=0) * 3 - 4)
    print(f"{len(x)} train frames, {len(tx)} held out. Log magnitude MAE {error(pred):.3f} dB vs constant mean {baseline:.3f} dB")
    print(f"Noise control MAE {np.mean(abs(pred[:, -1] - ty[:, -1])) / 10:.4f}")
    assert error(pred) < baseline * 0.6 and np.isfinite(pred).all()
    weights = np.concatenate([p.ravel() for p in params]).astype("<f4")
    (OUT / "v1.bin").write_bytes(weights.tobytes())
    golden = np.hstack((tx, states[2], pred))[::100]
    np.savetxt(OUT / "v1-reference.txt", golden, fmt="%.8g")


if __name__ == "__main__":
    train()
