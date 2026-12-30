"""Signal metrics and verification calibration. Higher correlation is better."""
import numpy as np
import parselmouth
from scipy.stats import wasserstein_distance


def pitch(x):
    track = parselmouth.Sound(x, sampling_frequency=16000).to_pitch(
        time_step=.01, pitch_floor=65, pitch_ceiling=450)
    # Use a shared 10 ms clock even when output durations differ.
    t = np.arange(0, len(x) / 16000, .01)
    return np.interp(t, track.xs(), track.selected_array["frequency"], left=0, right=0)


def rhythm(x):
    blocks = x[:len(x)//160*160].reshape(-1, 160)
    return np.sqrt(np.mean(blocks**2, axis=1))


def compare(source, output):
    a, b = pitch(source), pitch(output)
    n = min(len(a), len(b))
    mask = (a[:n] > 0) & (b[:n] > 0)
    corr = None
    if mask.sum() >= 10:
        x, y = np.log2(a[:n][mask]), np.log2(b[:n][mask])
        if min(x.std(), y.std()) > 1e-6:
            corr = float(np.corrcoef(x, y)[0, 1])
    x, y = rhythm(source), rhythm(output)
    drift = wasserstein_distance(np.arange(len(x))*10, np.arange(len(y))*10, x, y)
    return dict(f0_corr=corr, voiced_recall=float(mask.sum()/max(1, (a > 0).sum())),
                rhythm_ms=float(drift), duration_ms=(len(output)-len(source))/16)


def calibrate(same, different):
    # Minimize balanced error, breaking ties toward the stricter threshold.
    values = sorted(set(same + different))
    thresholds = [values[0]] + [(a+b)/2 for a, b in zip(values, values[1:])] + [values[-1]+1e-8]
    rows = []
    for t in thresholds:
        far = float(np.mean(np.asarray(different) >= t))
        frr = float(np.mean(np.asarray(same) < t))
        rows.append(dict(threshold=t, far=far, frr=frr))
    return min(rows, key=lambda r: (r["far"]+r["frr"], -r["threshold"]))
