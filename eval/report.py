"""Summarize the four paired source clusters and publish only synthetic metrics."""
import argparse
import itertools
import json
import numpy as np
from common import HERE, ENGINES, trials, WORK

parser = argparse.ArgumentParser()
parser.add_argument("--m4", action="store_true", help="combine phonetic trials with frozen M3 scores")
args = parser.parse_args()
data = json.loads(((HERE if args.m4 else WORK) / "scores.json").read_text())
rows = data["trials"]
if args.m4:
    extra = json.loads((WORK / "phonetic.json").read_text())
    if abs(extra["calibration"]["threshold"] - data["calibration"]["threshold"]) > 1e-4:
        raise ValueError("Calibration mismatch")
    rows.extend(extra["trials"])
    ENGINES = (*ENGINES, "phonetic")
expected = {(s, t, p, e) for s, t, p, _ in trials() for e in ("input", *ENGINES)}
assert len(rows) == len(expected) and expected == {
    (r["source"], r["target"], r["prompt"], r["engine"]) for r in rows}
sources = sorted({r["source"] for r in rows})
draws = list(itertools.product(sources, repeat=len(sources)))
keys = ["wer", "f0_corr", "voiced_recall", "rhythm_ms", "source_cos", "target_cos",
        "source_match", "target_match"]


def stats(batch):
    result = [sum(r["errors"] for r in batch) / sum(r["words"] for r in batch)]
    for key in keys[1:]:
        valid = [r[key] for r in batch if r[key] is not None]
        result.append(np.mean(valid) if valid else np.nan)
    return np.array(result)


def fmt(i, value):
    if i in (0, 2, 6, 7):
        return f"{value:.1%}"
    return f"{value:.1f}" if i == 3 else f"{value:.3f}"


print("# M4 synthetic regression suite\n" if args.m4 else "# Synthetic M3 pilot\n")
print("Four synthetic source and target pairs, three sentences each. "
      "Bracketed ranges are descriptive 95% source-cluster bootstrap intervals. "
      "See [protocol and caveats](README.md).\n")
print("| System | WER | F0 r | Voiced recall | Rhythm ms | Source cosine | Target cosine | Source accept | Target accept |")
print("|---|" + "---:|" * len(keys))
details = []
for engine in ("input", *ENGINES):
    batch = [r for r in rows if r["engine"] == engine]
    clusters = {s: [r for r in batch if r["source"] == s] for s in sources}
    samples = [stats([r for s in draw for r in clusters[s]]) for draw in draws]
    lo, hi = np.nanpercentile(samples, [2.5,97.5], axis=0)
    values = [f"{fmt(i,v)} [{fmt(i,lo[i])}, {fmt(i,hi[i])}]" for i,v in enumerate(stats(batch))]
    print("|", engine, "|", " | ".join(values), "|")
    for s, subset in clusters.items():
        values = [fmt(i,v) for i,v in enumerate(stats(subset))]
        details.append(f"| {s} → {subset[0]['target']} | {engine} | " + " | ".join(values) + " |")

print("\n## Per pair\n")
print("| Pair | System | WER | F0 r | Voiced recall | Rhythm ms | Source cosine | Target cosine | Source accept | Target accept |")
print("|---|---|" + "---:|" * len(keys))
print(*details, sep="\n")
cal = data["calibration"]
print(f"\nECAPA threshold {cal['threshold']:.4f}. Calibration FAR {cal['far']:.1%}, "
      f"FRR {cal['frr']:.1%} on {len(cal['same'])} genuine and {len(cal['different'])} impostor scores. "
      "These rates were fitted on the calibration set. They do not estimate deployment risk.")
print("\n## Failure review\n")
print("Missing F0 correlations excluded from means and intervals =", sum(r["f0_corr"] is None for r in rows))
for e in ENGINES:
    group = [r for r in rows if r["engine"] == e]
    worst = max(group, key=lambda r:r['errors']/r['words'])
    print(f"\n- {e} had {sum(r['errors']>0 for r in group)}/12 clips with transcription errors. "
          f"Worst WER was {worst['errors']/worst['words']:.1%} on pair {worst['source']} → "
          f"{worst['target']}, prompt {worst['prompt']}.")
