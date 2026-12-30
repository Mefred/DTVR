"""Summarize the additional held-out voices without pooling noise conditions."""
import json
import sys
from pathlib import Path
from statistics import mean

spec = json.loads(Path(__file__).with_name("confirmation.json").read_text())
modes = ("input", "neural", "dsp", "phonetic")
rows = json.loads(Path(sys.argv[1]).read_text())["trials"]
expected = {(s,t,p,e) for s,t in spec["pairs"] for p in spec["trials"] for e in modes}
assert len(rows) == len(expected) and expected == {
    (r["source"],r["target"],r["prompt"],r["engine"]) for r in rows}
print("| Audio | Mode | Errors | WER | Source cosine | Target cosine | Source accepts | Target accepts |")
print("|---|---|---:|---:|---:|---:|---:|---:|")
for prompt in spec["trials"]:
    for mode in modes:
        group = [r for r in rows if r["prompt"] == prompt and r["engine"] == mode]
        errors = sum(r["errors"] for r in group)
        words = sum(r["words"] for r in group)
        cosines = [mean(r[key+"_cos"] for r in group) for key in ("source","target")]
        accepts = [sum(r[key+"_match"] for r in group) for key in ("source","target")]
        print(f"| {prompt} | {mode} | {errors}/{words} | {errors/words:.1%} | "
              f"{cosines[0]:.3f} | {cosines[1]:.3f} | {accepts[0]}/{len(group)} | {accepts[1]}/{len(group)} |")
