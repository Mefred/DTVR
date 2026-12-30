"""Run the opt-in phonetic candidate against the M3 synthetic fixtures."""
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import WORK, clip, trials
from score import run

for src, target, prompt, name in trials():
    subprocess.run([sys.argv[1], "--phonetic", clip(target, "reference"),
                    clip(src, prompt), WORK / f"{name}-phonetic.wav"], check=True)
run(("phonetic",), "phonetic.json")
data = json.loads((WORK / "phonetic.json").read_text())
baseline = json.loads((HERE.parent / "scores.json").read_text())
if abs(data["calibration"]["threshold"] - baseline["calibration"]["threshold"]) > 1e-4:
    raise ValueError("Verifier calibration differs from M3")
rows = data["trials"]
print("Errors", sum(r["errors"] for r in rows), "/", sum(r["words"] for r in rows))
for key in ("source_cos", "target_cos", "source_match", "target_match", "rhythm_ms", "f0_corr"):
    print(key, sum(r[key] for r in rows)/len(rows))
