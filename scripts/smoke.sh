#!/usr/bin/env bash
# Generate local speech fixtures with disjoint text. Requires FFmpeg with libflite.
set -euo pipefail
cd "$(dirname "$0")/.."
dir=$(mktemp -d)
echo "Audio directory $dir"
ffmpeg -v error -f lavfi -i "flite=text='The quick brown fox jumps over the lazy dog. Have you ever watched a river in the early morning? Every day the light changes.':voice=slt" -ar 16000 "$dir/target.wav"
ffmpeg -v error -f lavfi -i "flite=text='Welcome to the voice conversion test. This sentence has short pauses and a different rhythm. Can you understand the words?':voice=kal" -ar 44100 -ac 2 "$dir/source.wav"
cargo run --locked --release --no-default-features -- "$dir/target.wav" "$dir/source.wav" "$dir/converted.wav"
cargo run --locked --release --no-default-features -- --dsp "$dir/target.wav" "$dir/source.wav" "$dir/dsp.wav"
cargo run --locked --release --no-default-features -- --phonetic "$dir/target.wav" "$dir/source.wav" "$dir/phonetic.wav"
python3 - "$dir" <<'PY'
from pathlib import Path
from sys import argv
import array, wave
root = Path(argv[1])
with wave.open(str(root / "source.wav")) as src, wave.open(str(root / "converted.wav")) as dst:
    assert (dst.getframerate(), dst.getnchannels(), dst.getsampwidth()) == (16000, 1, 2)
    assert abs(dst.getnframes() - src.getnframes()*16000/src.getframerate()) <= 1
    samples = array.array("h", dst.readframes(dst.getnframes()))
    assert max(map(abs, samples)) > 1000
    with wave.open(str(root / "dsp.wav")) as dsp:
        assert dsp.getparams() == dst.getparams()
        baseline = array.array("h", dsp.readframes(dsp.getnframes()))
        assert max(map(abs, baseline)) > 1000
        assert samples != baseline
    with wave.open(str(root / "phonetic.wav")) as phone:
        assert phone.getparams() == dst.getparams()
        candidate = array.array("h", phone.readframes(phone.getnframes()))
        assert max(map(abs, candidate)) > 1000
        assert candidate != samples and candidate != baseline
    print("All three engines passed duration, format, distinct output and signal checks")
PY
