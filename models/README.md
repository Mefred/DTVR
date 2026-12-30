# DTVR v1 model card

A compact experimental neural source-filter vocoder for local, block-causal voice conversion. The encoder learns a lossy acoustic representation. It has no phoneme or speaker labels. The bottleneck can retain speaker information.

## Reproduce

From the repository root, run `python3 scripts/train.py` with NumPy 2.3.5 and FFmpeg 7.1.5 built with Flite. Training uses a fixed seed and writes the weights and inference test vectors here. Library and CPU differences may change exact weights. Keep both files together when retraining. Python and FFmpeg are unnecessary at runtime.

The script synthesizes its own English sentences with Flite voices awb, rms and slt. Training uses 19,436 nonsilent 32 ms frames at 10 ms intervals. Evaluation uses 1,098 frames from different sentences with kal16. No recordings are shipped. These small synthetic datasets do not cover human speech diversity, environmental noise or non-English pronunciation.

## Architecture and format

- A periodic Hann window and 512-point FFT produce 32 normalized log magnitude bands at 16 kHz. Encode with 32 → 48 → 16 units, then decode with 16 → 48 → 65 units. All hidden activations use tanh. The output is linear.
- Optimize squared error with Adam for 6,000 batches of 128. The first 64 outputs estimate log magnitude in 125 Hz bands. The last estimates ten times the square root of spectral flatness, used to control the noise component.
- Each layer stores row-major output-by-input weights then biases in little-endian float32. Inputs use (x + 4) / 3 and outputs invert that transform. Each reference row stores 32 inputs, 16 bottleneck values and 65 decoded values.
- Held-out reconstruction mean absolute error was 2.446 dB across log magnitude bands versus 11.302 dB for the training mean. Noise control mean absolute error was 0.0232 on a 0–1 scale. These measures exclude target matching, waveform synthesis and listener judgments.

Use only authorized voices. This research model has no guarantee of intelligibility, anonymity or vocal likeness. See [evaluation issue #3](https://github.com/Mefred/DTVR/issues/3).
