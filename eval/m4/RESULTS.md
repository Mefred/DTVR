# M4 synthetic regression suite

Four synthetic source and target pairs, three sentences each. Bracketed ranges are descriptive 95% source-cluster bootstrap intervals. See [protocol and caveats](README.md).

| System | WER | F0 r | Voiced recall | Rhythm ms | Source cosine | Target cosine | Source accept | Target accept |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| input | 1.1% [0.0%, 3.4%] | 1.000 [1.000, 1.000] | 100.0% [100.0%, 100.0%] | 0.0 [0.0, 0.0] | 0.740 [0.721, 0.759] | 0.154 [0.074, 0.231] | 91.7% [75.0%, 100.0%] | 0.0% [0.0%, 0.0%] |
| neural | 52.3% [34.1%, 75.0%] | 0.284 [0.160, 0.478] | 72.7% [63.9%, 80.9%] | 7.1 [5.8, 9.0] | 0.130 [0.124, 0.134] | 0.121 [0.088, 0.153] | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |
| dsp | 28.4% [20.5%, 39.8%] | 0.252 [0.085, 0.457] | 70.1% [59.7%, 78.2%] | 8.2 [5.5, 10.9] | 0.131 [0.114, 0.145] | 0.132 [0.068, 0.196] | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |
| seed | 0.0% [0.0%, 0.0%] | 0.438 [0.345, 0.532] | 83.9% [78.8%, 89.6%] | 45.1 [30.1, 60.1] | 0.126 [0.040, 0.224] | 0.677 [0.649, 0.706] | 0.0% [0.0%, 0.0%] | 83.3% [66.7%, 100.0%] |
| phonetic | 6.8% [4.5%, 9.1%] | 0.301 [0.129, 0.445] | 82.7% [72.8%, 91.2%] | 11.5 [10.3, 13.0] | 0.329 [0.252, 0.395] | 0.117 [0.084, 0.145] | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |

## Per pair

| Pair | System | WER | F0 r | Voiced recall | Rhythm ms | Source cosine | Target cosine | Source accept | Target accept |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 → 1 | input | 0.0% | 1.000 | 100.0% | 0.0 | 0.721 | 0.154 | 100.0% | 0.0% |
| 1 → 2 | input | 0.0% | 1.000 | 100.0% | 0.0 | 0.772 | 0.162 | 100.0% | 0.0% |
| 2 → 3 | input | 4.5% | 1.000 | 100.0% | 0.0 | 0.746 | 0.256 | 100.0% | 0.0% |
| 3 → 0 | input | 0.0% | 1.000 | 100.0% | 0.0 | 0.721 | 0.044 | 66.7% | 0.0% |
| 0 → 1 | neural | 40.9% | 0.234 | 83.1% | 9.8 | 0.134 | 0.154 | 0.0% | 0.0% |
| 1 → 2 | neural | 86.4% | 0.151 | 78.8% | 5.5 | 0.122 | 0.112 | 0.0% | 0.0% |
| 2 → 3 | neural | 27.3% | 0.580 | 69.9% | 6.5 | 0.132 | 0.152 | 0.0% | 0.0% |
| 3 → 0 | neural | 54.5% | 0.170 | 58.9% | 6.7 | 0.132 | 0.067 | 0.0% | 0.0% |
| 0 → 1 | dsp | 22.7% | 0.278 | 81.0% | 12.0 | 0.104 | 0.182 | 0.0% | 0.0% |
| 1 → 2 | dsp | 18.2% | 0.146 | 75.4% | 5.3 | 0.145 | 0.064 | 0.0% | 0.0% |
| 2 → 3 | dsp | 27.3% | 0.560 | 69.7% | 9.9 | 0.146 | 0.210 | 0.0% | 0.0% |
| 3 → 0 | dsp | 45.5% | 0.024 | 54.5% | 5.7 | 0.128 | 0.072 | 0.0% | 0.0% |
| 0 → 1 | seed | 0.0% | 0.338 | 79.4% | 30.0 | 0.108 | 0.717 | 0.0% | 100.0% |
| 1 → 2 | seed | 0.0% | 0.490 | 93.0% | 55.5 | 0.118 | 0.647 | 0.0% | 66.7% |
| 2 → 3 | seed | 0.0% | 0.575 | 78.2% | 30.2 | 0.263 | 0.650 | 0.0% | 66.7% |
| 3 → 0 | seed | 0.0% | 0.351 | 85.1% | 64.6 | 0.014 | 0.695 | 0.0% | 100.0% |
| 0 → 1 | phonetic | 4.5% | 0.403 | 87.1% | 11.6 | 0.319 | 0.156 | 0.0% | 0.0% |
| 1 → 2 | phonetic | 9.1% | 0.038 | 81.0% | 10.6 | 0.361 | 0.111 | 0.0% | 0.0% |
| 2 → 3 | phonetic | 9.1% | 0.486 | 94.7% | 13.8 | 0.215 | 0.134 | 0.0% | 0.0% |
| 3 → 0 | phonetic | 4.5% | 0.275 | 68.0% | 10.1 | 0.421 | 0.068 | 0.0% | 0.0% |

ECAPA threshold 0.6309. Calibration FAR 0.0%, FRR 0.0% on 8 genuine and 56 impostor scores. These rates were fitted on the calibration set. They do not estimate deployment risk.

## Failure review

Missing F0 correlations excluded from means and intervals = 0

- neural had 11/12 clips with transcription errors. Worst WER was 128.6% on pair 1 → 2, prompt b.

- dsp had 10/12 clips with transcription errors. Worst WER was 71.4% on pair 3 → 0, prompt c.

- seed had 0/12 clips with transcription errors. Worst WER was 0.0% on pair 0 → 1, prompt a.

- phonetic had 5/12 clips with transcription errors. Worst WER was 25.0% on pair 2 → 3, prompt a.
