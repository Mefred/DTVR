# DTVR · Direct Target Voice Replacement

[Implementation tracker](https://github.com/Mefred/DTVR/issues/1) · [Neural conversion milestone](https://github.com/Mefred/DTVR/issues/2)

DTVR is an experimental Rust voice converter. It learns a small acoustic profile from a local WAV and resynthesizes incoming speech with new excitation. The GPUI desktop app monitors the default microphone through the default playback device. The same executable can convert files.

**Expect a synthetic vocoder sound.** The default engine uses a [bundled neural encoder and hybrid neural source-filter vocoder](models/README.md) trained on synthetic English speech. Inference runs locally in Rust. The original DSP engine remains available for comparison. Target resemblance, intelligibility, and speaker anonymity are unverified. Rhythm, accent, pitch movement and spectral features can identify the speaker. Use recordings with permission and disclose synthetic speech.

## Evaluation

[Phonetic mode (M4)](eval/m4/README.md) is experimental. In the [synthetic regression suite](eval/m4/RESULTS.md), word errors fell to 6 of 88. The verifier still accepted **zero of 12 target matches**, and mean similarity to the source increased from 0.130 (Neural) to 0.329. Keep this tradeoff in mind when choosing a mode. No mode guarantees anonymity.

In the [M3 synthetic pilot](eval/RESULTS.md), Whisper tiny.en made 46 word errors with Neural, 25 with DSP and zero with Seed-VC across 88 reference words. An independent speaker verifier accepted 10 of 12 Seed-VC target matches and none for either DTVR mode. Both DTVR modes had less energy-envelope timing drift. These short synthetic trials leave human judgments and anonymity unresolved. See the [protocol](eval/README.md) and [open study tasks](https://github.com/Mefred/DTVR/issues/3).

## Run

Use current stable Rust. Desktop Linux builds target X11 or XWayland and require a Vulkan driver. On Debian or Ubuntu, install the build dependencies with:

```sh
sudo apt install build-essential pkg-config libasound2-dev libxkbcommon-x11-dev libfontconfig1-dev libx11-xcb-dev libxcb1-dev
cargo run --locked --release
```

1. Plug in headphones and select your microphone and headphones in system audio settings.
2. Choose a WAV with 10–30 seconds of clear solo speech. You can also launch with `cargo run --locked --release -- target.wav`. On Linux the file picker uses the desktop portal.
3. Select **Neural**, **Phonetic** or **DSP** while stopped. Start monitoring at low volume. The meter shows microphone peaks. Processing shows the latest converter block time. Gaps count playback underruns and input blocks with dropped output.
4. Stop monitoring before changing the target. The monitor sends to playback only. To route it to another app, configure a virtual cable externally.

Use release mode for live audio. A debug build may miss deadlines. Live audio accepts default devices at 16–192 kHz with f32, i16 or u16 samples.

### Convert files without a desktop

```sh
cargo run --locked --release --no-default-features -- target.wav source.wav converted.wav
cargo run --locked --release --no-default-features -- --dsp target.wav source.wav baseline.wav
cargo run --locked --release --no-default-features -- --phonetic target.wav source.wav phonetic.wav
```

Use `--neural` (default), `--phonetic` or `--dsp` before the paths in either desktop or file mode. Input WAVs are mixed to mono and resampled to 16 kHz. Choose a new output path. The writer refuses to overwrite files. Output is 16-bit mono PCM, with duration rounded to a sample. File conversion reads the recordings into memory. No model service or audio upload is involved.

## Signal path

- **Profile** · Analyze up to the first 30 seconds of the reference every 10 ms. Retain voiced and unvoiced log spectra and median voiced pitch.
- **Analysis** · Collect 80 samples at 16 kHz (5 ms). Estimate voicing, fundamental frequency and a 32-band envelope from 32 ms of history ending at the current block. Track source pitch with a running baseline.
- **Mapping** · Scale relative source pitch around the target median. In Neural mode, encode each spectrum into 16 values, average the source code with four nearest target codes, and smooth with 25% of the previous code. The decoder predicts 64 log magnitude bands and a noise control for each block. DSP mode blends the four closest target spectra with 28% of the source log envelope.
- **Phonetic mode** · Analyze the target every 5 ms. The classifier reads 64 spectral bands from the current window and one ending 20 ms earlier. It estimates a probability for each of 32 speech sounds. Use those probabilities to build and retrieve target spectra. Reduce the influence of poorly represented sounds and preserve more detail in unvoiced consonants.
- **Synthesis** · Generate pulses and noise, then shape them with minimum-phase filters and crossfade consecutive blocks. No dry waveform is mixed into the result.
- **Transport** · CPAL captures and plays audio. Streaming resamplers use past samples. A bounded single-producer/single-consumer queue holds up to 25 ms and starts playback after about 5 ms.

Zero lookahead means the live converter reads no blocks beyond the current one. The block itself, causal filtering, analysis response, scheduling, queue and hardware all contribute delay. The file resampler uses a centered kernel. CLI timings measure only the converter call, excluding device I/O, file resampling and target preparation.

## Verify

```sh
cargo test --locked
cargo test --locked --no-default-features
./scripts/smoke.sh
```

The smoke test requires Bash, Python 3 and FFmpeg with the Flite filter. It generates two synthetic speakers reading different text, converts stereo 44.1 kHz speech with all three engines, checks for distinct signals and equal duration, and prints the temporary directory for listening.

Before comparing with Seed-VC, pin its checkpoint and settings and run both converters on the same held-out recordings. Measure transcription error, pitch-contour correlation, source and target similarity with an independent speaker verifier, and blinded listener ratings. Test familiar listeners separately. Measure physical round-trip delay with loopback and report percentiles and gaps under sustained load. A low verifier score alone cannot guarantee anonymity.
