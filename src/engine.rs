//! Past-only analysis, target exemplar regression and minimum-phase vocoding.
use crate::{
    RATE,
    neural::{self, Code},
    phones,
};
use anyhow::{Result, ensure};
use rustfft::{Fft, FftPlanner, num_complex::Complex32 as C};
use std::{array, sync::Arc};

pub const HOP: usize = 80;
const N: usize = 512;
const B: usize = 32;
type Bands = [f32; B];
const FLOOR: f32 = 0.002;

struct Spectral {
    fft: Arc<dyn Fft<f32>>,
    ifft: Arc<dyn Fft<f32>>,
    scratch: Vec<C>,
    window: [f32; N],
}
impl Spectral {
    fn new() -> Self {
        let mut p = FftPlanner::new();
        let fft = p.plan_fft_forward(N);
        let ifft = p.plan_fft_inverse(N);
        let len = fft
            .get_inplace_scratch_len()
            .max(ifft.get_inplace_scratch_len());
        Self {
            fft,
            ifft,
            scratch: vec![C::default(); len],
            window: array::from_fn(|i| {
                0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / N as f32).cos()
            }),
        }
    }
    fn envelope<const M: usize>(&mut self, x: &[f32; N]) -> [f32; M] {
        let mut bins: [C; N] = array::from_fn(|i| C::from(x[i] * self.window[i]));
        self.fft.process_with_scratch(&mut bins, &mut self.scratch);
        let width = N / 2 / M;
        let mut bands = array::from_fn(|i| {
            bins[width * i..width * (i + 1)]
                .iter()
                .map(C::norm_sqr)
                .sum::<f32>()
        });
        let energy = bands.iter().sum::<f32>() + 1e-12;
        for b in &mut bands {
            *b = 0.5 * (*b / energy + 1e-7).ln();
        }
        bands
    }

    // Fold the real cepstrum onto positive times to recover a causal filter.
    fn filter<const M: usize>(&mut self, bands: [f32; M]) -> [C; N] {
        let mut h: [C; N] = array::from_fn(|i| {
            let width = (N / 2 / M) as f32;
            let f = ((i.min(N - i) as f32 - (width - 1.) / 2.) / width).max(0.);
            let k = (f as usize).min(M - 1);
            C::from(bands[k] + f.fract() * (bands[(k + 1).min(M - 1)] - bands[k]))
        });
        self.ifft.process_with_scratch(&mut h, &mut self.scratch);
        h[0] /= N as f32;
        for c in &mut h[1..N / 2] {
            *c *= 2. / N as f32;
        }
        h[N / 2..].fill(C::default());
        self.fft.process_with_scratch(&mut h, &mut self.scratch);
        for c in &mut h {
            *c = c.exp();
        }
        let gain = (N as f32 / h.iter().map(C::norm_sqr).sum::<f32>()).sqrt() / N as f32;
        for c in &mut h {
            *c *= gain;
        }
        h
    }
}

fn rms(x: &[f32]) -> f32 {
    (x.iter().map(|s| s * s).sum::<f32>() / x.len() as f32).sqrt()
}

// Normalized correlation on smoothed, decimated history. Prefer the earliest
// strong peak to avoid interpreting multiple periods as a single period.
fn pitch(x: &[f32; N]) -> (f32, f32) {
    let y: [f32; N / 4] = array::from_fn(|i| x[i * 4..i * 4 + 4].iter().sum::<f32>());
    let mut corr = [0.; 60];
    for lag in 9..60 {
        let (mut ab, mut aa, mut bb) = (0., 0., 0.);
        for i in 60..y.len() {
            let (a, b) = (y[i], y[i - lag]);
            ab += a * b;
            aa += a * a;
            bb += b * b;
        }
        corr[lag] = ab / (aa * bb + 1e-12).sqrt();
    }
    let best = corr.iter().copied().fold(0., f32::max);
    for i in 10..59 {
        let (l, m, r) = (corr[i - 1], corr[i], corr[i + 1]);
        if m > 0.48 && m >= best * 0.88 && m > l && m >= r {
            let period = i as f32 + 0.5 * (r - l) / (2. * m - l - r).max(1e-6);
            return (4000. / period, ((m - 0.48) / 0.4).min(1.));
        }
    }
    (0., 0.)
}

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub enum Backend {
    #[default]
    Neural,
    Dsp,
    Phonetic,
}

#[derive(Clone)]
struct Example {
    code: Code,
    bands: Bands,
    voiced: bool,
}
#[derive(Clone)]
pub struct Profile {
    backend: Backend,
    examples: Arc<[Example]>,
    voice: Arc<phones::Voice>,
    pub median_hz: f32,
}
impl Profile {
    pub fn with_backend(mut self, backend: Backend) -> Self {
        self.backend = backend;
        self
    }

    pub fn learn(reference: &[f32]) -> Result<Self> {
        let mut fft = Spectral::new();
        let mut examples = Vec::new();
        let mut pitches = Vec::new();
        for frame in reference.windows(N).step_by(HOP * 2).take(3000) {
            let x: &[f32; N] = frame.try_into().unwrap();
            if rms(x) < FLOOR {
                continue;
            }
            let (hz, v) = pitch(x);
            if v > 0.5 {
                pitches.push(hz);
            }
            let bands = fft.envelope(x);
            examples.push(Example {
                bands,
                code: neural::encode(bands),
                voiced: v > 0.3,
            });
        }
        ensure!(pitches.len() >= 20, "Need more voiced speech in target WAV");
        pitches.sort_by(f32::total_cmp);
        let voice = phones::Voice::learn(
            reference
                .windows(N)
                .step_by(HOP)
                .take(6000)
                .map(|frame| (fft.envelope(frame.try_into().unwrap()), rms(frame) >= FLOOR)),
        );
        Ok(Self {
            voice: Arc::new(voice),
            backend: Backend::default(),
            examples: examples.into(),
            median_hz: pitches[pitches.len() / 2],
        })
    }

    fn neighbors(&self, distance: impl Fn(&Example) -> f32) -> [&Example; 4] {
        let mut nearest = [(f32::MAX, 0usize); 4];
        for (i, e) in self.examples.iter().enumerate() {
            let d = distance(e);
            if d < nearest[3].0 {
                nearest[3] = (d, i);
                for j in (1..4).rev() {
                    if nearest[j].0 < nearest[j - 1].0 {
                        nearest.swap(j, j - 1);
                    }
                }
            }
        }
        nearest.map(|(_, i)| &self.examples[i])
    }

    fn predict(&self, x: Bands, voiced: bool) -> Bands {
        let nearest = self.neighbors(|e| {
            let mut d = if e.voiced == voiced { 0. } else { 12. };
            for k in 0..B {
                d += (x[k] - e.bands[k]).powi(2) * if k < 12 { 1. } else { 0.25 };
            }
            d
        });
        array::from_fn(|k| 0.28 * x[k] + 0.18 * nearest.iter().map(|e| e.bands[k]).sum::<f32>())
    }

    fn map_code(&self, source: Code, voiced: bool) -> Code {
        let nearest = self.neighbors(|e| {
            let penalty = if e.voiced == voiced { 0. } else { 2. };
            penalty
                + source
                    .iter()
                    .zip(&e.code)
                    .map(|(x, y)| (x - y).powi(2))
                    .sum::<f32>()
        });
        // Interpolate in bottleneck space before the nonlinear decoder.
        array::from_fn(|k| 0.2 * source[k] + 0.2 * nearest.iter().map(|e| e.code[k]).sum::<f32>())
    }
}

pub struct Converter {
    profile: Profile,
    fft: Spectral,
    history: [f32; N],
    excitation: [f32; N],
    previous: [C; N],
    last_code: Option<Code>,
    phones: phones::History,
    voiced_frames: u32,
    phase: f32,
    baseline: f32,
    frequency: f32,
    seed: u32,
    level: f32,
}
impl Converter {
    pub fn new(profile: Profile) -> Self {
        Self {
            frequency: profile.median_hz,
            profile,
            fft: Spectral::new(),
            history: [0.; N],
            excitation: [0.; N],
            previous: [C::default(); N],
            last_code: None,
            phones: phones::History::default(),
            voiced_frames: 0,
            phase: 0.,
            baseline: 0.,
            seed: 1234567,
            level: 0.,
        }
    }

    pub fn process(&mut self, input: &[f32; HOP]) -> [f32; HOP] {
        self.history.copy_within(HOP.., 0);
        self.history[N - HOP..].copy_from_slice(input);
        let phonetic = self.profile.backend == Backend::Phonetic;
        // Match the energy estimate to the trailing spectrum. Rapid block RMS
        // fluctuations otherwise modulate the new pitch with the old one.
        let level = if phonetic && rms(input) >= FLOOR {
            rms(&self.history[N - HOP * 4..])
        } else {
            rms(input)
        };
        let level = if level < FLOOR { 0. } else { level };
        let (hz, v) = pitch(&self.history);
        if v > 0.3 {
            if self.baseline == 0. {
                self.baseline = hz;
            }
            let rate = if phonetic {
                self.voiced_frames = self.voiced_frames.saturating_add(1);
                1. / self.voiced_frames.clamp(1, 200) as f32
            } else {
                0.005
            };
            self.baseline += rate * (hz - self.baseline);
            let desired = self.profile.median_hz * (hz / self.baseline).clamp(0.65, 1.6);
            self.frequency += 0.35 * (desired - self.frequency);
        }

        let (filter, v) = match self.profile.backend {
            Backend::Phonetic => {
                let bands = self.fft.envelope(&self.history);
                let periodicity = (v * 1.5).min(0.985);
                let shape = self.profile.voice.map(&mut self.phones, bands, periodicity);
                (self.fft.filter(shape), periodicity)
            }
            Backend::Dsp => {
                let bands = self.fft.envelope(&self.history);
                (self.fft.filter(self.profile.predict(bands, v > 0.3)), v)
            }
            Backend::Neural => {
                let bands = self.fft.envelope(&self.history);
                let mut code = self.profile.map_code(neural::encode(bands), v > 0.3);
                // Causal smoothing reduces jumps when nearest exemplars change.
                if let Some(previous) = self.last_code {
                    code = array::from_fn(|i| 0.75 * code[i] + 0.25 * previous[i]);
                }
                self.last_code = if level > 0. { Some(code) } else { None };
                let decoded = neural::decode(code);
                let envelope: [f32; 64] = array::from_fn(|i| decoded[i].clamp(-9., 0.));
                let noise = (decoded[64] * 0.1).clamp(0., 1.);
                (self.fft.filter(envelope), v * (1. - noise * noise))
            }
        };
        self.excitation.copy_within(HOP.., 0);
        let step = self.frequency / RATE as f32;
        for s in &mut self.excitation[N - HOP..] {
            self.phase += step;
            let pulse = if self.phase >= 1. {
                self.phase -= 1.;
                1.
            } else {
                0.
            };
            self.seed ^= self.seed << 13;
            self.seed ^= self.seed >> 17;
            self.seed ^= self.seed << 5;
            let noise = self.seed as i32 as f32 * (3f32.sqrt() / 2147483648.);
            *s = v.sqrt() * (pulse - step) / step.sqrt() + (1. - v).sqrt() * noise;
        }
        // Overlap-save, crossfading consecutive filters on identical excitation.
        let mut bins = self.excitation.map(C::from);
        self.fft
            .fft
            .process_with_scratch(&mut bins, &mut self.fft.scratch);
        let mut old = bins;
        for i in 0..N {
            old[i] *= self.previous[i];
            bins[i] *= filter[i];
        }
        for b in [&mut old, &mut bins] {
            self.fft.ifft.process_with_scratch(b, &mut self.fft.scratch);
        }
        let out = array::from_fn(|i| {
            let a = (i + 1) as f32 / HOP as f32;
            let k = N - HOP + i;
            let y = old[k].re * (1. - a) + bins[k].re * a;
            (y * (self.level * (1. - a) + level * a)).tanh()
        });
        self.level = level;
        self.previous = filter;
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn tone(f: f32) -> Vec<f32> {
        (0..8000)
            .map(|i| 0.2 * (i as f32 * std::f32::consts::TAU * f / RATE as f32).sin())
            .collect()
    }
    #[test]
    fn rejects_silent_reference() {
        assert!(Profile::learn(&[0.; 16000]).is_err());
    }
    #[test]
    fn target_controls_pitch_and_silence_settles() {
        let profile = Profile::learn(&tone(200.)).unwrap();
        assert!((profile.median_hz - 200.).abs() < 2.);
        let mut engine = Converter::new(profile);
        let mut y = Vec::new();
        for chunk in tone(125.).as_chunks::<HOP>().0 {
            y.extend(engine.process(chunk));
        }
        assert!(y.iter().all(|s| s.is_finite() && s.abs() <= 1.));
        assert!(rms(&y) > 0.01);
        let (hz, _) = pitch(y[6000..6000 + N].try_into().unwrap());
        assert!((hz - 200.).abs() < 5., "observed {hz}");
        engine.process(&[0.; HOP]);
        assert_eq!(engine.process(&[0.; HOP]), [0.; HOP]);
    }
}
