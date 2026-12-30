//! Causal phonetic posteriors and a fixed-size, per-reference spectral model.
use std::array;

pub type Spectrum = [f32; 64];
type Posterior = [f32; 32];
const COUNT: usize = 129 * 64 + 65 * 48 + 49 * 32;
static WEIGHTS: [f32; COUNT] = crate::neural::unpack(include_bytes!("../models/phones.bin"));

fn classify(current: Spectrum, past: Spectrum) -> Posterior {
    let mut x = [0.; 128];
    x[..64].copy_from_slice(&current);
    x[64..].copy_from_slice(&past);
    let first: [f32; 64] = crate::neural::layer(x.map(|v| (v + 4.) / 3.), &WEIGHTS);
    let second: [f32; 48] = crate::neural::layer(first.map(f32::tanh), &WEIGHTS[129 * 64..]);
    let logits: Posterior =
        crate::neural::layer(second.map(f32::tanh), &WEIGHTS[129 * 64 + 65 * 48..]);
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exp = logits.map(|v| (v - max).exp());
    let sum: f32 = exp.iter().sum();
    exp.map(|v| v / sum)
}

#[derive(Default)]
pub struct History {
    frames: [Option<Spectrum>; 4],
    next: usize,
}

impl History {
    fn push(&mut self, current: Spectrum) -> Posterior {
        let past = self.frames[self.next].replace(current).unwrap_or(current);
        self.next = (self.next + 1) % self.frames.len();
        classify(current, past)
    }
}

pub struct Voice {
    patterns: [Spectrum; 32],
    support: Posterior,
}

impl Voice {
    pub fn learn(frames: impl Iterator<Item = (Spectrum, bool)>) -> Self {
        let mut history = History::default();
        let mut patterns = [[0.; 64]; 32];
        let mut support = [0.; 32];
        for (bands, active) in frames {
            let features = history.push(bands);
            if !active {
                continue;
            }
            for (k, prob) in features.into_iter().enumerate() {
                let weight = prob * prob;
                support[k] += weight;
                for (sum, value) in patterns[k].iter_mut().zip(bands) {
                    *sum += weight * value;
                }
            }
        }
        for (row, mass) in patterns.iter_mut().zip(support) {
            for b in row {
                *b /= mass.max(1e-6);
            }
        }
        // A poorly represented phone should have less influence, even if it
        // is the most likely class for an incoming frame.
        Self {
            patterns,
            support: support.map(|m| m / (m + 0.5)),
        }
    }

    pub fn map(&self, history: &mut History, bands: Spectrum, voicing: f32) -> Spectrum {
        let p = history.push(bands);
        let mut result = bands;
        // Keep transient and fricative detail. There is no waveform bypass.
        let strength = 0.24 + 0.22 * voicing;
        for (k, prob) in p.into_iter().enumerate() {
            let w = strength * prob * self.support[k];
            for i in 0..64 {
                result[i] += w * (self.patterns[k][i] - bands[i]);
            }
        }
        // Smooth adjacent bins to reduce excitation at the original harmonics.
        array::from_fn(|i| {
            let avg = (result[i.saturating_sub(1)] + result[(i + 1).min(63)]) * 0.5;
            result[i] + 0.42 * voicing * (avg - result[i])
        })
    }
}

#[test]
fn posterior_matches_numpy() {
    let data = include_str!("../models/phones-reference.txt");
    assert!(data.lines().count() > 5);
    for line in data.lines() {
        let v: Vec<f32> = line
            .split_whitespace()
            .map(|v| v.parse().unwrap())
            .collect();
        assert_eq!(v.len(), 160);
        let p = classify(v[..64].try_into().unwrap(), v[64..128].try_into().unwrap());
        assert!((p.iter().sum::<f32>() - 1.).abs() < 1e-5);
        for (a, b) in p.iter().zip(&v[128..]) {
            assert!((a - b).abs() < 2e-5);
        }
    }
}
