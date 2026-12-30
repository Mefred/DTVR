//! Causal polyphase resampling. Coefficients and history are allocated once.
use std::f32::consts::PI;
const PHASES: usize = 256;

pub struct Resampler {
    input: u32,
    output: u32,
    phase: u32,
    history: Vec<f32>,
    cursor: usize,
    kernels: Vec<Vec<f32>>,
}
impl Resampler {
    pub fn new(input: u32, output: u32) -> Self {
        assert!(input > 0 && output > 0);
        let cutoff = 0.9 * (output as f32 / input as f32).min(1.);
        let radius = (10. / cutoff).ceil() as usize;
        let taps = radius * 2 + 1;
        let kernels = (0..PHASES)
            .map(|phase| {
                let mut kernel: Vec<_> = (0..taps)
                    .map(|i| {
                        let d = PI * (i as f32 - radius as f32 + phase as f32 / PHASES as f32);
                        if d.abs() < 1e-6 {
                            cutoff
                        } else {
                            (d * cutoff).sin() / d * 0.5 * (1. + (d / radius as f32).cos())
                        }
                    })
                    .collect();
                let sum = kernel.iter().sum::<f32>();
                for c in &mut kernel {
                    *c /= sum;
                }
                kernel
            })
            .collect();
        Self {
            input,
            output,
            phase: 0,
            history: vec![0.; taps * 2],
            cursor: 0,
            kernels,
        }
    }

    pub fn push(&mut self, x: f32, mut emit: impl FnMut(f32)) {
        if self.input == self.output {
            emit(x);
            return;
        }
        let n = self.history.len() / 2;
        self.history[self.cursor] = x;
        self.history[self.cursor + n] = x;
        self.cursor = (self.cursor + 1) % n;
        self.phase += self.output;
        while self.phase >= self.input {
            self.phase -= self.input;
            let p = (self.phase as usize * PHASES) / self.output as usize;
            let y = self.history[self.cursor..self.cursor + n]
                .iter()
                .zip(&self.kernels[p])
                .map(|(x, c)| x * c)
                .sum();
            emit(y);
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn convert(rate: u32, out: u32, hz: f32) -> Vec<f32> {
        let mut converter = Resampler::new(rate, out);
        let mut y = Vec::new();
        for i in 0..rate / 10 {
            converter.push((2. * PI * hz * i as f32 / rate as f32).sin(), |s| y.push(s));
        }
        y
    }
    #[test]
    fn fractional_rates_keep_sample_count() {
        for (input, out) in [
            (44100, 16000),
            (16000, 44100),
            (48000, 16000),
            (16000, 48000),
        ] {
            let y = convert(input, out, 440.);
            assert_eq!(y.len(), out as usize / 10);
            let power = y.iter().map(|x| x * x).sum::<f32>() / y.len() as f32;
            assert!((power - 0.5).abs() < 0.02);
        }
    }
    #[test]
    fn suppresses_aliases() {
        let y = convert(48000, 16000, 12000.);
        assert!(y[64..].iter().all(|s| s.abs() < 0.01));
    }
}
