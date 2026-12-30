use anyhow::{Context, Result, bail, ensure};
use cpal::{
    traits::{DeviceTrait, HostTrait, StreamTrait},
    *,
};
use dtvr::resample::Resampler;
use dtvr::{Converter, HOP, Profile, RATE};
use rtrb::{Consumer, Producer, RingBuffer};
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed},
    },
    time::Instant,
};

#[derive(Default)]
pub struct Stats {
    pub errors: AtomicBool,
    pub gaps: AtomicUsize,
    pub micros: AtomicUsize,
    pub peak: AtomicUsize,
}
pub struct Live {
    _input: Stream,
    _output: Stream,
    pub stats: Arc<Stats>,
}

fn config(c: &SupportedStreamConfig) -> Result<StreamConfig> {
    let mut cfg = c.config();
    let rate = cfg.sample_rate.0;
    ensure!(
        (RATE..=192000).contains(&rate),
        "Unsupported device sample rate: {rate}"
    );
    if let SupportedBufferSize::Range { min, max } = c.buffer_size() {
        cfg.buffer_size = BufferSize::Fixed((rate / 400).clamp(*min, *max));
    }
    Ok(cfg)
}

impl Live {
    pub fn start(profile: Profile) -> Result<Self> {
        let host = default_host();
        let mic = host
            .default_input_device()
            .context("No default microphone")?;
        let speakers = host
            .default_output_device()
            .context("No default playback device")?;
        let ic = mic.default_input_config()?;
        let oc = speakers.default_output_config()?;
        let input = config(&ic)?;
        let output = config(&oc)?;
        let stats = Arc::new(Stats::default());
        let rate = output.sample_rate.0;
        let (tx, rx) = RingBuffer::new((rate / 40) as usize);
        let engine = Bridge::new(profile, input.sample_rate.0, rate, tx, stats.clone());
        let capture = match ic.sample_format() {
            SampleFormat::F32 => capture::<f32>,
            SampleFormat::I16 => capture::<i16>,
            SampleFormat::U16 => capture::<u16>,
            _ => bail!("Unsupported microphone format"),
        };
        let play = match oc.sample_format() {
            SampleFormat::F32 => play::<f32>,
            SampleFormat::I16 => play::<i16>,
            SampleFormat::U16 => play::<u16>,
            _ => bail!("Unsupported playback format"),
        };
        let input = capture(&mic, &input, engine)?;
        let output = play(&speakers, &output, rx, stats.clone())?;
        input.play()?;
        output.play()?;
        Ok(Self {
            _input: input,
            _output: output,
            stats,
        })
    }
}

struct Bridge {
    converter: Converter,
    tx: Producer<f32>,
    stats: Arc<Stats>,
    input: Resampler,
    output: Resampler,
    block: [f32; HOP],
    used: usize,
}
impl Bridge {
    fn new(
        profile: Profile,
        input_rate: u32,
        output_rate: u32,
        tx: Producer<f32>,
        stats: Arc<Stats>,
    ) -> Self {
        Self {
            converter: Converter::new(profile),
            tx,
            stats,
            input: Resampler::new(input_rate, RATE),
            output: Resampler::new(RATE, output_rate),
            block: [0.; HOP],
            used: 0,
        }
    }
    fn sample(&mut self, x: f32) {
        // Device inputs are at least RATE, hence at most one output here.
        self.input.push(x, |sample| {
            self.block[self.used] = sample;
            self.used += 1;
        });
        if self.used < HOP {
            return;
        }
        self.used = 0;
        let start = Instant::now();
        let y = self.converter.process(&self.block);
        self.stats
            .micros
            .store(start.elapsed().as_micros() as usize, Relaxed);
        let peak = self.block.iter().map(|x| x.abs()).fold(0., f32::max);
        self.stats.peak.fetch_max((peak * 100.) as usize, Relaxed);
        let mut overflow = false;
        for next in y {
            self.output.push(next, |sample| {
                overflow |= self.tx.push(sample.clamp(-1., 1.)).is_err()
            });
        }
        if overflow {
            self.stats.gaps.fetch_add(1, Relaxed);
        }
    }
}
fn capture<T: SizedSample>(dev: &Device, cfg: &StreamConfig, mut engine: Bridge) -> Result<Stream>
where
    f32: FromSample<T>,
{
    let channels = cfg.channels as usize;
    let stats = engine.stats.clone();
    Ok(dev.build_input_stream(
        cfg,
        move |data: &[T], _| {
            for frame in data.chunks_exact(channels) {
                engine.sample(
                    frame.iter().map(|s| s.to_sample::<f32>()).sum::<f32>() / channels as f32,
                );
            }
        },
        move |_| stats.errors.store(true, Relaxed),
        None,
    )?)
}
fn play<T: SizedSample + FromSample<f32>>(
    dev: &Device,
    cfg: &StreamConfig,
    mut rx: Consumer<f32>,
    stats: Arc<Stats>,
) -> Result<Stream> {
    let channels = cfg.channels as usize;
    let failure = stats.clone();
    let mut primed = false;
    let threshold = (cfg.sample_rate.0 / 200) as usize;
    Ok(dev.build_output_stream(
        cfg,
        move |data: &mut [T], _| {
            if !primed && rx.slots() >= threshold {
                primed = true;
            }
            for frame in data.chunks_exact_mut(channels) {
                let s = if primed {
                    rx.pop().unwrap_or_else(|_| {
                        stats.gaps.fetch_add(1, Relaxed);
                        primed = false;
                        0.
                    })
                } else {
                    0.
                };
                frame.fill(T::from_sample(s));
            }
        },
        move |_| failure.errors.store(true, Relaxed),
        None,
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bridge_handles_independent_rates_and_full_queue() {
        let tone: Vec<_> = (0..8000)
            .map(|i| 0.2 * (i as f32 * std::f32::consts::TAU / 80.).sin())
            .collect();
        let profile = Profile::learn(&tone).unwrap();
        let stats = Arc::new(Stats::default());
        let (tx, mut rx) = RingBuffer::new(480);
        let mut bridge = Bridge::new(profile, 44100, 48000, tx, stats.clone());
        let mut energy = 0.;
        for _ in 0..10 {
            for i in 0..441 {
                bridge.sample(0.2 * (i as f32 * std::f32::consts::TAU / 147.).sin());
            }
            assert_eq!(rx.slots(), 480);
            while let Ok(s) = rx.pop() {
                energy += s * s;
            }
        }
        assert!(energy > 1.);
        assert_eq!(stats.gaps.load(Relaxed), 0);
        for _ in 0..882 {
            bridge.sample(0.);
        }
        assert_eq!(stats.gaps.load(Relaxed), 2);
    }
}
