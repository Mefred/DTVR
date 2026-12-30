use crate::RATE;
use anyhow::{Result, ensure};
use std::{f64::consts::PI, path::Path};

pub fn read(path: &Path) -> Result<Vec<f32>> {
    let mut reader = hound::WavReader::open(path)?;
    let spec = reader.spec();
    ensure!(
        (8000..=192000).contains(&spec.sample_rate) && spec.channels > 0,
        "Unsupported WAV format"
    );
    let channels = spec.channels as usize;
    let mut mono = Vec::new();
    let mut sum = 0.;
    let scale = 2f32.powi(spec.bits_per_sample as i32 - 1);
    let samples: Box<dyn Iterator<Item = hound::Result<f32>> + '_> = match spec.sample_format {
        hound::SampleFormat::Float => Box::new(reader.samples::<f32>()),
        hound::SampleFormat::Int => {
            Box::new(reader.samples::<i32>().map(|s| s.map(|x| x as f32 / scale)))
        }
    };
    for (i, s) in samples.enumerate() {
        sum += s?;
        if (i + 1) % channels == 0 {
            mono.push(sum / channels as f32);
            sum = 0.;
        }
    }
    ensure!(
        !mono.is_empty() && mono.iter().all(|x| x.is_finite() && x.abs() <= 8.),
        "Empty or invalid audio"
    );
    let samples = resample(mono, spec.sample_rate);
    ensure!(!samples.is_empty(), "Recording too short");
    Ok(samples)
}

// Windowed sinc with a narrower passband for downsampling. File I/O only.
fn resample(input: Vec<f32>, rate: u32) -> Vec<f32> {
    if rate == RATE {
        return input;
    }
    let step = rate as f64 / RATE as f64;
    let cutoff = 0.94 / step.max(1.);
    let radius = (12. / cutoff).ceil() as i64;
    (0..(input.len() as f64 / step).round() as usize)
        .map(|i| {
            let pos = i as f64 * step;
            let center = pos as i64;
            let (mut sum, mut norm) = (0., 0.);
            for j in (center - radius + 1).max(0)..=(center + radius).min(input.len() as i64 - 1) {
                let d = PI * (pos - j as f64);
                let w = if d.abs() < 1e-9 {
                    cutoff
                } else {
                    (d * cutoff).sin() / d
                } * (1. + (d / radius as f64).cos());
                sum += input[j as usize] as f64 * w;
                norm += w;
            }
            (sum / norm) as f32
        })
        .collect()
}

pub fn write(path: &Path, samples: &[f32]) -> Result<()> {
    let file = std::fs::File::create_new(path)?;
    let mut writer = hound::WavWriter::new(
        std::io::BufWriter::new(file),
        hound::WavSpec {
            channels: 1,
            sample_rate: RATE,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        },
    )?;
    for &s in samples {
        writer.write_sample((s.clamp(-1., 1.) * 32767.).round() as i16)?;
    }
    writer.finalize()?;
    Ok(())
}

#[test]
fn resampling_preserves_dc_and_duration() {
    let y = resample(vec![0.25; 4800], 48000);
    assert_eq!(y.len(), 1600);
    assert!(y.iter().all(|x| (*x - 0.25).abs() < 1e-5));
}
