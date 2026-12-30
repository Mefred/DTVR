use anyhow::{Context, Result, bail};
use dtvr::{Backend, Converter, HOP, Profile, wav};
use std::{
    env,
    path::{Path, PathBuf},
    time::Instant,
};
#[cfg(feature = "desktop")]
mod desktop;

fn main() -> Result<()> {
    let mut args: Vec<PathBuf> = env::args_os().skip(1).map(PathBuf::from).collect();
    let backend = match args.first().and_then(|p| p.to_str()) {
        Some("--phonetic") => {
            args.remove(0);
            Backend::Phonetic
        }
        Some("--dsp") => {
            args.remove(0);
            Backend::Dsp
        }
        Some("--neural") => {
            args.remove(0);
            Backend::Neural
        }
        _ => Backend::default(),
    };
    match args.as_slice() {
        [target, source, out] => convert(target, source, out, backend),
        #[cfg(feature = "desktop")]
        [] | [_] => desktop::run(args.first().cloned(), backend),
        _ => bail!(
            "Usage: dtvr [--neural|--dsp|--phonetic] [target.wav]  or  dtvr [--neural|--dsp|--phonetic] target.wav source.wav output.wav"
        ),
    }
}
fn load(path: &Path) -> Result<Profile> {
    Profile::learn(&wav::read(path).context("Reading target WAV")?)
}
fn convert(target: &Path, source: &Path, out: &Path, backend: Backend) -> Result<()> {
    let profile = load(target)?.with_backend(backend);
    let input = wav::read(source).context("Reading source WAV")?;
    let mut converter = Converter::new(profile.clone());
    let mut output = Vec::with_capacity(input.len());
    let mut times = Vec::new();
    for chunk in input.chunks(HOP) {
        let mut block = [0.; HOP];
        block[..chunk.len()].copy_from_slice(chunk);
        let start = Instant::now();
        let y = converter.process(&block);
        times.push(start.elapsed().as_secs_f64() * 1000.);
        output.extend_from_slice(&y[..chunk.len()]);
    }
    wav::write(out, &output).context("Creating output WAV (choose a new file)")?;
    times.sort_by(f64::total_cmp);
    println!(
        "{backend:?} | Target median {:.1} Hz | {} blocks | processing p50 {:.3} ms, p95 {:.3} ms, max {:.3} ms per 5 ms",
        profile.median_hz,
        times.len(),
        times[times.len() / 2],
        times[times.len() * 95 / 100],
        times.last().unwrap()
    );
    Ok(())
}
