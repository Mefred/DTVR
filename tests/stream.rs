use dtvr::{Backend, Converter, HOP, Profile, RATE};

fn speech_like(harmonic: f32) -> Vec<f32> {
    (0..8000)
        .map(|i| {
            let phase = i as f32 * std::f32::consts::TAU * 160. / RATE as f32;
            0.18 * phase.sin() + 0.13 * (harmonic * phase).sin()
        })
        .collect()
}

fn render(profile: Profile, input: &[f32]) -> Vec<f32> {
    let mut engine = Converter::new(profile);
    input
        .as_chunks::<HOP>()
        .0
        .iter()
        .flat_map(|block| engine.process(block))
        .collect()
}

#[test]
fn changing_future_blocks_preserves_the_prefix() {
    let p = Profile::learn(&speech_like(3.)).unwrap();
    let mut x = speech_like(7.);
    let a = render(p.clone(), &x);
    x[4000..].fill(0.);
    let b = render(p, &x);
    assert_eq!(a[..4000], b[..4000]);
    assert_ne!(a[4000..], b[4000..]);
    assert!(b[4000 + HOP..].iter().all(|&s| s == 0.));
}

#[test]
fn target_timbre_changes_output_at_fixed_pitch() {
    let mut a = Profile::learn(&speech_like(3.)).unwrap();
    let mut b = Profile::learn(&speech_like(8.)).unwrap();
    a.median_hz = 160.;
    b.median_hz = 160.;
    let input = speech_like(5.);
    let neural = render(a.clone(), &input);
    let other = render(b, &input);
    let dsp = render(a.with_backend(Backend::Dsp), &input);
    for output in [&neural, &other, &dsp] {
        assert_eq!(output.len(), input.len());
        assert!(output.iter().all(|s| s.is_finite() && s.abs() <= 1.));
        assert!(output.iter().any(|s| s.abs() > 0.02));
    }
    for compare in [&other, &dsp] {
        let difference = neural
            .iter()
            .zip(compare)
            .map(|(x, y)| (x - y).abs())
            .sum::<f32>()
            / input.len() as f32;
        assert!(difference > 0.005, "mean signal difference {difference}");
    }
}

#[test]
fn phonetic_tracks_short_references_and_remains_causal() {
    let mut input = speech_like(5.);
    let profile = Profile::learn(&speech_like(3.)[..6400])
        .unwrap()
        .with_backend(Backend::Phonetic);
    let first = render(profile.clone(), &input);
    let other = render(
        Profile::learn(&speech_like(8.)[..6400])
            .unwrap()
            .with_backend(Backend::Phonetic),
        &input,
    );
    let change = first
        .iter()
        .zip(other)
        .map(|(x, y)| (x - y).abs())
        .sum::<f32>()
        / input.len() as f32;
    assert!(change > 0.001, "reference change {change}");
    input[4000..].fill(0.);
    let second = render(profile, &input);
    assert_eq!(first[..4000], second[..4000]);
    assert!(second[4000 + HOP..].iter().all(|s| *s == 0.));
}

#[test]
fn phonetic_handles_noise_fricatives_and_extreme_pitches() {
    let mut state = 23_u32;
    let mut phase = 0.;
    let input: Vec<_> = (0..16000)
        .map(|i| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let noise = state as i32 as f32 / i32::MAX as f32;
            let f = 80. + (i as f32 / 16000.) * 290.;
            phase += std::f32::consts::TAU * f / RATE as f32;
            match i {
                4800..6400 => 0.12 * noise,
                9600..11200 => 0.,
                _ => 0.2 * phase.sin() + 0.01 * noise,
            }
        })
        .collect();
    let out = render(
        Profile::learn(&speech_like(4.))
            .unwrap()
            .with_backend(Backend::Phonetic),
        &input,
    );
    assert!(out.iter().all(|v| v.is_finite() && v.abs() <= 1.));
    assert!(out[9600 + HOP..11200].iter().all(|s| *s == 0.));
    for region in [&out[..3200], &out[5100..6300], &out[13000..]] {
        assert!(region.iter().map(|x| x * x).sum::<f32>() / region.len() as f32 > 0.0001);
    }
}
