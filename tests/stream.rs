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
