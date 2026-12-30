//! Fixed-shape CPU inference. The compiler unpacks the embedded model once.
use std::array;

pub type Code = [f32; 16];
const COUNT: usize = 48 * 33 + 16 * 49 + 48 * 17 + 65 * 49;
static MODEL: [f32; COUNT] = {
    let bytes: &[u8; COUNT * 4] = include_bytes!("../models/v1.bin");
    let mut weights = [0.; COUNT];
    let mut i = 0;
    while i < COUNT {
        let k = i * 4;
        weights[i] = f32::from_le_bytes([bytes[k], bytes[k + 1], bytes[k + 2], bytes[k + 3]]);
        i += 1;
    }
    weights
};

fn dense<const I: usize, const O: usize>(x: [f32; I], offset: usize) -> [f32; O] {
    let params = &MODEL[offset..];
    array::from_fn(|row| {
        let w = &params[row * I..(row + 1) * I];
        params[I * O + row] + w.iter().zip(&x).map(|(a, b)| a * b).sum::<f32>()
    })
}

pub fn encode(bands: [f32; 32]) -> Code {
    let hidden: [f32; 48] = dense(bands.map(|x| (x + 4.) / 3.), 0);
    dense(hidden.map(f32::tanh), 48 * 33).map(f32::tanh)
}

pub fn decode(code: Code) -> [f32; 65] {
    const START: usize = 48 * 33 + 16 * 49;
    let hidden: [f32; 48] = dense(code, START);
    dense(hidden.map(f32::tanh), START + 48 * 17).map(|x| x * 3. - 4.)
}

#[test]
fn matches_numpy_on_held_out_speech() {
    let reference = include_str!("../models/v1-reference.txt");
    assert!(reference.lines().count() >= 10);
    for row in reference.lines() {
        let values: Vec<f32> = row.split_whitespace().map(|s| s.parse().unwrap()).collect();
        assert_eq!(values.len(), 113);
        let code = encode(values[..32].try_into().unwrap());
        for (a, b) in code.into_iter().chain(decode(code)).zip(&values[32..]) {
            assert!((a - b).abs() < 2e-5, "Rust {a}, NumPy {b}");
        }
    }
}
