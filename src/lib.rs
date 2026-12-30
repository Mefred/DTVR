pub const RATE: u32 = 16000;
mod engine;
pub mod wav;
pub use engine::{Converter, HOP, Profile};
pub mod resample;
