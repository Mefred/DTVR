mod neural;
mod phones;
pub const RATE: u32 = 16000;
mod engine;
pub mod wav;
pub use engine::{Backend, Converter, HOP, Profile};
pub mod resample;
