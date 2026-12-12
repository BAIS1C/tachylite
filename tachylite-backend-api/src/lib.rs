#![forbid(unsafe_code)]

//! The safe engine boundary. No CUDA/FFI in W1A.

mod admission;
mod contracts;
mod mock;

pub use admission::*;
pub use contracts::*;
pub use mock::*;

/// Raw greedy generation measurements, excluding model loading and text decoding.
#[derive(Debug)]
pub struct TokenTurn {
    pub tokens: Vec<i32>,
    pub prefill: std::time::Duration,
    pub first_token: std::time::Duration,
    pub decode: std::time::Duration,
}
