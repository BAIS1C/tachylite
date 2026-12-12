//! Device verification for the native Blackwell backend.

#[cfg(feature = "cuda")]
mod cuda;

#[cfg(feature = "cuda")]
pub use cuda::{ProbeError, verify_device};

#[cfg(feature = "qwen4-native")]
pub mod qwen4;
