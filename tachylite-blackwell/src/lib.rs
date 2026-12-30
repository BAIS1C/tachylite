//! Device verification for the native Blackwell backend.

pub mod v2;

#[cfg(feature = "cuda")]
mod cuda;

#[cfg(feature = "cuda")]
pub use cuda::{ProbeError, verify_device};

#[cfg(feature = "qwen4-native")]
pub mod qwen4;

#[cfg(feature = "native-v2")]
pub mod native_v2;

#[cfg(all(test, not(feature = "native-v2")))]
#[allow(dead_code, unused_imports)]
#[path = "native_v2.rs"]
mod native_v2_fixture;
