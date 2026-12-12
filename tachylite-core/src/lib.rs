#![forbid(unsafe_code)]

//! Model and request contracts, without container readers or runtime dependencies.

mod architecture;
mod kv;
mod options;

pub use architecture::*;
pub use kv::*;
pub use options::*;
