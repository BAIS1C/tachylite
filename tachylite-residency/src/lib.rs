#![forbid(unsafe_code)]

//! Deterministic placement proposals. The host supplies facts and applies approved transfers.

mod contract;
mod footprint;
mod planner;
mod trace;

pub use contract::*;
pub use footprint::FootprintError;
pub use planner::ResidencyPlanner;
pub use trace::*;

#[cfg(test)]
mod tests;
