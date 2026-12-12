use tachylite_core::{
    DraftMode, ExperimentFlags, ExperimentQuarantined, KvGeometry, KvPrecision, TurnTimings,
};
use tachylite_residency::ExpertMove;
use thiserror::Error;

use crate::{DeviceCapabilities, FallbackReason};

pub trait ComputeBackend {
    fn probe_device(&self) -> Result<DeviceCapabilities, BackendError>;
    fn allocate_kv(&mut self, spec: KvAllocationSpec) -> Result<KvAllocationHandle, BackendError>;
    fn prefill_chunk(&mut self, req: PrefillRequest) -> Result<PrefillOutcome, BackendError>;
    fn decode_step(&mut self, req: DecodeStepRequest) -> Result<DecodeStepOutcome, BackendError>;
    fn swap_expert(&mut self, req: ExpertSwapRequest) -> Result<(), BackendError>;
    fn sample_with_draft(
        &mut self,
        req: DraftSampleRequest,
    ) -> Result<DraftSampleOutcome, BackendError>;
    fn residency_snapshot(&self) -> ResidencyStats;
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum BackendError {
    #[error("unsupported compute capability: {reason:?}")]
    UnsupportedComputeCapability { reason: FallbackReason },
    #[error("out of VRAM: requested {requested_bytes} bytes, available {available_bytes} bytes")]
    OutOfVram {
        requested_bytes: u64,
        available_bytes: u64,
    },
    #[error("expert swap failed: {detail}")]
    ExpertSwapFailed { detail: String },
    #[error("invalid draft state")]
    InvalidDraftState,
    #[error(transparent)]
    ExperimentQuarantined(#[from] ExperimentQuarantined),
    #[error("cancelled")]
    Cancelled,
    #[error("mock script mismatch: expected {expected}, received {received}")]
    ScriptMismatch {
        expected: &'static str,
        received: &'static str,
    },
    #[error("mock KV handle is not allocated")]
    InvalidKvHandle,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvAllocationSpec {
    pub geometry: KvGeometry,
    pub context_tokens: u32,
    pub precision: KvPrecision,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct KvAllocationHandle(pub u64);

/// Caller-owned snapshot at a dispatch boundary. Live kernel cancellation is W1B.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ParityControls {
    pub cancelled: bool,
    pub experiments: ExperimentFlags,
}

impl ParityControls {
    pub fn validate(self) -> Result<(), BackendError> {
        if self.cancelled {
            return Err(BackendError::Cancelled);
        }
        Ok(self.experiments.validate_parity_baseline()?)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefillRequest {
    pub kv: KvAllocationHandle,
    pub tokens: Vec<u32>,
    pub start_position: u32,
    pub controls: ParityControls,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PrefillOutcome {
    pub processed_tokens: u32,
    pub timings: TurnTimings,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeStepRequest {
    pub kv: KvAllocationHandle,
    pub token: u32,
    pub position: u32,
    pub controls: ParityControls,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DecodeStepOutcome {
    pub token: u32,
    pub visible: bool,
    pub timings: TurnTimings,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertSwapRequest {
    pub transfer: ExpertMove,
    pub controls: ParityControls,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DraftSampleRequest {
    pub kv: KvAllocationHandle,
    pub mode: DraftMode,
    pub candidates: Vec<u32>,
    pub controls: ParityControls,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DraftSampleOutcome {
    pub accepted_tokens: Vec<u32>,
    pub timings: TurnTimings,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ResidencyStats {
    pub dedicated_vram_bytes: u64,
    pub pinned_host_ram_bytes: u64,
    pub shared_gpu_spill_bytes: u64,
    pub resident_vram_experts: u32,
}
