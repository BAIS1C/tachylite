use std::collections::{BTreeSet, VecDeque};

use tachylite_core::DraftMode;

use crate::*;

#[derive(Debug, Clone, PartialEq)]
pub enum MockStep {
    Allocate {
        spec: KvAllocationSpec,
        result: Result<(KvAllocationHandle, ResidencyStats), BackendError>,
    },
    Prefill {
        request: PrefillRequest,
        result: Result<PrefillOutcome, BackendError>,
    },
    Decode {
        request: DecodeStepRequest,
        result: Result<DecodeStepOutcome, BackendError>,
    },
    Swap {
        request: ExpertSwapRequest,
        result: Result<ResidencyStats, BackendError>,
    },
    Draft {
        request: DraftSampleRequest,
        result: Result<DraftSampleOutcome, BackendError>,
    },
}

impl MockStep {
    fn name(&self) -> &'static str {
        match self {
            Self::Allocate { .. } => "allocate_kv",
            Self::Prefill { .. } => "prefill_chunk",
            Self::Decode { .. } => "decode_step",
            Self::Swap { .. } => "swap_expert",
            Self::Draft { .. } => "sample_with_draft",
        }
    }
}

/// Strict FIFO fixture. Mismatched or pre-dispatch refused calls do not consume
/// a step. Only successful allocation/swap steps update reported residency.
pub struct MockParityBackend {
    device: DeviceCapabilities,
    script: VecDeque<MockStep>,
    allocations: BTreeSet<KvAllocationHandle>,
    stats: ResidencyStats,
}

impl MockParityBackend {
    pub fn new(device: DeviceCapabilities, script: impl IntoIterator<Item = MockStep>) -> Self {
        Self {
            device,
            script: script.into_iter().collect(),
            allocations: BTreeSet::new(),
            stats: ResidencyStats::default(),
        }
    }

    pub fn remaining_steps(&self) -> usize {
        self.script.len()
    }

    fn dispatch<T>(
        &mut self,
        received: &'static str,
        extract: impl FnOnce(&MockStep) -> Option<Result<T, BackendError>>,
    ) -> Result<T, BackendError> {
        let Some(step) = self.script.front() else {
            return Err(BackendError::ScriptMismatch {
                expected: "end of script",
                received,
            });
        };
        let Some(result) = extract(step) else {
            let expected = if received == step.name() {
                "matching request payload"
            } else {
                step.name()
            };
            return Err(BackendError::ScriptMismatch { expected, received });
        };
        self.script.pop_front();
        result
    }

    fn require_handle(&self, handle: KvAllocationHandle) -> Result<(), BackendError> {
        if self.allocations.contains(&handle) {
            Ok(())
        } else {
            Err(BackendError::InvalidKvHandle)
        }
    }
}

impl ComputeBackend for MockParityBackend {
    fn probe_device(&self) -> Result<DeviceCapabilities, BackendError> {
        Ok(self.device)
    }

    fn allocate_kv(&mut self, spec: KvAllocationSpec) -> Result<KvAllocationHandle, BackendError> {
        if let AdmissionOutcome::FallbackToLlamaCpp { reason } =
            evaluate_blackwell_admission(&self.device)
        {
            return Err(BackendError::UnsupportedComputeCapability { reason });
        }
        let (handle, stats) = self.dispatch("allocate_kv", |step| match step {
            MockStep::Allocate {
                spec: expected,
                result,
            } if *expected == spec => Some(result.clone()),
            _ => None,
        })?;
        self.allocations.insert(handle);
        self.stats = stats;
        Ok(handle)
    }

    fn prefill_chunk(&mut self, req: PrefillRequest) -> Result<PrefillOutcome, BackendError> {
        req.controls.validate()?;
        self.require_handle(req.kv)?;
        self.dispatch("prefill_chunk", |step| match step {
            MockStep::Prefill { request, result } if *request == req => Some(result.clone()),
            _ => None,
        })
    }

    fn decode_step(&mut self, req: DecodeStepRequest) -> Result<DecodeStepOutcome, BackendError> {
        req.controls.validate()?;
        self.require_handle(req.kv)?;
        self.dispatch("decode_step", |step| match step {
            MockStep::Decode { request, result } if *request == req => Some(result.clone()),
            _ => None,
        })
    }

    fn swap_expert(&mut self, req: ExpertSwapRequest) -> Result<(), BackendError> {
        req.controls.validate()?;
        self.stats = self.dispatch("swap_expert", |step| match step {
            MockStep::Swap { request, result } if *request == req => Some(result.clone()),
            _ => None,
        })?;
        Ok(())
    }

    fn sample_with_draft(
        &mut self,
        req: DraftSampleRequest,
    ) -> Result<DraftSampleOutcome, BackendError> {
        req.controls.validate()?;
        if req.mode == DraftMode::Off || req.candidates.is_empty() {
            return Err(BackendError::InvalidDraftState);
        }
        self.require_handle(req.kv)?;
        self.dispatch("sample_with_draft", |step| match step {
            MockStep::Draft { request, result } if *request == req => Some(result.clone()),
            _ => None,
        })
    }

    fn residency_snapshot(&self) -> ResidencyStats {
        self.stats
    }
}
