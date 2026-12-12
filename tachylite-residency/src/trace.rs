use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::*;

const TRACE_VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResidencyTrace {
    pub version: u32,
    pub snapshot: ResidencySnapshot,
    pub requests: Vec<ResidencyRequest>,
    /// Initial placement followed by exactly one decision per request.
    pub decisions: Vec<ResidencyDecision>,
    pub final_state: ResidencyState,
    pub canonical_digest: String,
}

#[derive(Serialize)]
struct TraceBody<'a> {
    version: u32,
    snapshot: &'a ResidencySnapshot,
    requests: &'a [ResidencyRequest],
    decisions: &'a [ResidencyDecision],
    final_state: &'a ResidencyState,
}

impl ResidencyTrace {
    /// Stable compact JSON for schema v1. The digest is computed over this encoding.
    pub fn canonical_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(&TraceBody {
            version: self.version,
            snapshot: &self.snapshot,
            requests: &self.requests,
            decisions: &self.decisions,
            final_state: &self.final_state,
        })
    }

    fn compute_digest(&self) -> Result<String, serde_json::Error> {
        // FNV-1a is a stable trace fingerprint, not authentication.
        let hash = self
            .canonical_json()?
            .bytes()
            .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
                (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
            });
        Ok(format!("fnv1a64:{hash:016x}"))
    }
}

pub struct ResidencyTraceRecorder {
    trace: ResidencyTrace,
    last_request_tick: u64,
}

impl ResidencyTraceRecorder {
    pub fn new(snapshot: ResidencySnapshot) -> Self {
        let tick = snapshot.tick;
        let first = ResidencyPlanner::plan(&snapshot);
        let mut state = ResidencyState {
            tick,
            resident_experts: snapshot.resident_experts.clone(),
        };
        state.resident_experts.sort_by_key(|resident| resident.id);
        if let ResidencyDecision::Plan(plan) = &first {
            state.clone_from(&plan.state);
        }
        Self {
            trace: ResidencyTrace {
                version: TRACE_VERSION,
                snapshot,
                requests: Vec::new(),
                decisions: vec![first],
                final_state: state,
                canonical_digest: String::new(),
            },
            last_request_tick: tick,
        }
    }

    pub fn record(&mut self, request: ResidencyRequest) -> &ResidencyDecision {
        let decision = if request.tick <= self.last_request_tick {
            ResidencyDecision::Refused(ResidencyRefusal::NonMonotonicTick {
                previous: self.last_request_tick,
                requested: request.tick,
            })
        } else {
            self.last_request_tick = request.tick;
            ResidencyPlanner::advance(&self.trace.snapshot, &self.trace.final_state, &request)
        };
        if let ResidencyDecision::Plan(plan) = &decision {
            self.trace.final_state.clone_from(&plan.state);
        }
        self.trace.requests.push(request);
        self.trace.decisions.push(decision);
        self.trace.decisions.last().expect("decision was appended")
    }

    pub fn finish(mut self) -> Result<ResidencyTrace, serde_json::Error> {
        self.trace.canonical_digest = self.trace.compute_digest()?;
        Ok(self.trace)
    }
}

#[derive(Debug, Error)]
pub enum TraceReplayError {
    #[error("unsupported trace version {0}")]
    UnsupportedVersion(u32),
    #[error("trace decision count differs from replay")]
    DecisionCountMismatch,
    #[error("trace differs at decision {index}")]
    DecisionMismatch { index: usize },
    #[error("trace final state differs from replay")]
    FinalStateMismatch,
    #[error("trace digest differs from replay")]
    DigestMismatch,
    #[error("trace serialization: {0}")]
    Serialization(#[from] serde_json::Error),
}

pub fn replay_trace(trace: &ResidencyTrace) -> Result<ResidencyState, TraceReplayError> {
    if trace.version != TRACE_VERSION {
        return Err(TraceReplayError::UnsupportedVersion(trace.version));
    }
    if trace.decisions.len().checked_sub(1) != Some(trace.requests.len()) {
        return Err(TraceReplayError::DecisionCountMismatch);
    }
    let mut recorder = ResidencyTraceRecorder::new(trace.snapshot.clone());
    if recorder.trace.decisions[0] != trace.decisions[0] {
        return Err(TraceReplayError::DecisionMismatch { index: 0 });
    }
    for (i, request) in trace.requests.iter().enumerate() {
        if recorder.record(request.clone()) != &trace.decisions[i + 1] {
            return Err(TraceReplayError::DecisionMismatch { index: i + 1 });
        }
    }
    let replayed = recorder.finish()?;
    if replayed.final_state != trace.final_state {
        return Err(TraceReplayError::FinalStateMismatch);
    }
    if replayed.canonical_digest != trace.canonical_digest {
        return Err(TraceReplayError::DigestMismatch);
    }
    Ok(replayed.final_state)
}
