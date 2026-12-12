use std::collections::BTreeSet;

use tachylite_core::{ModelArchitecture, ModelWeightsManifest, TensorRole};
use thiserror::Error;

use crate::{ExpertId, ExpertSpec, ModelFootprint};

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum FootprintError {
    #[error("manifest architecture {actual} does not match {expected}")]
    ArchitectureMismatch {
        actual: String,
        expected: &'static str,
    },
    #[error("invalid dense or expert geometry")]
    InvalidGeometry,
    #[error("expert {0:?} is outside model geometry, duplicated, or empty")]
    InvalidExpert(ExpertId),
    #[error("tensor {0} is duplicated or empty")]
    InvalidTensor(String),
    #[error(
        "routed tensor bytes {tensor_bytes} do not equal normalized expert bytes {expert_bytes}"
    )]
    RoutedBytesMismatch {
        tensor_bytes: u64,
        expert_bytes: u64,
    },
    #[error("model footprint overflows u64")]
    Overflow,
}

impl ModelFootprint {
    /// The loader selects one representation and supplies the per-expert split
    /// of routed tensors. Count always-resident tensors and isolate PLE without
    /// knowing model-specific names. Inputs contain only selected auxiliary assets.
    pub fn from_manifest(
        architecture: &dyn ModelArchitecture,
        manifest: &ModelWeightsManifest,
        experts: Vec<ExpertSpec>,
    ) -> Result<Self, FootprintError> {
        use FootprintError::*;

        if !architecture.accepts_id(&manifest.architecture_id) {
            return Err(ArchitectureMismatch {
                actual: manifest.architecture_id.clone(),
                expected: architecture.id(),
            });
        }
        let dense = architecture.dense_spec(manifest);
        let kv = architecture.kv_geometry(manifest);
        let routed = architecture.routed_expert_spec(manifest);
        if dense.total_layers == 0
            || dense.hidden_dim == 0
            || dense.head_dim == 0
            || kv.layers > dense.total_layers
            || routed.is_some_and(|spec| {
                spec.active_per_layer == 0
                    || spec.active_per_layer > spec.total_per_layer
                    || experts.is_empty()
            })
        {
            return Err(InvalidGeometry);
        }

        let mut ids = BTreeSet::new();
        let mut expert_bytes = 0_u64;
        for e in &experts {
            if e.bytes == 0
                || e.id.layer >= dense.total_layers
                || !ids.insert(e.id)
                || routed.is_none_or(|spec| e.id.expert >= spec.total_per_layer)
            {
                return Err(InvalidExpert(e.id));
            }
            expert_bytes = expert_bytes.checked_add(e.bytes).ok_or(Overflow)?;
        }

        let mut names = BTreeSet::new();
        let (mut dense_bytes, mut ple_bytes, mut tensor_bytes) = (0_u64, 0_u64, 0_u64);
        for tensor in &manifest.tensors {
            if tensor.bytes == 0 || !names.insert(tensor.name.as_str()) {
                return Err(InvalidTensor(tensor.name.clone()));
            }
            let total = match architecture.classify_tensor(manifest, tensor) {
                TensorRole::RoutedExpert => &mut tensor_bytes,
                TensorRole::PleNgramTable => &mut ple_bytes,
                TensorRole::Dense
                | TensorRole::DraftHeadMtp
                | TensorRole::DraftHeadDFlash2
                | TensorRole::VisionProjector => &mut dense_bytes,
            };
            *total = total.checked_add(tensor.bytes).ok_or(Overflow)?;
        }
        if tensor_bytes != expert_bytes {
            return Err(RoutedBytesMismatch {
                tensor_bytes,
                expert_bytes,
            });
        }
        Ok(Self {
            dense_bytes,
            kv,
            ple_bytes,
            experts,
        })
    }
}
