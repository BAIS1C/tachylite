use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PleIoMode {
    Vram,
    Ram,
    Direct { windows_cached_hint: bool },
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DraftMode {
    #[default]
    Off,
    Mtp,
    DFlash2,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ExperimentFlags {
    pub tri_attention: bool,
    pub qwen_sparse_attention: bool,
    pub triple_sparse_attention: bool,
    pub mixture_of_contexts: bool,
    pub learned_recurrent_depth_loop: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[error("experiment {experiment} is quarantined from parity baseline")]
pub struct ExperimentQuarantined {
    pub experiment: &'static str,
}

impl ExperimentFlags {
    pub fn validate_parity_baseline(self) -> Result<(), ExperimentQuarantined> {
        for (experiment, enabled) in [
            ("tri_attention", self.tri_attention),
            ("qwen_sparse_attention", self.qwen_sparse_attention),
            ("triple_sparse_attention", self.triple_sparse_attention),
            ("mixture_of_contexts", self.mixture_of_contexts),
            (
                "learned_recurrent_depth_loop",
                self.learned_recurrent_depth_loop,
            ),
        ] {
            if enabled {
                return Err(ExperimentQuarantined { experiment });
            }
        }
        Ok(())
    }
}

/// Per-turn engine metrics. Absent token clocks are distinct from zero.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TurnTimings {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub ttft_ms: Option<f64>,
    pub first_visible_token_ms: Option<f64>,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub peak_dedicated_vram_bytes: u64,
    pub pinned_host_ram_bytes: u64,
    pub shared_gpu_spill_bytes: u64,
    pub cache_hit_tokens: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_stock_and_each_experiment_is_distinct() {
        let defaults: ExperimentFlags = serde_json::from_str("{}").unwrap();
        assert_eq!(defaults, ExperimentFlags::default());
        assert_eq!(defaults.validate_parity_baseline(), Ok(()));
        let encoded = serde_json::to_value(defaults).unwrap();
        for (key, value) in encoded.as_object().unwrap() {
            assert_eq!(value.as_bool(), Some(false));
            let mut one = encoded.clone();
            one[key] = true.into();
            let flags: ExperimentFlags = serde_json::from_value(one.clone()).unwrap();
            assert_eq!(serde_json::to_value(flags).unwrap(), one);
            assert_eq!(
                flags.validate_parity_baseline().unwrap_err().experiment,
                key
            );
        }
        assert_eq!(encoded.as_object().unwrap().len(), 5);
    }
}
