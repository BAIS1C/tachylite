//! Pure-Rust v2 contracts for the multi-model Blackwell backend.

use serde::{Deserialize, Serialize};

pub const TACHYLITE_V2_ABI_VERSION: i32 = 2;

/// Precedes a special token's text for families whose replies are framed by special tokens
/// (Muse Glimmer), so the same characters written as ordinary text stay text.
pub const SPECIAL_TOKEN_MARK: char = '\u{F2600}';

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvPrecisionV2 {
    #[default]
    Fp16,
    Int8,
    Fp8,
    K8v5,
    K8v4,
    #[serde(rename = "q4_0")]
    Q4_0,
    Nvfp4,
}

impl KvPrecisionV2 {
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "fp16" => Some(Self::Fp16),
            "int8" => Some(Self::Int8),
            "fp8" => Some(Self::Fp8),
            "k8v5" => Some(Self::K8v5),
            "k8v4" => Some(Self::K8v4),
            "q4_0" => Some(Self::Q4_0),
            "nvfp4" => Some(Self::Nvfp4),
            _ => None,
        }
    }

    pub const fn cli_name(self) -> &'static str {
        match self {
            Self::Fp16 => "fp16",
            Self::Int8 => "int8",
            Self::Fp8 => "fp8",
            Self::K8v5 => "k8v5",
            Self::K8v4 => "k8v4",
            Self::Q4_0 => "q4_0",
            Self::Nvfp4 => "nvfp4",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DraftModeV2 {
    #[default]
    Off,
    Auto,
    Mtp,
    Dspark,
    Dflash2,
}

impl DraftModeV2 {
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "off" => Some(Self::Off),
            "auto" => Some(Self::Auto),
            "mtp" => Some(Self::Mtp),
            "dspark" => Some(Self::Dspark),
            "dflash2" => Some(Self::Dflash2),
            _ => None,
        }
    }

    pub const fn cli_name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Auto => "auto",
            Self::Mtp => "mtp",
            Self::Dspark => "dspark",
            Self::Dflash2 => "dflash2",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuModeV2 {
    #[default]
    Single,
    Peer,
    Split,
}

impl GpuModeV2 {
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "single" => Some(Self::Single),
            "peer" => Some(Self::Peer),
            "split" => Some(Self::Split),
            _ => None,
        }
    }

    pub const fn cli_name(self) -> &'static str {
        match self {
            Self::Single => "single",
            Self::Peer => "peer",
            Self::Split => "split",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelInfoV2 {
    pub arch: String,
    pub kv_precision: String,
    pub vocab_size: i32,
    pub context_size: i32,
    pub max_window: i32,
    pub drafter_active: bool,
    pub stop_tokens: Vec<i32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SamplingConfigV2 {
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub top_k: i32,
    pub seed: u64,
    pub counter: u64,
    pub greedy: bool,
}

impl Default for SamplingConfigV2 {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            top_k: 0,
            seed: 0,
            counter: 0,
            greedy: true,
        }
    }
}

impl SamplingConfigV2 {
    pub fn is_greedy(&self) -> bool {
        self.greedy || self.temperature <= 0.0
    }

    pub fn validate(&self) -> Result<(), &'static str> {
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err("temperature must be finite and >= 0");
        }
        if !self.top_p.is_finite() || !(self.top_p > 0.0 && self.top_p <= 1.0) {
            return Err("top_p must be finite in (0, 1]");
        }
        if !self.min_p.is_finite() || !(0.0..=1.0).contains(&self.min_p) {
            return Err("min_p must be finite in [0, 1]");
        }
        if self.top_k < 0 {
            return Err("top_k must be >= 0");
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CardExpertsV2 {
    pub device: i32,
    pub slots: i64,
    pub bytes: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TierHitsV2 {
    pub gpu: i64,
    pub ram: i64,
    pub ssd: i64,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TelemetryV2 {
    pub arch: String,
    pub context_size: i32,
    pub kv_precision: String,
    pub kv_bytes: i64,
    pub elastic_kv_ceiling: i64,
    pub experts_by_card: Vec<CardExpertsV2>,
    pub off_card_expert_share: f64,
    pub tier_hits: TierHitsV2,
    pub drafter_active: bool,
    pub max_window: i32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_and_draft_and_gpu_modes_parse_and_round_trip() {
        for kv in [
            "fp16", "int8", "fp8", "k8v5", "k8v4", "q4_0", "nvfp4",
        ] {
            let parsed = KvPrecisionV2::parse(kv).expect(kv);
            assert_eq!(parsed.cli_name(), kv);
        }
        assert!(KvPrecisionV2::parse("bf16").is_none());

        for mode in ["off", "auto", "mtp", "dspark", "dflash2"] {
            let parsed = DraftModeV2::parse(mode).expect(mode);
            assert_eq!(parsed.cli_name(), mode);
        }
        assert!(DraftModeV2::parse("eagle").is_none());

        for mode in ["single", "peer", "split"] {
            let parsed = GpuModeV2::parse(mode).expect(mode);
            assert_eq!(parsed.cli_name(), mode);
        }
        assert!(GpuModeV2::parse("tensor").is_none());
    }

    #[test]
    fn sampling_config_validates_and_marks_zero_temp_greedy() {
        let mut cfg = SamplingConfigV2::default();
        assert!(cfg.is_greedy());
        assert!(cfg.validate().is_ok());

        cfg.greedy = false;
        cfg.temperature = 0.0;
        assert!(cfg.is_greedy());

        cfg.temperature = 0.7;
        cfg.top_p = 0.9;
        cfg.min_p = 0.05;
        cfg.top_k = 40;
        assert!(!cfg.is_greedy());
        assert!(cfg.validate().is_ok());

        cfg.top_p = 0.0;
        assert!(cfg.validate().is_err());
        cfg.top_p = 1.0;
        cfg.min_p = 1.5;
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn telemetry_serializes_with_expected_fields() {
        let telemetry = TelemetryV2 {
            arch: "qwen4exp".into(),
            context_size: 32_768,
            kv_precision: "k8v5".into(),
            kv_bytes: 1024,
            elastic_kv_ceiling: 65_536,
            experts_by_card: vec![CardExpertsV2 {
                device: 0,
                slots: 2048,
                bytes: 4096,
            }],
            off_card_expert_share: 0.25,
            tier_hits: TierHitsV2 {
                gpu: 80,
                ram: 15,
                ssd: 5,
            },
            drafter_active: true,
            max_window: 8,
        };
        let encoded = serde_json::to_value(&telemetry).unwrap();
        assert_eq!(encoded["arch"], "qwen4exp");
        assert_eq!(encoded["tier_hits"]["gpu"], 80);
        assert_eq!(encoded["experts_by_card"][0]["slots"], 2048);
        assert_eq!(encoded["drafter_active"], true);
    }
}
