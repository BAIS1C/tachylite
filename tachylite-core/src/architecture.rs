use serde::{Deserialize, Serialize};

use crate::{DraftMode, KvGeometry};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContainerFormat {
    Gguf,
    BasaltNvfp4,
    BasaltMxfp8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TensorRole {
    Dense,
    RoutedExpert,
    PleNgramTable,
    DraftHeadMtp,
    DraftHeadDFlash2,
    VisionProjector,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorDescriptor {
    pub name: String,
    pub shape: Vec<u64>,
    /// Footprint of the selected representation, not a sum of alternate copies in the pack.
    pub bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisionProjector {
    pub artifact_id: String,
    pub output_dim: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelWeightsManifest {
    pub model_id: String,
    pub architecture_id: String,
    pub container_format: ContainerFormat,
    pub total_layers: u32,
    /// Active and total experts per routed layer.
    pub active_experts: u32,
    pub total_experts: u32,
    pub hidden_dim: u32,
    pub head_dim: u32,
    pub kv_geometry: KvGeometry,
    pub tensors: Vec<TensorDescriptor>,
    pub projector: Option<VisionProjector>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DenseSpec {
    pub total_layers: u32,
    pub hidden_dim: u32,
    pub head_dim: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RoutedExpertSpec {
    pub active_per_layer: u32,
    pub total_per_layer: u32,
}

pub trait ModelArchitecture {
    fn aliases(&self) -> &'static [&'static str] {
        &[]
    }
    fn accepts_id(&self, id: &str) -> bool {
        self.id() == id || self.aliases().contains(&id)
    }
    fn id(&self) -> &'static str;
    fn display_name(&self) -> &'static str;
    fn dense_spec(&self, manifest: &ModelWeightsManifest) -> DenseSpec;
    fn routed_expert_spec(&self, manifest: &ModelWeightsManifest) -> Option<RoutedExpertSpec>;
    fn supports_ple_table(&self) -> bool;
    fn supports_draft_head(&self, mode: DraftMode) -> bool;
    fn supports_vision_projector(&self) -> bool;
    fn kv_geometry(&self, manifest: &ModelWeightsManifest) -> KvGeometry;
    fn classify_tensor(
        &self,
        manifest: &ModelWeightsManifest,
        tensor: &TensorDescriptor,
    ) -> TensorRole;
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Qwen4MoeArchitecture;

impl ModelArchitecture for Qwen4MoeArchitecture {
    fn aliases(&self) -> &'static [&'static str] {
        &["qwen4exp"]
    }
    fn id(&self) -> &'static str {
        "qwen4_moe"
    }

    fn display_name(&self) -> &'static str {
        "Qwen 4 MoE"
    }

    fn dense_spec(&self, manifest: &ModelWeightsManifest) -> DenseSpec {
        DenseSpec {
            total_layers: manifest.total_layers,
            hidden_dim: manifest.hidden_dim,
            head_dim: manifest.head_dim,
        }
    }

    fn routed_expert_spec(&self, manifest: &ModelWeightsManifest) -> Option<RoutedExpertSpec> {
        (manifest.total_experts != 0).then_some(RoutedExpertSpec {
            active_per_layer: manifest.active_experts,
            total_per_layer: manifest.total_experts,
        })
    }

    fn supports_ple_table(&self) -> bool {
        true
    }

    fn supports_draft_head(&self, mode: DraftMode) -> bool {
        matches!(mode, DraftMode::Mtp | DraftMode::DFlash2)
    }

    fn supports_vision_projector(&self) -> bool {
        true
    }

    fn kv_geometry(&self, manifest: &ModelWeightsManifest) -> KvGeometry {
        manifest.kv_geometry
    }

    fn classify_tensor(
        &self,
        manifest: &ModelWeightsManifest,
        tensor: &TensorDescriptor,
    ) -> TensorRole {
        let name = tensor.name.as_str();
        if name == "dflash2" || name.starts_with("dflash2/") || name.starts_with("dflash2.") {
            TensorRole::DraftHeadDFlash2
        } else if name.starts_with("mtp/")
            || name.starts_with("mtp.")
            || name.contains(".nextn.")
            || name
                .strip_prefix("blk.")
                .and_then(|rest| rest.split('.').next())
                .and_then(|layer| layer.parse::<u32>().ok())
                .is_some_and(|layer| layer >= manifest.total_layers)
        {
            TensorRole::DraftHeadMtp
        } else if name == "vision/mmproj"
            || name.starts_with("vision/mmproj/")
            || name.starts_with("mmproj.")
        {
            TensorRole::VisionProjector
        } else if name == "per_layer_token_embd.weight"
            || name.starts_with("per_layer_token_embd.")
            || name.contains(".ngram_embedding.")
            || name.starts_with("ngram_embedding.")
        {
            TensorRole::PleNgramTable
        } else if name == "experts"
            || name.starts_with("experts/")
            || [
                "ffn_gate_exps",
                "ffn_up_exps",
                "ffn_down_exps",
                "ffn_gate_up_exps",
            ]
            .iter()
            .any(|part| name.split('.').any(|segment| segment == *part))
            || name.contains(".mlp.experts.")
        {
            TensorRole::RoutedExpert
        } else {
            TensorRole::Dense
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReservedArchitecture {
    Gemma4,
    Qwen3_8,
    Inkling2Mini,
}

#[derive(Clone, Copy)]
pub enum ArchitectureSlot {
    Active(&'static dyn ModelArchitecture),
    Reserved {
        architecture: ReservedArchitecture,
        display_name: &'static str,
    },
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ArchitectureRegistry;

impl ArchitectureRegistry {
    pub fn lookup(id: &str) -> Option<ArchitectureSlot> {
        use ReservedArchitecture::*;
        if Qwen4MoeArchitecture.accepts_id(id) {
            return Some(ArchitectureSlot::Active(&Qwen4MoeArchitecture));
        }
        let (architecture, display_name) = match id {
            "gemma4" => (Gemma4, "Gemma 4"),
            "qwen3_8" => (Qwen3_8, "Qwen 3.8"),
            "inkling2_mini" => (Inkling2Mini, "Inkling 2 Mini"),
            _ => return None,
        };
        Some(ArchitectureSlot::Reserved {
            architecture,
            display_name,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aliases_resolve_to_same_active_architecture_and_slots_remain_reserved() {
        for id in ["qwen4_moe", "qwen4exp"] {
            let Some(ArchitectureSlot::Active(arch)) = ArchitectureRegistry::lookup(id) else {
                panic!("missing {id}")
            };
            assert_eq!(arch.id(), "qwen4_moe");
        }
        for (id, expected) in [
            ("gemma4", ReservedArchitecture::Gemma4),
            ("qwen3_8", ReservedArchitecture::Qwen3_8),
            ("inkling2_mini", ReservedArchitecture::Inkling2Mini),
        ] {
            assert!(matches!(ArchitectureRegistry::lookup(id),
                Some(ArchitectureSlot::Reserved { architecture, .. }) if architecture == expected));
        }
        assert!(ArchitectureRegistry::lookup("unknown").is_none());
    }

    #[test]
    fn qwen_specific_names_and_geometry_stay_in_core() {
        let manifest = ModelWeightsManifest {
            model_id: "test".into(),
            architecture_id: "qwen4exp".into(),
            container_format: ContainerFormat::Gguf,
            total_layers: 2,
            active_experts: 1,
            total_experts: 4,
            hidden_dim: 64,
            head_dim: 32,
            kv_geometry: KvGeometry {
                layers: 1,
                heads: 2,
                key_head_dim: 32,
                value_head_dim: 48,
                fixed_bytes: 0,
            },
            tensors: vec![],
            projector: None,
        };
        let arch = Qwen4MoeArchitecture;
        assert_eq!(arch.dense_spec(&manifest).total_layers, 2);
        assert_eq!(
            arch.routed_expert_spec(&manifest).unwrap().total_per_layer,
            4
        );
        assert_eq!(arch.kv_geometry(&manifest), manifest.kv_geometry);
        assert!(arch.supports_ple_table() && arch.supports_vision_projector());
        assert!(
            arch.supports_draft_head(DraftMode::Mtp)
                && arch.supports_draft_head(DraftMode::DFlash2)
        );
        for (name, role) in [
            ("blk.0.ffn_gate.weight", TensorRole::Dense),
            ("blk.1.ffn_gate_exps.weight", TensorRole::RoutedExpert),
            ("experts/0", TensorRole::RoutedExpert),
            ("per_layer_token_embd.2.weight", TensorRole::PleNgramTable),
            ("mtp/experts", TensorRole::DraftHeadMtp),
            ("blk.2.ffn_gate_exps.weight", TensorRole::DraftHeadMtp),
            ("dflash2", TensorRole::DraftHeadDFlash2),
            ("vision/mmproj", TensorRole::VisionProjector),
        ] {
            assert_eq!(
                arch.classify_tensor(
                    &manifest,
                    &TensorDescriptor {
                        name: name.into(),
                        shape: vec![1],
                        bytes: 1
                    }
                ),
                role
            );
        }
    }
}
