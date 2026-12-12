use serde::{Deserialize, Serialize};
use tachylite_core::{KvGeometry, KvPrecision, PleIoMode};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ExpertId {
    pub layer: u32,
    pub expert: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertSpec {
    pub id: ExpertId,
    pub bytes: u64,
}

/// Normalized selected allocations supplied by the architecture/loader boundary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelFootprint {
    /// Invariant VRAM allocations including dense layers and enabled auxiliary weights.
    pub dense_bytes: u64,
    pub kv: KvGeometry,
    pub ple_bytes: u64,
    pub experts: Vec<ExpertSpec>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExpertCachePolicy {
    AllVram,
    Auto,
    FixedSlots(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExpertTier {
    Vram,
    PinnedRam,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResidentExpert {
    pub id: ExpertId,
    pub tier: ExpertTier,
    pub last_used_tick: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResidencySnapshot {
    pub vram_total_bytes: u64,
    pub vram_reserve_bytes: u64,
    pub pinned_host_ram_budget_bytes: u64,
    pub target_context_length: u32,
    pub kv_precision: KvPrecision,
    pub ple_io: PleIoMode,
    pub expert_cache_policy: ExpertCachePolicy,
    pub model: ModelFootprint,
    pub tick: u64,
    pub active_experts: Vec<ExpertId>,
    pub resident_experts: Vec<ResidentExpert>,
    /// Highest demand first. Repeated candidate IDs keep their first priority.
    pub candidate_demand: Vec<ExpertId>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResidencyRequest {
    pub tick: u64,
    pub active_experts: Vec<ExpertId>,
    pub candidate_demand: Vec<ExpertId>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResidencyState {
    pub tick: u64,
    /// Ordered by ExpertId, independent of the input resident list order.
    pub resident_experts: Vec<ResidentExpert>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlePlacement {
    pub mode: PleIoMode,
    pub table_bytes: u64,
    pub vram_bytes: u64,
    pub pinned_ram_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResidencyAccounting {
    pub vram_reserve_bytes: u64,
    pub dense_bytes: u64,
    pub kv_bytes: u64,
    pub ple: PlePlacement,
    pub expert_slot_bytes: u64,
    /// Physical capacity after fixed allocations and the reserve, before policy limits.
    pub expert_vram_slots_available: u64,
    pub expert_vram_slots_used: u64,
    pub expert_vram_payload_bytes: u64,
    pub expert_vram_bytes: u64,
    pub expert_pinned_ram_bytes: u64,
    /// Tachylite only. Does not include the external reserve.
    pub vram_used_bytes: u64,
    pub vram_uncommitted_bytes: u64,
    pub pinned_ram_used_bytes: u64,
    pub pinned_ram_uncommitted_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertMove {
    pub id: ExpertId,
    /// None means cold: no VRAM or pinned RAM slot.
    pub from: Option<ExpertTier>,
    pub to: Option<ExpertTier>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResidencyPlan {
    /// Stable union of tier changes. Apply releases before acquisitions subject to host validation.
    pub moves: Vec<ExpertMove>,
    pub accounting: ResidencyAccounting,
    pub unplaced_experts: Vec<ExpertId>,
    pub state: ResidencyState,
}

impl ResidencyPlan {
    pub fn promotions(&self) -> impl Iterator<Item = &ExpertMove> {
        self.moves.iter().filter(|m| m.to == Some(ExpertTier::Vram))
    }

    pub fn evictions(&self) -> impl Iterator<Item = &ExpertMove> {
        self.moves
            .iter()
            .filter(|m| m.from == Some(ExpertTier::Vram))
    }

    pub fn pinned_ram_spills(&self) -> impl Iterator<Item = &ExpertMove> {
        self.moves
            .iter()
            .filter(|m| m.to == Some(ExpertTier::PinnedRam))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResidencyRefusal {
    InvalidKvGeometry,
    NonMonotonicTick {
        previous: u64,
        requested: u64,
    },
    FutureResidency {
        id: ExpertId,
    },
    DuplicateExpert {
        id: ExpertId,
    },
    DuplicateResident {
        id: ExpertId,
    },
    ZeroSizedExpert {
        id: ExpertId,
    },
    UnknownExpert {
        id: ExpertId,
    },
    AccountingOverflow,
    ProtectedVramExceedsCapacity {
        reserve_bytes: u64,
        capacity_bytes: u64,
    },
    BaseVramPressure {
        required_bytes: u64,
        available_after_reserve_bytes: u64,
    },
    PleRamPressure {
        required_bytes: u64,
        budget_bytes: u64,
    },
    AllVramPressure {
        required_slots: u64,
        available_slots: u64,
    },
    ActiveExpertPressure {
        unplaced_experts: Vec<ExpertId>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResidencyDecision {
    Plan(Box<ResidencyPlan>),
    Refused(ResidencyRefusal),
}
