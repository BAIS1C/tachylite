use std::collections::{BTreeMap, BTreeSet};

use tachylite_core::PleIoMode;

use crate::*;

#[derive(Debug, Clone, Copy, Default)]
pub struct ResidencyPlanner;

impl ResidencyPlanner {
    pub fn plan(snapshot: &ResidencySnapshot) -> ResidencyDecision {
        Self::decide(
            snapshot,
            &snapshot.resident_experts,
            snapshot.tick,
            &snapshot.active_experts,
            &snapshot.candidate_demand,
        )
    }

    /// Use the last committed plan state and host-supplied monotonic demand.
    pub fn advance(
        snapshot: &ResidencySnapshot,
        state: &ResidencyState,
        request: &ResidencyRequest,
    ) -> ResidencyDecision {
        if request.tick <= state.tick.max(snapshot.tick) {
            return ResidencyDecision::Refused(ResidencyRefusal::NonMonotonicTick {
                previous: state.tick.max(snapshot.tick),
                requested: request.tick,
            });
        }
        if let Some(future) = state
            .resident_experts
            .iter()
            .find(|r| r.last_used_tick > state.tick)
        {
            return ResidencyDecision::Refused(ResidencyRefusal::FutureResidency { id: future.id });
        }
        Self::decide(
            snapshot,
            &state.resident_experts,
            request.tick,
            &request.active_experts,
            &request.candidate_demand,
        )
    }

    fn decide(
        snapshot: &ResidencySnapshot,
        previous: &[ResidentExpert],
        tick: u64,
        active: &[ExpertId],
        demand: &[ExpertId],
    ) -> ResidencyDecision {
        match build_plan(snapshot, previous, tick, active, demand) {
            Ok(plan) => ResidencyDecision::Plan(Box::new(plan)),
            Err(reason) => ResidencyDecision::Refused(reason),
        }
    }
}

fn build_plan(
    s: &ResidencySnapshot,
    previous: &[ResidentExpert],
    tick: u64,
    active: &[ExpertId],
    demand: &[ExpertId],
) -> Result<ResidencyPlan, ResidencyRefusal> {
    use ResidencyRefusal::*;

    let (mut accounting, slot_limit) = budget(s)?;
    let mut sizes = BTreeMap::new();
    for e in &s.model.experts {
        if e.bytes == 0 {
            return Err(ZeroSizedExpert { id: e.id });
        }
        if sizes.insert(e.id, e.bytes).is_some() {
            return Err(DuplicateExpert { id: e.id });
        }
    }

    let mut old = BTreeMap::new();
    for r in previous {
        if r.last_used_tick > tick {
            return Err(FutureResidency { id: r.id });
        }
        if old.insert(r.id, *r).is_some() {
            return Err(DuplicateResident { id: r.id });
        }
    }
    for id in active.iter().chain(demand).chain(old.keys()) {
        if !sizes.contains_key(id) {
            return Err(UnknownExpert { id: *id });
        }
    }

    let active: BTreeSet<_> = active.iter().copied().collect();
    let mut seen = active.clone();
    let mut priority: Vec<_> = active.iter().copied().collect();
    // All VRAM slots charge the same size. Give the biggest active weights first claim
    // to maximize the room for the remaining active experts in the pinned budget.
    priority.sort_unstable_by_key(|id| (std::cmp::Reverse(sizes[id]), *id));
    priority.extend(demand.iter().copied().filter(|id| seen.insert(*id)));
    let mut warm: Vec<_> = old.values().collect();
    warm.sort_unstable_by_key(|r| {
        (
            std::cmp::Reverse(r.last_used_tick),
            r.tier != ExpertTier::Vram,
            r.id,
        )
    });
    priority.extend(warm.into_iter().map(|r| r.id).filter(|id| seen.insert(*id)));
    priority.extend(sizes.keys().copied().filter(|id| seen.insert(*id)));

    let mut next = BTreeMap::new();
    let mut cold = Vec::new();
    for id in priority {
        let bytes = sizes[&id];
        let tier = if accounting.expert_vram_slots_used < slot_limit {
            accounting.expert_vram_slots_used += 1;
            accounting.expert_vram_payload_bytes += bytes;
            ExpertTier::Vram
        } else if bytes <= accounting.pinned_ram_uncommitted_bytes {
            accounting.pinned_ram_uncommitted_bytes -= bytes;
            accounting.expert_pinned_ram_bytes += bytes;
            ExpertTier::PinnedRam
        } else {
            cold.push(id);
            continue;
        };
        let last_used_tick = if active.contains(&id) {
            tick
        } else {
            old.get(&id).map_or(0, |r| r.last_used_tick)
        };
        next.insert(
            id,
            ResidentExpert {
                id,
                tier,
                last_used_tick,
            },
        );
    }
    cold.sort_unstable();
    let unplaced_active: Vec<_> = cold
        .iter()
        .copied()
        .filter(|id| active.contains(id))
        .collect();
    if !unplaced_active.is_empty() {
        return Err(ActiveExpertPressure {
            unplaced_experts: unplaced_active,
        });
    }

    accounting.expert_vram_bytes = accounting.expert_vram_slots_used * accounting.expert_slot_bytes;
    accounting.vram_used_bytes += accounting.expert_vram_bytes;
    accounting.vram_uncommitted_bytes -= accounting.expert_vram_bytes;
    accounting.pinned_ram_used_bytes += accounting.expert_pinned_ram_bytes;
    let moves = sizes
        .keys()
        .filter_map(|&id| {
            let from = old.get(&id).map(|r| r.tier);
            let to = next.get(&id).map(|r| r.tier);
            (from != to).then_some(ExpertMove { id, from, to })
        })
        .collect();
    Ok(ResidencyPlan {
        moves,
        accounting,
        unplaced_experts: cold,
        state: ResidencyState {
            tick,
            resident_experts: next.into_values().collect(),
        },
    })
}

fn budget(s: &ResidencySnapshot) -> Result<(ResidencyAccounting, u64), ResidencyRefusal> {
    use ResidencyRefusal::*;
    let after_reserve = s.vram_total_bytes.checked_sub(s.vram_reserve_bytes).ok_or(
        ProtectedVramExceedsCapacity {
            reserve_bytes: s.vram_reserve_bytes,
            capacity_bytes: s.vram_total_bytes,
        },
    )?;
    let kv = s.model.kv;
    if s.target_context_length == 0
        || (kv.layers > 0 && (kv.heads == 0 || kv.key_head_dim == 0 || kv.value_head_dim == 0))
    {
        return Err(InvalidKvGeometry);
    }
    let kv_bytes = s
        .kv_precision
        .footprint_bytes(kv, s.target_context_length)
        .ok_or(AccountingOverflow)?;
    let ple = PlePlacement {
        mode: s.ple_io,
        table_bytes: s.model.ple_bytes,
        vram_bytes: if s.ple_io == PleIoMode::Vram {
            s.model.ple_bytes
        } else {
            0
        },
        pinned_ram_bytes: if s.ple_io == PleIoMode::Ram {
            s.model.ple_bytes
        } else {
            0
        },
    };
    let base_vram = s
        .model
        .dense_bytes
        .checked_add(kv_bytes)
        .and_then(|base| base.checked_add(ple.vram_bytes))
        .ok_or(AccountingOverflow)?;
    let vram_remaining = after_reserve
        .checked_sub(base_vram)
        .ok_or(BaseVramPressure {
            required_bytes: base_vram,
            available_after_reserve_bytes: after_reserve,
        })?;
    let pinned_remaining = s
        .pinned_host_ram_budget_bytes
        .checked_sub(ple.pinned_ram_bytes)
        .ok_or(PleRamPressure {
            required_bytes: ple.pinned_ram_bytes,
            budget_bytes: s.pinned_host_ram_budget_bytes,
        })?;
    let slot_bytes = s.model.experts.iter().map(|e| e.bytes).max().unwrap_or(0);
    let available = vram_remaining.checked_div(slot_bytes).unwrap_or(0);
    let required = s.model.experts.len() as u64;
    let limit = match s.expert_cache_policy {
        ExpertCachePolicy::AllVram if required > available => {
            return Err(AllVramPressure {
                required_slots: required,
                available_slots: available,
            });
        }
        ExpertCachePolicy::FixedSlots(slots) => available.min(u64::from(slots)),
        _ => available,
    };

    Ok((
        ResidencyAccounting {
            vram_reserve_bytes: s.vram_reserve_bytes,
            dense_bytes: s.model.dense_bytes,
            kv_bytes,
            ple,
            expert_slot_bytes: slot_bytes,
            expert_vram_slots_available: available,
            expert_vram_slots_used: 0,
            expert_vram_payload_bytes: 0,
            expert_vram_bytes: 0,
            expert_pinned_ram_bytes: 0,
            vram_used_bytes: base_vram,
            vram_uncommitted_bytes: vram_remaining,
            pinned_ram_used_bytes: ple.pinned_ram_bytes,
            pinned_ram_uncommitted_bytes: pinned_remaining,
        },
        limit,
    ))
}
