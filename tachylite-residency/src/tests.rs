use super::*;
use tachylite_core::{KvGeometry, KvPrecision, PleIoMode};

fn id(expert: u32) -> ExpertId {
    ExpertId { layer: 0, expert }
}

fn fixture() -> ResidencySnapshot {
    ResidencySnapshot {
        vram_total_bytes: 100,
        vram_reserve_bytes: 30,
        pinned_host_ram_budget_bytes: 40,
        target_context_length: 2,
        kv_precision: KvPrecision::Fp16,
        ple_io: PleIoMode::Direct {
            windows_cached_hint: false,
        },
        expert_cache_policy: ExpertCachePolicy::Auto,
        model: ModelFootprint {
            dense_bytes: 20,
            kv: KvGeometry {
                layers: 1,
                heads: 1,
                key_head_dim: 1,
                value_head_dim: 1,
                fixed_bytes: 0,
            },
            ple_bytes: 16,
            experts: (0..5)
                .map(|i| ExpertSpec {
                    id: id(i),
                    bytes: 15,
                })
                .collect(),
        },
        tick: 10,
        active_experts: vec![id(0)],
        resident_experts: vec![],
        candidate_demand: vec![],
    }
}

fn plan(decision: ResidencyDecision) -> ResidencyPlan {
    let ResidencyDecision::Plan(plan) = decision else {
        panic!("{decision:?}")
    };
    *plan
}

fn demand(tick: u64, expert: u32) -> ResidencyRequest {
    ResidencyRequest {
        tick,
        active_experts: vec![id(expert)],
        candidate_demand: vec![],
    }
}

#[test]
fn promotion_eviction_and_host_spill_under_pressure() {
    let s = fixture();
    let initial = plan(ResidencyPlanner::plan(&s));
    assert_eq!(initial.accounting.expert_vram_slots_used, 2);
    assert_eq!(initial.accounting.pinned_ram_used_bytes, 30);
    assert_eq!(initial.unplaced_experts, vec![id(4)]);
    let promoted = plan(ResidencyPlanner::advance(
        &s,
        &initial.state,
        &demand(11, 3),
    ));
    assert_eq!(
        promoted.promotions().map(|m| m.id).collect::<Vec<_>>(),
        [id(3)]
    );
    assert_eq!(
        promoted.evictions().map(|m| m.id).collect::<Vec<_>>(),
        [id(1)]
    );
    assert_eq!(
        promoted
            .pinned_ram_spills()
            .map(|m| m.id)
            .collect::<Vec<_>>(),
        [id(1)]
    );
    assert_eq!(promoted.accounting.vram_used_bytes, 58);
    assert_eq!(promoted.accounting.vram_uncommitted_bytes, 12);
}

#[test]
fn reserves_fit_before_any_expert_policy_and_are_never_loaned() {
    let mut s = fixture();
    s.vram_reserve_bytes = 73;
    assert_eq!(
        ResidencyPlanner::plan(&s),
        ResidencyDecision::Refused(ResidencyRefusal::BaseVramPressure {
            required_bytes: 28,
            available_after_reserve_bytes: 27
        })
    );
    s.vram_reserve_bytes = 101;
    assert!(matches!(
        ResidencyPlanner::plan(&s),
        ResidencyDecision::Refused(ResidencyRefusal::ProtectedVramExceedsCapacity { .. })
    ));
    s.vram_reserve_bytes = 72;
    let p = plan(ResidencyPlanner::plan(&s));
    assert_eq!(p.accounting.expert_vram_slots_used, 0);
    assert_eq!(p.accounting.vram_uncommitted_bytes, 0);
}

#[test]
fn ple_modes_charge_only_the_selected_tier() {
    let mut s = fixture();
    for hint in [false, true] {
        s.ple_io = PleIoMode::Direct {
            windows_cached_hint: hint,
        };
        let a = plan(ResidencyPlanner::plan(&s)).accounting;
        assert_eq!(
            a.ple,
            PlePlacement {
                mode: s.ple_io,
                table_bytes: 16,
                vram_bytes: 0,
                pinned_ram_bytes: 0
            }
        );
        assert_eq!(a.vram_used_bytes, 58);
        assert_eq!(a.pinned_ram_used_bytes, 30);
    }
    s.ple_io = PleIoMode::Ram;
    let a = plan(ResidencyPlanner::plan(&s)).accounting;
    assert_eq!(
        (
            a.vram_used_bytes,
            a.pinned_ram_used_bytes,
            a.ple.pinned_ram_bytes
        ),
        (58, 31, 16)
    );
    s.ple_io = PleIoMode::Vram;
    let a = plan(ResidencyPlanner::plan(&s)).accounting;
    assert_eq!(
        (a.vram_used_bytes, a.pinned_ram_used_bytes, a.ple.vram_bytes),
        (59, 30, 16)
    );
    s.ple_io = PleIoMode::Ram;
    s.pinned_host_ram_budget_bytes = 15;
    assert!(matches!(
        ResidencyPlanner::plan(&s),
        ResidencyDecision::Refused(ResidencyRefusal::PleRamPressure { .. })
    ));
}

#[test]
fn slot_policy_never_exceeds_physical_slots() {
    let mut s = fixture();
    s.expert_cache_policy = ExpertCachePolicy::AllVram;
    assert_eq!(
        ResidencyPlanner::plan(&s),
        ResidencyDecision::Refused(ResidencyRefusal::AllVramPressure {
            required_slots: 5,
            available_slots: 2
        })
    );
    s.vram_total_bytes = 133;
    assert_eq!(
        plan(ResidencyPlanner::plan(&s))
            .accounting
            .expert_vram_slots_used,
        5
    );
    s.vram_total_bytes = 100;
    for (requested, uses) in [(0, 0), (1, 1), (20, 2)] {
        s.expert_cache_policy = ExpertCachePolicy::FixedSlots(requested);
        assert_eq!(
            plan(ResidencyPlanner::plan(&s))
                .accounting
                .expert_vram_slots_used,
            uses
        );
    }
}

#[test]
fn variable_size_slots_charge_padding_and_place_larger_active_first() {
    let mut s = fixture();
    s.expert_cache_policy = ExpertCachePolicy::FixedSlots(1);
    s.pinned_host_ram_budget_bytes = 6;
    s.model.experts[0].bytes = 5;
    s.model.experts[1].bytes = 30;
    s.active_experts = vec![id(0), id(1)];
    let p = plan(ResidencyPlanner::plan(&s));
    assert_eq!(p.state.resident_experts[0].tier, ExpertTier::PinnedRam);
    assert_eq!(p.state.resident_experts[1].tier, ExpertTier::Vram);
    s.active_experts = vec![id(0)];
    let a = plan(ResidencyPlanner::plan(&s)).accounting;
    assert_eq!((a.expert_vram_payload_bytes, a.expert_vram_bytes), (5, 30));
}

#[test]
fn active_experts_never_silently_go_cold() {
    let mut s = fixture();
    s.pinned_host_ram_budget_bytes = 0;
    s.active_experts = vec![id(0), id(1), id(2)];
    assert_eq!(
        ResidencyPlanner::plan(&s),
        ResidencyDecision::Refused(ResidencyRefusal::ActiveExpertPressure {
            unplaced_experts: vec![id(2)]
        })
    );
}

#[test]
fn pathological_inputs_refuse_instead_of_wrapping() {
    let mut s = fixture();
    s.model.dense_bytes = u64::MAX;
    assert_eq!(
        ResidencyPlanner::plan(&s),
        ResidencyDecision::Refused(ResidencyRefusal::AccountingOverflow)
    );
    s = fixture();
    s.candidate_demand.push(id(23));
    assert_eq!(
        ResidencyPlanner::plan(&s),
        ResidencyDecision::Refused(ResidencyRefusal::UnknownExpert { id: id(23) })
    );
    s = fixture();
    s.target_context_length = 0;
    assert_eq!(
        ResidencyPlanner::plan(&s),
        ResidencyDecision::Refused(ResidencyRefusal::InvalidKvGeometry)
    );
}

fn record(snapshot: ResidencySnapshot, requests: &[ResidencyRequest]) -> ResidencyTrace {
    let mut recorder = ResidencyTraceRecorder::new(snapshot);
    for r in requests {
        recorder.record(r.clone());
    }
    recorder.finish().unwrap()
}

#[test]
fn trace_roundtrip_replays_refusals_without_mutating_last_state() {
    let mut failure = demand(20, 37);
    let later = demand(22, 4);
    let trace = record(
        fixture(),
        &[demand(12, 1), failure.clone(), demand(19, 0), later],
    );
    assert!(matches!(
        trace.decisions[2],
        ResidencyDecision::Refused(ResidencyRefusal::UnknownExpert { .. })
    ));
    assert!(matches!(
        trace.decisions[3],
        ResidencyDecision::Refused(ResidencyRefusal::NonMonotonicTick { previous: 20, .. })
    ));
    let json = serde_json::to_string(&trace).unwrap();
    let restored: ResidencyTrace = serde_json::from_str(&json).unwrap();
    assert_eq!(replay_trace(&restored).unwrap(), trace.final_state);
    assert_eq!(restored.final_state.tick, 22);
    assert_eq!(
        restored.canonical_json().unwrap(),
        trace.canonical_json().unwrap()
    );
    failure.tick = 21;
    let changed = record(fixture(), &[demand(12, 1), failure]);
    assert_ne!(trace.canonical_digest, changed.canonical_digest);
}

#[test]
fn replay_rejects_changed_decision_final_state_and_digest() {
    let trace = record(fixture(), &[demand(11, 3)]);
    let mut altered = trace.clone();
    altered.decisions.swap(0, 1);
    assert!(matches!(
        replay_trace(&altered),
        Err(TraceReplayError::DecisionMismatch { index: 0 })
    ));
    altered = trace.clone();
    altered.final_state.tick += 1;
    assert!(matches!(
        replay_trace(&altered),
        Err(TraceReplayError::FinalStateMismatch)
    ));
    altered = trace;
    altered.canonical_digest.push('x');
    assert!(matches!(
        replay_trace(&altered),
        Err(TraceReplayError::DigestMismatch)
    ));
}

#[test]
fn seed_matrix_never_lends_vram_and_has_bit_identical_trace_json() {
    for seed in 0..384_u64 {
        let mut s = fixture();
        s.vram_reserve_bytes = seed % 104;
        s.pinned_host_ram_budget_bytes = (seed * 17) % 112;
        s.target_context_length = 1 + (seed * 3 % 19) as u32;
        s.model
            .experts
            .iter_mut()
            .enumerate()
            .for_each(|(i, e)| e.bytes += (seed + i as u64) % 19);
        s.ple_io = [
            PleIoMode::Vram,
            PleIoMode::Ram,
            PleIoMode::Direct {
                windows_cached_hint: true,
            },
        ][seed as usize % 3];
        let requests: Vec<_> = (0..5)
            .map(|i| demand(11 + i, ((seed + i) % 5) as u32))
            .collect();
        let one = record(s.clone(), &requests);
        let two = record(s.clone(), &requests);
        assert_eq!(
            one.canonical_json().unwrap().as_bytes(),
            two.canonical_json().unwrap().as_bytes()
        );
        assert_eq!(one.canonical_digest, two.canonical_digest);
        assert_eq!(replay_trace(&one).unwrap(), two.final_state);
        for decision in one.decisions {
            if let ResidencyDecision::Plan(plan) = decision {
                let a = plan.accounting;
                assert_eq!(
                    a.vram_used_bytes + a.vram_reserve_bytes + a.vram_uncommitted_bytes,
                    s.vram_total_bytes
                );
                assert_eq!(
                    a.pinned_ram_used_bytes + a.pinned_ram_uncommitted_bytes,
                    s.pinned_host_ram_budget_bytes
                );
                assert_eq!(a.vram_reserve_bytes, s.vram_reserve_bytes);
                assert!(a.expert_vram_payload_bytes <= a.expert_vram_bytes);
            }
        }
    }
}
