use tachylite_backend_api::*;
use tachylite_core::*;
use tachylite_residency::*;

fn device() -> DeviceCapabilities {
    DeviceCapabilities {
        vendor: DeviceVendor::Nvidia,
        is_local: true,
        compute_major: 12,
        compute_minor: 0,
        cuda_runtime: CudaRuntimeCheck::Verified { major: 13 },
        dedicated_vram_bytes: 96,
    }
}

fn expert(expert: u32) -> ExpertId {
    ExpertId { layer: 0, expert }
}

fn manifest_and_experts() -> (ModelWeightsManifest, Vec<ExpertSpec>) {
    let tensors = [
        ("blk.0.ffn_gate.weight", 40),
        ("experts", 32),
        ("per_layer_token_embd.weight", 4),
    ]
    .into_iter()
    .map(|(name, bytes)| TensorDescriptor {
        name: name.into(),
        shape: vec![1],
        bytes,
    })
    .collect();
    let manifest = ModelWeightsManifest {
        model_id: "qwen4-fixture".into(),
        architecture_id: "qwen4exp".into(),
        container_format: ContainerFormat::BasaltNvfp4,
        total_layers: 1,
        active_experts: 1,
        total_experts: 2,
        hidden_dim: 8,
        head_dim: 1,
        kv_geometry: KvGeometry {
            layers: 1,
            heads: 1,
            key_head_dim: 1,
            value_head_dim: 1,
            fixed_bytes: 0,
        },
        tensors,
        projector: None,
    };
    (
        manifest,
        (0..2)
            .map(|id| ExpertSpec {
                id: expert(id),
                bytes: 16,
            })
            .collect(),
    )
}

fn snapshot() -> ResidencySnapshot {
    let (manifest, experts) = manifest_and_experts();
    let Some(ArchitectureSlot::Active(arch)) =
        ArchitectureRegistry::lookup(&manifest.architecture_id)
    else {
        panic!("fixture architecture not active")
    };
    let model = ModelFootprint::from_manifest(arch, &manifest, experts).unwrap();
    assert_eq!(model.dense_bytes, 40);
    assert_eq!(model.ple_bytes, 4);
    ResidencySnapshot {
        vram_total_bytes: device().dedicated_vram_bytes,
        vram_reserve_bytes: 32,
        pinned_host_ram_budget_bytes: 20,
        target_context_length: 2,
        kv_precision: KvPrecision::Fp16,
        ple_io: PleIoMode::Ram,
        expert_cache_policy: ExpertCachePolicy::Auto,
        model,
        tick: 1,
        active_experts: vec![expert(0)],
        resident_experts: vec![],
        candidate_demand: vec![],
    }
}

fn timings() -> TurnTimings {
    TurnTimings {
        prompt_tokens: 2,
        completion_tokens: 2,
        ttft_ms: Some(3.0),
        first_visible_token_ms: Some(5.0),
        prefill_ms: 2.0,
        decode_ms: 3.0,
        peak_dedicated_vram_bytes: 64,
        pinned_host_ram_bytes: 20,
        shared_gpu_spill_bytes: 0,
        cache_hit_tokens: 1,
    }
}

fn run_turn(trace: &ResidencyTrace) -> (TurnTimings, ResidencyStats) {
    let s = &trace.snapshot;
    let (ResidencyDecision::Plan(initial), ResidencyDecision::Plan(after)) =
        (&trace.decisions[0], &trace.decisions[1])
    else {
        panic!("test fixture did not plan")
    };
    assert_eq!(after.evictions().next().unwrap().id, expert(0));
    assert_eq!(after.promotions().next().unwrap().id, expert(1));
    let stats = |plan: &ResidencyPlan| ResidencyStats {
        dedicated_vram_bytes: plan.accounting.vram_used_bytes,
        pinned_host_ram_bytes: plan.accounting.pinned_ram_used_bytes,
        shared_gpu_spill_bytes: 0,
        resident_vram_experts: plan.accounting.expert_vram_slots_used as u32,
    };
    let transfers: Vec<_> = after
        .evictions()
        .chain(after.promotions())
        .map(|transfer| ExpertSwapRequest {
            transfer: *transfer,
            controls: ParityControls::default(),
        })
        .collect();
    let controls = ParityControls::default();
    let spec = KvAllocationSpec {
        geometry: s.model.kv,
        context_tokens: s.target_context_length,
        precision: s.kv_precision,
    };
    let kv = KvAllocationHandle(1);
    let prefill = PrefillRequest {
        kv,
        tokens: vec![10, 20],
        start_position: 0,
        controls,
    };
    let decode = DecodeStepRequest {
        kv,
        token: 20,
        position: 2,
        controls,
    };
    let draft = DraftSampleRequest {
        kv,
        mode: DraftMode::Mtp,
        candidates: vec![30, 40],
        controls,
    };
    let mut script = vec![
        MockStep::Allocate {
            spec,
            result: Ok((kv, stats(initial))),
        },
        MockStep::Prefill {
            request: prefill.clone(),
            result: Ok(PrefillOutcome {
                processed_tokens: 2,
                timings: timings(),
            }),
        },
    ];
    script.extend(transfers.iter().map(|req| MockStep::Swap {
        request: *req,
        result: Ok(stats(after)),
    }));
    script.extend([
        MockStep::Decode {
            request: decode,
            result: Ok(DecodeStepOutcome {
                token: 30,
                visible: false,
                timings: timings(),
            }),
        },
        MockStep::Draft {
            request: draft.clone(),
            result: Ok(DraftSampleOutcome {
                accepted_tokens: vec![40],
                timings: timings(),
            }),
        },
    ]);
    let mut mock = MockParityBackend::new(device(), script);
    let backend: &mut dyn ComputeBackend = &mut mock;
    assert_eq!(
        evaluate_blackwell_admission(&backend.probe_device().unwrap()),
        AdmissionOutcome::AdmitSm120a
    );
    assert_eq!(backend.allocate_kv(spec), Ok(kv));
    assert_eq!(backend.residency_snapshot(), stats(initial));
    assert_eq!(backend.prefill_chunk(prefill).unwrap().processed_tokens, 2);
    for req in transfers {
        backend.swap_expert(req).unwrap();
    }
    assert!(!backend.decode_step(decode).unwrap().visible);
    let sampled = backend.sample_with_draft(draft).unwrap();
    assert_eq!(sampled.accepted_tokens, vec![40]);
    let residency = backend.residency_snapshot();
    assert_eq!(residency, stats(after));
    assert_eq!(mock.remaining_steps(), 0);
    (sampled.timings, residency)
}

#[test]
fn qwen_manifest_to_residency_trace_to_mock_turn_and_timings() {
    let mut recorder = ResidencyTraceRecorder::new(snapshot());
    recorder.record(ResidencyRequest {
        tick: 2,
        active_experts: vec![expert(1)],
        candidate_demand: vec![expert(1)],
    });
    let trace = recorder.finish().unwrap();
    let json = serde_json::to_vec(&trace).unwrap();
    let restored: ResidencyTrace = serde_json::from_slice(&json).unwrap();
    assert_eq!(replay_trace(&restored).unwrap(), trace.final_state);
    let (measured, stats) = run_turn(&trace);
    let (replayed, replay_stats) = run_turn(&restored);
    assert_eq!(
        serde_json::to_vec(&measured).unwrap(),
        serde_json::to_vec(&replayed).unwrap()
    );
    assert_eq!(measured, timings());
    assert_eq!(stats, replay_stats);
    assert_eq!(
        stats.dedicated_vram_bytes + trace.snapshot.vram_reserve_bytes,
        trace.snapshot.vram_total_bytes
    );
    assert_eq!(stats.shared_gpu_spill_bytes, 0);
}

#[test]
fn manifest_rejects_inconsistent_expert_inventory() {
    let (mut manifest, mut experts) = manifest_and_experts();
    experts[0].bytes -= 1;
    assert_eq!(
        ModelFootprint::from_manifest(&Qwen4MoeArchitecture, &manifest, experts.clone()),
        Err(FootprintError::RoutedBytesMismatch {
            tensor_bytes: 32,
            expert_bytes: 31
        })
    );
    manifest.architecture_id = "gemma4".into();
    assert!(matches!(
        ModelFootprint::from_manifest(&Qwen4MoeArchitecture, &manifest, experts),
        Err(FootprintError::ArchitectureMismatch { .. })
    ));
}

#[test]
fn cancelled_and_quarantined_requests_do_not_consume_a_swap() {
    let req = ExpertSwapRequest {
        transfer: ExpertMove {
            id: expert(0),
            from: Some(ExpertTier::Vram),
            to: Some(ExpertTier::PinnedRam),
        },
        controls: ParityControls::default(),
    };
    let err = BackendError::ExpertSwapFailed {
        detail: "fixture copy failure".into(),
    };
    let mut mock = MockParityBackend::new(
        device(),
        [MockStep::Swap {
            request: req,
            result: Err(err.clone()),
        }],
    );
    assert_eq!(
        mock.swap_expert(ExpertSwapRequest {
            controls: ParityControls {
                cancelled: true,
                ..req.controls
            },
            ..req
        }),
        Err(BackendError::Cancelled)
    );
    let mut quarantine = req;
    quarantine.controls.experiments.learned_recurrent_depth_loop = true;
    let result = mock.swap_expert(quarantine);
    assert_eq!(
        result,
        Err(BackendError::ExperimentQuarantined(ExperimentQuarantined {
            experiment: "learned_recurrent_depth_loop"
        }))
    );
    let wrong = ExpertSwapRequest {
        transfer: ExpertMove {
            id: expert(1),
            ..req.transfer
        },
        ..req
    };
    assert!(matches!(
        mock.swap_expert(wrong),
        Err(BackendError::ScriptMismatch { .. })
    ));
    assert_eq!(mock.remaining_steps(), 1);
    assert_eq!(mock.swap_expert(req), Err(err));
    assert_eq!(mock.remaining_steps(), 0);
    assert_eq!(mock.residency_snapshot(), ResidencyStats::default());
}

#[test]
fn fallback_and_invalid_draft_are_not_faked_as_success() {
    let s = snapshot();
    let spec = KvAllocationSpec {
        geometry: s.model.kv,
        context_tokens: s.target_context_length,
        precision: s.kv_precision,
    };
    let kv = KvAllocationHandle(1);
    let mut mock = MockParityBackend::new(
        DeviceCapabilities {
            compute_major: 8,
            compute_minor: 9,
            ..device()
        },
        [MockStep::Allocate {
            spec,
            result: Ok((kv, ResidencyStats::default())),
        }],
    );
    let reason = FallbackReason::PreBlackwell { major: 8, minor: 9 };
    assert_eq!(
        evaluate_blackwell_admission(&mock.probe_device().unwrap()),
        AdmissionOutcome::FallbackToLlamaCpp { reason }
    );
    assert_eq!(
        mock.allocate_kv(spec),
        Err(BackendError::UnsupportedComputeCapability { reason })
    );
    assert_eq!(
        mock.sample_with_draft(DraftSampleRequest {
            kv,
            mode: DraftMode::Off,
            candidates: vec![],
            controls: ParityControls::default(),
        }),
        Err(BackendError::InvalidDraftState)
    );
    assert_eq!(mock.remaining_steps(), 1);
}
