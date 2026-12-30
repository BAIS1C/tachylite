use super::*;

#[derive(Debug, thiserror::Error)]
#[error("the fixture cannot verify a device")]
pub(crate) struct ProbeError;

pub(super) fn verify_device_at(
    _: &str,
    _: i32,
) -> Result<tachylite_backend_api::DeviceCapabilities, ProbeError> {
    Err(ProbeError)
}

#[derive(Default)]
struct Bridge {
    saves_no_bytes: bool,
    prepare_status: i32,
    cached_override: Option<i32>,
    decode_override: Option<i32>,
    trim_status: i32,
    saved: Vec<i32>,
    prepares: Vec<(i32, i32, Vec<i32>)>,
    decodes: Vec<(i32, i32)>,
}

fn session(bridge: &std::cell::UnsafeCell<Bridge>) -> SessionV2 {
    SessionV2 {
        native: bridge.get().cast(),
        info: ModelInfoV2 {
            arch: "qwen4exp".into(),
            kv_precision: "fp16".into(),
            vocab_size: 100,
            context_size: 64,
            max_window: 1,
            drafter_active: false,
            stop_tokens: Vec::new(),
        },
        checkpoint: Vec::new(),
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn tachylite_v2_prepare_chat(
    raw: *mut c_void,
    ids: *const i32,
    count: i32,
    reuse: i32,
    _: i32,
    cuts: *const i32,
    cuts_len: usize,
    cached: *mut i32,
    checkpoint_bytes: *mut usize,
) -> i32 {
    let bridge = unsafe { &mut *raw.cast::<Bridge>() };
    let ids = unsafe { std::slice::from_raw_parts(ids, count as usize) };
    let cuts = unsafe { std::slice::from_raw_parts(cuts, cuts_len) };
    bridge.prepares.push((count, reuse, cuts.to_vec()));

    // The fake models the Rust caller boundary. A separate C++ fixture tests the
    // actual native validation predicate.
    if cuts.iter().any(|cut| !(1..count).contains(cut)) {
        return 1;
    }
    let matched = reuse > 0 && bridge.saved == ids[..reuse as usize];
    bridge.saved = ids.to_vec();
    unsafe {
        *cached = bridge
            .cached_override
            .unwrap_or(if matched { reuse } else { 0 });
        *checkpoint_bytes = usize::from(!bridge.saves_no_bytes && count > 0);
    }
    bridge.prepare_status
}

#[unsafe(no_mangle)]
unsafe extern "C" fn tachylite_v2_decode_step(
    raw: *mut c_void,
    anchor: i32,
    pos: i32,
    _: i32,
    _: *const RawSampleParams,
    out_tokens: *mut i32,
    _: i32,
    out_count: *mut i32,
    offered: *mut i32,
    accepted: *mut i32,
) -> i32 {
    let bridge = unsafe { &mut *raw.cast::<Bridge>() };
    bridge.decodes.push((pos, anchor));
    unsafe {
        *out_tokens = 9;
        *out_count = bridge.decode_override.unwrap_or(1);
        *offered = 0;
        *accepted = 0;
    }
    0
}

#[unsafe(no_mangle)]
unsafe extern "C" fn tachylite_v2_kv_trim(raw: *mut c_void, positions: i64) -> i32 {
    let bridge = unsafe { &mut *raw.cast::<Bridge>() };
    if positions >= 0 && (positions as u64) < bridge.saved.len() as u64 {
        bridge.saved.clear();
    }
    bridge.trim_status
}

#[unsafe(no_mangle)]
unsafe extern "C" fn tachylite_v2_detokenize(
    _: *mut c_void,
    _: *const i32,
    _: usize,
    _: i32,
    _: *mut u8,
    _: usize,
    _: *mut usize,
) -> i32 {
    1
}

const ORIGINAL: &[i32] = &[10, 11, 12, 13];

fn turn(session: &mut SessionV2, ids: &[i32]) -> Result<TurnV2, Error> {
    session.generate_cancellable(ids, 1, &[], SamplingConfigV2::default(), false, |_| true)
}

#[test]
fn identical_or_changed_anchor_reuses_exact_prefix_without_boundary() {
    for anchor in [13, 99] {
        let bridge = std::cell::UnsafeCell::new(Bridge::default());
        let mut session = session(&bridge);
        turn(&mut session, ORIGINAL).unwrap();
        let replay = turn(&mut session, &[10, 11, 12, anchor]);
        assert_eq!(unsafe { &*bridge.get() }.prepares[1], (3, 3, vec![]));
        assert_eq!(replay.unwrap().cached_prompt_tokens, 3);
        assert_eq!(unsafe { &*bridge.get() }.decodes[1], (3, anchor));
    }
}

#[test]
fn extended_diverged_short_empty_and_single_token_prefixes() {
    for (ids, expected, cached) in [
        (&[10, 11, 12, 13, 14][..], (4, 3, vec![3]), 3),
        (&[10, 99, 12, 13][..], (3, 0, vec![]), 0),
        (&[10, 11, 12][..], (2, 0, vec![]), 0),
        (&[10][..], (0, 0, vec![]), 0),
    ] {
        let bridge = std::cell::UnsafeCell::new(Bridge::default());
        let mut session = session(&bridge);
        turn(&mut session, ORIGINAL).unwrap();
        assert!(matches!(
            turn(&mut session, &[]),
            Err(Error::InvalidRequest)
        ));
        assert_eq!(
            turn(&mut session, ids).unwrap().cached_prompt_tokens,
            cached
        );
        assert_eq!(unsafe { &*bridge.get() }.prepares.len(), 2);
        assert_eq!(unsafe { &*bridge.get() }.prepares[1], expected);
        assert_eq!(
            unsafe { &*bridge.get() }.decodes[1],
            (expected.0, *ids.last().unwrap())
        );
    }
}

#[test]
fn mismatched_or_zero_byte_checkpoint_is_cold() {
    for (saved, saves_no_bytes, expected_reuse) in [
        (vec![10, 11], false, 3),
        (vec![10, 99, 12], false, 3),
        (vec![10, 11, 12], true, 0),
    ] {
        let bridge = std::cell::UnsafeCell::new(Bridge {
            saves_no_bytes,
            ..Bridge::default()
        });
        let mut session = session(&bridge);
        turn(&mut session, ORIGINAL).unwrap();
        unsafe { (*bridge.get()).saved = saved };
        let replay = turn(&mut session, ORIGINAL);
        assert_eq!(
            unsafe { &*bridge.get() }.prepares[1],
            (3, expected_reuse, vec![])
        );
        assert_eq!(replay.unwrap().cached_prompt_tokens, 0);
    }
}

#[test]
fn trim_clears_hint_only_when_shortened_or_uncertain() {
    for (positions, status, expected_reuse) in
        [(0, 0, 0), (2, 0, 0), (3, 0, 3), (8, 0, 3), (3, 1, 0)]
    {
        let bridge = std::cell::UnsafeCell::new(Bridge {
            trim_status: status,
            ..Bridge::default()
        });
        let mut session = session(&bridge);
        turn(&mut session, ORIGINAL).unwrap();
        assert_eq!(session.kv_trim(positions).is_ok(), status == 0);
        assert_eq!(session.checkpoint.len(), expected_reuse);
        if expected_reuse == 0 {
            turn(&mut session, &[10, 11, 99]).unwrap();
            assert_eq!(unsafe { &*bridge.get() }.prepares[1], (2, 0, vec![]));
        } else {
            turn(&mut session, ORIGINAL).unwrap();
            assert_eq!(unsafe { &*bridge.get() }.prepares[1], (3, 3, vec![]));
        }
    }
}

#[test]
fn cancellation_preserves_hint_only_before_preparing() {
    for cancel_at in 0..=2 {
        let bridge = std::cell::UnsafeCell::new(Bridge::default());
        let mut session = session(&bridge);
        turn(&mut session, ORIGINAL).unwrap();
        let mut phase = 0;
        let result = session.generate_cancellable(
            &[20, 21, 22, 23],
            1,
            &[],
            SamplingConfigV2::default(),
            false,
            |_| {
                let keep_going = phase != cancel_at;
                phase += 1;
                keep_going
            },
        );
        assert!(matches!(result, Err(Error::Cancelled)));
        assert_eq!(
            unsafe { &*bridge.get() }.prepares.len(),
            if cancel_at == 0 { 1 } else { 2 }
        );
        assert_eq!(
            session.checkpoint.as_slice(),
            if cancel_at == 0 {
                &[10, 11, 12][..]
            } else {
                &[][..]
            }
        );
        let rerun = turn(&mut session, ORIGINAL).unwrap();
        assert_eq!(
            rerun.cached_prompt_tokens,
            if cancel_at == 0 { 3 } else { 0 }
        );
    }
}

#[test]
fn rejects_invalid_returned_prefill_and_decode_counts_without_republishing() {
    for cached in [-1, 1, 2, 4] {
        let bridge = std::cell::UnsafeCell::new(Bridge::default());
        let mut session = session(&bridge);
        turn(&mut session, ORIGINAL).unwrap();
        unsafe { (*bridge.get()).cached_override = Some(cached) };
        assert!(matches!(
            turn(&mut session, &[10, 11, 12, 13, 14]),
            Err(Error::Prefill)
        ));
        assert!(session.checkpoint.is_empty());
    }

    for count in [0, 2] {
        let bridge = std::cell::UnsafeCell::new(Bridge::default());
        let mut session = session(&bridge);
        turn(&mut session, ORIGINAL).unwrap();
        unsafe { (*bridge.get()).decode_override = Some(count) };
        assert!(matches!(
            turn(&mut session, &[10, 11, 12, 13, 14]),
            Err(Error::Decode(4))
        ));
        assert!(session.checkpoint.is_empty());
    }
}

#[test]
fn failed_preparation_leaves_no_reuse_hint() {
    let bridge = std::cell::UnsafeCell::new(Bridge::default());
    let mut session = session(&bridge);
    turn(&mut session, ORIGINAL).unwrap();

    unsafe { (*bridge.get()).prepare_status = 1 };
    assert!(matches!(
        turn(&mut session, &[20, 21, 22, 23]),
        Err(Error::Prefill)
    ));
    assert!(session.checkpoint.is_empty());

    unsafe { (*bridge.get()).prepare_status = 0 };
    assert_eq!(
        turn(&mut session, ORIGINAL).unwrap().cached_prompt_tokens,
        0
    );
    assert_eq!(unsafe { &*bridge.get() }.prepares[2], (3, 0, vec![]));
}

#[test]
fn readiness_uses_confirmed_limits_without_inflating_them() {
    let mut raw = RawModelInfo {
        vocab_size: 100,
        context_size: 64,
        max_window: 1,
        ..RawModelInfo::default()
    };
    raw.arch[0] = b'q' as c_char;
    assert_eq!(
        checked_model_info(&raw, 0, 100, 128).unwrap().context_size,
        64
    );
    assert_eq!(
        checked_model_info(&raw, 0, 100, 32).unwrap().context_size,
        32
    );
    assert!(matches!(
        checked_model_info(&raw, 2, 100, 64),
        Err(Error::Setup(2))
    ));
    assert!(matches!(
        checked_model_info(&raw, 0, 101, 64),
        Err(Error::Setup(1))
    ));
    raw.context_size = 0;
    assert!(matches!(
        checked_model_info(&raw, 0, 100, 64),
        Err(Error::Setup(1))
    ));
    raw.context_size = 64;
    raw.arch.fill(b'q' as c_char);
    assert!(matches!(
        checked_model_info(&raw, 0, 100, 64),
        Err(Error::Setup(1))
    ));
}
