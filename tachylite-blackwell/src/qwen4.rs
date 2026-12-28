//! In-process Qwen4 generation on the native Blackwell backend.

use std::ffi::{CString, c_char, c_void};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

pub use tachylite_backend_api::TokenTurn as Turn;

type Ready = unsafe extern "C" fn(*mut c_void, *mut c_void, i32) -> i32;
static LOADER_USED: AtomicBool = AtomicBool::new(false);

unsafe extern "C" {
    fn tachylite_qwen4_run(
        argc: i32,
        argv: *mut *mut c_char,
        ready: Ready,
        context: *mut c_void,
    ) -> i32;
    fn tachylite_qwen4_prepare_chat(
        session: *mut c_void,
        ids: *const i32,
        count: i32,
        reuse: i32,
        cache: i32,
        boundaries: *const i32,
        n_boundaries: usize,
        cached: *mut i32,
        checkpoint_bytes: *mut usize,
    ) -> i32;
    fn tachylite_qwen4_decode(session: *mut c_void, token: i32, pos: i32, next: *mut i32) -> i32;
}

#[derive(Clone, Copy, Debug, Default)]
pub enum KvCache {
    #[default]
    Fp16,
    Int8,
    K8V5,
}

impl KvCache {
    pub const fn cli_name(self) -> &'static str {
        match self {
            Self::Fp16 => "fp16",
            Self::Int8 => "int8",
            Self::K8V5 => "k8v5",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Placement<'a> {
    Single { gpu_uuid: &'a str },
    LayerSplit { gpu_uuids: &'a [&'a str] },
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Tuning {
    pub kv: KvCache,
    pub kv_resident_tokens: Option<std::num::NonZeroU32>,
    pub vram_reserve_mib: Option<std::num::NonZeroU32>,
    pub expert_adapt_every: Option<u16>,
}

/// Fixed-policy settings from the managed launch contract.
pub struct ManagedOptions {
    pub prefill: std::num::NonZeroU32,
    pub direct_ple: bool,
    pub expert_cache: Option<std::num::NonZeroU32>,
    pub vram_reserve_mib: Option<std::num::NonZeroU32>,
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Probe(#[from] crate::ProbeError),
    #[error("a readable .basalt pack, prompt and output budget within the context are required")]
    InvalidRequest,
    #[error("prompt contains an invalid token id for this model")]
    InvalidToken,
    #[error("CUDA_VISIBLE_DEVICES must match the distinct requested GPU UUIDs in stage order")]
    UnpinnedDevice,
    #[error("invalid Qwen4 tuning values for this context and placement")]
    InvalidTuning,
    #[error("the native benchmark loads one Qwen4 session per process")]
    LoaderUsed,
    #[error("native Qwen4 setup failed with status {0}")]
    Setup(i32),
    #[error("native Qwen4 prefill failed")]
    Prefill,
    #[error("native Qwen4 decode failed at position {0}")]
    Decode(i32),
    #[error("native Qwen4 request cancelled")]
    Cancelled,
}

#[derive(Clone, Copy)]
pub struct TokenRequest<'a> {
    pub ids: &'a [i32],
    pub output_limit: usize,
    pub stop_tokens: &'a [i32],
}

#[derive(Debug)]
pub struct CachedTurn {
    pub turn: Turn,
    pub cached_prompt_tokens: usize,
    pub checkpoint_bytes: usize,
}

struct Request<F, T> {
    use_session: Option<F>,
    context: i32,
    cache: bool,
    result: Option<std::thread::Result<Result<T, Error>>>,
}

/// A loaded Qwen4 model for serial turns from one caller.
pub struct Session {
    native: *mut c_void,
    vocabulary: i32,
    context: i32,
    cache: bool,
    checkpoint: Vec<i32>,
    history_boundaries: Vec<i32>,
}

impl Session {
    /// Make the next turn read its entire prompt and establish a new checkpoint.
    pub fn clear_prefix(&mut self) {
        self.checkpoint.clear();
        self.history_boundaries.clear();
    }

    pub fn generate(&mut self, request: TokenRequest<'_>) -> Result<CachedTurn, Error> {
        self.generate_chat(request, &[])
    }

    /// Generate from the fully rendered prompt and its previous prefill ends.
    ///
    /// Retain each prior turn's prompt length minus one as a boundary. Supply the
    /// same boundaries when replaying cold so both paths use identical segments.
    pub fn generate_chat(
        &mut self,
        request: TokenRequest<'_>,
        boundaries: &[i32],
    ) -> Result<CachedTurn, Error> {
        self.generate_chat_stream(request, boundaries, |_| {})
    }

    /// Report generated token IDs synchronously, including the stop token.
    pub fn generate_chat_stream(
        &mut self,
        request: TokenRequest<'_>,
        boundaries: &[i32],
        mut on_token: impl FnMut(i32),
    ) -> Result<CachedTurn, Error> {
        self.generate_chat_cancellable(request, boundaries, |token| {
            if let Some(token) = token {
                on_token(token);
            }
            true
        })
    }

    /// A false return cancels before prefill or after the latest decoded token.
    pub fn generate_chat_cancellable(
        &mut self,
        request: TokenRequest<'_>,
        boundaries: &[i32],
        mut continue_turn: impl FnMut(Option<i32>) -> bool,
    ) -> Result<CachedTurn, Error> {
        validate_request(request, self.context)?;
        let end = request.ids.len() as i32 - 1;
        if boundaries.first().is_some_and(|&first| first <= 0)
            || boundaries.last().is_some_and(|&last| last >= end)
            || !boundaries.is_sorted_by(|a, b| a < b)
        {
            return Err(Error::InvalidRequest);
        }
        let reuse = cached_prefix_len(
            request.ids,
            boundaries,
            &self.checkpoint,
            &self.history_boundaries,
        );
        let result = run_turn(&request, self, boundaries, reuse, &mut continue_turn);
        self.clear_prefix();
        if result
            .as_ref()
            .is_ok_and(|outcome| outcome.checkpoint_bytes > 0)
        {
            self.checkpoint.extend_from_slice(request.ids);
            self.history_boundaries.extend_from_slice(boundaries);
        }
        result
    }
}

/// Load a Qwen4 pack in this process and run a single greedy text turn.
pub fn generate(
    model: &Path,
    gpu_uuid: &str,
    context: i32,
    ids: &[i32],
    output_limit: usize,
    stop_tokens: &[i32],
) -> Result<Turn, Error> {
    generate_with_tuning(
        model,
        Placement::Single { gpu_uuid },
        Tuning::default(),
        context,
        ids,
        output_limit,
        stop_tokens,
    )
}

/// Keep one model and checkpoint alive while the caller submits turns.
///
/// Each turn supplies the complete prompt. Chat turns reuse shared token IDs
/// at the preceding prefill boundary. The final input token goes through decode.
/// The session is confined to the loader thread and the lifetime of the callback.
pub fn with_cached_session<T>(
    model: &Path,
    gpu_uuid: &str,
    tuning: Tuning,
    context: i32,
    use_session: impl FnOnce(&mut Session) -> Result<T, Error>,
) -> Result<T, Error> {
    if !matches!(tuning.kv, KvCache::Fp16) || tuning.kv_resident_tokens.is_some() {
        return Err(Error::InvalidTuning);
    }
    with_session(
        model,
        Placement::Single { gpu_uuid },
        tuning,
        context,
        true,
        None,
        use_session,
    )
}

pub fn with_managed_session<T>(
    model: &Path,
    gpu_uuid: &str,
    context: i32,
    options: ManagedOptions,
    use_session: impl FnOnce(&mut Session) -> Result<T, Error>,
) -> Result<T, Error> {
    with_session(
        model,
        Placement::Single { gpu_uuid },
        Tuning {
            vram_reserve_mib: options.vram_reserve_mib,
            ..Tuning::default()
        },
        context,
        false,
        Some(options),
        use_session,
    )
}

/// Load the Qwen4 NVFP4 pack using the requested Blackwell topology and cache policy.
pub fn generate_with_tuning(
    model: &Path,
    placement: Placement<'_>,
    tuning: Tuning,
    context: i32,
    ids: &[i32],
    output_limit: usize,
    stop_tokens: &[i32],
) -> Result<Turn, Error> {
    let request = TokenRequest {
        ids,
        output_limit,
        stop_tokens,
    };
    validate_request(request, context)?;
    with_session(model, placement, tuning, context, false, None, |session| {
        Ok(session.generate(request)?.turn)
    })
}

fn validate_request(turn: TokenRequest<'_>, context: i32) -> Result<(), Error> {
    if turn.ids.is_empty()
        || turn.output_limit == 0
        || i32::try_from(turn.ids.len().saturating_add(turn.output_limit))
            .map_or(true, |total| total > context)
    {
        return Err(Error::InvalidRequest);
    }
    Ok(())
}

fn with_session<F, T>(
    model: &Path,
    placement: Placement<'_>,
    tuning: Tuning,
    context: i32,
    cache: bool,
    managed: Option<ManagedOptions>,
    use_session: F,
) -> Result<T, Error>
where
    F: FnOnce(&mut Session) -> Result<T, Error>,
{
    let path = model.to_str().ok_or(Error::InvalidRequest)?;
    if !model.is_absolute()
        || model.extension().and_then(std::ffi::OsStr::to_str) != Some("basalt")
        || !model.is_file()
        || context <= 1
    {
        return Err(Error::InvalidRequest);
    }
    let single;
    let uuids = match placement {
        Placement::Single { gpu_uuid } => {
            single = [gpu_uuid];
            &single[..]
        }
        Placement::LayerSplit { gpu_uuids } if (2..=8).contains(&gpu_uuids.len()) => gpu_uuids,
        Placement::LayerSplit { .. } => return Err(Error::UnpinnedDevice),
    };
    validate_pin(uuids, std::env::var("CUDA_VISIBLE_DEVICES").ok().as_deref())?;
    let mut extra = tuning_args(tuning, context, uuids.len())?;
    let mut ple = "ram";
    if let Some(options) = managed {
        extra.extend(["--prefill".into(), options.prefill.to_string()]);
        extra.extend(["--adapt-swaps".into(), "0".into()]);
        if let Some(slots) = options.expert_cache {
            extra.extend(["--expert-cache".into(), slots.to_string()]);
        }
        if options.direct_ple {
            ple = "direct";
        }
    }
    let context_arg = context.to_string();
    let mut args = [
        "tachylite",
        "--serve",
        "--model",
        path,
        "--max-context",
        &context_arg,
        "--max-running",
        "1",
        "--spec",
        "0",
        "--kv",
        tuning.kv.cli_name(),
        "--ple-io",
        ple,
    ]
    .into_iter()
    .chain(extra.iter().map(String::as_str))
    .map(|arg| CString::new(arg).map(CString::into_bytes_with_nul))
    .collect::<Result<Vec<_>, _>>()
    .map_err(|_| Error::InvalidRequest)?;
    let mut argv = Vec::with_capacity(args.len() + 1);
    for arg in &mut args {
        argv.push(arg.as_mut_ptr().cast());
    }
    argv.push(std::ptr::null_mut());
    if LOADER_USED.load(Ordering::Acquire) {
        return Err(Error::LoaderUsed);
    }
    for (ordinal, uuid) in uuids.iter().enumerate() {
        crate::cuda::verify_device_at(uuid, ordinal as i32)?;
    }
    if LOADER_USED.swap(true, Ordering::AcqRel) {
        return Err(Error::LoaderUsed);
    }
    let mut request = Request {
        use_session: Some(use_session),
        context,
        cache,
        result: None,
    };
    // The loader invokes `ready` synchronously before it releases the session.
    let code = unsafe {
        tachylite_qwen4_run(
            args.len() as i32,
            argv.as_mut_ptr(),
            ready::<F, T>,
            (&mut request as *mut Request<F, T>).cast(),
        )
    };
    match request.result {
        Some(Ok(Ok(value))) if code == 0 => Ok(value),
        Some(Ok(Err(error))) => Err(error),
        Some(Err(panic)) => std::panic::resume_unwind(panic),
        _ => Err(Error::Setup(code)),
    }
}

fn validate_pin(uuids: &[&str], visible: Option<&str>) -> Result<(), Error> {
    for (index, uuid) in uuids.iter().enumerate() {
        let valid = uuid.len() == 40
            && uuid.starts_with("GPU-")
            && uuid.as_bytes()[4..]
                .iter()
                .enumerate()
                .all(|(offset, byte)| {
                    if matches!(offset, 8 | 13 | 18 | 23) {
                        *byte == b'-'
                    } else {
                        byte.is_ascii_hexdigit()
                    }
                });
        if !valid
            || uuids[..index]
                .iter()
                .any(|prior| prior.eq_ignore_ascii_case(uuid))
        {
            return Err(Error::UnpinnedDevice);
        }
    }
    if visible.is_some_and(|env| env.eq_ignore_ascii_case(&uuids.join(","))) {
        return Ok(());
    }
    Err(Error::UnpinnedDevice)
}

fn tuning_args(tuning: Tuning, context: i32, cards: usize) -> Result<Vec<String>, Error> {
    let mut args = Vec::new();
    if cards > 1 {
        let ordinals = (0..cards)
            .map(|ordinal| ordinal.to_string())
            .collect::<Vec<_>>()
            .join(",");
        args.extend([
            "--gpu-mode".into(),
            "split".into(),
            "--gpu".into(),
            ordinals,
        ]);
    }
    if let Some(tokens) = tuning.kv_resident_tokens {
        if !matches!(tuning.kv, KvCache::K8V5)
            || cards != 1
            || !(20_480..context as u32).contains(&tokens.get())
        {
            return Err(Error::InvalidTuning);
        }
        args.extend(["--kv-resident".into(), tokens.to_string()]);
    }
    if let Some(reserve) = tuning.vram_reserve_mib {
        if reserve.get() > i32::MAX as u32 {
            return Err(Error::InvalidTuning);
        }
        args.extend(["--vram-reserve-mib".into(), reserve.to_string()]);
    }
    if let Some(every) = tuning.expert_adapt_every {
        args.extend([
            "--reproducible".into(),
            "--adapt-every".into(),
            every.to_string(),
        ]);
    }
    Ok(args)
}

unsafe extern "C" fn ready<F, T>(context: *mut c_void, native: *mut c_void, vocabulary: i32) -> i32
where
    F: FnOnce(&mut Session) -> Result<T, Error>,
{
    let request = unsafe { &mut *context.cast::<Request<F, T>>() };
    let Some(use_session) = request.use_session.take() else {
        return 1;
    };
    let mut session = Session {
        native,
        vocabulary,
        context: request.context,
        cache: request.cache,
        checkpoint: Vec::new(),
        history_boundaries: Vec::new(),
    };
    // A user callback must never unwind through the C++ loader.
    let result =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| use_session(&mut session)));
    let code = i32::from(!matches!(&result, Ok(Ok(_))));
    request.result = Some(result);
    code
}

fn cached_prefix_len(
    prompt: &[i32],
    boundaries: &[i32],
    checkpoint_prompt: &[i32],
    history_boundaries: &[i32],
) -> i32 {
    let end = checkpoint_prompt.len().saturating_sub(1) as i32;
    if !prompt.starts_with(checkpoint_prompt) {
        return 0;
    }
    if prompt == checkpoint_prompt && boundaries == history_boundaries {
        return end;
    }
    match boundaries.split_at_checked(history_boundaries.len()) {
        Some((previous, [next, ..])) if previous == history_boundaries && *next == end => end,
        _ => 0,
    }
}

fn run_turn(
    request: &TokenRequest<'_>,
    session: &Session,
    boundaries: &[i32],
    reuse: i32,
    continue_turn: &mut impl FnMut(Option<i32>) -> bool,
) -> Result<CachedTurn, Error> {
    if request
        .ids
        .iter()
        .any(|id| !(0..session.vocabulary).contains(id))
    {
        return Err(Error::InvalidToken);
    }
    if !continue_turn(None) {
        return Err(Error::Cancelled);
    }
    let start = Instant::now();
    let prefix = request.ids.len() - 1;
    let mut cached = 0;
    let mut checkpoint_bytes = 0;
    let status = unsafe {
        tachylite_qwen4_prepare_chat(
            session.native,
            request.ids.as_ptr(),
            prefix as i32,
            reuse,
            i32::from(session.cache),
            boundaries.as_ptr(),
            boundaries.len(),
            &mut cached,
            &mut checkpoint_bytes,
        )
    };
    if status != 0 || !(cached == 0 || cached == reuse) {
        return Err(Error::Prefill);
    }
    if !continue_turn(None) {
        return Err(Error::Cancelled);
    }
    let prefill = start.elapsed();
    let decode_start = Instant::now();
    let mut input = request.ids[prefix];
    let mut tokens = Vec::with_capacity(request.output_limit);
    let mut first_token = Duration::ZERO;
    for pos in prefix..prefix + request.output_limit {
        let mut next = -1;
        let status =
            unsafe { tachylite_qwen4_decode(session.native, input, pos as i32, &mut next) };
        if status != 0 || !(0..session.vocabulary).contains(&next) {
            return Err(Error::Decode(pos as i32));
        }
        if pos == prefix {
            first_token = start.elapsed();
        }
        tokens.push(next);
        if !continue_turn(Some(next)) {
            return Err(Error::Cancelled);
        }
        if request.stop_tokens.contains(&next) {
            break;
        }
        input = next;
    }
    Ok(CachedTurn {
        turn: Turn {
            tokens,
            prefill,
            first_token,
            decode: decode_start.elapsed(),
        },
        cached_prompt_tokens: cached as usize,
        checkpoint_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_hits_require_the_same_tokens_and_prefill_boundaries() {
        let saved = &[1, 2, 3, 4];
        assert_eq!(cached_prefix_len(saved, &[2], saved, &[2]), 3);
        assert_eq!(cached_prefix_len(&[1, 2, 3, 4, 5], &[2, 3], saved, &[2]), 3);
        assert_eq!(cached_prefix_len(&[1, 2, 3, 4, 5], &[1, 3], saved, &[2]), 0);
        assert_eq!(cached_prefix_len(&[1, 2, 3, 4, 5], &[3], saved, &[2]), 0);
        assert_eq!(cached_prefix_len(&[1, 2, 5, 4, 5], &[2, 3], saved, &[2]), 0);
        assert_eq!(cached_prefix_len(&[1, 2], &[], saved, &[2]), 0);
    }

    #[test]
    fn split_keeps_uuid_order_and_rejects_aliases_or_repeats() {
        let a = "GPU-f679838b-5590-b573-0fef-5b8acb8f38d6";
        let b = "GPU-f679838b-5590-b573-0fef-5b8acb8f38d7";
        let visible = format!("{a},{b}");
        assert!(validate_pin(&[a, b], Some(&visible)).is_ok());
        assert!(validate_pin(&[b, a], Some(&visible)).is_err());
        assert!(validate_pin(&[a, a], Some(&format!("{a},{a}"))).is_err());
        assert!(validate_pin(&["0"], Some("0")).is_err());
        assert_eq!(
            tuning_args(Tuning::default(), 33_792, 2).unwrap(),
            ["--gpu-mode", "split", "--gpu", "0,1"]
        );
    }

    #[test]
    fn streamed_cache_requires_k8v5_on_one_device() {
        let mut tuning = Tuning {
            kv_resident_tokens: std::num::NonZeroU32::new(20_480),
            ..Tuning::default()
        };
        assert!(tuning_args(tuning, 33_792, 1).is_err());
        tuning.kv = KvCache::K8V5;
        assert!(tuning_args(tuning, 33_792, 2).is_err());
        assert!(tuning_args(tuning, 20_480, 1).is_err());
        assert_eq!(
            tuning_args(tuning, 33_792, 1).unwrap(),
            ["--kv-resident", "20480"]
        );
    }
}
