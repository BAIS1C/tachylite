//! Multi-model native Blackwell runtime (v2 ABI over Basalt v0.11.0).

#[path = "host_memory.rs"]
mod host_memory;

use std::ffi::{CStr, CString, c_char, c_void};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

pub use crate::v2::{
    CardExpertsV2, DraftModeV2, GpuModeV2, KvPrecisionV2, ModelInfoV2, SamplingConfigV2,
    TACHYLITE_V2_ABI_VERSION, TelemetryV2, TierHitsV2,
};

type ReadyV2 = unsafe extern "C" fn(*mut c_void, *mut c_void, i32) -> i32;
static LOADER_USED: AtomicBool = AtomicBool::new(false);

#[repr(C)]
struct RawModelInfo {
    arch: [c_char; 64],
    kv_precision: [c_char; 32],
    vocab_size: i32,
    context_size: i32,
    max_window: i32,
    drafter_active: i32,
    stop_tokens: [i32; 8],
    n_stop_tokens: i32,
}

impl Default for RawModelInfo {
    fn default() -> Self {
        Self {
            arch: [0; 64],
            kv_precision: [0; 32],
            vocab_size: 0,
            context_size: 0,
            max_window: 0,
            drafter_active: 0,
            stop_tokens: [0; 8],
            n_stop_tokens: 0,
        }
    }
}

#[repr(C)]
struct RawChatMessage {
    role: *const c_char,
    content: *const c_char,
    reasoning_content: *const c_char,
    tool_calls_json: *const c_char,
}

#[repr(C)]
struct RawSampleParams {
    temperature: f32,
    top_p: f32,
    min_p: f32,
    top_k: i32,
    seed: u64,
    counter: u64,
    greedy: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RawCardExperts {
    device: i32,
    slots: i64,
    bytes: u64,
}

#[repr(C)]
#[derive(Default)]
struct RawTelemetry {
    kv_bytes: i64,
    elastic_kv_ceiling: i64,
    off_card_expert_share: f64,
    expert_hits: i64,
    expert_lookups: i64,
    expert_offloaded: i64,
    expert_files: i64,
    n_cards: i32,
    max_window: i32,
    drafter_active: i32,
    cards: [RawCardExperts; 8],
}

unsafe extern "C" {
    fn tachylite_v2_abi_version() -> i32;
    fn tachylite_v2_run(
        argc: i32,
        argv: *mut *mut c_char,
        ready: ReadyV2,
        context: *mut c_void,
    ) -> i32;
    fn tachylite_v2_model_info(session: *mut c_void, out_info: *mut RawModelInfo) -> i32;
    fn tachylite_v2_format_chat(
        session: *mut c_void,
        messages: *const RawChatMessage,
        n_messages: usize,
        tools_json: *const c_char,
        enable_thinking: i32,
        out_ids: *mut i32,
        out_cap: usize,
        out_len: *mut usize,
    ) -> i32;
    fn tachylite_v2_encode_text(
        session: *mut c_void,
        text: *const c_char,
        allow_special: i32,
        out_ids: *mut i32,
        out_cap: usize,
        out_len: *mut usize,
    ) -> i32;
    fn tachylite_v2_detokenize(
        session: *mut c_void,
        tokens: *const i32,
        n_tokens: usize,
        include_special: i32,
        out_buf: *mut u8,
        out_cap: usize,
        out_len: *mut usize,
    ) -> i32;
    fn tachylite_v2_prepare_chat(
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
    fn tachylite_v2_decode_step(
        session: *mut c_void,
        anchor: i32,
        pos: i32,
        use_draft: i32,
        sampling: *const RawSampleParams,
        out_tokens: *mut i32,
        out_cap: i32,
        out_count: *mut i32,
        out_draft_offered: *mut i32,
        out_draft_accepted: *mut i32,
    ) -> i32;
    fn tachylite_v2_kv_trim(session: *mut c_void, positions: i64) -> i32;
    fn tachylite_v2_set_vram_reserve(session: *mut c_void, mib: i64, out_slots: *mut i64) -> i32;
    fn tachylite_v2_set_low_memory(session: *mut c_void, low: i32, out_slots: *mut i64) -> i32;
    fn tachylite_v2_telemetry(session: *mut c_void, out_stats: *mut RawTelemetry) -> i32;
}

#[derive(Clone, Debug)]
pub struct ManagedOptionsV2 {
    pub prefill: Option<std::num::NonZeroU32>,
    pub direct_ple: bool,
    pub kv: KvPrecisionV2,
    pub draft_mode: DraftModeV2,
    pub spec: Option<u32>,
    pub expert_cache: Option<std::num::NonZeroU32>,
    pub vram_reserve_mib: Option<std::num::NonZeroU32>,
    /// When omitted on Windows, DeepSeek 4.1 includes a host commit allowance
    /// for device allocations. An explicit MiB value always passes through.
    pub ram_reserve_mib: Option<std::num::NonZeroU32>,
    pub gpu_mode: GpuModeV2,
}

#[derive(Clone, Debug)]
pub struct ChatMessageV2 {
    pub role: String,
    pub content: String,
    pub reasoning_content: Option<String>,
    pub tool_calls_json: Option<String>,
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Probe(#[from] ProbeError),
    #[error("native ABI version mismatch: expected {expected}, found {found}")]
    AbiMismatch { expected: i32, found: i32 },
    #[error("a readable .basalt pack, prompt and output budget within the context are required")]
    InvalidRequest,
    #[error("prompt contains an invalid token id for this model")]
    InvalidToken,
    #[error("CUDA_VISIBLE_DEVICES must match the requested GPU UUIDs")]
    UnpinnedDevice,
    #[error("the native runtime loads one session per process")]
    LoaderUsed,
    #[error("native setup failed with status {0}")]
    Setup(i32),
    #[error("native prefill failed")]
    Prefill,
    #[error("native decode failed at position {0}")]
    Decode(i32),
    #[error("native operation failed with status {0}")]
    Operation(i32),
    #[error("native request cancelled")]
    Cancelled,
}

#[derive(Debug)]
pub struct TurnV2 {
    pub tokens: Vec<i32>,
    pub prefill: Duration,
    pub first_token: Duration,
    pub decode: Duration,
    pub cached_prompt_tokens: usize,
    pub checkpoint_bytes: usize,
    pub draft_offered: usize,
    pub draft_accepted: usize,
}

struct Request<F, T> {
    use_session: Option<F>,
    context: i32,
    result: Option<std::thread::Result<Result<T, Error>>>,
}

pub struct SessionV2 {
    native: *mut c_void,
    info: ModelInfoV2,
    checkpoint: Vec<i32>,
}

impl SessionV2 {
    pub fn info(&self) -> &ModelInfoV2 {
        &self.info
    }

    pub fn clear_prefix(&mut self) {
        self.checkpoint.clear();
    }

    pub fn format_chat(
        &self,
        messages: &[ChatMessageV2],
        tools_json: Option<&str>,
        enable_thinking: bool,
    ) -> Result<Vec<i32>, Error> {
        let mut owned = Vec::with_capacity(messages.len() * 4);
        let mut raw_msgs = Vec::with_capacity(messages.len());
        for m in messages {
            let role = CString::new(m.role.as_str()).map_err(|_| Error::InvalidRequest)?;
            let content = CString::new(m.content.as_str()).map_err(|_| Error::InvalidRequest)?;
            let reasoning = match m.reasoning_content.as_deref() {
                Some(s) => {
                    let cs = CString::new(s).map_err(|_| Error::InvalidRequest)?;
                    let ptr = cs.as_ptr();
                    owned.push(cs);
                    ptr
                }
                None => std::ptr::null(),
            };
            let tool_calls = match m.tool_calls_json.as_deref() {
                Some(s) => {
                    let cs = CString::new(s).map_err(|_| Error::InvalidRequest)?;
                    let ptr = cs.as_ptr();
                    owned.push(cs);
                    ptr
                }
                None => std::ptr::null(),
            };
            raw_msgs.push(RawChatMessage {
                role: role.as_ptr(),
                content: content.as_ptr(),
                reasoning_content: reasoning,
                tool_calls_json: tool_calls,
            });
            owned.push(role);
            owned.push(content);
        }
        let tools_c = match tools_json {
            Some(s) => Some(CString::new(s).map_err(|_| Error::InvalidRequest)?),
            None => None,
        };
        let tools_ptr = tools_c.as_ref().map_or(std::ptr::null(), |c| c.as_ptr());

        let mut cap = 4096usize;
        loop {
            let mut buf = vec![0i32; cap];
            let mut needed = 0usize;
            let rc = unsafe {
                tachylite_v2_format_chat(
                    self.native,
                    raw_msgs.as_ptr(),
                    raw_msgs.len(),
                    tools_ptr,
                    i32::from(enable_thinking),
                    buf.as_mut_ptr(),
                    buf.len(),
                    &mut needed,
                )
            };
            if rc == 0 {
                buf.truncate(needed);
                return Ok(buf);
            }
            if rc == 2 && needed > cap {
                cap = needed;
                continue;
            }
            return Err(Error::Operation(rc));
        }
    }

    pub fn encode_text(&self, text: &str, allow_special: bool) -> Result<Vec<i32>, Error> {
        let text_c = CString::new(text).map_err(|_| Error::InvalidRequest)?;
        let mut cap = text.len().max(256);
        loop {
            let mut buf = vec![0i32; cap];
            let mut needed = 0usize;
            let rc = unsafe {
                tachylite_v2_encode_text(
                    self.native,
                    text_c.as_ptr(),
                    i32::from(allow_special),
                    buf.as_mut_ptr(),
                    buf.len(),
                    &mut needed,
                )
            };
            if rc == 0 {
                buf.truncate(needed);
                return Ok(buf);
            }
            if rc == 2 && needed > cap {
                cap = needed;
                continue;
            }
            return Err(Error::Operation(rc));
        }
    }

    fn detokenize_raw(
        native: *mut c_void,
        tokens: &[i32],
        include_special: bool,
    ) -> Result<String, Error> {
        let mut cap = tokens.len().saturating_mul(8).max(64);
        loop {
            let mut buf = vec![0u8; cap];
            let mut needed = 0usize;
            let rc = unsafe {
                tachylite_v2_detokenize(
                    native,
                    tokens.as_ptr(),
                    tokens.len(),
                    i32::from(include_special),
                    buf.as_mut_ptr(),
                    buf.len(),
                    &mut needed,
                )
            };
            if rc == 0 {
                buf.truncate(needed);
                return Ok(String::from_utf8_lossy(&buf).into_owned());
            }
            if rc == 2 && needed > cap {
                cap = needed;
                continue;
            }
            return Err(Error::Operation(rc));
        }
    }

    pub fn detokenize(&self, tokens: &[i32], include_special: bool) -> Result<String, Error> {
        Self::detokenize_raw(self.native, tokens, include_special)
    }

    pub fn generate_cancellable(
        &mut self,
        ids: &[i32],
        output_limit: usize,
        stop_tokens: &[i32],
        sampling: SamplingConfigV2,
        use_draft: bool,
        mut continue_turn: impl FnMut(Option<i32>) -> bool,
    ) -> Result<TurnV2, Error> {
        self.generate_cancellable_inner(
            ids,
            output_limit,
            stop_tokens,
            sampling,
            use_draft,
            false,
            |tok, _| continue_turn(tok),
        )
    }

    pub fn generate_cancellable_text(
        &mut self,
        ids: &[i32],
        output_limit: usize,
        stop_tokens: &[i32],
        sampling: SamplingConfigV2,
        use_draft: bool,
        continue_turn: impl FnMut(Option<i32>, &str) -> bool,
    ) -> Result<TurnV2, Error> {
        self.generate_cancellable_inner(
            ids,
            output_limit,
            stop_tokens,
            sampling,
            use_draft,
            true,
            continue_turn,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_cancellable_inner(
        &mut self,
        ids: &[i32],
        output_limit: usize,
        stop_tokens: &[i32],
        sampling: SamplingConfigV2,
        use_draft: bool,
        emit_text: bool,
        mut continue_turn: impl FnMut(Option<i32>, &str) -> bool,
    ) -> Result<TurnV2, Error> {
        if ids.is_empty()
            || output_limit == 0
            || i32::try_from(ids.len().saturating_add(output_limit))
                .map_or(true, |total| total > self.info.context_size)
        {
            return Err(Error::InvalidRequest);
        }
        if ids.iter().any(|id| !(0..self.info.vocab_size).contains(id)) {
            return Err(Error::InvalidToken);
        }
        sampling.validate().map_err(|_| Error::InvalidRequest)?;
        if !continue_turn(None, "") {
            return Err(Error::Cancelled);
        }

        let prefix = ids.len() - 1;
        let reuse = if ids.starts_with(&self.checkpoint) && self.checkpoint.len() <= prefix {
            self.checkpoint.len() as i32
        } else {
            0
        };
        let cut = [reuse];
        let boundaries = if reuse > 0 && (reuse as usize) < prefix {
            &cut[..]
        } else {
            &[]
        };
        // Preparing may replace the native checkpoint. Publish a new hint only
        // after the turn succeeds, including all cancellation checks.
        self.checkpoint.clear();
        let start = Instant::now();
        let mut cached = 0i32;
        let mut checkpoint_bytes = 0usize;
        let status = unsafe {
            tachylite_v2_prepare_chat(
                self.native,
                ids.as_ptr(),
                prefix as i32,
                reuse,
                1,
                boundaries.as_ptr(),
                boundaries.len(),
                &mut cached,
                &mut checkpoint_bytes,
            )
        };
        if status != 0 || !(cached == 0 || cached == reuse) {
            return Err(Error::Prefill);
        }
        if !continue_turn(None, "") {
            return Err(Error::Cancelled);
        }
        let prefill = start.elapsed();
        let decode_start = Instant::now();

        let max_win = self.info.max_window.max(1) as usize;
        let mut step_buf = vec![0i32; max_win];
        let mut tokens = Vec::with_capacity(output_limit);
        let mut first_token = Duration::ZERO;
        let mut anchor = ids[prefix];
        let mut pos = prefix as i32;
        let mut counter = sampling.counter;
        let mut draft_offered = 0usize;
        let mut draft_accepted = 0usize;

        while tokens.len() < output_limit {
            let raw_sp = RawSampleParams {
                temperature: sampling.temperature,
                top_p: sampling.top_p,
                min_p: sampling.min_p,
                top_k: sampling.top_k,
                seed: sampling.seed,
                counter,
                greedy: i32::from(sampling.is_greedy()),
            };
            let mut count = 0i32;
            let mut offered = 0i32;
            let mut accepted = 0i32;
            let rc = unsafe {
                tachylite_v2_decode_step(
                    self.native,
                    anchor,
                    pos,
                    i32::from(use_draft && self.info.drafter_active),
                    &raw_sp,
                    step_buf.as_mut_ptr(),
                    max_win as i32,
                    &mut count,
                    &mut offered,
                    &mut accepted,
                )
            };
            if rc != 0 || !(1..=max_win as i32).contains(&count) {
                return Err(Error::Decode(pos));
            }
            draft_offered += offered.max(0) as usize;
            draft_accepted += accepted.max(0) as usize;

            let mut stopped = false;
            for &tok in &step_buf[..count as usize] {
                if !(0..self.info.vocab_size).contains(&tok) {
                    return Err(Error::Decode(pos));
                }
                if tokens.is_empty() {
                    first_token = start.elapsed();
                }
                tokens.push(tok);
                counter += 1;
                pos += 1;
                anchor = tok;
                let piece = if emit_text && !stop_tokens.contains(&tok) {
                    let plain =
                        Self::detokenize_raw(self.native, &[tok], false).unwrap_or_default();
                    if plain.is_empty() && self.info.arch == "museglimmer" {
                        let special =
                            Self::detokenize_raw(self.native, &[tok], true).unwrap_or_default();
                        if !special.is_empty() {
                            format!("{}{}", crate::v2::SPECIAL_TOKEN_MARK, special)
                        } else {
                            String::new()
                        }
                    } else {
                        plain
                    }
                } else {
                    String::new()
                };
                if !continue_turn(Some(tok), &piece) {
                    return Err(Error::Cancelled);
                }
                if stop_tokens.contains(&tok) || tokens.len() >= output_limit {
                    stopped = true;
                    break;
                }
            }
            if stopped {
                break;
            }
        }

        if checkpoint_bytes > 0 && prefix > 0 {
            self.checkpoint = ids[..prefix].to_vec();
        }

        Ok(TurnV2 {
            tokens,
            prefill,
            first_token,
            decode: decode_start.elapsed(),
            cached_prompt_tokens: cached as usize,
            checkpoint_bytes,
            draft_offered,
            draft_accepted,
        })
    }

    pub fn kv_trim(&mut self, positions: i64) -> Result<(), Error> {
        if positions < 0 {
            return Err(Error::Operation(1));
        }
        let checkpoint = std::mem::take(&mut self.checkpoint);
        let rc = unsafe { tachylite_v2_kv_trim(self.native, positions) };
        if rc != 0 {
            return Err(Error::Operation(rc));
        }
        if positions as u64 >= checkpoint.len() as u64 {
            self.checkpoint = checkpoint;
        }
        Ok(())
    }

    pub fn set_vram_reserve(&mut self, mib: i64) -> Result<i64, Error> {
        let mut slots = -1i64;
        let rc = unsafe { tachylite_v2_set_vram_reserve(self.native, mib, &mut slots) };
        if rc != 0 {
            return Err(Error::Operation(rc));
        }
        Ok(slots)
    }

    pub fn set_low_memory(&mut self, low: bool) -> Result<i64, Error> {
        let mut slots = -1i64;
        let rc = unsafe { tachylite_v2_set_low_memory(self.native, i32::from(low), &mut slots) };
        if rc != 0 {
            return Err(Error::Operation(rc));
        }
        Ok(slots)
    }

    pub fn telemetry(&self) -> Result<TelemetryV2, Error> {
        let mut raw = RawTelemetry::default();
        let rc = unsafe { tachylite_v2_telemetry(self.native, &mut raw) };
        if rc != 0 {
            return Err(Error::Operation(rc));
        }
        let n_cards = (raw.n_cards.max(0) as usize).min(raw.cards.len());
        let experts_by_card = raw.cards[..n_cards]
            .iter()
            .map(|c| CardExpertsV2 {
                device: c.device,
                slots: c.slots,
                bytes: c.bytes,
            })
            .collect();
        let gpu = raw.expert_hits;
        let ssd = raw.expert_files;
        let ram = raw
            .expert_lookups
            .saturating_sub(gpu)
            .saturating_sub(ssd)
            .max(0);
        Ok(TelemetryV2 {
            arch: self.info.arch.clone(),
            context_size: self.info.context_size,
            kv_precision: self.info.kv_precision.clone(),
            kv_bytes: raw.kv_bytes,
            elastic_kv_ceiling: raw.elastic_kv_ceiling,
            experts_by_card,
            off_card_expert_share: raw.off_card_expert_share,
            tier_hits: TierHitsV2 { gpu, ram, ssd },
            drafter_active: raw.drafter_active != 0,
            max_window: raw.max_window,
        })
    }
}

/// Launch flags only some model families accept. The engine refuses to start on one it does not know:
/// DeepSeek stopped on `--prefill`, which only the Qwen 4 adapter parses (Basalt v0.11.0,
/// `include/basalt/model/flag_table.inc`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FamilyFlags {
    /// GLM 5 Next holds one cache format and stops on `--kv`.
    kv: bool,
    prefill: bool,
    ple_io: bool,
    drafter: bool,
    deepseek41: bool,
}

impl FamilyFlags {
    fn for_model(model: &Path) -> Self {
        Self::for_architecture(pack_architecture(model).as_deref().unwrap_or("qwen4exp"))
    }

    fn for_architecture(architecture: &str) -> Self {
        // Packs made from a GGUF keep that file's spelling (`glm5-next`, `hy4-flash`).
        let family = architecture.replace(['-', '_'], "");
        let qwen4 = family == "qwen4exp";
        Self {
            kv: family != "glm5next",
            prefill: qwen4,
            ple_io: qwen4 || matches!(family.as_str(), "deepseek41" | "hy4flash"),
            drafter: qwen4,
            deepseek41: family == "deepseek41",
        }
    }
}

/// `general.architecture` from the pack's `meta` section, without touching any weights.
fn pack_architecture(model: &Path) -> Option<String> {
    use std::io::{Read, Seek, SeekFrom};
    const KEY: &[u8] = b"\"general.architecture\"";
    let mut file = std::fs::File::open(model).ok()?;
    let mut header = [0_u8; 64];
    file.read_exact(&mut header).ok()?;
    if &header[..8] != b"BASALTMF" {
        return None;
    }
    let sections = u32::from_le_bytes(header[12..16].try_into().ok()?).min(511);
    for _ in 0..sections {
        let mut entry = [0_u8; 128];
        file.read_exact(&mut entry).ok()?;
        if entry[..64].split(|byte| *byte == 0).next() != Some(b"meta") {
            continue;
        }
        let offset = u64::from_le_bytes(entry[64..72].try_into().ok()?);
        let length = u64::from_le_bytes(entry[72..80].try_into().ok()?).min(16 * 1024 * 1024);
        let mut meta = Vec::new();
        file.seek(SeekFrom::Start(offset)).ok()?;
        file.take(length).read_to_end(&mut meta).ok()?;
        let at = meta.windows(KEY.len()).position(|window| window == KEY)? + KEY.len();
        let mut quoted = meta.get(at..)?.splitn(3, |byte| *byte == b'"');
        quoted.next()?;
        return String::from_utf8(quoted.next()?.to_vec()).ok();
    }
    None
}

pub fn with_session<F, T>(
    model: &Path,
    gpu_uuids: &[&str],
    context: i32,
    options: &ManagedOptionsV2,
    use_session: F,
) -> Result<T, Error>
where
    F: FnOnce(&mut SessionV2) -> Result<T, Error>,
{
    let abi = unsafe { tachylite_v2_abi_version() };
    if abi != TACHYLITE_V2_ABI_VERSION {
        return Err(Error::AbiMismatch {
            expected: TACHYLITE_V2_ABI_VERSION,
            found: abi,
        });
    }
    let path = model.to_str().ok_or(Error::InvalidRequest)?;
    if !model.is_absolute()
        || model.extension().and_then(std::ffi::OsStr::to_str) != Some("basalt")
        || !model.is_file()
        || context <= 1
        || gpu_uuids.is_empty()
    {
        return Err(Error::InvalidRequest);
    }

    let visible = std::env::var("CUDA_VISIBLE_DEVICES").ok();
    if visible
        .as_deref()
        .is_none_or(|env| !env.eq_ignore_ascii_case(&gpu_uuids.join(",")))
    {
        return Err(Error::UnpinnedDevice);
    }
    let mut gpu_bytes = 0u64;
    for (ordinal, uuid) in gpu_uuids.iter().enumerate() {
        let device = verify_device_at(uuid, ordinal as i32)?;
        gpu_bytes = gpu_bytes.saturating_add(device.dedicated_vram_bytes);
    }

    if LOADER_USED.swap(true, Ordering::AcqRel) {
        return Err(Error::LoaderUsed);
    }

    let mut args_owned: Vec<String> = vec![
        "tachylite".into(),
        "--serve".into(),
        "--model".into(),
        path.into(),
        "--max-context".into(),
        context.to_string(),
        "--max-running".into(),
        "1".into(),
    ];
    let family = FamilyFlags::for_model(model);
    if family.kv {
        args_owned.extend(["--kv".into(), options.kv.cli_name().into()]);
    }
    if family.ple_io {
        args_owned.extend([
            "--ple-io".into(),
            if options.direct_ple { "direct" } else { "ram" }.into(),
        ]);
    }
    if let Some(prefill) = options.prefill.filter(|_| family.prefill) {
        args_owned.extend(["--prefill".into(), prefill.to_string()]);
    }
    if let Some(slots) = options.expert_cache {
        args_owned.extend(["--expert-cache".into(), slots.to_string()]);
    }
    if let Some(reserve) = options.vram_reserve_mib {
        args_owned.extend(["--vram-reserve-mib".into(), reserve.to_string()]);
    }
    if let Some(ram_reserve) =
        host_memory::select(options.ram_reserve_mib, family.deepseek41, gpu_bytes)
    {
        args_owned.extend(["--ram-reserve-mib".into(), ram_reserve.to_string()]);
    }
    if let Some(spec) = options.spec {
        args_owned.extend(["--spec".into(), spec.to_string()]);
    } else {
        match options.draft_mode {
            DraftModeV2::Off => args_owned.extend(["--spec".into(), "0".into()]),
            DraftModeV2::Auto => {}
            DraftModeV2::Mtp if family.drafter => {
                args_owned.extend(["--drafter".into(), "mtp".into()])
            }
            DraftModeV2::Dspark => {}
            DraftModeV2::Dflash2 if family.drafter => {
                args_owned.extend(["--drafter".into(), "dflash2".into()])
            }
            // The other families pick the drafter inside their own pack.
            DraftModeV2::Mtp | DraftModeV2::Dflash2 => {}
        }
    }
    match options.gpu_mode {
        GpuModeV2::Single => {}
        GpuModeV2::Peer | GpuModeV2::Split => {
            let ordinals = (0..gpu_uuids.len())
                .map(|i| i.to_string())
                .collect::<Vec<_>>()
                .join(",");
            args_owned.extend([
                "--gpu-mode".into(),
                options.gpu_mode.cli_name().into(),
                "--gpu".into(),
                ordinals,
            ]);
        }
    }

    let mut c_args = args_owned
        .into_iter()
        .map(|s| CString::new(s).map(CString::into_bytes_with_nul))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| Error::InvalidRequest)?;
    let mut argv = Vec::with_capacity(c_args.len() + 1);
    for arg in &mut c_args {
        argv.push(arg.as_mut_ptr().cast());
    }
    argv.push(std::ptr::null_mut());

    let mut request = Request {
        use_session: Some(use_session),
        context,
        result: None,
    };
    let code = unsafe {
        tachylite_v2_run(
            c_args.len() as i32,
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

fn checked_model_info(
    raw: &RawModelInfo,
    status: i32,
    vocabulary: i32,
    admitted_context: i32,
) -> Result<ModelInfoV2, Error> {
    if status != 0 {
        return Err(Error::Setup(status));
    }
    if vocabulary <= 0
        || raw.vocab_size != vocabulary
        || raw.context_size <= 1
        || admitted_context <= 1
        || raw.max_window <= 0
        || raw.arch[0] == 0
        || !raw.arch.contains(&0)
        || !raw.kv_precision.contains(&0)
    {
        return Err(Error::Setup(1));
    }
    let arch = unsafe { CStr::from_ptr(raw.arch.as_ptr()) };
    let kv_precision = unsafe { CStr::from_ptr(raw.kv_precision.as_ptr()) };
    let n_stop = (raw.n_stop_tokens.max(0) as usize).min(raw.stop_tokens.len());
    Ok(ModelInfoV2 {
        arch: arch.to_string_lossy().into_owned(),
        kv_precision: kv_precision.to_string_lossy().into_owned(),
        vocab_size: vocabulary,
        context_size: raw.context_size.min(admitted_context),
        max_window: raw.max_window,
        drafter_active: raw.drafter_active != 0,
        stop_tokens: raw.stop_tokens[..n_stop].to_vec(),
    })
}

unsafe extern "C" fn ready<F, T>(context: *mut c_void, native: *mut c_void, vocabulary: i32) -> i32
where
    F: FnOnce(&mut SessionV2) -> Result<T, Error>,
{
    let request = unsafe { &mut *context.cast::<Request<F, T>>() };
    let Some(use_session) = request.use_session.take() else {
        return 1;
    };
    let mut raw_info = RawModelInfo::default();
    let info_rc = unsafe { tachylite_v2_model_info(native, &mut raw_info) };
    let info = match checked_model_info(&raw_info, info_rc, vocabulary, request.context) {
        Ok(info) => info,
        Err(error) => {
            request.result = Some(Ok(Err(error)));
            return 1;
        }
    };
    let mut session = SessionV2 {
        native,
        info,
        checkpoint: Vec::new(),
    };
    let result =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| use_session(&mut session)));
    let code = i32::from(!matches!(&result, Ok(Ok(_))));
    request.result = Some(result);
    code
}

#[cfg(all(test, not(feature = "native-v2")))]
#[path = "native_v2_tests.rs"]
mod prefix_tests;

#[cfg(all(test, not(feature = "native-v2")))]
use prefix_tests::{ProbeError, verify_device_at};

#[cfg(feature = "native-v2")]
use crate::{ProbeError, cuda::verify_device_at};

#[cfg(all(test, feature = "native-v2"))]
mod family_flag_tests {
    use super::*;

    #[test]
    fn each_family_gets_only_the_flags_its_engine_parses() {
        let dir = std::env::temp_dir().join(format!("tachylite-family-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (architecture, kv, prefill, ple_io) in [
            ("qwen4exp", true, true, true),
            ("deepseek41", true, false, true),
            ("inkling2", true, false, false),
            ("museglimmer", true, false, false),
            ("glm5-next", false, false, false),
            ("hy4-flash", true, false, true),
        ] {
            let meta = format!("{{\"gguf_kv\": {{\"general.architecture\": \"{architecture}\"}}}}");
            let mut bytes = vec![0_u8; 4096];
            bytes[..8].copy_from_slice(b"BASALTMF");
            bytes[12..16].copy_from_slice(&1_u32.to_le_bytes());
            bytes[64..68].copy_from_slice(b"meta");
            bytes[128..136].copy_from_slice(&4096_u64.to_le_bytes());
            bytes[136..144].copy_from_slice(&(meta.len() as u64).to_le_bytes());
            bytes.extend(meta.bytes());
            let path = dir.join(format!("{architecture}.basalt"));
            std::fs::write(&path, bytes).unwrap();
            assert_eq!(pack_architecture(&path).as_deref(), Some(architecture));
            let flags = FamilyFlags::for_model(&path);
            assert_eq!(flags.deepseek41, architecture == "deepseek41");
            assert_eq!(
                (flags.kv, flags.prefill, flags.ple_io),
                (kv, prefill, ple_io),
                "{architecture}"
            );
        }
        let _ = std::fs::remove_dir_all(dir);
    }
}
