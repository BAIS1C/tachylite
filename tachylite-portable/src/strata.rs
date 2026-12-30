//! Pure-Rust driver and wire protocol for the unmodified `strata-v0.2.42` (`strata --serve`) engine.

mod transport;

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::PathBuf;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

use transport::{POLL_INTERVAL, PipeTransport, poll_exit};

#[derive(Debug, thiserror::Error)]
pub enum StrataError {
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error("strata wire protocol error: {0}")]
    Protocol(String),
    #[error("strata engine error: {0}")]
    EngineError(String),
    #[error("invalid strata command: {0}")]
    InvalidCommand(String),
    #[error("failed to launch strata process: {0}")]
    LaunchFailed(String),
    #[error("strata operation timed out waiting for {0}")]
    Timeout(&'static str),
    #[error("strata operation cancelled")]
    Cancelled,
    #[error("strata session has been retired")]
    Retired,
    #[error("strata startup failed: {source} (cleanup: {cleanup:?})")]
    Startup {
        source: Box<StrataError>,
        cleanup: StrataCleanup,
    },
    #[error("strata child exited unsuccessfully: {0}")]
    ExitFailed(ExitStatus),
    #[error("strata child exit remains unconfirmed")]
    CleanupUnconfirmed,
}

/// Select the launch and wire contract for a known Strata executable.
///
/// The v0.2.42 tag contains engine 0.1.94. Main and Muse are separate
/// executable entry points even when built from the same source revision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StrataDialect {
    /// Compatibility with the original Tachylite key/value wire contract.
    Legacy,
    /// The main Strata generator built from the v0.2.42 source tag.
    V0242Main,
    /// The Muse-Glimmer generator built from the v0.2.42 source tag.
    V0242Muse,
}

impl StrataDialect {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Legacy => "legacy",
            Self::V0242Main => "v0.2.42-main",
            Self::V0242Muse => "v0.2.42-muse",
        }
    }

    /// Validate a top-k request value. Zero means the caller omits the wire option.
    pub const fn supports_top_k(self, top_k: u32) -> bool {
        match self {
            Self::Legacy => true,
            Self::V0242Main => top_k <= 64,
            Self::V0242Muse => top_k <= i32::MAX as u32,
        }
    }

    pub const fn supports_vram_query(self) -> bool {
        matches!(self, Self::Legacy)
    }

    /// Whether the dialect has an explicit reserve command.
    ///
    /// The main engine also has to report an enabled elastic cache on startup.
    pub const fn supports_vram_reserve(self) -> bool {
        !matches!(self, Self::V0242Muse)
    }
}

/// Capabilities reported by `strata --serve` on its initial `READY` handshake line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StrataReady {
    pub max_context: u32,
    pub can_stop: bool,
    pub can_hold: bool,
    pub can_hold_batch: bool,
    pub multi_slots: u32,
}

/// Sampling parameters for a `GEN` command.
///
/// `temperature` is omitted on the wire when `None` or `<= 0.0` (matching Strata's greedy default).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct StrataSampling {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<u32>,
    pub seed: Option<u64>,
}

/// Prompt-processing progress emitted on `PP` lines during `GEN`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StrataProgress {
    pub done: u64,
    pub total: u64,
    pub elapsed_ms: f64,
    pub prefill_tps_mean: Option<f64>,
}

/// Turn completion telemetry emitted on `DONE` lines.
#[derive(Debug, Clone, PartialEq)]
pub struct StrataDone {
    pub generated: u64,
    pub prompt_tokens: u64,
    pub prompt_ms: f64,
    pub decode_ms: f64,
    pub finish: String,
    pub drafts_accepted: Option<u64>,
    pub drafts_offered: Option<u64>,
    pub reused: Option<u64>,
    pub hits: Option<u64>,
    pub lookups: Option<u64>,
    pub ram_blobs: Option<u64>,
    pub file_blobs: Option<u64>,
    pub file_mb: Option<f64>,
    pub prompt_read: Option<u64>,
    pub offloaded: Option<u64>,
    pub chunk: Option<u64>,
    pub experts_streamed: Option<u64>,
}

/// Per-GPU memory breakdown reported inside a `VRAM` reply.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StrataVramCard {
    pub device: u32,
    pub mapped_mib: u64,
    pub free_mib: u64,
}

/// Parsed response to a `VRAM` query or live reserve update.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StrataVramReply {
    pub expert_slots: Option<u64>,
    pub expert_cache_mib: Option<u64>,
    pub vram_free_mib: Option<u64>,
    pub per_device: Vec<StrataVramCard>,
    pub raw: BTreeMap<String, String>,
}

/// Launch specification for spawning an external `strata --serve` process.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StrataLaunchSpec {
    pub executable: PathBuf,
    pub model_path: PathBuf,
    pub mmproj_path: Option<PathBuf>,
    pub draft_model_path: Option<PathBuf>,
    pub ctx_size: Option<u32>,
    pub vram_elastic_mib: Option<u32>,
    pub extra_args: Vec<String>,
}

impl StrataLaunchSpec {
    /// Builds CLI arguments for `strata`, always starting with `--serve`.
    pub fn build_args(&self) -> Vec<String> {
        let mut args = Vec::with_capacity(10 + self.extra_args.len());
        args.push("--serve".to_owned());
        args.push("-m".to_owned());
        args.push(self.model_path.to_string_lossy().into_owned());
        if let Some(mmproj) = &self.mmproj_path {
            args.push("--mmproj".to_owned());
            args.push(mmproj.to_string_lossy().into_owned());
        }
        if let Some(draft) = &self.draft_model_path {
            args.push("--draft-model".to_owned());
            args.push(draft.to_string_lossy().into_owned());
        }
        if let Some(ctx) = self.ctx_size {
            args.push("-c".to_owned());
            args.push(ctx.to_string());
        }
        if let Some(vram) = self.vram_elastic_mib {
            args.push("--vram-elastic".to_owned());
            args.push(vram.to_string());
        }
        args.extend(self.extra_args.iter().cloned());
        args
    }

    /// Use the argv grammar of the selected executable.
    pub fn build_args_for(&self, dialect: StrataDialect) -> Result<Vec<String>, StrataError> {
        if dialect == StrataDialect::Legacy {
            return Ok(self.build_args());
        }
        let muse = dialect == StrataDialect::V0242Muse;
        if !muse && (self.mmproj_path.is_some() || self.draft_model_path.is_some()) {
            return Err(StrataError::InvalidCommand(
                "main Strata requires separate vision and drafter setup".into(),
            ));
        }
        if muse && self.vram_elastic_mib.is_some() {
            return Err(StrataError::InvalidCommand(
                "Muse Strata does not support elastic VRAM reserve".into(),
            ));
        }

        let model_flag = if muse { "--model" } else { "--native" };
        let mut args = vec![
            "--serve".to_owned(),
            model_flag.to_owned(),
            self.model_path.to_string_lossy().into_owned(),
        ];
        if let Some(mmproj) = &self.mmproj_path {
            args.extend(["--mmproj".into(), mmproj.to_string_lossy().into_owned()]);
        }
        if let Some(draft) = &self.draft_model_path {
            args.extend(["--draft".into(), draft.to_string_lossy().into_owned()]);
        }
        if let Some(ctx) = self.ctx_size {
            if ctx == 0 || i32::try_from(ctx).is_err() {
                return Err(StrataError::InvalidCommand(
                    "context must fit a positive int32".into(),
                ));
            }
            let context_flag = if muse { "--ctx" } else { "--max-context" };
            args.extend([context_flag.into(), ctx.to_string()]);
        }
        if let Some(vram) = self.vram_elastic_mib {
            if i32::try_from(vram).is_err() {
                return Err(StrataError::InvalidCommand(
                    "VRAM reserve must fit int32".into(),
                ));
            }
            args.extend([
                "--vram-elastic".into(),
                "--vram-reserve-mib".into(),
                vram.to_string(),
            ]);
        }
        args.extend(self.extra_args.iter().cloned());
        Ok(args)
    }
}

/// Parses a `READY` handshake line from `strata --serve`.
pub fn parse_ready_line(line: &str) -> Result<StrataReady, StrataError> {
    parse_ready_line_for(StrataDialect::Legacy, line)
}

fn parse_ready_line_for(dialect: StrataDialect, line: &str) -> Result<StrataReady, StrataError> {
    let mut parts = line.trim().split_whitespace();
    if parts.next() != Some("READY") {
        return Err(StrataError::Protocol(format!(
            "expected READY line, got: {}",
            line.trim()
        )));
    }

    let mut max_context = if dialect == StrataDialect::Legacy {
        None
    } else {
        Some(
            parts
                .next()
                .and_then(|token| token.parse::<u32>().ok())
                .filter(|&context| context > 0)
                .ok_or_else(|| {
                    StrataError::Protocol("READY lacks a positive positional context".into())
                })?,
        )
    };
    let mut can_stop = false;
    let mut can_hold = false;
    let mut can_hold_batch = false;
    let mut multi_slots = 1u32;

    while let Some(token) = parts.next() {
        match token {
            "stop" if dialect != StrataDialect::V0242Muse || !can_stop => can_stop = true,
            // Tundra e5d8947 standard Glimmer appends exactly this pair after stop.
            // Validate and discard its estimate. READY establishes no measured bytes.
            "kv=auto" | "kv=fp16" | "kv=bf16" | "kv=fp8" | "kv=q8_0" | "kv=q5_0" | "kv=q4_0"
            | "kv=q4_1" | "kv=nvfp4"
                if dialect == StrataDialect::V0242Muse && can_stop =>
            {
                let mib = parts
                    .next()
                    .and_then(|field| field.strip_prefix("kv_vram_mib="))
                    .filter(|value| !value.starts_with('-') && parts.next().is_none())
                    .ok_or_else(|| StrataError::Protocol("invalid Muse READY KV suffix".into()))?;
                parse_non_negative_f64(mib, "kv_vram_mib")?;
            }
            "hold" if dialect != StrataDialect::V0242Muse => can_hold = true,
            "hold_batch" if dialect == StrataDialect::Legacy => can_hold_batch = true,
            "holdb" if dialect == StrataDialect::V0242Main => can_hold_batch = true,
            _ if dialect == StrataDialect::Legacy => {
                let Some((key, val)) = token.split_once('=') else {
                    return Err(StrataError::Protocol(format!(
                        "unexpected READY token: {token}"
                    )));
                };
                match key {
                    "max_ctx" => {
                        let parsed = val.parse::<u32>().map_err(|_| {
                            StrataError::Protocol(format!("invalid max_ctx value: {val}"))
                        })?;
                        if parsed == 0 {
                            return Err(StrataError::Protocol("max_ctx must be > 0".into()));
                        }
                        max_context = Some(parsed);
                    }
                    "multi" => {
                        multi_slots = val.parse::<u32>().map_err(|_| {
                            StrataError::Protocol(format!("invalid multi value: {val}"))
                        })?;
                    }
                    _ => {
                        return Err(StrataError::Protocol(format!("unknown READY key: {key}")));
                    }
                }
            }
            _ => {
                return Err(StrataError::Protocol(format!(
                    "unexpected READY token: {token}"
                )));
            }
        }
    }

    let max_context =
        max_context.ok_or_else(|| StrataError::Protocol("READY missing max_ctx".into()))?;

    Ok(StrataReady {
        max_context,
        can_stop,
        can_hold,
        can_hold_batch,
        multi_slots,
    })
}

/// Formats a `GEN` stdin command line without trailing newline.
pub fn format_gen_command(
    max_new: u32,
    sampling: &StrataSampling,
    token_ids: &[u32],
) -> Result<String, StrataError> {
    format_gen_command_for(StrataDialect::Legacy, max_new, sampling, token_ids)
}

fn format_gen_command_for(
    dialect: StrataDialect,
    max_new: u32,
    sampling: &StrataSampling,
    token_ids: &[u32],
) -> Result<String, StrataError> {
    let legacy = dialect == StrataDialect::Legacy;
    if max_new == 0 {
        return Err(StrataError::InvalidCommand(
            "max_new must be > 0".to_owned(),
        ));
    }
    if token_ids.is_empty() {
        return Err(StrataError::InvalidCommand(
            "token_ids must not be empty".to_owned(),
        ));
    }

    if !legacy
        && (i32::try_from(max_new).is_err()
            || token_ids.iter().any(|&id| i32::try_from(id).is_err()))
    {
        return Err(StrataError::InvalidCommand(
            "output budget and token IDs must fit int32".into(),
        ));
    }

    let mut cmd = format!("GEN {max_new}");

    if let Some(temp) = sampling.temperature {
        if !temp.is_finite() || temp < 0.0 {
            return Err(StrataError::InvalidCommand(format!(
                "temperature must be finite and >= 0: {temp}"
            )));
        }
        if temp > 0.0 {
            let key = if legacy { "temp" } else { "temperature" };
            let _ = write!(cmd, " {key}={temp}");
        }
    }
    if let Some(top_p) = sampling.top_p {
        if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
            return Err(StrataError::InvalidCommand(format!(
                "top_p must be finite in (0, 1]: {top_p}"
            )));
        }
        let _ = write!(cmd, " top_p={top_p}");
    }
    if let Some(top_k) = sampling.top_k {
        if !legacy && i32::try_from(top_k).is_err() {
            return Err(StrataError::InvalidCommand("top_k must fit int32".into()));
        }
        if dialect == StrataDialect::V0242Main
            && sampling
                .temperature
                .is_some_and(|temperature| temperature > 0.0)
            && (top_k == 0 || !dialect.supports_top_k(top_k))
        {
            return Err(StrataError::InvalidCommand(
                "sampled main Strata top_k must be in 1..=64".into(),
            ));
        }
        let _ = write!(cmd, " top_k={top_k}");
    }
    if let Some(seed) = sampling.seed {
        if !legacy && seed == 0 {
            return Err(StrataError::InvalidCommand(
                "explicit seed zero selects the engine default".into(),
            ));
        }
        let _ = write!(cmd, " seed={seed}");
    }

    const MAX_COMMAND_BYTES: usize = 16 * 1024 * 1024;
    if legacy {
        cmd.push_str(" --");
    }
    for (index, id) in token_ids.iter().enumerate() {
        let separator = if legacy || index == 0 { ' ' } else { ',' };
        let _ = write!(cmd, "{separator}{id}");
        if cmd.len() > MAX_COMMAND_BYTES {
            return Err(StrataError::InvalidCommand(
                "GEN exceeds command byte limit".into(),
            ));
        }
    }
    Ok(cmd)
}

/// Formats a `VRAM` query or reserve command line without trailing newline.
pub fn format_vram_command(
    reserve_mib: Option<u32>,
    device: Option<u32>,
) -> Result<String, StrataError> {
    match (reserve_mib, device) {
        (None, None) => Ok("VRAM".to_owned()),
        (None, Some(_)) => Err(StrataError::InvalidCommand(
            "device requires reserve_mib to be specified".to_owned(),
        )),
        (Some(mib), None) => Ok(format!("VRAM {mib}")),
        (Some(mib), Some(dev)) => Ok(format!("VRAM {mib} {dev}")),
    }
}

/// Parses a `DONE` completion line from `strata --serve`.
///
/// Normalizes `"stopped"` finish reasons to `"cancel"` to match Strata's server convention.
pub fn parse_done_line(line: &str) -> Result<StrataDone, StrataError> {
    parse_done_line_for(StrataDialect::Legacy, line)
}

fn parse_done_line_for(dialect: StrataDialect, line: &str) -> Result<StrataDone, StrataError> {
    let mut parts = line.split_whitespace().peekable();
    if parts.next() != Some("DONE") {
        return Err(StrataError::Protocol(format!(
            "expected DONE line, got: {}",
            line.trim()
        )));
    }

    let generated = parse_u64(
        parts
            .next()
            .ok_or_else(|| StrataError::Protocol("DONE missing generated count".into()))?,
        "generated",
    )?;
    let prompt_tokens = parse_u64(
        parts
            .next()
            .ok_or_else(|| StrataError::Protocol("DONE missing prompt_tokens".into()))?,
        "prompt_tokens",
    )?;
    let prompt_ms = parse_non_negative_f64(
        parts
            .next()
            .ok_or_else(|| StrataError::Protocol("DONE missing prompt_ms".into()))?,
        "prompt_ms",
    )?;
    let decode_ms = parse_non_negative_f64(
        parts
            .next()
            .ok_or_else(|| StrataError::Protocol("DONE missing decode_ms".into()))?,
        "decode_ms",
    )?;
    let raw_finish = parts
        .next()
        .ok_or_else(|| StrataError::Protocol("DONE missing finish reason".into()))?;
    let finish = match (dialect, raw_finish) {
        (StrataDialect::Legacy, "stopped") | (_, "cancel") => "cancel",
        (StrataDialect::Legacy, "eos")
        | (StrataDialect::V0242Main | StrataDialect::V0242Muse, "stop") => "eos",
        (_, "length") => "length",
        _ => return Err(StrataError::Protocol("unknown DONE finish reason".into())),
    };

    let mut done = StrataDone {
        generated,
        prompt_tokens,
        prompt_ms,
        decode_ms,
        finish: finish.to_owned(),
        drafts_accepted: None,
        drafts_offered: None,
        reused: None,
        hits: None,
        lookups: None,
        ram_blobs: None,
        file_blobs: None,
        file_mb: None,
        prompt_read: None,
        offloaded: None,
        chunk: None,
        experts_streamed: None,
    };

    if dialect != StrataDialect::Legacy {
        let mut integer = |name| parse_u64(next_done_field(&mut parts, name)?, name);
        done.drafts_accepted = Some(integer("drafts_accepted")?);
        done.drafts_offered = Some(integer("drafts_offered")?);
        done.reused = Some(integer("reused")?);
        if dialect == StrataDialect::V0242Muse {
            if parts.next().is_some() {
                return Err(StrataError::Protocol("unexpected Muse DONE suffix".into()));
            }
            return Ok(done);
        }
        done.hits = Some(integer("hits")?);
        done.lookups = Some(integer("lookups")?);
        done.ram_blobs = Some(integer("ram_blobs")?);
        done.file_blobs = Some(integer("file_blobs")?);
        done.file_mb = Some(parse_non_negative_f64(
            next_done_field(&mut parts, "file_mb")?,
            "file_mb",
        )?);
        done.prompt_read = Some(parse_u64(
            next_done_field(&mut parts, "prompt_read")?,
            "prompt_read",
        )?);
        done.offloaded = Some(parse_u64(
            next_done_field(&mut parts, "offloaded")?,
            "offloaded",
        )?);
        // Lookup-chain metrics are an optional five-integer tail before the named fields.
        let mut count = 0;
        while parts.peek().is_some_and(|token| !token.contains('=')) {
            parse_u64(
                next_done_field(&mut parts, "lookup-chain counter")?,
                "lookup-chain counter",
            )?;
            count += 1;
        }
        if !matches!(count, 0 | 5) {
            return Err(StrataError::Protocol(
                "invalid main DONE lookup-chain suffix".into(),
            ));
        }
    }

    for token in parts {
        let Some((key, val)) = token.split_once('=') else {
            return Err(StrataError::Protocol(format!(
                "unexpected DONE field: {token}"
            )));
        };
        if dialect == StrataDialect::V0242Main && !matches!(key, "chunk" | "experts_streamed") {
            return Err(StrataError::Protocol("unexpected main DONE field".into()));
        }
        match key {
            "drafts_accepted" => done.drafts_accepted = Some(parse_u64(val, key)?),
            "drafts_offered" => done.drafts_offered = Some(parse_u64(val, key)?),
            "reused" => done.reused = Some(parse_u64(val, key)?),
            "hits" => done.hits = Some(parse_u64(val, key)?),
            "lookups" => done.lookups = Some(parse_u64(val, key)?),
            "ram_blobs" => done.ram_blobs = Some(parse_u64(val, key)?),
            "file_blobs" => done.file_blobs = Some(parse_u64(val, key)?),
            "file_mb" => done.file_mb = Some(parse_non_negative_f64(val, key)?),
            "prompt_read" => done.prompt_read = Some(parse_u64(val, key)?),
            "offloaded" => done.offloaded = Some(parse_u64(val, key)?),
            "chunk" => done.chunk = Some(parse_u64(val, key)?),
            "experts_streamed" => done.experts_streamed = Some(parse_u64(val, key)?),
            _ => {}
        }
    }

    if dialect == StrataDialect::V0242Main
        && (done.chunk.is_none() || done.experts_streamed.is_none())
    {
        return Err(StrataError::Protocol("incomplete main DONE suffix".into()));
    }
    Ok(done)
}

fn next_done_field<'a>(
    parts: &mut impl Iterator<Item = &'a str>,
    name: &str,
) -> Result<&'a str, StrataError> {
    parts
        .next()
        .ok_or_else(|| StrataError::Protocol(format!("DONE missing {name}")))
}

/// Parses a `VRAM` reply line from `strata --serve`.
pub fn parse_vram_line(line: &str) -> Result<StrataVramReply, StrataError> {
    parse_vram_line_for(StrataDialect::Legacy, line)
}

fn parse_vram_line_for(dialect: StrataDialect, line: &str) -> Result<StrataVramReply, StrataError> {
    let mut parts = line.trim().split_whitespace();
    if parts.next() != Some("VRAM") {
        return Err(StrataError::Protocol(format!(
            "expected VRAM line, got: {}",
            line.trim()
        )));
    }

    let mut reply = StrataVramReply::default();
    for token in parts {
        let Some((key, val)) = token.split_once('=') else {
            return Err(StrataError::Protocol(format!(
                "unexpected VRAM token: {token}"
            )));
        };
        let previous = reply.raw.insert(key.to_owned(), val.to_owned());
        if dialect == StrataDialect::V0242Main && previous.is_some() {
            return Err(StrataError::Protocol("duplicate main VRAM field".into()));
        }
        match key {
            "expert_slots" => reply.expert_slots = Some(parse_u64(val, key)?),
            "expert_cache_mib" => reply.expert_cache_mib = Some(parse_u64(val, key)?),
            "vram_free_mib" => reply.vram_free_mib = Some(parse_u64(val, key)?),
            "cards" => {
                if !val.is_empty() {
                    for card_entry in val.split('|') {
                        let fields: Vec<&str> = card_entry.split(':').collect();
                        if fields.len() != 3 {
                            return Err(StrataError::Protocol(format!(
                                "invalid VRAM card entry: {card_entry}"
                            )));
                        }
                        let device = fields[0].parse::<u32>().map_err(|_| {
                            StrataError::Protocol(format!("invalid card device id: {}", fields[0]))
                        })?;
                        let mapped_mib = parse_u64(fields[1], "card.mapped_mib")?;
                        let free_mib = parse_u64(fields[2], "card.free_mib")?;
                        reply.per_device.push(StrataVramCard {
                            device,
                            mapped_mib,
                            free_mib,
                        });
                    }
                }
            }
            _ => {}
        }
    }

    Ok(reply)
}

/// Parses a `PP` prompt-progress line if well-formed.
///
/// Accepts both positional (`PP 128/512 45.2ms 2831.9 tok/s`) and `key=value`
/// (`PP done=128 total=512 elapsed_ms=45.2 prefill_tps_mean=2831.9`) encodings.
pub fn parse_progress_line(line: &str) -> Option<StrataProgress> {
    let mut parts = line.trim().split_whitespace();
    if parts.next() != Some("PP") {
        return None;
    }

    let first = parts.next()?;
    if let Some((done_str, total_str)) = first.split_once('/') {
        let done = done_str.parse::<u64>().ok()?;
        let total = total_str.parse::<u64>().ok()?;
        let elapsed_tok = parts.next()?;
        let elapsed_raw = elapsed_tok.strip_suffix("ms").unwrap_or(elapsed_tok);
        let elapsed_ms = parse_non_negative_f64(elapsed_raw, "elapsed_ms").ok()?;
        let prefill_tps_mean = parts.next().and_then(|tok| {
            let raw = tok.strip_prefix("tps=").unwrap_or(tok);
            parse_non_negative_f64(raw, "prefill_tps_mean").ok()
        });
        return Some(StrataProgress {
            done,
            total,
            elapsed_ms,
            prefill_tps_mean,
        });
    }

    let mut done = None;
    let mut total = None;
    let mut elapsed_ms = None;
    let mut prefill_tps_mean = None;
    for token in std::iter::once(first).chain(parts) {
        let (key, val) = token.split_once('=')?;
        match key {
            "done" => done = val.parse::<u64>().ok(),
            "total" => total = val.parse::<u64>().ok(),
            "elapsed_ms" => elapsed_ms = parse_non_negative_f64(val, key).ok(),
            "prefill_tps_mean" | "prefill_tps" | "tps" => {
                prefill_tps_mean = Some(parse_non_negative_f64(val, key).ok()?);
            }
            _ => {}
        }
    }

    Some(StrataProgress {
        done: done?,
        total: total?,
        elapsed_ms: elapsed_ms?,
        prefill_tps_mean,
    })
}

fn parse_pinned_progress(line: &str) -> Option<StrataProgress> {
    let mut parts = line.split_whitespace();
    if parts.next()? != "PP" {
        return None;
    }
    let done = parts.next()?.parse().ok()?;
    let total = parts.next()?.parse().ok()?;
    let elapsed_ms = parse_non_negative_f64(parts.next()?, "elapsed_ms").ok()?;
    let rate = parse_non_negative_f64(parts.next()?, "prefill_tps_mean").ok()?;
    if done > total || parts.next().is_some() {
        return None;
    }
    Some(StrataProgress {
        done,
        total,
        elapsed_ms,
        prefill_tps_mean: Some(rate),
    })
}

const MAX_FRAME_BYTES: usize = 64 * 1024;
const MAX_INFO_BYTES: usize = 64 * 1024;
const MAX_INFO_LINES: usize = 256;

trait Transport {
    fn read_frame(&mut self, until: Instant) -> Result<Option<String>, StrataError>;

    fn write_line(
        &mut self,
        line: &str,
        until: Instant,
        should_cancel: &mut dyn FnMut() -> bool,
    ) -> Result<(), StrataError>;

    fn ensure_idle(&mut self) -> Result<(), StrataError>;
}

struct StreamTransport<R, W> {
    reader: BufReader<R>,
    writer: W,
}

impl<R: BufRead, W: Write> Transport for StreamTransport<R, W> {
    fn read_frame(&mut self, _until: Instant) -> Result<Option<String>, StrataError> {
        let mut frame = Vec::new();
        (&mut self.reader)
            .take((MAX_FRAME_BYTES + 2) as u64)
            .read_until(b'\n', &mut frame)?;
        if frame.len() > MAX_FRAME_BYTES + 1 || frame.pop() != Some(b'\n') {
            return Err(StrataError::Protocol(
                "incomplete or oversized frame".into(),
            ));
        }
        let frame = String::from_utf8(frame)
            .map_err(|_| StrataError::Protocol("child frame is not UTF-8".into()))?;
        Ok(Some(frame))
    }

    fn write_line(
        &mut self,
        line: &str,
        _until: Instant,
        _should_cancel: &mut dyn FnMut() -> bool,
    ) -> Result<(), StrataError> {
        self.writer.write_all(line.as_bytes())?;
        self.writer.write_all(b"\n")?;
        self.writer.flush()?;
        Ok(())
    }

    fn ensure_idle(&mut self) -> Result<(), StrataError> {
        if self.reader.buffer().is_empty() {
            Ok(())
        } else {
            Err(StrataError::Protocol(
                "bytes outside the current response".into(),
            ))
        }
    }
}

struct Protocol {
    dialect: StrataDialect,
    ready: StrataReady,
    vram_reserve_enabled: bool,
    info_lines: Vec<String>,
    info_bytes: usize,
    reusable: bool,
    timeouts: StrataTimeouts,
}

impl Protocol {
    fn connect(
        wire: &mut impl Transport,
        timeouts: StrataTimeouts,
        dialect: StrataDialect,
    ) -> Result<Self, StrataError> {
        let until = Instant::now() + timeouts.startup;
        let mut info_lines = Vec::new();
        let mut info_bytes = 0;
        loop {
            let Some(frame) = read_slice(wire, until, "READY")? else {
                continue;
            };
            let line = frame.trim();
            if line.is_empty() {
                continue;
            }
            if let Some(info) = info_text(line) {
                push_info(&mut info_lines, &mut info_bytes, info)?;
                continue;
            }
            if let Some(err) = parse_err_line(line) {
                return Err(StrataError::EngineError(err));
            }
            let ready = parse_ready_line_for(dialect, line)?;
            let vram_reserve_enabled = match dialect {
                StrataDialect::Legacy => true,
                StrataDialect::V0242Main => info_lines.iter().any(|info| {
                    info.split_whitespace()
                        .any(|field| field == "vram_elastic=1")
                }),
                StrataDialect::V0242Muse => false,
            };
            wire.ensure_idle()?;
            return Ok(Self {
                dialect,
                ready,
                vram_reserve_enabled,
                info_lines,
                info_bytes,
                reusable: true,
                timeouts,
            });
        }
    }

    fn begin(&mut self, wire: &mut impl Transport) -> Result<(), StrataError> {
        if !self.reusable {
            return Err(StrataError::Retired);
        }
        self.reusable = false;
        wire.ensure_idle()
    }

    fn finish<T>(&mut self, wire: &mut impl Transport, response: T) -> Result<T, StrataError> {
        wire.ensure_idle()?;
        self.reusable = true;
        Ok(response)
    }

    fn generate(
        &mut self,
        wire: &mut impl Transport,
        command: &str,
        limits: (u32, u64),
        mut on_token: impl FnMut(u32),
        mut on_progress: impl FnMut(StrataProgress),
        mut should_cancel: impl FnMut() -> bool,
    ) -> Result<StrataDone, StrataError> {
        let (max_new, submitted_prompt_tokens) = limits;
        self.begin(wire)?;
        let until = Instant::now() + self.timeouts.generation;
        wire.write_line(
            command,
            until.min(Instant::now() + self.timeouts.write),
            &mut should_cancel,
        )?;

        let mut frame_until = until.min(Instant::now() + self.timeouts.frame);
        let mut stop_until = None;
        let mut token_count = 0u64;
        let mut reported_reuse = None;
        loop {
            let frame = match stop_until {
                Some(stop_until) => read_slice(wire, stop_until, "STOP acknowledgement"),
                None => read_slice(wire, frame_until, "GEN response"),
            }?;
            if let Some(frame) = frame {
                let line = frame.trim();
                if let Some(token) = line.strip_prefix("T ") {
                    let token = token
                        .trim()
                        .parse::<u32>()
                        .map_err(|_| StrataError::Protocol("invalid T token id".into()))?;
                    token_count += 1;
                    if token_count > u64::from(max_new) {
                        return Err(StrataError::Protocol(
                            "GEN exceeded its output budget".into(),
                        ));
                    }
                    if stop_until.is_none() {
                        on_token(token);
                    }
                } else if line.starts_with("PP ") {
                    let progress = match self.dialect {
                        StrataDialect::Legacy => parse_progress_line(line),
                        _ => parse_pinned_progress(line),
                    }
                    .ok_or_else(|| StrataError::Protocol("malformed PP frame".into()))?;
                    if stop_until.is_none() {
                        on_progress(progress);
                    }
                } else if self.dialect == StrataDialect::V0242Main
                    && let Some(raw_count) = line.strip_prefix("REUSED ")
                {
                    // Main reports the final prefill reuse just before decoding starts.
                    let count = raw_count
                        .parse::<u64>()
                        .ok()
                        .filter(|_| raw_count.bytes().all(|byte| byte.is_ascii_digit()))
                        .ok_or_else(|| StrataError::Protocol("invalid REUSED count".into()))?;
                    if reported_reuse.is_some()
                        || token_count != 0
                        || count > u64::from(self.ready.max_context)
                    {
                        return Err(StrataError::Protocol(
                            "misplaced or out-of-range REUSED frame".into(),
                        ));
                    }
                    reported_reuse = Some(count);
                } else if let Some(info) = info_text(line) {
                    push_info(&mut self.info_lines, &mut self.info_bytes, info)?;
                } else if line.starts_with("DONE ") {
                    let done = parse_done_line_for(self.dialect, line)?;
                    if stop_until.is_some() && done.finish != "cancel" {
                        // STOP may have reached the child after its normal terminal. Its reply
                        // cannot be associated with a future operation on this untagged stream.
                        return Err(StrataError::Cancelled);
                    }
                    let pinned = self.dialect != StrataDialect::Legacy;
                    if done.generated > u64::from(max_new)
                        || done.generated < token_count
                        || (pinned && done.generated != token_count)
                    {
                        return Err(StrataError::Protocol(
                            "inconsistent DONE token count".into(),
                        ));
                    }
                    if pinned && done.prompt_tokens != submitted_prompt_tokens {
                        return Err(StrataError::Protocol(
                            "inconsistent DONE prompt count".into(),
                        ));
                    }
                    if pinned
                        && done
                            .reused
                            .is_some_and(|count| count > submitted_prompt_tokens)
                    {
                        return Err(StrataError::Protocol(
                            "DONE reuse exceeds the submitted prompt".into(),
                        ));
                    }
                    if reported_reuse.is_some_and(|count| {
                        count > done.prompt_tokens || done.reused != Some(count)
                    }) {
                        return Err(StrataError::Protocol("REUSED does not match DONE".into()));
                    }
                    return self.finish(wire, done);
                } else if let Some(err) = parse_err_line(line) {
                    return Err(StrataError::EngineError(err));
                } else if !(line.is_empty() || line == "RESUME" || line.starts_with("RESUME ")) {
                    return Err(StrataError::Protocol("unexpected frame during GEN".into()));
                }
                frame_until = until.min(Instant::now() + self.timeouts.frame);
            }
            if stop_until.is_none() && should_cancel() {
                if !self.ready.can_stop {
                    return Err(StrataError::Cancelled);
                }
                let stop_deadline = until.min(Instant::now() + self.timeouts.stop);
                wire.write_line(
                    "STOP",
                    stop_deadline.min(Instant::now() + self.timeouts.write),
                    &mut || false,
                )?;
                stop_until = Some(stop_deadline);
            }
        }
    }

    fn vram(
        &mut self,
        wire: &mut impl Transport,
        reserve_mib: Option<u32>,
        device: Option<u32>,
    ) -> Result<StrataVramReply, StrataError> {
        if reserve_mib.is_none() && !self.dialect.supports_vram_query() {
            // A bare VRAM command on the main donor resets all cards to startup reserve.
            return Err(StrataError::InvalidCommand(
                "dialect has no read-only VRAM query".into(),
            ));
        }
        if reserve_mib.is_some() && !self.vram_reserve_enabled {
            return Err(StrataError::InvalidCommand(
                "elastic VRAM reserve is unavailable".into(),
            ));
        }
        if self.dialect == StrataDialect::V0242Main
            && device.is_some_and(|id| i32::try_from(id).is_err())
        {
            return Err(StrataError::InvalidCommand(
                "VRAM device must fit int32".into(),
            ));
        }
        let command = format_vram_command(reserve_mib, device)?;
        self.begin(wire)?;
        let until = Instant::now() + self.timeouts.vram;
        wire.write_line(
            &command,
            until.min(Instant::now() + self.timeouts.write),
            &mut || false,
        )?;
        loop {
            let Some(frame) = read_slice(wire, until, "VRAM acknowledgement")? else {
                continue;
            };
            let line = frame.trim();
            if line.is_empty() {
                continue;
            }
            if let Some(info) = info_text(line) {
                push_info(&mut self.info_lines, &mut self.info_bytes, info)?;
                continue;
            }
            if let Some(err) = parse_err_line(line) {
                // A documented refusal can leave the session usable. Preserve the primary
                // refusal even if trailing data independently makes the session unsafe to reuse.
                let _ = self.finish(wire, ());
                return Err(StrataError::EngineError(err));
            }
            let reply = parse_vram_line_for(self.dialect, line)?;
            let has_observation = reply.expert_slots.is_some()
                || reply.expert_cache_mib.is_some()
                || reply.vram_free_mib.is_some()
                || !reply.per_device.is_empty();
            let has_requested_device =
                device.is_none_or(|id| reply.per_device.iter().any(|card| card.device == id));
            let pinned_echo_matches = self.dialect != StrataDialect::V0242Main
                || (reply
                    .raw
                    .get("reserve_mib")
                    .and_then(|value| value.parse::<u32>().ok())
                    == reserve_mib
                    && match (reply.raw.get("device"), device) {
                        (None, None) => true,
                        (Some(value), Some(device)) => value.parse::<u32>() == Ok(device),
                        _ => false,
                    });
            if reserve_mib.is_some()
                && !(has_observation && has_requested_device && pinned_echo_matches)
            {
                return Err(StrataError::Protocol(
                    "ambiguous VRAM reserve acknowledgement".into(),
                ));
            }
            return self.finish(wire, reply);
        }
    }
}

fn read_slice(
    wire: &mut impl Transport,
    until: Instant,
    stage: &'static str,
) -> Result<Option<String>, StrataError> {
    let now = Instant::now();
    if now >= until {
        return Err(StrataError::Timeout(stage));
    }
    wire.read_frame(until.min(now + POLL_INTERVAL))
}

fn info_text(line: &str) -> Option<&str> {
    line.strip_prefix("INFO ")
        .or_else(|| (line == "INFO").then_some(""))
}

fn push_info(lines: &mut Vec<String>, bytes: &mut usize, info: &str) -> Result<(), StrataError> {
    let info = info.trim();
    if lines.len() >= MAX_INFO_LINES || *bytes + info.len() > MAX_INFO_BYTES {
        return Err(StrataError::Protocol(
            "child INFO exceeded its diagnostic budget".into(),
        ));
    }
    *bytes += info.len();
    lines.push(info.to_owned());
    Ok(())
}

/// Transport-generic synchronous session driving the Strata wire protocol.
///
/// Caller-owned streams must provide their own I/O deadlines. Use [StrataProcess] for
/// deadline enforcement and independent cancellation while waiting on OS pipes.
pub struct StrataSession<R: BufRead, W: Write> {
    wire: StreamTransport<R, W>,
    protocol: Protocol,
}

impl<R: BufRead, W: Write> StrataSession<R, W> {
    /// Performs the initial READY handshake over an already-connected line stream.
    pub fn connect(reader: R, writer: W) -> Result<Self, StrataError> {
        Self::connect_with_dialect(reader, writer, StrataDialect::Legacy)
    }

    pub fn connect_with_dialect(
        reader: R,
        writer: W,
        dialect: StrataDialect,
    ) -> Result<Self, StrataError> {
        let mut wire = StreamTransport {
            reader: BufReader::new(reader),
            writer,
        };
        let protocol = Protocol::connect(&mut wire, StrataTimeouts::default(), dialect)?;
        Ok(Self { wire, protocol })
    }

    pub fn ready(&self) -> &StrataReady {
        &self.protocol.ready
    }

    pub fn info_lines(&self) -> &[String] {
        &self.protocol.info_lines
    }

    pub fn supports_vram_query(&self) -> bool {
        self.protocol.dialect.supports_vram_query()
    }

    pub fn supports_vram_reserve(&self) -> bool {
        self.protocol.vram_reserve_enabled
    }

    pub fn is_reusable(&self) -> bool {
        self.protocol.reusable
    }

    pub fn generate<FT, FP, FC>(
        &mut self,
        max_new: u32,
        sampling: &StrataSampling,
        token_ids: &[u32],
        on_token: FT,
        on_progress: FP,
        should_cancel: FC,
    ) -> Result<StrataDone, StrataError>
    where
        FT: FnMut(u32),
        FP: FnMut(StrataProgress),
        FC: FnMut() -> bool,
    {
        let command = format_gen_command_for(self.protocol.dialect, max_new, sampling, token_ids)?;
        self.protocol.generate(
            &mut self.wire,
            &command,
            (max_new, token_ids.len() as u64),
            on_token,
            on_progress,
            should_cancel,
        )
    }

    pub fn vram(
        &mut self,
        reserve_mib: Option<u32>,
        device: Option<u32>,
    ) -> Result<StrataVramReply, StrataError> {
        self.protocol.vram(&mut self.wire, reserve_mib, device)
    }

    pub fn shutdown(mut self) -> Result<(), StrataError> {
        self.protocol.begin(&mut self.wire)?;
        let until = Instant::now() + self.protocol.timeouts.write;
        self.wire.write_line("QUIT", until, &mut || false)
    }
}

/// Time budgets for the host side of the child protocol.
#[derive(Debug, Clone, Copy)]
pub struct StrataTimeouts {
    pub startup: Duration,
    pub frame: Duration,
    pub generation: Duration,
    pub vram: Duration,
    pub write: Duration,
    pub stop: Duration,
    pub shutdown: Duration,
    pub reap: Duration,
}

impl Default for StrataTimeouts {
    fn default() -> Self {
        Self {
            startup: Duration::from_secs(1200),
            frame: Duration::from_secs(120),
            generation: Duration::from_secs(1200),
            vram: Duration::from_secs(15),
            write: Duration::from_secs(2),
            stop: Duration::from_millis(500),
            shutdown: Duration::from_millis(500),
            reap: Duration::from_secs(1),
        }
    }
}

impl StrataTimeouts {
    fn validate(self) -> Result<(), StrataError> {
        let budgets = [
            self.startup,
            self.frame,
            self.generation,
            self.vram,
            self.write,
            self.stop,
            self.shutdown,
            self.reap,
        ];
        if budgets
            .iter()
            .any(|&budget| budget.is_zero() || budget > Duration::from_secs(86400))
        {
            return Err(StrataError::InvalidCommand(
                "timeouts must be positive and at most 24 hours".into(),
            ));
        }
        Ok(())
    }
}

/// Host observation of the original child process after retirement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StrataCleanup {
    CleanExit,
    ForcedExit,
    UncleanExit,
    Unconfirmed,
}

impl StrataCleanup {
    pub fn is_reaped(self) -> bool {
        self != Self::Unconfirmed
    }

    fn from_exit(status: ExitStatus) -> Self {
        if status.success() {
            Self::CleanExit
        } else {
            Self::UncleanExit
        }
    }
}

/// Managed OS child process with a single writer and bounded reply and cleanup waits.
pub struct StrataProcess {
    child: Child,
    wire: Option<PipeTransport>,
    protocol: Protocol,
    cleanup: Option<StrataCleanup>,
}

impl StrataProcess {
    /// Spawns Strata using the default host-side budgets.
    pub fn spawn(spec: &StrataLaunchSpec) -> Result<Self, StrataError> {
        Self::spawn_with_timeouts(spec, StrataTimeouts::default())
    }

    pub fn spawn_with_timeouts(
        spec: &StrataLaunchSpec,
        timeouts: StrataTimeouts,
    ) -> Result<Self, StrataError> {
        Self::spawn_with_dialect_and_timeouts(spec, StrataDialect::Legacy, timeouts)
    }

    /// Spawn the caller-identified executable with the selected wire contract.
    pub fn spawn_with_dialect(
        spec: &StrataLaunchSpec,
        dialect: StrataDialect,
    ) -> Result<Self, StrataError> {
        let mut timeouts = StrataTimeouts::default();
        if dialect != StrataDialect::Legacy {
            // A real CUDA engine can take longer to release the context after QUIT.
            timeouts.shutdown = Duration::from_secs(3);
        }
        Self::spawn_with_dialect_and_timeouts(spec, dialect, timeouts)
    }

    pub fn spawn_with_dialect_and_timeouts(
        spec: &StrataLaunchSpec,
        dialect: StrataDialect,
        timeouts: StrataTimeouts,
    ) -> Result<Self, StrataError> {
        timeouts.validate()?;
        let args = spec.build_args_for(dialect)?;
        let mut child = Command::new(&spec.executable)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|err| {
                StrataError::LaunchFailed(format!("{}: {err}", spec.executable.display()))
            })?;

        let mut connect = || -> Result<_, StrataError> {
            let stdin = child
                .stdin
                .take()
                .ok_or_else(|| StrataError::LaunchFailed("missing child stdin pipe".into()))?;
            let stdout = child
                .stdout
                .take()
                .ok_or_else(|| StrataError::LaunchFailed("missing child stdout pipe".into()))?;
            let mut wire = PipeTransport::start(stdin, stdout)?;
            let protocol = Protocol::connect(&mut wire, timeouts, dialect)?;
            Ok((wire, protocol))
        };
        let (wire, protocol) = match connect() {
            Ok(result) => result,
            Err(source) => {
                let cleanup = force_exit(&mut child, timeouts.reap);
                return Err(StrataError::Startup {
                    source: Box::new(source),
                    cleanup,
                });
            }
        };
        Ok(Self {
            child,
            wire: Some(wire),
            protocol,
            cleanup: None,
        })
    }

    pub fn ready(&self) -> &StrataReady {
        &self.protocol.ready
    }

    pub fn info_lines(&self) -> &[String] {
        &self.protocol.info_lines
    }

    pub fn supports_vram_query(&self) -> bool {
        self.protocol.dialect.supports_vram_query()
    }

    pub fn supports_vram_reserve(&self) -> bool {
        self.protocol.vram_reserve_enabled
    }

    /// Whether the last completed operation left the stream usable.
    pub fn is_reusable(&self) -> bool {
        self.protocol.reusable && self.cleanup.is_none()
    }

    pub fn cleanup_outcome(&self) -> Option<StrataCleanup> {
        self.cleanup
    }

    pub fn generate<FT, FP, FC>(
        &mut self,
        max_new: u32,
        sampling: &StrataSampling,
        token_ids: &[u32],
        on_token: FT,
        on_progress: FP,
        should_cancel: FC,
    ) -> Result<StrataDone, StrataError>
    where
        FT: FnMut(u32),
        FP: FnMut(StrataProgress),
        FC: FnMut() -> bool,
    {
        let wire = self.wire.as_mut().ok_or(StrataError::Retired)?;
        let command = format_gen_command_for(self.protocol.dialect, max_new, sampling, token_ids)?;
        let result = self.protocol.generate(
            wire,
            &command,
            (max_new, token_ids.len() as u64),
            on_token,
            on_progress,
            should_cancel,
        );
        if !self.protocol.reusable {
            self.retire();
        }
        result
    }

    pub fn vram(
        &mut self,
        reserve_mib: Option<u32>,
        device: Option<u32>,
    ) -> Result<StrataVramReply, StrataError> {
        let wire = self.wire.as_mut().ok_or(StrataError::Retired)?;
        let result = self.protocol.vram(wire, reserve_mib, device);
        if !self.protocol.reusable {
            self.retire();
        }
        result
    }

    pub fn shutdown(self) -> Result<(), StrataError> {
        self.shutdown_with_outcome().0
    }

    /// Return the shutdown result and, separately, whether the child exit was observed.
    pub fn shutdown_with_outcome(mut self) -> (Result<(), StrataError>, StrataCleanup) {
        if let Some(cleanup) = self.cleanup {
            let result = if cleanup.is_reaped() {
                Ok(())
            } else {
                Err(StrataError::CleanupUnconfirmed)
            };
            return (result, cleanup);
        }
        let until = Instant::now() + self.protocol.timeouts.shutdown;
        let result = self.request_shutdown(until);
        match result {
            Ok(status) => {
                let cleanup = StrataCleanup::from_exit(status);
                self.cleanup = Some(cleanup);
                let result = if status.success() {
                    Ok(())
                } else {
                    Err(StrataError::ExitFailed(status))
                };
                (result, cleanup)
            }
            Err(err) => (Err(err), self.retire()),
        }
    }

    fn request_shutdown(&mut self, until: Instant) -> Result<ExitStatus, StrataError> {
        let wire = self.wire.as_mut().ok_or(StrataError::Retired)?;
        self.protocol.begin(wire)?;
        wire.write_line(
            "QUIT",
            until.min(Instant::now() + self.protocol.timeouts.write),
            &mut || false,
        )?;
        poll_exit(&mut self.child, until)?.ok_or(StrataError::Timeout("QUIT exit"))
    }

    fn retire(&mut self) -> StrataCleanup {
        if let Some(cleanup) = self.cleanup {
            return cleanup;
        }
        self.protocol.reusable = false;
        drop(self.wire.take());
        let cleanup = force_exit(&mut self.child, self.protocol.timeouts.reap);
        self.cleanup = Some(cleanup);
        cleanup
    }
}

impl Drop for StrataProcess {
    fn drop(&mut self) {
        self.retire();
    }
}

fn force_exit(child: &mut Child, reap_timeout: Duration) -> StrataCleanup {
    if let Ok(Some(status)) = child.try_wait() {
        return StrataCleanup::from_exit(status);
    }
    let kill_sent = child.kill().is_ok();
    match poll_exit(child, Instant::now() + reap_timeout) {
        Ok(Some(status)) if !kill_sent => StrataCleanup::from_exit(status),
        Ok(Some(_)) => StrataCleanup::ForcedExit,
        Ok(None) | Err(_) => StrataCleanup::Unconfirmed,
    }
}

fn parse_err_line(trimmed: &str) -> Option<String> {
    if trimmed == "ERR" {
        Some(String::new())
    } else {
        trimmed
            .strip_prefix("ERR ")
            .map(|msg| msg.trim().to_owned())
    }
}

fn parse_u64(raw: &str, field: &str) -> Result<u64, StrataError> {
    raw.parse::<u64>()
        .map_err(|_| StrataError::Protocol(format!("invalid {field} integer: {raw}")))
}

fn parse_non_negative_f64(raw: &str, field: &str) -> Result<f64, StrataError> {
    let val = raw
        .parse::<f64>()
        .map_err(|_| StrataError::Protocol(format!("invalid {field} float: {raw}")))?;
    if !val.is_finite() || val < 0.0 {
        return Err(StrataError::Protocol(format!(
            "{field} must be finite and >= 0: {raw}"
        )));
    }
    Ok(val)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use std::io::{self, Cursor};
    use std::sync::{Arc, Mutex};

    #[test]
    fn pinned_v0242_ready() {
        // Main generate.cpp and Glimmer glimmer_main.cpp emit positional context.
        let main =
            parse_ready_line_for(StrataDialect::V0242Main, "READY 16384 stop hold holdb").unwrap();
        assert_eq!(main.max_context, 16_384);
        assert!(main.can_stop && main.can_hold && main.can_hold_batch);
        let muse = parse_ready_line_for(StrataDialect::V0242Muse, "READY 4096 stop").unwrap();
        assert_eq!(muse.max_context, 4096);
        assert!(muse.can_stop && !muse.can_hold && !muse.can_hold_batch);
    }

    #[test]
    fn muse_ready_accepts_only_the_paired_tundra_suffix() {
        let dialect = StrataDialect::V0242Muse;
        let stock = parse_ready_line_for(dialect, "READY 4096 stop").unwrap();
        for format in [
            "auto", "fp16", "bf16", "fp8", "q8_0", "q5_0", "q4_0", "q4_1", "nvfp4",
        ] {
            let line = format!("READY 4096 stop kv={format} kv_vram_mib=123.4");
            assert_eq!(parse_ready_line_for(dialect, &line).unwrap(), stock);
            assert!(parse_ready_line_for(StrataDialect::V0242Main, &line).is_err());
        }
        assert!(parse_ready_line("READY max_ctx=4096 stop").is_ok());
        assert!(parse_ready_line("READY max_ctx=4096 stop kv=fp16 kv_vram_mib=0.0").is_err());
        let (session, engine) = pinned_v0242_session(
            dialect,
            &[
                "INFO engine=0.1.95 arch=muse-glimmer backend=cuda kv_global=q8_0 kv_swa=fp16 kv_vram_mib=0.0",
                "READY 4096 stop kv=q8_0 kv_vram_mib=0.0",
            ],
            |_, _| {},
        );
        assert_eq!(session.ready(), &stock);
        assert_eq!(session.info_lines().len(), 1);
        assert!(!session.supports_vram_query() && !session.supports_vram_reserve());
        assert!(engine.lock().unwrap().written.is_empty());
    }

    #[test]
    fn muse_ready_rejects_malformed_tundra_suffixes() {
        for suffix in [
            "kv=fp16 kv_vram_mib=1.0",
            "stop stop kv=fp16 kv_vram_mib=1.0",
            "stop kv=fp16",
            "stop kv_vram_mib=1.0",
            "stop kv_vram_mib=1.0 kv=fp16",
            "stop kv=fp16 kv=fp16 kv_vram_mib=1.0",
            "stop kv=fp16 kv_vram_mib=1.0 kv_vram_mib=1.0",
            "stop kv=fp16 kv_vram_mib=1.0 kv=fp16 kv_vram_mib=1.0",
            "stop kv=fp16 kv_vram_mib=1.0 other=1",
            "stop kv=fp16 other=1",
            "stop kv=fp16 kv_vram_mib=",
            "stop kv=fp16 kv_vram_mib=-1.0",
            "stop kv=fp16 kv_vram_mib=NaN",
            "stop kv=fp16 kv_vram_mib=inf",
            "stop kv=fp16 kv_vram_mib=1e999",
            "stop kv=fp16 kv_vram_mib=1.0MiB",
            "stop kv=int8 kv_vram_mib=1.0",
            "stop kv=q8 kv_vram_mib=1.0",
            "stop kv=unknown kv_vram_mib=1.0",
        ] {
            let line = format!("READY 4096 {suffix}");
            assert!(
                parse_ready_line_for(StrataDialect::V0242Muse, &line).is_err(),
                "{line}"
            );
        }
    }

    #[test]
    fn pinned_v0242_progress() {
        let progress = parse_pinned_progress("PP 128 512 45.2 2831.9").unwrap();
        assert_eq!(progress.done, 128);
        assert_eq!(progress.total, 512);
        assert_eq!(progress.elapsed_ms, 45.2);
        assert_eq!(progress.prefill_tps_mean, Some(2831.9));
    }

    #[test]
    fn pinned_v0242_terminal() {
        let main = parse_done_line_for(
            StrataDialect::V0242Main,
            "DONE 5 20 3.5 40.0 stop 4 6 12 8 10 2 1 512.5 8 3 chunk=2 experts_streamed=99",
        )
        .unwrap();
        assert_eq!(main.finish, "eos");
        assert_eq!(main.hits, Some(8));
        assert_eq!(main.file_mb, Some(512.5));
        assert_eq!(main.chunk, Some(2));
        let muse =
            parse_done_line_for(StrataDialect::V0242Muse, "DONE 3 20 3.5 40.0 cancel 2 4 12")
                .unwrap();
        assert_eq!(muse.finish, "cancel");
        assert_eq!(muse.drafts_accepted, Some(2));
        assert_eq!(muse.reused, Some(12));
        assert_eq!(muse.hits, None);
    }

    #[test]
    fn dialect_labels_and_top_k_request_limits() {
        let legacy = StrataDialect::Legacy;
        let main = StrataDialect::V0242Main;
        let muse = StrataDialect::V0242Muse;

        assert_eq!(legacy.label(), "legacy");
        assert_eq!(main.label(), "v0.2.42-main");
        assert_eq!(muse.label(), "v0.2.42-muse");
        assert!(legacy.supports_top_k(0));
        assert!(legacy.supports_top_k(u32::MAX));
        assert!(main.supports_top_k(0));
        assert!(main.supports_top_k(1));
        assert!(main.supports_top_k(64));
        assert!(!main.supports_top_k(65));
        assert!(muse.supports_top_k(0));
        assert!(muse.supports_top_k(1));
        assert!(muse.supports_top_k(i32::MAX as u32));
        assert!(!muse.supports_top_k(i32::MAX as u32 + 1));
    }

    #[test]
    fn explicit_top_k_keeps_the_existing_wire_rules() {
        let sampled = |top_k| StrataSampling {
            temperature: Some(0.7),
            top_k,
            ..Default::default()
        };
        let main = StrataDialect::V0242Main;
        let muse = StrataDialect::V0242Muse;

        let omitted = format_gen_command_for(main, 8, &sampled(None), &[1]).unwrap();
        assert_eq!(omitted, "GEN 8 temperature=0.7 1");
        assert!(format_gen_command_for(main, 8, &sampled(Some(0)), &[1]).is_err());
        let upper = format_gen_command_for(main, 8, &sampled(Some(64)), &[1]).unwrap();
        assert_eq!(upper, "GEN 8 temperature=0.7 top_k=64 1");
        assert!(format_gen_command_for(main, 8, &sampled(Some(65)), &[1]).is_err());

        let greedy = StrataSampling {
            top_k: Some(0),
            ..Default::default()
        };
        assert_eq!(
            format_gen_command_for(main, 8, &greedy, &[1]).unwrap(),
            "GEN 8 top_k=0 1"
        );
        assert_eq!(
            format_gen_command_for(muse, 8, &sampled(Some(0)), &[1]).unwrap(),
            "GEN 8 temperature=0.7 top_k=0 1"
        );
        assert!(
            format_gen_command_for(muse, 8, &sampled(Some(i32::MAX as u32 + 1)), &[1]).is_err()
        );
        assert_eq!(
            format_gen_command(8, &sampled(Some(0)), &[1]).unwrap(),
            "GEN 8 temp=0.7 top_k=0 -- 1"
        );
    }

    #[test]
    fn pinned_v0242_gen_command() {
        assert_eq!(
            format_gen_command_for(
                StrataDialect::V0242Muse,
                8,
                &StrataSampling {
                    temperature: Some(0.7),
                    ..Default::default()
                },
                &[1, 2],
            )
            .unwrap(),
            "GEN 8 temperature=0.7 1,2"
        );
    }

    #[test]
    fn pinned_v0242_launch_args() {
        let mut spec = StrataLaunchSpec {
            executable: PathBuf::from("strata"),
            model_path: PathBuf::from("model.gguf"),
            mmproj_path: None,
            draft_model_path: None,
            ctx_size: Some(4096),
            vram_elastic_mib: Some(2048),
            extra_args: Vec::new(),
        };
        assert_eq!(
            spec.build_args_for(StrataDialect::V0242Main).unwrap(),
            [
                "--serve",
                "--native",
                "model.gguf",
                "--max-context",
                "4096",
                "--vram-elastic",
                "--vram-reserve-mib",
                "2048"
            ],
        );
        spec.vram_elastic_mib = None;
        spec.draft_model_path = Some(PathBuf::from("draft.gguf"));
        assert_eq!(
            spec.build_args_for(StrataDialect::V0242Muse).unwrap(),
            [
                "--serve",
                "--model",
                "model.gguf",
                "--draft",
                "draft.gguf",
                "--ctx",
                "4096"
            ],
        );
    }

    #[test]
    fn ready_line_parses_flags_and_multi_and_rejects_malformed() {
        let ready = parse_ready_line("READY max_ctx=32768 stop hold hold_batch multi=4\r\n")
            .expect("valid READY");
        assert_eq!(
            ready,
            StrataReady {
                max_context: 32_768,
                can_stop: true,
                can_hold: true,
                can_hold_batch: true,
                multi_slots: 4,
            }
        );

        let minimal = parse_ready_line("READY max_ctx=8192").expect("minimal READY");
        assert_eq!(
            minimal,
            StrataReady {
                max_context: 8192,
                can_stop: false,
                can_hold: false,
                can_hold_batch: false,
                multi_slots: 1,
            }
        );

        for bad in [
            "NOT_READY max_ctx=1024",
            "READY",
            "READY stop hold",
            "READY max_ctx=0",
            "READY max_ctx=abc",
            "READY max_ctx=1024 multi=nope",
            "READY max_ctx=1024 unknown_flag",
        ] {
            assert!(parse_ready_line(bad).is_err(), "expected err for: {bad}");
        }
    }

    #[test]
    fn gen_command_formats_greedy_and_sampled_and_refuses_invalid() {
        let greedy =
            format_gen_command(128, &StrataSampling::default(), &[10, 20, 30]).expect("greedy GEN");
        assert_eq!(greedy, "GEN 128 -- 10 20 30");

        let zero_temp = format_gen_command(
            64,
            &StrataSampling {
                temperature: Some(0.0),
                top_p: Some(0.95),
                top_k: None,
                seed: Some(42),
            },
            &[1, 2],
        )
        .expect("zero-temp greedy");
        assert_eq!(zero_temp, "GEN 64 top_p=0.95 seed=42 -- 1 2");

        let sampled = format_gen_command(
            256,
            &StrataSampling {
                temperature: Some(0.7),
                top_p: Some(0.9),
                top_k: Some(40),
                seed: Some(7),
            },
            &[100, 200],
        )
        .expect("sampled GEN");
        assert_eq!(
            sampled,
            "GEN 256 temp=0.7 top_p=0.9 top_k=40 seed=7 -- 100 200"
        );

        assert!(format_gen_command(64, &StrataSampling::default(), &[]).is_err());
        assert!(format_gen_command(0, &StrataSampling::default(), &[1]).is_err());
        assert!(
            format_gen_command(
                10,
                &StrataSampling {
                    temperature: Some(-0.1),
                    ..Default::default()
                },
                &[1]
            )
            .is_err()
        );
    }

    #[test]
    fn done_line_parses_minimal_full_and_normalizes_stopped() {
        let minimal = parse_done_line("DONE 42 128 15.5 210.25 eos").expect("minimal DONE");
        assert_eq!(
            minimal,
            StrataDone {
                generated: 42,
                prompt_tokens: 128,
                prompt_ms: 15.5,
                decode_ms: 210.25,
                finish: "eos".to_owned(),
                drafts_accepted: None,
                drafts_offered: None,
                reused: None,
                hits: None,
                lookups: None,
                ram_blobs: None,
                file_blobs: None,
                file_mb: None,
                prompt_read: None,
                offloaded: None,
                chunk: None,
                experts_streamed: None,
            }
        );

        let full = parse_done_line(
            "DONE 10 20 3.5 40.0 stopped drafts_accepted=4 drafts_offered=6 reused=12 hits=8 lookups=10 ram_blobs=2 file_blobs=1 file_mb=512.5 prompt_read=8 offloaded=3 chunk=2 experts_streamed=99",
        )
        .expect("full DONE");
        assert_eq!(full.finish, "cancel");
        assert_eq!(full.drafts_accepted, Some(4));
        assert_eq!(full.drafts_offered, Some(6));
        assert_eq!(full.reused, Some(12));
        assert_eq!(full.hits, Some(8));
        assert_eq!(full.lookups, Some(10));
        assert_eq!(full.ram_blobs, Some(2));
        assert_eq!(full.file_blobs, Some(1));
        assert_eq!(full.file_mb, Some(512.5));
        assert_eq!(full.prompt_read, Some(8));
        assert_eq!(full.offloaded, Some(3));
        assert_eq!(full.chunk, Some(2));
        assert_eq!(full.experts_streamed, Some(99));

        assert!(parse_done_line("DONE 1 2 3.0 4.0").is_err());
        assert!(parse_done_line("DONE 1 2 -1.0 4.0 eos").is_err());
        assert!(parse_done_line("DONE 1 2 3.0 4.0 eos chunk=bad").is_err());
    }

    #[test]
    fn vram_command_and_reply_validate_and_parse_cards() {
        assert_eq!(format_vram_command(None, None).unwrap(), "VRAM");
        assert_eq!(format_vram_command(Some(4096), None).unwrap(), "VRAM 4096");
        assert_eq!(
            format_vram_command(Some(4096), Some(1)).unwrap(),
            "VRAM 4096 1"
        );
        assert!(format_vram_command(None, Some(0)).is_err());

        let reply = parse_vram_line(
            "VRAM expert_slots=2048 expert_cache_mib=4096 vram_free_mib=18000 cards=0:12000:18000|1:512:23000",
        )
        .expect("valid VRAM");
        assert_eq!(reply.expert_slots, Some(2048));
        assert_eq!(reply.expert_cache_mib, Some(4096));
        assert_eq!(reply.vram_free_mib, Some(18_000));
        assert_eq!(
            reply.per_device,
            vec![
                StrataVramCard {
                    device: 0,
                    mapped_mib: 12_000,
                    free_mib: 18_000,
                },
                StrataVramCard {
                    device: 1,
                    mapped_mib: 512,
                    free_mib: 23_000,
                },
            ]
        );
        assert_eq!(
            reply.raw.get("cards").map(String::as_str),
            Some("0:12000:18000|1:512:23000")
        );

        for bad in [
            "VRAM cards=0:-1:18000",
            "VRAM cards=0:12000:-5",
            "VRAM cards=-1:12000:18000",
            "VRAM cards=0:12000",
            "VRAM bare_token",
        ] {
            assert!(parse_vram_line(bad).is_err(), "expected err for: {bad}");
        }
    }

    #[test]
    fn launch_spec_build_args_starts_with_serve() {
        let spec = StrataLaunchSpec {
            executable: PathBuf::from("strata"),
            model_path: PathBuf::from("model.gguf"),
            mmproj_path: Some(PathBuf::from("mmproj.gguf")),
            draft_model_path: Some(PathBuf::from("draft.gguf")),
            ctx_size: Some(32_768),
            vram_elastic_mib: Some(4096),
            extra_args: vec!["--threads".into(), "8".into()],
        };
        assert_eq!(
            spec.build_args(),
            vec![
                "--serve",
                "-m",
                "model.gguf",
                "--mmproj",
                "mmproj.gguf",
                "--draft-model",
                "draft.gguf",
                "-c",
                "32768",
                "--vram-elastic",
                "4096",
                "--threads",
                "8",
            ]
        );
    }

    /// Scripted bidirectional mock stream: records writes and pushes canned replies upon matching commands.
    struct MockEngine {
        written: Vec<String>,
        pending_lines: VecDeque<String>,
        current_line: String,
        on_command: Box<dyn FnMut(&str, &mut VecDeque<String>)>,
    }

    struct SharedReader(Arc<Mutex<MockEngine>>);
    struct SharedWriter(Arc<Mutex<MockEngine>>);

    impl io::Read for SharedReader {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let mut inner = self.0.lock().unwrap();
            let Some(line) = inner.pending_lines.pop_front() else {
                return Ok(0);
            };
            let bytes = line.as_bytes();
            let n = bytes.len().min(buf.len());
            buf[..n].copy_from_slice(&bytes[..n]);
            if n < bytes.len() {
                inner
                    .pending_lines
                    .push_front(String::from_utf8_lossy(&bytes[n..]).into_owned());
            }
            Ok(n)
        }
    }

    impl BufRead for SharedReader {
        fn fill_buf(&mut self) -> io::Result<&[u8]> {
            Err(io::Error::other("use read_line in test"))
        }
        fn consume(&mut self, _amt: usize) {}
        fn read_line(&mut self, buf: &mut String) -> io::Result<usize> {
            let mut inner = self.0.lock().unwrap();
            let Some(line) = inner.pending_lines.pop_front() else {
                return Ok(0);
            };
            let len = line.len();
            buf.push_str(&line);
            Ok(len)
        }
    }

    impl Write for SharedWriter {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            let mut inner = self.0.lock().unwrap();
            let text = String::from_utf8_lossy(buf);
            inner.current_line.push_str(&text);
            while let Some(pos) = inner.current_line.find('\n') {
                let cmd = inner.current_line[..pos].trim_end_matches('\r').to_owned();
                inner.current_line.drain(..=pos);
                inner.written.push(cmd.clone());
                let mut responses = VecDeque::new();
                (inner.on_command)(&cmd, &mut responses);
                inner.pending_lines.extend(responses);
            }
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    fn pinned_v0242_session(
        dialect: StrataDialect,
        startup: &[&str],
        on_command: impl FnMut(&str, &mut VecDeque<String>) + 'static,
    ) -> (
        StrataSession<SharedReader, SharedWriter>,
        Arc<Mutex<MockEngine>>,
    ) {
        let engine = Arc::new(Mutex::new(MockEngine {
            written: Vec::new(),
            pending_lines: startup.iter().map(|line| format!("{line}\n")).collect(),
            current_line: String::new(),
            on_command: Box::new(on_command),
        }));
        let session = StrataSession::connect_with_dialect(
            SharedReader(Arc::clone(&engine)),
            SharedWriter(Arc::clone(&engine)),
            dialect,
        )
        .unwrap();
        (session, engine)
    }

    #[test]
    fn pinned_v0242_muse_streams_and_reuses_after_acknowledged_stop() {
        let (mut session, engine) = pinned_v0242_session(
            StrataDialect::V0242Muse,
            &[
                "INFO engine=0.1.94 arch=muse-glimmer backend=cuda",
                "READY 4096 stop",
            ],
            |command, out| {
                let frames: &[&str] = match command {
                    "GEN 8 1,2,3,4" => &[
                        "RESUME 3",
                        "PP 4 4 12.2 82.1",
                        "T 32",
                        "T 32",
                        "T 32",
                        "T 32",
                        "T 32",
                        "T 32",
                        "T 32",
                        "T 32",
                        "DONE 8 4 12.2 75.3 length 0 0 3",
                    ],
                    "GEN 2 temperature=0.7 1,2" => &["T 51"],
                    "STOP" => &["DONE 1 2 3.0 4.0 cancel 0 0 0"],
                    "QUIT" => &[],
                    _ => &["ERR unexpected command"],
                };
                out.extend(frames.iter().map(|line| format!("{line}\n")));
            },
        );
        assert!(!session.supports_vram_query());
        assert!(!session.supports_vram_reserve());
        assert!(matches!(
            session.vram(None, None),
            Err(StrataError::InvalidCommand(_))
        ));
        assert!(matches!(
            session.vram(Some(2048), None),
            Err(StrataError::InvalidCommand(_))
        ));

        let mut tokens = Vec::new();
        let mut progress = Vec::new();
        let done = session
            .generate(
                8,
                &StrataSampling::default(),
                &[1, 2, 3, 4],
                |token| tokens.push(token),
                |event| progress.push(event),
                || false,
            )
            .unwrap();
        assert_eq!(tokens, [32; 8]);
        assert_eq!(progress.first().unwrap().done, 4);
        assert_eq!(done.finish, "length");
        assert_eq!(done.reused, Some(3));

        let done = session
            .generate(
                2,
                &StrataSampling {
                    temperature: Some(0.7),
                    ..Default::default()
                },
                &[1, 2],
                |_| {},
                |_| {},
                || true,
            )
            .unwrap();
        assert_eq!(done.finish, "cancel");
        assert!(session.is_reusable());
        session.shutdown().unwrap();
        assert_eq!(
            engine.lock().unwrap().written,
            ["GEN 8 1,2,3,4", "GEN 2 temperature=0.7 1,2", "STOP", "QUIT"],
        );
    }

    #[test]
    fn pinned_v0242_main_accepts_reused_progress_and_keeps_turns_isolated() {
        let (mut session, engine) = pinned_v0242_session(
            StrataDialect::V0242Main,
            &["INFO context=4096", "READY 4096 stop hold holdb"],
            |command, out| {
                let frames: &[&str] = match command {
                    "GEN 8 1,2,3,4" => &[
                        "RESUME 0",
                        "PP 3 4 30 100.6",
                        "REUSED 0",
                        "T 100",
                        "T 101",
                        "T 102",
                        "T 103",
                        "T 104",
                        "T 105",
                        "T 106",
                        "T 107",
                        "DONE 8 4 29.9 64.2 length 0 0 0 0 0 0 0 0.0 4 0 chunk=0 experts_streamed=0",
                    ],
                    "GEN 8 2,3,4,5" => &["RESUME 1", "REUSED 1"],
                    "STOP" => &[
                        "T 902",
                        "DONE 1 4 2.0 4.0 cancel 0 0 1 0 0 0 0 0.0 3 0 chunk=0 experts_streamed=0",
                    ],
                    "GEN 8 3,4,5,6" => &[
                        "RESUME 2",
                        "REUSED 2",
                        "T 303",
                        "DONE 1 4 2.0 4.0 stop 0 0 2 0 0 0 0 0.0 2 0 chunk=0 experts_streamed=0",
                    ],
                    "QUIT" => &[],
                    _ => &["ERR unexpected command"],
                };
                out.extend(frames.iter().map(|line| format!("{line}\n")));
            },
        );
        let mut tokens = Vec::new();
        let mut progresses = Vec::new();
        let done = session
            .generate(
                8,
                &StrataSampling::default(),
                &[1, 2, 3, 4],
                |token| tokens.push(token),
                |event| progresses.push(event),
                || false,
            )
            .unwrap();
        assert_eq!(tokens, [100, 101, 102, 103, 104, 105, 106, 107]);
        assert_eq!(progresses.first().unwrap().done, 3);
        assert_eq!(done.finish, "length");
        assert_eq!(done.reused, Some(0));

        tokens.clear();
        let done = session
            .generate(
                8,
                &StrataSampling::default(),
                &[2, 3, 4, 5],
                |token| tokens.push(token),
                |_| {},
                || true,
            )
            .unwrap();
        assert!(tokens.is_empty());
        assert_eq!(done.finish, "cancel");
        assert_eq!(done.reused, Some(1));
        assert!(session.is_reusable());

        let done = session
            .generate(
                8,
                &StrataSampling::default(),
                &[3, 4, 5, 6],
                |token| tokens.push(token),
                |_| {},
                || false,
            )
            .unwrap();
        assert_eq!(tokens, [303]);
        assert_eq!(done.finish, "eos");
        assert_eq!(done.reused, Some(2));
        session.shutdown().unwrap();
        assert_eq!(
            engine.lock().unwrap().written,
            [
                "GEN 8 1,2,3,4",
                "GEN 8 2,3,4,5",
                "STOP",
                "GEN 8 3,4,5,6",
                "QUIT"
            ],
        );
    }

    #[test]
    fn pinned_v0242_main_retires_on_invalid_reused_frames() {
        const DONE: &str = "DONE 1 4 2.0 4.0 stop 0 0 1 0 0 0 0 0.0 3 0 chunk=0 experts_streamed=0";
        const MALFORMED: &[&[&str]] = &[
            &["REUSED -1"],
            &["REUSED +1"],
            &["REUSED 1 extra"],
            &["REUSED 4097"],
            &["REUSED 2", "T 303", DONE],
            &["REUSED 1", "REUSED 1"],
            &["T 303", "REUSED 1"],
        ];
        for &frames in MALFORMED {
            let (mut session, _) = pinned_v0242_session(
                StrataDialect::V0242Main,
                &["READY 4096 stop hold holdb"],
                move |_, out| out.extend(frames.iter().map(|line| format!("{line}\n"))),
            );
            let result = session.generate(
                8,
                &StrataSampling::default(),
                &[1, 2, 3, 4],
                |_| {},
                |_| {},
                || false,
            );
            assert!(
                matches!(result, Err(StrataError::Protocol(message)) if message.contains("REUSED")),
                "{frames:?}"
            );
            assert!(!session.is_reusable());
        }
    }

    #[test]
    fn pinned_v0242_reused_is_main_only() {
        for (dialect, ready) in [
            (StrataDialect::V0242Muse, "READY 4096 stop"),
            (StrataDialect::Legacy, "READY max_ctx=4096 stop"),
        ] {
            let (mut session, _) = pinned_v0242_session(dialect, &[ready], |_, out| {
                out.push_back("REUSED 0\n".to_owned());
            });
            let result = session.generate(
                8,
                &StrataSampling::default(),
                &[1, 2],
                |_| {},
                |_| {},
                || false,
            );
            assert!(matches!(result, Err(StrataError::Protocol(_))));
            assert!(!session.is_reusable());
        }
    }

    #[test]
    fn pinned_v0242_stock_rejects_inconsistent_done_counts() {
        let mut accepted = Vec::new();
        for (dialect, ready, suffix) in [
            (
                StrataDialect::V0242Main,
                "READY 4096 stop hold holdb",
                " 0 0 0 0 0.0 2 0 chunk=0 experts_streamed=0",
            ),
            (StrataDialect::V0242Muse, "READY 4096 stop", ""),
        ] {
            for (kind, generated, prompt_tokens, reused) in [
                ("missing T frame", 2, 2, 0),
                ("wrong submitted prompt count", 1, 3, 0),
                ("excess reuse without REUSED", 1, 2, 3),
            ] {
                let (mut session, _) = pinned_v0242_session(dialect, &[ready], move |_, out| {
                    out.push_back("T 32\n".to_owned());
                    out.push_back(format!(
                        "DONE {generated} {prompt_tokens} 2.0 4.0 stop 0 0 {reused}{suffix}\n"
                    ));
                });
                if session
                    .generate(
                        8,
                        &StrataSampling::default(),
                        &[1, 2],
                        |_| {},
                        |_| {},
                        || false,
                    )
                    .is_ok()
                    || session.is_reusable()
                {
                    accepted.push((dialect.label(), kind));
                }
            }
        }
        assert!(
            accepted.is_empty(),
            "accepted inconsistent DONE: {accepted:?}"
        );
    }

    #[test]
    fn pinned_v0242_stock_cancellation_requires_the_submitted_prompt_count() {
        for (reported, valid) in [(0, false), (2, true)] {
            let (mut session, _) = pinned_v0242_session(
                StrataDialect::V0242Muse,
                &["READY 4096 stop"],
                move |command, out| {
                    if command == "STOP" {
                        out.push_back(format!("DONE 0 {reported} 2.0 0.0 cancel 0 0 0\n"));
                    } else {
                        out.push_back("PP 1 2 2.0 500.0\n".to_owned());
                    }
                },
            );
            let result = session.generate(
                8,
                &StrataSampling::default(),
                &[1, 2],
                |_| {},
                |_| {},
                || true,
            );
            if valid {
                assert_eq!(result.unwrap().finish, "cancel");
            } else {
                assert!(
                    matches!(result, Err(StrataError::Protocol(_))),
                    "{result:?}"
                );
            }
            assert_eq!(session.is_reusable(), valid);
        }
    }

    #[test]
    fn pinned_v0242_main_vram_never_writes_a_bare_command() {
        let (mut session, engine) = pinned_v0242_session(
            StrataDialect::V0242Main,
            &[
                "INFO context=16384 vram_elastic=1",
                "READY 16384 stop hold holdb",
            ],
            |command, out| {
                let reply = match command {
                    "VRAM 2048 1" => {
                        "VRAM reserve_mib=2048 expert_slots=10 cards=0:512:3000|1:128:2048 device=1"
                    }
                    "VRAM 3000 1" => {
                        "VRAM reserve_mib=3000 expert_slots=10 cards=0:512:3000|1:128:2048 device=0"
                    }
                    _ => "ERR unexpected command",
                };
                out.push_back(format!("{reply}\n"));
            },
        );
        assert!(!session.supports_vram_query());
        assert!(session.supports_vram_reserve());
        assert!(matches!(
            session.vram(None, None),
            Err(StrataError::InvalidCommand(_))
        ));
        assert_eq!(
            session.vram(Some(2048), Some(1)).unwrap().expert_slots,
            Some(10)
        );
        assert!(matches!(
            session.vram(Some(3000), Some(1)),
            Err(StrataError::Protocol(_))
        ));
        assert!(!session.is_reusable());
        assert_eq!(
            engine.lock().unwrap().written,
            ["VRAM 2048 1", "VRAM 3000 1"]
        );

        let (mut disabled, disabled_engine) = pinned_v0242_session(
            StrataDialect::V0242Main,
            &[
                "INFO context=16384 vram_elastic=0",
                "READY 16384 stop hold holdb",
            ],
            |_, _| {},
        );
        assert!(!disabled.supports_vram_reserve());
        assert!(matches!(
            disabled.vram(Some(2048), None),
            Err(StrataError::InvalidCommand(_))
        ));
        assert!(disabled_engine.lock().unwrap().written.is_empty());
    }

    #[test]
    fn session_end_to_end_handshake_stream_cancel_vram_err_and_quit() {
        let initial = VecDeque::from([
            "INFO backend=cpu\n".to_owned(),
            "READY max_ctx=16384 stop hold\n".to_owned(),
        ]);
        let engine = Arc::new(Mutex::new(MockEngine {
            written: Vec::new(),
            pending_lines: initial,
            current_line: String::new(),
            on_command: Box::new(|cmd, out| {
                if cmd.starts_with("GEN 4 ") {
                    out.push_back("PP 2/4 12.5ms 320.0 tok/s\n".to_owned());
                    out.push_back("PP 4/4 25.0ms 320.0 tok/s\n".to_owned());
                    out.push_back("T 101\n".to_owned());
                    out.push_back("T 102\n".to_owned());
                    out.push_back("DONE 2 4 25.0 18.0 eos\n".to_owned());
                } else if cmd.starts_with("GEN 10 ") {
                    out.push_back("T 201\n".to_owned());
                } else if cmd == "STOP" {
                    out.push_back("DONE 1 2 5.0 9.0 stopped\n".to_owned());
                } else if cmd == "VRAM 4096" {
                    out.push_back(
                        "VRAM expert_slots=1024 vram_free_mib=12000 cards=0:8000:12000\n"
                            .to_owned(),
                    );
                } else if cmd == "VRAM 999999" {
                    out.push_back("ERR reserve exceeds capacity\n".to_owned());
                }
            }),
        }));

        let mut session = StrataSession::connect(
            SharedReader(Arc::clone(&engine)),
            SharedWriter(Arc::clone(&engine)),
        )
        .expect("handshake");

        assert_eq!(session.ready().max_context, 16_384);
        assert!(session.ready().can_stop);
        assert_eq!(session.info_lines(), &["backend=cpu"]);

        // 1. Streaming PP + T + DONE
        let mut tokens = Vec::new();
        let mut progresses = Vec::new();
        let done = session
            .generate(
                4,
                &StrataSampling::default(),
                &[1, 2, 3, 4],
                |t| tokens.push(t),
                |p| progresses.push(p),
                || false,
            )
            .expect("normal GEN");
        assert_eq!(tokens, vec![101, 102]);
        assert_eq!(progresses.len(), 2);
        assert_eq!(progresses[0].done, 2);
        assert_eq!(progresses[0].total, 4);
        assert_eq!(progresses[0].prefill_tps_mean, Some(320.0));
        assert_eq!(done.finish, "eos");

        // 2. Mid-stream STOP cancellation
        let mut cancelled_tokens = Vec::new();
        let cancelled_done = session
            .generate(
                10,
                &StrataSampling {
                    temperature: Some(0.6),
                    ..Default::default()
                },
                &[5, 6],
                |t| cancelled_tokens.push(t),
                |_| {},
                || true,
            )
            .expect("cancelled GEN");
        assert_eq!(cancelled_tokens, vec![201]);
        assert_eq!(cancelled_done.finish, "cancel");

        // 3. VRAM live resize
        let vram = session.vram(Some(4096), None).expect("VRAM resize");
        assert_eq!(vram.expert_slots, Some(1024));
        assert_eq!(vram.per_device[0].free_mib, 12_000);

        // 4. ERR refusal
        let err = session.vram(Some(999_999), None).unwrap_err();
        assert!(
            matches!(err, StrataError::EngineError(ref msg) if msg == "reserve exceeds capacity")
        );

        // 5. QUIT
        session.shutdown().expect("shutdown");

        let recorded = engine.lock().unwrap().written.clone();
        assert_eq!(
            recorded,
            vec![
                "GEN 4 -- 1 2 3 4",
                "GEN 10 temp=0.6 -- 5 6",
                "STOP",
                "VRAM 4096",
                "VRAM 999999",
                "QUIT",
            ]
        );

        // Also verify EOF before READY fails cleanly
        let eof_err = StrataSession::connect(Cursor::new(b""), Vec::<u8>::new());
        assert!(matches!(eof_err, Err(StrataError::Protocol(_))));
    }
}
