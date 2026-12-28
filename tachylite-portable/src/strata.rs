//! Pure-Rust driver and wire protocol for the unmodified `strata-v0.2.42` (`strata --serve`) engine.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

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
}

/// Parses a `READY` handshake line from `strata --serve`.
pub fn parse_ready_line(line: &str) -> Result<StrataReady, StrataError> {
    let mut parts = line.trim().split_whitespace();
    if parts.next() != Some("READY") {
        return Err(StrataError::Protocol(format!(
            "expected READY line, got: {}",
            line.trim()
        )));
    }

    let mut max_context = None;
    let mut can_stop = false;
    let mut can_hold = false;
    let mut can_hold_batch = false;
    let mut multi_slots = 1u32;

    for token in parts {
        match token {
            "stop" => can_stop = true,
            "hold" => can_hold = true,
            "hold_batch" => can_hold_batch = true,
            _ => {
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
                        return Err(StrataError::Protocol(format!(
                            "unknown READY key: {key}"
                        )));
                    }
                }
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

    let mut cmd = format!("GEN {max_new}");

    if let Some(temp) = sampling.temperature {
        if !temp.is_finite() || temp < 0.0 {
            return Err(StrataError::InvalidCommand(format!(
                "temperature must be finite and >= 0: {temp}"
            )));
        }
        if temp > 0.0 {
            let _ = write!(cmd, " temp={temp}");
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
        let _ = write!(cmd, " top_k={top_k}");
    }
    if let Some(seed) = sampling.seed {
        let _ = write!(cmd, " seed={seed}");
    }

    cmd.push_str(" --");
    for id in token_ids {
        let _ = write!(cmd, " {id}");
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
    let mut parts = line.trim().split_whitespace();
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
    let finish = if raw_finish == "stopped" {
        "cancel".to_owned()
    } else {
        raw_finish.to_owned()
    };

    let mut done = StrataDone {
        generated,
        prompt_tokens,
        prompt_ms,
        decode_ms,
        finish,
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

    for token in parts {
        let Some((key, val)) = token.split_once('=') else {
            return Err(StrataError::Protocol(format!(
                "unexpected DONE field: {token}"
            )));
        };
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

    Ok(done)
}

/// Parses a `VRAM` reply line from `strata --serve`.
pub fn parse_vram_line(line: &str) -> Result<StrataVramReply, StrataError> {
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
        reply.raw.insert(key.to_owned(), val.to_owned());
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

/// Transport-generic synchronous session driving the `strata --serve` protocol.
pub struct StrataSession<R: BufRead, W: Write> {
    reader: R,
    writer: W,
    ready: StrataReady,
    info_lines: Vec<String>,
}

impl<R: BufRead, W: Write> StrataSession<R, W> {
    /// Performs the initial `READY` handshake over an already-connected line stream.
    pub fn connect(mut reader: R, writer: W) -> Result<Self, StrataError> {
        let mut info_lines = Vec::new();
        let mut line = String::new();
        loop {
            line.clear();
            let read = reader.read_line(&mut line)?;
            if read == 0 {
                return Err(StrataError::Protocol(
                    "unexpected EOF waiting for READY".to_owned(),
                ));
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if trimmed.starts_with("READY") {
                let ready = parse_ready_line(trimmed)?;
                return Ok(Self {
                    reader,
                    writer,
                    ready,
                    info_lines,
                });
            }
            if let Some(info) = trimmed.strip_prefix("INFO") {
                info_lines.push(info.trim().to_owned());
                continue;
            }
            if let Some(err) = parse_err_line(trimmed) {
                return Err(StrataError::EngineError(err));
            }
            return Err(StrataError::Protocol(format!(
                "unexpected handshake line before READY: {trimmed}"
            )));
        }
    }

    pub fn ready(&self) -> &StrataReady {
        &self.ready
    }

    pub fn info_lines(&self) -> &[String] {
        &self.info_lines
    }

    /// Executes one `GEN` turn, streaming `PP` progress and `T` tokens until `DONE` or `ERR`.
    ///
    /// When `should_cancel()` returns `true`, sends `STOP` once and continues draining until
    /// Strata emits its terminating `DONE` (or `ERR`) line.
    pub fn generate<FT, FP, FC>(
        &mut self,
        max_new: u32,
        sampling: &StrataSampling,
        token_ids: &[u32],
        mut on_token: FT,
        mut on_progress: FP,
        mut should_cancel: FC,
    ) -> Result<StrataDone, StrataError>
    where
        FT: FnMut(u32),
        FP: FnMut(StrataProgress),
        FC: FnMut() -> bool,
    {
        let cmd = format_gen_command(max_new, sampling, token_ids)?;
        self.write_line(&cmd)?;

        let mut stop_sent = false;
        let mut line = String::new();
        loop {
            line.clear();
            let read = self.reader.read_line(&mut line)?;
            if read == 0 {
                return Err(StrataError::Protocol(
                    "unexpected EOF before DONE".to_owned(),
                ));
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(tok_str) = trimmed.strip_prefix("T ") {
                let token_id = tok_str.trim().parse::<u32>().map_err(|_| {
                    StrataError::Protocol(format!("invalid T token id: {trimmed}"))
                })?;
                on_token(token_id);
                if !stop_sent && should_cancel() {
                    self.write_line("STOP")?;
                    stop_sent = true;
                }
            } else if trimmed.starts_with("PP ") {
                if let Some(progress) = parse_progress_line(trimmed) {
                    on_progress(progress);
                }
                if !stop_sent && should_cancel() {
                    self.write_line("STOP")?;
                    stop_sent = true;
                }
            } else if trimmed.starts_with("RESUME") {
                if !stop_sent && should_cancel() {
                    self.write_line("STOP")?;
                    stop_sent = true;
                }
            } else if let Some(info) = trimmed.strip_prefix("INFO") {
                self.info_lines.push(info.trim().to_owned());
            } else if trimmed.starts_with("DONE ") {
                return parse_done_line(trimmed);
            } else if let Some(err) = parse_err_line(trimmed) {
                return Err(StrataError::EngineError(err));
            } else {
                return Err(StrataError::Protocol(format!(
                    "unexpected wire line during GEN: {trimmed}"
                )));
            }
        }
    }

    /// Queries or adjusts live VRAM allocation via the `VRAM` command.
    pub fn vram(
        &mut self,
        reserve_mib: Option<u32>,
        device: Option<u32>,
    ) -> Result<StrataVramReply, StrataError> {
        let cmd = format_vram_command(reserve_mib, device)?;
        self.write_line(&cmd)?;

        let mut line = String::new();
        loop {
            line.clear();
            let read = self.reader.read_line(&mut line)?;
            if read == 0 {
                return Err(StrataError::Protocol(
                    "unexpected EOF before VRAM reply".to_owned(),
                ));
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(info) = trimmed.strip_prefix("INFO") {
                self.info_lines.push(info.trim().to_owned());
                continue;
            }
            if trimmed == "VRAM" || trimmed.starts_with("VRAM ") {
                return parse_vram_line(trimmed);
            }
            if let Some(err) = parse_err_line(trimmed) {
                return Err(StrataError::EngineError(err));
            }
            return Err(StrataError::Protocol(format!(
                "unexpected wire line for VRAM: {trimmed}"
            )));
        }
    }

    /// Sends `QUIT` and flushes the output stream.
    pub fn shutdown(mut self) -> Result<(), StrataError> {
        self.write_line("QUIT")
    }

    fn write_line(&mut self, line: &str) -> Result<(), StrataError> {
        self.writer.write_all(line.as_bytes())?;
        self.writer.write_all(b"\n")?;
        self.writer.flush()?;
        Ok(())
    }
}

/// Managed OS child process wrapping `StrataSession` with a `Drop` kill/reap guard.
pub struct StrataProcess {
    child: Child,
    session: Option<StrataSession<BufReader<ChildStdout>, BufWriter<ChildStdin>>>,
    reaped: bool,
}

impl StrataProcess {
    /// Spawns `strata --serve` from `spec` and completes the `READY` handshake.
    ///
    /// Kills and reaps the child if the handshake fails so no orphan process survives.
    pub fn spawn(spec: &StrataLaunchSpec) -> Result<Self, StrataError> {
        let mut cmd = Command::new(&spec.executable);
        cmd.args(spec.build_args())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());

        let mut child = cmd
            .spawn()
            .map_err(|e| StrataError::LaunchFailed(format!("{}: {e}", spec.executable.display())))?;

        let stdin = match child.stdin.take() {
            Some(stdin) => stdin,
            None => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(StrataError::LaunchFailed("missing child stdin pipe".into()));
            }
        };
        let stdout = match child.stdout.take() {
            Some(stdout) => stdout,
            None => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(StrataError::LaunchFailed(
                    "missing child stdout pipe".into(),
                ));
            }
        };

        match StrataSession::connect(BufReader::new(stdout), BufWriter::new(stdin)) {
            Ok(session) => Ok(Self {
                child,
                session: Some(session),
                reaped: false,
            }),
            Err(err) => {
                let _ = child.kill();
                let _ = child.wait();
                Err(err)
            }
        }
    }

    pub fn ready(&self) -> &StrataReady {
        self.session
            .as_ref()
            .expect("StrataProcess session present before shutdown")
            .ready()
    }

    pub fn info_lines(&self) -> &[String] {
        self.session
            .as_ref()
            .expect("StrataProcess session present before shutdown")
            .info_lines()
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
        self.session
            .as_mut()
            .expect("StrataProcess session present before shutdown")
            .generate(max_new, sampling, token_ids, on_token, on_progress, should_cancel)
    }

    pub fn vram(
        &mut self,
        reserve_mib: Option<u32>,
        device: Option<u32>,
    ) -> Result<StrataVramReply, StrataError> {
        self.session
            .as_mut()
            .expect("StrataProcess session present before shutdown")
            .vram(reserve_mib, device)
    }

    /// Sends `QUIT` and waits for the child process to exit cleanly.
    pub fn shutdown(mut self) -> Result<(), StrataError> {
        if let Some(session) = self.session.take() {
            let _ = session.shutdown();
        }
        let status_res = self.child.wait();
        self.reaped = true;
        status_res?;
        Ok(())
    }
}

impl Drop for StrataProcess {
    fn drop(&mut self) {
        if !self.reaped {
            drop(self.session.take());
            let _ = self.child.kill();
            let _ = self.child.wait();
            self.reaped = true;
        }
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
        let greedy = format_gen_command(128, &StrataSampling::default(), &[10, 20, 30])
            .expect("greedy GEN");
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
        assert!(matches!(err, StrataError::EngineError(ref msg) if msg == "reserve exceeds capacity"));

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
