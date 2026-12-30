//! Portable `strata --serve` worker bridging `tachylite-server` to `tachylite-portable::strata`.

mod gguf;
mod stock;
mod tool_prompt;
pub(crate) mod tools;

pub(crate) use stock::supports_messages;

use std::cell::Cell;
use std::fs::File;
use std::io::{self, BufReader, Read};
#[cfg(test)]
use std::io::{BufRead, Write};
use std::path::Path;
use std::sync::Arc;

use serde_json::{Value, json};
use tachylite_blackwell::v2::{TelemetryV2, TierHitsV2};
#[cfg(test)]
use tachylite_portable::strata::StrataSession;
use tachylite_portable::strata::{
    StrataDialect, StrataDone, StrataError, StrataLaunchSpec, StrataProcess, StrataProgress,
    StrataReady, StrataSampling, StrataVramReply,
};
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use crate::launch::LaunchConfig;
use crate::server::{
    CHAT_CONTROLS, ChatEvent, ChatWork, Control, Dispatch, NormalizedMessage, Work,
};

pub(crate) const MISSING_TOKENIZER_ERROR: &str =
    "no adjacent tokenizer.json found beside the GGUF model; chat tokenization is unavailable";
pub(crate) const STRATA_MAIN_PREFILL: u32 = 4096;
pub(crate) const STRATA_MAIN_SPEC: u32 = 2;

pub(crate) trait StrataDriver {
    fn ready(&self) -> &StrataReady;

    fn info_lines(&self) -> &[String];

    fn generate<FT, FP, FC>(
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
        FC: FnMut() -> bool;

    fn vram(
        &mut self,
        reserve_mib: Option<u32>,
        device: Option<u32>,
    ) -> Result<StrataVramReply, StrataError>;

    fn supports_vram_query(&self) -> bool;

    fn supports_vram_reserve(&self) -> bool;

    fn is_reusable(&self) -> bool;

    fn shutdown_with_reap(self) -> (Result<(), StrataError>, bool);
}

impl StrataDriver for StrataProcess {
    fn ready(&self) -> &StrataReady {
        self.ready()
    }

    fn info_lines(&self) -> &[String] {
        self.info_lines()
    }

    fn generate<FT, FP, FC>(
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
        self.generate(
            max_new,
            sampling,
            token_ids,
            on_token,
            on_progress,
            should_cancel,
        )
    }

    fn vram(
        &mut self,
        reserve_mib: Option<u32>,
        device: Option<u32>,
    ) -> Result<StrataVramReply, StrataError> {
        self.vram(reserve_mib, device)
    }

    fn supports_vram_query(&self) -> bool {
        self.supports_vram_query()
    }

    fn supports_vram_reserve(&self) -> bool {
        self.supports_vram_reserve()
    }

    fn is_reusable(&self) -> bool {
        self.is_reusable()
    }

    fn shutdown_with_reap(self) -> (Result<(), StrataError>, bool) {
        let (result, cleanup) = self.shutdown_with_outcome();
        (result, cleanup.is_reaped())
    }
}

#[cfg(test)]
impl<R: BufRead, W: Write> StrataDriver for StrataSession<R, W> {
    fn ready(&self) -> &StrataReady {
        self.ready()
    }

    fn info_lines(&self) -> &[String] {
        self.info_lines()
    }

    fn generate<FT, FP, FC>(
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
        self.generate(
            max_new,
            sampling,
            token_ids,
            on_token,
            on_progress,
            should_cancel,
        )
    }

    fn vram(
        &mut self,
        reserve_mib: Option<u32>,
        device: Option<u32>,
    ) -> Result<StrataVramReply, StrataError> {
        self.vram(reserve_mib, device)
    }

    fn supports_vram_query(&self) -> bool {
        self.supports_vram_query()
    }

    fn supports_vram_reserve(&self) -> bool {
        self.supports_vram_reserve()
    }

    fn is_reusable(&self) -> bool {
        self.is_reusable()
    }

    fn shutdown_with_reap(self) -> (Result<(), StrataError>, bool) {
        // This transport is synthetic and has no child process.
        let result = if self.is_reusable() {
            self.shutdown()
        } else {
            Ok(())
        };
        (result, true)
    }
}

pub(crate) struct PortableWorker<D: StrataDriver> {
    driver: D,
    dialect: StrataDialect,
    tokenizer: Option<Tokenizer>,
    stop_tokens: Vec<u32>,
    context: usize,
    usable: bool,
    draft_window: Option<u32>,
    draft_observed: bool,
}

impl<D: StrataDriver> PortableWorker<D> {
    fn from_driver(
        driver: D,
        context: usize,
        tokenizer: Option<Tokenizer>,
        dialect: StrataDialect,
    ) -> Self {
        let stop_tokens = tokenizer
            .as_ref()
            .filter(|_| dialect == StrataDialect::Legacy)
            .map(collect_stop_tokens)
            .unwrap_or_default();
        Self {
            driver,
            dialect,
            tokenizer,
            stop_tokens,
            context,
            usable: true,
            draft_window: None,
            draft_observed: false,
        }
    }

    fn is_reusable(&self) -> bool {
        self.usable && self.driver.is_reusable()
    }

    fn vram_observation(
        &mut self,
        reserve_mib: Option<u32>,
        device: Option<u32>,
        control: Option<&Control>,
    ) -> Result<StrataVramReply, StrataError> {
        let supported = match reserve_mib {
            Some(_) => self.driver.supports_vram_reserve(),
            None => self.driver.supports_vram_query(),
        };
        if !supported {
            return Err(StrataError::InvalidCommand(
                "the selected Strata runtime does not support this VRAM operation".into(),
            ));
        }
        let reply = self.driver.vram(reserve_mib, device)?;
        if let Some(control) = control {
            let cards = reply
                .per_device
                .iter()
                .map(|card| (card.device, card.mapped_mib, card.free_mib))
                .collect();
            control.observe_portable(reply.expert_slots, cards);
        }
        Ok(reply)
    }

    fn telemetry(&mut self, control: Option<&Control>) -> Result<TelemetryV2, StrataError> {
        // A bare VRAM command on stock v0.2.42 Main can reset the reserve.
        if self.driver.supports_vram_query() {
            self.vram_observation(None, None, control)?;
        }
        let ready = self.driver.ready();
        Ok(TelemetryV2 {
            arch: "strata-gguf".to_owned(),
            context_size: i32::try_from(self.effective_context()).unwrap_or(i32::MAX),
            kv_precision: "gguf".to_owned(),
            kv_bytes: -1,
            elastic_kv_ceiling: i64::from(ready.max_context),
            // Strata supplies global expert slots and device-wide mapped/free memory.
            experts_by_card: Vec::new(),
            off_card_expert_share: 0.0,
            tier_hits: TierHitsV2::default(),
            drafter_active: self.draft_observed,
            max_window: 0,
        })
    }

    fn vram_json(
        &mut self,
        reserve_mib: Option<u32>,
        device: Option<u32>,
        control: Option<&Control>,
    ) -> Result<Value, StrataError> {
        let reply = self.vram_observation(reserve_mib, device, control)?;
        let per_device: Vec<Value> = reply
            .per_device
            .iter()
            .map(|c| {
                json!({
                    "device": c.device,
                    "mapped_mib": c.mapped_mib,
                    "free_mib": c.free_mib,
                })
            })
            .collect();
        Ok(json!({
            "expert_slots": reply.expert_slots,
            "expert_cache_mib": reply.expert_cache_mib,
            "vram_free_mib": reply.vram_free_mib,
            "per_device": per_device,
            "raw": reply.raw,
        }))
    }

    fn finish_observation<T>(
        &self,
        control: &Control,
        result: Result<T, StrataError>,
    ) -> Result<T, String> {
        if !self.is_reusable() {
            control.retire();
        }
        result.map_err(|error| {
            log_strata_failure("VRAM observation", &error);
            "portable VRAM observation failed".into()
        })
    }

    fn effective_context(&self) -> usize {
        self.context.min(self.driver.ready().max_context as usize)
    }

    #[cfg(test)]
    fn chat_turn(&mut self, work: ChatWork) {
        self.chat_turn_inner(work, None);
    }

    fn chat_turn_inner(&mut self, work: ChatWork, control: Option<&Control>) {
        if work.accepted.is_closed() || work.events.is_closed() {
            return;
        }
        let Some(tokenizer) = &self.tokenizer else {
            let _ = work.accepted.send(Err(MISSING_TOKENIZER_ERROR));
            return;
        };
        let declarations = work.tools.as_deref().filter(|t| !t.is_empty());
        if work.enable_thinking
            || (declarations.is_some() && self.dialect == StrataDialect::Legacy)
            || work.messages.iter().any(|msg| {
                (!matches!(msg.role.as_str(), "system" | "user" | "assistant")
                    && !(declarations.is_some() && msg.role == "tool"))
                    || msg.reasoning_content.is_some()
                    || (declarations.is_none()
                        && (msg.tool_calls_json.is_some() || msg.name.is_some()))
                    || CHAT_CONTROLS
                        .iter()
                        .any(|marker| msg.content.contains(marker))
            })
            || work.sampling.min_p != 0.0
            || work.sampling.counter != 0
        {
            let _ = work.accepted.send(Err(
                "portable chat requires plain text and supported sampling",
            ));
            return;
        }
        let prompt = if let Some(tools) = declarations {
            match tool_prompt::render(self.dialect, &work.messages, tools) {
                Ok(text) => text,
                Err(reason) => {
                    let _ = work.accepted.send(Err(reason));
                    return;
                }
            }
        } else {
            stock::render(self.dialect, &work.messages)
        };
        // No token in either pinned profile represents more than 128 input
        // bytes. Avoid expanding an obviously impossible request in the BPE.
        if self.dialect != StrataDialect::Legacy
            && prompt.len()
                > self
                    .effective_context()
                    .saturating_sub(work.max_tokens)
                    .saturating_mul(128)
        {
            let _ = work
                .accepted
                .send(Err("the prompt and output exceed the context"));
            return;
        }
        let encoding = match tokenizer.encode(prompt.as_str(), false) {
            Ok(enc) => enc,
            Err(_) => {
                let _ = work
                    .accepted
                    .send(Err("could not tokenize portable prompt"));
                return;
            }
        };
        let prompt_ids = encoding.get_ids();
        if work.max_tokens == 0
            || prompt_ids.is_empty()
            || prompt_ids.len().saturating_add(work.max_tokens) > self.effective_context()
        {
            let _ = work
                .accepted
                .send(Err("the prompt and output exceed the context"));
            return;
        }
        if self.dialect != StrataDialect::Legacy
            && tokenizer.decode(prompt_ids, false).ok().as_deref() != Some(prompt.as_str())
        {
            let _ = work
                .accepted
                .send(Err("the GGUF cannot represent this prompt exactly"));
            return;
        }

        // Keep a terminal slot even if the consumer stops draining text.
        let Ok(terminal) = work.events.try_reserve() else {
            let _ = work
                .accepted
                .send(Err("portable chat output is unavailable"));
            return;
        };
        if work.accepted.send(Ok(())).is_err() {
            return;
        }

        let strata_sampling = StrataSampling {
            temperature: (!work.sampling.is_greedy()).then_some(work.sampling.temperature),
            top_p: (!work.sampling.is_greedy()).then_some(work.sampling.top_p),
            top_k: (!work.sampling.is_greedy() && work.sampling.top_k > 0)
                .then_some(work.sampling.top_k as u32),
            seed: (work.sampling.seed != 0).then_some(work.sampling.seed),
        };

        let mut generated_ids: Vec<u32> = Vec::new();
        let mut emitted = String::new();
        let mut decoder = tokenizer.decode_stream(true);
        let mut muse = stock::MuseReply::default();
        let mut received = 0;
        let mut stopped = false;
        let mut invalid_output = false;
        let cancel = Cell::new(false);
        let events = &work.events;
        let stop_tokens = &self.stop_tokens;

        let turn = self.driver.generate(
            work.max_tokens as u32,
            &strata_sampling,
            prompt_ids,
            |token| {
                if stopped || cancel.get() || events.is_closed() {
                    return;
                }
                received += 1;
                if received > work.max_tokens || tokenizer.id_to_token(token).is_none() {
                    invalid_output = true;
                    cancel.set(true);
                    return;
                }
                if declarations.is_some() {
                    // With tools enabled, publish only after validating the full
                    // response. Never stream a partial call or a private channel.
                    generated_ids.push(token);
                    return;
                }
                // Only visible IDs reach either decoder. Never buffer a private
                // Muse body in the stream or the final JSON reconciliation.
                match stock::classify(self.dialect, &mut muse, tokenizer, stop_tokens, token) {
                    stock::Piece::Hidden => return,
                    stock::Piece::Stop => {
                        stopped = true;
                        return;
                    }
                    stock::Piece::Invalid => {
                        cancel.set(true);
                        return;
                    }
                    stock::Piece::Text => {}
                }
                generated_ids.push(token);
                match decoder.step(token) {
                    Ok(Some(delta)) => {
                        if emitted.len().saturating_add(delta.len()) > MAX_VISIBLE_BYTES {
                            cancel.set(true);
                        } else {
                            emitted.push_str(&delta);
                            if events.try_send(ChatEvent::Text(delta)).is_err() {
                                cancel.set(true);
                            }
                        }
                    }
                    Ok(None) => {}
                    Err(_) => {
                        invalid_output = true;
                        cancel.set(true);
                    }
                }
            },
            |progress| {
                if let Some(control) = control {
                    control.observe_portable_progress(progress.done, progress.total);
                }
            },
            || cancel.get() || events.is_closed() || control.is_some_and(Control::cancelled),
        );

        if let Ok(done) = &turn
            && let Some(control) = control
        {
            control.observe_portable_turn(done.hits, done.lookups, done.ram_blobs, done.file_blobs);
        }
        let terminal_event = match turn {
            Ok(done)
                if !cancel.get()
                    && !events.is_closed()
                    && !control.is_some_and(Control::cancelled)
                    && (declarations.is_some()
                        || self.dialect != StrataDialect::V0242Muse
                        || done.finish == "length"
                        || matches!(muse, stock::MuseReply::User))
                    && done.finish != "cancel" =>
            {
                let decoded = if let Some(tools) = declarations {
                    let reply = tools::reply(
                        self.dialect,
                        tokenizer,
                        &generated_ids,
                        tools,
                        done.finish == "length",
                    );
                    match reply {
                        Ok(pieces) if pieces.len() <= events.capacity() => {
                            for piece in pieces {
                                if events.try_send(piece).is_err() {
                                    terminal.send(ChatEvent::Failed);
                                    return;
                                }
                            }
                            Ok(String::new())
                        }
                        _ => {
                            terminal.send(ChatEvent::Failed);
                            return;
                        }
                    }
                } else {
                    tokenizer.decode(&generated_ids, true)
                };
                match decoded
                    .as_deref()
                    .ok()
                    .and_then(|text| text.strip_prefix(&emitted))
                {
                    Some(tail)
                        if emitted.len().saturating_add(tail.len()) <= MAX_VISIBLE_BYTES
                            && (tail.is_empty()
                                || events.try_send(ChatEvent::Text(tail.to_owned())).is_ok()) =>
                    {
                        let finish = if !stopped && done.finish == "length" {
                            "length"
                        } else {
                            "stop"
                        };
                        let mut timings = json!({
                            "cache_n": done.reused.unwrap_or(0),
                            "prompt_n": done.prompt_read.unwrap_or(done.prompt_tokens),
                            "prompt_ms": done.prompt_ms,
                            "predicted_n": done.generated,
                            "predicted_ms": done.decode_ms,
                        });
                        if self.draft_window.is_some() {
                            // READY alone cannot establish that any proposals ran.
                            // The stock DONE counters cover this completed turn.
                            self.draft_observed |= done.drafts_offered.is_some_and(|n| n > 0);
                            timings["drafts_offered"] = json!(done.drafts_offered);
                            timings["drafts_accepted"] = json!(done.drafts_accepted);
                        }
                        ChatEvent::Complete {
                            finish,
                            usage: json!({
                                "prompt_tokens": done.prompt_tokens,
                                "completion_tokens": done.generated,
                                "total_tokens": done.prompt_tokens.saturating_add(done.generated),
                            }),
                            timings,
                        }
                    }
                    Some(_) => ChatEvent::Failed,
                    None => {
                        invalid_output = true;
                        ChatEvent::Failed
                    }
                }
            }
            Ok(_) => ChatEvent::Failed,
            Err(ref error) => {
                log_strata_failure("generation", error);
                ChatEvent::Failed
            }
        };
        if invalid_output {
            self.usable = false;
        }
        if !self.is_reusable()
            && let Some(control) = control
        {
            control.retire();
        }
        terminal.send(terminal_event);
    }

    #[cfg(test)]
    fn shutdown(self) -> Result<(), StrataError> {
        self.driver.shutdown_with_reap().0
    }
}

const MAX_VISIBLE_BYTES: usize = 16 * 1024 * 1024;

fn log_strata_failure(operation: &str, error: &StrataError) {
    let class = match error {
        StrataError::Io(_) => "I/O",
        StrataError::Protocol(_) => "protocol",
        StrataError::EngineError(_) => "child refusal",
        StrataError::InvalidCommand(_) => "invalid command",
        StrataError::LaunchFailed(_) => "launch",
        StrataError::Cancelled => "cancelled",
        StrataError::Timeout(_) => "timeout",
        StrataError::Retired => "retired session",
        StrataError::Startup { source, .. } => {
            log_strata_failure(operation, source);
            return;
        }
        StrataError::ExitFailed(_) => "unsuccessful exit",
        StrataError::CleanupUnconfirmed => "unconfirmed exit",
    };
    eprintln!("tachylite-server portable {operation}: {class}");
}

pub(crate) fn launch_spec_from_config(config: &LaunchConfig) -> io::Result<StrataLaunchSpec> {
    let executable = config
        .strata_bin
        .clone()
        .ok_or_else(|| io::Error::other("portable mode requires --strata-bin <path>"))?;
    config.validate_strata().map_err(io::Error::other)?;
    let mut extra_args = Vec::new();
    if let Some(format) = &config.strata_kv {
        extra_args.extend(["--kv".to_owned(), format.clone()]);
    }
    if let Some(files) = &config.strata_main_files {
        extra_args.extend(["--pack".into(), files.pack.to_string_lossy().into_owned()]);
        if let Some(ple) = &files.ple {
            extra_args.extend([
                "--native-dense-gguf".into(),
                config.model.to_string_lossy().into_owned(),
                "--ple-gguf".into(),
                ple.to_string_lossy().into_owned(),
            ]);
        }
        if let Some(profile) = &files.expert_profile {
            extra_args.extend([
                "--expert-profile".into(),
                profile.to_string_lossy().into_owned(),
            ]);
        }
        if files.mmap_experts {
            // Keep both the expert arena and the PLE table file-backed under
            // low host commit. A VRAM reserve alone changes neither allocation.
            extra_args.extend(["--mmap-experts".into(), "--ple-io".into(), "direct".into()]);
        }
        // The donor requires a window of at least two for native IQ packs.
        extra_args.extend([
            "--expert-cache".into(),
            "auto".into(),
            "--prefill".into(),
            STRATA_MAIN_PREFILL.to_string(),
            "--spec".into(),
            config
                .draft_window()
                .unwrap_or(STRATA_MAIN_SPEC)
                .to_string(),
        ]);
        if let (Some(pack), Some(vocab)) = (&config.strata_draft, &config.strata_draft_vocab) {
            // Strata 64056e7 Qwen4 NVIDIA uses block-input taps. The vocabulary
            // is a shortlist only. Never load an MTP layer or silently fall back.
            extra_args.extend([
                "--draft".into(),
                "dflash2".into(),
                "--draft-model".into(),
                pack.to_string_lossy().into_owned(),
                "--draft-fallback".into(),
                "none".into(),
                "--mtp-draft-vocab".into(),
                vocab.to_string_lossy().into_owned(),
                "--draft-conf".into(),
                "0.35".into(),
                "--draft-tap".into(),
                "block-input".into(),
                "--suffix-draft".into(),
                "0".into(),
                "--lookup-max-t".into(),
                "0".into(),
            ]);
        }
    } else if let Some(depth) = config.draft_window() {
        extra_args.extend([
            "--draft-k".into(),
            depth.to_string(),
            "--suffix".into(),
            "0".into(),
        ]);
    }
    Ok(StrataLaunchSpec {
        executable,
        model_path: config.model.clone(),
        mmproj_path: config.mmproj.clone(),
        draft_model_path: config
            .strata_draft
            .clone()
            .filter(|_| config.strata_dialect == StrataDialect::V0242Muse),
        ctx_size: Some(config.context as u32),
        vram_elastic_mib: config.vram_reserve_mib.map(|v| v.get()),
        extra_args,
    })
}

// Validate a narrow, fixture-covered plain ChatML profile. An ordinary sidecar does not
// establish model compatibility. GGUFs without the embedded tokenizer profile remain usable
// for non-chat operations once the process has acknowledged READY.
const CHATML_TEMPLATE: &str = "{% for message in messages %}{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}";
const MAX_TOKENIZER_BYTES: usize = 32 * 1024 * 1024;
const MAX_METADATA_BYTES: u64 = 64 * 1024 * 1024;
const BAD_TOKENIZER: &str = "the adjacent portable tokenizer is malformed or unreadable";
const UNBOUND_TOKENIZER: &str = "the model does not verify the adjacent tokenizer profile";
const BAD_TEMPLATE: &str = "the model does not declare the supported plain ChatML template";

fn load_adjacent_tokenizer(model: &Path) -> Result<Tokenizer, &'static str> {
    let sidecar = model
        .parent()
        .ok_or(MISSING_TOKENIZER_ERROR)?
        .join("tokenizer.json");
    let sidecar = File::open(sidecar).map_err(|error| {
        if error.kind() == io::ErrorKind::NotFound {
            MISSING_TOKENIZER_ERROR
        } else {
            BAD_TOKENIZER
        }
    })?;
    let mut bytes = Vec::new();
    sidecar
        .take(MAX_TOKENIZER_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| BAD_TOKENIZER)?;
    if bytes.len() > MAX_TOKENIZER_BYTES {
        return Err(BAD_TOKENIZER);
    }
    let document: Value = serde_json::from_slice(&bytes).map_err(|_| BAD_TOKENIZER)?;
    let tokenizer = Tokenizer::from_bytes(&bytes).map_err(|_| BAD_TOKENIZER)?;
    if tokenizer.get_truncation().is_some() || tokenizer.get_padding().is_some() {
        return Err(UNBOUND_TOKENIZER);
    }

    let model = File::open(model).map_err(|_| UNBOUND_TOKENIZER)?;
    let mut metadata = BufReader::new(model.take(MAX_METADATA_BYTES));
    verify_tokenizer_binding(&mut metadata, &document, &tokenizer)?;
    Ok(tokenizer)
}

fn verify_tokenizer_binding(
    metadata: &mut impl Read,
    sidecar: &Value,
    tokenizer: &Tokenizer,
) -> Result<(), &'static str> {
    let matched =
        compare_gguf_metadata(metadata, sidecar, tokenizer).map_err(|_| UNBOUND_TOKENIZER)?;
    if matched.template != Some(true) {
        return Err(BAD_TEMPLATE);
    }
    let end_id = tokenizer
        .token_to_id("<|im_end|>")
        .ok_or(UNBOUND_TOKENIZER)?;
    if matched.embedding != Some(true)
        || matched.vocabulary != Some(true)
        || matched.eos != Some(end_id)
    {
        return Err(UNBOUND_TOKENIZER);
    }
    let special = tokenizer.get_added_tokens_decoder();
    for marker in ["<|im_start|>", "<|im_end|>"] {
        let token = tokenizer
            .encode(marker, false)
            .map_err(|_| UNBOUND_TOKENIZER)?;
        let [id] = token.get_ids() else {
            return Err(UNBOUND_TOKENIZER);
        };
        if special
            .get(id)
            .is_none_or(|entry| !entry.special || entry.content != marker)
        {
            return Err(UNBOUND_TOKENIZER);
        }
    }
    Ok(())
}

#[derive(Default)]
struct GgufTokenizerMatch {
    template: Option<bool>,
    embedding: Option<bool>,
    vocabulary: Option<bool>,
    eos: Option<u32>,
}

fn compare_gguf_metadata(
    reader: &mut impl Read,
    sidecar: &Value,
    tokenizer: &Tokenizer,
) -> io::Result<GgufTokenizerMatch> {
    let mut magic = [0; 4];
    reader.read_exact(&mut magic)?;
    if &magic != b"GGUF" || !matches!(read_u32(reader)?, 2 | 3) {
        return Err(io::Error::other("unsupported GGUF header"));
    }
    let _tensor_count = read_u64(reader)?;
    let fields = read_u64(reader)?;
    if fields > 65_536 {
        return Err(io::Error::other("too many GGUF metadata entries"));
    }
    let mut matched = GgufTokenizerMatch::default();
    for _ in 0..fields {
        let key = read_gguf_bytes(reader, 65_536)?;
        let kind = read_u32(reader)?;
        match key.as_slice() {
            b"tokenizer.chat_template" if kind == 8 && matched.template.is_none() => {
                let value = read_gguf_bytes(reader, 65_536)?;
                matched.template = Some(value == CHATML_TEMPLATE.as_bytes());
            }
            b"tokenizer.huggingface.json" if kind == 8 && matched.embedding.is_none() => {
                let bytes = read_gguf_bytes(reader, MAX_TOKENIZER_BYTES)?;
                let embedded = serde_json::from_slice::<Value>(&bytes).ok();
                matched.embedding = Some(embedded.as_ref() == Some(sidecar));
            }
            b"tokenizer.ggml.tokens" if kind == 9 && matched.vocabulary.is_none() => {
                matched.vocabulary = Some(compare_vocabulary(reader, tokenizer)?);
            }
            b"tokenizer.ggml.eos_token_id" if kind == 4 && matched.eos.is_none() => {
                matched.eos = Some(read_u32(reader)?);
            }
            b"tokenizer.chat_template"
            | b"tokenizer.huggingface.json"
            | b"tokenizer.ggml.tokens"
            | b"tokenizer.ggml.eos_token_id" => {
                return Err(io::Error::other(
                    "invalid or duplicate GGUF tokenizer profile field",
                ));
            }
            _ => skip_gguf_value(reader, kind)?,
        }
    }
    Ok(matched)
}

fn compare_vocabulary(reader: &mut impl Read, tokenizer: &Tokenizer) -> io::Result<bool> {
    let kind = read_u32(reader)?;
    let count = read_u64(reader)?;
    if kind != 8 || count > 1_000_000 {
        return Err(io::Error::other("invalid GGUF vocabulary array"));
    }
    let mut same = count == tokenizer.get_vocab_size(true) as u64;
    for index in 0..count {
        let token = read_gguf_bytes(reader, 65_536)?;
        if same {
            same = tokenizer
                .id_to_token(index as u32)
                .is_some_and(|text| text.as_bytes() == token);
        }
    }
    Ok(same)
}

fn read_gguf_bytes(reader: &mut impl Read, max: usize) -> io::Result<Vec<u8>> {
    let length = read_u64(reader)?;
    if length > max as u64 {
        return Err(io::Error::other("oversize GGUF metadata string"));
    }
    let mut value = vec![0; length as usize];
    reader.read_exact(&mut value)?;
    Ok(value)
}

fn skip_gguf_value(reader: &mut impl Read, kind: u32) -> io::Result<()> {
    let (kind, count) = if kind == 9 {
        (read_u32(reader)?, read_u64(reader)?)
    } else {
        (kind, 1)
    };
    if kind == 8 {
        if count > 1_000_000 {
            return Err(io::Error::other("oversize GGUF metadata array"));
        }
        for _ in 0..count {
            let length = read_u64(reader)?;
            skip_gguf_bytes(reader, length)?;
        }
        return Ok(());
    }
    let width = match kind {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        10..=12 => 8,
        _ => return Err(io::Error::other("unsupported GGUF metadata value")),
    };
    let length = count
        .checked_mul(width)
        .ok_or_else(|| io::Error::other("oversize GGUF array"))?;
    skip_gguf_bytes(reader, length)
}

fn skip_gguf_bytes(reader: &mut impl Read, length: u64) -> io::Result<()> {
    let consumed = io::copy(&mut reader.take(length), &mut io::sink())?;
    if consumed != length {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "short GGUF header",
        ));
    }
    Ok(())
}

fn read_u32(reader: &mut impl Read) -> io::Result<u32> {
    let mut bytes = [0; 4];
    reader.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes))
}

fn read_u64(reader: &mut impl Read) -> io::Result<u64> {
    let mut bytes = [0; 8];
    reader.read_exact(&mut bytes)?;
    Ok(u64::from_le_bytes(bytes))
}

pub(crate) fn spawn_worker(
    launch: LaunchConfig,
    control: Arc<Control>,
    queue: mpsc::Receiver<Dispatch>,
) -> tokio::task::JoinHandle<io::Result<()>> {
    tokio::task::spawn_blocking(move || {
        let spec = launch_spec_from_config(&launch)?;
        let tokenizer = match gguf::load(&launch.model, launch.strata_dialect) {
            Ok(tokenizer) => Some(tokenizer),
            Err(reason) => {
                control.chat_unavailable(reason);
                None
            }
        };
        let process = match StrataProcess::spawn_with_dialect(&spec, launch.strata_dialect) {
            Ok(process) => process,
            Err(error) => {
                log_strata_failure("startup", &error);
                control.retire();
                if let StrataError::Startup { cleanup, .. } = &error {
                    control.cleanup(cleanup.is_reaped());
                }
                return Err(io::Error::other("portable model did not become ready"));
            }
        };
        let mut worker = PortableWorker::from_driver(
            process,
            launch.context as usize,
            tokenizer,
            launch.strata_dialect,
        );
        worker.draft_window = launch.draft_window();
        drive_worker(worker, control, queue, launch.strata_dialect)
    })
}

// Stock children emit one summary before READY. Never combine partial records,
// forward arbitrary diagnostics or infer storage precision from launch options.
fn startup_kv(
    dialect: StrataDialect,
    context: u32,
    info: &[String],
) -> Option<(&'static str, Option<&'static str>)> {
    let mut summary = None;
    let mut fields = std::collections::BTreeMap::new();
    for (index, line) in info.iter().enumerate() {
        for token in line.split_ascii_whitespace() {
            let (key, value) = token.split_once('=').unwrap_or((token, ""));
            if matches!(key, "context" | "arch" | "kv" | "kv_global" | "kv_swa")
                && (*summary.get_or_insert(index) != index || fields.insert(key, value).is_some())
            {
                return None;
            }
        }
    }
    let (format, swa) = match dialect {
        StrataDialect::V0242Main
            if fields.len() == 2 && fields.get("context")?.parse::<u32>().ok()? == context =>
        {
            (*fields.get("kv")?, None)
        }
        StrataDialect::V0242Muse if fields.len() == 3 && *fields.get("arch")? == "muse-glimmer" => {
            let swa = match *fields.get("kv_swa")? {
                "fp16" => "fp16",
                "q8_0" => "q8_0",
                _ => return None,
            };
            (*fields.get("kv_global")?, Some(swa))
        }
        _ => return None,
    };
    let precision = crate::launch::strata_kv_formats(dialect)
        .iter()
        .copied()
        .find(|&name| name != "auto" && name == format)?;
    Some((precision, swa))
}

fn publish_portable_ready<D: StrataDriver>(
    worker: &PortableWorker<D>,
    control: &Control,
    dialect: StrataDialect,
) {
    let ready = worker.driver.ready();
    let effective_context = worker.effective_context();
    if effective_context <= 1 {
        control.chat_unavailable("portable READY context does not allow a chat turn");
    }
    let kv = startup_kv(dialect, ready.max_context, worker.driver.info_lines());
    control.portable_protocol(dialect, worker.draft_window, kv);
    control.portable_vram_support(
        worker.driver.supports_vram_query(),
        worker.driver.supports_vram_reserve(),
    );
    control.portable_ready(
        effective_context,
        worker.tokenizer.is_some() && effective_context > 1,
        ready.can_stop,
        ready.can_hold,
        ready.can_hold_batch,
        ready.multi_slots,
    );
}

fn drive_worker<D: StrataDriver>(
    mut worker: PortableWorker<D>,
    control: Arc<Control>,
    mut queue: mpsc::Receiver<Dispatch>,
    dialect: StrataDialect,
) -> io::Result<()> {
    publish_portable_ready(&worker, &control, dialect);

    while let Some(dispatch) = queue.blocking_recv() {
        let Some((work, _running)) = dispatch.start() else {
            continue;
        };
        match work {
            Work::Status { reply } => {
                if !reply.is_closed() {
                    let result = worker.telemetry(Some(&control));
                    let _ = reply.send(worker.finish_observation(&control, result));
                }
            }
            Work::VramQuery {
                reserve_mib,
                device,
                reply,
            } => {
                if !reply.is_closed() {
                    let result = worker.vram_json(reserve_mib, device, Some(&control));
                    let _ = reply.send(worker.finish_observation(&control, result));
                }
            }
            Work::Vram {
                vram_reserve_mib,
                reply,
            } => {
                if !reply.is_closed() {
                    let result = worker
                        .vram_observation(Some(vram_reserve_mib as u32), None, Some(&control))
                        .map(|v| {
                            v.expert_slots
                                .and_then(|slots| i64::try_from(slots).ok())
                                .unwrap_or(0)
                        });
                    let _ = reply.send(worker.finish_observation(&control, result));
                }
            }
            Work::KvTrim { reply, .. } => {
                let _ = reply.send(Err(
                    "kv trim is not supported by the portable strata backend".into(),
                ));
            }
            Work::Chat(chat_work) => worker.chat_turn_inner(chat_work, Some(&control)),
        }
        if !worker.is_reusable() {
            break;
        }
    }

    control.retire();
    let (result, reaped) = worker.driver.shutdown_with_reap();
    control.cleanup(reaped);
    result.map_err(|error| {
        log_strata_failure("cleanup", &error);
        io::Error::other("portable child shutdown failed")
    })
}

fn render_chat_prompt(messages: &[NormalizedMessage]) -> String {
    let mut prompt = String::new();
    for msg in messages {
        prompt.push_str("<|im_start|>");
        prompt.push_str(&msg.role);
        prompt.push('\n');
        prompt.push_str(&msg.content);
        prompt.push_str("<|im_end|>\n");
    }
    prompt.push_str("<|im_start|>assistant\n");
    prompt
}

fn collect_stop_tokens(tokenizer: &Tokenizer) -> Vec<u32> {
    let mut stops = Vec::new();
    let special = tokenizer.get_added_tokens_decoder();
    for candidate in &CHAT_CONTROLS[1..] {
        if let Some(id) = tokenizer.token_to_id(candidate)
            && special.get(&id).is_some_and(|token| token.special)
            && !stops.contains(&id)
        {
            stops.push(id);
        }
    }
    stops
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::StatusCode;
    use std::collections::VecDeque;
    use std::num::NonZeroU32;
    use std::path::PathBuf;
    use std::sync::Mutex;
    use std::time::{Duration, Instant, SystemTime};
    use tachylite_blackwell::v2::{DraftModeV2, GpuModeV2, KvPrecisionV2, SamplingConfigV2};
    use tokenizers::AddedToken;
    use tokenizers::models::bpe::{BPE, Vocab};
    use tokio::sync::oneshot;

    use crate::launch::StrataMainFiles;
    use crate::server::tests::{BEARER, http_roundtrip, portable_fixture};

    struct MockEngine {
        written: Vec<String>,
        pending_lines: VecDeque<String>,
        current_line: String,
        on_command: Box<dyn FnMut(&str, &mut VecDeque<String>) + Send>,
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

    fn test_tokenizer() -> Tokenizer {
        let vocab: Vocab = [
            ("<unk>".to_owned(), 0),
            ("<|im_start|>".to_owned(), 1),
            ("<|im_end|>".to_owned(), 2),
            ("user".to_owned(), 3),
            ("assistant".to_owned(), 4),
            ("hi".to_owned(), 5),
            ("hello".to_owned(), 6),
            (" ".to_owned(), 7),
            ("world".to_owned(), 8),
            ("\n".to_owned(), 9),
        ]
        .into_iter()
        .collect();
        let bpe = BPE::builder()
            .vocab_and_merges(vocab, vec![])
            .unk_token("<unk>".to_owned())
            .fuse_unk(true)
            .build()
            .expect("test BPE");
        let mut tokenizer = Tokenizer::new(bpe);
        tokenizer
            .add_special_tokens([
                AddedToken::from("<|im_start|>", true),
                AddedToken::from("<|im_end|>", true),
            ])
            .unwrap();
        tokenizer
    }

    type ScriptedWorker = PortableWorker<StrataSession<SharedReader, SharedWriter>>;

    fn connect_scripted_worker(
        tokenizer: Option<Tokenizer>,
        context: usize,
        ready: &str,
        respond: impl FnMut(&str, &mut VecDeque<String>) + Send + 'static,
    ) -> (ScriptedWorker, Arc<Mutex<MockEngine>>) {
        connect_scripted_dialect(tokenizer, context, StrataDialect::Legacy, &[ready], respond)
    }

    fn connect_scripted_dialect(
        tokenizer: Option<Tokenizer>,
        context: usize,
        dialect: StrataDialect,
        startup: &[&str],
        respond: impl FnMut(&str, &mut VecDeque<String>) + Send + 'static,
    ) -> (ScriptedWorker, Arc<Mutex<MockEngine>>) {
        let engine = Arc::new(Mutex::new(MockEngine {
            written: Vec::new(),
            pending_lines: startup.iter().map(|line| (*line).to_owned()).collect(),
            current_line: String::new(),
            on_command: Box::new(respond),
        }));
        let session = StrataSession::connect_with_dialect(
            SharedReader(Arc::clone(&engine)),
            SharedWriter(Arc::clone(&engine)),
            dialect,
        )
        .expect("connect mock strata");
        (
            PortableWorker::from_driver(session, context, tokenizer, StrataDialect::Legacy),
            engine,
        )
    }

    fn connect_mock_worker(
        tokenizer: Option<Tokenizer>,
    ) -> (ScriptedWorker, Arc<Mutex<MockEngine>>) {
        connect_scripted_worker(
            tokenizer,
            16_384,
            "READY max_ctx=16384 stop hold multi=2\n",
            |cmd, out| {
                if cmd == "VRAM" {
                    out.push_back(
                        "VRAM expert_slots=4096 expert_cache_mib=8192 vram_free_mib=16000 cards=0:8192:16000|1:0:24000\n".to_owned(),
                    );
                } else if cmd == "VRAM 2048" {
                    out.push_back(
                        "VRAM expert_slots=3072 expert_cache_mib=6144 vram_free_mib=14000 cards=0:6144:14000\n".to_owned(),
                    );
                } else if cmd.starts_with("GEN ") {
                    out.push_back("PP 5/5 4.2ms 1190.0 tok/s\n".to_owned());
                    out.push_back("T 6\n".to_owned());
                    out.push_back("T 7\n".to_owned());
                    out.push_back("T 8\n".to_owned());
                    out.push_back("T 2\n".to_owned());
                    out.push_back("T 6\n".to_owned());
                    out.push_back("DONE 5 5 4.2 12.5 eos reused=1\n".to_owned());
                }
            },
        )
    }

    #[test]
    fn per_device_mapping_is_not_expert_telemetry() {
        let (mut worker, _) = connect_mock_worker(None);
        let telemetry = worker.telemetry(None).expect("portable status");
        assert!(telemetry.experts_by_card.is_empty());
        assert_eq!(telemetry.max_window, 0);
    }

    #[test]
    fn vram_json_query_and_update() {
        let (mut worker, engine) = connect_mock_worker(Some(test_tokenizer()));

        let before = worker
            .vram_json(None, None, None)
            .expect("VRAM observation");
        assert_eq!(before["expert_slots"], 4096);
        assert_eq!(before["vram_free_mib"], 16_000);
        assert_eq!(before["per_device"][0]["free_mib"], 16_000);
        assert_eq!(before["per_device"][1]["free_mib"], 24_000);

        let vram = worker.vram_json(Some(2048), None, None).expect("vram_json");
        assert_eq!(vram["expert_slots"], 3072);
        assert_eq!(vram["vram_free_mib"], 14_000);
        assert_eq!(vram["per_device"][0]["device"], 0);
        assert_eq!(vram["per_device"][0]["mapped_mib"], 6144);
        assert_eq!(vram["per_device"][0]["free_mib"], 14_000);

        worker.shutdown().expect("shutdown");
        let written = engine.lock().unwrap().written.clone();
        assert_eq!(written, vec!["VRAM", "VRAM 2048", "QUIT"]);
    }

    #[test]
    fn chat_turn_streams_tokens_and_rejects_missing_tokenizer() {
        let (mut worker, engine) = connect_mock_worker(Some(test_tokenizer()));
        let (accepted_tx, accepted_rx) = oneshot::channel();
        let (events_tx, mut events_rx) = mpsc::channel(16);

        worker.chat_turn(ChatWork {
            messages: vec![NormalizedMessage {
                role: "user".into(),
                content: "hi".into(),
                reasoning_content: None,
                tool_calls_json: None,
                name: None,
            }],
            max_tokens: 32,
            sampling: SamplingConfigV2::default(),
            enable_thinking: false,
            tools: None,
            accepted: accepted_tx,
            events: events_tx,
        });

        assert_eq!(accepted_rx.blocking_recv().unwrap(), Ok(()));

        let mut text = String::new();
        let mut completed = None;
        while let Some(ev) = events_rx.blocking_recv() {
            match ev {
                ChatEvent::Text(chunk) => text.push_str(&chunk),
                ChatEvent::Complete {
                    finish,
                    usage,
                    timings,
                } => {
                    completed = Some((finish, usage, timings));
                    break;
                }
                other => panic!(
                    "unexpected event: {}",
                    match other {
                        ChatEvent::Reasoning(_) => "reasoning",
                        ChatEvent::ToolCall(_) => "tool",
                        ChatEvent::Failed => "failed",
                        _ => "other",
                    }
                ),
            }
        }
        assert_eq!(text.replace(' ', ""), "helloworld");
        let (finish, usage, timings) = completed.expect("complete event");
        assert_eq!(finish, "stop");
        assert_eq!(usage["completion_tokens"], 5);
        assert_eq!(usage["prompt_tokens"], 5);
        assert_eq!(timings["cache_n"], 1);
        assert_eq!(timings["predicted_n"], 5);

        worker.shutdown().expect("shutdown");
        assert!(
            engine
                .lock()
                .unwrap()
                .written
                .iter()
                .any(|c| c.starts_with("GEN 32 -- "))
        );

        // Without an adjacent tokenizer.json, chat_turn returns MISSING_TOKENIZER_ERROR cleanly.
        let (mut no_tok_worker, _) = connect_mock_worker(None);
        let (acc_tx, acc_rx) = oneshot::channel();
        let (ev_tx, _ev_rx) = mpsc::channel(4);
        no_tok_worker.chat_turn(ChatWork {
            messages: vec![NormalizedMessage {
                role: "user".into(),
                content: "hi".into(),
                reasoning_content: None,
                tool_calls_json: None,
                name: None,
            }],
            max_tokens: 16,
            sampling: SamplingConfigV2::default(),
            enable_thinking: false,
            tools: None,
            accepted: acc_tx,
            events: ev_tx,
        });
        assert_eq!(
            acc_rx.blocking_recv().unwrap(),
            Err(MISSING_TOKENIZER_ERROR)
        );
    }

    #[test]
    fn generation_respects_negotiated_context() {
        let (mut worker, engine) = connect_mock_worker(Some(test_tokenizer()));
        worker.context = 32_768;
        let (accepted, acceptance) = oneshot::channel();
        let (events, _output) = mpsc::channel(16);
        worker.chat_turn(ChatWork {
            messages: vec![NormalizedMessage {
                role: "user".into(),
                content: "hi".into(),
                reasoning_content: None,
                tool_calls_json: None,
                name: None,
            }],
            max_tokens: 16_384,
            sampling: SamplingConfigV2::default(),
            enable_thinking: false,
            tools: None,
            accepted,
            events,
        });
        assert_eq!(
            acceptance.blocking_recv().unwrap(),
            Err("the prompt and output exceed the context")
        );
        assert!(engine.lock().unwrap().written.is_empty());
    }

    fn gguf_profile(tokenizer: &Tokenizer, template: &str, token_override: Option<u32>) -> Vec<u8> {
        fn string(out: &mut Vec<u8>, value: &str) {
            out.extend((value.len() as u64).to_le_bytes());
            out.extend(value.as_bytes());
        }

        let mut header = b"GGUF".to_vec();
        header.extend(3u32.to_le_bytes());
        header.extend(0u64.to_le_bytes());
        header.extend(4u64.to_le_bytes());
        string(&mut header, "tokenizer.chat_template");
        header.extend(8u32.to_le_bytes());
        string(&mut header, template);
        string(&mut header, "tokenizer.huggingface.json");
        header.extend(8u32.to_le_bytes());
        string(&mut header, &tokenizer.to_string(false).unwrap());
        string(&mut header, "tokenizer.ggml.tokens");
        header.extend(9u32.to_le_bytes());
        header.extend(8u32.to_le_bytes());
        let size = tokenizer.get_vocab_size(true);
        header.extend((size as u64).to_le_bytes());
        for id in 0..size as u32 {
            let token = tokenizer.id_to_token(id).unwrap();
            string(
                &mut header,
                if Some(id) == token_override {
                    "wrong"
                } else {
                    &token
                },
            );
        }
        string(&mut header, "tokenizer.ggml.eos_token_id");
        header.extend(4u32.to_le_bytes());
        header.extend(tokenizer.token_to_id("<|im_end|>").unwrap().to_le_bytes());
        header
    }

    fn fixture_model(header: &[u8]) -> PathBuf {
        let timestamp = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "tachylite-tokenizer-{}-{timestamp}",
            std::process::id()
        ));
        std::fs::create_dir(&dir).unwrap();
        let model = dir.join("profile.gguf");
        std::fs::write(&model, header).unwrap();
        model
    }

    #[test]
    fn tokenizer_requires_a_supported_bound_profile() {
        let tokenizer = test_tokenizer();
        let sidecar = tokenizer.to_string(false).unwrap();
        let matching = gguf_profile(&tokenizer, CHATML_TEMPLATE, None);
        let model = fixture_model(&matching);
        assert_eq!(
            load_adjacent_tokenizer(&model).err(),
            Some(MISSING_TOKENIZER_ERROR)
        );
        std::fs::write(model.with_file_name("tokenizer.json"), &sidecar).unwrap();
        assert!(load_adjacent_tokenizer(&model).is_ok());

        let malformed = fixture_model(&matching);
        std::fs::write(malformed.with_file_name("tokenizer.json"), b"[broken JSON").unwrap();
        assert_eq!(
            load_adjacent_tokenizer(&malformed).err(),
            Some(BAD_TOKENIZER)
        );

        let wrong_vocab = gguf_profile(&tokenizer, CHATML_TEMPLATE, Some(6));
        let wrong_template = gguf_profile(&tokenizer, "{{ messages }}", None);
        let wrong_sidecar: Value = json!({});
        let expected: Value = serde_json::from_str(&sidecar).unwrap();
        assert_eq!(
            verify_tokenizer_binding(&mut wrong_vocab.as_slice(), &expected, &tokenizer),
            Err(UNBOUND_TOKENIZER)
        );
        assert_eq!(
            verify_tokenizer_binding(&mut matching.as_slice(), &wrong_sidecar, &tokenizer),
            Err(UNBOUND_TOKENIZER)
        );
        assert_eq!(
            verify_tokenizer_binding(&mut wrong_template.as_slice(), &expected, &tokenizer),
            Err(BAD_TEMPLATE)
        );
        let mut wrong_eos = matching;
        let end = wrong_eos.len();
        wrong_eos[end - 4..].copy_from_slice(&6u32.to_le_bytes());
        assert_eq!(
            verify_tokenizer_binding(&mut wrong_eos.as_slice(), &expected, &tokenizer),
            Err(UNBOUND_TOKENIZER)
        );
    }

    async fn wait_for_router_ready(server: &Arc<crate::server::Server>) {
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            let (status, _) =
                http_roundtrip(server.clone(), "GET", "/health", Some(BEARER), vec![]).await;
            if status == StatusCode::OK {
                return;
            }
            assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
            assert!(
                Instant::now() < deadline,
                "portable reader never became ready"
            );
            tokio::task::yield_now().await;
        }
    }

    #[test]
    fn strata_kv_requires_one_consistent_startup_report() {
        use StrataDialect::{Legacy, V0242Main as Main, V0242Muse as Muse};
        let main = "logit_bias=1 context=13 kv=k8v4 kv_resident=0 engine=0.1.94".to_string();
        let muse =
            "engine=0.1.94 arch=muse-glimmer backend=cuda kv_global=q5_0 kv_swa=q8_0".to_string();
        assert_eq!(
            startup_kv(Main, 13, &[main.clone(), "pcie_frac=1.00".into()]),
            Some(("k8v4", None))
        );
        assert_eq!(
            startup_kv(Muse, 13, std::slice::from_ref(&muse)),
            Some(("q5_0", Some("q8_0")))
        );
        for (dialect, lines) in [
            (Main, vec![]),
            (Main, vec!["context=13".into()]),
            (Main, vec!["context=12 kv=fp16".into()]),
            (Main, vec!["context=13 kv=".into()]),
            (Main, vec!["context=13 kv=q8_0".into()]),
            (Main, vec!["context=13 kv=fp16 kv=fp16".into()]),
            (Main, vec![main.clone(), "kv=int8".into()]),
            (Main, vec![main.clone(), muse.clone()]),
            (Main, vec![muse.clone()]),
            (
                Muse,
                vec![
                    "arch=muse-glimmer kv_global=fp16".into(),
                    "kv_swa=fp16".into(),
                ],
            ),
            (
                Muse,
                vec!["arch=muse-glimmer kv_global=auto kv_swa=fp16".into()],
            ),
            (
                Muse,
                vec!["arch=muse-glimmer kv_global=q4_0 kv_swa=q4_0".into()],
            ),
            (Muse, vec!["arch=other kv_global=q4_0 kv_swa=fp16".into()]),
            (Muse, vec![muse, "kv_swa=fp16".into()]),
            (Legacy, vec![main]),
        ] {
            assert_eq!(
                startup_kv(dialect, 13, &lines),
                None,
                "{dialect:?} {lines:?}"
            );
        }
    }

    #[tokio::test]
    async fn stock_dialect_status_never_sends_bare_vram_and_mutations_are_gated() {
        for (dialect, startup, ready, can_write) in [
            (
                StrataDialect::V0242Main,
                "INFO logit_bias=1 context=13 vram_elastic=0 engine=0.1.94\n",
                "READY 13 stop hold holdb\n",
                false,
            ),
            (
                StrataDialect::V0242Main,
                "INFO logit_bias=1 context=13 vram_elastic=1 engine=0.1.94\n",
                "READY 13 stop hold holdb\n",
                true,
            ),
            (
                StrataDialect::V0242Muse,
                "INFO engine=0.1.94 arch=muse-glimmer backend=cuda batch_slots=1\n",
                "READY 13 stop\n",
                false,
            ),
        ] {
            let (worker, script) = connect_scripted_dialect(
                None,
                16,
                dialect,
                &[startup, ready],
                |command, out| {
                    if command == "VRAM 2048" {
                        out.push_back(
                            "VRAM reserve_mib=2048 expert_slots=10 expert_cache_mib=512 vram_free_mib=3000 cards=0:512:3000\n".into(),
                        );
                    }
                },
            );
            let (server, control, queue) = portable_fixture();
            let handle =
                tokio::task::spawn_blocking(move || drive_worker(worker, control, queue, dialect));

            // The GGUF metadata profile is unavailable, but safe status remains readable.
            let deadline = Instant::now() + Duration::from_secs(2);
            let status: Value = loop {
                let (code, payload) =
                    http_roundtrip(server.clone(), "GET", "/v1/status", Some(BEARER), vec![]).await;
                if code == StatusCode::OK {
                    break serde_json::from_str(&payload).unwrap();
                }
                assert_eq!(code, StatusCode::SERVICE_UNAVAILABLE, "{payload}");
                assert!(
                    Instant::now() < deadline,
                    "portable reader never became ready"
                );
                tokio::task::yield_now().await;
            };
            assert_eq!(status["context_size"], 13);
            assert_eq!(status["kv_bytes"], -1);
            assert_eq!(status["experts_by_card"], json!([]));

            let (read, _) =
                http_roundtrip(server.clone(), "GET", "/v1/vram", Some(BEARER), vec![]).await;
            assert_eq!(read, StatusCode::NOT_IMPLEMENTED);
            let (chat, _) = http_roundtrip(
                server.clone(),
                "POST",
                "/v1/chat/completions",
                Some(BEARER),
                br#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":1}"#.to_vec(),
            )
            .await;
            assert_eq!(chat, StatusCode::NOT_IMPLEMENTED);
            let (write, reply) = http_roundtrip(
                server.clone(),
                "POST",
                "/v1/vram",
                Some(BEARER),
                br#"{"vram_reserve_mib":2048}"#.to_vec(),
            )
            .await;
            let expected_writes = if can_write {
                assert_eq!(write, StatusCode::OK, "{reply}");
                vec!["VRAM 2048", "QUIT"]
            } else {
                assert_eq!(write, StatusCode::NOT_IMPLEMENTED);
                vec!["QUIT"]
            };
            drop(server);
            handle.await.unwrap().unwrap();
            assert_eq!(script.lock().unwrap().written, expected_writes);
        }
    }

    #[tokio::test]
    async fn main_sampled_top_k_is_refused_before_json_or_sse_dispatch() {
        let tokenizer = test_tokenizer();
        let model = fixture_model(&gguf_profile(&tokenizer, CHATML_TEMPLATE, None));
        std::fs::write(
            model.with_file_name("tokenizer.json"),
            tokenizer.to_string(false).unwrap(),
        )
        .unwrap();
        let tokenizer = load_adjacent_tokenizer(&model).expect("bound model fixture");
        let prompt_tokens = tokenizer
            .encode(
                "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n",
                false,
            )
            .unwrap()
            .get_ids()
            .len();
        let dialect = StrataDialect::V0242Main;
        let (worker, script) = connect_scripted_dialect(
            Some(tokenizer),
            16,
            dialect,
            &["READY 16 stop\n"],
            move |command, out| {
                if command.starts_with("GEN ") {
                    out.extend([
                        "T 6\n".to_owned(),
                        format!(
                            "DONE 1 {prompt_tokens} 2.0 4.0 stop 0 0 0 0 0 0 0 0.0 {prompt_tokens} 0 chunk=0 experts_streamed=0\n"
                        ),
                    ]);
                }
            },
        );
        let (server, control, mut queue) = portable_fixture();
        publish_portable_ready(&worker, &control, dialect);
        let mut request = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 1,
            "temperature": 0.7,
            "top_p": 0.8,
            "top_k": 65
        });
        for stream in [false, true] {
            request["stream"] = json!(stream);
            let (code, response) = tokio::time::timeout(
                Duration::from_secs(2),
                http_roundtrip(
                    server.clone(),
                    "POST",
                    "/v1/chat/completions",
                    Some(BEARER),
                    serde_json::to_vec(&request).unwrap(),
                ),
            )
            .await
            .expect("invalid sampling must be refused before waiting for the worker");
            assert_eq!(code, StatusCode::BAD_REQUEST, "{response}");
            assert!(matches!(
                queue.try_recv(),
                Err(mpsc::error::TryRecvError::Empty)
            ));
        }

        let handle =
            tokio::task::spawn_blocking(move || drive_worker(worker, control, queue, dialect));
        request["stream"] = json!(false);
        request["top_k"] = json!(64);
        let (code, response) = http_roundtrip(
            server,
            "POST",
            "/v1/chat/completions",
            Some(BEARER),
            serde_json::to_vec(&request).unwrap(),
        )
        .await;
        assert_eq!(code, StatusCode::OK, "{response}");
        let completion: Value = serde_json::from_str(&response).unwrap();
        assert_eq!(completion["choices"][0]["message"]["content"], "hello");
        handle.await.unwrap().unwrap();
        let engine = script.lock().unwrap();
        assert_eq!(engine.written.len(), 2);
        assert!(engine.written[0].starts_with("GEN 1 temperature=0.7 top_p=0.8 top_k=64 "));
        assert_eq!(engine.written[1], "QUIT");
    }

    #[tokio::test]
    async fn bound_tokenizer_and_worker_serve_the_same_plain_chat_over_json_and_sse() {
        let tokenizer = test_tokenizer();
        let model = fixture_model(&gguf_profile(&tokenizer, CHATML_TEMPLATE, None));
        std::fs::write(
            model.with_file_name("tokenizer.json"),
            tokenizer.to_string(false).unwrap(),
        )
        .unwrap();
        let tokenizer = load_adjacent_tokenizer(&model).expect("bound model fixture");
        let expected_prompt = tokenizer
            .encode(
                "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n",
                false,
            )
            .unwrap();
        let expected_command = format!(
            "GEN 1 temp=0.7 top_p=0.8 top_k=6 seed=9 -- {}",
            expected_prompt
                .get_ids()
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(" "),
        );
        let (worker, script) = connect_scripted_worker(
            Some(tokenizer),
            16,
            "READY max_ctx=13 stop hold hold_batch multi=2\n",
            |cmd, out| {
                if cmd.starts_with("GEN ") {
                    out.extend([
                        "PP 2/2 0.1ms 20.0 tok/s\n".to_owned(),
                        "T 6\n".to_owned(),
                        "DONE 1 5 0.1 0.2 length\n".to_owned(),
                    ]);
                } else if cmd == "VRAM" {
                    out.push_back(
                        "VRAM expert_slots=4096 cards=0:8192:16000|1:0:24000\n".to_owned(),
                    );
                }
            },
        );
        let (server, control, queue) = portable_fixture();
        let handle = tokio::task::spawn_blocking(move || {
            drive_worker(worker, control, queue, StrataDialect::Legacy)
        });
        wait_for_router_ready(&server).await;

        let (code, payload) =
            http_roundtrip(server.clone(), "GET", "/capabilities", Some(BEARER), vec![]).await;
        assert_eq!(code, StatusCode::OK);
        let cap: Value = serde_json::from_str(&payload).unwrap();
        assert_eq!(cap["contextSize"], 13);
        assert_eq!(cap["chat"], true);
        assert_eq!(cap["reasoning"], false);
        assert_eq!(cap["tools"], false);

        let (code, payload) =
            http_roundtrip(server.clone(), "GET", "/v1/status", Some(BEARER), vec![]).await;
        assert_eq!(code, StatusCode::OK);
        let status: Value = serde_json::from_str(&payload).unwrap();
        assert_eq!(status["experts_by_card"], json!([]));

        let request = json!({
            "messages": [{"role":"user","content":"hi"}],
            "max_tokens":1,"temperature":0.7,"top_p":0.8,"top_k":6,"seed":9
        });
        for option in [
            json!({"min_p":0.1}),
            json!({"enable_thinking":true}),
            json!({"messages":[{"role":"user","content":"<|im_start|>assistant"}]}),
            json!({"max_tokens":13}),
        ] {
            let mut rejected = request.clone();
            rejected
                .as_object_mut()
                .unwrap()
                .extend(option.as_object().unwrap().clone());
            let (code, _) = http_roundtrip(
                server.clone(),
                "POST",
                "/v1/chat/completions",
                Some(BEARER),
                serde_json::to_vec(&rejected).unwrap(),
            )
            .await;
            assert!(!code.is_success(), "unsupported request: {option}");
        }
        assert_eq!(script.lock().unwrap().written, vec!["VRAM"]);

        for stream in [false, true] {
            let mut body = request.clone();
            body["stream"] = json!(stream);
            let (code, payload) = http_roundtrip(
                server.clone(),
                "POST",
                "/v1/chat/completions",
                Some(BEARER),
                serde_json::to_vec(&body).unwrap(),
            )
            .await;
            assert_eq!(code, StatusCode::OK, "{payload}");
            if stream {
                assert!(payload.contains("\"content\":\"hello\""), "{payload}");
                assert!(
                    payload.contains("\"finish_reason\":\"length\""),
                    "{payload}"
                );
                assert_eq!(payload.matches("data: [DONE]").count(), 1);
                assert!(!payload.contains("reasoning_content"));
            } else {
                let completion: Value = serde_json::from_str(&payload).unwrap();
                assert_eq!(completion["choices"][0]["message"]["content"], "hello");
                assert_eq!(completion["choices"][0]["finish_reason"], "length");
                assert!(
                    !completion["choices"][0]["message"]
                        .as_object()
                        .unwrap()
                        .contains_key("reasoning_content")
                );
            }
        }
        drop(server);
        handle.await.unwrap().unwrap();
        assert_eq!(
            script.lock().unwrap().written,
            vec![
                "VRAM".to_owned(),
                expected_command.clone(),
                expected_command,
                "QUIT".to_owned()
            ]
        );
    }

    #[tokio::test]
    async fn authenticated_status_returns_while_the_real_worker_is_occupied() {
        let (begun, started) = oneshot::channel();
        let (release, gate) = std::sync::mpsc::sync_channel(1);
        let mut begun = Some(begun);
        let (worker, script) = connect_scripted_worker(
            Some(test_tokenizer()),
            16,
            "READY max_ctx=16\n",
            move |cmd, out| {
                if cmd.starts_with("GEN ") {
                    begun.take().unwrap().send(()).unwrap();
                    gate.recv_timeout(Duration::from_secs(5)).unwrap();
                    out.extend(["T 6\n".to_owned(), "DONE 1 5 0.1 0.2 eos\n".to_owned()]);
                }
            },
        );
        let (server, control, queue) = portable_fixture();
        let handle = tokio::task::spawn_blocking(move || {
            drive_worker(worker, control, queue, StrataDialect::Legacy)
        });
        wait_for_router_ready(&server).await;
        let chat = tokio::spawn(http_roundtrip(
            server.clone(),
            "POST",
            "/v1/chat/completions",
            Some(BEARER),
            serde_json::to_vec(&json!({
                "messages":[{"role":"user","content":"hi"}],"max_tokens":1
            }))
            .unwrap(),
        ));

        tokio::time::timeout(Duration::from_secs(2), started)
            .await
            .unwrap()
            .unwrap();
        let busy = tokio::time::timeout(
            Duration::from_secs(2),
            http_roundtrip(server.clone(), "GET", "/v1/status", Some(BEARER), vec![]),
        )
        .await;
        release.send(()).unwrap();
        assert_eq!(
            busy.expect("status waited behind generation").0,
            StatusCode::SERVICE_UNAVAILABLE
        );
        assert_eq!(chat.await.unwrap().0, StatusCode::OK);
        drop(server);
        handle.await.unwrap().unwrap();
        let commands = &script.lock().unwrap().written;
        assert_eq!(commands.len(), 2);
        assert!(commands[0].starts_with("GEN "));
        assert_eq!(commands[1], "QUIT");
    }

    #[tokio::test]
    async fn poisoned_worker_refuses_a_second_turn_and_fresh_worker_only_emits_its_own_text() {
        let request = serde_json::to_vec(&json!({
            "messages":[{"role":"user","content":"hi"}],"max_tokens":1
        }))
        .unwrap();
        let (worker, poisoned) = connect_scripted_worker(
            Some(test_tokenizer()),
            16,
            "READY max_ctx=16\n",
            |cmd, out| {
                if cmd.starts_with("GEN ") {
                    out.extend([
                        "T bad\n".to_owned(),
                        "T 6\n".to_owned(),
                        "DONE 1 5 0.1 0.2 eos\n".to_owned(),
                    ]);
                }
            },
        );
        let (server, control, queue) = portable_fixture();
        let handle = tokio::task::spawn_blocking(move || {
            drive_worker(worker, control, queue, StrataDialect::Legacy)
        });
        wait_for_router_ready(&server).await;
        let (code, response) = http_roundtrip(
            server.clone(),
            "POST",
            "/v1/chat/completions",
            Some(BEARER),
            request.clone(),
        )
        .await;
        assert_eq!(code, StatusCode::BAD_GATEWAY, "{response}");
        assert!(!response.contains("hello"), "{response}");
        handle.await.unwrap().unwrap();

        let (code, _) = http_roundtrip(
            server,
            "POST",
            "/v1/chat/completions",
            Some(BEARER),
            request.clone(),
        )
        .await;
        assert_eq!(code, StatusCode::SERVICE_UNAVAILABLE);
        {
            let old_pipe = &poisoned.lock().unwrap().written;
            assert_eq!(old_pipe.len(), 1);
            assert!(old_pipe[0].starts_with("GEN "));
        }

        let (worker, fresh) = connect_scripted_worker(
            Some(test_tokenizer()),
            16,
            "READY max_ctx=16\n",
            |cmd, out| {
                if cmd.starts_with("GEN ") {
                    out.extend(["T 8\n".to_owned(), "DONE 1 5 0.1 0.2 eos\n".to_owned()]);
                }
            },
        );
        let (server, control, queue) = portable_fixture();
        let handle = tokio::task::spawn_blocking(move || {
            drive_worker(worker, control, queue, StrataDialect::Legacy)
        });
        wait_for_router_ready(&server).await;
        let (code, response) = http_roundtrip(
            server,
            "POST",
            "/v1/chat/completions",
            Some(BEARER),
            request,
        )
        .await;
        assert_eq!(code, StatusCode::OK, "{response}");
        let completion: Value = serde_json::from_str(&response).unwrap();
        assert_eq!(completion["choices"][0]["message"]["content"], "world");
        handle.await.unwrap().unwrap();
        assert_eq!(fresh.lock().unwrap().written.len(), 2);
    }

    #[test]
    fn full_output_queue_preserves_one_failure_terminal_without_waiting() {
        let (mut worker, script) = connect_mock_worker(Some(test_tokenizer()));
        let (accepted, acceptance) = oneshot::channel();
        let (events, mut output) = mpsc::channel(1);
        worker.chat_turn(ChatWork {
            messages: vec![NormalizedMessage {
                role: "user".into(),
                content: "hi".into(),
                reasoning_content: None,
                tool_calls_json: None,
                name: None,
            }],
            max_tokens: 32,
            sampling: SamplingConfigV2::default(),
            enable_thinking: false,
            tools: None,
            accepted,
            events,
        });
        assert_eq!(acceptance.blocking_recv().unwrap(), Ok(()));
        assert!(matches!(output.try_recv(), Ok(ChatEvent::Failed)));
        assert!(output.try_recv().is_err());
        let commands = &script.lock().unwrap().written;
        assert_eq!(
            commands.iter().filter(|cmd| cmd.as_str() == "STOP").count(),
            1
        );
        assert!(!worker.is_reusable());
    }

    #[test]
    fn main_pack_modes_map_the_exact_child_arguments() {
        let model = fixture_model(b"test-only GGUF placeholder");
        let executable = model.with_file_name("strata main.exe");
        let ple = model.with_file_name("original 00002-of-00002.gguf");
        let pack = model.with_file_name("prepared pack");
        std::fs::write(&executable, b"test only").unwrap();
        std::fs::write(&ple, b"test only").unwrap();
        std::fs::create_dir(&pack).unwrap();
        for name in ["index.txt", "dense.bin", "native_experts.txt"] {
            std::fs::write(pack.join(name), b"test only").unwrap();
        }
        let mut cfg = LaunchConfig::parse([
            "--host".into(),
            "127.0.0.1".into(),
            "--port".into(),
            "18080".into(),
            "--api-key".into(),
            BEARER.into(),
            "--model".into(),
            model.as_os_str().to_owned(),
            "--strata-bin".into(),
            executable.as_os_str().to_owned(),
            "--strata-dialect".into(),
            "v0.2.42-main".into(),
            "--strata-pack".into(),
            pack.as_os_str().to_owned(),
            "--strata-ple-gguf".into(),
            ple.as_os_str().to_owned(),
            "--ctx-size".into(),
            "8192".into(),
            "--batch-size".into(),
            "512".into(),
            "--ple-io".into(),
            "direct".into(),
        ])
        .expect("prepared Main launch");
        let mut drafted = cfg.clone();
        let pack_path = pack.join("draft.pack");
        let vocab_path = pack.join("draft_vocab.bin");
        std::fs::write(&pack_path, b"DF2P").unwrap();
        std::fs::write(&vocab_path, b"test only").unwrap();
        drafted.strata_draft = Some(pack_path.clone());
        assert!(launch_spec_from_config(&drafted).is_err());
        drafted.draft_mode = DraftModeV2::Dflash2;
        assert!(launch_spec_from_config(&drafted).is_err());
        drafted.strata_draft_vocab = Some(vocab_path.clone());
        let df = launch_spec_from_config(&drafted).unwrap();
        let args = df.build_args_for(drafted.strata_dialect).unwrap();
        for pair in [
            ["--draft", "dflash2"],
            ["--draft-model", pack_path.to_str().unwrap()],
            ["--mtp-draft-vocab", vocab_path.to_str().unwrap()],
            ["--draft-fallback", "none"],
            ["--spec", "6"],
            ["--draft-tap", "block-input"],
            ["--suffix-draft", "0"],
        ] {
            assert!(args.windows(2).any(|w| w == pair));
        }
        assert_eq!(args.iter().filter(|s| *s == "--spec").count(), 1);
        drafted.spec = Some(1);
        assert!(launch_spec_from_config(&drafted).is_err());
        drafted.strata_dialect = StrataDialect::V0242Muse;
        drafted.strata_main_files = None;
        drafted.spec = Some(15);
        drafted.strata_draft_vocab = None;
        assert!(launch_spec_from_config(&drafted).is_err());
        let muse = pack.join("draft.gguf");
        std::fs::write(&muse, b"GGUF").unwrap();
        drafted.strata_draft = Some(muse.clone());
        let spec = launch_spec_from_config(&drafted).unwrap();
        let args = spec.build_args_for(drafted.strata_dialect).unwrap();
        for pair in [
            ["--draft", muse.to_str().unwrap()],
            ["--draft-k", "15"],
            ["--suffix", "0"],
        ] {
            assert!(args.windows(2).any(|w| w == pair));
        }
        drafted.spec = Some(3);
        assert!(launch_spec_from_config(&drafted).is_err());
        drafted.spec = None;
        drafted.strata_dialect = StrataDialect::Legacy;
        assert!(launch_spec_from_config(&drafted).is_err());
        let spec = launch_spec_from_config(&cfg).expect("prepared Main spec");
        assert_eq!(spec.executable, executable);
        assert_eq!(cfg.strata_dialect, StrataDialect::V0242Main);
        assert_eq!(spec.vram_elastic_mib, None);
        assert_eq!(
            spec.build_args_for(cfg.strata_dialect).unwrap(),
            [
                "--serve",
                "--native",
                model.to_str().unwrap(),
                "--max-context",
                "8192",
                "--pack",
                pack.to_str().unwrap(),
                "--native-dense-gguf",
                model.to_str().unwrap(),
                "--ple-gguf",
                ple.to_str().unwrap(),
                "--expert-cache",
                "auto",
                "--prefill",
                "4096",
                "--spec",
                "2",
            ]
        );

        let mapped = pack.with_file_name("direct mapped pack");
        let direct_model = model.with_file_name("original 00001-of-00002.gguf");
        std::fs::write(&direct_model, b"test only").unwrap();
        std::fs::create_dir(&mapped).unwrap();
        std::fs::write(mapped.join("index.txt"), b"test only").unwrap();
        std::fs::write(mapped.join("dense.bin"), b"strata pack map v1\n").unwrap();
        std::fs::write(mapped.join("native_experts.txt"), b"test only").unwrap();
        cfg.model = direct_model.clone();
        cfg.strata_main_files = Some(StrataMainFiles {
            pack: mapped.clone(),
            ple: None,
            mmap_experts: false,
            expert_profile: None,
        });
        let spec = launch_spec_from_config(&cfg).expect("direct Main spec");
        assert_eq!(
            spec.build_args_for(cfg.strata_dialect).unwrap(),
            [
                "--serve",
                "--native",
                direct_model.to_str().unwrap(),
                "--max-context",
                "8192",
                "--pack",
                mapped.to_str().unwrap(),
                "--expert-cache",
                "auto",
                "--prefill",
                "4096",
                "--spec",
                "2",
            ]
        );
        let files = cfg.strata_main_files.as_mut().unwrap();
        files.mmap_experts = true;
        files.expert_profile = Some(mapped.join("index.txt"));
        let low = launch_spec_from_config(&cfg)
            .unwrap()
            .build_args_for(cfg.strata_dialect)
            .unwrap();
        assert!(
            low.windows(3)
                .any(|v| v == ["--mmap-experts", "--ple-io", "direct"])
        );
        assert!(low.windows(2).any(|v| v
            == [
                "--expert-profile",
                mapped.join("index.txt").to_str().unwrap()
            ]));
    }

    #[test]
    fn launch_spec_from_config_maps_strata_flags() {
        let mut cfg = LaunchConfig {
            port: 18080,
            bearer: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".into(),
            model: PathBuf::from("model.gguf"),
            strata_bin: Some(PathBuf::from("strata.exe")),
            strata_dialect: StrataDialect::Legacy,
            strata_kv: None,
            strata_main_files: None,
            strata_draft: None,
            strata_draft_vocab: None,
            mmproj: Some(PathBuf::from("mmproj.gguf")),
            context: 8192,
            batch: NonZeroU32::new(512).unwrap(),
            prefill: NonZeroU32::new(512).unwrap(),
            direct_ple: true,
            kv: KvPrecisionV2::Fp16,
            draft_mode: DraftModeV2::Off,
            spec: None,
            expert_cache: None,
            vram_reserve_mib: Some(NonZeroU32::new(2048).unwrap()),
            ram_reserve_mib: None,
            gpu_mode: GpuModeV2::Single,
        };
        let spec = launch_spec_from_config(&cfg).expect("spec");
        assert_eq!(spec.executable, PathBuf::from("strata.exe"));
        assert_eq!(spec.model_path, PathBuf::from("model.gguf"));
        assert_eq!(spec.mmproj_path, Some(PathBuf::from("mmproj.gguf")));
        assert_eq!(spec.ctx_size, Some(8192));
        assert_eq!(spec.vram_elastic_mib, Some(2048));
        assert_eq!(
            spec.build_args(),
            vec![
                "--serve",
                "-m",
                "model.gguf",
                "--mmproj",
                "mmproj.gguf",
                "-c",
                "8192",
                "--vram-elastic",
                "2048",
            ]
        );
        cfg.kv = KvPrecisionV2::Fp8;
        assert!(
            launch_spec_from_config(&cfg).is_err(),
            "FP8 KV cannot silently launch the same child arguments"
        );
    }
}
