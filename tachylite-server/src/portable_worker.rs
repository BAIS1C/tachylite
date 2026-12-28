//! Portable `strata --serve` worker bridging `tachylite-server` to `tachylite-portable::strata`.

use std::cell::Cell;
use std::ffi::OsStr;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use serde_json::{Value, json};
use tachylite_blackwell::v2::{CardExpertsV2, TelemetryV2, TierHitsV2};
use tachylite_portable::strata::{
    StrataDone, StrataError, StrataLaunchSpec, StrataProcess, StrataProgress, StrataReady,
    StrataSampling, StrataSession, StrataVramReply,
};
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use crate::launch::LaunchConfig;
use crate::server::{ChatEvent, ChatWork, NormalizedMessage, Work};

pub(crate) const MISSING_TOKENIZER_ERROR: &str =
    "no adjacent tokenizer.json found beside the GGUF model; chat tokenization is unavailable";

pub(crate) trait StrataDriver {
    fn ready(&self) -> &StrataReady;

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

    fn shutdown(self) -> Result<(), StrataError>;
}

impl StrataDriver for StrataProcess {
    fn ready(&self) -> &StrataReady {
        self.ready()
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

    fn shutdown(self) -> Result<(), StrataError> {
        self.shutdown()
    }
}

impl<R: BufRead, W: Write> StrataDriver for StrataSession<R, W> {
    fn ready(&self) -> &StrataReady {
        self.ready()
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

    fn shutdown(self) -> Result<(), StrataError> {
        self.shutdown()
    }
}

pub(crate) struct PortableWorker<D: StrataDriver> {
    driver: D,
    tokenizer: Option<Tokenizer>,
    stop_tokens: Vec<u32>,
    context: usize,
}

impl<D: StrataDriver> PortableWorker<D> {
    pub(crate) fn from_driver(
        driver: D,
        context: usize,
        tokenizer: Option<Tokenizer>,
    ) -> Self {
        let stop_tokens = tokenizer
            .as_ref()
            .map(collect_stop_tokens)
            .unwrap_or_default();
        Self {
            driver,
            tokenizer,
            stop_tokens,
            context,
        }
    }

    #[allow(dead_code)]
    pub(crate) fn status_json(&mut self) -> Result<Value, StrataError> {
        let vram = self.driver.vram(None, None)?;
        let ready = self.driver.ready();
        let experts_by_card: Vec<Value> = vram
            .per_device
            .iter()
            .map(|c| {
                json!({
                    "device": c.device,
                    "slots": vram.expert_slots.unwrap_or(0),
                    "bytes": c.mapped_mib.saturating_mul(1024 * 1024),
                    "mapped_mib": c.mapped_mib,
                    "free_mib": c.free_mib,
                })
            })
            .collect();
        Ok(json!({
            "arch": "strata-gguf",
            "context_size": self.context,
            "max_context": ready.max_context,
            "kv_precision": "gguf",
            "kv_bytes": -1,
            "elastic_kv_ceiling": ready.max_context,
            "experts_by_card": experts_by_card,
            "off_card_expert_share": 0.0,
            "tier_hits": { "gpu": 0, "ram": 0, "ssd": 0 },
            "drafter_active": false,
            "can_stop": ready.can_stop,
            "can_hold": ready.can_hold,
            "can_hold_batch": ready.can_hold_batch,
            "multi_slots": ready.multi_slots,
            "expert_slots": vram.expert_slots,
            "expert_cache_mib": vram.expert_cache_mib,
            "vram_free_mib": vram.vram_free_mib,
        }))
    }

    pub(crate) fn telemetry(&mut self) -> Result<TelemetryV2, StrataError> {
        let vram = self.driver.vram(None, None)?;
        let ready = self.driver.ready();
        let slots = vram.expert_slots.unwrap_or(0) as i64;
        let experts_by_card = vram
            .per_device
            .iter()
            .map(|c| CardExpertsV2 {
                device: c.device as i32,
                slots,
                bytes: c.mapped_mib.saturating_mul(1024 * 1024),
            })
            .collect();
        Ok(TelemetryV2 {
            arch: "strata-gguf".to_owned(),
            context_size: self.context as i32,
            kv_precision: "gguf".to_owned(),
            kv_bytes: -1,
            elastic_kv_ceiling: ready.max_context as i64,
            experts_by_card,
            off_card_expert_share: 0.0,
            tier_hits: TierHitsV2::default(),
            drafter_active: false,
            max_window: ready.multi_slots as i32,
        })
    }

    pub(crate) fn vram_json(
        &mut self,
        reserve_mib: Option<u32>,
        device: Option<u32>,
    ) -> Result<Value, StrataError> {
        let reply = self.driver.vram(reserve_mib, device)?;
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

    pub(crate) fn chat_turn(&mut self, work: ChatWork) {
        if work.accepted.is_closed() || work.events.is_closed() {
            return;
        }
        let Some(tokenizer) = &self.tokenizer else {
            let _ = work.accepted.send(Err(MISSING_TOKENIZER_ERROR));
            return;
        };
        let prompt = render_chat_prompt(&work.messages);
        let encoding = match tokenizer.encode(prompt, true) {
            Ok(enc) => enc,
            Err(_) => {
                let _ = work.accepted.send(Err("could not tokenize portable prompt"));
                return;
            }
        };
        let prompt_ids = encoding.get_ids();
        if prompt_ids.is_empty()
            || prompt_ids.len().saturating_add(work.max_tokens) > self.context
        {
            let _ = work
                .accepted
                .send(Err("the prompt and output exceed the context"));
            return;
        }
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
        let mut emitted_bytes: usize = 0;
        let channel_broken = Cell::new(false);
        let events = &work.events;
        let stop_tokens = &self.stop_tokens;

        let turn = self.driver.generate(
            work.max_tokens as u32,
            &strata_sampling,
            prompt_ids,
            |tok| {
                if channel_broken.get() || events.is_closed() || stop_tokens.contains(&tok) {
                    return;
                }
                generated_ids.push(tok);
                if let Ok(decoded) = tokenizer.decode(&generated_ids, true) {
                    let clean_end = decoded.trim_end_matches('\u{FFFD}').len();
                    if clean_end > emitted_bytes && decoded.is_char_boundary(emitted_bytes) {
                        let delta = &decoded[emitted_bytes..clean_end];
                        if !delta.is_empty() {
                            if events
                                .blocking_send(ChatEvent::Text(delta.to_owned()))
                                .is_err()
                            {
                                channel_broken.set(true);
                                return;
                            }
                            emitted_bytes = clean_end;
                        }
                    }
                }
            },
            |_progress| {},
            || channel_broken.get() || events.is_closed(),
        );

        match turn {
            Ok(done) => {
                if !channel_broken.get() {
                    if let Ok(decoded) = tokenizer.decode(&generated_ids, true)
                        && decoded.len() > emitted_bytes
                        && decoded.is_char_boundary(emitted_bytes)
                    {
                        let tail = &decoded[emitted_bytes..];
                        if !tail.is_empty()
                            && events
                                .blocking_send(ChatEvent::Text(tail.to_owned()))
                                .is_err()
                        {
                            return;
                        }
                    }
                }
                let finish = if done.finish == "length" {
                    "length"
                } else {
                    "stop"
                };
                let _ = work.events.blocking_send(ChatEvent::Complete {
                    finish,
                    usage: json!({
                        "prompt_tokens": done.prompt_tokens,
                        "completion_tokens": done.generated,
                        "total_tokens": done.prompt_tokens.saturating_add(done.generated),
                    }),
                    timings: json!({
                        "cache_n": done.reused.unwrap_or(0),
                        "prompt_n": done.prompt_read.unwrap_or(done.prompt_tokens),
                        "prompt_ms": done.prompt_ms,
                        "predicted_n": done.generated,
                        "predicted_ms": done.decode_ms,
                    }),
                });
            }
            Err(error) => {
                eprintln!("tachylite-server portable: {error}");
                let _ = work.events.blocking_send(ChatEvent::Failed);
            }
        }
    }

    pub(crate) fn shutdown(self) -> Result<(), StrataError> {
        self.driver.shutdown()
    }
}

pub(crate) fn launch_spec_from_config(config: &LaunchConfig) -> io::Result<StrataLaunchSpec> {
    let executable = config
        .strata_bin
        .clone()
        .ok_or_else(|| io::Error::other("portable mode requires --strata-bin <path>"))?;
    if config.model.extension() != Some(OsStr::new("gguf")) {
        return Err(io::Error::other(
            "portable strata backend requires a .gguf model",
        ));
    }
    Ok(StrataLaunchSpec {
        executable,
        model_path: config.model.clone(),
        mmproj_path: config.mmproj.clone(),
        draft_model_path: None,
        ctx_size: Some(config.context as u32),
        vram_elastic_mib: config.vram_reserve_mib.map(|v| v.get()),
        extra_args: Vec::new(),
    })
}

pub(crate) fn load_adjacent_tokenizer(model_path: &Path) -> Option<Tokenizer> {
    let tok_path: PathBuf = model_path.parent()?.join("tokenizer.json");
    if !tok_path.is_file() {
        return None;
    }
    Tokenizer::from_file(&tok_path).ok()
}

pub(crate) fn spawn_worker(
    launch: LaunchConfig,
    loaded: Arc<AtomicBool>,
    mut queue: mpsc::Receiver<Work>,
) -> tokio::task::JoinHandle<io::Result<()>> {
    tokio::task::spawn_blocking(move || -> io::Result<()> {
        let spec = launch_spec_from_config(&launch)?;
        let process = StrataProcess::spawn(&spec).map_err(io::Error::other)?;
        let tokenizer = load_adjacent_tokenizer(&launch.model);
        let mut worker = PortableWorker::from_driver(process, launch.context as usize, tokenizer);
        loaded.store(true, Ordering::Release);

        while let Some(work) = queue.blocking_recv() {
            match work {
                Work::Status { reply } => {
                    let res = worker.telemetry().map_err(|e| e.to_string());
                    let _ = reply.send(res);
                }
                Work::VramQuery {
                    reserve_mib,
                    device,
                    reply,
                } => {
                    let res = worker
                        .vram_json(reserve_mib, device)
                        .map_err(|e| e.to_string());
                    let _ = reply.send(res);
                }
                Work::Vram {
                    vram_reserve_mib,
                    reply,
                } => {
                    let res = worker
                        .vram_json(Some(vram_reserve_mib as u32), None)
                        .map(|v| v["expert_slots"].as_i64().unwrap_or(0))
                        .map_err(|e| e.to_string());
                    let _ = reply.send(res);
                }
                Work::KvTrim { reply, .. } => {
                    let _ = reply.send(Err(
                        "kv trim is not supported by the portable strata backend".into(),
                    ));
                }
                Work::Chat(chat_work) => {
                    worker.chat_turn(chat_work);
                }
            }
        }

        loaded.store(false, Ordering::Release);
        worker.shutdown().map_err(io::Error::other)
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
    for candidate in ["<|im_end|>", "<|endoftext|>", "</s>", "<eos>", "<|eot_id|>"] {
        if let Some(id) = tokenizer.token_to_id(candidate)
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
    use std::collections::VecDeque;
    use std::num::NonZeroU32;
    use std::sync::Mutex;
    use tachylite_blackwell::v2::{DraftModeV2, GpuModeV2, KvPrecisionV2, SamplingConfigV2};
    use tokenizers::models::bpe::{BPE, Vocab};
    use tokio::sync::oneshot;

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
            .build()
            .expect("test BPE");
        Tokenizer::new(bpe)
    }

    fn connect_mock_worker(tokenizer: Option<Tokenizer>) -> (PortableWorker<StrataSession<SharedReader, SharedWriter>>, Arc<Mutex<MockEngine>>) {
        let initial = VecDeque::from(["READY max_ctx=16384 stop hold multi=2\n".to_owned()]);
        let engine = Arc::new(Mutex::new(MockEngine {
            written: Vec::new(),
            pending_lines: initial,
            current_line: String::new(),
            on_command: Box::new(|cmd, out| {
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
                    out.push_back("DONE 4 5 4.2 12.5 eos reused=1\n".to_owned());
                }
            }),
        }));
        let session = StrataSession::connect(
            SharedReader(Arc::clone(&engine)),
            SharedWriter(Arc::clone(&engine)),
        )
        .expect("connect mock strata");
        (PortableWorker::from_driver(session, 16_384, tokenizer), engine)
    }

    #[test]
    fn status_json_and_vram_json_query_and_update() {
        let (mut worker, engine) = connect_mock_worker(Some(test_tokenizer()));

        let status = worker.status_json().expect("status_json");
        assert_eq!(status["arch"], "strata-gguf");
        assert_eq!(status["context_size"], 16_384);
        assert_eq!(status["max_context"], 16_384);
        assert_eq!(status["multi_slots"], 2);
        assert_eq!(status["expert_slots"], 4096);
        assert_eq!(status["vram_free_mib"], 16_000);
        assert_eq!(status["experts_by_card"][0]["free_mib"], 16_000);
        assert_eq!(status["experts_by_card"][1]["free_mib"], 24_000);

        let vram = worker.vram_json(Some(2048), None).expect("vram_json");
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
                other => panic!("unexpected event: {}", match other {
                    ChatEvent::Reasoning(_) => "reasoning",
                    ChatEvent::ToolCall(_) => "tool",
                    ChatEvent::Failed => "failed",
                    _ => "other",
                }),
            }
        }
        assert_eq!(text.replace(' ', ""), "helloworld");
        let (finish, usage, timings) = completed.expect("complete event");
        assert_eq!(finish, "stop");
        assert_eq!(usage["completion_tokens"], 4);
        assert_eq!(usage["prompt_tokens"], 5);
        assert_eq!(timings["cache_n"], 1);
        assert_eq!(timings["predicted_n"], 4);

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
        assert_eq!(acc_rx.blocking_recv().unwrap(), Err(MISSING_TOKENIZER_ERROR));
    }

    #[test]
    fn launch_spec_from_config_maps_strata_flags() {
        let cfg = LaunchConfig {
            port: 18080,
            bearer: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".into(),
            model: PathBuf::from("model.gguf"),
            strata_bin: Some(PathBuf::from("strata.exe")),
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
    }
}
