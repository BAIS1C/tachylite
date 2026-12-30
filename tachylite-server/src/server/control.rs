//! One executor, one outstanding operation. Never hold this lock over I/O.
use super::{StatusCode, Work};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::sync::{
    Arc, Mutex, MutexGuard,
    atomic::{AtomicU64, Ordering},
};
use std::time::{Duration, Instant};
#[cfg(feature = "portable")]
use tachylite_portable::strata::StrataDialect;
use tokio::sync::mpsc;

mod replay;
#[cfg(test)]
mod tests;

static NEXT_SESSION: AtomicU64 = AtomicU64::new(1);
const EVENT_LIMIT: usize = 128;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Backend {
    Portable,
    NativeV2,
    Qwen4,
}

impl Backend {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Portable => "portable-strata",
            Self::NativeV2 => "native-v2",
            Self::Qwen4 => "native-qwen4",
        }
    }

    pub(super) fn supports(self, op: Operation) -> bool {
        match op {
            Operation::Status | Operation::Chat => true,
            Operation::VramRead => self == Self::Portable,
            Operation::Reserve => self != Self::Qwen4,
            Operation::Trim => self == Self::NativeV2,
        }
    }

    pub(super) fn structured(self) -> bool {
        self == Self::NativeV2
    }
    pub(super) fn sampling(self) -> bool {
        self != Self::Qwen4
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Operation {
    Status,
    VramRead,
    Reserve,
    Trim,
    Chat,
}

impl Operation {
    fn mutation(self) -> bool {
        matches!(self, Self::Reserve | Self::Trim)
    }
    fn of(work: &Work) -> Self {
        match work {
            Work::Chat(_) => Self::Chat,
            Work::Status { .. } => Self::Status,
            Work::Vram { .. } => Self::Reserve,
            Work::KvTrim { .. } => Self::Trim,
            #[cfg(feature = "portable")]
            Work::VramQuery { reserve_mib, .. } => {
                if reserve_mib.is_some() {
                    Self::Reserve
                } else {
                    Self::VramRead
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Outcome {
    Success,
    Failed,
    Cancelled,
    Uncertain,
    AppliedUnobserved,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Transition {
    Requested,
    Admitted,
    Loading,
    Ready,
    Queued,
    Running,
    Cancelling,
    Terminal(Outcome),
    Released,
    Retired,
    Reaped,
    Residual,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Event {
    sequence: u64,
    tick_us: u64,
    epoch: u64,
    job: Option<u64>,
    operation: Option<Operation>,
    transition: Transition,
}

#[derive(Default, Serialize, Deserialize)]
struct Trace {
    version: u8,
    dropped: u64,
    events: VecDeque<Event>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Key {
    epoch: u64,
    revision: u64,
    job: u64,
}

#[derive(Clone, Copy)]
struct Active {
    key: Key,
    op: Operation,
    deadline: Instant,
    started: bool,
    returned: bool,
    applied: bool,
    terminal: Option<Outcome>,
}

struct State {
    revision: u64,
    jobs: u64,
    cancelled: u64,
    active: Option<Active>,
    ready: bool,
    chat: bool,
    vram_query: bool,
    vram_reserve: bool,
    #[cfg(feature = "portable")]
    dialect: Option<StrataDialect>,
    #[cfg(feature = "portable")]
    draft_window: Option<u32>,
    #[cfg(feature = "portable")]
    reported_kv: Option<(&'static str, Option<&'static str>)>,
    retired: bool,
    effective: usize,
    chat_reason: Option<&'static str>,
    flags: Option<Value>,
    last: Option<(u64, Operation, Outcome)>,
    cleanup: Option<bool>,
    observation: Option<Value>,
    trace: Trace,
}

pub(crate) struct Control {
    pub(super) backend: Backend,
    epoch: u64,
    origin: Instant,
    requested: usize,
    launch: Value,
    state: Mutex<State>,
}

impl Control {
    pub(super) fn new(backend: Backend, requested: usize, launch: Value) -> Arc<Self> {
        let control = Arc::new(Self {
            backend,
            epoch: NEXT_SESSION.fetch_add(1, Ordering::Relaxed),
            origin: Instant::now(),
            requested,
            launch,
            state: Mutex::new(State {
                revision: 1,
                jobs: 0,
                cancelled: 0,
                active: None,
                ready: false,
                chat: false,
                vram_query: backend.supports(Operation::VramRead),
                vram_reserve: backend.supports(Operation::Reserve),
                #[cfg(feature = "portable")]
                dialect: None,
                #[cfg(feature = "portable")]
                draft_window: None,
                #[cfg(feature = "portable")]
                reported_kv: None,
                retired: false,
                effective: 0,
                flags: None,
                chat_reason: None,
                last: None,
                cleanup: None,
                observation: None,
                trace: Trace {
                    version: 1,
                    ..Trace::default()
                },
            }),
        });
        {
            let mut s = control.lock();
            for transition in [
                Transition::Requested,
                Transition::Admitted,
                Transition::Loading,
            ] {
                control.record(&mut s, transition);
            }
        }
        control
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().expect("control state")
    }
    fn tick(&self) -> u64 {
        self.origin.elapsed().as_micros() as u64
    }

    fn record(&self, s: &mut State, transition: Transition) {
        let trace = &mut s.trace;
        if trace.events.len() == EVENT_LIMIT {
            trace.events.pop_front();
            trace.dropped += 1;
        }
        let is_job = matches!(
            transition,
            Transition::Queued
                | Transition::Running
                | Transition::Cancelling
                | Transition::Terminal(_)
                | Transition::Released
        );
        let active = s.active.filter(|_| is_job);
        trace.events.push_back(Event {
            sequence: trace.dropped + trace.events.len() as u64 + 1,
            tick_us: self.tick(),
            epoch: self.epoch,
            job: active.map(|a| a.key.job),
            operation: active.map(|a| a.op),
            transition,
        });
    }

    pub(super) fn ready(&self, context: usize, chat: bool, flags: Option<Value>) {
        let mut s = self.lock();
        if s.retired || s.ready {
            return;
        }
        s.effective = context.min(self.requested);
        s.chat = chat && s.effective > 1;
        s.ready = true;
        s.flags = flags;
        self.record(&mut s, Transition::Ready);
    }

    #[cfg(feature = "portable")]
    pub(crate) fn chat_unavailable(&self, reason: &'static str) {
        self.lock().chat_reason = Some(reason);
    }

    #[cfg(feature = "portable")]
    pub(super) fn chat_reason(&self) -> Option<&'static str> {
        self.lock().chat_reason
    }

    #[cfg(feature = "portable")]
    pub(crate) fn portable_protocol(
        &self,
        dialect: StrataDialect,
        draft_window: Option<u32>,
        reported_kv: Option<(&'static str, Option<&'static str>)>,
    ) {
        let mut s = self.lock();
        if self.backend == Backend::Portable && !s.ready && !s.retired && s.dialect.is_none() {
            s.dialect = Some(dialect);
            s.draft_window = draft_window;
            let requested = self.launch["requested_kv"].as_str();
            s.reported_kv = reported_kv.filter(|&(format, _)| {
                requested.is_none_or(|value| value == "auto" || value == format)
            });
        }
    }

    #[cfg(feature = "portable")]
    pub(crate) fn portable_vram_support(&self, query: bool, reserve: bool) {
        let mut s = self.lock();
        if self.backend == Backend::Portable && !s.ready && !s.retired {
            s.vram_query = query;
            s.vram_reserve = reserve;
        }
    }

    // A bare VRAM command on stock Strata resets the reserve. Capability
    // reporting and admission must both use the negotiated operations.
    fn supports(&self, s: &State, op: Operation) -> bool {
        self.backend.supports(op)
            && match op {
                Operation::VramRead => s.vram_query,
                Operation::Reserve => s.vram_reserve,
                Operation::Chat => s.chat,
                _ => true,
            }
    }

    #[cfg(feature = "portable")]
    pub(crate) fn portable_ready(
        &self,
        context: usize,
        chat: bool,
        stop: bool,
        hold: bool,
        batch: bool,
        slots: u32,
    ) {
        let mut flags =
            json!({"source":"ready","stop":stop,"hold":hold,"hold_batch":batch,"multi":slots});
        let (dialect, draft_window) = {
            let state = self.lock();
            (state.dialect, state.draft_window)
        };
        if let Some(dialect) = dialect {
            // This value comes from the launch. It does not authenticate the child.
            flags["selected_dialect"] = json!(dialect.label());
            if dialect == StrataDialect::V0242Main {
                flags["requested_prefill"] = json!(crate::portable_worker::STRATA_MAIN_PREFILL);
                flags["requested_spec"] = json!(crate::portable_worker::STRATA_MAIN_SPEC);
                flags["max_sampled_top_k"] = json!(64);
            }
            if let Some(window) = draft_window {
                flags["requested_draft"] = json!("dflash2");
                let key = if dialect == StrataDialect::V0242Main {
                    "requested_spec"
                } else {
                    "requested_draft_k"
                };
                flags[key] = json!(window);
            }
        }
        self.ready(context, chat, Some(flags));
    }

    fn tools_for(&self, state: &State) -> bool {
        #[cfg(feature = "portable")]
        if self.backend == Backend::Portable {
            return state.chat
                && matches!(
                    state.dialect,
                    Some(StrataDialect::V0242Main | StrataDialect::V0242Muse)
                );
        }
        state.chat && self.backend.structured()
    }

    pub(super) fn tools_ready(&self) -> bool {
        self.tools_for(&self.lock())
    }

    pub(super) fn readiness(&self) -> (bool, bool, usize) {
        let s = self.lock();
        (
            s.ready,
            s.chat,
            if s.ready { s.effective } else { self.requested },
        )
    }

    pub(crate) fn cancelled(&self) -> bool {
        let s = self.lock();
        s.retired
            || s.active
                .is_none_or(|a| a.terminal.is_some() || Instant::now() >= a.deadline)
    }

    pub(crate) fn retire(&self) {
        let mut s = self.lock();
        if !s.retired {
            s.revision += 1;
            s.chat = false;
            s.ready = false;
            s.retired = true;
            self.record(&mut s, Transition::Retired);
        }
    }

    pub(crate) fn cleanup(&self, reaped: bool) {
        self.retire();
        let mut s = self.lock();
        if s.cleanup.is_none() {
            s.cleanup = Some(reaped);
            self.record(
                &mut s,
                if reaped {
                    Transition::Reaped
                } else {
                    Transition::Residual
                },
            );
        }
    }

    #[cfg(feature = "portable")]
    pub(crate) fn observe_portable(&self, slots: Option<u64>, cards: Vec<(u32, u64, u64)>) {
        let rows: Vec<_> = cards.iter().take(64).map(|(device,mapped,free)|
            json!({"device":device,"mapped_mib":mapped,"free_mib":free})).collect();
        self.observe(
            None,
            json!({"source":"strata_vram","global_expert_slots":slots,"cards":rows,
            "truncated":cards.len()>64,"expert_bytes":null,"tier_hits":null,"kv_bytes":null}),
        );
    }

    #[cfg(feature = "portable")]
    pub(crate) fn observe_portable_progress(&self, done: u64, total: u64) {
        self.observe(
            None,
            json!({"source":"strata_pp","done_tokens":done,"total_tokens":total}),
        );
    }

    #[cfg(feature = "portable")]
    pub(crate) fn observe_portable_turn(
        &self,
        hits: Option<u64>,
        lookups: Option<u64>,
        ram_blobs: Option<u64>,
        file_blobs: Option<u64>,
    ) {
        self.observe(
            None,
            json!({"source":"strata_done","scope":"turn","hits":hits,
            "lookups":lookups,"ram_blobs":ram_blobs,"file_blobs":file_blobs,"tier_hits":null}),
        );
    }

    fn observe(&self, expected: Option<Key>, mut data: Value) {
        let mut s = self.lock();
        if let Some(a) = s.active
            && expected.is_none_or(|key| key == a.key)
            && a.started
            && a.terminal.is_none()
            && !s.retired
            && Instant::now() < a.deadline
        {
            data["tick_us"] = json!(self.tick());
            data["job"] = json!(a.key.job);
            s.observation = Some(data);
        }
    }

    pub(super) fn evidence(&self) -> Value {
        let s = self.lock();
        let b = self.backend;
        let state = if s.retired {
            "retired"
        } else if !s.ready {
            "loading"
        } else if let Some(a) = s.active {
            if a.terminal.is_some() {
                "draining"
            } else if a.started {
                "running"
            } else {
                "queued"
            }
        } else {
            "ready"
        };
        let supported = |op| s.ready && self.supports(&s, op);
        let reason = if s.retired {
            "retired"
        } else if !s.ready {
            "loading"
        } else if !s.chat {
            s.chat_reason.unwrap_or("tokenizer_or_context_unavailable")
        } else {
            "ready"
        };
        let evidence = json!({
            "version":1, "backend":b.name(),"package":env!("CARGO_PKG_VERSION"),
            "build":null,"donor_verified":null,
            "features":{"portable":cfg!(feature="portable"),"native_v2":cfg!(feature="native-v2"),
                        "native_qwen4":cfg!(feature="native-qwen4")},
            "container":if b==Backend::Portable {"gguf"} else {"basalt"},
            "session":self.epoch,"epoch":self.epoch,"revision":s.revision,"state":state,
            "id_scope":"process","loaded":s.ready,"chat_ready":s.chat,
            "admission_available":s.ready && s.active.is_none(),
            "job":s.active.map(|a|a.key.job),"operation":s.active.map(|a|a.op),
            "deadline_us":s.active.map(|a|a.deadline.duration_since(self.origin).as_micros() as u64),
            "cancel_generation":s.cancelled,"tick_us":self.tick(),"last_terminal":s.last,
            "child_reaped":s.cleanup,"requested_context":self.requested,
            "effective_context":s.ready.then_some(s.effective),"launch":self.launch,
            "grant":{"device_list":null,"dedicated_bytes":null,"pinned_bytes":null,"pageable_bytes":null,
                     "scratch_bytes":null,"draft_bytes":null,"source":"no_external_lease"},
            "capabilities":{"chat":supported(Operation::Chat),"chat_reason":reason,
                "status":supported(Operation::Status),"vram_read":supported(Operation::VramRead),
                "reserve":supported(Operation::Reserve),"trim":supported(Operation::Trim),
                "tools":self.tools_for(&s),"reasoning":s.chat && b.structured(),
                "sampling":s.chat && b.sampling(),"images":false,"snapshot":false,
                "handshake":s.flags},
            "observation":s.observation,"moves_completed":null,"bytes_reclaimed":null,
            "trace_complete":s.trace.replay().is_ok(),"trace":s.trace
        });
        // A child-reported configuration only. Allocations and KV bytes remain unknown.
        #[cfg(feature = "portable")]
        if s.ready
            && self.launch.is_object()
            && let Some((format, swa)) = s.reported_kv
        {
            let mut evidence = evidence;
            let launch = &mut evidence["launch"];
            launch["effective_kv"] = json!(format);
            launch["effective_kv_source"] = json!("strata_info");
            if let Some(swa) = swa {
                launch["effective_kv_swa"] = json!(swa);
            }
            return evidence;
        }
        evidence
    }
}

pub(crate) struct Dispatch {
    work: Work,
    key: Key,
    control: Arc<Control>,
}

pub(crate) struct Running {
    control: Arc<Control>,
    key: Key,
}
pub(super) struct Pending {
    control: Arc<Control>,
    key: Key,
    deadline: Instant,
    finished: bool,
    watchdog: Option<tokio::task::JoinHandle<()>>,
}

impl Control {
    pub(super) fn submit(
        self: &Arc<Self>,
        tx: &mpsc::Sender<Dispatch>,
        work: Work,
        budget: Duration,
    ) -> Result<Pending, StatusCode> {
        let op = Operation::of(&work);
        #[cfg(feature = "portable")]
        if let Work::Chat(chat) = &work {
            // Check possibly long messages outside the supervisor lock. The
            // dialect is fixed once the worker has announced readiness.
            let dialect = self.lock().dialect;
            if let Some(dialect) = dialect
                && !crate::portable_worker::supports_messages(dialect, &chat.messages)
            {
                return Err(StatusCode::BAD_REQUEST);
            }
        }
        let mut s = self.lock();
        if !s.ready {
            return Err(StatusCode::SERVICE_UNAVAILABLE);
        }
        if !self.supports(&s, op) {
            return Err(StatusCode::NOT_IMPLEMENTED);
        }
        #[cfg(feature = "portable")]
        if let (Some(dialect), Work::Chat(chat)) = (s.dialect, &work)
            && !u32::try_from(chat.sampling.top_k).is_ok_and(|k| dialect.supports_top_k(k))
        {
            return Err(StatusCode::BAD_REQUEST);
        }
        if s.active.is_some() {
            return Err(if matches!(op, Operation::Status | Operation::VramRead) {
                StatusCode::SERVICE_UNAVAILABLE
            } else {
                StatusCode::TOO_MANY_REQUESTS
            });
        }
        let slot = tx.try_reserve().map_err(|err| match err {
            mpsc::error::TrySendError::Full(_) => StatusCode::TOO_MANY_REQUESTS,
            mpsc::error::TrySendError::Closed(_) => StatusCode::SERVICE_UNAVAILABLE,
        })?;
        s.jobs += 1;
        let key = Key {
            epoch: self.epoch,
            revision: s.revision,
            job: s.jobs,
        };
        let deadline = Instant::now() + budget;
        s.active = Some(Active {
            key,
            op,
            deadline,
            started: false,
            returned: false,
            applied: false,
            terminal: None,
        });
        self.record(&mut s, Transition::Queued);
        slot.send(Dispatch {
            work,
            key,
            control: self.clone(),
        });
        drop(s);
        // A slow SSE consumer can stop polling the HTTP body altogether.
        // The executor keeps its slot until it returns, even after this fires.
        let watchdog = tokio::runtime::Handle::try_current().ok().map(|runtime| {
            let control = self.clone();
            runtime.spawn(async move {
                tokio::time::sleep_until(deadline.into()).await;
                let mut expired = Pending {
                    control,
                    key,
                    deadline,
                    finished: false,
                    watchdog: None,
                };
                expired.finish(Outcome::Uncertain);
            })
        });
        Ok(Pending {
            control: self.clone(),
            key,
            deadline,
            finished: false,
            watchdog,
        })
    }
}

impl Dispatch {
    pub(crate) fn start(self) -> Option<(Work, Running)> {
        let mut s = self.control.lock();
        let a = s.active?;
        if !s.ready
            || a.key != self.key
            || s.revision != self.key.revision
            || a.started
            || a.terminal.is_some()
            || Instant::now() >= a.deadline
            || self.work.closed()
        {
            return None;
        }
        s.active.as_mut()?.started = true;
        self.control.record(&mut s, Transition::Running);
        drop(s);
        Some((
            self.work,
            Running {
                key: self.key,
                control: self.control,
            },
        ))
    }
}

#[cfg(any(test, feature = "native-v2"))]
impl Running {
    pub(super) fn trim_applied(&self) {
        let mut s = self.control.lock();
        if let Some(a) = s.active.as_mut()
            && a.key == self.key
            && a.op == Operation::Trim
        {
            a.applied = true;
        }
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        let mut s = self.control.lock();
        if let Some(a) = &mut s.active
            && a.key == self.key
        {
            a.returned = true;
            if a.terminal.is_some() {
                self.control.record(&mut s, Transition::Released);
                s.active = None;
            }
        }
    }
}

impl Pending {
    pub(super) async fn wait<F: std::future::Future>(&self, f: F) -> Option<F::Output> {
        tokio::time::timeout_at(self.deadline.into(), f).await.ok()
    }

    pub(super) fn valid(&self) -> bool {
        let s = self.control.lock();
        s.ready
            && s.revision == self.key.revision
            && Instant::now() < self.deadline
            && s.active
                .is_some_and(|a| a.key == self.key && a.started && a.terminal.is_none())
    }

    pub(super) fn observe_native(&self, telemetry: &tachylite_blackwell::v2::TelemetryV2) {
        if self.control.backend == Backend::NativeV2 {
            self.control.observe(
                Some(self.key),
                json!({"source":"native_telemetry","kv_scope":"aggregate",
                "kv_bytes":(telemetry.kv_bytes >= 0).then_some(telemetry.kv_bytes),
                "expert_rows":telemetry.experts_by_card.iter().take(8).collect::<Vec<_>>(),
                "tier_hits":null,"tier_reason":"disjoint_counters_unverified"}),
            );
        }
    }

    pub(super) fn applied_unobserved(&self) -> bool {
        self.control.lock().last
            == Some((self.key.job, Operation::Trim, Outcome::AppliedUnobserved))
    }

    pub(super) fn finish(&mut self, result: Outcome) -> bool {
        if self.finished {
            return false;
        }
        self.finished = true;
        let mut s = self.control.lock();
        let Some(a) = s
            .active
            .filter(|a| a.key == self.key && a.terminal.is_none())
        else {
            return false;
        };
        let valid =
            s.ready && a.started && s.revision == self.key.revision && Instant::now() < a.deadline;
        let result = if a.applied && (!valid || result != Outcome::Success) {
            Outcome::AppliedUnobserved
        } else if a.started
            && ((!valid && result != Outcome::Failed)
                || (a.op.mutation() && matches!(result, Outcome::Cancelled | Outcome::Failed)))
        {
            Outcome::Uncertain
        } else if !a.started && result == Outcome::Success {
            Outcome::Failed
        } else {
            result
        };
        if !a.returned && a.started && matches!(result, Outcome::Uncertain | Outcome::Cancelled) {
            s.cancelled += 1;
            self.control.record(&mut s, Transition::Cancelling);
        }
        s.last = Some((a.key.job, a.op, result));
        s.active.as_mut().unwrap().terminal = Some(result);
        self.control.record(&mut s, Transition::Terminal(result));
        if !a.started || a.returned {
            self.control.record(&mut s, Transition::Released);
            s.active = None;
        }
        valid
    }
}

impl Drop for Pending {
    fn drop(&mut self) {
        if let Some(task) = self.watchdog.take() {
            task.abort();
        }
        if !self.finished {
            self.finish(Outcome::Cancelled);
        }
    }
}
