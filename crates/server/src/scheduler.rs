use crate::{
    ContextSlotOccupancy, DeviceResidency, EngineOutput, EngineRequest, Error, ExecutionSession,
    InferenceEngine, PrioritySource, QuantumKind, QuantumObservation, SchedulerPolicyConfig,
    SchedulingClass, SessionStep, TelemetryUnavailable,
};
use parking_lot::Mutex;
use serde::Serialize;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashMap, VecDeque},
    io::Write,
    sync::{
        Arc,
        atomic::{AtomicU64, AtomicUsize, Ordering},
        mpsc::{self, Receiver, Sender, SyncSender, TrySendError},
    },
    thread,
    time::{Duration, Instant},
};
use uuid::Uuid;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct SchedulerMetrics {
    pub admitted: u64,
    pub completed: u64,
    pub cancelled: u64,
    pub deadlines: u64,
    pub failed: u64,
    pub rounds: u64,
    pub runnable: usize,
    pub waiting_for_consumer: usize,
    pub diagnostic_records: u64,
    pub diagnostic_records_lost: u64,
    pub diagnostic_records_delivered: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct SchedulerStatus {
    pub policy: SchedulerPolicyConfig,
    pub metrics: SchedulerMetrics,
    pub diagnostic_loss_by_kind: HashMap<String, u64>,
}

#[derive(Clone, Debug, Serialize)]
struct SchedulerDecision {
    #[serde(rename = "type")]
    record_type: &'static str,
    transport_correlation_id: String,
    inference_operation_id: String,
    execution_session_id: String,
    principal: String,
    class: SchedulingClass,
    priority_source: PrioritySource,
    model_id: String,
    model_epoch: u64,
    slot: usize,
    queue_age_ms: u128,
    queue_age_rounds: u64,
    age_promotions: u8,
    quantum_kind: QuantumKind,
    charged_tokens: usize,
    quantum_duration_ns: u128,
    context_placement: String,
    executor_slot_occupied: bool,
    transition_cost_bytes: u64,
    capacity_reserved_bytes: u64,
    cancelled: bool,
    deadline_expired: bool,
    reason: &'static str,
}

#[derive(Clone, Debug, Serialize)]
struct DiagnosticLossSummary {
    #[serde(rename = "type")]
    record_type: &'static str,
    total: u64,
    by_kind: HashMap<String, u64>,
}

#[derive(Default)]
struct DiagnosticLoss {
    pending_total: u64,
    pending_by_kind: HashMap<String, u64>,
    all_by_kind: HashMap<String, u64>,
}

struct SchedulerDiagnostics {
    enabled: bool,
    sender: SyncSender<String>,
    emitted: AtomicU64,
    delivered: Arc<AtomicU64>,
    lost: AtomicU64,
    loss: Mutex<DiagnosticLoss>,
}

impl SchedulerDiagnostics {
    fn stderr(capacity: usize, enabled: bool) -> Arc<Self> {
        Self::with_sink_enabled(capacity, enabled, |line| {
            let mut stderr = std::io::stderr().lock();
            let _ = writeln!(stderr, "{line}");
        })
    }

    fn with_sink(capacity: usize, sink: impl Fn(&str) + Send + 'static) -> Arc<Self> {
        Self::with_sink_enabled(capacity, true, sink)
    }

    fn with_sink_enabled(
        capacity: usize,
        enabled: bool,
        sink: impl Fn(&str) + Send + 'static,
    ) -> Arc<Self> {
        let delivered = Arc::new(AtomicU64::new(0));
        let worker_delivered = delivered.clone();
        let (sender, receiver) = mpsc::sync_channel::<String>(capacity);
        thread::Builder::new()
            .name("cusco-scheduler-diagnostics".into())
            .spawn(move || {
                while let Ok(line) = receiver.recv() {
                    sink(&line);
                    worker_delivered.fetch_add(1, Ordering::Release);
                }
            })
            .expect("scheduler diagnostic worker starts");
        Arc::new(Self {
            enabled,
            sender,
            emitted: AtomicU64::new(0),
            lost: AtomicU64::new(0),
            delivered,
            loss: Mutex::new(DiagnosticLoss::default()),
        })
    }

    fn emit<T: Serialize>(&self, kind: &str, record: &T) {
        if !self.enabled {
            return;
        }
        let Ok(line) = serde_json::to_string(record) else {
            self.record_loss("serialization_error");
            return;
        };
        self.flush_loss_summary();
        match self.sender.try_send(line) {
            Ok(()) => {
                self.emitted.fetch_add(1, Ordering::Relaxed);
            }
            Err(TrySendError::Full(_)) | Err(TrySendError::Disconnected(_)) => {
                self.record_loss(kind);
            }
        }
    }

    fn flush_loss_summary(&self) {
        let summary = {
            let loss = self.loss.lock();
            if loss.pending_total == 0 {
                return;
            }
            DiagnosticLossSummary {
                record_type: "scheduler_diagnostic_loss",
                total: loss.pending_total,
                by_kind: loss.pending_by_kind.clone(),
            }
        };
        let Ok(line) = serde_json::to_string(&summary) else {
            return;
        };
        if self.sender.try_send(line).is_ok() {
            self.emitted.fetch_add(1, Ordering::Relaxed);
            let mut loss = self.loss.lock();
            loss.pending_total = 0;
            loss.pending_by_kind.clear();
        }
    }

    fn record_loss(&self, kind: &str) {
        self.lost.fetch_add(1, Ordering::Relaxed);
        let mut loss = self.loss.lock();
        loss.pending_total = loss.pending_total.saturating_add(1);
        *loss.pending_by_kind.entry(kind.into()).or_default() += 1;
        *loss.all_by_kind.entry(kind.into()).or_default() += 1;
    }

    fn loss_by_kind(&self) -> HashMap<String, u64> {
        self.loss.lock().all_by_kind.clone()
    }
}

#[derive(Clone, Debug, Hash, PartialEq, Eq)]
struct FlowKey {
    principal: String,
    class: SchedulingClass,
}

struct PolicyEntry {
    id: u64,
    flow: FlowKey,
    admitted_round: u64,
    admitted_at: Instant,
}

struct Selection {
    id: u64,
    queue_age_rounds: u64,
    queue_age_ms: u128,
    promotions: u8,
    charge_scale: i64,
}

struct FairPolicy {
    config: SchedulerPolicyConfig,
    runnable: VecDeque<PolicyEntry>,
    deficits: HashMap<FlowKey, i64>,
    round: u64,
    cursor: usize,
}

impl FairPolicy {
    fn new(config: SchedulerPolicyConfig) -> Self {
        Self {
            config,
            runnable: VecDeque::new(),
            deficits: HashMap::new(),
            round: 0,
            cursor: 0,
        }
    }

    fn enqueue(&mut self, id: u64, flow: FlowKey, admitted_round: u64, admitted_at: Instant) {
        self.runnable.push_back(PolicyEntry {
            id,
            flow,
            admitted_round,
            admitted_at,
        });
    }

    fn effective_class(&self, entry: &PolicyEntry) -> (SchedulingClass, u8) {
        let promotions = ((self.round.saturating_sub(entry.admitted_round))
            / self.config.promotion_rounds)
            .min(2) as u8;
        let class = match (entry.flow.class, promotions) {
            (SchedulingClass::Batch, 1) => SchedulingClass::Standard,
            (SchedulingClass::Batch, 2) | (SchedulingClass::Standard, 1..) => {
                SchedulingClass::Interactive
            }
            (class, _) => class,
        };
        (class, promotions)
    }

    fn weight(&self, class: SchedulingClass) -> i64 {
        let weight = match class {
            SchedulingClass::Interactive => self.config.interactive_weight,
            SchedulingClass::Standard => self.config.standard_weight,
            SchedulingClass::Batch => self.config.batch_weight,
        };
        i64::from(weight.saturating_mul(self.config.deficit_refill))
    }

    fn select<F>(&mut self, mut available: F) -> Option<Selection>
    where
        F: FnMut(u64) -> bool,
    {
        if self.runnable.is_empty() {
            return None;
        }
        let mut heads = Vec::<(usize, FlowKey, SchedulingClass, u8, i64)>::new();
        for (index, entry) in self.runnable.iter().enumerate() {
            if heads.iter().any(|(_, flow, _, _, _)| flow == &entry.flow) {
                continue;
            }
            if !available(entry.id) {
                continue;
            }
            let (class, promotions) = self.effective_class(entry);
            let credit = self.weight(class);
            heads.push((index, entry.flow.clone(), class, promotions, credit));
        }
        if heads.is_empty() {
            return None;
        }
        self.round = self.round.saturating_add(1);
        for (_, flow, _, _, credit) in &heads {
            *self.deficits.entry(flow.clone()).or_default() = self
                .deficits
                .get(flow)
                .copied()
                .unwrap_or_default()
                .saturating_add(*credit)
                .min(credit.saturating_mul(8));
        }
        let total_weight = heads
            .iter()
            .map(|(_, _, _, _, weight)| *weight)
            .sum::<i64>()
            .max(1);
        let max_deficit = heads
            .iter()
            .map(|(_, flow, _, _, _)| self.deficits.get(flow).copied().unwrap_or_default())
            .max()
            .unwrap_or_default();
        let eligible = heads
            .iter()
            .filter(|(_, flow, _, _, _)| {
                self.deficits.get(flow).copied().unwrap_or_default() == max_deficit
            })
            .collect::<Vec<_>>();
        let selected = eligible[self.cursor % eligible.len()];
        self.cursor = (self.cursor + 1) % eligible.len();
        let entry = self
            .runnable
            .remove(selected.0)
            .expect("selected entry exists");
        Some(Selection {
            id: entry.id,
            queue_age_rounds: self.round.saturating_sub(entry.admitted_round),
            queue_age_ms: entry.admitted_at.elapsed().as_millis(),
            promotions: selected.3,
            charge_scale: total_weight,
        })
    }

    fn charge(&mut self, flow: &FlowKey, tokens: usize, scale: i64) {
        *self.deficits.entry(flow.clone()).or_default() -=
            (tokens.max(1) as i64).saturating_mul(scale);
    }

    fn clear_if_idle(&mut self, flow: &FlowKey, jobs: &HashMap<u64, Job>) {
        if !self.runnable.iter().any(|entry| &entry.flow == flow)
            && !jobs.values().any(|job| &job.flow == flow)
        {
            self.deficits.remove(flow);
        }
    }

    fn remove(&mut self, id: u64) -> bool {
        let previous = self.runnable.len();
        self.runnable.retain(|entry| entry.id != id);
        self.runnable.len() != previous
    }
}

enum ClientMessage {
    Token {
        id: i32,
        piece: Vec<u8>,
        terminal_or_control: bool,
    },
    Finished(EngineOutput),
    Failed(Error),
}

#[derive(Clone, Debug, Hash, PartialEq, Eq)]
struct ModelKey {
    model_id: String,
    model_epoch: u64,
}

enum Command {
    Submit {
        id: u64,
        request: Box<EngineRequest>,
        response: Sender<ClientMessage>,
    },
    Continue(u64),
    Stop(u64),
    Cancel(u64),
    Shutdown,
}

enum SchedulerEvent {
    Client(Command),
    SlotsResolved(ModelKey, usize),
    SlotCompleted(Box<SlotCompletion>),
}

enum SlotAction {
    Start {
        request: Box<EngineRequest>,
        resolve_slots: bool,
    },
    Step(Box<dyn ExecutionSession>),
    Finish(Box<dyn ExecutionSession>),
    Cancel(Box<dyn ExecutionSession>),
}

struct SlotTask {
    id: u64,
    action: SlotAction,
    selection: Option<Selection>,
}
struct SlotCompletion {
    id: u64,
    result: Result<SessionStep, Error>,
    session: Option<Box<dyn ExecutionSession>>,
    selection: Option<Selection>,
    quantum_duration_ns: u128,
}
struct SlotWorker {
    sender: Sender<SlotTask>,
    handle: thread::JoinHandle<()>,
    busy: bool,
    bound_jobs: usize,
}

#[derive(Default)]
struct ModelWorkers {
    // Only one worker may resolve unknown placement capacity.
    capacity: Option<usize>,
    workers: BTreeMap<usize, SlotWorker>,
}

impl ModelWorkers {
    fn available_slot(
        &self,
        bound: Option<usize>,
        forced: Option<usize>,
    ) -> Result<Option<usize>, usize> {
        if let Some(index) = bound {
            return Ok((!self.workers[&index].busy).then_some(index));
        }
        let Some(capacity) = self.capacity else {
            return Ok(self.workers.is_empty().then_some(forced.unwrap_or(0)));
        };
        if let Some(index) = forced {
            if index >= capacity {
                return Err(capacity);
            }
            return Ok(self
                .workers
                .get(&index)
                .is_none_or(|worker| !worker.busy)
                .then_some(index));
        }
        let idle = self
            .workers
            .range(..capacity)
            .filter(|(_, worker)| !worker.busy)
            .min_by_key(|(_, worker)| worker.bound_jobs);
        if idle.is_none_or(|(_, worker)| worker.bound_jobs > 0) {
            // A pinned request can create a higher slot without starting workers below it.
            let next = self
                .workers
                .keys()
                .enumerate()
                .find_map(|(next, &index)| (next != index).then_some(next))
                .unwrap_or(self.workers.len());
            if next < capacity {
                return Ok(Some(next));
            }
        }
        Ok(idle.map(|(&index, _)| index))
    }
}

struct Job {
    request: Option<Box<EngineRequest>>,
    session: Option<Box<dyn ExecutionSession>>,
    control: Arc<crate::RequestControl>,
    response: Sender<ClientMessage>,
    flow: FlowKey,
    scheduling: crate::SchedulingMetadata,
    model: ModelKey,
    forced_slot: Option<usize>,
    slot: Option<usize>,
    execution_session_id: String,
    admitted_round: u64,
    admitted_at: Instant,
    in_flight: bool,
    waiting: bool,
    finish_requested: bool,
    cancel_requested: bool,
}

struct SchedulerCounters {
    admitted: AtomicU64,
    completed: AtomicU64,
    cancelled: AtomicU64,
    deadlines: AtomicU64,
    failed: AtomicU64,
    rounds: AtomicU64,
    runnable: AtomicUsize,
    waiting: AtomicUsize,
}

impl Default for SchedulerCounters {
    fn default() -> Self {
        Self {
            admitted: AtomicU64::new(0),
            completed: AtomicU64::new(0),
            cancelled: AtomicU64::new(0),
            deadlines: AtomicU64::new(0),
            failed: AtomicU64::new(0),
            rounds: AtomicU64::new(0),
            runnable: AtomicUsize::new(0),
            waiting: AtomicUsize::new(0),
        }
    }
}

pub struct WorkloadScheduler {
    inner: Arc<dyn InferenceEngine>,
    commands: Sender<SchedulerEvent>,
    next_id: AtomicU64,
    policy: SchedulerPolicyConfig,
    counters: Arc<SchedulerCounters>,
    diagnostics: Arc<SchedulerDiagnostics>,
    worker: Mutex<Option<thread::JoinHandle<()>>>,
}

impl WorkloadScheduler {
    pub fn new(
        inner: Arc<dyn InferenceEngine>,
        policy: SchedulerPolicyConfig,
    ) -> Result<Arc<Self>, Error> {
        Self::new_with_diagnostics(inner, policy, None::<fn(&str)>)
    }
    pub fn new_with_diagnostics<F>(
        inner: Arc<dyn InferenceEngine>,
        policy: SchedulerPolicyConfig,
        sink: Option<F>,
    ) -> Result<Arc<Self>, Error>
    where
        F: Fn(&str) + Send + 'static,
    {
        let policy = policy.validate()?;
        let diagnostics = match sink {
            Some(sink) => SchedulerDiagnostics::with_sink(policy.diagnostic_capacity, sink),
            None => {
                SchedulerDiagnostics::stderr(policy.diagnostic_capacity, policy.diagnostics_enabled)
            }
        };
        let counters = Arc::new(SchedulerCounters::default());
        let (events, receiver) = mpsc::channel();
        let worker_inner = inner.clone();
        let worker_counters = counters.clone();
        let worker_diagnostics = diagnostics.clone();
        let worker_events = events.clone();
        let worker = thread::Builder::new()
            .name("cusco-workload-scheduler".into())
            .spawn(move || {
                run_scheduler(
                    worker_inner,
                    policy,
                    worker_events,
                    receiver,
                    worker_counters,
                    worker_diagnostics,
                )
            })
            .map_err(|error| Error::State(error.to_string()))?;
        Ok(Arc::new(Self {
            inner,
            commands: events,
            next_id: AtomicU64::new(0),
            policy,
            counters,
            diagnostics,
            worker: Mutex::new(Some(worker)),
        }))
    }

    pub fn status(&self) -> SchedulerStatus {
        SchedulerStatus {
            policy: self.policy,
            metrics: SchedulerMetrics {
                admitted: self.counters.admitted.load(Ordering::Acquire),
                completed: self.counters.completed.load(Ordering::Acquire),
                cancelled: self.counters.cancelled.load(Ordering::Acquire),
                deadlines: self.counters.deadlines.load(Ordering::Acquire),
                failed: self.counters.failed.load(Ordering::Acquire),
                rounds: self.counters.rounds.load(Ordering::Acquire),
                runnable: self.counters.runnable.load(Ordering::Acquire),
                waiting_for_consumer: self.counters.waiting.load(Ordering::Acquire),
                diagnostic_records: self.diagnostics.emitted.load(Ordering::Acquire),
                diagnostic_records_lost: self.diagnostics.lost.load(Ordering::Acquire),
                diagnostic_records_delivered: self.diagnostics.delivered.load(Ordering::Acquire),
            },
            diagnostic_loss_by_kind: self.diagnostics.loss_by_kind(),
        }
    }

    pub fn flush_diagnostics(&self, timeout: Duration) -> bool {
        let target = self.diagnostics.emitted.load(Ordering::Acquire);
        let started = Instant::now();
        while self.diagnostics.delivered.load(Ordering::Acquire) < target {
            if started.elapsed() >= timeout {
                return false;
            }
            thread::sleep(Duration::from_millis(1));
        }
        true
    }
}

impl Drop for WorkloadScheduler {
    fn drop(&mut self) {
        let _ = self
            .commands
            .send(SchedulerEvent::Client(Command::Shutdown));
        if let Some(worker) = self.worker.lock().take() {
            let _ = worker.join();
        }
    }
}

struct SchedulerClientSession {
    id: u64,
    control: Arc<crate::RequestControl>,
    commands: Sender<SchedulerEvent>,
    receiver: Receiver<ClientMessage>,
    waiting_ack: bool,
    finished: Option<EngineOutput>,
}

impl SchedulerClientSession {
    fn receive(&mut self) -> Result<SessionStep, Error> {
        match self.receiver.recv().map_err(|_| Error::Cancelled)? {
            ClientMessage::Token {
                id,
                piece,
                terminal_or_control,
            } => {
                self.waiting_ack = true;
                Ok(SessionStep::Token {
                    id,
                    piece,
                    terminal_or_control,
                    observation: QuantumObservation::model_free(QuantumKind::Decode, 1),
                })
            }
            ClientMessage::Finished(output) => {
                self.finished = Some(output.clone());
                Ok(SessionStep::Finished(output))
            }
            ClientMessage::Failed(error) => Err(error),
        }
    }
}

impl ExecutionSession for SchedulerClientSession {
    fn step(&mut self) -> Result<SessionStep, Error> {
        if let Some(output) = &self.finished {
            return Ok(SessionStep::Finished(output.clone()));
        }
        if self.waiting_ack {
            self.commands
                .send(SchedulerEvent::Client(Command::Continue(self.id)))
                .map_err(|_| Error::Cancelled)?;
            self.waiting_ack = false;
        }
        self.receive()
    }

    fn finish(&mut self) -> Result<EngineOutput, Error> {
        if let Some(output) = &self.finished {
            return Ok(output.clone());
        }
        if self.waiting_ack {
            self.commands
                .send(SchedulerEvent::Client(Command::Stop(self.id)))
                .map_err(|_| Error::Cancelled)?;
            self.waiting_ack = false;
        } else {
            self.commands
                .send(SchedulerEvent::Client(Command::Cancel(self.id)))
                .map_err(|_| Error::Cancelled)?;
        }
        match self.receive()? {
            SessionStep::Finished(output) => Ok(output),
            _ => Err(Error::State("scheduler returned work after stop".into())),
        }
    }
}

impl Drop for SchedulerClientSession {
    fn drop(&mut self) {
        if self.finished.is_none() {
            self.control.cancel();
            let _ = self
                .commands
                .send(SchedulerEvent::Client(Command::Cancel(self.id)));
        }
    }
}

impl InferenceEngine for WorkloadScheduler {
    fn start_session(
        &self,
        mut request: EngineRequest,
    ) -> Result<Box<dyn ExecutionSession>, Error> {
        request.control.check()?;
        if request.scheduling.correlation_id.is_empty() {
            request.scheduling.correlation_id = Uuid::new_v4().to_string();
        }
        if request.scheduling.inference_id.is_empty() {
            request.scheduling.inference_id = Uuid::new_v4().to_string();
        }
        request.prefill_chunk_tokens = self.policy.prefill_tokens;
        let control = request.control.clone();
        let id = self
            .next_id
            .try_update(Ordering::AcqRel, Ordering::Acquire, |id| id.checked_add(1))
            .map_err(|_| Error::State("scheduler session id space exhausted".into()))?;
        let (response, receiver) = mpsc::channel();
        self.commands
            .send(SchedulerEvent::Client(Command::Submit {
                id,
                request: Box::new(request),
                response,
            }))
            .map_err(|_| Error::ShuttingDown)?;
        Ok(Box::new(SchedulerClientSession {
            id,
            control,
            commands: self.commands.clone(),
            receiver,
            waiting_ack: false,
            finished: None,
        }))
    }
    fn prepare_model(&self, model: &crate::ModelRecord) -> Result<(), Error> {
        self.inner.prepare_model(model)
    }

    fn commit_model(&self, model: &crate::ModelRecord, replaced_epoch: Option<u64>) {
        self.inner.commit_model(model, replaced_epoch);
    }

    fn retire_model(&self, id: &str, epoch: u64) {
        self.inner.retire_model(id, epoch);
    }

    fn demote_inactive(&self) -> Result<usize, Error> {
        self.inner.demote_inactive()
    }

    fn sizing_snapshot(&self) -> Result<crate::management::SizingSnapshot, TelemetryUnavailable> {
        self.inner.sizing_snapshot()
    }

    fn accelerator_allocations(
        &self,
    ) -> Result<Vec<cusco_executor::AcceleratorAllocation>, TelemetryUnavailable> {
        self.inner.accelerator_allocations()
    }

    fn device_residency(&self) -> Result<DeviceResidency, TelemetryUnavailable> {
        self.inner.device_residency()
    }

    fn context_slots(&self) -> Result<Option<ContextSlotOccupancy>, TelemetryUnavailable> {
        self.inner.context_slots()
    }

    fn gpu_placement(
        &self,
        device: &cusco_executor::AcceleratorMemory,
    ) -> crate::management::GpuPlacement {
        self.inner.gpu_placement(device)
    }

    fn residency_status(&self) -> Option<Value> {
        let mut status = self.inner.residency_status().unwrap_or_else(|| json!({}));
        if let Some(object) = status.as_object_mut() {
            object.insert(
                "scheduler".into(),
                serde_json::to_value(self.status()).expect("scheduler status serializes"),
            );
        }
        Some(status)
    }
}

fn run_scheduler(
    inner: Arc<dyn InferenceEngine>,
    config: SchedulerPolicyConfig,
    events: Sender<SchedulerEvent>,
    receiver: Receiver<SchedulerEvent>,
    counters: Arc<SchedulerCounters>,
    diagnostics: Arc<SchedulerDiagnostics>,
) {
    let mut policy = FairPolicy::new(config);
    let mut jobs = HashMap::<u64, Job>::new();
    let mut models = HashMap::<ModelKey, ModelWorkers>::new();
    let mut shutting_down = false;
    loop {
        while dispatch_one(
            &inner,
            &events,
            &mut models,
            &mut jobs,
            &mut policy,
            &counters,
        ) {}
        counters
            .runnable
            .store(policy.runnable.len(), Ordering::Release);
        if shutting_down
            && models
                .values()
                .all(|model| model.workers.values().all(|worker| !worker.busy))
        {
            cancel_all_jobs(&mut jobs);
            shutdown_models(&mut models);
            return;
        }
        let Ok(event) = receiver.recv() else {
            cancel_all_jobs(&mut jobs);
            shutdown_models(&mut models);
            return;
        };
        match event {
            SchedulerEvent::Client(Command::Shutdown) => {
                shutting_down = true;
                policy.runnable.clear();
                for (&id, job) in &mut jobs {
                    job.control.cancel();
                    job.cancel_requested = true;
                    stop_waiting(job, &counters);
                    if job.session.is_some() {
                        policy.enqueue(id, job.flow.clone(), job.admitted_round, job.admitted_at);
                    }
                }
            }
            SchedulerEvent::Client(command) if !shutting_down => {
                handle_command(command, &mut models, &mut jobs, &mut policy, &counters)
            }
            SchedulerEvent::Client(Command::Submit { response, .. }) => {
                let _ = response.send(ClientMessage::Failed(Error::ShuttingDown));
            }
            SchedulerEvent::Client(_) => {}
            SchedulerEvent::SlotsResolved(model, capacity) => {
                models
                    .get_mut(&model)
                    .expect("resolving model exists")
                    .capacity = Some(capacity);
            }
            SchedulerEvent::SlotCompleted(completion) => handle_completion(
                *completion,
                &mut models,
                &mut jobs,
                &mut policy,
                &counters,
                &diagnostics,
            ),
        }
    }
}

fn spawn_slot(
    key: ModelKey,
    index: usize,
    inner: Arc<dyn InferenceEngine>,
    events: Sender<SchedulerEvent>,
) -> Result<SlotWorker, Error> {
    let (sender, receiver) = mpsc::channel::<SlotTask>();
    let name = format!(
        "cusco-model-slot-{}-{}-{index}",
        key.model_id, key.model_epoch
    );
    let handle = thread::Builder::new()
        .name(name)
        .spawn(move || {
            while let Ok(task) = receiver.recv() {
                let started = Instant::now();
                let (result, session) =
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match task.action {
                        SlotAction::Start {
                            request,
                            resolve_slots,
                        } => {
                            let session = (|| {
                                request.control.check()?;
                                if resolve_slots {
                                    let capacity = inner
                                        .execution_slots(&request.model, &request.control)?
                                        as usize;
                                    if capacity == 0 {
                                        return Err(Error::State(
                                            "model has no execution slots".into(),
                                        ));
                                    }
                                    events
                                        .send(SchedulerEvent::SlotsResolved(key.clone(), capacity))
                                        .map_err(|_| Error::ShuttingDown)?;
                                    request.control.check()?;
                                    if index >= capacity {
                                        return Err(invalid_slot(index, capacity));
                                    }
                                }
                                inner.start_session_on_slot(*request, index)
                            })();
                            match session {
                                Ok(session) => (
                                    Ok(SessionStep::Progress(QuantumObservation::model_free(
                                        QuantumKind::Preparation,
                                        1,
                                    ))),
                                    Some(session),
                                ),
                                Err(error) => (Err(error), None),
                            }
                        }
                        SlotAction::Step(mut session) => {
                            let result = session.step();
                            let session = match &result {
                                Ok(SessionStep::Progress(_) | SessionStep::Token { .. }) => {
                                    Some(session)
                                }
                                _ => None,
                            };
                            (result, session)
                        }
                        SlotAction::Finish(mut session) => {
                            let result = session.finish().map(SessionStep::Finished);
                            (result, None)
                        }
                        SlotAction::Cancel(session) => {
                            drop(session);
                            (Err(Error::Cancelled), None)
                        }
                    }))
                    .unwrap_or_else(|_| {
                        (Err(Error::State("model slot worker panicked".into())), None)
                    });
                if events
                    .send(SchedulerEvent::SlotCompleted(Box::new(SlotCompletion {
                        id: task.id,
                        result,
                        session,
                        selection: task.selection,
                        quantum_duration_ns: started.elapsed().as_nanos(),
                    })))
                    .is_err()
                {
                    return;
                }
            }
        })
        .map_err(|error| Error::State(error.to_string()))?;
    Ok(SlotWorker {
        sender,
        handle,
        busy: false,
        bound_jobs: 0,
    })
}

fn invalid_slot(index: usize, capacity: usize) -> Error {
    Error::BadRequest(format!(
        "execution slot {index} is out of range (model has {capacity} slots)"
    ))
}

fn dispatch_one(
    inner: &Arc<dyn InferenceEngine>,
    events: &Sender<SchedulerEvent>,
    models: &mut HashMap<ModelKey, ModelWorkers>,
    jobs: &mut HashMap<u64, Job>,
    policy: &mut FairPolicy,
    counters: &SchedulerCounters,
) -> bool {
    let selection = policy.select(|id| {
        jobs.get(&id).is_some_and(|job| {
            !job.in_flight
                && models.get(&job.model).is_none_or(|model| {
                    !matches!(model.available_slot(job.slot, job.forced_slot), Ok(None))
                })
        })
    });
    let Some(selection) = selection else {
        return false;
    };
    let id = selection.id;
    let job = jobs
        .get_mut(&id)
        .expect("policy only selects retained jobs");
    if !models.contains_key(&job.model) {
        models.insert(job.model.clone(), ModelWorkers::default());
    }
    let model = models.get_mut(&job.model).expect("model workers exist");
    let result = (|| {
        let index = match model.available_slot(job.slot, job.forced_slot) {
            Ok(slot) => slot.expect("selected slot is available"),
            Err(capacity) => {
                job.control.check()?;
                return Err(invalid_slot(
                    job.forced_slot.expect("forced slot"),
                    capacity,
                ));
            }
        };
        let worker = match model.workers.entry(index) {
            std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::btree_map::Entry::Vacant(entry) => entry.insert(spawn_slot(
                job.model.clone(),
                index,
                inner.clone(),
                events.clone(),
            )?),
        };
        if job.slot.is_none() {
            job.slot = Some(index);
            worker.bound_jobs += 1;
        }
        let (action, selection) = if let Some(request) = job.request.take() {
            (
                SlotAction::Start {
                    request,
                    resolve_slots: model.capacity.is_none(),
                },
                Some(selection),
            )
        } else {
            let session = job.session.take().expect("started job retains session");
            if job.cancel_requested {
                (SlotAction::Cancel(session), None)
            } else if job.finish_requested {
                (SlotAction::Finish(session), None)
            } else {
                (SlotAction::Step(session), Some(selection))
            }
        };
        worker
            .sender
            .send(SlotTask {
                id,
                action,
                selection,
            })
            .map_err(|_| Error::State("model slot worker stopped".into()))?;
        worker.busy = true;
        job.in_flight = true;
        Ok(())
    })();
    if let Err(error) = result {
        complete_job(id, Err(error), models, jobs, policy, counters);
    }
    true
}

fn handle_command(
    command: Command,
    models: &mut HashMap<ModelKey, ModelWorkers>,
    jobs: &mut HashMap<u64, Job>,
    policy: &mut FairPolicy,
    counters: &SchedulerCounters,
) {
    match command {
        Command::Submit {
            id,
            request,
            response,
        } => {
            let flow = FlowKey {
                principal: request.scheduling.principal.clone(),
                class: request.scheduling.class,
            };
            let admitted_at = Instant::now();
            let admitted_round = policy.round;
            let scheduling = request.scheduling.clone();
            let model = ModelKey {
                model_id: request.model.id.clone(),
                model_epoch: request.model.epoch,
            };
            let control = request.control.clone();
            let forced_slot = control.slot_override().map(|slot| slot as usize);
            jobs.insert(
                id,
                Job {
                    request: Some(request),
                    session: None,
                    control,
                    response,
                    flow: flow.clone(),
                    scheduling,
                    model,
                    forced_slot,
                    slot: None,
                    execution_session_id: Uuid::new_v4().to_string(),
                    admitted_round,
                    admitted_at,
                    in_flight: false,
                    waiting: false,
                    finish_requested: false,
                    cancel_requested: false,
                },
            );
            counters.admitted.fetch_add(1, Ordering::Relaxed);
            policy.enqueue(id, flow, admitted_round, admitted_at);
        }
        Command::Continue(id) => {
            if let Some(job) = jobs.get_mut(&id) {
                stop_waiting(job, counters);
                policy.enqueue(id, job.flow.clone(), job.admitted_round, job.admitted_at);
            }
        }
        Command::Stop(id) => {
            let Some(job) = jobs.get_mut(&id) else { return };
            stop_waiting(job, counters);
            job.finish_requested = true;
            policy.enqueue(id, job.flow.clone(), job.admitted_round, job.admitted_at);
        }
        Command::Cancel(id) => {
            policy.remove(id);
            let Some(job) = jobs.get_mut(&id) else { return };
            job.control.cancel();
            job.cancel_requested = true;
            stop_waiting(job, counters);
            if job.session.is_some() {
                policy.enqueue(id, job.flow.clone(), job.admitted_round, job.admitted_at);
            } else if !job.in_flight {
                complete_job(id, Err(Error::Cancelled), models, jobs, policy, counters);
            }
        }
        Command::Shutdown => unreachable!(),
    }
}

fn handle_completion(
    completion: SlotCompletion,
    models: &mut HashMap<ModelKey, ModelWorkers>,
    jobs: &mut HashMap<u64, Job>,
    policy: &mut FairPolicy,
    counters: &SchedulerCounters,
    diagnostics: &SchedulerDiagnostics,
) {
    let job = jobs.get_mut(&completion.id).expect("in-flight job exists");
    let model = models.get_mut(&job.model).expect("in-flight model exists");
    let slot = job.slot.expect("in-flight job is bound");
    model
        .workers
        .get_mut(&slot)
        .expect("in-flight worker exists")
        .busy = false;
    job.in_flight = false;
    job.session = completion.session;
    let mut terminal = None;
    let mut wait_for_consumer = false;
    let observation = match completion.result {
        Ok(SessionStep::Progress(observation)) => observation,
        Ok(SessionStep::Token {
            id,
            piece,
            terminal_or_control,
            observation,
        }) => {
            if job.cancel_requested
                || job
                    .response
                    .send(ClientMessage::Token {
                        id,
                        piece,
                        terminal_or_control,
                    })
                    .is_err()
            {
                terminal = Some(Err(Error::Cancelled));
            } else {
                counters.waiting.fetch_add(1, Ordering::AcqRel);
                job.waiting = true;
                wait_for_consumer = true;
            }
            observation
        }
        Ok(SessionStep::Finished(output)) => {
            terminal = Some(if job.cancel_requested {
                Err(Error::Cancelled)
            } else {
                Ok(output)
            });
            QuantumObservation::model_free(QuantumKind::Publication, 1)
        }
        Err(error) => {
            terminal = Some(if job.cancel_requested {
                Err(Error::Cancelled)
            } else {
                Err(error)
            });
            QuantumObservation::model_free(QuantumKind::Preparation, 1)
        }
    };
    if job.cancel_requested && terminal.is_none() {
        terminal = Some(Err(Error::Cancelled));
    }
    if let Some(selection) = completion.selection {
        policy.charge(
            &job.flow,
            observation.charged_tokens,
            selection.charge_scale,
        );
        diagnostics.emit(
            "scheduler_decision",
            &SchedulerDecision {
                record_type: "scheduler_decision",
                transport_correlation_id: job.scheduling.correlation_id.clone(),
                inference_operation_id: job.scheduling.inference_id.clone(),
                execution_session_id: job.execution_session_id.clone(),
                principal: job.scheduling.principal.clone(),
                class: job.scheduling.class,
                priority_source: job.scheduling.source,
                model_id: job.model.model_id.clone(),
                model_epoch: job.model.model_epoch,
                slot,
                queue_age_ms: selection.queue_age_ms,
                queue_age_rounds: selection.queue_age_rounds,
                age_promotions: selection.promotions,
                quantum_kind: observation.kind,
                charged_tokens: observation.charged_tokens,
                quantum_duration_ns: completion.quantum_duration_ns,
                context_placement: observation.context_placement,
                executor_slot_occupied: observation.executor_slot_occupied,
                transition_cost_bytes: observation.transition_cost_bytes,
                capacity_reserved_bytes: observation.capacity_reserved_bytes,
                cancelled: matches!(terminal, Some(Err(Error::Cancelled))),
                deadline_expired: matches!(terminal, Some(Err(Error::Deadline))),
                reason: if selection.promotions > 0 {
                    "age_promoted"
                } else {
                    "class_ready"
                },
            },
        );
    }
    if let Some(result) = terminal {
        if job.session.is_none() {
            complete_job(completion.id, result, models, jobs, policy, counters);
            return;
        }
        // Cancellation may race a successful quantum. Drop the session on its own worker:
        // destruction may take residency or native locks.
        debug_assert!(matches!(result, Err(Error::Cancelled)));
        job.cancel_requested = true;
    }
    if !wait_for_consumer {
        policy.enqueue(
            completion.id,
            job.flow.clone(),
            job.admitted_round,
            job.admitted_at,
        );
    }
}

fn stop_waiting(job: &mut Job, counters: &SchedulerCounters) {
    if std::mem::take(&mut job.waiting) {
        counters.waiting.fetch_sub(1, Ordering::AcqRel);
    }
}

fn complete_job(
    id: u64,
    result: Result<EngineOutput, Error>,
    models: &mut HashMap<ModelKey, ModelWorkers>,
    jobs: &mut HashMap<u64, Job>,
    policy: &mut FairPolicy,
    counters: &SchedulerCounters,
) {
    let job = jobs.remove(&id).expect("terminal job exists");
    if let Some(model) = models.get_mut(&job.model) {
        if let Some(index) = job.slot {
            let worker = model.workers.get_mut(&index).expect("bound worker exists");
            worker.bound_jobs -= 1;
            if model.capacity.is_none_or(|capacity| index >= capacity) {
                // Capacity resolution failed or rejected this tentative worker.
                model.workers.remove(&index);
            }
        }
        if !jobs.values().any(|other| other.model == job.model) {
            // Closing the channels lets idle workers exit without a join on the dispatch loop.
            models.remove(&job.model);
        }
    }
    let flow = job.flow.clone();
    send_terminal(job, result, counters);
    policy.clear_if_idle(&flow, jobs);
}

fn cancel_all_jobs(jobs: &mut HashMap<u64, Job>) {
    for (_, job) in jobs.drain() {
        job.control.cancel();
        let _ = job.response.send(ClientMessage::Failed(Error::Cancelled));
    }
}

fn shutdown_models(models: &mut HashMap<ModelKey, ModelWorkers>) {
    for (_, model) in models.drain() {
        for SlotWorker { sender, handle, .. } in model.workers.into_values() {
            drop(sender);
            let _ = handle.join();
        }
    }
}

fn send_terminal(job: Job, result: Result<EngineOutput, Error>, counters: &SchedulerCounters) {
    match result {
        Ok(output) => {
            let _ = job.response.send(ClientMessage::Finished(output));
            counters.completed.fetch_add(1, Ordering::Relaxed);
        }
        Err(Error::Cancelled) => {
            let _ = job.response.send(ClientMessage::Failed(Error::Cancelled));
            counters.cancelled.fetch_add(1, Ordering::Relaxed);
        }
        Err(Error::Deadline) => {
            let _ = job.response.send(ClientMessage::Failed(Error::Deadline));
            counters.deadlines.fetch_add(1, Ordering::Relaxed);
        }
        Err(error) => {
            let _ = job.response.send(ClientMessage::Failed(error));
            counters.failed.fetch_add(1, Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DeterministicEngine, ModelRecord, RequestControl};

    #[derive(Default)]
    struct BlockingEngine {
        active: AtomicUsize,
        max_active: AtomicUsize,
        active_by_model: Mutex<HashMap<String, usize>>,
        max_by_model: Mutex<HashMap<String, usize>>,
    }

    impl InferenceEngine for BlockingEngine {
        fn start_session(
            &self,
            request: EngineRequest,
        ) -> Result<Box<dyn ExecutionSession>, Error> {
            let active = self.active.fetch_add(1, Ordering::AcqRel) + 1;
            self.max_active.fetch_max(active, Ordering::AcqRel);
            {
                let mut by_model = self.active_by_model.lock();
                let current = by_model.entry(request.model.id.clone()).or_default();
                *current += 1;
                let mut maxima = self.max_by_model.lock();
                maxima
                    .entry(request.model.id.clone())
                    .and_modify(|maximum| *maximum = (*maximum).max(*current))
                    .or_insert(*current);
            }
            thread::sleep(Duration::from_millis(50));
            self.active.fetch_sub(1, Ordering::AcqRel);
            *self
                .active_by_model
                .lock()
                .get_mut(&request.model.id)
                .expect("model activity exists") -= 1;
            Ok(Box::new(ImmediateSession {
                output: EngineOutput::default(),
            }))
        }
    }

    struct ImmediateSession {
        output: EngineOutput,
    }

    impl ExecutionSession for ImmediateSession {
        fn step(&mut self) -> Result<SessionStep, Error> {
            Ok(SessionStep::Finished(self.output.clone()))
        }

        fn finish(&mut self) -> Result<EngineOutput, Error> {
            Ok(self.output.clone())
        }
    }

    #[derive(Default)]
    struct PanicOnceEngine {
        panicked: std::sync::atomic::AtomicBool,
    }

    impl InferenceEngine for PanicOnceEngine {
        fn start_session(
            &self,
            _request: EngineRequest,
        ) -> Result<Box<dyn ExecutionSession>, Error> {
            if !self.panicked.swap(true, Ordering::AcqRel) {
                panic!("intentional slot panic");
            }
            Ok(Box::new(ImmediateSession {
                output: EngineOutput::default(),
            }))
        }
    }
    use parking_lot::Mutex;
    use std::{path::PathBuf, time::Duration};

    fn request(class: SchedulingClass, principal: &str, words: usize) -> EngineRequest {
        EngineRequest {
            images: Vec::new(),
            projector_use_gpu: false,
            model: ModelRecord {
                id: "m".into(),
                revision: "r".into(),
                path: PathBuf::from("m.gguf"),
                sha256: String::new(),
                aliases: vec![],
                family: "gemma4".into(),
                size_bytes: 1,
                block_count: 1,
                epoch: 1,
                projector: None,
            },
            prompt: std::iter::repeat_n("x", words)
                .collect::<Vec<_>>()
                .join(" "),
            max_tokens: 2,
            prior_tokens: vec![],
            sampling: Default::default(),
            grammar: None,
            control: Arc::new(RequestControl::new()),
            scheduling: crate::SchedulingMetadata {
                class,
                source: PrioritySource::ControlledWorkload,
                principal: principal.into(),
                correlation_id: Uuid::new_v4().to_string(),
                inference_id: Uuid::new_v4().to_string(),
            },
            prefill_chunk_tokens: 1,
        }
    }

    #[test]
    fn policy_preserves_flow_fifo_and_promotes_waiting_batch_work() {
        let config = SchedulerPolicyConfig {
            promotion_rounds: 2,
            ..Default::default()
        };
        let mut policy = FairPolicy::new(config);
        let now = Instant::now();
        policy.enqueue(
            1,
            FlowKey {
                principal: "p".into(),
                class: SchedulingClass::Batch,
            },
            0,
            now,
        );
        policy.enqueue(
            2,
            FlowKey {
                principal: "p".into(),
                class: SchedulingClass::Batch,
            },
            0,
            now,
        );
        for id in 10..14 {
            policy.enqueue(
                id,
                FlowKey {
                    principal: format!("i{id}"),
                    class: SchedulingClass::Interactive,
                },
                0,
                now,
            );
        }
        let selected = (0..6)
            .filter_map(|_| policy.select(|_| true).map(|s| s.id))
            .collect::<Vec<_>>();
        assert!(selected.contains(&1));
        if selected.contains(&2) {
            assert!(
                selected.iter().position(|id| *id == 1) < selected.iter().position(|id| *id == 2)
            );
        }
    }

    #[test]
    fn weighted_deficits_preserve_class_shares_without_starvation() {
        let config = SchedulerPolicyConfig {
            interactive_weight: 4,
            standard_weight: 2,
            batch_weight: 1,
            promotion_rounds: 10_000,
            ..SchedulerPolicyConfig::default()
        };
        let mut policy = FairPolicy::new(config);
        let now = Instant::now();
        let flows = [
            FlowKey {
                principal: "interactive".into(),
                class: SchedulingClass::Interactive,
            },
            FlowKey {
                principal: "standard".into(),
                class: SchedulingClass::Standard,
            },
            FlowKey {
                principal: "batch".into(),
                class: SchedulingClass::Batch,
            },
        ];
        for (id, flow) in flows.iter().enumerate() {
            policy.enqueue(id as u64, flow.clone(), 0, now);
        }
        let mut counts = [0usize; 3];
        for _ in 0..70 {
            let selected = policy.select(|_| true).unwrap();
            let index = selected.id as usize;
            counts[index] += 1;
            policy.charge(&flows[index], 1, selected.charge_scale);
            policy.enqueue(selected.id, flows[index].clone(), 0, now);
        }
        assert_eq!(counts, [40, 20, 10]);
    }

    #[test]
    fn dropping_a_scheduled_session_cancels_its_shared_control_and_waiting_count() {
        let scheduler = WorkloadScheduler::new(
            Arc::new(DeterministicEngine),
            SchedulerPolicyConfig::default(),
        )
        .unwrap();
        let request = request(SchedulingClass::Standard, "principal", 1);
        let control = request.control.clone();
        let mut session = scheduler.start_session(request).unwrap();
        assert!(matches!(session.step().unwrap(), SessionStep::Token { .. }));
        let wait_for_consumer_count = |expected| {
            let deadline = Instant::now() + Duration::from_secs(2);
            loop {
                let observed = scheduler.status().metrics.waiting_for_consumer;
                if observed == expected {
                    return;
                }
                assert!(
                    Instant::now() < deadline,
                    "expected {expected} waiting, observed {observed}"
                );
                thread::sleep(Duration::from_millis(2));
            }
        };
        wait_for_consumer_count(1);
        drop(session);
        assert!(matches!(control.check(), Err(Error::Cancelled)));
        wait_for_consumer_count(0);
    }

    #[test]
    fn scheduler_diagnostics_are_disabled_by_default() {
        let scheduler = WorkloadScheduler::new(
            Arc::new(DeterministicEngine),
            SchedulerPolicyConfig::default(),
        )
        .unwrap();
        let mut session = scheduler
            .start_session(request(SchedulingClass::Standard, "principal", 1))
            .unwrap();
        assert!(matches!(session.step().unwrap(), SessionStep::Token { .. }));
        session.finish().unwrap();
        assert!(scheduler.flush_diagnostics(Duration::from_secs(1)));
        let metrics = scheduler.status().metrics;
        assert_eq!(metrics.diagnostic_records, 0);
        assert_eq!(metrics.diagnostic_records_delivered, 0);
        assert_eq!(metrics.diagnostic_records_lost, 0);
    }

    #[test]
    fn slot_panics_fail_one_job_without_disabling_the_model() {
        let scheduler = WorkloadScheduler::new(
            Arc::new(PanicOnceEngine::default()),
            SchedulerPolicyConfig::default(),
        )
        .unwrap();
        let mut failed = scheduler
            .start_session(request(SchedulingClass::Standard, "first", 1))
            .unwrap();
        assert!(matches!(
            failed.step(),
            Err(Error::State(message)) if message == "model slot worker panicked"
        ));
        let mut recovered = scheduler
            .start_session(request(SchedulingClass::Standard, "second", 1))
            .unwrap();
        assert!(matches!(
            recovered.step().unwrap(),
            SessionStep::Finished(_)
        ));
    }

    #[test]
    fn dropping_scheduler_cancels_and_joins_outstanding_work() {
        let scheduler = WorkloadScheduler::new(
            Arc::new(DeterministicEngine),
            SchedulerPolicyConfig::default(),
        )
        .unwrap();
        let request = request(SchedulingClass::Standard, "principal", 2);
        let control = request.control.clone();
        let mut session = scheduler.start_session(request).unwrap();
        drop(scheduler);
        assert!(matches!(control.check(), Err(Error::Cancelled)));
        assert!(matches!(session.step(), Err(Error::Cancelled)));
    }

    #[test]
    fn scheduler_interleaves_principals_and_emits_attributed_records() {
        let records = Arc::new(Mutex::new(Vec::new()));
        let captured = records.clone();
        let scheduler = WorkloadScheduler::new_with_diagnostics(
            Arc::new(DeterministicEngine),
            SchedulerPolicyConfig::default(),
            Some(move |line: &str| captured.lock().push(line.to_owned())),
        )
        .unwrap();
        let mut first = scheduler
            .start_session(request(SchedulingClass::Standard, "one", 2))
            .unwrap();
        let mut second = scheduler
            .start_session(request(SchedulingClass::Standard, "two", 2))
            .unwrap();
        assert!(matches!(first.step().unwrap(), SessionStep::Token { .. }));
        assert!(matches!(second.step().unwrap(), SessionStep::Token { .. }));
        first.finish().unwrap();
        second.finish().unwrap();
        assert!(scheduler.flush_diagnostics(Duration::from_secs(1)));
        let parsed = records
            .lock()
            .iter()
            .map(|line| serde_json::from_str::<Value>(line).unwrap())
            .collect::<Vec<_>>();
        assert!(parsed.iter().any(|record| record["principal"] == "one"));
        assert!(parsed.iter().any(|record| record["principal"] == "two"));
        assert!(
            parsed
                .iter()
                .all(|record| record["execution_session_id"].is_string())
        );
    }

    #[test]
    fn diagnostic_overflow_is_counted_without_blocking_scheduler() {
        let scheduler = WorkloadScheduler::new_with_diagnostics(
            Arc::new(DeterministicEngine),
            SchedulerPolicyConfig {
                diagnostic_capacity: 1,
                ..SchedulerPolicyConfig::default()
            },
            Some(|_: &str| thread::sleep(Duration::from_millis(20))),
        )
        .unwrap();
        let mut sessions = (0..8)
            .map(|index| {
                scheduler
                    .start_session(request(SchedulingClass::Standard, &format!("p{index}"), 1))
                    .unwrap()
            })
            .collect::<Vec<_>>();
        for session in &mut sessions {
            let _ = session.step();
            let _ = session.finish();
        }
        assert!(scheduler.status().metrics.diagnostic_records_lost > 0);
        assert!(
            scheduler
                .status()
                .diagnostic_loss_by_kind
                .contains_key("scheduler_decision")
        );
    }

    #[test]
    fn distinct_model_slots_overlap_while_each_model_remains_serialized() {
        let engine = Arc::new(BlockingEngine::default());
        let scheduler =
            WorkloadScheduler::new(engine.clone(), SchedulerPolicyConfig::default()).unwrap();
        let mut sessions = [
            ("a", 1_u64, "a-one"),
            ("a", 1_u64, "a-two"),
            ("b", 2_u64, "b-one"),
        ]
        .into_iter()
        .map(|(model, epoch, principal)| {
            let mut request = request(SchedulingClass::Standard, principal, 1);
            request.model.id = model.into();
            request.model.epoch = epoch;
            scheduler.start_session(request).unwrap()
        })
        .collect::<Vec<_>>();
        let handles = sessions
            .drain(..)
            .map(|mut session| thread::spawn(move || session.step().unwrap()))
            .collect::<Vec<_>>();
        for handle in handles {
            assert!(matches!(
                handle.join().expect("client thread completes"),
                SessionStep::Finished(_)
            ));
        }
        assert_eq!(engine.max_active.load(Ordering::Acquire), 2);
        assert_eq!(engine.max_by_model.lock().get("a"), Some(&1));
        assert_eq!(engine.max_by_model.lock().get("b"), Some(&1));
    }

    const GATE_TIMEOUT: Duration = Duration::from_secs(2);
    type WorkerIdentity = (usize, thread::ThreadId);

    struct WorkerGate(Sender<WorkerIdentity>, Receiver<()>);
    struct TestGate(Receiver<WorkerIdentity>, Sender<()>);

    fn worker_gate() -> (WorkerGate, TestGate) {
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        (
            WorkerGate(entered_tx, release_rx),
            TestGate(entered_rx, release_tx),
        )
    }

    impl WorkerGate {
        fn park(self, slot: usize) {
            self.0.send((slot, thread::current().id())).unwrap();
            self.1.recv_timeout(GATE_TIMEOUT).unwrap();
        }
    }

    impl TestGate {
        fn wait(&self) -> WorkerIdentity {
            self.0.recv_timeout(GATE_TIMEOUT).unwrap()
        }

        fn release(self) {
            self.1.send(()).unwrap();
        }
    }

    struct SlotProbe {
        start: WorkerGate,
        step: WorkerGate,
        dropped: Sender<thread::ThreadId>,
    }

    #[derive(Default)]
    struct GatedSlotsEngine {
        resolving: Mutex<Option<WorkerGate>>,
        probes: Mutex<HashMap<String, SlotProbe>>,
    }

    impl GatedSlotsEngine {
        fn probe(&self, principal: &str) -> (TestGate, TestGate, Receiver<thread::ThreadId>) {
            let (start, start_gate) = worker_gate();
            let (step, step_gate) = worker_gate();
            let (dropped, drop_rx) = mpsc::channel();
            self.probes.lock().insert(
                principal.into(),
                SlotProbe {
                    start,
                    step,
                    dropped,
                },
            );
            (start_gate, step_gate, drop_rx)
        }
    }

    impl InferenceEngine for GatedSlotsEngine {
        fn execution_slots(
            &self,
            model: &ModelRecord,
            control: &RequestControl,
        ) -> Result<u32, Error> {
            control.check()?;
            if model.id == "m" {
                let gate = self.resolving.lock().take();
                if let Some(gate) = gate {
                    gate.park(0);
                    control.check()?;
                }
                Ok(2)
            } else {
                Ok(1)
            }
        }

        fn start_session(
            &self,
            request: EngineRequest,
        ) -> Result<Box<dyn ExecutionSession>, Error> {
            self.start_session_on_slot(request, 0)
        }

        fn start_session_on_slot(
            &self,
            request: EngineRequest,
            slot: usize,
        ) -> Result<Box<dyn ExecutionSession>, Error> {
            let probe = self.probes.lock().remove(&request.scheduling.principal);
            let Some(SlotProbe {
                start,
                step,
                dropped,
            }) = probe
            else {
                return Ok(Box::new(ImmediateSession {
                    output: EngineOutput::default(),
                }));
            };
            start.park(slot);
            Ok(Box::new(GatedSession {
                slot,
                worker: thread::current().id(),
                step: Some(step),
                dropped,
            }))
        }
    }

    struct GatedSession {
        slot: usize,
        worker: thread::ThreadId,
        step: Option<WorkerGate>,
        dropped: Sender<thread::ThreadId>,
    }

    impl ExecutionSession for GatedSession {
        fn step(&mut self) -> Result<SessionStep, Error> {
            assert_eq!(thread::current().id(), self.worker);
            self.step.take().unwrap().park(self.slot);
            // Return work even if cancellation arrived while parked, forcing the
            // scheduler to dispose of the session on the worker.
            Ok(SessionStep::Token {
                id: self.slot as i32,
                piece: vec![],
                terminal_or_control: false,
                observation: QuantumObservation::model_free(QuantumKind::Decode, 1),
            })
        }

        fn finish(&mut self) -> Result<EngineOutput, Error> {
            assert_eq!(thread::current().id(), self.worker);
            Ok(EngineOutput::default())
        }
    }

    impl Drop for GatedSession {
        fn drop(&mut self) {
            let _ = self.dropped.send(thread::current().id());
        }
    }

    #[test]
    fn same_model_slots_overlap_and_keep_worker_affinity_through_cancellation() {
        let engine = Arc::new(GatedSlotsEngine::default());
        let (first_start, first_step, first_drop) = engine.probe("first");
        let (second_start, second_step, second_drop) = engine.probe("second");
        let (third_start, third_step, third_drop) = engine.probe("third");
        let scheduler = WorkloadScheduler::new(engine, SchedulerPolicyConfig::default()).unwrap();
        let first_request = request(SchedulingClass::Standard, "first", 1);
        let first_control = first_request.control.clone();
        let first = scheduler.start_session(first_request).unwrap();
        let first_starting = first_start.wait();
        let mut second = scheduler
            .start_session(request(SchedulingClass::Standard, "second", 1))
            .unwrap();
        let second_starting = second_start.wait();
        assert_eq!(first_starting.0, 0);
        assert_eq!(second_starting.0, 1);
        assert_ne!(first_starting.1, second_starting.1);
        first_start.release();
        second_start.release();
        assert_eq!(first_step.wait(), first_starting);
        assert_eq!(second_step.wait(), second_starting);

        drop(first);
        assert!(matches!(first_control.check(), Err(Error::Cancelled)));
        first_step.release();
        assert_eq!(
            first_drop.recv_timeout(GATE_TIMEOUT).unwrap(),
            first_starting.1
        );
        let mut third = scheduler
            .start_session(request(SchedulingClass::Standard, "third", 1))
            .unwrap();
        assert_eq!(third_start.wait(), first_starting);
        third_start.release();
        assert_eq!(third_step.wait(), first_starting);
        third_step.release();
        assert!(matches!(
            third.step().unwrap(),
            SessionStep::Token { id: 0, .. }
        ));
        third.finish().unwrap();
        assert_eq!(
            third_drop.recv_timeout(GATE_TIMEOUT).unwrap(),
            first_starting.1
        );
        second_step.release();
        assert!(matches!(
            second.step().unwrap(),
            SessionStep::Token { id: 1, .. }
        ));
        second.finish().unwrap();
        assert_eq!(
            second_drop.recv_timeout(GATE_TIMEOUT).unwrap(),
            second_starting.1
        );
        assert_eq!(scheduler.status().metrics.waiting_for_consumer, 0);
    }

    #[test]
    fn resolving_slot_capacity_does_not_block_other_models() {
        let (resolver, resolver_gate) = worker_gate();
        let engine = Arc::new(GatedSlotsEngine::default());
        *engine.resolving.lock() = Some(resolver);
        let scheduler = WorkloadScheduler::new(engine, SchedulerPolicyConfig::default()).unwrap();
        let mut first = scheduler
            .start_session(request(SchedulingClass::Standard, "first", 1))
            .unwrap();
        resolver_gate.wait();
        let mut other = request(SchedulingClass::Standard, "other", 1);
        other.model.id = "other".into();
        let mut second = scheduler.start_session(other).unwrap();
        let (done, completed) = mpsc::channel();
        let handle = thread::spawn(move || done.send(second.step()).unwrap());
        assert!(matches!(
            completed.recv_timeout(GATE_TIMEOUT).unwrap().unwrap(),
            SessionStep::Finished(_)
        ));
        resolver_gate.release();
        handle.join().unwrap();
        assert!(matches!(first.step().unwrap(), SessionStep::Finished(_)));
    }

    fn forced_request(principal: &str, slot: u32) -> EngineRequest {
        let request = request(SchedulingClass::Standard, principal, 1);
        request.control.set_slot_override(Some(slot));
        request
    }

    #[test]
    fn forced_slots_wait_for_the_same_slot_without_blocking_another_slot() {
        let engine = Arc::new(GatedSlotsEngine::default());
        let (resolver, resolver_gate) = worker_gate();
        *engine.resolving.lock() = Some(resolver);
        let (first_start, first_step, _) = engine.probe("first");
        let (same_start, same_step, _) = engine.probe("same");
        let (other_start, other_step, _) = engine.probe("other");
        let (cancelled_start, _, _) = engine.probe("cancelled");
        let scheduler = WorkloadScheduler::new(engine, SchedulerPolicyConfig::default()).unwrap();

        // The first request selects nonzero even while capacity is still unknown.
        let mut first = scheduler.start_session(forced_request("first", 1)).unwrap();
        resolver_gate.wait();
        let mut same = scheduler.start_session(forced_request("same", 1)).unwrap();
        resolver_gate.release();
        let first_worker = first_start.wait();
        assert_eq!(first_worker.0, 1);

        drop(
            scheduler
                .start_session(forced_request("cancelled", 1))
                .unwrap(),
        );
        let mut other = scheduler.start_session(forced_request("other", 0)).unwrap();
        let other_worker = other_start.wait();
        assert_eq!(other_worker.0, 0);
        assert_ne!(other_worker.1, first_worker.1);
        other_start.release();
        assert_eq!(other_step.wait(), other_worker);
        other_step.release();
        assert!(matches!(
            other.step().unwrap(),
            SessionStep::Token { id: 0, .. }
        ));
        other.finish().unwrap();
        assert!(matches!(
            same_start.0.try_recv(),
            Err(mpsc::TryRecvError::Empty)
        ));

        // Range validation does not wait for the busy slot.
        let mut invalid = scheduler
            .start_session(forced_request("invalid", 2))
            .unwrap();
        assert!(matches!(invalid.step(), Err(Error::BadRequest(_))));

        // Release the running start quantum. The scheduler may interleave
        // the two sessions on slot 1 from here; don't prescribe their order.
        first_start.release();
        first_step.1.send(()).unwrap();
        same_start.1.send(()).unwrap();
        same_step.1.send(()).unwrap();
        assert_eq!(first_step.wait(), first_worker);
        assert!(matches!(
            first.step().unwrap(),
            SessionStep::Token { id: 1, .. }
        ));
        assert_eq!(same_start.wait(), first_worker);
        assert_eq!(same_step.wait(), first_worker);
        assert!(matches!(
            same.step().unwrap(),
            SessionStep::Token { id: 1, .. }
        ));
        same.finish().unwrap();
        first.finish().unwrap();
        assert!(matches!(
            cancelled_start.0.try_recv(),
            Err(mpsc::TryRecvError::Empty)
        ));
    }

    #[test]
    fn rejects_out_of_range_forced_slot_during_first_load() {
        let engine = Arc::new(GatedSlotsEngine::default());
        let scheduler = WorkloadScheduler::new(engine, SchedulerPolicyConfig::default()).unwrap();
        let mut invalid = scheduler
            .start_session(forced_request("invalid", u32::MAX))
            .unwrap();
        assert!(matches!(invalid.step(), Err(Error::BadRequest(_))));
        let mut valid = scheduler.start_session(forced_request("valid", 1)).unwrap();
        assert!(matches!(valid.step().unwrap(), SessionStep::Finished(_)));
    }
}
