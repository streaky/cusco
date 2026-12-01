mod shared_snapshots;

use crate::{
    ContextSlotOccupancy, DeviceResidency, EngineOutput, EngineRequest, Error, ExecutionSession,
    InferenceEngine, KvSlotStatus, PrefillMetrics, QuantumKind, QuantumObservation, SessionStep,
    TelemetryUnavailable, residency::CacheResidency,
};
use cusco_context_store::{
    AdapterEpoch, ComponentMask, ContextStore, EvaluatedPrefixId, LogicalContextId, ModelEpoch,
    PersistentTokenSequence,
};
use cusco_executor::{
    Capabilities, Decode, Executor, MappingState, OperatingPoint, RepresentationHandle, RgbImage,
    Sampler,
};
use cusco_physical_manager::{
    Capacity, Component, DeviceResidencyBytes, PhysicalManager, PhysicalRepresentationId, Tier,
};
use parking_lot::Mutex;
use serde::Serialize;
use shared_snapshots::{SharedSnapshots, SnapshotCursor};
use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap},
    fs,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

const ADAPTER_EPOCH: AdapterEpoch = AdapterEpoch(0);
const EXECUTION_SLOT: LogicalContextId = LogicalContextId(u64::MAX);
const DEFAULT_PUBLICATION_INTERVAL_TOKENS: usize = 32;

#[derive(Clone, Copy, Debug)]
struct ExecutionProfile {
    publication_interval_tokens: usize,
    required_components: ComponentMask,
    resident_pages: bool,
}

impl ExecutionProfile {
    fn from_capabilities(
        capabilities: &Capabilities,
        publication_interval_tokens: usize,
    ) -> Result<Self, Error> {
        if publication_interval_tokens == 0 {
            return Err(Error::State(
                "prefix publication interval must be nonzero".into(),
            ));
        }
        if !capabilities.mapped_execution {
            return Err(Error::State(
                "executor does not support mapped execution".into(),
            ));
        }
        let mut required_components = ComponentMask::EMPTY;
        if capabilities.global_kv {
            required_components = required_components.union(ComponentMask::GLOBAL_KV);
        }
        if capabilities.swa {
            required_components = required_components.union(ComponentMask::SWA);
        }
        if capabilities.recurrent {
            required_components = required_components.union(ComponentMask::RECURRENT);
        }
        if required_components == ComponentMask::EMPTY {
            return Err(Error::State(
                "executor did not report any checkpoint state components".into(),
            ));
        }
        Ok(Self {
            publication_interval_tokens,
            required_components,
            resident_pages: false,
        })
    }

    fn required_mask(self) -> ComponentMask {
        self.required_components
    }

    fn components(self) -> impl Iterator<Item = Component> {
        [
            (ComponentMask::GLOBAL_KV, Component::GlobalKv),
            (ComponentMask::SWA, Component::SlidingWindow),
            (ComponentMask::RECURRENT, Component::Recurrent),
        ]
        .into_iter()
        .filter_map(move |(mask, component)| {
            self.required_components.contains(mask).then_some(component)
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct MappedMetrics {
    pub requests: u64,
    pub cache_hits: u64,
    pub cached_tokens: u64,
    pub decoded_tokens: u64,
    pub published_blocks: u64,
    pub reference_switches: u64,
    pub fork_bytes_copied: u64,
    pub export_bytes_copied: u64,
    pub import_bytes_copied: u64,
    pub total_bytes_copied: u64,
    pub graph_recaptures: Option<u64>,
}

#[derive(Clone)]
struct ResidentMapping {
    native: Option<RepresentationHandle>,
    spill: Option<SpilledMapping>,
    representations: Vec<PhysicalRepresentationId>,
    continuation: Decode,
}

#[derive(Clone)]
struct SpilledMapping {
    path: PathBuf,
    bytes: usize,
    position: usize,
}

// Dashboard readers never acquire MappedState. Publish completed samples
// between quanta; never hold a telemetry lock while querying the backend.
struct SlotTelemetry {
    counters: Mutex<(
        Option<cusco_executor::ContextSlots>,
        Option<cusco_executor::ResidentKvStats>,
    )>,
    allocations: Mutex<Result<Vec<cusco_executor::AcceleratorAllocation>, TelemetryUnavailable>>,
    allocations_requested: AtomicBool,
}

struct MappedState {
    executor: Executor,
    root: RepresentationHandle,
    shared_snapshots: Option<Arc<SharedSnapshots>>,
    logical: ContextStore,
    physical: PhysicalManager,
    model_epoch: ModelEpoch,
    resident: HashMap<EvaluatedPrefixId, ResidentMapping>,
    spill_dir: Option<PathBuf>,
    _spill_owner: Option<Arc<PoolSpillDirectory>>,
    spill_capacity: usize,
    spill_bytes: usize,
    page_residency: Option<Box<dyn FnMut(DeviceResidencyBytes) + Send>>,
    telemetry: Arc<SlotTelemetry>,
    metrics: MappedMetrics,
}

impl MappedState {
    fn publish_telemetry(&mut self, final_sample: bool) {
        let pages = self.executor.resident_page_stats();
        let occupancy = self.executor.context_slots();
        *self.telemetry.counters.lock() = (occupancy, pages);
        // Coalesce dashboard demand instead of allocating a backend buffer
        // breakdown for every decoded token.
        if self
            .telemetry
            .allocations_requested
            .swap(false, Ordering::Relaxed)
            || final_sample
        {
            let sample = self
                .executor
                .accelerator_allocations()
                .map_err(|_| TelemetryUnavailable::Unavailable);
            *self.telemetry.allocations.lock() = sample;
        }
        if let (Some(publish), Some(stats)) = (&mut self.page_residency, pages) {
            let bytes = stats.bytes_per_page as usize;
            publish(DeviceResidencyBytes {
                device_active: stats.active_pages as usize * bytes,
                device_warm: (stats.used_pages - stats.active_pages) as usize * bytes,
                ..DeviceResidencyBytes::default()
            });
        }
    }

    fn decode(&mut self, tokens: &[i32]) -> Result<Decode, Error> {
        match self.executor.decode(tokens) {
            Err(cusco_executor::Error::ResidentPoolFull) => {}
            result => return result.map_err(state_error),
        }

        // The failed preflight wrote no rows. Simulate least-recently-used leaf
        // releases, including any parents that become idle, before dropping a handle.
        let candidates = self.eviction_candidates();
        let evict = self
            .executor
            .plan_resident_eviction(
                tokens.len(),
                candidates.iter().map(|id| {
                    self.resident[id]
                        .native
                        .as_ref()
                        .expect("resident candidate")
                }),
            )
            .map_err(state_error)?;
        for victim in candidates.into_iter().take(evict) {
            if self
                .physical
                .active_binding(EXECUTION_SLOT)
                .is_some_and(|(_, id)| id == victim)
            {
                self.physical
                    .release_binding(EXECUTION_SLOT)
                    .map_err(state_error)?;
            }
            self.logical.release_mapping(victim).map_err(state_error)?;
            let removed = self
                .resident
                .remove(&victim)
                .expect("selected resident mapping");
            release_representations(&mut self.physical, &removed.representations);
        }
        self.executor.decode(tokens).map_err(state_error)
    }

    fn eviction_candidates(&self) -> Vec<EvaluatedPrefixId> {
        let active = self.executor.mapping_metrics().active_identity;
        idle_eviction_order(
            &self.logical,
            self.resident.iter().filter_map(|(&id, mapping)| {
                let handle = mapping.native.as_ref()?;
                if handle.identity() == active || !handle.is_unique() {
                    return None;
                }
                let recency = self
                    .physical
                    .representation(*mapping.representations.first()?)?
                    .last_used;
                Some((id, recency))
            }),
        )
    }
}

fn idle_eviction_order(
    logical: &ContextStore,
    candidates: impl IntoIterator<Item = (EvaluatedPrefixId, u64)>,
) -> Vec<EvaluatedPrefixId> {
    let mut pending = HashMap::new();
    let mut leaves = BinaryHeap::new();
    for (id, recency) in candidates {
        if let Some(refs) = logical.references(id)
            && refs.catalog == 1
            && refs.contexts == 0
        {
            let parent = logical.mapping(id).and_then(|mapping| mapping.parent);
            pending.insert(id, (recency, refs.dependents, parent));
            if refs.dependents == 0 {
                leaves.push(Reverse((recency, id)));
            }
        }
    }

    let mut order = Vec::new();
    while let Some(Reverse((_, id))) = leaves.pop() {
        order.push(id);
        if let Some(parent) = pending[&id].2
            && let Some((recency, dependents, _)) = pending.get_mut(&parent)
        {
            *dependents -= 1;
            if *dependents == 0 {
                leaves.push(Reverse((*recency, parent)));
            }
        }
    }
    order
}

pub struct MappedEngine {
    profile: ExecutionProfile,
    model_path: Arc<str>,
    context_capacity: usize,
    cache_residency: Arc<CacheResidency>,
    telemetry: Arc<SlotTelemetry>,
    state: Arc<Mutex<MappedState>>,
}

impl MappedEngine {
    pub fn open(
        model_path: impl AsRef<Path>,
        n_ctx: u32,
        gpu_layers: i32,
        device_bytes: usize,
        host_bytes: usize,
    ) -> Result<Arc<Self>, Error> {
        Self::open_at_epoch(
            model_path,
            n_ctx,
            gpu_layers,
            device_bytes,
            host_bytes,
            ModelEpoch(1),
        )
    }

    pub fn open_at_epoch(
        model_path: impl AsRef<Path>,
        n_ctx: u32,
        gpu_layers: i32,
        device_bytes: usize,
        host_bytes: usize,
        model_epoch: ModelEpoch,
    ) -> Result<Arc<Self>, Error> {
        Self::open_at_epoch_with_spill(
            model_path,
            n_ctx,
            gpu_layers,
            device_bytes,
            host_bytes,
            model_epoch,
            None,
            0,
            DEFAULT_PUBLICATION_INTERVAL_TOKENS,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn open_at_epoch_with_spill(
        model_path: impl AsRef<Path>,
        n_ctx: u32,
        gpu_layers: i32,
        device_bytes: usize,
        host_bytes: usize,
        model_epoch: ModelEpoch,
        spill_dir: Option<PathBuf>,
        spill_capacity: usize,
        publication_interval_tokens: usize,
    ) -> Result<Arc<Self>, Error> {
        Self::open_at_epoch_with_spill_on_device(
            model_path,
            n_ctx,
            gpu_layers,
            device_bytes,
            host_bytes,
            model_epoch,
            spill_dir,
            spill_capacity,
            publication_interval_tokens,
            None,
            Arc::new(CacheResidency::default()),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open_at_epoch_with_spill_on_device(
        model_path: impl AsRef<Path>,
        n_ctx: u32,
        gpu_layers: i32,
        device_bytes: usize,
        host_bytes: usize,
        model_epoch: ModelEpoch,
        spill_dir: Option<PathBuf>,
        spill_capacity: usize,
        publication_interval_tokens: usize,
        device_id: Option<&str>,
        cache_residency: Arc<CacheResidency>,
    ) -> Result<Arc<Self>, Error> {
        let (executor, model_path) =
            open_executor(model_path.as_ref(), n_ctx, gpu_layers, device_id, false)?;
        Self::from_executor(
            executor,
            model_path,
            n_ctx,
            device_bytes,
            host_bytes,
            model_epoch,
            spill_dir,
            spill_capacity,
            publication_interval_tokens,
            cache_residency,
            None,
        )
        .map(Arc::new)
    }

    #[allow(clippy::too_many_arguments)]
    fn from_executor(
        mut executor: Executor,
        model_path: Arc<str>,
        n_ctx: u32,
        device_bytes: usize,
        host_bytes: usize,
        model_epoch: ModelEpoch,
        spill_dir: Option<PathBuf>,
        spill_capacity: usize,
        publication_interval_tokens: usize,
        cache_residency: Arc<CacheResidency>,
        spill_owner: Option<Arc<PoolSpillDirectory>>,
    ) -> Result<Self, Error> {
        let pages = executor.resident_page_stats();
        let spill_dir = spill_dir.filter(|_| pages.is_none());
        if let Some(path) = &spill_dir {
            reset_spill_directory(path)?;
        }
        let capabilities = executor.capabilities();
        let mut profile =
            ExecutionProfile::from_capabilities(&capabilities, publication_interval_tokens)?;
        if let Some(stats) = &pages {
            // Prefer full pages so published prefixes leave no unused tail rows.
            profile.publication_interval_tokens = publication_interval_tokens
                .checked_next_multiple_of(stats.page_size as usize)
                .ok_or_else(|| {
                    Error::State("resident page publication interval overflow".into())
                })?;
            profile.resident_pages = true;
        }
        if capabilities.training_context_tokens == 0 {
            return Err(Error::State(
                "executor did not report the model context capacity".into(),
            ));
        }
        let root = executor.active_representation().map_err(state_error)?;
        let mut physical = PhysicalManager::new(Capacity {
            device_bytes,
            host_bytes,
        });
        let page_residency = if pages.is_some() {
            Some(cache_residency.publisher())
        } else {
            physical.set_device_residency_publisher(cache_residency.publisher());
            None
        };
        let telemetry = Arc::new(SlotTelemetry {
            counters: Mutex::new((executor.context_slots(), pages)),
            allocations: Mutex::new(
                executor
                    .accelerator_allocations()
                    .map_err(|_| TelemetryUnavailable::Unavailable),
            ),
            allocations_requested: AtomicBool::new(false),
        });

        Ok(Self {
            profile,
            context_capacity: n_ctx as usize,
            model_path,
            cache_residency,
            telemetry: telemetry.clone(),
            state: Arc::new(Mutex::new(MappedState {
                executor,
                root,
                shared_snapshots: None,
                logical: ContextStore::default(),
                physical,
                resident: HashMap::new(),
                spill_dir,
                _spill_owner: spill_owner,
                spill_capacity,
                spill_bytes: 0,
                model_epoch,
                metrics: MappedMetrics::default(),
                page_residency,
                telemetry,
            })),
        })
    }

    pub fn metrics(&self) -> MappedMetrics {
        self.state.lock().metrics
    }

    pub fn spill_inactive_mappings(&self) -> Result<usize, Error> {
        let mut state = self.state.lock();
        let result = spill_inactive_mappings(&mut state);
        state.publish_telemetry(true);
        result
    }

    pub fn model_path(&self) -> &str {
        &self.model_path
    }

    pub fn operating_point(&self) -> OperatingPoint {
        self.state.lock().executor.operating_point()
    }
}

fn spill_inactive_mappings(state: &mut MappedState) -> Result<usize, Error> {
    let Some(spill_dir) = state.spill_dir.clone() else {
        return Ok(0);
    };
    let active = state.executor.mapping_metrics().active_identity;
    let candidates = state
        .resident
        .iter()
        .filter_map(|(id, resident)| {
            resident
                .native
                .as_ref()
                .filter(|native| native.identity() != active)
                .cloned()
                .map(|native| (*id, native))
        })
        .collect::<Vec<_>>();
    if candidates.is_empty() {
        return Ok(0);
    }
    let _ = state.physical.release_binding(EXECUTION_SLOT);
    let mut spilled = 0;
    for (id, native) in candidates {
        let mapping = state
            .executor
            .export_mapping(&native)
            .map_err(state_error)?;
        if state.spill_bytes.saturating_add(mapping.bytes.len()) > state.spill_capacity {
            continue;
        }
        let name = hex::encode(id.0);
        let path = spill_dir.join(format!("{name}.seq"));
        let temporary = path.with_extension("seq.tmp");
        fs::write(&temporary, &mapping.bytes).map_err(state_error)?;
        fs::rename(&temporary, &path).map_err(state_error)?;
        let representations = state
            .resident
            .get(&id)
            .expect("spill candidate remains resident")
            .representations
            .clone();
        for representation in representations {
            state
                .physical
                .demote_to_storage(representation)
                .map_err(state_error)?;
        }
        let bytes = mapping.bytes.len();
        let resident = state.resident.get_mut(&id).unwrap();
        resident.native = None;
        resident.spill = Some(SpilledMapping {
            path,
            bytes,
            position: mapping.position,
        });
        state.spill_bytes += bytes;
        spilled += 1;
    }
    Ok(spilled)
}

struct MappedSession {
    profile: ExecutionProfile,
    context_capacity: usize,
    state: Arc<Mutex<MappedState>>,
    request: EngineRequest,
    stage: MappedStage,
    tokens: Vec<i32>,
    snapshot_cursor: SnapshotCursor,
    logical_context: Option<LogicalContextId>,
    active_mapping: Option<RepresentationHandle>,
    parent: Option<EvaluatedPrefixId>,
    next: Option<Decode>,
    sampler: Option<Sampler>,
    input_tokens: usize,
    cached: usize,
    evaluated_tokens: usize,
    evaluated: usize,
    generated: usize,
    prefill: PrefillMetrics,
    finished: Option<EngineOutput>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MappedStage {
    Preparation,
    Prefill,
    Decode,
    Publication,
    Finished,
}

impl MappedSession {
    fn prepare(&mut self) -> Result<SessionStep, Error> {
        if !self.request.images.is_empty() {
            return self.prepare_vision();
        }
        self.request.control.check()?;
        // Measure work inside each prompt quantum, not time queued for the executor.
        let mut state = self.state.lock();
        let started = Instant::now();
        state.executor.reset_cancellation();
        let cancellation = state.executor.cancellation_handle();
        let _abort = self.request.control.register_abort(Arc::new(move || {
            cancellation.cancel();
        }));
        let tokenization_started = Instant::now();
        let prompt = state
            .executor
            .tokenize(&self.request.prompt)
            .map_err(state_error)?;
        self.request.control.check()?;
        self.prefill.tokenization_ns = elapsed_ns(tokenization_started);
        let total = self
            .request
            .prior_tokens
            .len()
            .checked_add(prompt.len())
            .and_then(|value| value.checked_add(self.request.max_tokens))
            .ok_or_else(|| Error::State("request token count overflow".into()))?;
        if total > self.context_capacity {
            return Err(Error::State(
                "request exceeds model context capacity".into(),
            ));
        }

        self.tokens = self.request.prior_tokens.clone();
        self.tokens.extend_from_slice(&prompt);
        self.input_tokens = self.tokens.len();
        let transition_cost_bytes = if let Some(cache) = &state.shared_snapshots {
            let started = Instant::now();
            let hit = cache.lookup(&self.tokens)?;
            self.prefill.prefix_lookup_ns = elapsed_ns(started);
            let started = Instant::now();
            let (branch, transferred) = if let Some((snapshot, continuation)) = hit {
                let branch = state
                    .executor
                    .import_mapping(&snapshot)
                    .map_err(state_error)?;
                state
                    .executor
                    .activate_mapping(&branch)
                    .map_err(state_error)?;
                self.cached = snapshot.position;
                if self.cached == self.input_tokens {
                    self.next = Some((*continuation).clone());
                }
                (branch, snapshot.bytes.len() as u64)
            } else {
                let root = state.root.clone();
                (fork_for_request_branch(&mut state.executor, &root)?, 0)
            };
            self.active_mapping = Some(branch);
            self.evaluated = self.cached;
            self.evaluated_tokens = self.input_tokens - self.cached;
            self.prefill.mapping_activation_ns = elapsed_ns(started);
            self.prefill.transfer_bytes = transferred;
            transferred
        } else {
            let sequence = PersistentTokenSequence::default().append(&self.tokens);
            let model_epoch = state.model_epoch;
            let logical_context = state.logical.create(sequence, model_epoch, ADAPTER_EPOCH);
            self.logical_context = Some(logical_context);
            let prefix_lookup_started = Instant::now();
            let prefix = if self.profile.resident_pages {
                state.logical.acquire_longest_valid_prefix(logical_context)
            } else {
                state.logical.longest_valid_prefix(logical_context)
            }
            .map_err(state_error)?;
            self.prefill.prefix_lookup_ns = elapsed_ns(prefix_lookup_started);
            self.cached = prefix.as_ref().map_or(0, |mapping| mapping.represented_end);
            self.evaluated_tokens = self.tokens.len().saturating_sub(self.cached);
            self.evaluated = self.cached;
            self.parent = prefix.as_ref().map(|mapping| mapping.id);
            self.next = prefix
                .as_ref()
                .and_then(|mapping| state.resident.get(&mapping.id))
                .map(|resident| resident.continuation.clone());

            let activation_started = Instant::now();
            let transfer_before = state.physical.metrics().transfer_bytes;
            activate_prefix(&mut state, logical_context, prefix.as_deref())?;
            let source = state
                .executor
                .active_representation()
                .map_err(state_error)?;
            self.active_mapping = Some(fork_for_request_branch(&mut state.executor, &source)?);
            self.prefill.mapping_activation_ns = elapsed_ns(activation_started);
            state
                .physical
                .metrics()
                .transfer_bytes
                .saturating_sub(transfer_before)
        };
        self.prefill.total_tokens = self.input_tokens;
        self.prefill.cached_tokens = self.cached;
        self.prefill.uncached_tokens = self.evaluated_tokens;
        self.prefill.total_ns = elapsed_ns(started);
        self.stage = MappedStage::Prefill;
        Ok(SessionStep::Progress(QuantumObservation {
            kind: QuantumKind::Preparation,
            charged_tokens: 1,
            context_placement: "device".into(),
            executor_slot_occupied: true,
            transition_cost_bytes,
            capacity_reserved_bytes: 0,
        }))
    }

    fn prepare_vision(&mut self) -> Result<SessionStep, Error> {
        self.request.control.check()?;
        if !self.request.prior_tokens.is_empty() {
            return Err(Error::State(
                "image requests cannot use a token-only continuation".into(),
            ));
        }
        if self.request.model.projector.is_none() {
            return Err(Error::State(
                "image requests require a model projector".into(),
            ));
        }
        let mut state = self.state.lock();
        self.request.control.check()?;
        let started = Instant::now();
        // Start from the immutable root, not whichever session last held the executor.
        // Neither this branch nor its generated suffix enters the text prefix store.
        let root = state.root.clone();
        self.active_mapping = Some(fork_for_request_branch(&mut state.executor, &root)?);
        self.prefill.mapping_activation_ns = elapsed_ns(started);
        self.prefill.total_ns = self.prefill.mapping_activation_ns;
        self.stage = MappedStage::Prefill;
        Ok(SessionStep::Progress(QuantumObservation {
            kind: QuantumKind::Preparation,
            charged_tokens: 1,
            context_placement: "device".into(),
            executor_slot_occupied: true,
            transition_cost_bytes: 0,
            capacity_reserved_bytes: 0,
        }))
    }

    fn prefill_vision(&mut self) -> Result<SessionStep, Error> {
        let started = Instant::now();
        let rgb = self
            .request
            .images
            .iter()
            .map(|image| {
                self.request.control.check()?;
                image
                    .rgb8()
                    .map_err(|error| Error::BadRequest(error.to_string()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let images = self
            .request
            .images
            .iter()
            .zip(&rgb)
            .map(|(image, pixels)| RgbImage {
                width: image.width,
                height: image.height,
                pixels,
            })
            .collect::<Vec<_>>();
        let mut state = self.state.lock();
        self.request.control.check()?;
        state.executor.reset_cancellation();
        let cancellation = state.executor.cancellation_handle();
        let _abort = self.request.control.register_abort(Arc::new(move || {
            cancellation.cancel();
        }));
        self.request.control.check()?;
        self.activate_owned(&mut state)?;
        let projector = self
            .request
            .model
            .projector
            .as_ref()
            .expect("validated projector");
        let result = state.executor.prefill_images_with_limit(
            &projector.path,
            &self.request.prompt,
            &images,
            self.request.max_tokens,
            self.context_capacity,
            self.request.projector_use_gpu,
        );
        self.request.control.check()?;
        // Native counts include both the text tokens and the expanded image embeddings.
        let (next, prompt_tokens, _image_tokens) = result.map_err(state_error)?;
        self.next = Some(next);
        self.input_tokens = prompt_tokens;
        self.evaluated_tokens = prompt_tokens;
        self.evaluated = prompt_tokens;
        self.prefill.total_tokens = prompt_tokens;
        self.prefill.uncached_tokens = prompt_tokens;
        state.metrics.decoded_tokens += prompt_tokens as u64;
        let elapsed = elapsed_ns(started);
        self.prefill.uncached_prefill_ns = elapsed;
        self.prefill.total_ns = self.prefill.total_ns.saturating_add(elapsed);
        Ok(SessionStep::Progress(QuantumObservation {
            kind: QuantumKind::Prefill,
            charged_tokens: prompt_tokens.max(1),
            context_placement: "device".into(),
            executor_slot_occupied: true,
            transition_cost_bytes: 0,
            capacity_reserved_bytes: 0,
        }))
    }

    fn prefill(&mut self) -> Result<SessionStep, Error> {
        if !self.request.images.is_empty() && self.next.is_none() {
            return self.prefill_vision();
        }
        if self.evaluated >= self.tokens.len() {
            if self.request.max_tokens > 0 && self.next.is_none() {
                return Err(Error::State(
                    "an exact cached prefix cannot supply uncached logits".into(),
                ));
            }
            // Sampler construction belongs to generation, not prompt processing.
            let mut state = self.state.lock();
            self.request.control.check()?;
            self.sampler = Some(
                state
                    .executor
                    .sampler_with_grammar(self.request.sampling, self.request.grammar.as_deref())
                    .map_err(state_error)?,
            );
            self.stage = MappedStage::Decode;
            return Ok(SessionStep::Progress(QuantumObservation::model_free(
                QuantumKind::Prefill,
                1,
            )));
        }

        let mut state = self.state.lock();
        let started = Instant::now();
        self.request.control.check()?;
        state.executor.reset_cancellation();
        let cancellation = state.executor.cancellation_handle();
        let _abort = self.request.control.register_abort(Arc::new(move || {
            cancellation.cancel();
        }));
        self.request.control.check()?;
        self.activate_owned(&mut state)?;
        let next_block = ((self.evaluated / self.profile.publication_interval_tokens) + 1)
            .saturating_mul(self.profile.publication_interval_tokens);
        let end = self.tokens.len().min(next_block).min(
            self.evaluated
                .saturating_add(self.request.prefill_chunk_tokens),
        );
        let charged = end.saturating_sub(self.evaluated);
        self.next = Some(state.decode(&self.tokens[self.evaluated..end])?);
        self.request.control.check()?;
        state.metrics.decoded_tokens += charged as u64;
        self.evaluated = end;
        if self
            .evaluated
            .is_multiple_of(self.profile.publication_interval_tokens)
        {
            if let Some(published) = publish_block(
                &mut state,
                &self.profile,
                Publication::at(
                    self.logical_context,
                    &self.tokens[..self.evaluated],
                    &mut self.snapshot_cursor,
                ),
                self.parent,
                self.active_mapping
                    .as_ref()
                    .expect("prepared mapping exists"),
                self.next.as_ref().expect("decode result exists"),
            )? {
                self.parent = Some(published);
            }
        }
        let elapsed = elapsed_ns(started);
        self.prefill.uncached_prefill_ns = self.prefill.uncached_prefill_ns.saturating_add(elapsed);
        self.prefill.total_ns = self.prefill.total_ns.saturating_add(elapsed);
        Ok(SessionStep::Progress(QuantumObservation {
            kind: QuantumKind::Prefill,
            charged_tokens: charged.max(1),
            context_placement: "device".into(),
            executor_slot_occupied: true,
            transition_cost_bytes: 0,
            capacity_reserved_bytes: 0,
        }))
    }

    fn decode(&mut self) -> Result<SessionStep, Error> {
        if self.generated >= self.request.max_tokens {
            self.stage = MappedStage::Publication;
            return self.publish().map(SessionStep::Finished);
        }
        let mut state = self.state.lock();
        self.request.control.check()?;
        state.executor.reset_cancellation();
        let cancellation = state.executor.cancellation_handle();
        let _abort = self.request.control.register_abort(Arc::new(move || {
            cancellation.cancel();
        }));
        self.request.control.check()?;
        self.activate_owned(&mut state)?;
        let sampled = self
            .sampler
            .as_mut()
            .expect("decode owns sampler")
            .sample(self.next.as_ref().expect("decode owns next-token logits"))
            .map_err(state_error)?;
        let terminal_or_control = state.executor.token_is_eog(sampled);
        let mut piece = Vec::with_capacity(32);
        if !terminal_or_control {
            state
                .executor
                .render_token(sampled, &mut piece)
                .map_err(state_error)?;
        }
        self.request.control.check()?;
        if self.request.images.is_empty() {
            self.tokens.push(sampled);
        }
        if let Some(context) = self.logical_context {
            state
                .logical
                .append(context, &[sampled])
                .map_err(state_error)?;
        }
        self.generated += 1;
        if terminal_or_control || self.generated == self.request.max_tokens {
            self.stage = MappedStage::Publication;
        } else {
            let result = state.decode(&[sampled]);
            self.request.control.check()?;
            self.next = Some(result?);
            state.metrics.decoded_tokens += 1;
            self.evaluated += 1;
            if self.request.images.is_empty()
                && self
                    .evaluated
                    .is_multiple_of(self.profile.publication_interval_tokens)
            {
                if let Some(published) = publish_block(
                    &mut state,
                    &self.profile,
                    Publication::at(
                        self.logical_context,
                        &self.tokens[..self.evaluated],
                        &mut self.snapshot_cursor,
                    ),
                    self.parent,
                    self.active_mapping
                        .as_ref()
                        .expect("prepared mapping exists"),
                    self.next.as_ref().expect("decode result exists"),
                )? {
                    self.parent = Some(published);
                }
            }
        }
        Ok(SessionStep::Token {
            id: sampled,
            piece,
            terminal_or_control,
            observation: QuantumObservation {
                kind: QuantumKind::Decode,
                charged_tokens: 1,
                context_placement: "device".into(),
                executor_slot_occupied: true,
                transition_cost_bytes: 0,
                capacity_reserved_bytes: 0,
            },
        })
    }

    fn activate_owned(&self, state: &mut MappedState) -> Result<(), Error> {
        state
            .executor
            .activate_mapping(
                self.active_mapping
                    .as_ref()
                    .expect("prepared mapping exists"),
            )
            .map_err(state_error)
    }

    fn publish(&mut self) -> Result<EngineOutput, Error> {
        if let Some(output) = &self.finished {
            return Ok(output.clone());
        }
        self.request.control.check()?;
        self.sampler = None;
        let mut state = self.state.lock();
        release_request_branch(&mut state, &mut self.active_mapping)?;
        if let Some(context) = self.logical_context.take() {
            state.logical.remove_context(context).map_err(state_error)?;
        }
        let native_metrics = state.executor.mapping_metrics();
        state.metrics.requests += 1;
        state.metrics.cached_tokens += self.cached as u64;
        state.metrics.cache_hits += u64::from(self.cached != 0);
        state.metrics.reference_switches = native_metrics.reference_switches;
        state.metrics.fork_bytes_copied = native_metrics.fork_bytes_copied;
        state.metrics.export_bytes_copied = native_metrics.export_bytes_copied;
        state.metrics.import_bytes_copied = native_metrics.import_bytes_copied;
        state.metrics.total_bytes_copied = native_metrics.total_bytes_copied;
        state.metrics.graph_recaptures = native_metrics.graph_recaptures;
        let physical_metrics = state.physical.metrics();
        self.prefill.device_bytes = physical_metrics.device_total;
        if let Some(cache) = &state.shared_snapshots {
            self.prefill.host_bytes = cache.host_bytes();
        } else {
            self.prefill.transfer_bytes = physical_metrics.transfer_bytes;
            self.prefill.host_bytes = physical_metrics.host_used;
        }
        let output = EngineOutput {
            // A token sequence cannot restore the image embeddings in a private mapping.
            successor_tokens: if self.request.images.is_empty() {
                std::mem::take(&mut self.tokens)
            } else {
                Vec::new()
            },
            input_tokens: self.input_tokens,
            cached_tokens: self.cached,
            evaluated_tokens: self.evaluated_tokens,
            prefill: self.prefill,
        };
        self.finished = Some(output.clone());
        self.stage = MappedStage::Finished;
        Ok(output)
    }
}

impl ExecutionSession for MappedSession {
    fn step(&mut self) -> Result<SessionStep, Error> {
        let result = match self.stage {
            MappedStage::Preparation => self.prepare(),
            MappedStage::Prefill => self.prefill(),
            MappedStage::Decode => self.decode(),
            MappedStage::Publication => self.publish().map(SessionStep::Finished),
            MappedStage::Finished => Ok(SessionStep::Finished(
                self.finished.clone().expect("finished output exists"),
            )),
        };
        self.state
            .lock()
            .publish_telemetry(matches!(result, Ok(SessionStep::Finished(_))));
        result
    }

    fn finish(&mut self) -> Result<EngineOutput, Error> {
        let result = self.publish();
        self.state.lock().publish_telemetry(true);
        result
    }
}

impl Drop for MappedSession {
    fn drop(&mut self) {
        self.sampler = None;
        if self.active_mapping.is_some() || self.logical_context.is_some() {
            let mut state = self.state.lock();
            let _ = release_request_branch(&mut state, &mut self.active_mapping);
            if let Some(context) = self.logical_context.take() {
                let _ = state.logical.remove_context(context);
            }
            state.publish_telemetry(true);
        }
    }
}

fn release_request_branch(
    state: &mut MappedState,
    branch: &mut Option<RepresentationHandle>,
) -> Result<(), Error> {
    if let Some(active) = branch.as_ref()
        && active.identity() == state.executor.mapping_metrics().active_identity
    {
        // Another session may have published since this branch last ran. Restore the
        // native representation corresponding to the slot's current physical binding.
        let binding = state.physical.active_binding(EXECUTION_SLOT);
        let bound = binding
            .and_then(|(_, id)| state.resident.get(&id))
            .and_then(|resident| resident.native.as_ref());
        let fallback = bound.unwrap_or(&state.root);
        state
            .executor
            .activate_mapping(fallback)
            .map_err(state_error)?;
        if bound.is_none() && binding.is_some() {
            state
                .physical
                .release_binding(EXECUTION_SLOT)
                .map_err(state_error)?;
        }
    }
    *branch = None;
    Ok(())
}

impl MappedEngine {
    fn start_mapped_session(&self, request: EngineRequest) -> Result<MappedSession, Error> {
        request.control.check()?;
        if request.prefill_chunk_tokens == 0 {
            return Err(Error::State("prefill chunk size must be nonzero".into()));
        }
        if request.model.path.to_str() != Some(self.model_path()) {
            return Err(Error::State(
                "mapped execution admits only a resident process-owned model".into(),
            ));
        }
        let profile = self.profile;
        Ok(MappedSession {
            profile,
            context_capacity: self.context_capacity,
            state: self.state.clone(),
            request,
            stage: MappedStage::Preparation,
            tokens: Vec::new(),
            snapshot_cursor: SnapshotCursor::default(),
            logical_context: None,
            active_mapping: None,
            parent: None,
            next: None,
            sampler: None,
            input_tokens: 0,
            cached: 0,
            evaluated_tokens: 0,
            evaluated: 0,
            generated: 0,
            prefill: PrefillMetrics::default(),
            finished: None,
        })
    }

    fn kv_slot(&self) -> KvSlotStatus {
        if !self.profile.resident_pages {
            return KvSlotStatus::Snapshot;
        }
        KvSlotStatus::resident(
            self.telemetry
                .counters
                .lock()
                .1
                .ok_or(TelemetryUnavailable::Unavailable),
        )
    }
}

impl InferenceEngine for MappedEngine {
    fn start_session(&self, request: EngineRequest) -> Result<Box<dyn ExecutionSession>, Error> {
        Ok(Box::new(self.start_mapped_session(request)?))
    }

    fn demote_inactive(&self) -> Result<usize, Error> {
        self.spill_inactive_mappings()
    }

    fn accelerator_allocations(
        &self,
    ) -> Result<Vec<cusco_executor::AcceleratorAllocation>, TelemetryUnavailable> {
        self.telemetry
            .allocations_requested
            .store(true, Ordering::Relaxed);
        self.telemetry.allocations.lock().clone()
    }

    fn device_residency(&self) -> Result<DeviceResidency, TelemetryUnavailable> {
        Ok(self.cache_residency.snapshot())
    }

    fn context_slots(&self) -> Result<Option<ContextSlotOccupancy>, TelemetryUnavailable> {
        Ok(self
            .telemetry
            .counters
            .lock()
            .0
            .map(|slots| ContextSlotOccupancy {
                used: u64::from(slots.used),
                total: u64::from(slots.total),
            }))
    }

    fn kv_slots(&self) -> Vec<KvSlotStatus> {
        vec![self.kv_slot()]
    }
}

fn open_executor(
    path: &Path,
    n_ctx: u32,
    gpu_layers: i32,
    device_id: Option<&str>,
    require_images: bool,
) -> Result<(Executor, Arc<str>), Error> {
    let path = path
        .to_str()
        .ok_or_else(|| Error::State("model path is not UTF-8".into()))?;
    let requirements = if require_images {
        cusco_executor::SlotRequirements::Snapshots
    } else {
        cusco_executor::SlotRequirements::Text
    };
    let executor =
        Executor::open_with_requirements(path, n_ctx, gpu_layers, device_id, requirements)
            .map_err(|error| match device_id {
                Some(id) => Error::State(format!("executor on GPU {id}: {error}")),
                None => state_error(error),
            })?;
    Ok((executor, Arc::from(path)))
}

struct PoolSpillDirectory(PathBuf);

impl Drop for PoolSpillDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn add_slot_costs(
    primary: OperatingPoint,
    extra: OperatingPoint,
    count: u32,
) -> Option<OperatingPoint> {
    let count = u64::from(count);
    Some(OperatingPoint {
        context_bytes: primary
            .context_bytes
            .checked_add(extra.context_bytes.checked_mul(count)?)?,
        host_bytes: primary
            .host_bytes
            .checked_add(extra.host_bytes.checked_mul(count)?)?,
        device_bytes: primary
            .device_bytes
            .checked_add(extra.device_bytes.checked_mul(count)?)?,
        competent: primary.competent && (count == 0 || extra.competent),
        ..primary
    })
}

fn execution_buffer_summary(executor: &Executor) -> String {
    let cusco_executor::ExecutionBuffers { gpu, non_gpu } = executor.execution_buffers();
    format!(
        "GPU model/KV/compute = {}/{}/{} bytes; non-GPU model/KV/compute = {}/{}/{} bytes",
        gpu.model, gpu.context, gpu.compute, non_gpu.model, non_gpu.context, non_gpu.compute,
    )
}

fn require_gpu_residency(
    executor: &Executor,
    point: OperatingPoint,
    slot: u32,
    config: crate::ResidencyConfig,
) -> Result<(), Error> {
    if point.competent {
        return Ok(());
    }
    Err(Error::State(format!(
        "execution slot {slot} cannot verify the competent tier: {}; \
         available device/host = {}/{} bytes for {} slots. \
         Requires a full transformer-block offload budget (configured {}, model {}), \
         GPU model and compute buffers, and GPU KV with no host KV",
        execution_buffer_summary(executor),
        config.device_bytes,
        config.host_bytes,
        config.slots,
        point.gpu_layers,
        point.model_layers,
    )))
}

/// Independent mapped contexts over the primary executor's shared weights.
pub(crate) struct MappedPool {
    slots: Vec<MappedEngine>,
}

impl MappedPool {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open(
        model: &crate::ModelRecord,
        config: crate::ResidencyConfig,
        model_bytes: u64,
        spill_dir: &Path,
        device_id: Option<&str>,
        cache_residency: Arc<CacheResidency>,
        admit: &mut dyn FnMut(OperatingPoint) -> Result<(), Error>,
    ) -> Result<(Arc<Self>, OperatingPoint), Error> {
        let slots = u64::from(config.slots);
        // These shares bound each slot's checkpoint manager, not its native
        // context. Every executor is opened with the full configured window.
        let device = usize::try_from(config.device_bytes / slots).map_err(state_error)?;
        let host = usize::try_from(config.host_bytes / slots).map_err(state_error)?;
        let spill = usize::try_from(
            config
                .context_reserve_bytes
                .min(config.storage_bytes / slots),
        )
        .map_err(state_error)?;
        let (primary, model_path) = open_executor(
            &model.path,
            config.n_ctx,
            config.gpu_layers,
            device_id,
            model.projector.is_some(),
        )?;
        let mut point = primary.operating_point();
        point.model_bytes = model_bytes;
        let fits = |point: OperatingPoint| {
            point
                .device_bytes
                .checked_add(point.device_bytes / 20)
                .is_some_and(|device| device <= config.device_bytes)
                && point.host_bytes <= config.host_bytes
        };
        let overflow = || Error::State("mapped pool allocation totals overflow".into());
        let extra = if config.slots > 1 {
            primary.slot_operating_point()
        } else {
            point
        };
        let preflight =
            |point,
             observed: &Executor,
             remaining,
             admit: &mut dyn FnMut(OperatingPoint) -> Result<(), Error>| {
                let projected = add_slot_costs(point, extra, remaining).ok_or_else(overflow)?;
                let admission = admit(projected);
                if !fits(projected) {
                    let shortage = format!(
                        "mapped pool with {} execution slots exceeds residency capacity: \
                     device {} required (including headroom), {} available; \
                     host {} required, {} available",
                        config.slots,
                        projected
                            .device_bytes
                            .saturating_add(projected.device_bytes / 20),
                        config.device_bytes,
                        projected.host_bytes,
                        config.host_bytes,
                    );
                    eprintln!(
                        "Cusco residency: `{}` on {}: {shortage}; \
                     observed slot {} (shared weights and one slot's KV/compute): {}",
                        model.id,
                        device_id.unwrap_or("automatic placement"),
                        config.slots - remaining - 1,
                        execution_buffer_summary(observed),
                    );
                    admission?;
                    return Err(Error::State(shortage));
                }
                admission
            };
        if config.require_competent {
            require_gpu_residency(&primary, point, 0, config)?;
        }
        preflight(point, &primary, config.slots - 1, admit)?;
        let directory = spill_dir.join(uuid::Uuid::new_v4().to_string());
        fs::create_dir(&directory).map_err(state_error)?;
        let directory = Arc::new(PoolSpillDirectory(directory));
        let shared = config.slots > 1 && primary.resident_page_stats().is_none();
        let build = |executor, index: u32| {
            MappedEngine::from_executor(
                executor,
                Arc::clone(&model_path),
                config.n_ctx,
                device,
                host,
                ModelEpoch(model.epoch),
                (!shared).then(|| directory.0.join(index.to_string())),
                spill,
                config.publication_interval_tokens,
                Arc::clone(&cache_residency),
                Some(Arc::clone(&directory)),
            )
        };
        let mut slots = Vec::new();
        slots
            .try_reserve_exact(config.slots as usize)
            .map_err(state_error)?;
        slots.push(build(primary, 0)?);
        for index in 1..config.slots {
            let executor = slots[0]
                .state
                .lock()
                .executor
                .new_slot()
                .map_err(state_error)?;
            let measured = executor.operating_point();
            let accounted = OperatingPoint {
                context_bytes: measured.context_bytes.max(extra.context_bytes),
                host_bytes: measured.host_bytes.max(extra.host_bytes),
                device_bytes: measured.device_bytes.max(extra.device_bytes),
                ..measured
            };
            point = add_slot_costs(point, accounted, 1).ok_or_else(overflow)?;
            if config.require_competent {
                require_gpu_residency(&executor, measured, index, config)?;
            }
            // Reprice with this live slot's allocation before allocating any
            // others, including when this was the last slot.
            preflight(point, &executor, config.slots - index - 1, admit)?;
            slots.push(build(executor, index)?);
        }
        if shared {
            let host = usize::try_from(config.host_bytes.saturating_sub(point.host_bytes))
                .map_err(state_error)?;
            let snapshots = Arc::new(SharedSnapshots::new(
                host,
                spill.saturating_mul(slots.len()),
                Some(directory.0.clone()),
            ));
            for slot in &slots {
                slot.state.lock().shared_snapshots = Some(Arc::clone(&snapshots));
            }
        }
        Ok((Arc::new(Self { slots }), point))
    }
}

impl InferenceEngine for MappedPool {
    fn start_session(&self, request: EngineRequest) -> Result<Box<dyn ExecutionSession>, Error> {
        self.start_session_on_slot(request, 0)
    }

    fn start_session_on_slot(
        &self,
        request: EngineRequest,
        slot: usize,
    ) -> Result<Box<dyn ExecutionSession>, Error> {
        self.slots
            .get(slot)
            .ok_or_else(|| Error::State(format!("execution slot {slot} is unavailable")))?
            .start_session(request)
    }

    fn demote_inactive(&self) -> Result<usize, Error> {
        let shared = self.slots[0].state.lock().shared_snapshots.clone();
        if let Some(cache) = shared {
            return cache.demote_inactive();
        }
        self.slots.iter().try_fold(0usize, |total, slot| {
            Ok(total.saturating_add(slot.demote_inactive()?))
        })
    }

    fn accelerator_allocations(
        &self,
    ) -> Result<Vec<cusco_executor::AcceleratorAllocation>, TelemetryUnavailable> {
        let mut allocations = Vec::new();
        for slot in &self.slots {
            allocations.extend(slot.accelerator_allocations()?);
        }
        Ok(allocations)
    }

    fn context_slots(&self) -> Result<Option<ContextSlotOccupancy>, TelemetryUnavailable> {
        let mut total = ContextSlotOccupancy::default();
        for slot in &self.slots {
            let Some(occupancy) = slot.context_slots()? else {
                return Ok(None);
            };
            total.used = total.used.saturating_add(occupancy.used);
            total.total = total.total.saturating_add(occupancy.total);
        }
        Ok(Some(total))
    }

    fn kv_slots(&self) -> Vec<KvSlotStatus> {
        self.slots.iter().map(|slot| slot.kv_slot()).collect()
    }
}

fn activate_prefix(
    state: &mut MappedState,
    context: LogicalContextId,
    prefix: Option<&cusco_context_store::EvaluatedPrefix>,
) -> Result<(), Error> {
    let Some(prefix) = prefix else {
        state
            .executor
            .activate_mapping(&state.root)
            .map_err(state_error)?;
        return Ok(());
    };
    let resident = state
        .resident
        .get(&prefix.id)
        .cloned()
        .ok_or_else(|| Error::State("logical mapping has no resident native mapping".into()))?;
    let restored = resident.native.is_none();
    let native = if let Some(native) = resident.native.clone() {
        native
    } else {
        let spilled = resident
            .spill
            .as_ref()
            .ok_or_else(|| Error::State("mapping has neither native nor spilled state".into()))?;
        let bytes = fs::read(&spilled.path).map_err(state_error)?;
        if bytes.len() != spilled.bytes {
            return Err(Error::State("spilled mapping size changed".into()));
        }
        state
            .executor
            .import_mapping(&MappingState {
                bytes,
                position: spilled.position,
            })
            .map_err(state_error)?
    };
    let revision = state
        .logical
        .context(context)
        .ok_or_else(|| Error::State("logical context disappeared".into()))?
        .revision;
    let previous = state
        .executor
        .active_representation()
        .map_err(state_error)?;
    let (prepared, _, transfers) = state
        .physical
        .prepare_transition(
            EXECUTION_SLOT,
            revision,
            prefix.id,
            prefix.represented_end,
            prefix.required_components,
            &resident.representations,
            false,
        )
        .map_err(state_error)?;
    for transfer in transfers {
        if let Err(error) = state.physical.complete_transfer(transfer, true) {
            let _ = state.physical.abort_transition(prepared);
            return Err(state_error(error));
        }
    }
    if let Err(error) = state.executor.activate_mapping(&native) {
        let _ = state.physical.abort_transition(prepared);
        return Err(state_error(error));
    }
    match state.physical.commit_mapped_transition(
        prepared,
        revision,
        u32::try_from(native.identity())
            .map_err(|_| Error::State("native representation identity exhausted".into()))?,
    ) {
        Ok(_) => {
            if restored {
                let spilled = state
                    .resident
                    .get_mut(&prefix.id)
                    .expect("restored mapping remains resident")
                    .spill
                    .take()
                    .expect("restored mapping has spill metadata");
                let _ = fs::remove_file(spilled.path);
                state.spill_bytes = state.spill_bytes.saturating_sub(spilled.bytes);
                state.resident.get_mut(&prefix.id).unwrap().native = Some(native);
            }
            Ok(())
        }
        Err(error) => {
            let _ = state.executor.activate_mapping(&previous);
            Err(state_error(error))
        }
    }
}

fn fork_for_request_branch(
    executor: &mut Executor,
    source: &RepresentationHandle,
) -> Result<RepresentationHandle, Error> {
    let prepared = executor.prepare_mapping_fork(source).map_err(state_error)?;
    let mapping = executor.commit_mapping(prepared).map_err(state_error)?;
    executor.activate_mapping(&mapping).map_err(state_error)?;
    Ok(mapping)
}

fn snapshot_active_mapping(
    executor: &mut Executor,
    active: &RepresentationHandle,
) -> Result<RepresentationHandle, Error> {
    let prepared = executor.prepare_mapping_fork(active).map_err(state_error)?;
    executor.commit_mapping(prepared).map_err(state_error)
}

enum Publication {
    Local(LogicalContextId, usize),
    Shared(shared_snapshots::Key),
}

impl Publication {
    fn at(context: Option<LogicalContextId>, tokens: &[i32], cursor: &mut SnapshotCursor) -> Self {
        match context {
            Some(context) => Self::Local(context, tokens.len()),
            None => Self::Shared(cursor.key(tokens)),
        }
    }
}

fn publish_block(
    state: &mut MappedState,
    profile: &ExecutionProfile,
    publication: Publication,
    parent: Option<EvaluatedPrefixId>,
    active: &RepresentationHandle,
    continuation: &Decode,
) -> Result<Option<EvaluatedPrefixId>, Error> {
    let required = profile.required_mask();
    let serialized_bytes = state
        .executor
        .describe_representation(active)
        .map_err(state_error)?
        .serialized_bytes;
    let (context, represented_end) = match publication {
        Publication::Local(context, len) => (context, len),
        Publication::Shared(key) => {
            let cache = state
                .shared_snapshots
                .as_ref()
                .expect("pool owns shared snapshots");
            if cache.publish(key, serialized_bytes, continuation, || {
                state.executor.export_mapping(active).map_err(state_error)
            })? {
                state.metrics.published_blocks += 1;
            }
            return Ok(None);
        }
    };
    let component_count = profile.components().count();
    let bytes_per_component = serialized_bytes
        .checked_add(component_count.saturating_sub(1))
        .and_then(|bytes| bytes.checked_div(component_count))
        .ok_or_else(|| Error::State("representation size overflow".into()))?;
    let required_bytes = bytes_per_component
        .checked_mul(component_count)
        .ok_or_else(|| Error::State("representation size overflow".into()))?;
    let capacity = state.physical.metrics();
    let unavailable = capacity
        .device_active
        .saturating_add(capacity.device_growth_reserved)
        .saturating_add(capacity.device_transition_reserved)
        .saturating_add(capacity.device_detached_transfer_reserved);
    if required_bytes > capacity.device_total.saturating_sub(unavailable) {
        return Ok(None);
    }
    let rollback = parent
        .and_then(|id| state.resident.get(&id))
        .and_then(|resident| resident.native.clone())
        .unwrap_or(
            state
                .executor
                .active_representation()
                .map_err(state_error)?,
        );
    let host_capacity = state.physical.metrics();
    if required_bytes
        > host_capacity
            .host_total
            .saturating_sub(host_capacity.host_used)
    {
        spill_inactive_mappings(state)?;
    }
    let host_capacity = state.physical.metrics();
    if required_bytes
        > host_capacity
            .host_total
            .saturating_sub(host_capacity.host_used)
    {
        return Ok(None);
    }
    let prepared_publication = state
        .logical
        .prepare_publication(
            context,
            represented_end,
            parent,
            required,
            required,
            [0; 32],
        )
        .map_err(state_error)?;
    state
        .logical
        .validate_publication(&prepared_publication)
        .map_err(state_error)?;
    let mapping_id = prepared_publication.mapping_id();
    let existing = state.resident.get(&mapping_id).cloned();
    // Snapshot forks copy the entire sequence; only fork after admission and
    // when there isn't already a usable native checkpoint for this prefix.
    let published_native = match existing
        .as_ref()
        .and_then(|resident| resident.native.clone())
    {
        Some(native) => native,
        None => snapshot_active_mapping(&mut state.executor, active)?,
    };
    let mut registered = Vec::new();
    let representations = if let Some(resident) = &existing {
        resident.representations.clone()
    } else {
        registered.reserve(component_count);
        for component in profile.components() {
            match state.physical.register(
                mapping_id,
                component,
                represented_end,
                bytes_per_component,
                // Handles into the preallocated page pool own no serialized bytes.
                if profile.resident_pages {
                    Tier::Device
                } else {
                    Tier::Host
                },
                represented_end as u64,
            ) {
                Ok(id) => registered.push(id),
                Err(error) => {
                    release_representations(&mut state.physical, &registered);
                    let _ = state.executor.activate_mapping(&rollback);
                    return Err(state_error(error));
                }
            }
        }
        registered.clone()
    };
    let revision = state
        .logical
        .context(context)
        .ok_or_else(|| Error::State("logical context disappeared".into()))?
        .revision;
    let expected_revision = revision
        .checked_add(1)
        .ok_or_else(|| Error::State("logical context revision exhausted".into()))?;
    let (transition, _, transfers) = match state.physical.prepare_transition(
        EXECUTION_SLOT,
        expected_revision,
        mapping_id,
        represented_end,
        required,
        &representations,
        false,
    ) {
        Ok(prepared) => prepared,
        Err(error) => {
            release_representations(&mut state.physical, &registered);
            let _ = state.executor.activate_mapping(&rollback);
            return Err(state_error(error));
        }
    };
    for transfer in transfers {
        if let Err(error) = state.physical.complete_transfer(transfer, true) {
            let _ = state.physical.abort_transition(transition);
            release_representations(&mut state.physical, &registered);
            let _ = state.executor.activate_mapping(&rollback);
            return Err(state_error(error));
        }
    }
    if let Err(error) = state.physical.commit_mapped_transition(
        transition,
        expected_revision,
        u32::try_from(published_native.identity())
            .map_err(|_| Error::State("native representation identity exhausted".into()))?,
    ) {
        release_representations(&mut state.physical, &registered);
        let _ = state.executor.activate_mapping(&rollback);
        return Err(state_error(error));
    }
    let mapping = state
        .logical
        .commit_publication(prepared_publication)
        .expect("validated publication cannot conflict while mapped state is exclusively locked");
    if existing.is_none() {
        state.resident.insert(
            mapping.id,
            ResidentMapping {
                native: Some(published_native),
                spill: None,
                representations,
                continuation: continuation.clone(),
            },
        );
        state.metrics.published_blocks += 1;
    }
    Ok(Some(mapping.id))
}

fn release_representations(
    physical: &mut PhysicalManager,
    representations: &[PhysicalRepresentationId],
) {
    for representation in representations {
        let _ = physical.release_logical_reference(*representation);
    }
}

fn elapsed_ns(started: Instant) -> u64 {
    started.elapsed().as_nanos().min(u64::MAX as u128) as u64
}

fn reset_spill_directory(path: &Path) -> Result<(), Error> {
    fs::create_dir_all(path).map_err(state_error)?;
    for entry in fs::read_dir(path).map_err(state_error)? {
        let entry = entry.map_err(state_error)?;
        if !entry.file_type().map_err(state_error)?.is_file() {
            continue;
        }
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name.ends_with(".seq") || name.ends_with(".seq.tmp") {
            fs::remove_file(entry.path()).map_err(state_error)?;
        }
    }
    Ok(())
}

fn state_error(error: impl std::fmt::Display) -> Error {
    Error::State(error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FrontierControl, ModelRecord, RequestControl, SchedulingMetadata};
    use std::{path::PathBuf, sync::Arc};

    #[test]
    fn idle_eviction_respects_live_prefix_pins_and_leaf_recency() {
        let mut logical = ContextStore::default();
        let sequence = PersistentTokenSequence::default().append(&[1, 2, 3]);
        let producer = logical.create(sequence.clone(), ModelEpoch(1), ADAPTER_EPOCH);
        let mask = ComponentMask::GLOBAL_KV;
        let mut publish = |end, parent| {
            let prepared = logical
                .prepare_publication(producer, end, parent, mask, mask, [0; 32])
                .unwrap();
            logical.commit_publication(prepared).unwrap().id
        };
        let root = publish(1, None);
        let child = publish(2, Some(root));
        let leaf = publish(3, Some(child));
        logical.remove_context(producer).unwrap();

        let other_context = logical.create(
            PersistentTokenSequence::default().append(&[4]),
            ModelEpoch(1),
            ADAPTER_EPOCH,
        );
        let prepared = logical
            .prepare_publication(other_context, 1, None, mask, mask, [0; 32])
            .unwrap();
        let other = logical.commit_publication(prepared).unwrap().id;
        logical.remove_context(other_context).unwrap();

        let consumer = logical.create(sequence, ModelEpoch(1), ADAPTER_EPOCH);
        assert_eq!(
            logical
                .acquire_longest_valid_prefix(consumer)
                .unwrap()
                .unwrap()
                .id,
            leaf
        );
        let candidates = [(root, 0), (child, 1), (leaf, 3), (other, 2)];
        assert_eq!(idle_eviction_order(&logical, candidates), [other]);
        assert_eq!(logical.references(leaf).unwrap().contexts, 1);

        logical.remove_context(consumer).unwrap();
        // A dependent that cannot be evicted keeps its ancestors out of the plan.
        assert_eq!(
            idle_eviction_order(&logical, [candidates[0], candidates[1], candidates[3]]),
            [other]
        );
        assert_eq!(
            idle_eviction_order(&logical, candidates),
            [other, leaf, child, root]
        );
        for (id, _) in candidates {
            assert_eq!(logical.references(id).unwrap().catalog, 1);
        }
        assert_eq!(logical.references(child).unwrap().dependents, 1);
    }

    fn model() -> ModelRecord {
        ModelRecord {
            id: "gemma".into(),
            revision: "test".into(),
            path: PathBuf::from("mock://deterministic"),
            sha256: "mock".into(),
            aliases: vec![],
            family: "gemma4".into(),
            size_bytes: 1,
            block_count: 1,
            epoch: 1,
            projector: None,
        }
    }

    #[test]
    fn pool_costs_charge_weights_once_and_context_buffers_for_each_slot() {
        let extra = OperatingPoint {
            model_bytes: 0,
            context_bytes: 8,
            device_bytes: 10,
            host_bytes: 6,
            gpu_layers: 1,
            model_layers: 1,
            competent: true,
        };
        let primary = OperatingPoint {
            model_bytes: 100,
            device_bytes: 110,
            host_bytes: 106,
            ..extra
        };
        let three = add_slot_costs(primary, extra, 2).unwrap();
        assert_eq!(three.model_bytes, 100);
        assert_eq!(three.context_bytes, 24);
        assert_eq!(three.device_bytes, 130);
        assert_eq!(three.host_bytes, 118);
        assert!(three.competent);
        let non_gpu_slot = OperatingPoint {
            competent: false,
            ..extra
        };
        assert!(!add_slot_costs(primary, non_gpu_slot, 1).unwrap().competent);
        assert!(add_slot_costs(primary, non_gpu_slot, 0).unwrap().competent);
        assert!(
            add_slot_costs(
                primary,
                OperatingPoint {
                    host_bytes: u64::MAX,
                    ..extra
                },
                1
            )
            .is_none()
        );
    }

    const SNAPSHOT_POOL_CONFIG: crate::ResidencyConfig = crate::ResidencyConfig {
        device_bytes: 1 << 24,
        host_bytes: 1 << 24,
        storage_bytes: 1 << 24,
        context_reserve_bytes: 1 << 16,
        n_ctx: 128,
        slots: 2,
        publication_interval_tokens: 16,
        gpu_layers: 0,
        require_competent: false,
    };

    #[test]
    fn competent_pool_rejects_missing_gpu_allocation_evidence() {
        let model = model();
        let spill = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        let error = MappedPool::open(
            &model,
            crate::ResidencyConfig {
                gpu_layers: 1,
                require_competent: true,
                ..SNAPSHOT_POOL_CONFIG
            },
            model.size_bytes,
            &spill,
            None,
            Arc::new(CacheResidency::default()),
            &mut |_| Ok(()),
        )
        .err()
        .expect("the deterministic executor does not allocate GPU buffers")
        .to_string();
        assert!(error.contains("execution slot 0 cannot verify the competent tier"));
        assert!(error.contains("GPU model/KV/compute = 0/0/0 bytes"));
        assert!(!spill.exists());
    }

    fn run_mapped_session(session: &mut dyn ExecutionSession) -> EngineOutput {
        loop {
            if let SessionStep::Finished(output) = session.step().unwrap() {
                return output;
            }
        }
    }

    #[test]
    fn mapped_pool_uses_independent_full_windows_and_cleans_up_spill_root() {
        let model = model();
        let spill = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        fs::create_dir(&spill).unwrap();
        let config = SNAPSHOT_POOL_CONFIG;
        let mut projections = Vec::new();
        let (pool, point) = MappedPool::open(
            &model,
            config,
            model.size_bytes,
            &spill,
            None,
            Arc::new(CacheResidency::default()),
            &mut |point| {
                projections.push(point);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(point.model_bytes, model.size_bytes);
        assert_eq!(projections.len(), 2);
        assert_eq!(projections[1], point);
        // The deterministic executor does not expose native occupancy.
        assert_eq!(pool.context_slots().unwrap(), None);
        {
            let _busy = pool.slots[0].state.lock();
            assert_eq!(pool.kv_slots(), vec![KvSlotStatus::Snapshot; 2]);
        }
        let pool_dir = fs::read_dir(&spill)
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        assert!(pool_dir.is_dir());

        // Both contexts can evaluate a cold prompt plus one generated token
        // at the full window boundary. Prepare both before either publishes.
        let prompt_tokens = config.n_ctx as usize - 1;
        let request = || test_request(&model, "a".repeat(prompt_tokens), 1, &[]);
        let mut first_session = pool.start_session_on_slot(request(), 0).unwrap();
        let mut second_session = pool.start_session_on_slot(request(), 1).unwrap();
        assert!(matches!(
            first_session.step().unwrap(),
            SessionStep::Progress(_)
        ));
        assert!(matches!(
            second_session.step().unwrap(),
            SessionStep::Progress(_)
        ));
        let outputs = std::thread::scope(|scope| {
            let first = scope.spawn(move || run_mapped_session(&mut *first_session));
            let second = scope.spawn(move || run_mapped_session(&mut *second_session));
            [first.join().unwrap(), second.join().unwrap()]
        });
        assert_eq!(outputs[0].cached_tokens, 0);
        assert_eq!(outputs[1].cached_tokens, 0);
        for (slot, output) in outputs.iter().enumerate() {
            assert_eq!(output.evaluated_tokens, prompt_tokens);
            let mut overflow = pool
                .start_session_on_slot(
                    test_request(&model, "a".repeat(config.n_ctx as usize), 1, &[]),
                    slot,
                )
                .unwrap();
            assert!(matches!(
                overflow.step(),
                Err(Error::State(message)) if message == "request exceeds model context capacity"
            ));
        }
        assert_eq!(outputs[0].successor_tokens, outputs[1].successor_tokens);
        assert!(pool.start_session_on_slot(request(), 2).is_err());
        drop(pool);
        assert!(!pool_dir.exists());
        fs::remove_dir(spill).unwrap();
    }

    #[test]
    fn mapped_residency_stays_consistent_while_busy_and_drops_unloaded_contributions() {
        let totals = Arc::new(CacheResidency::default());
        let open = || {
            MappedEngine::open_at_epoch_with_spill_on_device(
                "mock://deterministic",
                128,
                0,
                100,
                100,
                ModelEpoch(1),
                None,
                0,
                DEFAULT_PUBLICATION_INTERVAL_TOKENS,
                None,
                Arc::clone(&totals),
            )
            .unwrap()
        };
        let engine = open();
        let unloaded = open();
        unloaded.state.lock().physical.reserve_growth(13).unwrap();
        let mut state = engine.state.lock();
        let physical = &mut state.physical;
        let mut prepare = |id, bytes, tier| {
            let mapping = EvaluatedPrefixId([id; 32]);
            let representation = physical
                .register(mapping, Component::GlobalKv, 32, bytes, tier, 10)
                .unwrap();
            physical
                .prepare_transition(
                    LogicalContextId(u64::from(id)),
                    1,
                    mapping,
                    32,
                    ComponentMask::GLOBAL_KV,
                    &[representation],
                    false,
                )
                .unwrap()
                .0
        };
        let bound = prepare(1, 2, Tier::Device);
        let _pending = prepare(2, 3, Tier::Host);
        let detached = prepare(3, 5, Tier::Host);
        physical.commit_transition(bound, 1).unwrap();
        physical.abort_transition(detached).unwrap();
        physical
            .register(
                EvaluatedPrefixId([4; 32]),
                Component::GlobalKv,
                32,
                7,
                Tier::Device,
                10,
            )
            .unwrap();
        physical.reserve_growth(11).unwrap();

        assert!(engine.accelerator_allocations().unwrap().is_empty());
        assert_eq!(engine.context_slots(), Ok(None));
        let expected = DeviceResidency {
            active_bytes: 2,
            protected_bytes: 2,
            warm_bytes: 7,
            growth_reserved_bytes: 24,
            transition_reserved_bytes: 3,
            detached_reserved_bytes: 5,
            context_slots: None,
        };
        assert_eq!(engine.device_residency(), Ok(expected));
        state.physical.unbind(LogicalContextId(1)).unwrap();
        let released = DeviceResidency {
            active_bytes: 0,
            protected_bytes: 0,
            warm_bytes: 9,
            ..expected
        };
        assert_eq!(engine.device_residency(), Ok(released));

        drop(unloaded);
        assert_eq!(
            engine.device_residency(),
            Ok(DeviceResidency {
                growth_reserved_bytes: 11,
                ..released
            }),
        );
        drop(state);
        assert!(engine.accelerator_allocations().unwrap().is_empty());
        assert_eq!(engine.context_slots(), Ok(None));
        drop(engine);
        assert_eq!(totals.snapshot(), DeviceResidency::default());
    }

    fn test_request(
        model: &ModelRecord,
        prompt: impl Into<String>,
        max_tokens: usize,
        prior_tokens: &[i32],
    ) -> EngineRequest {
        EngineRequest {
            model: model.clone(),
            prompt: prompt.into(),
            images: Vec::new(),
            projector_use_gpu: false,
            max_tokens,
            prior_tokens: prior_tokens.to_vec(),
            sampling: Default::default(),
            grammar: None,
            control: Arc::new(RequestControl::new()),
            scheduling: SchedulingMetadata::default(),
            prefill_chunk_tokens: 32,
        }
    }

    #[derive(Debug)]
    struct CollectedOutput {
        pieces: Vec<Vec<u8>>,
        successor_tokens: Vec<i32>,
        cached_tokens: usize,
        evaluated_tokens: usize,
    }

    trait GenerateCollected {
        fn generate_collected(&self, request: EngineRequest) -> Result<CollectedOutput, Error>;
    }
    impl GenerateCollected for MappedEngine {
        fn generate_collected(&self, request: EngineRequest) -> Result<CollectedOutput, Error> {
            let mut pieces = Vec::new();
            let output = self.generate(request, &mut |_, piece, _| {
                pieces.push(piece.to_vec());
                Ok(FrontierControl::Continue)
            })?;
            Ok(CollectedOutput {
                pieces,
                successor_tokens: output.successor_tokens,
                cached_tokens: output.cached_tokens,
                evaluated_tokens: output.evaluated_tokens,
            })
        }
    }

    #[test]
    fn profile_uses_executor_reported_components_and_validates_interval() {
        let capabilities = Executor::open("mock://deterministic", 128, 0)
            .unwrap()
            .capabilities();
        let profile = ExecutionProfile::from_capabilities(&capabilities, 64).unwrap();
        assert_eq!(profile.publication_interval_tokens, 64);
        assert_eq!(
            profile.required_mask(),
            ComponentMask::GLOBAL_KV
                .union(ComponentMask::SWA)
                .union(ComponentMask::RECURRENT)
        );
        assert!(ExecutionProfile::from_capabilities(&capabilities, 0).is_err());
    }

    #[test]
    fn mapped_state_is_reused_without_activation_copying() {
        let engine = MappedEngine::open("mock://deterministic", 4096, 0, 1 << 30, 1 << 30).unwrap();
        let model = model();
        let first = engine
            .generate_collected(test_request(&model, "a".repeat(40), 2, &[]))
            .unwrap();
        let second = engine
            .generate_collected(test_request(&model, "z", 1, &first.successor_tokens))
            .unwrap();
        assert!(!second.pieces.is_empty());
        let metrics = engine.metrics();
        assert_eq!(metrics.requests, 2);
        assert_eq!(metrics.cache_hits, 1);
        assert!(metrics.cached_tokens >= 32);
        assert_eq!(metrics.graph_recaptures, None);
        assert!(metrics.reference_switches >= 2);
    }

    #[test]
    fn rejected_checkpoints_do_not_copy_the_active_sequence() {
        let engine = MappedEngine::open("mock://deterministic", 4096, 0, 1 << 30, 0).unwrap();
        let output = engine
            .generate_collected(test_request(&model(), "a".repeat(128), 2, &[]))
            .unwrap();
        assert_eq!(output.evaluated_tokens, 128);
        assert_eq!(engine.metrics().fork_bytes_copied, 0);
    }

    #[test]
    fn unrelated_requests_start_from_the_root_mapping() {
        let shared = MappedEngine::open("mock://deterministic", 4096, 0, 1 << 30, 1 << 30).unwrap();
        let fresh = MappedEngine::open("mock://deterministic", 4096, 0, 1 << 30, 1 << 30).unwrap();
        let model = model();
        shared
            .generate_collected(test_request(&model, "first unrelated prompt", 2, &[]))
            .unwrap();
        let reused = shared
            .generate_collected(test_request(&model, "second prompt", 2, &[]))
            .unwrap();
        let baseline = fresh
            .generate_collected(test_request(&model, "second prompt", 2, &[]))
            .unwrap();
        assert_eq!(reused.pieces, baseline.pieces);
        assert_eq!(reused.successor_tokens, baseline.successor_tokens);
        assert_eq!(reused.cached_tokens, 0);
    }

    #[test]
    fn repeated_identical_requests_reuse_an_immutable_prefix() {
        let engine = MappedEngine::open("mock://deterministic", 4096, 0, 1 << 30, 1 << 30).unwrap();
        let model = model();
        let prompt = "tool schema and request payload ".repeat(96);
        let cold = engine
            .generate_collected(test_request(&model, &prompt, 8, &[]))
            .unwrap();
        let mut expected_cached = None;
        for _ in 0..3 {
            let reused = engine
                .generate_collected(test_request(&model, &prompt, 8, &[]))
                .unwrap();
            assert_eq!(reused.pieces, cold.pieces);
            assert_eq!(reused.successor_tokens, cold.successor_tokens);
            assert!(reused.cached_tokens > 0);
            assert_eq!(
                *expected_cached.get_or_insert(reused.cached_tokens),
                reused.cached_tokens
            );
        }
    }

    #[test]
    #[ignore = "requires the pinned external Gemma GGUF"]
    fn repeated_real_model_requests_reuse_an_immutable_prefix() {
        let model_path =
            std::env::var("CUSCO_TEST_MODEL").expect("CUSCO_TEST_MODEL must name the Gemma GGUF");
        let engine = MappedEngine::open(&model_path, 8192, 99, 1 << 40, 1 << 40).unwrap();
        let model = ModelRecord {
            path: PathBuf::from(&model_path),
            ..model()
        };
        let prompt = "tool schema and request payload ".repeat(768);
        let cold = engine
            .generate_collected(test_request(&model, &prompt, 8, &[]))
            .unwrap();
        let mut expected_cached = None;
        for _ in 0..3 {
            let reused = engine
                .generate_collected(test_request(&model, &prompt, 8, &[]))
                .unwrap();
            assert_eq!(reused.pieces, cold.pieces);
            assert_eq!(reused.successor_tokens, cold.successor_tokens);
            assert!(reused.cached_tokens > 0);
            assert_eq!(
                *expected_cached.get_or_insert(reused.cached_tokens),
                reused.cached_tokens
            );
        }
    }

    #[test]
    #[ignore = "requires CUDA and the pinned external Gemma GGUF"]
    fn resident_pool_reclaims_idle_prefixes_without_changing_continuations() {
        let path =
            std::env::var("CUSCO_TEST_MODEL").expect("CUSCO_TEST_MODEL must name the Gemma GGUF");
        let engine = MappedEngine::open(&path, 512, 99, 1 << 40, 0).unwrap();
        assert!(engine.profile.resident_pages);
        let model = ModelRecord {
            path: PathBuf::from(path),
            ..model()
        };
        let run = |prior: &[i32]| {
            engine
                .generate_collected(test_request(&model, " continue", 3, prior))
                .unwrap()
        };
        let a = vec![1000; 320];
        let cold = run(&a);
        let warm = run(&a);
        assert!(warm.cached_tokens >= a.len());
        assert_eq!(warm.successor_tokens, cold.successor_tokens);
        let b = run(&vec![2000; 320]);
        assert_eq!(b.cached_tokens, 0);
        let resumed = run(&a);
        assert!(resumed.cached_tokens < warm.cached_tokens);
        assert_eq!(resumed.successor_tokens, cold.successor_tokens);
        assert_eq!(engine.metrics().export_bytes_copied, 0);
        assert_eq!(engine.metrics().import_bytes_copied, 0);
        let stats = engine.state.lock().executor.resident_page_stats().unwrap();
        assert!(stats.peak_pages <= stats.capacity_pages);
        assert_eq!(engine.kv_slots(), vec![KvSlotStatus::resident(Ok(stats))]);
        let mut session = engine
            .start_mapped_session(test_request(&model, " live", 3, &a))
            .unwrap();
        session.step().unwrap();
        session.step().unwrap();
        let busy = engine.state.lock();
        let expected = busy.executor.context_slots().unwrap();
        assert!(expected.used > 0);
        assert_eq!(
            engine.context_slots().unwrap().unwrap().used,
            u64::from(expected.used)
        );
        assert_eq!(
            engine.kv_slots(),
            vec![KvSlotStatus::resident(Ok(busy
                .executor
                .resident_page_stats()
                .unwrap()))]
        );
        assert!(!engine.accelerator_allocations().unwrap().is_empty());
        drop(busy);
        drop(session);
        assert_eq!(
            engine.context_slots().unwrap().unwrap().used,
            u64::from(engine.state.lock().executor.context_slots().unwrap().used)
        );
    }

    #[test]
    fn prefill_time_accumulates_only_prompt_work_before_generation() {
        let engine = MappedEngine::open("mock://deterministic", 4096, 0, 1 << 30, 1 << 30).unwrap();
        let mut session = engine
            .start_mapped_session(test_request(&model(), "e".repeat(40), 3, &[]))
            .unwrap();
        assert!(matches!(session.step().unwrap(), SessionStep::Progress(_)));
        let preparation = session.prefill.total_ns;
        assert!(preparation > 0);
        assert_eq!(session.prefill.uncached_prefill_ns, 0);

        // Drive distinct prompt quanta to exercise accumulation across scheduler turns.
        for _ in 0..2 {
            assert!(matches!(session.step().unwrap(), SessionStep::Progress(_)));
            assert_eq!(
                session.prefill.total_ns,
                preparation.saturating_add(session.prefill.uncached_prefill_ns)
            );
        }
        assert_eq!(session.evaluated, 40);
        assert!(session.prefill.uncached_prefill_ns > 0);
        let prefill = session.prefill.total_ns;
        assert!(matches!(session.step().unwrap(), SessionStep::Progress(_)));
        assert_eq!(session.stage, MappedStage::Decode);
        assert_eq!(session.prefill.total_ns, prefill);

        for _ in 0..3 {
            assert!(matches!(session.step().unwrap(), SessionStep::Token { .. }));
            assert_eq!(session.prefill.total_ns, prefill);
        }
        let SessionStep::Finished(output) = session.step().unwrap() else {
            panic!("expected publication after three decode steps");
        };
        assert_eq!(output.prefill.total_ns, prefill);
    }

    #[test]
    fn retained_idle_mapping_is_not_planned_for_eviction() {
        let engine = MappedEngine::open("mock://deterministic", 4096, 0, 1 << 30, 1 << 30).unwrap();
        for prompt in ["a", "b", "c"] {
            engine
                .generate_collected(test_request(
                    &model(),
                    prompt.repeat(DEFAULT_PUBLICATION_INTERVAL_TOKENS),
                    2,
                    &[],
                ))
                .unwrap();
        }
        let state = engine.state.lock();
        let before = state.eviction_candidates();
        let oldest = before[0];
        let pin = state.resident[&oldest].native.as_ref().unwrap().clone();
        let remaining = state.eviction_candidates();
        assert!(!remaining.contains(&oldest));
        assert!(
            !remaining.is_empty(),
            "independent branches remain evictable"
        );
        drop(pin);
        assert_eq!(state.eviction_candidates(), before);
    }

    #[test]
    fn publication_failure_keeps_the_prior_mapping_reusable() {
        let engine = MappedEngine::open("mock://deterministic", 4096, 0, 1 << 30, 1 << 30).unwrap();
        let control =
            MappedEngine::open("mock://deterministic", 4096, 0, 1 << 30, 1 << 30).unwrap();
        let model = model();
        let prompt = "a".repeat(2 * DEFAULT_PUBLICATION_INTERVAL_TOKENS);
        let baseline = control
            .generate_collected(test_request(&model, &prompt, 2, &[]))
            .unwrap();
        let mut session = engine
            .start_mapped_session(test_request(&model, &prompt, 2, &[]))
            .unwrap();
        assert!(matches!(session.step().unwrap(), SessionStep::Progress(_)));
        assert!(matches!(session.step().unwrap(), SessionStep::Progress(_)));
        assert_eq!(session.evaluated, DEFAULT_PUBLICATION_INTERVAL_TOKENS);
        let context = session.logical_context.unwrap();
        let prior = session.parent.unwrap();

        let (binding, table, identity, revision, host_used, blocker, pending) = {
            let mut state = engine.state.lock();
            let identity = state.resident[&prior].native.as_ref().unwrap().identity();
            let revision = state.logical.context(context).unwrap().revision;
            let physical = &mut state.physical;
            let binding = physical.active_binding(EXECUTION_SLOT);
            assert_eq!(binding.unwrap().1, prior);
            let table = physical.device_block_table(EXECUTION_SLOT).unwrap().id;
            let capacity = physical.metrics();

            // Pin an already-device-resident block with a pending transition.
            // The publication precheck sees room, but promotion cannot evict it.
            let blocker_mapping = EvaluatedPrefixId([0xff; 32]);
            let blocker = physical
                .register(
                    blocker_mapping,
                    Component::GlobalKv,
                    1,
                    capacity.device_total - capacity.device_active,
                    Tier::Device,
                    0,
                )
                .unwrap();
            let (pending, _, _) = physical
                .prepare_transition(
                    LogicalContextId(0),
                    1,
                    blocker_mapping,
                    1,
                    ComponentMask::GLOBAL_KV,
                    &[blocker],
                    false,
                )
                .unwrap();
            (
                binding,
                table,
                identity,
                revision,
                capacity.host_used,
                blocker,
                pending,
            )
        };

        assert!(matches!(
            session.step(),
            Err(Error::State(message))
                if message == cusco_physical_manager::Error::DeviceCapacity.to_string()
        ));
        assert_eq!(session.evaluated, prompt.len());
        assert_eq!(session.parent, Some(prior));
        {
            let mut state = engine.state.lock();
            // Check before dropping the failed session: Drop also reactivates the prior mapping.
            assert_eq!(state.executor.mapping_metrics().active_identity, identity);
            assert_eq!(state.logical.context(context).unwrap().revision, revision);
            assert_eq!(state.physical.active_binding(EXECUTION_SLOT), binding);
            assert_eq!(
                state
                    .physical
                    .device_block_table(EXECUTION_SLOT)
                    .unwrap()
                    .id,
                table
            );
            assert_eq!(state.physical.metrics().host_used, host_used);
            state.physical.abort_transition(pending).unwrap();
            state.physical.release_logical_reference(blocker).unwrap();
        }
        drop(session);

        let retried = engine
            .generate_collected(test_request(&model, &prompt, 2, &[]))
            .unwrap();
        assert_eq!(retried.cached_tokens, DEFAULT_PUBLICATION_INTERVAL_TOKENS);
        assert_eq!(retried.pieces, baseline.pieces);
        assert_eq!(retried.successor_tokens, baseline.successor_tokens);
    }

    #[test]
    fn dropping_unpublished_session_reactivates_root_mapping() {
        let engine = MappedEngine::open("mock://deterministic", 4096, 0, 1 << 30, 1 << 30).unwrap();
        let root_identity = engine.state.lock().root.identity();
        let mut session = engine
            .start_session(test_request(&model(), "cancel before publication", 2, &[]))
            .unwrap();
        assert!(matches!(session.step().unwrap(), SessionStep::Progress(_)));
        drop(session);
        let state = engine.state.lock();
        assert_eq!(
            state.executor.mapping_metrics().active_identity,
            root_identity
        );
    }

    #[test]
    fn dropping_cancelled_vision_branch_preserves_an_interleaved_text_branch() {
        let engine = MappedEngine::open("mock://deterministic", 4096, 0, 1 << 30, 1 << 30).unwrap();
        let mut model = model();
        model.projector = Some(crate::ProjectorRecord {
            identity: "test".into(),
            path: "unused".into(),
            sha256: String::new(),
            size: 0,
            reason: "test".into(),
        });
        let mut request = test_request(&model, "<__cusco_image__>describe", 2, &[]);
        request.images.push(crate::AdmittedImage {
            digest: "test".into(),
            mime_type: "image/png".into(),
            width: 1,
            height: 1,
            pixels: 1,
            has_alpha: false,
            bytes: Arc::from([]),
        });
        let mut vision = engine.start_mapped_session(request).unwrap();
        assert!(matches!(vision.step().unwrap(), SessionStep::Progress(_)));
        assert!(vision.logical_context.is_none());
        assert!(vision.parent.is_none());
        assert!(vision.tokens.is_empty());

        let mut text = engine
            .start_mapped_session(test_request(&model, "interleaved text".repeat(4), 2, &[]))
            .unwrap();
        assert!(matches!(text.step().unwrap(), SessionStep::Progress(_)));
        assert!(matches!(text.step().unwrap(), SessionStep::Progress(_)));
        let published = text.parent.expect("text prefill published a prefix");
        let (binding, published_identity) = {
            let state = engine.state.lock();
            let binding = state.physical.active_binding(EXECUTION_SLOT);
            assert_eq!(binding.unwrap().1, published);
            let native = state.resident[&published].native.as_ref().unwrap();
            (binding, native.identity())
        };
        let text_identity = text.active_mapping.as_ref().unwrap().identity();
        let text_context = text.logical_context.unwrap();
        vision.request.control.cancel();
        assert!(vision.step().is_err());
        drop(vision);
        assert_eq!(
            engine
                .state
                .lock()
                .executor
                .mapping_metrics()
                .active_identity,
            text_identity
        );
        drop(text);
        let state = engine.state.lock();
        assert!(state.logical.context(text_context).is_none());
        assert_eq!(state.physical.active_binding(EXECUTION_SLOT), binding);
        assert_eq!(
            state.executor.mapping_metrics().active_identity,
            published_identity
        );
        assert_eq!(state.executor.mapping_metrics().resident_mappings, 2);
        assert_eq!(state.metrics.published_blocks, 1);
    }

    #[test]
    fn linear_publication_snapshots_do_not_switch_the_active_branch() {
        let engine = MappedEngine::open("mock://deterministic", 4096, 0, 1 << 30, 1 << 30).unwrap();
        engine
            .generate_collected(test_request(&model(), "a".repeat(160), 2, &[]))
            .unwrap();
        let metrics = engine.metrics();
        assert!(metrics.published_blocks >= 5);
        assert_eq!(metrics.reference_switches, 2);
    }

    #[test]
    fn restart_removes_orphaned_runtime_spills() {
        let spill_dir =
            std::env::temp_dir().join(format!("cusco-spill-restart-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&spill_dir).unwrap();
        fs::write(spill_dir.join("stale.seq"), b"checkpoint").unwrap();
        fs::write(spill_dir.join("stale.seq.tmp"), b"temporary").unwrap();
        fs::write(spill_dir.join("operator-note"), b"keep").unwrap();

        let _engine = MappedEngine::open_at_epoch_with_spill(
            "mock://deterministic",
            4096,
            0,
            1 << 30,
            1 << 30,
            ModelEpoch(1),
            Some(spill_dir.clone()),
            1 << 20,
            DEFAULT_PUBLICATION_INTERVAL_TOKENS,
        )
        .unwrap();

        assert!(!spill_dir.join("stale.seq").exists());
        assert!(!spill_dir.join("stale.seq.tmp").exists());
        assert!(spill_dir.join("operator-note").exists());
        fs::remove_dir_all(spill_dir).unwrap();
    }

    #[test]
    fn spilled_mapping_restores_exact_continuation() {
        let spill_dir = std::env::temp_dir().join(format!("cusco-spill-{}", uuid::Uuid::new_v4()));
        let engine = MappedEngine::open_at_epoch_with_spill(
            "mock://deterministic",
            4096,
            0,
            1 << 30,
            1 << 30,
            ModelEpoch(1),
            Some(spill_dir.clone()),
            1 << 20,
            DEFAULT_PUBLICATION_INTERVAL_TOKENS,
        )
        .unwrap();
        let model = model();
        let first = engine
            .generate_collected(test_request(&model, "a".repeat(40), 2, &[]))
            .unwrap();
        engine
            .generate_collected(test_request(&model, "b".repeat(40), 1, &[]))
            .unwrap();
        let control =
            MappedEngine::open("mock://deterministic", 4096, 0, 1 << 30, 1 << 30).unwrap();
        let control_first = control
            .generate_collected(test_request(&model, "a".repeat(40), 2, &[]))
            .unwrap();
        let baseline = control
            .generate_collected(test_request(
                &model,
                "z",
                2,
                &control_first.successor_tokens,
            ))
            .unwrap();
        assert_eq!(engine.spill_inactive_mappings().unwrap(), 1);
        assert_eq!(fs::read_dir(&spill_dir).unwrap().count(), 1);

        let resumed = engine
            .generate_collected(test_request(&model, "z", 2, &first.successor_tokens))
            .unwrap();
        assert_eq!(resumed.cached_tokens, 32);
        assert_eq!(resumed.pieces, baseline.pieces);
        assert_eq!(resumed.successor_tokens, baseline.successor_tokens);
        assert_eq!(fs::read_dir(&spill_dir).unwrap().count(), 0);
        fs::remove_dir_all(spill_dir).unwrap();
    }

    #[test]
    fn capacity_rejection_precedes_decode_and_preserves_metrics() {
        let engine = MappedEngine::open("mock://deterministic", 64, 0, 1 << 20, 1 << 20).unwrap();
        let model = model();
        let error = engine
            .generate_collected(test_request(&model, "x".repeat(65), 1, &[]))
            .unwrap_err();
        assert!(error.to_string().contains("context capacity"));
        assert_eq!(engine.metrics(), MappedMetrics::default());
    }

    #[test]
    fn publication_capacity_exhaustion_degrades_to_uncached_execution() {
        for (device_bytes, host_bytes) in [(250_000, 1 << 20), (1 << 20, 250_000)] {
            let engine =
                MappedEngine::open("mock://deterministic", 4096, 0, device_bytes, host_bytes)
                    .unwrap();
            let model = model();
            let first = engine
                .generate_collected(test_request(&model, "a".repeat(40), 1, &[]))
                .unwrap();
            let continued = engine
                .generate_collected(test_request(
                    &model,
                    "b".repeat(25),
                    1,
                    &first.successor_tokens,
                ))
                .unwrap();
            assert_eq!(continued.pieces.len(), 1);
            assert_eq!(engine.metrics().requests, 2);
        }
    }

    #[test]
    fn exact_cached_prefix_resumes_from_its_saved_logits() {
        let engine = MappedEngine::open("mock://deterministic", 4096, 0, 1 << 30, 1 << 30).unwrap();
        let model = model();
        let primed = engine
            .generate_collected(test_request(&model, "p".repeat(32), 0, &[]))
            .unwrap();
        let resumed = engine
            .generate_collected(test_request(&model, "", 1, &primed.successor_tokens))
            .unwrap();
        assert_eq!(resumed.pieces.len(), 1);
        assert_eq!(resumed.cached_tokens, 32);
        assert_eq!(resumed.evaluated_tokens, 0);
    }

    #[test]
    fn server_context_persists_native_tokens_and_reports_cache_work() {
        use crate::{InferRequest, Server};
        let directory =
            std::env::temp_dir().join(format!("cusco-mapped-server-{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        let engine = MappedEngine::open("mock://deterministic", 4096, 0, 1 << 30, 1 << 30).unwrap();
        let server = Server::open(directory.join("state.json"), engine).unwrap();
        server.register_model(model()).unwrap();
        let first = server
            .infer(
                "first",
                InferRequest {
                    model: "gemma".into(),
                    prompt: "a".repeat(40),
                    max_tokens: 1,
                    context_id: None,
                    compaction: None,
                    deadline_ms: None,
                    scheduling: SchedulingMetadata::default(),
                    stop: vec![],
                    raw_continuation: false,
                    sampling: Default::default(),
                    grammar: None,
                },
            )
            .unwrap()
            .0;
        let durable = server.context(&first.usage.context_id).unwrap();
        assert!(!durable.native_tokens.is_empty());
        let second = server
            .infer(
                "second",
                InferRequest {
                    model: "gemma".into(),
                    prompt: "c".into(),
                    max_tokens: 1,
                    compaction: None,
                    context_id: Some(durable.id),
                    deadline_ms: None,
                    scheduling: SchedulingMetadata::default(),
                    stop: vec![],
                    raw_continuation: false,
                    sampling: Default::default(),
                    grammar: None,
                },
            )
            .unwrap()
            .0;
        assert!(second.usage.cached_tokens >= 32);
        assert!(second.usage.evaluated_tokens < durable.native_tokens.len());
        assert!(second.usage.cached_tokens <= second.usage.input_tokens);
        for usage in [&first.usage, &second.usage] {
            assert_eq!(usage.input_tokens, usage.prefill.total_tokens);
            assert_eq!(usage.prefill.cached_tokens, usage.cached_tokens);
            assert_eq!(usage.prefill.uncached_tokens, usage.evaluated_tokens);
            assert_eq!(
                usage.prefill.total_tokens,
                usage.cached_tokens + usage.evaluated_tokens
            );
            assert!(usage.prefill.total_ns >= usage.prefill.tokenization_ns);
            assert!(usage.prefill.total_ns >= usage.prefill.prefix_lookup_ns);
            assert!(usage.prefill.total_ns >= usage.prefill.mapping_activation_ns);
            assert!(usage.prefill.total_ns >= usage.prefill.uncached_prefill_ns);
        }
        assert!(serde_json::to_value(&second.usage).unwrap()["prefill"]["total_ns"].is_u64());
        std::fs::remove_dir_all(directory).unwrap();
    }

    fn prefill_to_next_logits(session: &mut MappedSession) -> &Decode {
        while session.stage != MappedStage::Decode {
            assert!(matches!(session.step().unwrap(), SessionStep::Progress(_)));
        }
        session.next.as_ref().expect("prefill provides next logits")
    }

    fn assert_same_next_logits(actual: &Decode, expected: &Decode) {
        assert_eq!(actual.token, expected.token);
        assert!(!expected.logits.is_empty());
        assert!(cusco_executor::logits_identical(
            &actual.logits,
            &expected.logits
        ));
    }

    #[test]
    fn snapshot_pool_hands_off_immutable_prefix_to_private_slot_branches() {
        let model = model();
        let spill = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        fs::create_dir(&spill).unwrap();
        let config = SNAPSHOT_POOL_CONFIG;
        let (pool, _) = MappedPool::open(
            &model,
            config,
            model.size_bytes,
            &spill,
            None,
            Arc::new(CacheResidency::default()),
            &mut |_| Ok(()),
        )
        .unwrap();
        let prompt = "a".repeat(config.publication_interval_tokens);
        let request = |max_tokens| test_request(&model, &prompt, max_tokens, &[]);
        let published = || {
            pool.slots
                .iter()
                .map(|slot| slot.metrics().published_blocks)
                .sum::<u64>()
        };

        // Start a second cold evaluation before slot 0 publishes. Its later
        // publication of the same sequence must not retain a duplicate.
        let mut duplicate = pool.start_session_on_slot(request(0), 1).unwrap();
        assert!(matches!(
            duplicate.step().unwrap(),
            SessionStep::Progress(_)
        ));
        let producer = run_mapped_session(&mut *pool.start_session_on_slot(request(0), 0).unwrap());
        assert_eq!(producer.cached_tokens, 0);
        assert_eq!(producer.evaluated_tokens, prompt.len());
        assert_eq!(published(), 1);

        let fresh = MappedEngine::open(&model.path, config.n_ctx, 0, 1 << 24, 0).unwrap();
        let mut cold = fresh.start_mapped_session(request(3)).unwrap();
        let expected = prefill_to_next_logits(&mut cold);
        {
            let mut exact = pool.slots[1].start_mapped_session(request(3)).unwrap();
            assert!(matches!(exact.step().unwrap(), SessionStep::Progress(_)));
            assert_eq!(exact.cached, prompt.len());
            assert_eq!(exact.evaluated_tokens, 0);
            let actual = exact.next.as_ref().expect("exact hit restores logits");
            assert_same_next_logits(actual, expected);
        }
        let baseline = run_mapped_session(&mut cold);
        assert_eq!(baseline.successor_tokens.len(), prompt.len() + 3);

        let duplicate_output = run_mapped_session(&mut *duplicate);
        drop(duplicate);
        assert_eq!(duplicate_output.cached_tokens, 0);
        assert_eq!(duplicate_output.evaluated_tokens, prompt.len());
        assert_eq!(published(), 1);
        assert!(
            pool.slots
                .iter()
                .all(|slot| slot.state.lock().resident.is_empty())
        );

        // Generate on the receiving slot through its public entry point. A
        // sibling exact hit on that same slot must get a separate branch.
        let branch = || {
            let mut state = pool.slots[1].state.lock();
            let mapping = state.executor.active_representation().unwrap();
            assert_ne!(mapping, state.root);
            state.executor.describe_representation(&mapping).unwrap()
        };
        let mut resumed = pool.start_session_on_slot(request(3), 1).unwrap();
        loop {
            match resumed.step().unwrap() {
                SessionStep::Progress(_) => continue,
                SessionStep::Token { .. } => break,
                SessionStep::Finished(_) => panic!("expected a generated token"),
            }
        }
        let first = branch();
        assert_eq!(first.represented_position, prompt.len() + 1);

        let mut sibling = pool.start_session_on_slot(request(1), 1).unwrap();
        assert!(matches!(sibling.step().unwrap(), SessionStep::Progress(_)));
        let sibling_branch = branch();
        assert_ne!(sibling_branch.identity, first.identity);
        assert_eq!(sibling_branch.represented_position, prompt.len());
        let sibling_output = run_mapped_session(&mut *sibling);
        drop(sibling);
        assert_eq!(sibling_output.cached_tokens, prompt.len());
        assert_eq!(sibling_output.evaluated_tokens, 0);
        assert_eq!(
            sibling_output.successor_tokens,
            baseline.successor_tokens[..prompt.len() + 1]
        );

        assert!(matches!(resumed.step().unwrap(), SessionStep::Token { .. }));
        let second = branch();
        assert_eq!(second.identity, first.identity);
        assert_eq!(second.represented_position, prompt.len() + 2);
        let output = run_mapped_session(&mut *resumed);
        drop(resumed);
        assert_eq!(output.cached_tokens, prompt.len());
        assert_eq!(output.evaluated_tokens, 0);
        assert_eq!(output.successor_tokens, baseline.successor_tokens);
        assert_eq!(published(), 1);

        drop(pool);
        fs::remove_dir(spill).unwrap();
    }

    #[test]
    #[ignore = "requires CUDA and CUSCO_TEST_MODEL pointing to the pinned Gemma GGUF"]
    fn real_gemma_snapshot_pool_handoff_matches_fresh_next_logits() {
        let path =
            std::env::var("CUSCO_TEST_MODEL").expect("CUSCO_TEST_MODEL must name the Gemma GGUF");
        let model = ModelRecord {
            size_bytes: fs::metadata(&path).unwrap().len(),
            path: PathBuf::from(path),
            ..model()
        };
        let spill = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        fs::create_dir(&spill).unwrap();
        let config = crate::ResidencyConfig {
            device_bytes: 1 << 40,
            host_bytes: 1 << 40,
            n_ctx: 512,
            gpu_layers: 35, // Full transformer-block budget for Gemma 4 E2B.
            require_competent: true,
            ..SNAPSHOT_POOL_CONFIG
        };
        let (pool, _) = MappedPool::open(
            &model,
            config,
            model.size_bytes,
            &spill,
            None,
            Arc::new(CacheResidency::default()),
            &mut |_| Ok(()),
        )
        .unwrap();
        assert_eq!(
            pool.slots[0]
                .state
                .lock()
                .executor
                .execution_buffers()
                .non_gpu
                .context,
            0,
            "the output layer must not displace a transformer block and its KV onto the CPU"
        );
        assert_eq!(
            pool.kv_slots(),
            vec![KvSlotStatus::Snapshot; 2],
            "run with CUSCO_RESIDENT_KV_BRANCHES=0"
        );

        let boundary = config.publication_interval_tokens;
        let tail = " Continue.";
        let (prefix, extended) = {
            let mut state = pool.slots[0].state.lock();
            let mut prior = state
                .executor
                .tokenize(&"The sun rose over a quiet valley. ".repeat(8))
                .unwrap();
            let tail_tokens = state.executor.tokenize(tail).unwrap();
            let prior_len = boundary.checked_sub(tail_tokens.len()).unwrap();
            assert!(prior.len() > prior_len);
            let following = prior[prior_len];
            prior.truncate(prior_len);
            let mut extended = prior.clone();
            extended.extend(tail_tokens);
            extended.push(following);
            (prior, extended)
        };
        let request = || test_request(&model, tail, 1, &extended);

        {
            // Prepare the cold reference before publishing on slot 0. Both
            // references then decode the same suffix on slot 1, from fresh
            // prefill and from the imported native state, respectively.
            let mut cold = pool.slots[1].start_mapped_session(request()).unwrap();
            assert!(matches!(cold.step().unwrap(), SessionStep::Progress(_)));
            assert_eq!(cold.cached, 0);

            let producer = run_mapped_session(
                &mut *pool
                    .start_session_on_slot(test_request(&model, tail, 0, &prefix), 0)
                    .unwrap(),
            );
            assert_eq!(producer.evaluated_tokens, boundary);
            assert_eq!(pool.slots[0].metrics().published_blocks, 1);

            let mut warm = pool.slots[1].start_mapped_session(request()).unwrap();
            assert!(matches!(warm.step().unwrap(), SessionStep::Progress(_)));
            assert_eq!(warm.cached, boundary);
            assert_eq!(warm.evaluated_tokens, warm.input_tokens - boundary);
            assert!(warm.evaluated_tokens > 0);

            let expected = prefill_to_next_logits(&mut cold);
            let actual = prefill_to_next_logits(&mut warm);
            assert_same_next_logits(actual, expected);
        }

        drop(pool);
        fs::remove_dir(spill).unwrap();
    }
}
