mod placement;

use crate::{
    EngineRequest, Error, ExecutionSession, InferenceEngine, ModelCatalog, ModelRecord,
    SessionStep, TelemetryUnavailable,
    catalog::{
        MEASURED_EXECUTION_PROFILE_SCHEMA_MAJOR, MeasuredExecutionProfile, MeasurementSource,
    },
    gpu_policy::{GpuPolicy, supports_gpu_placement},
    management::GpuPlacement,
    mapped::MappedPool,
};
use cusco_executor::{ABI_VERSION, AcceleratorMemory, OperatingPoint};
use cusco_physical_manager::DeviceResidencyBytes;
use parking_lot::{Condvar, Mutex, MutexGuard};
pub(crate) use placement::physical_pci_id;
use placement::{LoadStart, Placement, Reservation};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    fs,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct ResidencyConfig {
    pub device_bytes: u64,
    pub host_bytes: u64,
    pub storage_bytes: u64,
    pub context_reserve_bytes: u64,
    pub n_ctx: u32,
    pub slots: u32,
    pub publication_interval_tokens: usize,
    pub gpu_layers: i32,
    pub require_competent: bool,
}

impl ResidencyConfig {
    pub fn validate(self) -> Result<Self, Error> {
        if self.device_bytes == 0
            || self.host_bytes == 0
            || self.storage_bytes == 0
            || self.n_ctx == 0
            || self.slots == 0
            || self.publication_interval_tokens == 0
        {
            return Err(Error::State(
                "residency budgets, context size, and execution slots must be nonzero".into(),
            ));
        }
        Ok(self)
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
pub struct ResidencyMetrics {
    pub loads: u64,
    pub load_failures: u64,
    pub reuses: u64,
    pub unloads: u64,
    pub reloads: u64,
    pub context_spills: u64,
    pub context_reloads: u64,
    pub device_bytes: u64,
    pub host_bytes: u64,
    pub storage_bytes: u64,
    pub active_slots: usize,
    pub sessions: usize,
}

/// Manager-accounted device residency and reservations, not backend allocations.
///
/// Daemon totals follow the lifetime of the underlying cache, not the model inventory.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
pub struct DeviceResidency {
    pub active_bytes: u64,
    pub protected_bytes: u64,
    pub warm_bytes: u64,
    pub growth_reserved_bytes: u64,
    pub transition_reserved_bytes: u64,
    pub detached_reserved_bytes: u64,
    pub context_slots: Option<ContextSlotOccupancy>,
}

/// Daemon-wide sum of the live physical managers' last published snapshots.
/// A manager contributes from its first publication through its final drop:
/// this includes loads before admission and caches still held after entry removal.
/// Allocation and slot telemetry instead samples the current resident entries.
#[derive(Default)]
pub(crate) struct CacheResidency(Mutex<[u128; 6]>);

impl CacheResidency {
    pub(crate) fn snapshot(&self) -> DeviceResidency {
        let [active, protected, warm, growth, transition, detached] = self
            .0
            .lock()
            .map(|bytes| bytes.min(u128::from(u64::MAX)) as u64);
        DeviceResidency {
            active_bytes: active,
            protected_bytes: protected,
            warm_bytes: warm,
            growth_reserved_bytes: growth,
            transition_reserved_bytes: transition,
            detached_reserved_bytes: detached,
            context_slots: None,
        }
    }

    pub(crate) fn publisher(self: &Arc<Self>) -> Box<dyn FnMut(DeviceResidencyBytes) + Send> {
        let mut contribution = CacheContribution {
            totals: Arc::clone(self),
            previous: [0; 6],
        };
        Box::new(move |bytes| {
            contribution.replace([
                bytes.device_active as u128,
                bytes.device_protected as u128,
                bytes.device_warm as u128,
                bytes.device_growth_reserved as u128,
                bytes.device_transition_reserved as u128,
                bytes.device_detached_transfer_reserved as u128,
            ]);
        })
    }
}

struct CacheContribution {
    totals: Arc<CacheResidency>,
    previous: [u128; 6],
}

impl CacheContribution {
    fn replace(&mut self, next: [u128; 6]) {
        if self.previous != next {
            let mut totals = self.totals.0.lock();
            for ((total, previous), next) in totals.iter_mut().zip(self.previous).zip(next) {
                *total = *total - previous + next;
            }
            self.previous = next;
        }
    }
}

impl Drop for CacheContribution {
    fn drop(&mut self) {
        self.replace([0; 6]);
    }
}

/// Logical context position extent and capacity, not physical KV cell usage.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
pub struct ContextSlotOccupancy {
    pub used: u64,
    pub total: u64,
}

/// Selected KV mode and, for a resident slot, its physical page pool sample.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum KvSlotStatus {
    Snapshot,
    Resident {
        #[serde(skip_serializing_if = "Option::is_none")]
        pages: Option<cusco_executor::ResidentKvStats>,
        #[serde(skip_serializing_if = "Option::is_none")]
        pages_unavailable_reason: Option<TelemetryUnavailable>,
    },
}

impl KvSlotStatus {
    pub(crate) fn resident(
        pages: Result<cusco_executor::ResidentKvStats, TelemetryUnavailable>,
    ) -> Self {
        match pages {
            Ok(pages) => Self::Resident {
                pages: Some(pages),
                pages_unavailable_reason: None,
            },
            Err(reason) => Self::Resident {
                pages: None,
                pages_unavailable_reason: Some(reason),
            },
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct ResidentModelStatus {
    pub id: String,
    pub revision: String,
    pub epoch: u64,
    pub slots: u32,
    pub active_slots: usize,
    pub sessions: usize,
    pub retiring: bool,
    pub context_resident: bool,
    pub last_used: u64,
    pub operating_point: OperatingPoint,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_tokens: Option<u32>,
    /// Indexed by zero-based execution slot number.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub kv_slots: Vec<KvSlotStatus>,
}

type AdmitLoad<'a> = &'a mut dyn FnMut(OperatingPoint) -> Result<(), Error>;

trait ModelLoader: Send + Sync {
    fn load(
        &self,
        model: &ModelRecord,
        config: ResidencyConfig,
        device_id: Option<&str>,
        admit: AdmitLoad<'_>,
    ) -> Result<(Arc<dyn InferenceEngine>, OperatingPoint), Error>;
    fn accelerator_memory(&self) -> Vec<AcceleratorMemory> {
        Vec::new()
    }
    fn free_accelerator_bytes(&self) -> Option<u64> {
        None
    }
}

struct NativeLoader {
    spill_dir: PathBuf,
    cache_residency: Arc<CacheResidency>,
}

impl ModelLoader for NativeLoader {
    fn load(
        &self,
        model: &ModelRecord,
        config: ResidencyConfig,
        device_id: Option<&str>,
        admit: AdmitLoad<'_>,
    ) -> Result<(Arc<dyn InferenceEngine>, OperatingPoint), Error> {
        let model_bytes = if model.size_bytes == 0 {
            fs::metadata(&model.path).map_err(super::state_err)?.len()
        } else {
            model.size_bytes
        };
        let (engine, point) = MappedPool::open(
            model,
            config,
            model_bytes,
            &self.spill_dir,
            device_id,
            Arc::clone(&self.cache_residency),
            admit,
        )?;
        Ok((engine, point))
    }

    fn accelerator_memory(&self) -> Vec<AcceleratorMemory> {
        cusco_executor::accelerator_memory()
    }

    fn free_accelerator_bytes(&self) -> Option<u64> {
        Some(cusco_executor::free_accelerator_bytes())
    }
}

/// Daemon budget usage, separate from the executor's model artifact metadata.
#[derive(Clone, Copy, Default)]
struct ResidencyCharge {
    device_bytes: u64,
    host_bytes: u64,
    storage_bytes: u64,
}

impl ResidencyCharge {
    fn new(point: OperatingPoint, storage_bytes: u64) -> Self {
        Self {
            device_bytes: point.device_bytes,
            host_bytes: point.host_bytes,
            storage_bytes,
        }
    }

    fn fits(self, room: ResidencyConfig) -> bool {
        self.device_bytes <= room.device_bytes
            && self.host_bytes <= room.host_bytes
            && self.storage_bytes <= room.storage_bytes
    }
}

struct ResidentModel {
    record: ModelRecord,
    engine: Arc<dyn InferenceEngine>,
    point: OperatingPoint,
    placement: Option<Placement>,
    gpu_bound: bool,
    slots: u32,
    spill_capacity: u64,
    active: AtomicUsize,
    sessions: AtomicUsize,
    retiring: AtomicBool,
    context_resident: AtomicBool,
    spilling_context: AtomicBool,
    spill_finished: Condvar,
    last_used: AtomicU64,
}

impl ResidentModel {
    fn status(&self) -> ResidentModelStatus {
        ResidentModelStatus {
            id: self.record.id.clone(),
            revision: self.record.revision.clone(),
            epoch: self.record.epoch,
            slots: self.slots,
            active_slots: self.active.load(Ordering::Acquire),
            sessions: self.sessions.load(Ordering::Acquire),
            retiring: self.retiring.load(Ordering::Acquire),
            context_resident: self.context_resident.load(Ordering::Acquire),
            last_used: self.last_used.load(Ordering::Acquire),
            operating_point: self.point,
            device_id: self
                .placement
                .as_ref()
                .map(|placement| placement.device_id.clone()),
            context_tokens: self
                .placement
                .as_ref()
                .map(|placement| placement.context_tokens),
            kv_slots: Vec::new(),
        }
    }
}

#[derive(Default)]
struct ResidencyState {
    entries: HashMap<(String, u64), Arc<ResidentModel>>,
    clock: u64,
    metrics: ResidencyMetrics,
    /// Budgets of policy allocations while loading or being released.
    reservations: HashMap<u64, Reservation>,
    next_reservation: u64,
    /// Pooled storage held for in-flight logical context spills.
    spill_reserved: u64,
    /// Model epochs a policy load is currently admitting or loading.
    loading: HashSet<(String, u64)>,
    /// Resolve once per model epoch, including across idle eviction, so a
    /// scheduler lane never changes its meaning when residency is reacquired.
    slot_counts: HashMap<(String, u64), u32>,
}

impl ResidencyState {
    fn automatic_room(&self, mut config: ResidencyConfig) -> ResidencyConfig {
        config.storage_bytes = config.storage_bytes.saturating_sub(self.spill_reserved);
        for charge in self
            .entries
            .values()
            .map(|entry| ResidentEngine::resident_charge(entry))
            .chain(
                self.reservations
                    .values()
                    .map(|reservation| reservation.charge),
            )
        {
            config.device_bytes = config.device_bytes.saturating_sub(charge.device_bytes);
            config.host_bytes = config.host_bytes.saturating_sub(charge.host_bytes);
            config.storage_bytes = config.storage_bytes.saturating_sub(charge.storage_bytes);
        }
        config
    }
}

fn spill_fits(entry: &ResidentModel, storage_room: u64) -> bool {
    entry.point.device_bytes == 0
        && entry.slots == 1
        && entry.point.context_bytes > 0
        && entry.point.context_bytes <= storage_room
        && entry.context_resident.load(Ordering::Acquire)
        && !entry.spilling_context.load(Ordering::Acquire)
        && !entry.retiring.load(Ordering::Acquire)
        && entry.active.load(Ordering::Acquire) == 0
        && entry.sessions.load(Ordering::Acquire) == 0
}

pub struct ResidentEngine {
    config: ResidencyConfig,
    policy: Option<GpuPolicy>,
    state: Arc<Mutex<ResidencyState>>,
    cache_residency: Arc<CacheResidency>,
    /// Signalled whenever a policy load of some model epoch finishes.
    load_finished: Condvar,
    loader: Arc<dyn ModelLoader>,
    catalog: Mutex<Option<ModelCatalog>>,
}

impl ResidentEngine {
    pub fn open(config: ResidencyConfig) -> Result<Arc<Self>, Error> {
        Self::open_with_spill(config, std::env::temp_dir().join("cusco-spill"))
    }

    pub fn open_with_spill(
        config: ResidencyConfig,
        spill_dir: impl AsRef<Path>,
    ) -> Result<Arc<Self>, Error> {
        Self::open_with_gpu_policy(config, spill_dir, None)
    }

    pub(crate) fn open_with_gpu_policy(
        config: ResidencyConfig,
        spill_dir: impl AsRef<Path>,
        policy: Option<GpuPolicy>,
    ) -> Result<Arc<Self>, Error> {
        let spill_dir = spill_dir.as_ref().to_owned();
        fs::create_dir_all(&spill_dir).map_err(super::state_err)?;
        Self::new(config, policy, |cache_residency| {
            Arc::new(NativeLoader {
                spill_dir,
                cache_residency,
            })
        })
    }

    fn new(
        config: ResidencyConfig,
        policy: Option<GpuPolicy>,
        make_loader: impl FnOnce(Arc<CacheResidency>) -> Arc<dyn ModelLoader>,
    ) -> Result<Arc<Self>, Error> {
        let config = config.validate()?;
        let cache_residency = Arc::new(CacheResidency::default());
        let loader = make_loader(Arc::clone(&cache_residency));
        Ok(Arc::new(Self {
            config,
            policy,
            state: Arc::new(Mutex::new(ResidencyState::default())),
            load_finished: Condvar::new(),
            loader,
            cache_residency,
            catalog: Mutex::new(None),
        }))
    }

    #[cfg(test)]
    fn with_loader(config: ResidencyConfig, loader: Arc<dyn ModelLoader>) -> Arc<Self> {
        Self::new(config, None, |_| loader).unwrap()
    }

    fn telemetry_entries(&self) -> Result<Vec<Arc<ResidentModel>>, TelemetryUnavailable> {
        let state = self.state.try_lock().ok_or(TelemetryUnavailable::Busy)?;
        // Include draining models and contexts marked demoted for budgeting.
        // Keep these entries alive without holding the lock during sampling.
        Ok(state.entries.values().cloned().collect())
    }

    pub fn attach_catalog(&self, catalog: ModelCatalog) {
        *self.catalog.lock() = Some(catalog);
    }

    fn profile_key(&self, model: &ModelRecord) -> (String, String, String, String) {
        let model_identity = if model.sha256.is_empty() {
            format!("{}@{}", model.id, model.revision)
        } else {
            model.sha256.clone()
        };
        let config = format!(
            "abi={ABI_VERSION};llama={};n_ctx={};n_batch={};gpu_layers={};slots={};context_reserve={};mapped=true",
            include_str!("../../../llama.cpp-version.txt").trim(),
            self.config.n_ctx,
            self.config.n_ctx,
            self.config.gpu_layers,
            self.config.slots,
            self.config.context_reserve_bytes,
        );
        let config_hash = hex::encode(Sha256::digest(config.as_bytes()));
        let provenance = format!(
            "executor-abi={ABI_VERSION};llama={}",
            include_str!("../../../llama.cpp-version.txt").trim()
        );
        (model_identity, config_hash, "cpu".into(), provenance)
    }

    fn cached_profile(&self, model: &ModelRecord) -> Result<Option<OperatingPoint>, Error> {
        // Only explicit CPU loads have a stable cache identity. In particular,
        // replaying a negative configured budget would pass that value to the
        // executor as an offload request instead of the selected zero layers.
        if self.config.gpu_layers != 0 {
            return Ok(None);
        }
        let Some(catalog) = self.catalog.lock().clone() else {
            return Ok(None);
        };
        let (model_identity, config_hash, gpu_id, provenance) = self.profile_key(model);
        let record = catalog
            .measured_execution_profile(&model_identity, &config_hash, &gpu_id, &provenance)
            .map_err(|error| Error::State(error.to_string()))?;
        Ok(record.map(|record| OperatingPoint {
            model_bytes: record.profile.model_bytes,
            context_bytes: record.profile.context_state_bytes,
            device_bytes: record.profile.device_model_bytes
                + record.profile.device_execution_reserve_bytes
                + record.profile.allocator_headroom_bytes,
            host_bytes: record.profile.host_model_bytes + record.profile.host_staging_bytes,
            gpu_layers: self.config.gpu_layers,
            model_layers: record.profile.model_layers,
            competent: record.profile.competent,
        }))
    }

    fn publish_profile(&self, model: &ModelRecord, point: OperatingPoint) -> Result<(), Error> {
        if self.config.gpu_layers != 0 {
            return Ok(());
        }
        let Some(catalog) = self.catalog.lock().clone() else {
            return Ok(());
        };
        let (model_identity, config_hash, gpu_id, provenance) = self.profile_key(model);
        let profile = MeasuredExecutionProfile {
            schema_major: MEASURED_EXECUTION_PROFILE_SCHEMA_MAJOR,
            schema_minor: 0,
            model_bytes: point.model_bytes,
            device_model_bytes: point.device_bytes,
            host_model_bytes: point.host_bytes,
            context_state_bytes: point.context_bytes,
            device_execution_reserve_bytes: 0,
            host_staging_bytes: 0,
            model_layers: point.model_layers,
            competent: point.competent,
            allocator_headroom_bytes: point.device_bytes / 20,
            measurement_source: MeasurementSource::ConservativeFallback,
            provenance,
        };
        catalog
            .publish_measured_execution_profile(&model_identity, &config_hash, &gpu_id, &profile)
            .map_err(|error| Error::State(error.to_string()))
    }

    fn model_block_count(model: &ModelRecord) -> Result<u32, Error> {
        if model.block_count > 0 {
            return Ok(model.block_count);
        }
        cusco_model_registry::probe_gguf(&model.path)
            .map_err(super::state_err)?
            .block_count
            .filter(|count| *count > 0)
            .ok_or_else(|| Error::State("model GGUF does not declare a block count".into()))
    }

    fn select_gpu_layers(
        config: ResidencyConfig,
        model_bytes: u64,
        model_layers: u32,
        context_bytes: u64,
    ) -> u32 {
        if config.gpu_layers <= 0 || model_bytes == 0 || model_layers == 0 {
            return 0;
        }
        // Loaded operating points retain five percent allocator headroom. Select
        // against the same bound so the conservative estimate can pass the
        // authoritative post-load capacity check.
        let point_budget = ((u128::from(config.device_bytes) * 20 + 19) / 21) as u64;
        let model_budget = point_budget.saturating_sub(context_bytes);
        let budget_layers = (u128::from(model_budget) * u128::from(model_layers)
            / u128::from(model_bytes))
        .min(u128::from(u32::MAX)) as u32;
        budget_layers
            .min(config.gpu_layers as u32)
            .min(model_layers)
    }

    fn estimate_device_bytes(model_bytes: u64, model_layers: u32, gpu_layers: u32) -> u64 {
        if gpu_layers == 0 || model_layers == 0 {
            return 0;
        }
        let numerator = u128::from(model_bytes) * u128::from(gpu_layers);
        let bytes = numerator.div_ceil(u128::from(model_layers));
        bytes.min(u128::from(u64::MAX)) as u64
    }

    fn unbound_projector_can_use_gpu(&self, model_id: &str, inventory: &[AcceleratorMemory]) -> bool {
        // Check the sole visible GPU, not the sole eligible device after filtering:
        // mtmd cannot target a device when the model has no binding.
        let [device] = inventory else {
            return false;
        };
        match &self.policy {
            Some(policy) => {
                placement::resolve_eligible_gpu(policy, &self.config, device, model_id).is_some()
            }
            None => {
                supports_gpu_placement(device)
                    && device.total_bytes > 0
                    && !device.device_id.is_empty()
            }
        }
    }

    fn automatic_config(&self) -> (ResidencyConfig, Option<String>) {
        let mut config = self.config;
        if config.gpu_layers != 0 {
            let inventory = self.loader.accelerator_memory();
            if inventory
                .iter()
                .any(|device| !supports_gpu_placement(device))
            {
                // Unrestricted backend placement could select the excluded
                // CUDA device. Bind one eligible device instead, and do not
                // estimate offload against the other devices' memory.
                let selected = inventory
                    .into_iter()
                    .filter(|device| {
                        supports_gpu_placement(device)
                            && device.total_bytes > 0
                            && !device.device_id.is_empty()
                    })
                    .max_by(|a, b| {
                        a.free_bytes
                            .min(a.total_bytes)
                            .cmp(&b.free_bytes.min(b.total_bytes))
                            .then_with(|| b.device_id.cmp(&a.device_id))
                    });
                if let Some(device) = selected {
                    config.device_bytes = config
                        .device_bytes
                        .min(device.free_bytes.min(device.total_bytes));
                    return (config, Some(device.device_id));
                }
                config.gpu_layers = 0;
                config.device_bytes = 0;
                return (config, None);
            }
        }
        if let Some(free_bytes) = self.loader.free_accelerator_bytes() {
            config.device_bytes = config.device_bytes.min(free_bytes);
        }
        (config, None)
    }

    #[cfg(test)]
    fn estimate(
        &self,
        model: &ModelRecord,
        effective_config: ResidencyConfig,
    ) -> Result<OperatingPoint, Error> {
        if let Some(profile) = self.cached_profile(model)?
            && profile.device_bytes <= effective_config.device_bytes
        {
            return Ok(profile);
        }
        let (model_bytes, model_layers) = self.model_dimensions(model)?;
        Self::estimate_with(effective_config, model_bytes, model_layers)
    }

    fn model_dimensions(&self, model: &ModelRecord) -> Result<(u64, u32), Error> {
        let model_bytes = if model.size_bytes == 0 {
            fs::metadata(&model.path).map_err(super::state_err)?.len()
        } else {
            model.size_bytes
        };
        // The artifact is managed by the model cache, not residency storage.
        Ok((model_bytes, Self::model_block_count(model)?))
    }

    fn estimate_with(
        effective_config: ResidencyConfig,
        model_bytes: u64,
        model_layers: u32,
    ) -> Result<OperatingPoint, Error> {
        let context_bytes = effective_config
            .context_reserve_bytes
            .checked_mul(u64::from(effective_config.slots))
            .ok_or_else(|| {
                Error::State("aggregate execution context reservation overflows".into())
            })?;
        let gpu_layers =
            Self::select_gpu_layers(effective_config, model_bytes, model_layers, context_bytes);
        let device_bytes = if gpu_layers == 0 {
            0
        } else {
            Self::estimate_device_bytes(model_bytes, model_layers, gpu_layers)
                .saturating_add(context_bytes)
        };
        let host_bytes = model_bytes
            .checked_add(context_bytes)
            .ok_or_else(|| Error::State("aggregate host residency reservation overflows".into()))?;
        let competent = gpu_layers == model_layers;
        if effective_config.require_competent && !competent {
            return Err(Error::State(
                "configured residency budgets cannot fit a competent operating point".into(),
            ));
        }
        Ok(OperatingPoint {
            model_bytes,
            context_bytes,
            device_bytes,
            host_bytes,
            gpu_layers: i32::try_from(gpu_layers)
                .map_err(|_| Error::State("selected GPU layer count exceeds i32".into()))?,
            model_layers: i32::try_from(model_layers)
                .map_err(|_| Error::State("model layer count exceeds i32".into()))?,
            competent,
        })
    }

    fn pool_spill_capacity(config: ResidencyConfig) -> u64 {
        // Multi-slot checkpoint managers can spill independently while running.
        // Hold their aggregate storage allowance throughout pool residency.
        if config.slots > 1 {
            config
                .context_reserve_bytes
                .saturating_mul(u64::from(config.slots))
        } else {
            0
        }
    }

    fn load_charge(config: ResidencyConfig, point: OperatingPoint) -> ResidencyCharge {
        ResidencyCharge::new(point, Self::pool_spill_capacity(config))
    }

    fn resident_charge(entry: &ResidentModel) -> ResidencyCharge {
        let mut charge = ResidencyCharge::new(entry.point, entry.spill_capacity);
        if !entry.context_resident.load(Ordering::Acquire) {
            // Only host-backed contexts release capacity in the manager's budget.
            if charge.device_bytes == 0 {
                charge.host_bytes = charge.host_bytes.saturating_sub(entry.point.context_bytes);
            }
            charge.storage_bytes = charge
                .storage_bytes
                .saturating_add(entry.point.context_bytes);
        }
        charge
    }

    fn conservative_point(native: OperatingPoint, estimate: OperatingPoint) -> OperatingPoint {
        OperatingPoint {
            model_bytes: native.model_bytes.max(estimate.model_bytes),
            context_bytes: native.context_bytes.max(estimate.context_bytes),
            device_bytes: native.device_bytes.max(estimate.device_bytes),
            host_bytes: native.host_bytes.max(estimate.host_bytes),
            ..native
        }
    }

    fn with_headroom(point: OperatingPoint) -> OperatingPoint {
        OperatingPoint {
            device_bytes: point.device_bytes.saturating_add(point.device_bytes / 20),
            ..point
        }
    }

    fn reprice_reservation(
        &self,
        id: u64,
        charge: ResidencyCharge,
        fits: impl FnOnce(&ResidencyState) -> bool,
    ) -> Result<(), Error> {
        let mut state = self.state.lock();
        let mut reservation = state.reservations.remove(&id).unwrap();
        let accepted = fits(&state);
        if accepted {
            reservation.charge = charge;
        }
        state.reservations.insert(id, reservation);
        if !accepted {
            return Err(Error::State(
                "native execution pool exceeds remaining residency capacity".into(),
            ));
        }
        Ok(())
    }

    fn load(
        &self,
        model: &ModelRecord,
        control: Option<&crate::RequestControl>,
    ) -> Result<Arc<ResidentModel>, Error> {
        if let Some(control) = control {
            control.check()?;
        }
        if let Some(policy) = &self.policy {
            return self.load_with_policy(policy, model, control);
        }
        let key = (model.id.clone(), model.epoch);
        let mut pending = match self.begin_load(&key, control)? {
            LoadStart::Reuse(entry) => return Ok(entry),
            LoadStart::Pending(pending) => pending,
        };
        let dimensions = self.model_dimensions(model)?;
        let pinned = self.state.lock().slot_counts.get(&key).copied();
        let min_slots = pinned.unwrap_or(1);
        let mut max_slots = pinned.unwrap_or(self.config.slots);
        loop {
            let mut measured_slots = None;
            let result = self.try_automatic_load(
                model,
                control,
                dimensions,
                min_slots..=max_slots,
                &mut pending,
                &mut measured_slots,
            );
            let Some(slots) = measured_slots else {
                return result;
            };
            if pinned.is_some() || slots == 1 {
                return result;
            }
            max_slots = placement::smaller_slot_limit(slots);
            eprintln!(
                "Cusco residency: retrying model `{}` with at most {max_slots} slots after \
                 measured capacity rejected {slots} slots",
                model.id,
            );
        }
    }

    fn try_automatic_load(
        &self,
        model: &ModelRecord,
        control: Option<&crate::RequestControl>,
        dimensions: (u64, u32),
        slots: std::ops::RangeInclusive<u32>,
        pending: &mut placement::PendingLoad<'_>,
        measured_slots: &mut Option<u32>,
    ) -> Result<Arc<ResidentModel>, Error> {
        if let Some(control) = control {
            control.check()?;
        }
        let (effective_config, device_id) = self.automatic_config();
        let device = device_id.as_deref().unwrap_or("automatic placement");
        let limit_room = |mut room: ResidencyConfig| {
            if effective_config.gpu_layers > 0 {
                room.device_bytes = room.device_bytes.min(effective_config.device_bytes);
            }
            room.gpu_layers = effective_config.gpu_layers;
            room
        };
        let profile = if slots.contains(&self.config.slots) {
            self.cached_profile(model)?
                .filter(|point| point.device_bytes <= effective_config.device_bytes)
        } else {
            None
        };
        let estimate = |config: ResidencyConfig| {
            if config.slots == self.config.slots
                && let Some(point) = profile
            {
                return Ok(point);
            }
            Self::estimate_with(config, dimensions.0, dimensions.1)
        };
        let fit = |room: ResidencyConfig, slots: u32| {
            let config = ResidencyConfig { slots, ..room };
            let point = estimate(config).ok()?;
            let charge = Self::load_charge(config, Self::with_headroom(point));
            charge.fits(config).then_some((point, charge))
        };
        let report_estimate = |room: ResidencyConfig, slots: u32| {
            let config = ResidencyConfig { slots, ..room };
            let point = estimate(config).unwrap_or_else(|_| {
                let context_bytes = config
                    .context_reserve_bytes
                    .saturating_mul(u64::from(slots));
                OperatingPoint {
                    model_bytes: dimensions.0,
                    context_bytes,
                    device_bytes: if config.require_competent {
                        dimensions.0.saturating_add(context_bytes)
                    } else {
                        0
                    },
                    host_bytes: dimensions.0.saturating_add(context_bytes),
                    gpu_layers: Self::select_gpu_layers(
                        config,
                        dimensions.0,
                        dimensions.1,
                        context_bytes,
                    ) as i32,
                    model_layers: i32::try_from(dimensions.1).unwrap_or(i32::MAX),
                    competent: false,
                }
            });
            let point = Self::with_headroom(point);
            placement::report_shortage(
                &model.id,
                device,
                "estimated",
                config,
                point,
                Self::load_charge(config, point),
            );
        };
        let full_room = limit_room(self.config);
        let exhausted = || Error::State("residency capacity is exhausted".into());
        let Some((mut slot_count, (mut estimate_point, mut charge))) =
            placement::largest_fitting_slots(*slots.start(), *slots.end(), |count| {
                fit(full_room, count)
            })
        else {
            report_estimate(full_room, *slots.start());
            estimate(ResidencyConfig {
                slots: *slots.start(),
                ..full_room
            })?;
            return Err(exhausted());
        };
        if slot_count < *slots.end() {
            report_estimate(full_room, *slots.end());
        }
        let selected_config = {
            let mut state = self.state.lock();
            let mut tried = HashSet::new();
            let mut may_demote = true;
            let room = loop {
                let room = state.automatic_room(self.config);
                if charge.fits(room) {
                    break room;
                }
                let idle = |entry: &ResidentModel| {
                    entry.record.id != model.id
                        && entry.active.load(Ordering::Acquire) == 0
                        && entry.sessions.load(Ordering::Acquire) == 0
                        && !entry.spilling_context.load(Ordering::Acquire)
                };
                let storage_room = room.storage_bytes.saturating_sub(charge.storage_bytes);
                if may_demote {
                    if let Some((key, candidate)) = state
                        .entries
                        .iter()
                        .filter(|(key, entry)| {
                            idle(entry) && !tried.contains(*key) && spill_fits(entry, storage_room)
                        })
                        .min_by_key(|(key, entry)| (entry.last_used.load(Ordering::Acquire), *key))
                    {
                        tried.insert(key.clone());
                        let candidate = Arc::clone(candidate);
                        Self::spill_context(&mut state, &candidate)?;
                        continue;
                    }
                    may_demote = false;
                }
                // Plan the full reclaim before removing anything. A shortage
                // caused by active entries or pending loads cannot be evicted.
                let mut candidates = state
                    .entries
                    .iter()
                    .filter(|(_, entry)| idle(entry))
                    .collect::<Vec<_>>();
                candidates.sort_unstable_by_key(|(key, entry)| {
                    (entry.last_used.load(Ordering::Acquire), *key)
                });
                let mut reclaimed = room;
                let mut victims = Vec::new();
                for (key, entry) in candidates {
                    let freed = Self::resident_charge(entry);
                    reclaimed.device_bytes =
                        reclaimed.device_bytes.saturating_add(freed.device_bytes);
                    reclaimed.host_bytes = reclaimed.host_bytes.saturating_add(freed.host_bytes);
                    reclaimed.storage_bytes =
                        reclaimed.storage_bytes.saturating_add(freed.storage_bytes);
                    victims.push(key.clone());
                    if charge.fits(reclaimed) {
                        break;
                    }
                }
                if !charge.fits(reclaimed) {
                    let attainable = limit_room(reclaimed);
                    report_estimate(attainable, slot_count);
                    let Some((count, (point, new_charge))) =
                        placement::largest_fitting_slots(*slots.start(), slot_count, |count| {
                            fit(attainable, count)
                        })
                    else {
                        return Err(exhausted());
                    };
                    slot_count = count;
                    estimate_point = point;
                    charge = new_charge;
                    // Re-plan instead of dropping candidates that are no
                    // longer needed for the reduced charge.
                    continue;
                }
                for key in victims {
                    drop(state.entries.remove(&key));
                    state.metrics.unloads += 1;
                }
                Self::refresh_metrics(&mut state);
            };
            let id = state.next_reservation;
            state.next_reservation = id.wrapping_add(1);
            state.reservations.insert(
                id,
                Reservation {
                    card: String::new(),
                    charge,
                },
            );
            pending.reservation = Some(id);
            let mut config = ResidencyConfig {
                slots: slot_count,
                gpu_layers: estimate_point.gpu_layers,
                ..room
            };
            if config.gpu_layers != 0 {
                config.device_bytes = config.device_bytes.min(effective_config.device_bytes);
            }
            config
        };
        if selected_config.slots < self.config.slots {
            eprintln!(
                "Cusco residency: model `{}` is trying {} of {} configured slots",
                model.id, selected_config.slots, self.config.slots,
            );
        }
        let device_id = device_id
            .as_deref()
            .filter(|_| selected_config.gpu_layers != 0);
        let available = |state: &ResidencyState| {
            let room = state.automatic_room(self.config);
            ResidencyConfig {
                device_bytes: room.device_bytes.min(selected_config.device_bytes),
                host_bytes: room.host_bytes.min(selected_config.host_bytes),
                storage_bytes: room.storage_bytes.min(selected_config.storage_bytes),
                ..selected_config
            }
        };
        let id = pending.reservation.unwrap();
        let mut admit = |native| {
            if let Some(control) = control {
                control.check()?;
            }
            let point = Self::with_headroom(Self::conservative_point(native, estimate_point));
            let charge = Self::load_charge(selected_config, point);
            let mut rejected = None;
            let result = self.reprice_reservation(id, charge, |state| {
                let room = available(state);
                if charge.fits(room) {
                    true
                } else {
                    rejected = Some(room);
                    false
                }
            });
            if let Some(room) = rejected {
                *measured_slots = Some(selected_config.slots);
                placement::report_shortage(&model.id, device, "measured", room, point, charge);
                return Err(placement::measured_capacity_error(device, room, charge));
            }
            result
        };
        let loaded = self
            .loader
            .load(model, selected_config, device_id, &mut admit);
        let (engine, native) = match loaded {
            Ok(loaded) => loaded,
            Err(error) => {
                let mut state = self.state.lock();
                state.metrics.load_failures += 1;
                state.reservations.remove(&id);
                pending.reservation = None;
                return Err(error);
            }
        };
        let measured_point = Self::conservative_point(native, estimate_point);
        let point = Self::with_headroom(measured_point);
        let charged = Self::load_charge(selected_config, point);
        let mut state = self.state.lock();
        let mut reservation = state.reservations.remove(&id).unwrap();
        let failure = control
            .and_then(|control| control.check().err())
            .or_else(|| {
                if self.config.require_competent && !point.competent {
                    return Some(Error::State(
                        "executor operating point is below the competent floor".into(),
                    ));
                }
                let room = available(&state);
                if !charged.fits(room) {
                    *measured_slots = Some(selected_config.slots);
                    placement::report_shortage(&model.id, device, "measured", room, point, charged);
                    return Some(placement::measured_capacity_error(device, room, charged));
                }
                // The persisted identity describes the configured count only.
                if selected_config.slots == self.config.slots {
                    return self.publish_profile(model, measured_point).err();
                }
                None
            });
        if let Some(error) = failure {
            reservation.charge = charged;
            state.reservations.insert(id, reservation);
            state.metrics.load_failures += 1;
            drop(state);
            drop(engine);
            self.state.lock().reservations.remove(&id);
            pending.reservation = None;
            return Err(error);
        }
        let key = (model.id.clone(), model.epoch);
        state.slot_counts.insert(key.clone(), selected_config.slots);
        pending.finish(&mut state);
        Ok(Self::insert_entry(
            &mut state,
            key,
            model,
            engine,
            point,
            None,
            selected_config,
            device_id.is_some(),
        ))
    }

    fn insert_entry(
        state: &mut ResidencyState,
        key: (String, u64),
        model: &ModelRecord,
        engine: Arc<dyn InferenceEngine>,
        point: OperatingPoint,
        placement: Option<Placement>,
        config: ResidencyConfig,
        gpu_bound: bool,
    ) -> Arc<ResidentModel> {
        state.clock = state.clock.wrapping_add(1);
        let last_used = state.clock;
        let entry = Arc::new(ResidentModel {
            record: model.clone(),
            engine,
            point,
            placement,
            gpu_bound,
            slots: config.slots,
            spill_capacity: Self::pool_spill_capacity(config),
            active: AtomicUsize::new(0),
            sessions: AtomicUsize::new(0),
            retiring: AtomicBool::new(false),
            context_resident: AtomicBool::new(true),
            spilling_context: AtomicBool::new(false),
            spill_finished: Condvar::new(),
            last_used: AtomicU64::new(last_used),
        });
        state.entries.insert(key, entry.clone());
        state.metrics.loads += 1;
        Self::refresh_metrics(state);
        entry
    }

    fn refresh_metrics(state: &mut ResidencyState) {
        let mut total = ResidencyCharge::default();
        for entry in state.entries.values() {
            let charge = Self::resident_charge(entry);
            total.device_bytes = total.device_bytes.saturating_add(charge.device_bytes);
            total.host_bytes = total.host_bytes.saturating_add(charge.host_bytes);
            total.storage_bytes = total.storage_bytes.saturating_add(charge.storage_bytes);
        }
        state.metrics.device_bytes = total.device_bytes;
        state.metrics.host_bytes = total.host_bytes;
        state.metrics.storage_bytes = total.storage_bytes;
        state.metrics.active_slots = state
            .entries
            .values()
            .map(|entry| entry.active.load(Ordering::Acquire))
            .sum();
        state.metrics.sessions = state
            .entries
            .values()
            .map(|entry| entry.sessions.load(Ordering::Acquire))
            .sum();
    }

    fn retire_other_epochs(&self, model: &ModelRecord) {
        let mut state = self.state.lock();
        state
            .slot_counts
            .retain(|(id, epoch), _| id != &model.id || *epoch == model.epoch);
        let keys = state
            .entries
            .iter()
            .filter(|((id, epoch), _)| id == &model.id && *epoch != model.epoch)
            .map(|(key, entry)| (key.clone(), entry.clone()))
            .collect::<Vec<_>>();
        for (key, entry) in keys {
            entry.retiring.store(true, Ordering::Release);
            if entry.active.load(Ordering::Acquire) == 0
                && entry.sessions.load(Ordering::Acquire) == 0
                && !entry.spilling_context.load(Ordering::Acquire)
                && state.entries.remove(&key).is_some()
            {
                state.metrics.unloads += 1;
                state.metrics.reloads += 1;
            }
        }
        Self::refresh_metrics(&mut state);
    }

    /// Reserve storage and pin the idle entry before dropping the manager
    /// lock. Acquisitions of this entry wait for the spill result, but work on
    /// other residents and other spills can proceed.
    fn spill_context(
        state: &mut MutexGuard<'_, ResidencyState>,
        candidate: &Arc<ResidentModel>,
    ) -> Result<(), Error> {
        let bytes = candidate.point.context_bytes;
        state.spill_reserved += bytes;
        candidate.spilling_context.store(true, Ordering::Release);
        let result = MutexGuard::unlocked(state, || candidate.engine.demote_inactive());
        state.spill_reserved -= bytes;
        candidate.spilling_context.store(false, Ordering::Release);
        candidate.spill_finished.notify_all();
        if let Ok(count) = result.as_ref()
            && *count != 0
        {
            candidate.context_resident.store(false, Ordering::Release);
            state.metrics.context_spills =
                state.metrics.context_spills.saturating_add(*count as u64);
        }
        if candidate.retiring.load(Ordering::Acquire) {
            let key = (candidate.record.id.clone(), candidate.record.epoch);
            if state.entries.remove(&key).is_some() {
                state.metrics.unloads += 1;
            }
        }
        Self::refresh_metrics(state);
        result.map(|_| ())
    }

    fn acquire_entry(
        config: ResidencyConfig,
        shared: &Arc<Mutex<ResidencyState>>,
        target: &Arc<ResidentModel>,
    ) -> Result<bool, Error> {
        let mut state = shared.lock();
        let key = (target.record.id.clone(), target.record.epoch);
        let mut tried = HashSet::new();
        loop {
            let Some(current) = state.entries.get(&key) else {
                return Ok(false);
            };
            if !Arc::ptr_eq(current, target) {
                return Ok(false);
            }
            if target.spilling_context.load(Ordering::Acquire) {
                target.spill_finished.wait(&mut state);
                continue;
            }
            if target.context_resident.load(Ordering::Acquire) {
                break;
            }
            // Reload restores the full memory charge and releases the demoted
            // context's storage charge, leaving any pool allowance in place.
            let charge = ResidencyCharge::new(target.point, target.spill_capacity);
            let fits = match &target.placement {
                Some(placement) => Self::fits_placed(config, &state, target, placement, charge),
                None => {
                    let mut total = charge;
                    total.storage_bytes = total.storage_bytes.saturating_add(state.spill_reserved);
                    for other in state
                        .entries
                        .values()
                        .filter(|entry| !Arc::ptr_eq(entry, target))
                        .map(|entry| Self::resident_charge(entry))
                        .chain(
                            state
                                .reservations
                                .values()
                                .map(|reservation| reservation.charge),
                        )
                    {
                        total.device_bytes = total.device_bytes.saturating_add(other.device_bytes);
                        total.host_bytes = total.host_bytes.saturating_add(other.host_bytes);
                        total.storage_bytes =
                            total.storage_bytes.saturating_add(other.storage_bytes);
                    }
                    total.fits(config)
                }
            };
            if fits {
                target.context_resident.store(true, Ordering::Release);
                state.metrics.context_reloads += 1;
                break;
            }
            let storage_room = config.storage_bytes.saturating_sub(state.pooled_usage().1);
            let Some((key, candidate)) = state
                .entries
                .iter()
                .filter(|(key, entry)| {
                    !Arc::ptr_eq(entry, target)
                        && !tried.contains(*key)
                        && spill_fits(entry, storage_room)
                })
                .min_by_key(|(key, entry)| (entry.last_used.load(Ordering::Acquire), *key))
            else {
                return Err(Error::State("residency capacity is exhausted".into()));
            };
            tried.insert(key.clone());
            let candidate = Arc::clone(candidate);
            Self::spill_context(&mut state, &candidate)?;
        }
        target.active.fetch_add(1, Ordering::AcqRel);
        state.clock = state.clock.wrapping_add(1);
        target.last_used.store(state.clock, Ordering::Release);
        Self::refresh_metrics(&mut state);
        Ok(true)
    }

    fn acquire(&self, target: &Arc<ResidentModel>) -> Result<bool, Error> {
        Self::acquire_entry(self.config, &self.state, target)
    }

    fn release_entry(shared: &Arc<Mutex<ResidencyState>>, entry: &Arc<ResidentModel>) {
        entry.active.fetch_sub(1, Ordering::AcqRel);
        let mut state = shared.lock();
        if entry.retiring.load(Ordering::Acquire)
            && entry.active.load(Ordering::Acquire) == 0
            && entry.sessions.load(Ordering::Acquire) == 0
        {
            let key = (entry.record.id.clone(), entry.record.epoch);
            if state.entries.remove(&key).is_some() {
                state.metrics.unloads += 1;
            }
        }
        Self::refresh_metrics(&mut state);
    }

    fn release(&self, entry: &Arc<ResidentModel>) {
        Self::release_entry(&self.state, entry);
    }

    pub fn metrics(&self) -> ResidencyMetrics {
        let mut state = self.state.lock();
        Self::refresh_metrics(&mut state);
        state.metrics
    }

    pub fn status(&self) -> Vec<ResidentModelStatus> {
        let entries = self
            .state
            .lock()
            .entries
            .values()
            .cloned()
            .collect::<Vec<_>>();
        // Keep the loaded models alive, but never sample native telemetry under
        // the inventory lock.
        let mut statuses = entries
            .iter()
            .map(|entry| {
                let mut status = entry.status();
                status.kv_slots = entry.engine.kv_slots();
                status
            })
            .collect::<Vec<_>>();
        statuses.sort_by_key(|status| (status.id.clone(), status.epoch));
        statuses
    }
}

struct ResidentSession {
    config: ResidencyConfig,
    entry: Arc<ResidentModel>,
    state: Arc<Mutex<ResidencyState>>,
    inner: Box<dyn ExecutionSession>,
}

struct ResidentQuantumLease {
    entry: Arc<ResidentModel>,
    state: Arc<Mutex<ResidencyState>>,
}

impl Drop for ResidentQuantumLease {
    fn drop(&mut self) {
        ResidentEngine::release_entry(&self.state, &self.entry);
    }
}

impl ResidentSession {
    fn acquire(&self) -> Result<ResidentQuantumLease, Error> {
        if !ResidentEngine::acquire_entry(self.config, &self.state, &self.entry)? {
            return Err(Error::State(
                "resident model disappeared while its session was suspended".into(),
            ));
        }
        Ok(ResidentQuantumLease {
            entry: self.entry.clone(),
            state: self.state.clone(),
        })
    }
}

impl ExecutionSession for ResidentSession {
    fn step(&mut self) -> Result<SessionStep, Error> {
        let lease = self.acquire()?;
        let result = self.inner.step();
        drop(lease);
        result
    }

    fn finish(&mut self) -> Result<crate::EngineOutput, Error> {
        let lease = self.acquire()?;
        let result = self.inner.finish();
        drop(lease);
        result
    }
}

impl Drop for ResidentSession {
    fn drop(&mut self) {
        let previous = self.entry.sessions.fetch_sub(1, Ordering::AcqRel);
        debug_assert!(previous > 0, "resident session count underflow");
        let mut state = self.state.lock();
        if self.entry.retiring.load(Ordering::Acquire)
            && self.entry.active.load(Ordering::Acquire) == 0
            && self.entry.sessions.load(Ordering::Acquire) == 0
        {
            let key = (self.entry.record.id.clone(), self.entry.record.epoch);
            if state.entries.remove(&key).is_some() {
                state.metrics.unloads += 1;
            }
        }
        ResidentEngine::refresh_metrics(&mut state);
    }
}

impl InferenceEngine for ResidentEngine {
    fn prepare_model(&self, model: &ModelRecord) -> Result<(), Error> {
        self.load(model, None)?;
        Ok(())
    }

    fn commit_model(&self, model: &ModelRecord, _replaced_epoch: Option<u64>) {
        self.retire_other_epochs(model);
    }

    fn retire_model(&self, id: &str, epoch: u64) {
        let mut state = self.state.lock();
        let key = (id.to_owned(), epoch);
        state.slot_counts.remove(&key);
        if let Some(entry) = state.entries.get(&key).cloned() {
            entry.retiring.store(true, Ordering::Release);
            if entry.active.load(Ordering::Acquire) == 0
                && entry.sessions.load(Ordering::Acquire) == 0
                && !entry.spilling_context.load(Ordering::Acquire)
            {
                state.entries.remove(&key);
                state.metrics.unloads += 1;
            }
        }
        Self::refresh_metrics(&mut state);
    }

    fn residency_status(&self) -> Option<serde_json::Value> {
        Some(serde_json::json!({
            "config": self.config,
            "metrics": self.metrics(),
            "models": self.status(),
        }))
    }

    fn gpu_placement(&self, device: &AcceleratorMemory) -> GpuPlacement {
        if !supports_gpu_placement(device) {
            let mut disabled = GpuPolicy::default().resolve(&self.config, &device.name, None);
            disabled.enabled = false;
            return GpuPlacement::Effective(disabled);
        }
        let Some(policy) = &self.policy else {
            return GpuPlacement::BackendAutomatic;
        };
        GpuPlacement::Effective(policy.resolve(
            &self.config,
            &device.name,
            physical_pci_id(&device.device_id),
        ))
    }

    fn sizing_snapshot(&self) -> Result<crate::management::SizingSnapshot, TelemetryUnavailable> {
        let state = self.state.try_lock().ok_or(TelemetryUnavailable::Busy)?;
        let (host_accounted, _) = state.pooled_usage();
        let quiescent = state.loading.is_empty()
            && state.reservations.is_empty()
            && state.entries.values().all(|entry| {
                entry.active.load(Ordering::Acquire) == 0
                    && entry.sessions.load(Ordering::Acquire) == 0
                    && !entry.retiring.load(Ordering::Acquire)
                    && !entry.spilling_context.load(Ordering::Acquire)
            });
        let allocations = if quiescent {
            state
                .entries
                .values()
                .try_fold(Vec::new(), |mut allocations, entry| {
                    allocations.extend(entry.engine.accelerator_allocations()?);
                    Ok(allocations)
                })
        } else {
            Err(TelemetryUnavailable::Busy)
        };
        Ok(crate::management::SizingSnapshot {
            config: self.config,
            policy: self.policy.clone(),
            models: state.entries.values().map(|entry| entry.status()).collect(),
            host_accounted,
            allocations,
        })
    }

    fn accelerator_allocations(
        &self,
    ) -> Result<Vec<cusco_executor::AcceleratorAllocation>, TelemetryUnavailable> {
        let mut allocations = Vec::new();
        for entry in self.telemetry_entries()? {
            allocations.extend(entry.engine.accelerator_allocations()?);
        }
        Ok(allocations)
    }

    fn device_residency(&self) -> Result<DeviceResidency, TelemetryUnavailable> {
        Ok(self.cache_residency.snapshot())
    }

    fn context_slots(&self) -> Result<Option<ContextSlotOccupancy>, TelemetryUnavailable> {
        let entries = self.telemetry_entries()?;
        let mut aggregate = (!entries.is_empty()).then_some(ContextSlotOccupancy::default());
        for entry in entries {
            let slots = entry.engine.context_slots()?;
            // A missing executor sample makes occupancy unavailable, not zero.
            aggregate = aggregate
                .zip(slots)
                .map(|(sum, slots)| ContextSlotOccupancy {
                    used: sum.used.saturating_add(slots.used),
                    total: sum.total.saturating_add(slots.total),
                });
        }
        Ok(aggregate)
    }

    fn start_session(&self, request: EngineRequest) -> Result<Box<dyn ExecutionSession>, Error> {
        self.start_session_on_slot(request, 0)
    }

    fn execution_slots(
        &self,
        model: &ModelRecord,
        control: &crate::RequestControl,
    ) -> Result<u32, Error> {
        control.check()?;
        if self.policy.is_none() && self.config.slots == 1 {
            return Ok(self.config.slots);
        }
        // The scheduler calls this on its resolution worker, never its event
        // loop. Admission resolves the count once for this model epoch.
        let key = (model.id.clone(), model.epoch);
        if let Some(&slots) = self.state.lock().slot_counts.get(&key) {
            return Ok(slots);
        }
        Ok(self.load(model, Some(control))?.slots)
    }

    fn start_session_on_slot(
        &self,
        mut request: EngineRequest,
        slot: usize,
    ) -> Result<Box<dyn ExecutionSession>, Error> {
        let entry = loop {
            let entry = self.load(&request.model, Some(&request.control))?;
            if slot >= entry.slots as usize {
                return Err(Error::State(format!(
                    "execution slot {slot} is unavailable"
                )));
            }
            if self.acquire(&entry)? {
                break entry;
            }
        };
        // Configured placement always binds a device already admitted by policy,
        // even at zero text layers; native selection must honor that binding.
        if request.projector_use_gpu && !entry.gpu_bound {
            request.projector_use_gpu = self.unbound_projector_can_use_gpu(
                &request.model.id,
                &self.loader.accelerator_memory(),
            );
        }
        let started = entry.engine.start_session_on_slot(request, slot);
        match started {
            Ok(inner) => {
                entry.sessions.fetch_add(1, Ordering::AcqRel);
                self.release(&entry);
                Ok(Box::new(ResidentSession {
                    config: self.config,
                    entry,
                    state: self.state.clone(),
                    inner,
                }))
            }
            Err(error) => {
                self.release(&entry);
                Err(error)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MappedEngine;
    use crate::{DeterministicEngine, FrontierControl, RequestControl, SchedulingMetadata};
    use cusco_context_store::ModelEpoch;
    use std::{path::PathBuf, sync::Barrier, thread};

    struct FixtureLoader {
        point: OperatingPoint,
        failures: Mutex<Vec<String>>,
        blocker: Option<(Arc<Barrier>, Arc<Barrier>)>,
    }
    struct FreeMemoryLoader {
        free_bytes: u64,
    }

    struct BlockingEngine {
        entered: Arc<Barrier>,
        release: Arc<Barrier>,
    }

    struct BlockingSession {
        entered: Arc<Barrier>,
        release: Arc<Barrier>,
        inner: Box<dyn ExecutionSession>,
        blocked: bool,
    }

    impl ExecutionSession for BlockingSession {
        fn step(&mut self) -> Result<SessionStep, Error> {
            if !self.blocked {
                self.entered.wait();
                self.release.wait();
                self.blocked = true;
            }
            self.inner.step()
        }

        fn finish(&mut self) -> Result<crate::EngineOutput, Error> {
            self.inner.finish()
        }
    }

    impl InferenceEngine for BlockingEngine {
        fn start_session(
            &self,
            request: EngineRequest,
        ) -> Result<Box<dyn ExecutionSession>, Error> {
            Ok(Box::new(BlockingSession {
                entered: self.entered.clone(),
                release: self.release.clone(),
                inner: DeterministicEngine.start_session(request)?,
                blocked: false,
            }))
        }
    }

    struct DemotableEngine;

    impl InferenceEngine for DemotableEngine {
        fn start_session(
            &self,
            request: EngineRequest,
        ) -> Result<Box<dyn ExecutionSession>, Error> {
            DeterministicEngine.start_session(request)
        }

        fn demote_inactive(&self) -> Result<usize, Error> {
            Ok(1)
        }
    }

    fn test_request(
        model: &ModelRecord,
        prompt: impl Into<String>,
        max_tokens: usize,
        control: Arc<RequestControl>,
    ) -> EngineRequest {
        EngineRequest {
            model: model.clone(),
            prompt: prompt.into(),
            images: Vec::new(),
            projector_use_gpu: false,
            max_tokens,
            prior_tokens: vec![],
            sampling: Default::default(),
            grammar: None,
            control,
            scheduling: SchedulingMetadata::default(),
            prefill_chunk_tokens: 32,
        }
    }

    struct DemotableLoader {
        point: OperatingPoint,
    }

    impl ModelLoader for DemotableLoader {
        fn load(
            &self,
            _model: &ModelRecord,
            _config: ResidencyConfig,
            _device_id: Option<&str>,
            _admit: AdmitLoad<'_>,
        ) -> Result<(Arc<dyn InferenceEngine>, OperatingPoint), Error> {
            Ok((Arc::new(DemotableEngine), self.point))
        }
    }
    impl ModelLoader for FreeMemoryLoader {
        fn load(
            &self,
            _model: &ModelRecord,
            _config: ResidencyConfig,
            _device_id: Option<&str>,
            _admit: AdmitLoad<'_>,
        ) -> Result<(Arc<dyn InferenceEngine>, OperatingPoint), Error> {
            unreachable!("free-memory selection test does not load the model")
        }

        fn free_accelerator_bytes(&self) -> Option<u64> {
            Some(self.free_bytes)
        }
    }

    impl ModelLoader for FixtureLoader {
        fn load(
            &self,
            model: &ModelRecord,
            _config: ResidencyConfig,
            _device_id: Option<&str>,
            _admit: AdmitLoad<'_>,
        ) -> Result<(Arc<dyn InferenceEngine>, OperatingPoint), Error> {
            if self
                .failures
                .lock()
                .iter()
                .any(|revision| revision == &model.revision)
            {
                return Err(Error::State("injected load failure".into()));
            }
            let engine: Arc<dyn InferenceEngine> = match &self.blocker {
                Some((entered, release)) if model.revision == "slow" => Arc::new(BlockingEngine {
                    entered: entered.clone(),
                    release: release.clone(),
                }),
                _ => Arc::new(DeterministicEngine),
            };
            Ok((engine, self.point))
        }
    }

    fn config(capacity: u64) -> ResidencyConfig {
        ResidencyConfig {
            device_bytes: capacity,
            host_bytes: capacity,
            storage_bytes: capacity,
            context_reserve_bytes: 1,
            n_ctx: 128,
            slots: 1,
            publication_interval_tokens: 32,
            gpu_layers: 1,
            require_competent: true,
        }
    }

    #[test]
    fn accelerator_allocations_distinguish_empty_residency_from_contention() {
        let engine = ResidentEngine::with_loader(
            config(1_000),
            Arc::new(FreeMemoryLoader { free_bytes: 800 }),
        );
        assert!(engine.accelerator_allocations().unwrap().is_empty());
        let guard = engine.state.lock();
        assert_eq!(
            engine.accelerator_allocations(),
            Err(TelemetryUnavailable::Busy)
        );
        drop(guard);
        assert!(engine.accelerator_allocations().unwrap().is_empty());
    }

    struct PublishingLoader(Arc<CacheResidency>);

    struct PublishingEngine {
        // Like the mapped physical manager, the cache owner keeps the publisher alive.
        _publisher: Mutex<Box<dyn FnMut(DeviceResidencyBytes) + Send>>,
    }

    impl InferenceEngine for PublishingEngine {
        fn start_session(
            &self,
            request: EngineRequest,
        ) -> Result<Box<dyn ExecutionSession>, Error> {
            DeterministicEngine.start_session(request)
        }
    }

    impl ModelLoader for PublishingLoader {
        fn load(
            &self,
            model: &ModelRecord,
            _config: ResidencyConfig,
            _device_id: Option<&str>,
            _admit: AdmitLoad<'_>,
        ) -> Result<(Arc<dyn InferenceEngine>, OperatingPoint), Error> {
            let mut publisher = self.0.publisher();
            let bytes = usize::try_from(model.epoch).unwrap();
            publisher(DeviceResidencyBytes {
                device_active: bytes,
                device_protected: bytes * 2,
                device_warm: bytes * 4,
                device_growth_reserved: bytes * 8,
                device_transition_reserved: bytes * 16,
                device_detached_transfer_reserved: bytes * 32,
            });
            Ok((
                Arc::new(PublishingEngine {
                    _publisher: Mutex::new(publisher),
                }),
                point(model.size_bytes),
            ))
        }
    }

    #[test]
    fn published_residency_follows_cache_lifetime_without_locking_entries() {
        let engine = ResidentEngine::new(config(1_000), None, |totals| {
            Arc::new(PublishingLoader(totals))
        })
        .unwrap();
        let first = model("first", "one", 2, 10);
        let second = model("second", "two", 5, 10);
        let sample = |bytes| DeviceResidency {
            active_bytes: bytes,
            protected_bytes: bytes * 2,
            warm_bytes: bytes * 4,
            growth_reserved_bytes: bytes * 8,
            transition_reserved_bytes: bytes * 16,
            detached_reserved_bytes: bytes * 32,
            context_slots: None,
        };

        assert_eq!(engine.device_residency(), Ok(DeviceResidency::default()));
        let retained = engine.load(&first, None).unwrap();
        engine.prepare_model(&second).unwrap();
        let guard = engine.state.lock();
        assert_eq!(engine.device_residency(), Ok(sample(7)));
        assert_eq!(engine.context_slots(), Err(TelemetryUnavailable::Busy));
        drop(guard);

        engine.retire_model(&second.id, second.epoch);
        assert_eq!(engine.device_residency(), Ok(sample(2)));
        engine.retire_model(&first.id, first.epoch);
        // A caller can still hold an entry after it stops appearing in the inventory.
        assert!(engine.status().is_empty());
        assert_eq!(engine.device_residency(), Ok(sample(2)));
        drop(retained);
        assert_eq!(engine.device_residency(), Ok(DeviceResidency::default()));
    }

    struct TelemetryFixture {
        bytes: u64,
        resident: bool,
        occupancy: AtomicBool,
        busy: Mutex<()>,
    }

    impl InferenceEngine for TelemetryFixture {
        fn start_session(
            &self,
            request: EngineRequest,
        ) -> Result<Box<dyn ExecutionSession>, Error> {
            DeterministicEngine.start_session(request)
        }

        fn accelerator_allocations(
            &self,
        ) -> Result<Vec<cusco_executor::AcceleratorAllocation>, TelemetryUnavailable> {
            let _guard = self.busy.try_lock().ok_or(TelemetryUnavailable::Busy)?;
            Ok(vec![cusco_executor::AcceleratorAllocation {
                device_id: "same-gpu".into(),
                weights_bytes: self.bytes,
                context_bytes: self.bytes * 2,
                compute_bytes: self.bytes * 3,
            }])
        }

        fn context_slots(&self) -> Result<Option<ContextSlotOccupancy>, TelemetryUnavailable> {
            let _guard = self.busy.try_lock().ok_or(TelemetryUnavailable::Busy)?;
            Ok(self
                .occupancy
                .load(Ordering::Acquire)
                .then_some(ContextSlotOccupancy {
                    used: self.bytes,
                    total: self.bytes * 10,
                }))
        }

        fn kv_slots(&self) -> Vec<KvSlotStatus> {
            if !self.resident {
                return vec![KvSlotStatus::Snapshot];
            }
            let pages = self
                .busy
                .try_lock()
                .ok_or(TelemetryUnavailable::Busy)
                .map(|_guard| cusco_executor::ResidentKvStats {
                    page_size: 256,
                    capacity_pages: 10,
                    used_pages: 3,
                    peak_pages: 4,
                    shared_pages: 1,
                    mapped_decodes: 2,
                    bytes_per_page: 1024,
                    active_pages: 2,
                });
            vec![KvSlotStatus::resident(pages)]
        }
    }

    struct TelemetryLoader([Arc<TelemetryFixture>; 2]);

    impl ModelLoader for TelemetryLoader {
        fn load(
            &self,
            model: &ModelRecord,
            _config: ResidencyConfig,
            _device_id: Option<&str>,
            _admit: AdmitLoad<'_>,
        ) -> Result<(Arc<dyn InferenceEngine>, OperatingPoint), Error> {
            let engine = if model.id == "first" {
                &self.0[0]
            } else {
                &self.0[1]
            };
            Ok((engine.clone(), point(model.size_bytes)))
        }
    }

    #[test]
    fn telemetry_includes_draining_entries_and_requires_complete_samples() {
        let fixtures = [(2, false), (5, true)].map(|(bytes, resident)| {
            Arc::new(TelemetryFixture {
                bytes,
                resident,
                occupancy: AtomicBool::new(true),
                busy: Mutex::new(()),
            })
        });
        let engine =
            ResidentEngine::with_loader(config(1_000), Arc::new(TelemetryLoader(fixtures.clone())));
        let first = model("first", "one", 1, 10);
        let second = model("second", "two", 1, 10);
        engine.prepare_model(&first).unwrap();
        let draining = engine
            .start_session(test_request(
                &second,
                "prompt",
                1,
                Arc::new(RequestControl::new()),
            ))
            .unwrap();
        engine.retire_model(&second.id, second.epoch);
        assert!(
            engine
                .status()
                .iter()
                .any(|entry| entry.id == second.id && entry.retiring)
        );

        let mut allocations = engine.accelerator_allocations().unwrap();
        allocations.sort_unstable_by_key(|sample| sample.weights_bytes);
        assert_eq!(
            allocations
                .iter()
                .map(|sample| (
                    sample.device_id.as_str(),
                    sample.weights_bytes,
                    sample.context_bytes,
                    sample.compute_bytes,
                ))
                .collect::<Vec<_>>(),
            [("same-gpu", 2, 4, 6), ("same-gpu", 5, 10, 15)],
        );
        assert_eq!(
            engine.context_slots(),
            Ok(Some(ContextSlotOccupancy { used: 7, total: 70 })),
        );
        fixtures[1].occupancy.store(false, Ordering::Release);
        assert_eq!(engine.context_slots(), Ok(None));

        let models = || engine.residency_status().unwrap()["models"].clone();
        let available = models();
        assert_eq!(
            available[0]["kv_slots"][0],
            serde_json::json!({"mode": "snapshot"})
        );
        let resident = &available[1]["kv_slots"][0];
        assert_eq!(resident["mode"], "resident");
        assert_eq!(resident["pages"]["used_pages"], 3);
        assert!(resident.get("pages_unavailable_reason").is_none());

        let busy = fixtures[1].busy.lock();
        assert_eq!(
            models()[1]["kv_slots"][0],
            serde_json::json!({"mode": "resident", "pages_unavailable_reason": "busy"})
        );
        assert_eq!(
            engine.accelerator_allocations(),
            Err(TelemetryUnavailable::Busy)
        );
        assert_eq!(engine.context_slots(), Err(TelemetryUnavailable::Busy));
        drop(busy);
        drop(draining);
        assert_eq!(engine.accelerator_allocations().unwrap().len(), 1);
        assert_eq!(
            engine.context_slots(),
            Ok(Some(ContextSlotOccupancy { used: 2, total: 20 })),
        );
    }

    #[test]
    fn estimate_caps_gpu_layers_to_current_free_accelerator_memory() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let mut residency = config(30 * GIB);
        residency.device_bytes = 10 * GIB;
        residency.context_reserve_bytes = 4 * GIB;
        residency.gpu_layers = 99;
        residency.require_competent = false;
        let engine = ResidentEngine::with_loader(
            residency,
            Arc::new(FreeMemoryLoader {
                free_bytes: 5 * GIB,
            }),
        );
        let model = ModelRecord {
            id: "large".into(),
            revision: "r".into(),
            path: PathBuf::from("/model.gguf"),
            sha256: "abc".into(),
            aliases: vec![],
            family: "qwen35moe".into(),
            size_bytes: 20 * GIB,
            block_count: 40,
            epoch: 1,
            projector: None,
        };

        let point = engine
            .estimate(&model, engine.automatic_config().0)
            .unwrap();

        assert_eq!(point.gpu_layers, 1);
        assert!(point.device_bytes <= 5 * GIB);
    }

    fn point(bytes: u64) -> OperatingPoint {
        OperatingPoint {
            model_bytes: bytes,
            context_bytes: 1,
            device_bytes: bytes,
            host_bytes: 0,
            gpu_layers: 1,
            model_layers: 1,
            competent: true,
        }
    }

    fn model(id: &str, revision: &str, epoch: u64, bytes: u64) -> ModelRecord {
        ModelRecord {
            id: id.into(),
            revision: revision.into(),
            path: PathBuf::from("mock://deterministic"),
            sha256: revision.into(),
            aliases: vec![],
            family: "gemma4".into(),
            size_bytes: bytes,
            block_count: 1,
            epoch,
            projector: None,
        }
    }

    #[derive(Default)]
    struct PolicyLoader {
        devices: Mutex<Vec<AcceleratorMemory>>,
        loads: Mutex<Vec<(String, ResidencyConfig)>>,
        /// Revisions whose native load fails.
        failures: Mutex<Vec<String>>,
        /// Holds the native load of revision `slow` between two barriers.
        blocker: Option<(Arc<Barrier>, Arc<Barrier>)>,
        /// Load engines whose idle contexts can be spilled.
        demotable: bool,
        measured: Mutex<HashMap<String, OperatingPoint>>,
        /// Extra device bytes measured per slot after the model is opened.
        measured_device_per_slot: u64,
        check_admission: bool,
        spill_blocker: Option<(Arc<Barrier>, Arc<Barrier>)>,
    }

    impl ModelLoader for PolicyLoader {
        fn load(
            &self,
            model: &ModelRecord,
            config: ResidencyConfig,
            device_id: Option<&str>,
            admit: AdmitLoad<'_>,
        ) -> Result<(Arc<dyn InferenceEngine>, OperatingPoint), Error> {
            let device_id = device_id.expect("policy placement must bind a device");
            self.loads.lock().push((device_id.into(), config));
            if let Some((entered, release)) = &self.blocker
                && model.revision == "slow"
            {
                entered.wait();
                release.wait();
            }
            if self.failures.lock().contains(&model.revision) {
                return Err(Error::State("injected load failure".into()));
            }
            let engine: Arc<dyn InferenceEngine> = if model.revision == "no-mapping" {
                Arc::new(DeterministicEngine)
            } else if let Some((entered, release)) = &self.spill_blocker
                && model.revision == "spill-blocked"
            {
                Arc::new(BlockingSpillEngine(entered.clone(), release.clone()))
            } else if self.demotable {
                Arc::new(DemotableEngine)
            } else {
                MappedEngine::open_at_epoch_with_spill(
                    &model.path,
                    config.n_ctx,
                    0,
                    config.device_bytes as usize,
                    config.host_bytes as usize,
                    ModelEpoch(model.epoch),
                    None,
                    0,
                    config.publication_interval_tokens,
                )?
            };
            let mut measured = point(model.size_bytes);
            if config.gpu_layers == 0 {
                measured.gpu_layers = 0;
                measured.device_bytes = 0;
                measured.competent = false;
            }
            let mut measured = self
                .measured
                .lock()
                .get(&model.revision)
                .copied()
                .unwrap_or(measured);
            measured.device_bytes += self.measured_device_per_slot * u64::from(config.slots);
            if self.check_admission {
                admit(measured)?;
            }
            Ok((engine, measured))
        }

        fn accelerator_memory(&self) -> Vec<AcceleratorMemory> {
            self.devices.lock().clone()
        }
    }

    fn policy_device(device_id: &str, name: &str, free_bytes: u64) -> AcceleratorMemory {
        AcceleratorMemory {
            device_id: device_id.into(),
            name: name.into(),
            total_bytes: 1000,
            free_bytes,
            cuda_compute_capability: None,
        }
    }

    struct DefaultCudaLoader {
        inventory: Vec<AcceleratorMemory>,
        loads: Mutex<Vec<(Option<String>, ResidencyConfig)>>,
        engine: Arc<dyn InferenceEngine>,
    }

    impl ModelLoader for DefaultCudaLoader {
        fn load(
            &self,
            model: &ModelRecord,
            config: ResidencyConfig,
            device_id: Option<&str>,
            admit: AdmitLoad<'_>,
        ) -> Result<(Arc<dyn InferenceEngine>, OperatingPoint), Error> {
            self.loads
                .lock()
                .push((device_id.map(str::to_owned), config));
            let mut measured = point(model.size_bytes);
            if config.gpu_layers == 0 {
                measured.device_bytes = 0;
                measured.gpu_layers = 0;
                measured.competent = false;
            }
            admit(measured)?;
            Ok((self.engine.clone(), measured))
        }

        fn accelerator_memory(&self) -> Vec<AcceleratorMemory> {
            self.inventory.clone()
        }

        fn free_accelerator_bytes(&self) -> Option<u64> {
            Some(1_000)
        }
    }

    fn cuda_device(id: &str, capability: (u32, u32), free_bytes: u64) -> AcceleratorMemory {
        AcceleratorMemory {
            cuda_compute_capability: Some(capability),
            ..policy_device(id, "CUDA", free_bytes)
        }
    }

    #[test]
    fn default_cuda_placement_never_routes_offload_to_unsupported_devices() {
        let old = cuda_device("old", (6, 0), 1_000);
        let unknown = cuda_device("unknown", (0, 0), 999);
        let boundary = cuda_device("boundary", (6, 1), 300);
        let modern = cuda_device("modern", (8, 0), 200);
        for (inventory, layers, expected) in [
            (
                vec![
                    old.clone(),
                    unknown.clone(),
                    boundary.clone(),
                    modern.clone(),
                ],
                1,
                (Some("boundary"), 1, 300),
            ),
            (
                vec![old.clone(), modern.clone()],
                1,
                (Some("modern"), 1, 200),
            ),
            (
                vec![old.clone(), policy_device("other", "Non-CUDA", 250)],
                1,
                (Some("other"), 1, 250),
            ),
            (vec![old.clone(), unknown], 1, (None, 0, 1_000)),
            (vec![boundary, modern.clone()], 1, (None, 1, 1_000)),
            (vec![old.clone()], 0, (None, 0, 1_000)),
            (vec![old.clone(), modern], -1, (None, 0, 1_000)),
            (vec![old], -1, (None, 0, 1_000)),
        ] {
            let loader = Arc::new(DefaultCudaLoader {
                inventory,
                loads: Mutex::new(Vec::new()),
                engine: Arc::new(DeterministicEngine),
            });
            let engine = ResidentEngine::with_loader(
                ResidencyConfig {
                    gpu_layers: layers,
                    require_competent: false,
                    ..config(1_000)
                },
                loader.clone(),
            );
            engine.load(&model("model", "r", 1, 100), None).unwrap();
            let loads = loader.loads.lock();
            assert_eq!(loads.len(), 1);
            let (device, config) = &loads[0];
            assert_eq!(
                (device.as_deref(), config.gpu_layers, config.device_bytes),
                expected
            );
        }
    }

    #[test]
    fn cpu_text_projection_requires_one_supported_visible_gpu() {
        struct RecordingEngine(Mutex<Vec<bool>>);

        impl InferenceEngine for RecordingEngine {
            fn start_session(
                &self,
                request: EngineRequest,
            ) -> Result<Box<dyn ExecutionSession>, Error> {
                self.0.lock().push(request.projector_use_gpu);
                DeterministicEngine.start_session(request)
            }
        }

        let old = cuda_device("old", (6, 0), 1_000);
        let boundary = cuda_device("boundary", (6, 1), 1_000);
        for (inventory, prefers_gpu, expected) in [
            (vec![], true, false),
            (vec![old.clone()], true, false),
            (vec![cuda_device("unknown", (0, 0), 1_000)], true, false),
            (vec![boundary.clone(), old], true, false),
            (vec![boundary.clone()], false, false),
            (vec![boundary], true, true),
        ] {
            let recorder = Arc::new(RecordingEngine(Mutex::new(Vec::new())));
            let loader = Arc::new(DefaultCudaLoader {
                inventory,
                loads: Mutex::new(Vec::new()),
                engine: recorder.clone(),
            });
            let engine = ResidentEngine::with_loader(
                ResidencyConfig {
                    gpu_layers: 0,
                    require_competent: false,
                    ..config(1_000)
                },
                loader,
            );
            let record = model("vision-model", "r", 1, 100);
            let mut request = test_request(&record, "test", 1, Arc::new(RequestControl::new()));
            request.projector_use_gpu = prefers_gpu;
            engine.start_session_on_slot(request, 0).unwrap();
            assert_eq!(recorder.0.lock().as_slice(), &[expected]);
        }
    }

    #[test]
    fn unbound_projector_honors_configured_gpu_policy() {
        let engine = policy_engine(Arc::new(PolicyLoader::default()));
        let device = |id, name| AcceleratorMemory {
            cuda_compute_capability: Some((6, 1)),
            ..policy_device(id, name, 1_000)
        };
        let disabled = device("0000:00:00.0", "disabled");
        assert!(!engine.unbound_projector_can_use_gpu("gemma-vision", &[disabled]));
        let preferred = device("0000:01:00.0", "preferred");
        assert!(
            !engine.unbound_projector_can_use_gpu("denied-model", std::slice::from_ref(&preferred))
        );
        assert!(engine.unbound_projector_can_use_gpu("gemma-vision", &[preferred]));
    }

    fn policy_engine(loader: Arc<PolicyLoader>) -> Arc<ResidentEngine> {
        let daemon: crate::DaemonConfig = serde_yaml::from_str(
            r#"
version: 1
paths: {database: db, models: models, spill: spill, user_models: local, user_config: user.yaml}
execution: {device_capacity: "1000 B", host_capacity: "1000 B", storage_capacity: "1000 B", context_reserve: "16 B", context_tokens: 128}
gpu_groups:
  preferred: {match: {pci_id: "0000:01:00.0"}}
  alternate: {match: {name: "Tesla PG500-*"}}
  disabled: {match: {name: "disabled"}}
gpu_overrides:
  - group: alternate
    execution: {context_tokens: 64, gpu_layers: 1}
    models: {deny: ["restricted"]}
  - group: preferred
    device_capacity: "200 B"
    execution: {context_tokens: 256, publication_interval_tokens: 7, gpu_layers: 1}
    models: {allow: ["gemma-*"]}
  - {group: disabled, enabled: false}
"#,
        )
        .unwrap();
        let mut base = config(1000);
        base.context_reserve_bytes = 16;
        let mut engine = ResidentEngine::with_loader(base, loader);
        Arc::get_mut(&mut engine).unwrap().policy = daemon.gpu_policy();
        engine
    }

    fn policy_override<'a>(
        engine: &'a mut Arc<ResidentEngine>,
        group: &str,
    ) -> &'a mut crate::gpu_policy::GpuOverride {
        Arc::get_mut(engine)
            .unwrap()
            .policy
            .as_mut()
            .unwrap()
            .overrides
            .iter_mut()
            .find(|rule| rule.group == group)
            .unwrap()
    }

    #[test]
    fn configured_cuda_placement_cannot_enable_a_card_below_the_floor() {
        const PREFERRED: &str = "0000:01:00.0";
        const ALTERNATE: &str = "0000:02:00.0";
        let old = AcceleratorMemory {
            cuda_compute_capability: Some((6, 0)),
            ..policy_device(PREFERRED, "preferred", 1_000)
        };
        let boundary = AcceleratorMemory {
            cuda_compute_capability: Some((6, 1)),
            ..policy_device(ALTERNATE, "Tesla PG500-B", 150)
        };
        let loader = Arc::new(PolicyLoader::default());
        *loader.devices.lock() = vec![old.clone()];
        let mut engine = policy_engine(loader.clone());
        policy_override(&mut engine, "preferred").enabled = Some(true);
        let record = model("gemma-floor", "no-mapping", 1, 100);

        assert!(matches!(
            engine.gpu_placement(&old),
            GpuPlacement::Effective(policy) if !policy.enabled && policy.matched_groups.is_empty()
        ));
        assert!(engine.load(&record, None).is_err());
        assert!(loader.loads.lock().is_empty());

        *loader.devices.lock() = vec![old, boundary];
        engine.load(&record, None).unwrap();
        assert_eq!(loader.loads.lock()[0].0, ALTERNATE);
    }

    #[test]
    fn canonical_placement_pins_its_effective_slots_across_eviction() {
        let loader = Arc::new(PolicyLoader::default());
        *loader.devices.lock() = vec![
            policy_device("0000:02:00.0", "Tesla PG500-B", 1000),
            policy_device("0000:01:00.0", "preferred", 1000),
        ];
        let mut engine = policy_engine(loader.clone());
        policy_override(&mut engine, "alternate").model_overrides =
            serde_yaml::from_str("- match: gemma-*\n  execution: {slots: 2}\n").unwrap();
        let mut record = model("gemma-pool", "r", 1, 100);
        record.aliases.push("unmatched-alias".into());

        let control = RequestControl::new();
        assert_eq!(engine.execution_slots(&record, &control).unwrap(), 2);
        let status = &engine.status()[0];
        assert_eq!(status.slots, 2);
        assert_eq!(status.context_tokens, Some(64));
        assert_eq!(status.operating_point.model_bytes, 100);
        assert_eq!(status.operating_point.context_bytes, 16);
        assert_eq!(engine.metrics().storage_bytes, 16);
        assert_eq!(loader.loads.lock()[0].1.slots, 2);
        let key = (record.id.clone(), record.epoch);
        drop(engine.state.lock().entries.remove(&key));
        // Do not silently reduce a two-lane scheduler group to the other
        // card's one-slot configuration when the original card disappears.
        loader.devices.lock().remove(0);
        assert_eq!(engine.execution_slots(&record, &control).unwrap(), 2);
        assert!(engine.prepare_model(&record).is_err());
        assert_eq!(loader.loads.lock().len(), 1);
    }

    #[test]
    fn policy_fits_the_largest_pool_across_device_host_and_storage() {
        for resource in ["device", "host", "storage"] {
            let loader = Arc::new(PolicyLoader::default());
            let free = if resource == "device" { 125 } else { 1000 };
            *loader.devices.lock() = vec![policy_device("0000:02:00.0", "Tesla PG500-B", free)];
            let mut engine = policy_engine(loader.clone());
            let base = &mut Arc::get_mut(&mut engine).unwrap().config;
            if resource == "host" {
                base.host_bytes = 119;
            } else if resource == "storage" {
                base.storage_bytes = 23;
            }
            policy_override(&mut engine, "alternate").model_overrides =
                serde_yaml::from_str("- match: gemma-*\n  execution: {slots: 4294967295}\n")
                    .unwrap();
            let record = model("gemma-fit", "no-mapping", 1, 100);
            assert_eq!(
                engine
                    .execution_slots(&record, &RequestControl::new())
                    .unwrap(),
                2,
                "{resource}",
            );
            let loads = loader.loads.lock();
            assert_eq!(loads.len(), 1);
            assert_eq!(loads[0].1.slots, 2);
            assert_eq!(loads[0].1.n_ctx, 64);
        }
    }

    #[test]
    fn policy_retries_only_measured_capacity_and_pins_the_reduced_pool() {
        for (check_admission, deployed_storage) in [(false, false), (true, false), (true, true)] {
            const MIB: u64 = 1024 * 1024;
            const DEVICE: &str = "0000:2d:00.0";
            let daemon: crate::DaemonConfig = serde_yaml::from_str(
                r#"
version: 1
paths: {database: db, models: models, spill: spill, user_models: local, user_config: user.yaml}
execution:
  device_capacity: 30 GiB
  host_capacity: 42 GiB
  storage_capacity: 10 GiB
  context_reserve: 4 GiB
  context_tokens: 32768
  gpu_layers: 99
  require_competent: true
gpu_groups:
  sizing: {match: {pci_id: "0000:2d:00.0"}}
gpu_overrides:
  - group: sizing
    device_capacity: "28000 MiB"
    model_overrides:
      - match: "hf://*gemma-4-E2B-*-Q3_K_M.*"
        execution: {slots: 3}
"#,
            )
            .unwrap();
            let loader = Arc::new(PolicyLoader {
                measured_device_per_slot: 8000 * MIB,
                check_admission,
                ..PolicyLoader::default()
            });
            *loader.devices.lock() = vec![AcceleratorMemory {
                total_bytes: 30000 * MIB,
                ..policy_device(DEVICE, "Tesla PG500-B", 28000 * MIB)
            }];
            let mut base = daemon.residency_config();
            if !deployed_storage {
                // Isolate measured device capacity from the snapshot budget.
                base.storage_bytes = 40000 * MIB;
            }
            let mut engine = ResidentEngine::with_loader(base, loader.clone());
            Arc::get_mut(&mut engine).unwrap().policy = daemon.gpu_policy();
            let mut record = model(
                "hf://unsloth/gemma-4-E2B-it-GGUF/gemma-4-E2B-it-Q3_K_M.gguf",
                "no-mapping",
                1,
                if deployed_storage {
                    10400 * MIB
                } else {
                    4000 * MIB
                },
            );
            let control = RequestControl::new();
            if deployed_storage {
                // The 10 GiB budget fits two 4 GiB snapshots but not three.
                // The GGUF exceeds the whole snapshot budget and still loads.
                assert_eq!(engine.execution_slots(&record, &control).unwrap(), 2);
                assert_eq!(engine.metrics().storage_bytes, 8192 * MIB);
                let loads = loader.loads.lock();
                assert_eq!(loads.len(), 1);
                assert_eq!(loads[0].1.slots, 2);
                assert_eq!(loads[0].1.n_ctx, 32768);
                continue;
            }

            loader.failures.lock().push(record.revision.clone());
            assert!(
                engine
                    .prepare_model(&record)
                    .unwrap_err()
                    .to_string()
                    .contains("injected")
            );
            assert_eq!(loader.loads.lock().len(), 1);
            loader.failures.lock().clear();
            assert_eq!(engine.execution_slots(&record, &control).unwrap(), 2);
            let key = (record.id.clone(), record.epoch);
            drop(engine.state.lock().entries.remove(&key));
            engine.prepare_model(&record).unwrap();
            assert_eq!(engine.status()[0].context_tokens, Some(32768));
            drop(engine.state.lock().entries.remove(&key));

            // Estimates still fit two slots, but only one measured slot fits.
            // An existing epoch must fail rather than renumber its lanes.
            loader.devices.lock()[0].free_bytes = 18000 * MIB;
            assert!(
                engine
                    .prepare_model(&record)
                    .unwrap_err()
                    .to_string()
                    .contains("exceeds device residency capacity")
            );
            assert_eq!(engine.execution_slots(&record, &control).unwrap(), 2);
            assert_eq!(loader.loads.lock().len(), 5);
            assert!(engine.state.lock().reservations.is_empty());
            record.epoch += 1;
            assert_eq!(engine.execution_slots(&record, &control).unwrap(), 1);
            let slots: Vec<_> = loader
                .loads
                .lock()
                .iter()
                .map(|(_, config)| config.slots)
                .collect();
            assert_eq!(slots, [3, 3, 2, 2, 2, 3, 2, 1]);
        }
    }

    #[test]
    fn policy_prefers_the_card_with_most_room_and_passes_effective_settings() {
        let loader = Arc::new(PolicyLoader::default());
        *loader.devices.lock() = vec![
            policy_device("0000:00:00.0", "disabled", 1000),
            policy_device("0000:02:00.0", "Tesla PG500-B", 1000),
            policy_device("0000:01:00.0", "Tesla PG500-A", 1000),
        ];
        let engine = policy_engine(loader.clone());
        let first = model("gemma-first", "a", 1, 100);
        engine.prepare_model(&first).unwrap();
        engine.prepare_model(&first).unwrap();
        // Another process now uses most of the first card.
        loader.devices.lock()[1].free_bytes = 150;
        engine
            .prepare_model(&model("gemma-other", "b", 2, 100))
            .unwrap();

        let loads = loader.loads.lock();
        assert_eq!(loads.len(), 2);
        assert_eq!(loads[0].0, "0000:02:00.0");
        assert_eq!(loads[0].1.n_ctx, 64);
        assert_eq!(loads[0].1.context_reserve_bytes, 8);
        assert_eq!(loads[1].0, "0000:01:00.0");
        assert_eq!(loads[1].1.n_ctx, 256);
        assert_eq!(loads[1].1.publication_interval_tokens, 7);
        assert_eq!(loads[1].1.context_reserve_bytes, 32);
    }

    #[test]
    fn policy_context_window_applies_to_preparation_on_a_reused_resident() {
        let loader = Arc::new(PolicyLoader::default());
        *loader.devices.lock() = vec![policy_device("0000:02:00.0", "Tesla PG500-B", 1000)];
        let engine = policy_engine(loader.clone());
        let record = model("gemma-first", "a", 1, 100);
        engine.prepare_model(&record).unwrap();
        let mut request = test_request(&record, "x", 2, Arc::new(RequestControl::new()));
        request.prior_tokens = vec![1; 63];
        let mut session = engine.start_session(request).unwrap();
        let Err(error) = session.step() else {
            panic!("preparation accepted a request over the effective context window");
        };
        assert!(
            error
                .to_string()
                .contains("request exceeds model context capacity")
        );
        assert_eq!(loader.loads.lock().len(), 1);
    }

    #[test]
    fn policy_counts_retiring_sessions_on_their_original_gpu() {
        let loader = Arc::new(PolicyLoader::default());
        *loader.devices.lock() = vec![policy_device("0000:01:00.0", "preferred", 1000)];
        let engine = policy_engine(loader.clone());
        let first = model("gemma-first", "a", 1, 100);
        let next = model("gemma-first", "b", 2, 100);
        let session = engine
            .start_session(test_request(
                &first,
                "prompt",
                1,
                Arc::new(RequestControl::new()),
            ))
            .unwrap();
        engine.retire_model(&first.id, first.epoch);
        assert!(engine.status()[0].retiring);
        assert!(
            engine
                .prepare_model(&next)
                .unwrap_err()
                .to_string()
                .contains("sufficient")
        );
        assert_eq!(loader.loads.lock().len(), 1);
        drop(session);
        engine.prepare_model(&next).unwrap();
        assert_eq!(loader.loads.lock().len(), 2);
        assert_eq!(engine.status()[0].epoch, 2);
    }

    #[test]
    fn policy_does_not_use_aliases_or_admit_beyond_device_free_memory() {
        let loader = Arc::new(PolicyLoader::default());
        *loader.devices.lock() = vec![
            policy_device("0000:01:00.0", "preferred", 130),
            policy_device("0000:02:00.0", "Tesla PG500-B", 0),
        ];
        let engine = policy_engine(loader.clone());
        let mut denied = model("restricted", "a", 1, 100);
        denied.aliases.push("gemma-allowed".into());
        assert!(
            engine
                .prepare_model(&denied)
                .unwrap_err()
                .to_string()
                .contains("under placement policy")
        );
        assert!(
            engine
                .prepare_model(&model("gemma-first", "b", 2, 100))
                .unwrap_err()
                .to_string()
                .contains("sufficient")
        );
        assert!(loader.loads.lock().is_empty());
    }

    #[test]
    fn policy_budgets_each_card_independently_of_the_base_capacity() {
        let loader = Arc::new(PolicyLoader::default());
        *loader.devices.lock() = vec![
            policy_device("0000:01:00.0", "preferred", 1000),
            policy_device("0000:02:00.0", "Tesla PG500-B", 1000),
        ];
        let mut engine = policy_engine(loader.clone());
        // The base capacity is the default cap of a card without an override,
        // not a total across cards; the preferred card's own cap exceeds it.
        Arc::get_mut(&mut engine).unwrap().config.device_bytes = 150;
        let control = Arc::new(RequestControl::new());
        let first = model("gemma-first", "a", 1, 100);
        let second = model("gemma-other", "b", 2, 100);
        let _first = engine
            .start_session(test_request(&first, "prompt", 1, control.clone()))
            .unwrap();
        let _second = engine
            .start_session(test_request(&second, "prompt", 1, control))
            .unwrap();
        let devices = engine
            .status()
            .into_iter()
            .map(|status| status.device_id.unwrap())
            .collect::<Vec<_>>();
        assert_eq!(devices, ["0000:01:00.0", "0000:02:00.0"]);
        assert!(
            engine
                .prepare_model(&model("gemma-third", "c", 3, 100))
                .unwrap_err()
                .to_string()
                .contains("sufficient")
        );
        assert_eq!(loader.loads.lock().len(), 2);
    }

    #[test]
    fn policy_load_runs_without_the_residency_lock() {
        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let loader = Arc::new(PolicyLoader {
            blocker: Some((entered.clone(), release.clone())),
            ..PolicyLoader::default()
        });
        *loader.devices.lock() = vec![policy_device("0000:02:00.0", "Tesla PG500-B", 1000)];
        let engine = policy_engine(loader.clone());
        let resident = model("gemma-first", "a", 1, 100);
        let mut session = engine
            .start_session(test_request(
                &resident,
                "prompt",
                2,
                Arc::new(RequestControl::new()),
            ))
            .unwrap();
        let worker = {
            let engine = engine.clone();
            thread::spawn(move || engine.prepare_model(&model("gemma-slow", "slow", 2, 100)))
        };
        entered.wait();
        assert!(
            engine.state.try_lock().is_some(),
            "a policy load held the residency lock across the native load"
        );
        // Another resident model keeps executing, and status stays available.
        session.step().unwrap();
        assert_eq!(engine.status().len(), 1);
        release.wait();
        worker.join().unwrap().unwrap();
        assert_eq!(engine.status().len(), 2);
    }

    #[test]
    fn policy_reservations_keep_concurrent_loads_from_sharing_a_card() {
        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let loader = Arc::new(PolicyLoader {
            blocker: Some((entered.clone(), release.clone())),
            ..PolicyLoader::default()
        });
        *loader.devices.lock() = vec![policy_device("0000:01:00.0", "preferred", 1000)];
        let engine = policy_engine(loader.clone());
        let slow = model("gemma-slow", "slow", 1, 100);
        let loading = {
            let engine = engine.clone();
            let slow = slow.clone();
            thread::spawn(move || engine.prepare_model(&slow))
        };
        entered.wait();
        // The in-flight load's reservation already holds the card's budget.
        assert!(
            engine
                .prepare_model(&model("gemma-other", "b", 2, 100))
                .unwrap_err()
                .to_string()
                .contains("sufficient")
        );
        // A second request for the same epoch waits for, then reuses, the load.
        let waiting = {
            let engine = engine.clone();
            thread::spawn(move || engine.prepare_model(&slow))
        };
        release.wait();
        loading.join().unwrap().unwrap();
        waiting.join().unwrap().unwrap();
        assert_eq!(loader.loads.lock().len(), 1);
        assert_eq!(engine.status().len(), 1);
    }

    #[test]
    fn policy_rechecks_measured_memory_but_does_not_charge_model_artifacts_to_storage() {
        for resource in ["device", "host", "model"] {
            let entered = Arc::new(Barrier::new(2));
            let release = Arc::new(Barrier::new(2));
            let loader = Arc::new(PolicyLoader {
                blocker: Some((entered.clone(), release.clone())),
                ..PolicyLoader::default()
            });
            *loader.devices.lock() = vec![policy_device("0000:01:00.0", "preferred", 1000)];
            let mut engine = policy_engine(loader.clone());
            let mut measurements = loader.measured.lock();
            for (revision, bytes) in [("slow", 60), ("fast", 50)] {
                let mut measured = point(10);
                match resource {
                    "device" => measured.device_bytes = bytes,
                    "host" => measured.host_bytes = bytes,
                    "model" => measured.model_bytes = bytes,
                    _ => unreachable!(),
                }
                measurements.insert(revision.into(), measured);
            }
            drop(measurements);
            match resource {
                "device" => {
                    policy_override(&mut engine, "preferred").device_capacity =
                        Some(crate::config::ByteSize(100));
                }
                "host" => Arc::get_mut(&mut engine).unwrap().config.host_bytes = 100,
                "model" => Arc::get_mut(&mut engine).unwrap().config.storage_bytes = 40,
                _ => unreachable!(),
            }
            let loading = {
                let engine = engine.clone();
                thread::spawn(move || engine.prepare_model(&model("gemma-slow", "slow", 1, 10)))
            };
            entered.wait();
            let fast = engine.prepare_model(&model("gemma-fast", "fast", 2, 10));
            release.wait();
            let slow = loading.join().unwrap();
            fast.unwrap();
            if resource == "model" {
                slow.unwrap();
                let mut bytes: Vec<_> = engine
                    .status()
                    .iter()
                    .map(|entry| entry.operating_point.model_bytes)
                    .collect();
                bytes.sort_unstable();
                assert_eq!(bytes, [50, 60]);
                assert_eq!(engine.metrics().storage_bytes, 0);
                assert_eq!(engine.metrics().unloads, 0);
                assert!(engine.state.lock().reservations.is_empty());
                continue;
            }
            assert!(
                slow.unwrap_err()
                    .to_string()
                    .contains(&format!("exceeds {resource} residency capacity")),
                "{resource}"
            );
            assert_eq!(engine.status().len(), 1);
            assert_eq!(engine.status()[0].id, "gemma-fast");
            assert_eq!(engine.metrics().load_failures, 1);
            assert!(engine.state.lock().reservations.is_empty());
        }
    }

    #[test]
    fn policy_failed_load_after_eviction_leaves_evicted_models_unloaded() {
        let loader = Arc::new(PolicyLoader::default());
        *loader.devices.lock() = vec![policy_device("0000:01:00.0", "preferred", 1000)];
        loader.failures.lock().push("bad".into());
        let engine = policy_engine(loader.clone());
        let first = model("gemma-first", "a", 1, 100);
        engine.prepare_model(&first).unwrap();
        assert!(
            engine
                .prepare_model(&model("gemma-bad", "bad", 2, 100))
                .unwrap_err()
                .to_string()
                .contains("injected")
        );
        // The idle model was unloaded to free the card before the failed load;
        // it is not restored, but it can be loaded again.
        assert!(engine.status().is_empty());
        assert_eq!(engine.metrics().unloads, 1);
        assert_eq!(engine.metrics().load_failures, 1);
        engine.prepare_model(&first).unwrap();
        assert_eq!(engine.status()[0].id, first.id);
    }

    #[test]
    fn policy_stops_after_an_eviction_that_does_not_free_live_memory() {
        let loader = Arc::new(PolicyLoader::default());
        *loader.devices.lock() = vec![policy_device("0000:02:00.0", "Tesla PG500-B", 1000)];
        let engine = policy_engine(loader.clone());
        engine
            .prepare_model(&model("gemma-a", "a", 1, 100))
            .unwrap();
        engine
            .prepare_model(&model("gemma-b", "b", 2, 100))
            .unwrap();
        // Another process takes the memory that unloading would release.
        loader.devices.lock()[0].free_bytes = 50;
        assert!(
            engine
                .prepare_model(&model("gemma-c", "c", 3, 100))
                .unwrap_err()
                .to_string()
                .contains("sufficient")
        );
        let statuses = engine.status();
        assert_eq!(statuses.len(), 1);
        assert_eq!(statuses[0].id, "gemma-b");
        assert_eq!(engine.metrics().unloads, 1);
    }

    #[test]
    fn policy_does_not_credit_estimates_as_reclaimable_live_memory() {
        let loader = Arc::new(PolicyLoader::default());
        *loader.devices.lock() = vec![policy_device("0000:02:00.0", "Tesla PG500-B", 1000)];
        loader
            .measured
            .lock()
            .insert("small-native".into(), point(10));
        let engine = policy_engine(loader.clone());
        engine
            .prepare_model(&model("gemma-a", "small-native", 1, 100))
            .unwrap();
        engine
            .prepare_model(&model("gemma-b", "small-native", 2, 100))
            .unwrap();
        loader.devices.lock()[0].free_bytes = 60;
        assert!(
            engine
                .prepare_model(&model("gemma-c", "c", 3, 100))
                .is_err()
        );
        assert_eq!(engine.status().len(), 2);
        assert_eq!(engine.metrics().unloads, 0);
    }

    #[test]
    fn policy_does_not_credit_logical_spills_against_the_physical_cap() {
        let loader = Arc::new(PolicyLoader {
            demotable: true,
            ..PolicyLoader::default()
        });
        *loader.devices.lock() = vec![policy_device("0000:01:00.0", "preferred", 1000)];
        let mut engine = policy_engine(loader.clone());
        policy_override(&mut engine, "preferred").device_capacity =
            Some(crate::config::ByteSize(80));
        let first = model("gemma-first", "a", 1, 10);
        engine.prepare_model(&first).unwrap();
        let second = model("gemma-second", "b", 2, 10);
        engine.prepare_model(&second).unwrap();
        assert_eq!(engine.status()[0].id, second.id);
        assert_eq!(engine.status().len(), 1);
        assert_eq!(engine.metrics().context_spills, 0);
        assert_eq!(engine.metrics().unloads, 1);
        assert!(engine.metrics().device_bytes <= 80);
    }

    fn cpu_policy_engine(
        loader: Arc<PolicyLoader>,
        host_bytes: u64,
        storage_bytes: u64,
    ) -> Arc<ResidentEngine> {
        *loader.devices.lock() = vec![policy_device("0000:01:00.0", "preferred", 1000)];
        let mut engine = policy_engine(loader);
        let config = &mut Arc::get_mut(&mut engine).unwrap().config;
        config.require_competent = false;
        config.host_bytes = host_bytes;
        config.storage_bytes = storage_bytes;
        policy_override(&mut engine, "preferred")
            .execution
            .gpu_layers = Some(0);
        engine
    }

    #[test]
    fn policy_placement_and_context_reload_skip_idle_models_with_no_spillable_mapping() {
        let loader = Arc::new(PolicyLoader {
            demotable: true,
            ..PolicyLoader::default()
        });
        let engine = cpu_policy_engine(loader, 125, 1000);
        let first = model("gemma-first", "no-mapping", 1, 10);
        let second = model("gemma-second", "spillable", 2, 10);
        let third = model("gemma-third", "spillable", 3, 10);
        engine.prepare_model(&first).unwrap();
        engine.prepare_model(&second).unwrap();
        engine.prepare_model(&third).unwrap();

        assert_eq!(engine.metrics().context_spills, 1);
        assert_eq!(engine.metrics().unloads, 0);
        assert!(
            !engine
                .status()
                .into_iter()
                .find(|entry| entry.id == second.id)
                .unwrap()
                .context_resident
        );
        let _session = engine
            .start_session(test_request(
                &second,
                "prompt",
                1,
                Arc::new(RequestControl::new()),
            ))
            .unwrap();
        assert_eq!(engine.metrics().context_spills, 2);
        assert_eq!(engine.metrics().context_reloads, 1);
        assert_eq!(engine.metrics().unloads, 0);
        assert!(
            !engine
                .status()
                .into_iter()
                .find(|entry| entry.id == third.id)
                .unwrap()
                .context_resident
        );
    }

    struct BlockingSpillEngine(Arc<Barrier>, Arc<Barrier>);

    impl InferenceEngine for BlockingSpillEngine {
        fn start_session(
            &self,
            request: EngineRequest,
        ) -> Result<Box<dyn ExecutionSession>, Error> {
            DeterministicEngine.start_session(request)
        }

        fn demote_inactive(&self) -> Result<usize, Error> {
            self.0.wait();
            self.1.wait();
            Ok(1)
        }
    }

    #[test]
    fn policy_reserves_pooled_storage_before_spilling_without_the_residency_lock() {
        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let loader = Arc::new(PolicyLoader {
            demotable: true,
            spill_blocker: Some((entered.clone(), release.clone())),
            ..PolicyLoader::default()
        });
        let engine = cpu_policy_engine(loader, 100, 32);
        engine
            .prepare_model(&model("gemma-first", "spill-blocked", 1, 10))
            .unwrap();
        engine
            .prepare_model(&model("gemma-second", "spillable", 2, 10))
            .unwrap();
        let loading = {
            let engine = engine.clone();
            thread::spawn(move || engine.prepare_model(&model("gemma-third", "c", 3, 10)))
        };
        entered.wait();
        let other = engine.prepare_model(&model("gemma-fourth", "d", 4, 30));
        release.wait();
        loading.join().unwrap().unwrap();
        assert!(other.is_err());
        assert_eq!(engine.metrics().context_spills, 1);
        assert_eq!(engine.metrics().unloads, 0);
        assert_eq!(engine.metrics().storage_bytes, 32);
    }

    #[test]
    fn virtual_device_share_does_not_clamp_the_physical_card_budget() {
        let loader = Arc::new(PolicyLoader::default());
        *loader.devices.lock() = vec![
            AcceleratorMemory {
                total_bytes: 120,
                ..policy_device("0000:01:00.0-v0", "preferred", 120)
            },
            AcceleratorMemory {
                total_bytes: 120,
                ..policy_device("0000:01:00.0-v1", "preferred", 120)
            },
        ];
        let engine = policy_engine(loader.clone());
        engine
            .prepare_model(&model("gemma-first", "a", 1, 35))
            .unwrap();
        // The next free sample on both shares reflects the same allocation.
        for device in loader.devices.lock().iter_mut() {
            device.free_bytes = 85;
        }
        engine
            .prepare_model(&model("gemma-second", "b", 2, 35))
            .unwrap();
        assert_eq!(engine.status().len(), 2);
        assert_eq!(engine.metrics().unloads, 0);
    }

    #[test]
    fn policy_budgets_virtual_devices_by_their_physical_card() {
        let loader = Arc::new(PolicyLoader::default());
        *loader.devices.lock() = vec![
            policy_device("0000:01:00.0-v0", "preferred", 1000),
            policy_device("0000:01:00.0-v1", "preferred", 1000),
        ];
        let engine = policy_engine(loader.clone());
        engine
            .prepare_model(&model("gemma-first", "a", 1, 100))
            .unwrap();
        let second = model("gemma-second", "b", 2, 100);
        engine.prepare_model(&second).unwrap();
        // The 200 B cap belongs to the card, not to each virtual device.
        let statuses = engine.status();
        assert_eq!(statuses.len(), 1);
        assert_eq!(statuses[0].id, second.id);
        assert_eq!(engine.metrics().unloads, 1);
    }

    #[test]
    fn policy_does_not_evict_for_an_intrinsically_impossible_offload() {
        let loader = Arc::new(PolicyLoader::default());
        *loader.devices.lock() = vec![policy_device("0000:01:00.0", "preferred", 1000)];
        let engine = policy_engine(loader.clone());
        let first = model("gemma-first", "a", 1, 100);
        let mut impossible = model("gemma-impossible", "b", 2, 100);
        impossible.block_count = 2;
        engine.prepare_model(&first).unwrap();
        assert!(engine.prepare_model(&impossible).is_err());
        assert_eq!(engine.status()[0].id, first.id);
        assert_eq!(engine.metrics().unloads, 0);
    }

    #[test]
    fn policy_prunes_a_host_victim_when_the_mandatory_card_victim_also_frees_host() {
        let loader = Arc::new(PolicyLoader::default());
        *loader.devices.lock() = vec![policy_device("0000:02:00.0", "Tesla PG500-B", 1000)];
        let mut engine = policy_engine(loader.clone());
        Arc::get_mut(&mut engine).unwrap().config.host_bytes = 300;
        policy_override(&mut engine, "alternate")
            .models
            .deny
            .push("gemma-local-*".into());
        let unrelated = model("gemma-other", "a", 1, 100);
        engine.prepare_model(&unrelated).unwrap();
        loader
            .devices
            .lock()
            .push(policy_device("0000:01:00.0", "preferred", 1000));
        engine
            .prepare_model(&model("gemma-local-first", "b", 2, 100))
            .unwrap();
        engine
            .prepare_model(&model("gemma-local-next", "c", 3, 100))
            .unwrap();
        let statuses = engine.status();
        assert_eq!(statuses.len(), 2);
        assert!(statuses.iter().any(|status| status.id == unrelated.id));
        assert_eq!(engine.metrics().unloads, 1);
    }

    #[test]
    fn policy_allows_explicit_zero_but_does_not_fall_back_from_positive_layers() {
        let loader = Arc::new(PolicyLoader::default());
        *loader.devices.lock() = vec![policy_device("0000:01:00.0", "preferred", 0)];
        let mut engine = policy_engine(loader.clone());
        Arc::get_mut(&mut engine).unwrap().config.require_competent = false;
        policy_override(&mut engine, "preferred")
            .execution
            .gpu_layers = Some(0);
        let first = model("gemma-cpu", "a", 1, 100);
        engine.prepare_model(&first).unwrap();
        assert_eq!(loader.loads.lock()[0].1.gpu_layers, 0);
        assert_eq!(engine.metrics().device_bytes, 0);
        loader
            .devices
            .lock()
            .push(policy_device("0000:02:00.0", "Tesla PG500-B", 0));
        assert!(
            engine
                .prepare_model(&model("gemma-no-fallback", "b", 2, 100))
                .is_err()
        );
        assert_eq!(loader.loads.lock().len(), 1);
    }

    struct CapturingLoader {
        gpu_layers: Mutex<Vec<i32>>,
    }

    impl ModelLoader for CapturingLoader {
        fn load(
            &self,
            model: &ModelRecord,
            config: ResidencyConfig,
            _device_id: Option<&str>,
            _admit: AdmitLoad<'_>,
        ) -> Result<(Arc<dyn InferenceEngine>, OperatingPoint), Error> {
            self.gpu_layers.lock().push(config.gpu_layers);
            Ok((
                Arc::new(DeterministicEngine),
                OperatingPoint {
                    model_bytes: model.size_bytes,
                    context_bytes: config.context_reserve_bytes,
                    device_bytes: 0,
                    host_bytes: model
                        .size_bytes
                        .saturating_add(config.context_reserve_bytes),
                    gpu_layers: config.gpu_layers,
                    model_layers: model.block_count as i32,
                    competent: config.gpu_layers == model.block_count as i32,
                },
            ))
        }
    }

    #[test]
    fn selects_largest_conservative_hybrid_layer_count() {
        let mut split = config(200);
        split.device_bytes = 64;
        split.context_reserve_bytes = 10;
        split.gpu_layers = 10;
        split.require_competent = false;
        assert_eq!(
            ResidentEngine::estimate_with(split, 100, 10)
                .unwrap()
                .gpu_layers,
            5
        );

        split.gpu_layers = 3;
        assert_eq!(
            ResidentEngine::estimate_with(split, 100, 10)
                .unwrap()
                .gpu_layers,
            3
        );

        split.device_bytes = 10;
        assert_eq!(
            ResidentEngine::estimate_with(split, 100, 10)
                .unwrap()
                .gpu_layers,
            0
        );
    }

    #[test]
    fn automatic_residency_fits_aggregate_slot_charges_before_loading() {
        let loader = Arc::new(CapturingLoader {
            gpu_layers: Mutex::new(Vec::new()),
        });
        let mut base = config(300);
        base.slots = 2;
        base.context_reserve_bytes = 50;
        base.host_bytes = 199;
        let record = model("pool", "r", 1, 100);
        let host_limited = ResidentEngine::with_loader(base, loader.clone());
        let control = RequestControl::new();
        assert_eq!(host_limited.execution_slots(&record, &control).unwrap(), 1);
        base.host_bytes = 200;
        base.storage_bytes = 99;
        let storage_limited = ResidentEngine::with_loader(base, loader.clone());
        assert_eq!(
            storage_limited.execution_slots(&record, &control).unwrap(),
            1
        );
        assert_eq!(storage_limited.metrics().storage_bytes, 0);
        base.storage_bytes = 100;
        let storage_exact = ResidentEngine::with_loader(base, loader.clone());
        assert_eq!(storage_exact.execution_slots(&record, &control).unwrap(), 2);
        assert_eq!(storage_exact.metrics().storage_bytes, 100);
        base.device_bytes = 200;
        base.storage_bytes = 300;
        let device_limited = ResidentEngine::with_loader(base, loader.clone());
        assert_eq!(
            device_limited.execution_slots(&record, &control).unwrap(),
            1
        );
        assert_eq!(*loader.gpu_layers.lock(), [1, 1, 1, 1]);
        base.device_bytes = 300;
        base.gpu_layers = 0;
        base.require_competent = false;
        base.host_bytes = 199;
        let cpu = ResidentEngine::with_loader(base, loader.clone());
        assert_eq!(cpu.execution_slots(&record, &control).unwrap(), 1);
        assert_eq!(*loader.gpu_layers.lock(), [1, 1, 1, 1, 0]);
        base.gpu_layers = 1;
        base.require_competent = true;
        let estimate = ResidentEngine::estimate_with(base, 100, 1).unwrap();
        assert_eq!((estimate.model_bytes, estimate.context_bytes), (100, 100));
        assert_eq!((estimate.host_bytes, estimate.device_bytes), (200, 200));
        base.context_reserve_bytes = u64::MAX;
        assert!(ResidentEngine::estimate_with(base, 100, 1).is_err());
    }

    #[test]
    fn automatic_measured_capacity_retries_and_preserves_assigned_slots() {
        struct MeasuredLoader {
            available: AtomicU64,
            admit_projection: bool,
            slots: Mutex<Vec<u32>>,
        }

        impl ModelLoader for MeasuredLoader {
            fn load(
                &self,
                model: &ModelRecord,
                config: ResidencyConfig,
                _: Option<&str>,
                admit: AdmitLoad<'_>,
            ) -> Result<(Arc<dyn InferenceEngine>, OperatingPoint), Error> {
                self.slots.lock().push(config.slots);
                let measured = OperatingPoint {
                    device_bytes: model.size_bytes + u64::from(config.slots) * 20,
                    ..point(model.size_bytes)
                };
                if self.admit_projection {
                    admit(measured)?;
                }
                Ok((Arc::new(DeterministicEngine), measured))
            }

            fn free_accelerator_bytes(&self) -> Option<u64> {
                Some(self.available.load(Ordering::Relaxed))
            }
        }

        for admit_projection in [true, false] {
            let loader = Arc::new(MeasuredLoader {
                available: AtomicU64::new(150),
                admit_projection,
                slots: Mutex::new(Vec::new()),
            });
            let base = ResidencyConfig {
                slots: 3,
                ..config(1_000)
            };
            let engine = ResidentEngine::with_loader(base, loader.clone());
            let mut record = model("adaptive", "r", 1, 100);
            let control = RequestControl::new();
            assert_eq!(engine.execution_slots(&record, &control).unwrap(), 2);
            let key = (record.id.clone(), record.epoch);
            drop(engine.state.lock().entries.remove(&key));
            assert_eq!(engine.execution_slots(&record, &control).unwrap(), 2);
            loader.available.store(200, Ordering::Relaxed);
            engine.prepare_model(&record).unwrap();
            assert_eq!(engine.status()[0].slots, 2);
            drop(engine.state.lock().entries.remove(&key));
            loader.available.store(130, Ordering::Relaxed);
            assert!(engine.prepare_model(&record).is_err());
            assert!(engine.state.lock().reservations.is_empty());
            assert_eq!(engine.execution_slots(&record, &control).unwrap(), 2);
            record.epoch += 1;
            assert_eq!(engine.execution_slots(&record, &control).unwrap(), 1);
            assert_eq!(*loader.slots.lock(), [3, 2, 2, 2, 3, 2, 1]);
        }
    }

    #[test]
    fn measured_pool_projection_reserves_slack_before_opening_extra_slots() {
        struct ProjectedLoader {
            projected: Barrier,
            release: Barrier,
        }
        impl ModelLoader for ProjectedLoader {
            fn load(
                &self,
                model: &ModelRecord,
                _: ResidencyConfig,
                _: Option<&str>,
                admit: AdmitLoad<'_>,
            ) -> Result<(Arc<dyn InferenceEngine>, OperatingPoint), Error> {
                let mut measured = point(model.size_bytes);
                if model.id == "first" {
                    measured.host_bytes = 80;
                    admit(measured)?;
                    self.projected.wait();
                    self.release.wait();
                }
                Ok((Arc::new(DeterministicEngine), measured))
            }
        }
        let loader = Arc::new(ProjectedLoader {
            projected: Barrier::new(2),
            release: Barrier::new(2),
        });
        let mut base = config(100);
        base.slots = 2;
        base.context_reserve_bytes = 3;
        let engine = ResidentEngine::with_loader(base, loader.clone());
        let first = {
            let engine = engine.clone();
            thread::spawn(move || engine.prepare_model(&model("first", "r", 1, 10)))
        };
        loader.projected.wait();
        let second = engine.prepare_model(&model("second", "r", 2, 30));
        let smaller = engine.execution_slots(&model("smaller", "r", 3, 15), &RequestControl::new());
        loader.release.wait();
        first.join().unwrap().unwrap();
        assert!(second.is_err());
        assert_eq!(smaller.unwrap(), 1);
        assert_eq!(engine.metrics().host_bytes, 98);
    }

    #[test]
    fn passes_selected_hybrid_layer_count_to_loader() {
        let loader = Arc::new(CapturingLoader {
            gpu_layers: Mutex::new(Vec::new()),
        });
        let mut split = config(200);
        split.device_bytes = 64;
        split.context_reserve_bytes = 10;
        split.gpu_layers = 10;
        split.require_competent = false;
        let engine = ResidentEngine::with_loader(split, loader.clone());
        engine
            .prepare_model(&ModelRecord {
                block_count: 10,
                ..model("hybrid", "r", 1, 100)
            })
            .unwrap();
        assert_eq!(*loader.gpu_layers.lock(), vec![5]);
        assert_eq!(engine.status()[0].operating_point.gpu_layers, 5);
    }

    #[test]
    fn rejects_partial_point_when_competent_execution_is_required() {
        let loader = Arc::new(CapturingLoader {
            gpu_layers: Mutex::new(Vec::new()),
        });
        let mut required = config(200);
        required.device_bytes = 64;
        required.context_reserve_bytes = 10;
        required.gpu_layers = 10;
        let engine = ResidentEngine::with_loader(required, loader.clone());
        assert!(matches!(
            engine.prepare_model(&ModelRecord {
                block_count: 10,
                ..model("competent", "r", 1, 100)
            }),
            Err(Error::State(message))
                if message == "configured residency budgets cannot fit a competent operating point"
        ));
        assert!(loader.gpu_layers.lock().is_empty());
    }

    #[test]
    fn persisted_profile_cannot_weaken_conservative_admission() {
        let database = std::env::temp_dir().join(format!(
            "cusco-residency-profile-{}.sqlite",
            uuid::Uuid::new_v4()
        ));
        let catalog = ModelCatalog::open(&database).unwrap();
        let loader = Arc::new(FixtureLoader {
            point: point(10),
            failures: Mutex::new(vec![]),
            blocker: None,
        });
        let mut measured_config = config(110);
        measured_config.gpu_layers = 0;
        measured_config.require_competent = false;
        let measured = ResidentEngine::with_loader(measured_config, loader.clone());
        measured.attach_catalog(catalog.clone());
        let large_declaration = model("profiled", "checksum", 1, 100);
        measured.prepare_model(&large_declaration).unwrap();
        drop(measured);

        let mut reused_config = config(20);
        reused_config.gpu_layers = 0;
        reused_config.require_competent = false;
        let reused = ResidentEngine::with_loader(reused_config, loader);
        reused.attach_catalog(catalog);
        assert!(matches!(
            reused.prepare_model(&large_declaration),
            Err(Error::State(_))
        ));

        let _ = fs::remove_file(database);
    }

    #[test]
    fn measured_profile_key_distinguishes_execution_slot_counts() {
        let loader = Arc::new(FreeMemoryLoader { free_bytes: 0 });
        let mut base = config(1000);
        base.gpu_layers = 0;
        let one = ResidentEngine::with_loader(base, loader.clone());
        base.slots = 2;
        let two = ResidentEngine::with_loader(base, loader);
        let record = model("pool", "r", 1, 100);
        assert_ne!(one.profile_key(&record).1, two.profile_key(&record).1);
    }

    #[test]
    fn negative_offload_budget_does_not_reuse_or_publish_measured_profiles() {
        let database = std::env::temp_dir().join(format!(
            "cusco-residency-negative-offload-{}.sqlite",
            uuid::Uuid::new_v4()
        ));
        let catalog = ModelCatalog::open(&database).unwrap();
        let loader = Arc::new(FreeMemoryLoader { free_bytes: 0 });
        let mut budgets = config(1000);
        budgets.gpu_layers = 0;
        budgets.require_competent = false;
        let cpu = ResidentEngine::with_loader(budgets, loader.clone());
        cpu.attach_catalog(catalog.clone());
        let record = model("pool", "r", 1, 100);
        let snapshot = cpu.estimate(&record, budgets).unwrap();
        cpu.publish_profile(&record, snapshot).unwrap();
        let (identity, hash, gpu, provenance) = cpu.profile_key(&record);
        let profile = catalog
            .measured_execution_profile(&identity, &hash, &gpu, &provenance)
            .unwrap()
            .unwrap()
            .profile;

        budgets.gpu_layers = -1;
        let negative = ResidentEngine::with_loader(budgets, loader);
        negative.attach_catalog(catalog.clone());
        let (identity, hash, gpu, provenance) = negative.profile_key(&record);
        negative.publish_profile(&record, snapshot).unwrap();
        assert!(
            catalog
                .measured_execution_profile(&identity, &hash, &gpu, &provenance)
                .unwrap()
                .is_none()
        );
        // Simulate a durable row written by an older build after loading with
        // this budget. Replaying it used to send -1 to the native executor.
        catalog
            .publish_measured_execution_profile(&identity, &hash, &gpu, &profile)
            .unwrap();
        assert!(negative.cached_profile(&record).unwrap().is_none());
        assert_eq!(negative.estimate(&record, budgets).unwrap().gpu_layers, 0);

        drop((cpu, negative, catalog));
        let _ = fs::remove_file(database);
    }

    #[test]
    fn persisted_profile_preserves_measured_competence() {
        let database = std::env::temp_dir().join(format!(
            "cusco-residency-competence-{}.sqlite",
            uuid::Uuid::new_v4()
        ));
        let catalog = ModelCatalog::open(&database).unwrap();
        let loader = Arc::new(FixtureLoader {
            point: OperatingPoint {
                competent: false,
                ..point(10)
            },
            failures: Mutex::new(vec![]),
            blocker: None,
        });
        let mut permissive = config(100);
        permissive.gpu_layers = 0;
        permissive.require_competent = false;
        let measured = ResidentEngine::with_loader(permissive, loader.clone());
        measured.attach_catalog(catalog.clone());
        let record = model("profiled", "checksum", 1, 10);
        measured.prepare_model(&record).unwrap();
        drop(measured);

        let mut required = config(100);
        required.gpu_layers = 0;
        let reused = ResidentEngine::with_loader(required, loader);
        reused.attach_catalog(catalog);
        assert!(matches!(
            reused.prepare_model(&record),
            Err(Error::State(message))
                if message == "executor operating point is below the competent floor"
        ));

        let _ = fs::remove_file(database);
    }

    #[test]
    fn suspended_session_releases_its_native_slot_without_becoming_evictable() {
        let loader = Arc::new(FixtureLoader {
            point: point(10),
            failures: Mutex::new(vec![]),
            blocker: None,
        });
        let engine = ResidentEngine::with_loader(config(21), loader);
        let model = model("suspended", "r", 1, 10);
        let mut session = engine
            .start_session(test_request(
                &model,
                "yield",
                2,
                Arc::new(RequestControl::new()),
            ))
            .unwrap();

        assert_eq!(engine.status()[0].active_slots, 0);
        assert_eq!(engine.status()[0].sessions, 1);
        let _ = session.step().unwrap();
        assert_eq!(engine.status()[0].active_slots, 0);
        assert_eq!(engine.metrics().active_slots, 0);
        drop(session);
        assert_eq!(engine.status()[0].sessions, 0);
    }
    #[test]
    fn failed_reload_preserves_the_published_epoch() {
        let loader = Arc::new(FixtureLoader {
            point: point(10),
            failures: Mutex::new(vec!["bad".into()]),
            blocker: None,
        });
        let engine = ResidentEngine::with_loader(config(22), loader);
        let old = model("m", "old", 1, 10);
        engine.prepare_model(&old).unwrap();
        engine.commit_model(&old, None);

        assert!(engine.prepare_model(&model("m", "bad", 2, 10)).is_err());
        assert_eq!(
            engine
                .status()
                .iter()
                .map(|status| status.epoch)
                .collect::<Vec<_>>(),
            vec![1]
        );

        let new = model("m", "new", 3, 10);
        engine.prepare_model(&new).unwrap();
        engine.commit_model(&new, Some(1));
        assert_eq!(engine.status()[0].epoch, 3);
        assert_eq!(engine.metrics().reloads, 1);
    }

    #[test]
    fn pressure_evicts_the_least_recently_used_idle_model() {
        let loader = Arc::new(FixtureLoader {
            point: point(10),
            failures: Mutex::new(vec![]),
            blocker: None,
        });
        let engine = ResidentEngine::with_loader(config(22), loader);
        let first = model("first", "r", 1, 10);
        let second = model("second", "r", 2, 10);
        let third = model("third", "r", 3, 10);
        engine.prepare_model(&first).unwrap();
        engine.prepare_model(&second).unwrap();

        let control = Arc::new(RequestControl::new());
        let mut sink = |_: i32, _: &[u8], _: bool| Ok(FrontierControl::Continue);
        engine
            .generate(test_request(&first, "touch", 1, control), &mut sink)
            .unwrap();
        engine.prepare_model(&third).unwrap();

        let ids = engine
            .status()
            .into_iter()
            .map(|status| status.id)
            .collect::<Vec<_>>();
        assert_eq!(ids, vec!["first", "third"]);
        assert_eq!(engine.metrics().unloads, 1);
    }

    #[test]
    fn evicted_entry_cannot_be_acquired_by_a_delayed_request() {
        let loader = Arc::new(FixtureLoader {
            point: point(10),
            failures: Mutex::new(vec![]),
            blocker: None,
        });
        let engine = ResidentEngine::with_loader(config(12), loader);
        let first = engine.load(&model("first", "r", 1, 10), None).unwrap();

        engine.prepare_model(&model("second", "r", 2, 10)).unwrap();

        assert!(!engine.acquire(&first).unwrap());
        assert_eq!(engine.status()[0].id, "second");
    }

    #[test]
    fn active_epoch_drains_after_reload_commit() {
        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let loader = Arc::new(FixtureLoader {
            point: point(10),
            failures: Mutex::new(vec![]),
            blocker: Some((entered.clone(), release.clone())),
        });
        let engine = ResidentEngine::with_loader(config(22), loader);
        let old = model("m", "slow", 1, 10);
        engine.prepare_model(&old).unwrap();
        engine.commit_model(&old, None);

        let worker_engine = engine.clone();
        let worker = thread::spawn(move || {
            let control = Arc::new(RequestControl::new());
            let mut sink = |_: i32, _: &[u8], _: bool| Ok(FrontierControl::Continue);
            worker_engine
                .generate(test_request(&old, "old epoch", 1, control), &mut sink)
                .unwrap();
        });
        entered.wait();

        let new = model("m", "new", 2, 10);
        engine.prepare_model(&new).unwrap();
        engine.commit_model(&new, Some(1));
        let statuses = engine.status();
        assert_eq!(statuses.len(), 2);
        assert!(
            statuses
                .iter()
                .any(|status| status.epoch == 1 && status.retiring)
        );

        release.wait();
        worker.join().unwrap();
        assert_eq!(engine.status()[0].epoch, 2);
    }

    #[test]
    fn reload_requires_transient_capacity_without_evicting_the_published_epoch() {
        let loader = Arc::new(FixtureLoader {
            point: point(10),
            failures: Mutex::new(vec![]),
            blocker: None,
        });
        let engine = ResidentEngine::with_loader(config(12), loader);
        let old = model("m", "old", 1, 10);
        engine.prepare_model(&old).unwrap();
        engine.commit_model(&old, None);

        assert!(engine.prepare_model(&model("m", "new", 2, 10)).is_err());
        assert_eq!(engine.status()[0].epoch, 1);
        assert!(!engine.status()[0].retiring);
    }

    #[test]
    fn competent_text_placement_leaves_image_support_to_the_executor() {
        let engine = ResidentEngine::with_loader(
            config(100),
            Arc::new(FixtureLoader {
                point: point(20),
                failures: Mutex::new(vec![]),
                blocker: None,
            }),
        );
        let mut record = model("multimodal", "r", 1, 10);
        record.projector = Some(crate::ProjectorRecord {
            identity: "vision".into(),
            path: "unused".into(),
            sha256: String::new(),
            size: 0,
            reason: "test".into(),
        });
        let request = || test_request(&record, "hello", 1, Arc::new(RequestControl::new()));
        drop(engine.start_session(request()).unwrap());
        let mut image = request();
        image.images.push(crate::AdmittedImage {
            digest: "test".into(),
            mime_type: "image/png".into(),
            width: 1,
            height: 1,
            pixels: 1,
            has_alpha: false,
            bytes: Arc::from([]),
        });
        // This fixture does not implement vision. Its own capability error,
        // not a residency-policy rejection, must reach the caller.
        let expected = DeterministicEngine.start_session(image.clone()).err().unwrap();
        let actual = engine.start_session(image).err().unwrap();
        assert_eq!(actual.to_string(), expected.to_string());
    }

    #[test]
    fn automatic_storage_excludes_model_artifacts_and_keeps_competence_floor() {
        let loader = Arc::new(FixtureLoader {
            point: OperatingPoint {
                competent: false,
                ..point(20)
            },
            failures: Mutex::new(vec![]),
            blocker: None,
        });
        let mut storage_limited = config(100);
        storage_limited.storage_bytes = 9;
        storage_limited.require_competent = false;
        let engine = ResidentEngine::with_loader(storage_limited, loader.clone());
        engine.prepare_model(&model("large", "r", 1, 10)).unwrap();
        assert_eq!(engine.status()[0].operating_point.model_bytes, 20);
        assert_eq!(engine.metrics().storage_bytes, 0);

        let mut competent = config(100);
        competent.require_competent = true;
        let engine = ResidentEngine::with_loader(competent, loader);
        assert!(engine.prepare_model(&model("weak", "r", 2, 10)).is_err());
        assert!(engine.status().is_empty());
    }

    #[test]
    fn cpu_context_spill_releases_host_capacity_only_when_storage_fits() {
        let point = OperatingPoint {
            model_bytes: 10,
            context_bytes: 5,
            device_bytes: 0,
            host_bytes: 15,
            gpu_layers: 0,
            model_layers: 1,
            competent: true,
        };
        for (storage_bytes, spills, unloads, residents, host_bytes, used_storage) in
            [(5, 1, 0, 2, 25, 5), (4, 0, 1, 1, 15, 0)]
        {
            let mut limits = config(25);
            limits.storage_bytes = storage_bytes;
            limits.gpu_layers = 0;
            limits.require_competent = false;
            let engine = ResidentEngine::with_loader(limits, Arc::new(DemotableLoader { point }));

            engine.prepare_model(&model("first", "r", 1, 10)).unwrap();
            engine.prepare_model(&model("second", "r", 2, 10)).unwrap();

            assert_eq!(engine.status().len(), residents);
            let metrics = engine.metrics();
            assert_eq!(metrics.context_spills, spills);
            assert_eq!(metrics.unloads, unloads);
            assert_eq!(metrics.host_bytes, host_bytes);
            assert_eq!(metrics.storage_bytes, used_storage);
        }
    }

    #[test]
    fn cancelled_load_does_not_publish_a_resident_model() {
        let loader = Arc::new(FixtureLoader {
            point: point(10),
            failures: Mutex::new(vec![]),
            blocker: None,
        });
        let engine = ResidentEngine::with_loader(config(100), loader);
        let control = Arc::new(RequestControl::new());
        control.cancel();
        let mut sink = |_: i32, _: &[u8], _: bool| Ok(FrontierControl::Continue);
        let error = engine
            .generate(
                test_request(&model("cancelled", "r", 1, 10), "cancel", 1, control),
                &mut sink,
            )
            .unwrap_err();
        assert!(matches!(error, Error::Cancelled));
        assert!(engine.status().is_empty());
    }
    #[test]
    fn validates_residency_budgets_and_opens_spill_engine() {
        let mut invalid = config(10);
        invalid.n_ctx = 0;
        assert!(invalid.validate().is_err());

        let root = std::env::temp_dir().join(format!("cusco-spill-open-{}", uuid::Uuid::new_v4()));
        let engine = ResidentEngine::open_with_spill(config(10), &root).unwrap();
        assert!(engine.status().is_empty());
        drop(engine);
        fs::remove_dir_all(root).unwrap();
    }
}
