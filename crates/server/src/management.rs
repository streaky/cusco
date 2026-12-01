//! Transport-neutral model/context management used by host applications.
use crate::native::{DomainFailure, DomainOutcome};
use crate::{
    AdmissionMetrics, CompactionDeclaration, CompactionStrategyCatalog, ContextId, ContextRecord,
    CreateCompactionDeclaration, DeviceResidency, Error, ModelRecord, Server, ServerConfig,
    TelemetryUnavailable,
};
use serde::Serialize;
use std::sync::Arc;
use tokio::sync::{Mutex, mpsc};

mod sizing;
pub use sizing::{SizingAdvice, SizingSnapshot};

fn outcome<T>(result: Result<T, Error>) -> DomainOutcome<T> {
    match result {
        Ok(value) => DomainOutcome {
            value: Some(value),
            failure: None,
        },
        Err(error) => DomainOutcome {
            value: None,
            failure: Some(DomainFailure {
                code: error.code().into(),
                message: error.to_string(),
            }),
        },
    }
}
#[derive(Clone, Serialize)]
pub struct StatusRecord {
    pub config: ServerConfig,
    pub admission: AdmissionMetrics,
    pub residency: Option<serde_json::Value>,
}

/// The engine's placement decision for a physical accelerator.
#[derive(Serialize)]
#[serde(tag = "status", content = "policy", rename_all = "snake_case")]
pub enum GpuPlacement {
    Unavailable,
    BackendAutomatic,
    /// When GPU layers are requested, default placement binds an eligible
    /// device rather than allowing the backend to select an unsupported GPU.
    CompatibilityFiltered,
    Effective(crate::ResolvedGpuPolicy),
}

#[derive(Serialize)]
pub struct GpuMemory {
    devices: Vec<GpuDeviceMemory>,
    residency: Option<DeviceResidency>,
    allocation_unavailable_reason: Option<TelemetryUnavailable>,
    residency_unavailable_reason: Option<TelemetryUnavailable>,
    context_slots_unavailable_reason: Option<TelemetryUnavailable>,
}

#[derive(Serialize)]
struct GpuDeviceMemory {
    device: String,
    name: String,
    placement: GpuPlacement,
    total_bytes: Option<u64>,
    free_bytes: Option<u64>,
    model_bytes: Option<u64>,
    context_bytes: Option<u64>,
    compute_bytes: Option<u64>,
}

impl GpuMemory {
    fn from_samples(
        devices: Vec<cusco_executor::AcceleratorMemory>,
        allocations: Result<&[cusco_executor::AcceleratorAllocation], TelemetryUnavailable>,
        residency: Result<DeviceResidency, TelemetryUnavailable>,
        context_slots: Result<Option<crate::ContextSlotOccupancy>, TelemetryUnavailable>,
        placement: impl Fn(&cusco_executor::AcceleratorMemory) -> GpuPlacement,
    ) -> Self {
        let compatibility_filtered = devices
            .iter()
            .any(|device| !crate::gpu_policy::supports_gpu_placement(device));
        let devices = devices
            .into_iter()
            .map(|device| {
                // A failed backend query can report 0/0. On unified memory,
                // free and total can also refer to different memory pools.
                let memory_available =
                    device.total_bytes != 0 && device.free_bytes <= device.total_bytes;
                let breakdown = allocations.ok().map(|allocations| {
                    allocations
                        .iter()
                        .filter(|allocation| allocation.device_id == device.device_id)
                        .fold(
                            (0u64, 0u64, 0u64),
                            |(model, context, compute), allocation| {
                                (
                                    model.saturating_add(allocation.weights_bytes),
                                    context.saturating_add(allocation.context_bytes),
                                    compute.saturating_add(allocation.compute_bytes),
                                )
                            },
                        )
                });
                GpuDeviceMemory {
                    placement: match placement(&device) {
                        GpuPlacement::BackendAutomatic if compatibility_filtered => {
                            GpuPlacement::CompatibilityFiltered
                        }
                        placement => placement,
                    },
                    device: device.device_id,
                    name: device.name,
                    total_bytes: memory_available.then_some(device.total_bytes),
                    free_bytes: memory_available.then_some(device.free_bytes),
                    model_bytes: breakdown.map(|bytes| bytes.0),
                    context_bytes: breakdown.map(|bytes| bytes.1),
                    compute_bytes: breakdown.map(|bytes| bytes.2),
                }
            })
            .collect();
        let context_slots =
            context_slots.and_then(|slots| slots.ok_or(TelemetryUnavailable::Unavailable));
        let residency = residency.map(|mut bytes| {
            bytes.context_slots = context_slots.ok();
            bytes
        });
        Self {
            devices,
            residency: residency.ok(),
            allocation_unavailable_reason: allocations.err(),
            residency_unavailable_reason: residency.err(),
            context_slots_unavailable_reason: context_slots.err(),
        }
    }
}

#[derive(Serialize)]
pub struct CacheAnalytics {
    models: Vec<ModelCacheAnalytics>,
}

#[derive(Serialize)]
struct ModelCacheAnalytics {
    model: String,
    model_revision: String,
    #[serde(flatten)]
    totals: crate::CacheTotals,
}

#[derive(Clone)]
pub struct Management {
    server: Server,
}
impl Management {
    pub fn new(server: &Server) -> Self {
        Self {
            server: server.clone(),
        }
    }
    pub fn version(&self) -> String {
        env!("CARGO_PKG_VERSION").into()
    }
    pub fn models(&self) -> Vec<ModelRecord> {
        self.server.models()
    }
    pub fn cache_analytics(&self) -> CacheAnalytics {
        let state = self.server.inner.lock();
        let models = state
            .cache_totals
            .iter()
            .flat_map(|(model, revisions)| {
                revisions
                    .iter()
                    .map(move |(revision, totals)| ModelCacheAnalytics {
                        model: model.clone(),
                        model_revision: revision.clone(),
                        totals: *totals,
                    })
            })
            .collect();
        CacheAnalytics { models }
    }
    pub fn sizing(&self) -> SizingAdvice {
        sizing::sample(self.server.engine.as_ref())
    }
    pub fn model(&self, name: &str) -> DomainOutcome<ModelRecord> {
        outcome(self.server.model(name))
    }
    pub fn alias_model(&self, name: &str, alias: String) -> DomainOutcome<ModelRecord> {
        outcome(self.server.alias_model(name, alias))
    }
    pub fn remove_model(&self, name: &str) -> DomainOutcome<bool> {
        outcome(self.server.remove_model(name).map(|()| true))
    }
    pub fn contexts(&self) -> Vec<ContextRecord> {
        self.server.contexts()
    }
    pub fn context(&self, id: String) -> DomainOutcome<ContextRecord> {
        outcome(self.server.context(&ContextId(id)))
    }
    pub fn create_context(&self) -> DomainOutcome<ContextRecord> {
        outcome(self.server.create_context())
    }
    pub fn import_context(&self, tokens: Vec<String>) -> DomainOutcome<ContextRecord> {
        outcome(self.server.import_context(tokens))
    }
    pub fn branch_context(&self, id: String) -> DomainOutcome<ContextRecord> {
        outcome(self.server.branch_context(&ContextId(id)))
    }
    pub fn delete_context(&self, id: String) -> DomainOutcome<bool> {
        outcome(self.server.delete_context(&ContextId(id)).map(|()| true))
    }
    pub fn cancel(&self, id: &str) {
        self.server.cancel(id);
    }
    pub fn status(&self) -> StatusRecord {
        StatusRecord {
            config: self.server.config(),
            admission: self.server.admission_metrics(),
            residency: self.server.engine.residency_status(),
        }
    }
    pub fn gpu_memory(&self) -> GpuMemory {
        let devices = cusco_executor::accelerator_memory();
        let allocations = if devices.is_empty() {
            Ok(Vec::new())
        } else {
            self.server.engine.accelerator_allocations()
        };
        let residency = self.server.engine.device_residency();
        let context_slots = self.server.engine.context_slots();
        GpuMemory::from_samples(
            devices,
            allocations.as_deref().map_err(|reason| *reason),
            residency,
            context_slots,
            |device| self.server.engine.gpu_placement(device),
        )
    }
    pub fn strategies(&self) -> CompactionStrategyCatalog {
        crate::strategy_catalog()
    }
    pub fn declare(
        &self,
        principal: &str,
        request: CreateCompactionDeclaration,
    ) -> DomainOutcome<CompactionDeclaration> {
        outcome(
            self.server
                .create_compaction_declaration_for(principal, request),
        )
    }
    pub fn revoke(&self, principal: &str, id: &str) -> DomainOutcome<bool> {
        outcome(
            self.server
                .revoke_compaction_declaration_for(principal, id)
                .map(|()| true),
        )
    }
    pub fn pull(&self, name: String, expected: Option<String>) -> DomainOutcome<PullSession> {
        outcome(self.begin_pull(name, expected))
    }
    fn begin_pull(&self, name: String, expected: Option<String>) -> Result<PullSession, Error> {
        let catalog = self
            .server
            .catalog()
            .ok_or_else(|| Error::State("model catalog is not configured".into()))?;
        let operation = uuid::Uuid::new_v4().to_string();
        catalog
            .begin_operation(&operation, &name, "pull")
            .map_err(crate::state_err)?;
        let (sender, receiver) = mpsc::channel(16);
        let server = self.server.clone();
        tokio::spawn(async move {
            if let Err(error) =
                pull_model(server, catalog, operation, name, expected, &sender).await
            {
                let _ = sender
                    .send(PullProgress::Failed {
                        code: error.code().into(),
                        message: error.to_string(),
                    })
                    .await;
            }
        });
        Ok(PullSession {
            receiver: Arc::new(Mutex::new(receiver)),
        })
    }
}

#[derive(Clone, Debug, Serialize)]
#[serde(tag = "stage", rename_all = "snake_case")]
pub enum PullProgress {
    Manifest,
    Transfer { completed: u64, total: Option<u64> },
    Verification { digest: String },
    Publication,
    Complete,
    Failed { code: String, message: String },
}
#[derive(Clone)]
pub struct PullSession {
    receiver: Arc<Mutex<mpsc::Receiver<PullProgress>>>,
}
impl PullSession {
    pub async fn next(&self) -> Option<PullProgress> {
        self.receiver.lock().await.recv().await
    }
    pub fn cancel(&self) {
        if let Ok(mut receiver) = self.receiver.try_lock() {
            receiver.close();
        }
    }
}
async fn pull_model(
    server: Server,
    catalog: crate::ModelCatalog,
    operation: String,
    name: String,
    expected: Option<String>,
    sender: &mpsc::Sender<PullProgress>,
) -> Result<(), Error> {
    let _ = sender.send(PullProgress::Manifest).await;
    let progress = sender.clone();
    let cache = server.model_directory();
    let preferences = server.vision.lock().projector_preference.clone();
    let fetched = tokio::task::spawn_blocking({
        let name = name.clone();
        move || {
            cusco_model_registry::fetch_hf_with_progress(
                &name,
                &cache,
                expected.as_deref(),
                &preferences,
                |update| {
                    let _ = progress.blocking_send(PullProgress::Transfer {
                        completed: update.completed,
                        total: update.total,
                    });
                },
            )
        }
    })
    .await
    .map_err(crate::state_err)
    .and_then(|value| value.map_err(crate::state_err));
    let fetched = match fetched {
        Ok(value) => value,
        Err(error) => {
            catalog
                .finish_operation(&operation, "failed", Some(&error.to_string()))
                .map_err(crate::state_err)?;
            return Err(error);
        }
    };
    let _ = sender
        .send(PullProgress::Verification {
            digest: fetched.sha256.clone(),
        })
        .await;
    let _ = sender.send(PullProgress::Publication).await;
    let completed = tokio::task::spawn_blocking({
        let catalog = catalog.clone();
        let operation = operation.clone();
        move || {
            let metadata =
                cusco_model_registry::probe_gguf(&fetched.path).map_err(crate::state_err)?;
            server.lifecycle.register_pull(
                |model| {
                    catalog
                        .publish_and_finish_operation(model, &operation)
                        .map_err(crate::state_err)
                },
                ModelRecord {
                    id: name,
                    revision: fetched.identity,
                    path: fetched.path,
                    sha256: fetched.sha256,
                    aliases: vec![],
                    family: metadata.architecture,
                    size_bytes: fetched.size,
                    block_count: metadata.block_count.unwrap_or(0),
                    epoch: 0,
                    projector: fetched.projector,
                },
            )
        }
    })
    .await
    .map_err(crate::state_err)
    .and_then(|value| value);
    if let Err(error) = completed {
        catalog
            .finish_operation(&operation, "failed", Some(&error.to_string()))
            .map_err(crate::state_err)?;
        return Err(error);
    }
    let _ = sender.send(PullProgress::Complete).await;
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;

    fn device(id: &str) -> cusco_executor::AcceleratorMemory {
        cusco_executor::AcceleratorMemory {
            device_id: id.into(),
            name: format!("GPU {id}"),
            total_bytes: 1_000,
            free_bytes: 800,
            cuda_compute_capability: None,
        }
    }

    fn allocation(
        id: &str,
        weights_bytes: u64,
        context_bytes: u64,
        compute_bytes: u64,
    ) -> cusco_executor::AcceleratorAllocation {
        cusco_executor::AcceleratorAllocation {
            device_id: id.into(),
            weights_bytes,
            context_bytes,
            compute_bytes,
        }
    }

    #[test]
    fn gpu_memory_reports_filtered_default_placement_without_hiding_devices() {
        let old = cusco_executor::AcceleratorMemory {
            cuda_compute_capability: Some((6, 0)),
            ..device("old")
        };
        let new = cusco_executor::AcceleratorMemory {
            cuda_compute_capability: Some((6, 1)),
            ..device("new")
        };
        let memory = GpuMemory::from_samples(
            vec![old, new],
            Ok(&[]),
            Err(TelemetryUnavailable::Unsupported),
            Err(TelemetryUnavailable::Unsupported),
            |device| {
                if device.device_id == "new" {
                    GpuPlacement::BackendAutomatic
                } else {
                    GpuPlacement::Unavailable
                }
            },
        );
        let value = serde_json::to_value(memory).unwrap();
        assert_eq!(value["devices"][0]["device"], "old");
        assert_eq!(value["devices"][0]["total_bytes"], 1000);
        assert_eq!(
            value["devices"][1]["placement"]["status"],
            "compatibility_filtered",
        );
    }

    #[test]
    fn gpu_memory_sums_allocations_only_for_the_matching_device() {
        let allocations = [
            allocation("1", 30, 20, 5),
            allocation("0", 20, 10, 4),
            allocation("0", 15, 12, 3),
        ];
        let memory = GpuMemory::from_samples(
            vec![device("0"), device("1")],
            Ok(&allocations),
            Err(TelemetryUnavailable::Unsupported),
            Err(TelemetryUnavailable::Unsupported),
            |device| match device.device_id.as_str() {
                "0" => GpuPlacement::BackendAutomatic,
                _ => GpuPlacement::Unavailable,
            },
        );
        assert_eq!(
            serde_json::to_value(memory).unwrap(),
            serde_json::json!({"devices": [
                {"device": "0", "name": "GPU 0", "total_bytes": 1000, "free_bytes": 800,
                 "placement": {"status": "backend_automatic"},
                 "model_bytes": 35, "context_bytes": 22, "compute_bytes": 7},
                {"device": "1", "name": "GPU 1", "total_bytes": 1000, "free_bytes": 800,
                 "placement": {"status": "unavailable"},
                 "model_bytes": 30, "context_bytes": 20, "compute_bytes": 5}
            ], "residency": null, "allocation_unavailable_reason": null,
                "residency_unavailable_reason": "unsupported",
                "context_slots_unavailable_reason": "unsupported"})
        );
    }

    #[test]
    fn gpu_memory_reports_effective_policy_for_disabled_devices() {
        let config: crate::DaemonConfig = serde_yaml::from_str(
            "version: 1
paths: {database: db, models: models, spill: spill, user_models: local, user_config: user.yaml}
execution:
  device_capacity: 8 GiB
  host_capacity: 8 GiB
  storage_capacity: 8 GiB
  context_reserve: 1 MiB
  gpu_layers: 42
gpu_groups:
  parked: {match: {pci_id: '0000:02:00.0'}}
gpu_overrides:
  - group: parked
    enabled: false
    device_capacity: 2 GiB
    models: {allow: [model-a], deny: [model-b]}
    execution: {context_tokens: 1024, publication_interval_tokens: 16}
",
        )
        .unwrap();
        let policy = config.gpu_policy().unwrap();
        let base = config.residency_config();
        let id = "stable-backend-id";
        let pci_id = "0000:02:00.0";
        let memory = GpuMemory::from_samples(
            vec![device(id)],
            Ok(&[]),
            Err(TelemetryUnavailable::Unsupported),
            Err(TelemetryUnavailable::Unsupported),
            |device| {
                assert_eq!(device.device_id, id);
                GpuPlacement::Effective(policy.resolve(&base, &device.name, Some(pci_id)))
            },
        );
        let memory = serde_json::to_value(memory).unwrap();
        assert_eq!(memory["devices"][0]["device"], id);
        assert_eq!(
            memory["devices"][0]["placement"],
            serde_json::json!({
                "status": "effective",
                "policy": {
                    "matched_groups": ["parked"],
                    "enabled": false,
                    "slots": 1,
                    "context_tokens": 1024,
                    "publication_interval_tokens": 16,
                    "gpu_layers": 42,
                    "device_capacity": "2147483648 B",
                    "models": {"allow": [["model-a"]], "deny": ["model-b"]}
                }
            })
        );
    }

    #[test]
    fn gpu_memory_distinguishes_unavailable_from_zero_allocations_and_no_devices() {
        let unknown = GpuMemory::from_samples(
            vec![device("0")],
            Err(TelemetryUnavailable::Unsupported),
            Err(TelemetryUnavailable::Unavailable),
            Err(TelemetryUnavailable::Unsupported),
            |_| GpuPlacement::Unavailable,
        );
        let known = GpuMemory::from_samples(
            vec![device("0")],
            Ok(&[]),
            Ok(DeviceResidency::default()),
            Ok(None),
            |_| GpuPlacement::Unavailable,
        );
        let unknown = serde_json::to_value(unknown).unwrap();
        let known = serde_json::to_value(known).unwrap();
        for field in ["model_bytes", "context_bytes", "compute_bytes"] {
            assert!(unknown["devices"][0].get(field).unwrap().is_null());
            assert_eq!(known["devices"][0][field], 0);
        }
        assert_eq!(unknown["devices"][0]["free_bytes"], 800);
        assert!(unknown["residency"].is_null());
        assert_eq!(unknown["allocation_unavailable_reason"], "unsupported");
        assert_eq!(unknown["residency_unavailable_reason"], "unavailable");
        assert!(known["allocation_unavailable_reason"].is_null());
        assert!(known["residency_unavailable_reason"].is_null());
        assert_eq!(known["context_slots_unavailable_reason"], "unavailable");
        assert_eq!(
            known["residency"],
            serde_json::json!({
                "active_bytes": 0, "protected_bytes": 0, "warm_bytes": 0, "growth_reserved_bytes": 0,
                "transition_reserved_bytes": 0, "detached_reserved_bytes": 0, "context_slots": null
            })
        );
        assert_eq!(
            serde_json::to_value(GpuMemory::from_samples(
                vec![],
                Ok(&[]),
                Err(TelemetryUnavailable::Unsupported),
                Err(TelemetryUnavailable::Unsupported),
                |_| GpuPlacement::Unavailable,
            ))
            .unwrap(),
            serde_json::json!({"devices": [], "residency": null,
                "allocation_unavailable_reason": null,
                "residency_unavailable_reason": "unsupported",
                "context_slots_unavailable_reason": "unsupported"})
        );
        let busy_allocations = GpuMemory::from_samples(
            vec![device("0")],
            Err(TelemetryUnavailable::Busy),
            Ok(DeviceResidency::default()),
            Ok(None),
            |_| GpuPlacement::Unavailable,
        );
        let busy_allocations = serde_json::to_value(busy_allocations).unwrap();
        assert_eq!(busy_allocations["allocation_unavailable_reason"], "busy");
        assert!(busy_allocations["devices"][0]["model_bytes"].is_null());
        assert!(busy_allocations["residency"].is_object());
    }

    #[test]
    fn gpu_memory_reports_context_slots_independently_of_residency_bytes() {
        struct TelemetryEngine(Result<Option<crate::ContextSlotOccupancy>, TelemetryUnavailable>);

        impl crate::InferenceEngine for TelemetryEngine {
            fn start_session(
                &self,
                _: crate::EngineRequest,
            ) -> Result<Box<dyn crate::ExecutionSession>, Error> {
                unreachable!("management telemetry does not start an inference session")
            }

            fn device_residency(&self) -> Result<DeviceResidency, TelemetryUnavailable> {
                Ok(DeviceResidency {
                    active_bytes: 128,
                    protected_bytes: 512,
                    ..DeviceResidency::default()
                })
            }

            fn context_slots(
                &self,
            ) -> Result<Option<crate::ContextSlotOccupancy>, TelemetryUnavailable> {
                self.0
            }
        }

        let root = std::env::temp_dir().join(format!("cusco-management-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        for (sample, expected_slots, expected_reason) in [
            (
                Err(TelemetryUnavailable::Busy),
                serde_json::Value::Null,
                serde_json::json!("busy"),
            ),
            (
                Err(TelemetryUnavailable::Unsupported),
                serde_json::Value::Null,
                serde_json::json!("unsupported"),
            ),
            (
                Ok(None),
                serde_json::Value::Null,
                serde_json::json!("unavailable"),
            ),
            (
                Ok(Some(crate::ContextSlotOccupancy { used: 0, total: 64 })),
                serde_json::json!({"used": 0, "total": 64}),
                serde_json::Value::Null,
            ),
        ] {
            let server =
                Server::open(root.join("state.json"), Arc::new(TelemetryEngine(sample))).unwrap();
            let memory = serde_json::to_value(Management::new(&server).gpu_memory()).unwrap();
            assert_eq!(memory["residency"]["active_bytes"], 128);
            assert_eq!(memory["residency"]["protected_bytes"], 512);
            assert_eq!(memory["residency"]["context_slots"], expected_slots);
            assert!(
                memory
                    .get("residency_unavailable_reason")
                    .unwrap()
                    .is_null()
            );
            assert_eq!(
                memory.get("context_slots_unavailable_reason").unwrap(),
                &expected_reason
            );
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn gpu_memory_keeps_allocations_when_device_counters_are_unavailable() {
        let mut failed = device("failed");
        failed.total_bytes = 0;
        failed.free_bytes = 0;
        let mut inconsistent = device("unified");
        inconsistent.free_bytes = 1_001;
        let allocations = [allocation("failed", 20, 10, 4)];
        let memory = GpuMemory::from_samples(
            vec![failed, inconsistent],
            Ok(&allocations),
            Ok(DeviceResidency {
                protected_bytes: 512,
                ..DeviceResidency::default()
            }),
            Ok(Some(crate::ContextSlotOccupancy { used: 0, total: 64 })),
            |_| GpuPlacement::Unavailable,
        );
        let memory = serde_json::to_value(memory).unwrap();
        assert_eq!(memory["residency"]["protected_bytes"], 512);
        assert_eq!(
            memory["residency"]["context_slots"],
            serde_json::json!({"used": 0, "total": 64})
        );
        let devices = memory["devices"].as_array().unwrap();
        assert_eq!(devices.len(), 2);
        for device in devices {
            assert!(device.get("total_bytes").unwrap().is_null());
            assert!(device.get("free_bytes").unwrap().is_null());
        }
        assert_eq!(devices[0]["model_bytes"], 20);
        assert_eq!(devices[1]["model_bytes"], 0);
    }

    #[test]
    fn domain_outcomes_preserve_success_and_failure_contracts() {
        assert_eq!(outcome(Ok(7)).value, Some(7));
        let failure = outcome::<()>(Err(Error::BadRequest("bad request".into())));
        assert!(failure.value.is_none());
        let failure = failure.failure.unwrap();
        assert_eq!(failure.code, "invalid_request");
    }

    #[tokio::test]
    async fn cancelling_pull_session_closes_progress_delivery() {
        let (sender, receiver) = mpsc::channel(1);
        let session = PullSession {
            receiver: Arc::new(Mutex::new(receiver)),
        };
        session.cancel();
        assert!(session.next().await.is_none());
        drop(sender);
    }
    #[test]
    fn context_and_declaration_management_preserves_domain_results() {
        let root = std::env::temp_dir().join(format!("cusco-management-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        let server = Server::open(
            root.join("state.json"),
            Arc::new(crate::DeterministicEngine),
        )
        .unwrap();
        let management = Management::new(&server);

        let created = management.create_context().value.unwrap();
        assert_eq!(
            management.context(created.id.0.clone()).value,
            Some(created.clone())
        );
        assert_eq!(management.contexts().len(), 1);
        let branch = management
            .branch_context(created.id.0.clone())
            .value
            .unwrap();
        assert!(management.delete_context(branch.id.0).value.unwrap());
        let declaration = management
            .declare(
                "principal",
                CreateCompactionDeclaration {
                    context_id: created.id.0.clone(),
                    strategy_preferences: vec![crate::WINDOW_TAIL_STRATEGY_ID.into()],
                    target_tokens: Some(8),
                    expires_in_ms: 1_000,
                },
            )
            .value
            .unwrap();
        assert!(
            management
                .revoke("principal", &declaration.declaration_id)
                .value
                .unwrap()
        );
        assert_eq!(management.strategies().strategies.len(), 1);
        assert!(management.status().residency.is_none());
        assert!(!management.version().is_empty());
        management.cancel("no-active-request");
        assert!(management.delete_context(created.id.0).value.unwrap());
        assert!(management.model("missing").failure.is_some());
        assert!(matches!(
            management.pull("model".into(), None).failure,
            Some(failure) if failure.code == "state_error"
        ));
        drop(management);
        drop(server);
        std::fs::remove_dir_all(root).unwrap();
    }
    #[tokio::test]
    async fn failed_pull_publishes_terminal_progress() {
        let root = std::env::temp_dir().join(format!("cusco-pull-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        let server = Server::open(
            root.join("state.json"),
            Arc::new(crate::DeterministicEngine),
        )
        .unwrap();
        let catalog = crate::ModelCatalog::open(root.join("catalog.sqlite")).unwrap();
        server.attach_catalog(catalog.clone(), root.join("models"));
        let session = Management::new(&server)
            .pull("invalid".into(), None)
            .value
            .unwrap();

        assert!(matches!(session.next().await, Some(PullProgress::Manifest)));
        assert!(matches!(
            session.next().await,
            Some(PullProgress::Failed { code, message })
                if code == "state_error" && message.contains("invalid")
        ));

        drop(session);
        drop(server);
        std::fs::remove_dir_all(root).unwrap();
    }
}
