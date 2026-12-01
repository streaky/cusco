//! Read-only advice. Admission charges, native allocations and OS pressure are
//! different measurements; do not treat one as a substitute for another.

mod host;

use crate::{
    InferenceEngine, ResidencyConfig, ResidentModelStatus, ResolvedGpuPolicy, TelemetryUnavailable,
    gpu_policy::{GpuPolicy, MIN_CUDA_COMPUTE_CAPABILITY, parse_pci_id, supports_gpu_placement},
    residency::physical_pci_id,
};
use cusco_executor::{AcceleratorAllocation, AcceleratorMemory};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * MIB;
const GRANULARITY: u64 = 256 * MIB;

#[doc(hidden)]
pub struct SizingSnapshot {
    pub(crate) config: ResidencyConfig,
    pub(crate) policy: Option<GpuPolicy>,
    pub(crate) models: Vec<ResidentModelStatus>,
    pub(crate) host_accounted: u64,
    pub(crate) allocations: Result<Vec<AcceleratorAllocation>, TelemetryUnavailable>,
}

#[derive(Serialize)]
pub struct SizingAdvice {
    models: Vec<ModelAdvice>,
    recommendations: Vec<Recommendation>,
}

#[derive(Serialize)]
struct ModelAdvice {
    model: String,
    detail: String,
}

#[derive(Serialize)]
struct Recommendation {
    scope: String,
    assessment: &'static str,
    detail: String,
    yaml: Option<String>,
}

impl Recommendation {
    fn new(scope: impl Into<String>, assessment: &'static str, detail: impl Into<String>) -> Self {
        Self {
            scope: scope.into(),
            assessment,
            detail: detail.into(),
            yaml: None,
        }
    }
}

pub(super) fn sample(engine: &dyn InferenceEngine) -> SizingAdvice {
    match engine.sizing_snapshot() {
        Ok(snapshot) => advise(
            snapshot,
            cusco_executor::accelerator_memory(),
            host::sample(),
        ),
        Err(reason) => SizingAdvice {
            models: Vec::new(),
            recommendations: vec![Recommendation::new(
                "Sizing",
                "Unavailable",
                unavailable(reason),
            )],
        },
    }
}

fn unavailable(reason: TelemetryUnavailable) -> &'static str {
    match reason {
        TelemetryUnavailable::Busy => {
            "The engine is busy. Sample again when inference and model changes are idle."
        }
        TelemetryUnavailable::Unsupported => {
            "This engine does not expose residency sizing telemetry."
        }
        TelemetryUnavailable::Unavailable => {
            "The engine did not report a complete residency sample."
        }
    }
}

fn size(bytes: u64) -> String {
    if bytes == 0 {
        "0 B".into()
    } else if bytes < MIB {
        format!("{bytes} B")
    } else if bytes < GIB {
        format!("{:.1} MiB", bytes as f64 / MIB as f64)
    } else {
        format!("{:.2} GiB", bytes as f64 / GIB as f64)
    }
}

fn execution_yaml(key: &str, bytes: u64) -> String {
    format!("execution:\n  {key}: {} MiB", bytes / MIB)
}

fn round_budget(bytes: u64) -> u64 {
    bytes / GRANULARITY * GRANULARITY
}

fn card_of(id: &str) -> &str {
    physical_pci_id(id).unwrap_or(id)
}

fn advise(
    mut snapshot: SizingSnapshot,
    inventory: Vec<AcceleratorMemory>,
    host_memory: Option<host::HostMemory>,
) -> SizingAdvice {
    let compatibility_filtered = snapshot.policy.is_none()
        && inventory
            .iter()
            .any(|device| !supports_gpu_placement(device));
    let mut cards = BTreeMap::<_, Vec<_>>::new();
    for device in &inventory {
        cards
            .entry(card_of(&device.device_id))
            .or_default()
            .push(device);
    }
    let mut physical_ids = BTreeMap::new();
    for card in cards.keys().filter_map(|card| parse_pci_id(card)) {
        *physical_ids.entry(card).or_insert(0usize) += 1;
    }
    snapshot
        .models
        .sort_unstable_by(|a, b| (&a.id, a.epoch).cmp(&(&b.id, b.epoch)));
    let policy = |device: &AcceleratorMemory| {
        snapshot.policy.as_ref().map(|rules| {
            rules.resolve(
                &snapshot.config,
                &device.name,
                physical_pci_id(&device.device_id),
            )
        })
    };
    let mut recommendations = Vec::new();
    let models = snapshot
        .models
        .iter()
        .filter(|model| !model.retiring)
        .map(|model| {
            let effective = model.device_id.as_ref().and_then(|id| {
                let device = inventory.iter().find(|device| &device.device_id == id)?;
                if !supports_gpu_placement(device) {
                    return None;
                }
                snapshot.policy.as_ref().map(|rules| {
                    rules.resolve_for_model(
                        &snapshot.config,
                        &device.name,
                        physical_pci_id(&device.device_id),
                        &model.id,
                    )
                })
            });
            let (advice, context) = model_advice(model, &snapshot, effective.as_ref());
            if let Some(context) = context {
                recommendations.push(context);
            }
            advice
        })
        .collect::<Vec<_>>();
    if models.is_empty() {
        recommendations.push(Recommendation::new("Models", "No resident models", "Load a representative model and sample it while idle to size against an actual operating point."));
    }
    if cards.is_empty() {
        recommendations.push(Recommendation::new(
            "Accelerator",
            "Unavailable",
            "No accelerator memory telemetry was reported. No device capacity is suggested.",
        ));
    }
    for (&card, devices) in &cards {
        let first = devices[0];
        if devices.iter().any(|device| !supports_gpu_placement(device)) {
            let (major, minor) = MIN_CUDA_COMPUTE_CAPABILITY;
            recommendations.push(Recommendation::new(
                format!("Device · {} ({card})", first.name),
                "Unsupported CUDA architecture",
                format!("CUDA placement requires compute capability {major}.{minor} or newer. Operator overrides cannot enable this card."),
            ));
            continue;
        }
        let effective = policy(first);
        let consistent = devices.iter().all(|device| policy(device) == effective)
            && parse_pci_id(card).is_none_or(|identity| physical_ids[&identity] == 1);
        recommendations.push(device_advice(
            card,
            devices,
            effective.as_ref(),
            consistent,
            compatibility_filtered,
            cards.len(),
            &snapshot,
        ));
    }
    recommendations.push(host_advice(&snapshot, host_memory));
    recommendations.push(Recommendation::new(
        "GPU context cache", "No independent VRAM cache setting",
        "Each configured execution slot allocates its own active full-window context over the model's shared weights; inactive reusable mappings are serialized to host memory and can spill to storage. `execution.device_capacity` and its card overrides constrain admission and manager accounting; raising them does not create additional slots. Review `slots` for concurrency and `context_tokens` for the workload's required window, then sample again after reloading. KV and compute buffers can grow with both settings, so this snapshot cannot size a new slot count or window. For fewer checkpoint copies, review `publication_interval_tokens` and compare cache hits and spill activity.",
    ));
    SizingAdvice {
        models,
        recommendations,
    }
}

fn model_advice(
    model: &ResidentModelStatus,
    snapshot: &SizingSnapshot,
    policy: Option<&ResolvedGpuPolicy>,
) -> (ModelAdvice, Option<Recommendation>) {
    let point = model.operating_point;
    let window = model.context_tokens.unwrap_or(snapshot.config.n_ctx);
    let excluded = policy.is_some_and(|p| !p.allows_model(&model.id));
    let requested = if snapshot.policy.is_some() {
        policy
            .filter(|p| p.allows_model(&model.id))
            .map(|p| p.gpu_layers)
    } else {
        Some(snapshot.config.gpu_layers)
    };
    let placed = point.gpu_layers.clamp(0, point.model_layers.max(0));
    let assessment = match requested {
        Some(0) => format!(
            "CPU-only requested; executor reported {placed}/{} model layers offloaded",
            point.model_layers
        ),
        Some(layers) if layers < 0 => format!(
            "Configured layer setting {layers}; the residency estimator selects no offload for non-positive layer settings. Executor reported {placed}/{} model layers offloaded",
            point.model_layers
        ),
        Some(layers) if point.model_layers > 0 => {
            let target = layers.min(point.model_layers);
            let status = if placed < target {
                "below requested placement"
            } else {
                "meets requested layer target"
            };
            format!(
                "Requested {layers} GPU layers ({target} model blocks); executor reported {placed}/{} offloaded ({status})",
                point.model_layers
            )
        }
        _ if excluded => format!(
            "Current policy excludes this model from its recorded card; executor reported {placed}/{} model layers offloaded at load",
            point.model_layers
        ),
        _ => format!(
            "Requested placement cannot be confirmed; executor reported {placed}/{} model layers offloaded",
            point.model_layers
        ),
    };
    let device = model.device_id.as_deref().unwrap_or(if placed > 0 {
        "backend-selected device(s)"
    } else {
        "CPU / no explicit card"
    });
    let detail = format!(
        "{assessment}; {device}; configured context {window} tokens per slot, {} execution slot(s). Admission charge at load: {} device (including allocator headroom), {} host; model size {} (not charged to checkpoint storage); {} accounted context state.{}",
        model.slots,
        size(point.device_bytes),
        size(point.host_bytes),
        size(point.model_bytes),
        size(point.context_bytes),
        if model.context_resident {
            ""
        } else {
            " Idle context has been demoted."
        },
    );
    let context = requested.filter(|layers| placed < (*layers).min(point.model_layers)).map(|_| {
        let setting = if policy.is_some() { "`context_tokens` in the card's effective execution settings" } else { "`execution.context_tokens`" };
        Recommendation::new(format!("Context · {}", model.id), "Review partial offload", format!(
            "If longer prompts are not required, reducing {setting} can leave more room for offload on reload. Check the layer target, live device memory, host and storage admission, and the required prompt length first; layer placement and cache costs do not scale reliably from one sample."
        ))
    });
    (
        ModelAdvice {
            model: model.id.clone(),
            detail,
        },
        context,
    )
}

fn device_advice(
    card: &str,
    devices: &[&AcceleratorMemory],
    policy: Option<&ResolvedGpuPolicy>,
    consistent: bool,
    compatibility_filtered: bool,
    card_count: usize,
    snapshot: &SizingSnapshot,
) -> Recommendation {
    let scope = format!(
        "Device · {} ({card})",
        devices
            .iter()
            .map(|d| d.name.as_str())
            .min()
            .unwrap_or(card)
    );
    let configured = policy.map_or(snapshot.config.device_bytes, |p| p.device_capacity.0);
    let capacity = format!("Configured capacity: {}.", size(configured));
    if policy.is_some_and(|p| !p.enabled) {
        return Recommendation::new(scope, "Disabled by policy", capacity);
    }
    let model_dependent_offload = snapshot
        .policy
        .as_ref()
        .zip(policy)
        .is_some_and(|(rules, device)| rules.has_model_offload_override(device));
    if policy.map_or(snapshot.config.gpu_layers, |p| p.gpu_layers) <= 0 && !model_dependent_offload
    {
        return Recommendation::new(
            scope,
            "CPU placement",
            format!("{capacity} The effective layer setting does not request GPU offload."),
        );
    }
    if compatibility_filtered {
        return Recommendation::new(
            scope,
            "Compatibility-filtered placement",
            format!(
                "{capacity} Default placement binds one eligible device and retains an aggregate admission budget. No global capacity change is suggested from this card."
            ),
        );
    }
    let ids = devices
        .iter()
        .map(|d| d.device_id.as_str())
        .collect::<BTreeSet<_>>();
    let per_share_total = devices.iter().map(|d| d.total_bytes).min().unwrap_or(0);
    let per_share_free = devices.iter().map(|d| d.free_bytes).min().unwrap_or(0);
    if !consistent
        || ids.len() != devices.len()
        || card.is_empty()
        || per_share_total == 0
        || devices
            .iter()
            .any(|d| d.total_bytes != per_share_total || d.free_bytes > d.total_bytes)
    {
        return Recommendation::new(
            scope,
            "Unavailable",
            format!("{capacity} Card memory or placement samples are inconsistent."),
        );
    }
    // CUDA virtual devices report their equal share of one card. Use the
    // minimum reported free share, not total/free repeated for each sibling.
    let shares = devices.len() as u64;
    let total = per_share_total.saturating_mul(shares);
    let free = per_share_free.saturating_mul(shares);
    let effective_cap = if policy.is_some() {
        configured.min(total)
    } else {
        configured
    };
    let memory = format!(
        "{capacity} Backend reports {} free of {}; effective admission ceiling {}{}.",
        size(free),
        size(total),
        size(effective_cap),
        if policy.is_some() {
            " on this card"
        } else {
            " across all cards"
        }
    );
    if policy.is_none() && card_count != 1 {
        return Recommendation::new(
            scope,
            "Backend placement across cards",
            format!(
                "{memory} The default mode uses one aggregate admission budget and leaves device choice to the backend. Do not infer a safe global change from one card."
            ),
        );
    }
    if policy.is_none() && shares != 1 {
        return Recommendation::new(
            scope,
            "Backend placement across virtual devices",
            format!(
                "{memory} A global budget does not ensure any one virtual device can place the model. No change is suggested."
            ),
        );
    }
    if policy.is_some_and(|p| {
        !snapshot
            .models
            .iter()
            .any(|m| !m.retiring && p.allows_model(&m.id))
    }) {
        return Recommendation::new(scope, "No eligible resident models", memory);
    }
    let relevant = |model: &&ResidentModelStatus| {
        policy.is_none()
            || model
                .device_id
                .as_deref()
                .is_some_and(|id| card_of(id) == card)
    };
    let charged = snapshot
        .models
        .iter()
        .filter(relevant)
        .map(|m| m.operating_point.device_bytes)
        .fold(0, u64::saturating_add);
    if charged == 0 {
        return Recommendation::new(scope, "No resident GPU operating point", memory);
    }
    let allocations = match &snapshot.allocations {
        Ok(allocations) => allocations,
        Err(reason) => {
            return Recommendation::new(
                scope,
                "Unavailable",
                format!("{memory} {}", unavailable(*reason)),
            );
        }
    };
    let owned = allocations
        .iter()
        .filter(|a| ids.contains(a.device_id.as_str()))
        .map(|a| {
            a.weights_bytes
                .saturating_add(a.context_bytes)
                .saturating_add(a.compute_bytes)
        })
        .fold(0, u64::saturating_add);
    if owned == 0 || owned > total - free || owned > charged || parse_pci_id(card).is_none() {
        return Recommendation::new(
            scope,
            "Unavailable",
            format!(
                "{memory} Cannot reconcile native buffer use with an identified physical card; no change is suggested."
            ),
        );
    }
    let margin = (total / 10).max(512 * MIB);
    let proposed = round_budget(owned.saturating_add(free.saturating_sub(margin)));
    let cap_room = effective_cap.saturating_sub(charged);
    let live_room = if policy.is_some() {
        per_share_free
    } else {
        free
    };
    let detail = format!(
        "{memory} Cusco owns {} of measured GPU buffers and charges {} for admission. For a new placement, {} remains under the configured cap before checking live free memory and estimated allocator headroom. Leaving {} uncommitted gives a snapshot ceiling of {}; treat it as a budget, not a target to fill.{}",
        size(owned),
        size(charged),
        size(cap_room),
        size(margin),
        size(proposed),
        if shares > 1 && policy.is_some() {
            " One placement cannot spend more than a single virtual device's free share."
        } else {
            ""
        }
    );
    if proposed < charged || free <= margin {
        return Recommendation::new(scope, "Little measured headroom", detail);
    }
    if configured.abs_diff(proposed) < GRANULARITY
        || (proposed > configured && cap_room >= live_room)
    {
        return Recommendation::new(scope, "Keep current capacity", detail);
    }
    let assessment = if proposed > configured {
        "Room to raise admission ceiling"
    } else {
        "Consider a lower admission ceiling"
    };
    let mut recommendation = Recommendation::new(scope, assessment, detail);
    if proposed > configured {
        recommendation.detail.push_str(" Raise it only if you need to admit additional device allocations; it will not change existing allocations.");
    }
    recommendation.yaml = if let Some(rules) = &snapshot.policy {
        let group = (0..)
            .map(|i| format!("cusco-sizing-{card}-{i}"))
            .find(|name| !rules.groups.contains_key(name))
            .expect("finite configured groups");
        recommendation.detail.push_str(" Merge the new PCI group and append its capacity-only override last; retain every existing group and rule.");
        Some(format!(
            "# Merge this entry into gpu_groups; keep existing entries.\ngpu_groups:\n  '{group}':\n    match: {{ pci_id: '{card}' }}\n# Append this item to gpu_overrides; keep existing items in order.\ngpu_overrides:\n  - group: '{group}'\n    device_capacity: {} MiB",
            proposed / MIB
        ))
    } else {
        recommendation
            .detail
            .push_str(" Update only this key in the existing execution section.");
        Some(execution_yaml("device_capacity", proposed))
    };
    recommendation
}

fn host_advice(snapshot: &SizingSnapshot, memory: Option<host::HostMemory>) -> Recommendation {
    const SCOPE: &str = "Host RAM";
    let configured = snapshot.config.host_bytes;
    let accounting = format!(
        "Configured host_capacity is {}; residency charges {} (an admission estimate, not RSS). It is also passed to each model's physical manager, so it is not a process-wide cap on serialized cache copies.",
        size(configured),
        size(snapshot.host_accounted),
    );
    let Some(memory) = memory else {
        return Recommendation::new(
            SCOPE,
            "Unavailable",
            format!(
                "{accounting} Linux MemAvailable or the complete cgroup memory hierarchy could not be established; no host setting is suggested."
            ),
        );
    };
    // No RSS add-back: the charge includes mapped weights and estimates,
    // and existing buffers already influence MemAvailable and memory.current.
    let margin = (memory.ceiling / 5).max(GIB);
    let proposed = round_budget(memory.room.saturating_sub(margin));
    let detail = format!(
        "{accounting} Linux reports {} MemAvailable of {}; {} remains after checking cgroup limits and usage. Leaving {} for other demand gives a conservative snapshot ceiling of {} without adding back Cusco's admission charge.",
        size(memory.available),
        size(memory.total),
        size(memory.room),
        size(margin),
        size(proposed)
    );
    if proposed == 0 || proposed < snapshot.host_accounted {
        return Recommendation::new(SCOPE, "Little measured headroom", detail);
    }
    if matches!(&snapshot.allocations, Err(TelemetryUnavailable::Busy)) {
        return Recommendation::new(
            SCOPE,
            "Unavailable",
            format!("{detail} {}", unavailable(TelemetryUnavailable::Busy)),
        );
    }
    if snapshot.models.len() != 1 {
        return Recommendation::new(
            SCOPE,
            "Review with one representative model",
            format!(
                "{detail} No setting is suggested with zero or multiple resident models; cache use across models cannot be inferred from one snapshot."
            ),
        );
    }
    if configured.abs_diff(proposed) < GRANULARITY {
        return Recommendation::new(SCOPE, "Keep current capacity", detail);
    }
    let assessment = if proposed > configured {
        "Room to raise admission ceiling"
    } else {
        "Consider a lower admission ceiling"
    };
    let mut recommendation = Recommendation::new(
        SCOPE,
        assessment,
        format!(
            "{detail} This applies to the observed workload, not future models or parallel workloads; update only this key and check memory pressure and spills under representative load."
        ),
    );
    recommendation.yaml = Some(execution_yaml("host_capacity", proposed));
    recommendation
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DaemonConfig;
    use cusco_executor::OperatingPoint;

    fn model(id: &str, card: &str, layers: i32) -> ResidentModelStatus {
        ResidentModelStatus {
            id: id.into(),
            revision: "rev".into(),
            epoch: 1,
            slots: 1,
            active_slots: 0,
            sessions: 0,
            retiring: false,
            context_resident: true,
            last_used: 0,
            operating_point: OperatingPoint {
                model_bytes: 5 * GIB,
                context_bytes: GIB,
                host_bytes: 6 * GIB,
                device_bytes: if layers > 0 { 5 * GIB } else { 0 },
                gpu_layers: layers,
                model_layers: 32,
                competent: layers >= 32,
            },
            device_id: Some(card.into()),
            context_tokens: Some(4096),
            kv_slots: Vec::new(),
        }
    }

    fn device(id: &str, total_gib: u64, free_gib: u64) -> AcceleratorMemory {
        AcceleratorMemory {
            device_id: id.into(),
            name: "Test device".into(),
            total_bytes: total_gib * GIB,
            free_bytes: free_gib * GIB,
            cuda_compute_capability: None,
        }
    }

    fn snapshot(id: &str) -> SizingSnapshot {
        SizingSnapshot {
            config: ResidencyConfig {
                device_bytes: 8 * GIB,
                host_bytes: 8 * GIB,
                storage_bytes: 64 * GIB,
                context_reserve_bytes: GIB,
                n_ctx: 8192,
                slots: 1,
                publication_interval_tokens: 32,
                gpu_layers: 16,
                require_competent: false,
            },
            policy: None,
            models: vec![model("model-a", id, 12)],
            host_accounted: 6 * GIB,
            allocations: Ok(vec![AcceleratorAllocation {
                device_id: id.into(),
                weights_bytes: 3 * GIB,
                context_bytes: 512 * MIB,
                compute_bytes: 512 * MIB,
            }]),
        }
    }

    fn host(total: u64, available: u64) -> host::HostMemory {
        host::HostMemory {
            total,
            available,
            ceiling: total,
            room: available,
        }
    }

    const A: &str = "0000:01:00.0";
    const B: &str = "0000:02:00.0";
    const YAML: &str = "\
version: 1
paths: {database: db, models: models, spill: spill, user_models: local, user_config: user.yaml}
execution: { device_capacity: 8 GiB, host_capacity: 8 GiB, storage_capacity: 64 GiB, context_reserve: 1 GiB }
";

    #[test]
    fn sizing_keeps_unsupported_cuda_cards_visible_without_suggesting_capacity() {
        let advice = advise(
            snapshot(B),
            vec![
                AcceleratorMemory {
                    cuda_compute_capability: Some((6, 0)),
                    ..device(A, 16, 10)
                },
                AcceleratorMemory {
                    cuda_compute_capability: Some((6, 1)),
                    ..device(B, 16, 10)
                },
            ],
            None,
        );
        for (id, assessment) in [
            (A, "Unsupported CUDA architecture"),
            (B, "Compatibility-filtered placement"),
        ] {
            let card = advice
                .recommendations
                .iter()
                .find(|r| r.scope.ends_with(&format!("({id})")))
                .unwrap();
            assert_eq!(card.assessment, assessment);
            assert!(card.yaml.is_none());
        }
    }

    #[test]
    fn virtual_shares_count_once_and_policy_snippet_preserves_existing_rules() {
        let mut config: DaemonConfig = serde_yaml::from_str(&format!(
            "{YAML}
gpu_groups:
  fleet: {{match: {{name: 'Test device'}}}}
  parked: {{match: {{pci_id: '{B}'}}}}
gpu_overrides:
  - group: fleet
    models: {{allow: [model-a]}}
    execution: {{gpu_layers: 24, context_tokens: 4096}}
    device_capacity: 8 GiB
  - group: parked
    enabled: false
"
        ))
        .unwrap();
        let old_policy = config.gpu_policy().unwrap();
        let mut stats = snapshot("0000:01:00.0-v0");
        let base = stats.config;
        stats.policy = Some(old_policy.clone());
        let advice = advise(
            stats,
            vec![
                device(B, 8, 8),
                device("0000:01:00.0-v1", 8, 6),
                device("0000:01:00.0-v0", 8, 5),
            ],
            None,
        );
        assert!(advice.models[0].detail.contains("Requested 24 GPU layers"));
        assert!(advice.models[0].detail.contains("12/32 offloaded"));
        let card = advice
            .recommendations
            .iter()
            .find(|r| r.scope.ends_with(&format!("({A})")))
            .unwrap();
        assert!(card.detail.contains("10.00 GiB free of 16.00 GiB"));
        assert!(card.detail.contains("a single virtual device's free share"));
        let parked = advice
            .recommendations
            .iter()
            .find(|r| r.scope.ends_with(&format!("({B})")))
            .unwrap();
        assert_eq!(parked.assessment, "Disabled by policy");
        assert!(parked.yaml.is_none());
        let patch: DaemonConfig =
            serde_yaml::from_str(&format!("{YAML}{}\n", card.yaml.as_deref().unwrap())).unwrap();
        config.gpu_groups.extend(patch.gpu_groups);
        config.gpu_overrides.extend(patch.gpu_overrides);
        let updated = config.validate().unwrap().gpu_policy().unwrap();
        let effective = updated.resolve(&base, "Test device", Some(A));
        assert_eq!(effective.device_capacity.0, 12 * GIB + 256 * MIB);
        assert_eq!(effective.context_tokens, 4096);
        assert_eq!(effective.gpu_layers, 24);
        assert!(effective.allows_model("model-a"));
        assert!(!effective.allows_model("model-b"));
        assert_eq!(
            updated.resolve(&base, "Test device", Some(B)),
            old_policy.resolve(&base, "Test device", Some(B)),
        );
    }

    #[test]
    fn sizing_reports_model_specific_slots_and_offload() {
        let config: DaemonConfig = serde_yaml::from_str(&format!(
            "{YAML}
gpu_groups:
  fleet: {{match: {{name: 'Test device'}}}}
gpu_overrides:
  - group: fleet
    execution: {{gpu_layers: 0}}
    model_overrides:
      - match: model-a
        execution: {{gpu_layers: 20, slots: 3}}
"
        ))
        .unwrap();
        let mut stats = snapshot(A);
        stats.policy = config.gpu_policy();
        stats.models[0].slots = 3;
        let advice = advise(stats, vec![device(A, 16, 8)], None);
        assert!(advice.models[0].detail.contains("Requested 20 GPU layers"));
        assert!(
            advice.models[0]
                .detail
                .contains("4096 tokens per slot, 3 execution slot(s)")
        );
        assert!(
            advice
                .recommendations
                .iter()
                .any(|r| { r.scope.starts_with("Device") && r.assessment != "CPU placement" })
        );
    }

    #[test]
    fn automatic_placement_never_proposes_a_global_cap_for_multiple_cards() {
        let mut stats = snapshot(A);
        stats.models[0].device_id = None;
        let advice = advise(stats, vec![device(B, 8, 7), device(A, 16, 10)], None);
        assert!(
            advice.models[0]
                .detail
                .contains("backend-selected device(s)")
        );
        let cards = advice
            .recommendations
            .iter()
            .filter(|r| r.scope.starts_with("Device"));
        assert_eq!(cards.clone().count(), 2);
        assert!(
            cards
                .clone()
                .all(|r| r.assessment == "Backend placement across cards")
        );
        assert!(cards.into_iter().all(|r| r.yaml.is_none()));
    }

    #[test]
    fn automatic_placement_does_not_size_from_aggregate_virtual_device_room() {
        let mut stats = snapshot("0000:01:00.0-v0");
        stats.models[0].device_id = None;
        let advice = advise(
            stats,
            vec![
                device("0000:01:00.0-v1", 8, 6),
                device("0000:01:00.0-v0", 8, 5),
            ],
            None,
        );
        assert!(advice.recommendations.iter().any(|r| {
            r.assessment == "Backend placement across virtual devices" && r.yaml.is_none()
        }));
    }

    #[test]
    fn pressure_busy_unknown_cpu_and_no_models_do_not_get_device_yaml() {
        let mut busy = snapshot(A);
        busy.allocations = Err(TelemetryUnavailable::Busy);
        let advice = advise(
            busy,
            vec![device(A, 16, 10)],
            Some(host(64 * GIB, 48 * GIB)),
        );
        assert_eq!(advice.models.len(), 1);
        assert!(advice.recommendations.iter().all(|r| r.yaml.is_none()));
        let low = advise(snapshot(A), vec![device(A, 16, 1)], None);
        assert!(
            low.recommendations
                .iter()
                .any(|r| r.assessment == "Little measured headroom" && r.yaml.is_none())
        );
        let unknown = advise(snapshot(A), vec![device(A, 0, 0)], None);
        assert!(unknown.recommendations.iter().all(|r| r.yaml.is_none()));
        let mut cpu = snapshot(A);
        cpu.config.gpu_layers = 0;
        cpu.models = vec![model("cpu", A, 0)];
        let advice = advise(cpu, vec![device(A, 16, 10)], None);
        assert!(advice.models[0].detail.contains("CPU-only requested"));
        assert!(advice.recommendations.iter().all(|r| r.yaml.is_none()));
        let mut empty = snapshot(A);
        empty.models.clear();
        let advice = advise(
            empty,
            vec![device(A, 16, 10)],
            Some(host(64 * GIB, 48 * GIB)),
        );
        assert!(advice.models.is_empty());
        assert!(advice.recommendations.iter().all(|r| r.yaml.is_none()));
    }

    #[test]
    fn host_cap_does_not_add_back_the_model_charge_or_claim_a_process_limit() {
        let memory = host(64 * GIB, 48 * GIB);
        let mut stats = snapshot(A);
        let advice = host_advice(&stats, Some(memory));
        assert_eq!(
            advice.yaml.as_deref(),
            Some("execution:\n  host_capacity: 35840 MiB")
        );
        assert!(advice.detail.contains("not a process-wide cap"));
        stats.models.push(model("model-b", B, 0));
        assert!(host_advice(&stats, Some(memory)).yaml.is_none());
        let restricted = host::HostMemory {
            ceiling: 8 * GIB,
            room: GIB,
            ..memory
        };
        assert!(host_advice(&stats, Some(restricted)).yaml.is_none());
    }
}
