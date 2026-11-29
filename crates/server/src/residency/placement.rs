//! Policy-mode GPU placement: per-card admission, in-flight reservations, and
//! reclaim. Each physical card has its own budget; host and storage budgets
//! remain daemon-wide.

use super::{ResidencyConfig, ResidencyState, ResidentEngine, ResidentModel};
use crate::{Error, ModelRecord, RequestControl, ResolvedGpuPolicy, gpu_policy::GpuPolicy};
use cusco_executor::{AcceleratorMemory, OperatingPoint};
use std::{
    cmp::Reverse,
    sync::{Arc, atomic::Ordering},
    time::Duration,
};

/// How often a request waiting for another request's load of the same model
/// epoch rechecks its own cancellation and deadline.
const LOAD_WAIT_POLL: Duration = Duration::from_millis(50);

pub(super) struct Placement {
    pub(super) device_id: String,
    /// Physical card. CUDA virtual devices of one card share its budget.
    pub(super) card: String,
    /// The card's device budget resolved at admission.
    pub(super) device_budget: u64,
    pub(super) context_tokens: u32,
}

/// Budget held by an admitted load until its native allocation is committed
/// or abandoned, so concurrent placements cannot spend the same capacity.
pub(super) struct Reservation {
    card: String,
    point: OperatingPoint,
}

/// Physical PCI address of a backend device ID, without CUDA's `-vN`
/// virtual-device suffix. Other backend IDs are not PCI addresses.
pub(super) fn physical_pci_id(device_id: &str) -> Option<&str> {
    let pci = match device_id.split_once("-v") {
        Some((pci, index))
            if !index.is_empty() && index.bytes().all(|byte| byte.is_ascii_digit()) =>
        {
            pci
        }
        Some(_) => return None,
        None => device_id,
    };
    let (domain, bus_device) = pci.split_once(':')?;
    let bytes = bus_device.as_bytes();
    (matches!(domain.len(), 4 | 8)
        && domain.bytes().all(|byte| byte.is_ascii_hexdigit())
        && bytes.len() == 7
        && bytes[2] == b':'
        && bytes[5] == b'.'
        && bytes
            .iter()
            .enumerate()
            .all(|(index, byte)| matches!(index, 2 | 5) || byte.is_ascii_hexdigit()))
    .then_some(pci)
}

fn card_of(device_id: &str) -> &str {
    physical_pci_id(device_id).unwrap_or(device_id)
}

impl ResidencyState {
    /// Accounted device bytes on a card, and the part of that total still
    /// held by in-flight loads whose allocations live free memory may not show.
    fn card_usage(&self, card: &str) -> (u64, u64) {
        let committed = self
            .entries
            .values()
            .filter(|entry| on_card(entry, card))
            .fold(0u64, |total, entry| {
                total.saturating_add(ResidentEngine::effective_point(entry).device_bytes)
            });
        let pending = self
            .reservations
            .values()
            .filter(|reservation| reservation.card == card)
            .fold(0u64, |total, reservation| {
                total.saturating_add(reservation.point.device_bytes)
            });
        (committed.saturating_add(pending), pending)
    }

    /// Daemon-wide host and storage bytes, including in-flight loads.
    fn pooled_usage(&self) -> (u64, u64) {
        self.entries
            .values()
            .map(|entry| ResidentEngine::effective_point(entry))
            .chain(
                self.reservations
                    .values()
                    .map(|reservation| reservation.point),
            )
            .fold((0u64, 0u64), |(host, storage), point| {
                (
                    host.saturating_add(point.host_bytes),
                    storage.saturating_add(point.model_bytes),
                )
            })
    }
}

fn on_card(entry: &ResidentModel, card: &str) -> bool {
    entry
        .placement
        .as_ref()
        .is_some_and(|placement| placement.card == card)
}

/// Removes the loading marker and any reservation, even on early return.
/// Never drop it while the same thread holds the residency lock.
struct PendingLoad<'a> {
    engine: &'a ResidentEngine,
    key: (String, u64),
    reservation: Option<u64>,
    finished: bool,
}

impl PendingLoad<'_> {
    fn finish(&mut self, state: &mut ResidencyState) {
        if let Some(id) = self.reservation.take() {
            state.reservations.remove(&id);
        }
        state.loading.remove(&self.key);
        self.finished = true;
        self.engine.load_finished.notify_all();
    }
}

impl Drop for PendingLoad<'_> {
    fn drop(&mut self) {
        if !self.finished {
            let mut state = self.engine.state.lock();
            self.finish(&mut state);
        }
    }
}

struct PolicyLoad {
    device_id: String,
    card: String,
    device_budget: u64,
    config: ResidencyConfig,
    estimate: OperatingPoint,
}

enum PolicyPlan {
    Load(PolicyLoad),
    /// Spill one idle model's contexts. This only changes manager accounting:
    /// the native context allocation, and so live free memory, is unchanged.
    Demote(Arc<ResidentModel>),
    /// Unload these idle models together, then admit against fresh samples.
    Evict(Vec<(String, u64)>),
}

/// Offloaded layers, then remaining card room, then the lowest device ID.
type PlacementRank<'a> = (i32, u64, Reverse<&'a str>);

#[derive(Clone, Copy)]
struct ReclaimAllowance {
    demote: bool,
    evict: bool,
}

fn eligible_devices(
    policy: &GpuPolicy,
    base: &ResidencyConfig,
    inventory: Vec<AcceleratorMemory>,
    model_id: &str,
) -> Vec<(AcceleratorMemory, ResolvedGpuPolicy)> {
    let mut eligible = inventory
        .into_iter()
        .filter_map(|device| {
            let effective = policy.resolve(base, &device.name, physical_pci_id(&device.device_id));
            (effective.enabled
                && effective.allows_model(model_id)
                && device.total_bytes > 0
                && !device.device_id.is_empty())
            .then_some((device, effective))
        })
        .collect::<Vec<_>>();
    // An explicit zero-layer card is used only when no card offers offload.
    if eligible
        .iter()
        .any(|(_, effective)| effective.gpu_layers > 0)
    {
        eligible.retain(|(_, effective)| effective.gpu_layers > 0);
    }
    eligible
}

impl ResidentEngine {
    pub(super) fn load_with_policy(
        &self,
        policy: &GpuPolicy,
        model: &ModelRecord,
        control: Option<&RequestControl>,
    ) -> Result<Arc<ResidentModel>, Error> {
        let key = (model.id.clone(), model.epoch);
        {
            let mut state = self.state.lock();
            loop {
                if let Some(entry) = state.entries.get(&key).cloned() {
                    state.clock = state.clock.wrapping_add(1);
                    entry.last_used.store(state.clock, Ordering::Release);
                    state.metrics.reuses += 1;
                    return Ok(entry);
                }
                if state.loading.insert(key.clone()) {
                    break;
                }
                // Another request is loading this epoch. Release the lock so it
                // can commit, and keep observing this request's cancellation.
                self.load_finished.wait_for(&mut state, LOAD_WAIT_POLL);
                if let Some(control) = control {
                    control.check()?;
                }
            }
        }
        let mut pending = PendingLoad {
            engine: self,
            key: key.clone(),
            reservation: None,
            finished: false,
        };
        let dimensions = self.model_dimensions(model)?;
        let mut allowance = ReclaimAllowance {
            demote: true,
            evict: true,
        };
        let load = loop {
            if let Some(control) = control {
                control.check()?;
            }
            let inventory = self.loader.accelerator_memory();
            let mut state = self.state.lock();
            let eligible = eligible_devices(policy, &self.config, inventory, &model.id);
            if eligible.is_empty() {
                return Err(Error::State(format!(
                    "no eligible GPU under placement policy for model `{}`",
                    model.id
                )));
            }
            match self.plan_policy_load(&state, &eligible, model, dimensions, allowance)? {
                PolicyPlan::Load(load) => {
                    let id = state.next_reservation;
                    state.next_reservation = id.wrapping_add(1);
                    state.reservations.insert(
                        id,
                        Reservation {
                            card: load.card.clone(),
                            point: Self::with_headroom(load.estimate),
                        },
                    );
                    pending.reservation = Some(id);
                    break load;
                }
                PolicyPlan::Demote(entry) => {
                    drop(state);
                    let count = entry.engine.demote_inactive()?;
                    let mut state = self.state.lock();
                    if count == 0 {
                        allowance.demote = false;
                        continue;
                    }
                    // A request that started meanwhile keeps the context
                    // accounted as resident, which is conservative.
                    if entry.active.load(Ordering::Acquire) == 0
                        && entry.sessions.load(Ordering::Acquire) == 0
                    {
                        entry.context_resident.store(false, Ordering::Release);
                    }
                    state.metrics.context_spills =
                        state.metrics.context_spills.saturating_add(count as u64);
                    Self::refresh_metrics(&mut state);
                }
                PolicyPlan::Evict(keys) => {
                    let victims = keys
                        .iter()
                        .filter_map(|key| state.entries.remove(key))
                        .collect::<Vec<_>>();
                    state.metrics.unloads += victims.len() as u64;
                    Self::refresh_metrics(&mut state);
                    // Evict at most once per load. If live memory does not
                    // recover as accounted, fail rather than cascade.
                    allowance.evict = false;
                    drop(state);
                    // Release native allocations before resampling free memory.
                    drop(victims);
                }
            }
        };

        // The native load runs without the residency lock; the reservation
        // keeps concurrent placements from spending this card's budget.
        let selected_config = ResidencyConfig {
            gpu_layers: load.estimate.gpu_layers,
            ..load.config
        };
        let loaded = self
            .loader
            .load_on_device(model, selected_config, &load.device_id)
            .and_then(|(engine, native)| {
                if let Some(control) = control {
                    control.check()?;
                }
                let point = Self::with_headroom(Self::conservative_point(native, load.estimate));
                if point.gpu_layers != selected_config.gpu_layers
                    || (selected_config.require_competent && !point.competent)
                    || !Self::fits_with(selected_config, point, std::iter::empty())
                {
                    return Err(Error::State(format!(
                        "measured operating point exceeds placement limits on GPU `{}`",
                        load.device_id
                    )));
                }
                Ok((engine, point))
            });
        let mut state = self.state.lock();
        pending.finish(&mut state);
        match loaded {
            Ok((engine, point)) => Ok(Self::insert_entry(
                &mut state,
                key,
                model,
                engine,
                point,
                Some(Placement {
                    device_id: load.device_id,
                    card: load.card,
                    device_budget: load.device_budget,
                    context_tokens: selected_config.n_ctx,
                }),
            )),
            Err(error) => {
                state.metrics.load_failures += 1;
                Err(error)
            }
        }
    }

    fn plan_policy_load(
        &self,
        state: &ResidencyState,
        eligible: &[(AcceleratorMemory, ResolvedGpuPolicy)],
        model: &ModelRecord,
        (model_bytes, model_layers): (u64, u32),
        allowance: ReclaimAllowance,
    ) -> Result<PolicyPlan, Error> {
        let (host_used, storage_used) = state.pooled_usage();
        let mut idle = state
            .entries
            .iter()
            .filter(|(_, entry)| {
                entry.record.id != model.id
                    && entry.active.load(Ordering::Acquire) == 0
                    && entry.sessions.load(Ordering::Acquire) == 0
                    && Arc::strong_count(entry) == 1
            })
            .collect::<Vec<_>>();
        idle.sort_by_key(|(key, entry)| (entry.last_used.load(Ordering::Acquire), *key));

        let mut best: Option<(PlacementRank<'_>, PolicyLoad)> = None;
        let mut demotion: Option<Arc<ResidentModel>> = None;
        let mut eviction: Option<Vec<(String, u64)>> = None;
        for (device, effective) in eligible {
            let card = card_of(&device.device_id);
            let (card_used, card_pending) = state.card_usage(card);
            // Live free memory may not yet show in-flight allocations.
            let live_free = device
                .free_bytes
                .min(device.total_bytes)
                .saturating_sub(card_pending);
            // The base reserve describes the base context window. Project
            // its per-token cost over this card's effective window; the
            // measured allocation still has the final word.
            let reserve = (u128::from(self.config.context_reserve_bytes)
                * u128::from(effective.context_tokens))
            .div_ceil(u128::from(self.config.n_ctx))
            .min(u128::from(u64::MAX)) as u64;
            let base = ResidencyConfig {
                device_bytes: effective.device_capacity.0.min(device.total_bytes),
                context_reserve_bytes: reserve,
                n_ctx: effective.context_tokens,
                publication_interval_tokens: effective.publication_interval_tokens,
                gpu_layers: effective.gpu_layers,
                ..self.config
            };
            let card_room = base.device_bytes.saturating_sub(card_used);
            let config = ResidencyConfig {
                device_bytes: card_room.min(live_free),
                host_bytes: self.config.host_bytes.saturating_sub(host_used),
                storage_bytes: self.config.storage_bytes.saturating_sub(storage_used),
                ..base
            };
            if let Ok(point) = Self::estimate_with(config, model_bytes, model_layers)
                && (point.gpu_layers > 0 || config.gpu_layers == 0)
                && Self::fits_with(config, Self::with_headroom(point), std::iter::empty())
            {
                // Most offloaded layers, then the card with the most room left,
                // then a stable device ID.
                let rank = (
                    point.gpu_layers,
                    config.device_bytes,
                    Reverse(device.device_id.as_str()),
                );
                if best.as_ref().is_none_or(|(current, _)| rank > *current) {
                    best = Some((
                        rank,
                        PolicyLoad {
                            device_id: device.device_id.clone(),
                            card: card.to_owned(),
                            device_budget: base.device_bytes,
                            config,
                            estimate: point,
                        },
                    ));
                }
                continue;
            }
            if best.is_some() || !(allowance.demote || allowance.evict) {
                continue;
            }
            let minimum = ResidencyConfig {
                gpu_layers: if base.require_competent {
                    base.gpu_layers
                } else {
                    base.gpu_layers.min(1)
                },
                ..base
            };
            let Ok(point) = Self::estimate_with(minimum, model_bytes, model_layers) else {
                continue;
            };
            let point = Self::with_headroom(point);
            // Never reclaim for a placement this card's budget can never hold.
            if (base.gpu_layers > 0 && point.gpu_layers == 0)
                || !Self::fits_with(base, point, std::iter::empty())
            {
                continue;
            }
            let mut card_need = point.device_bytes.saturating_sub(card_room);
            let mut live_need = point.device_bytes.saturating_sub(live_free);
            let mut host_need = point.host_bytes.saturating_sub(config.host_bytes);
            let mut storage_need = point.model_bytes.saturating_sub(config.storage_bytes);

            // Prefer spilling an idle context over unloading a model. Spilling
            // moves context bytes into storage and cannot raise live free memory.
            if allowance.demote && demotion.is_none() && live_need == 0 {
                let storage_room = config.storage_bytes.saturating_sub(point.model_bytes);
                demotion = idle
                    .iter()
                    .find(|(_, entry)| {
                        let resident = entry.point;
                        entry.context_resident.load(Ordering::Acquire)
                            && resident.context_bytes > 0
                            && resident.context_bytes <= storage_room
                            && if resident.device_bytes == 0 {
                                host_need > 0
                            } else {
                                card_need > 0 && on_card(entry, card)
                            }
                    })
                    .map(|(_, entry)| Arc::clone(entry));
            }
            if !allowance.evict {
                continue;
            }
            // Smallest least-recently-used set of idle models whose release
            // covers every shortfall. An unrelated card's model never helps a
            // local shortfall.
            let mut victims = Vec::new();
            for (key, entry) in &idle {
                if card_need == 0 && live_need == 0 && host_need == 0 && storage_need == 0 {
                    break;
                }
                let reclaim = Self::effective_point(entry);
                let local = on_card(entry, card);
                let helps = (local && (card_need > 0 || live_need > 0) && reclaim.device_bytes > 0)
                    || (host_need > 0 && reclaim.host_bytes > 0)
                    || (storage_need > 0 && reclaim.model_bytes > 0);
                if !helps {
                    continue;
                }
                if local {
                    card_need = card_need.saturating_sub(reclaim.device_bytes);
                    live_need = live_need.saturating_sub(entry.point.device_bytes);
                }
                host_need = host_need.saturating_sub(reclaim.host_bytes);
                storage_need = storage_need.saturating_sub(reclaim.model_bytes);
                victims.push((*key).clone());
            }
            if !victims.is_empty()
                && card_need == 0
                && live_need == 0
                && host_need == 0
                && storage_need == 0
                && eviction
                    .as_ref()
                    .is_none_or(|current| victims.len() < current.len())
            {
                eviction = Some(victims);
            }
        }
        if let Some((_, load)) = best {
            return Ok(PolicyPlan::Load(load));
        }
        if let Some(entry) = demotion {
            return Ok(PolicyPlan::Demote(entry));
        }
        if let Some(victims) = eviction {
            return Ok(PolicyPlan::Evict(victims));
        }
        Err(Error::State(format!(
            "no eligible GPU with sufficient residency capacity for model `{}`",
            model.id
        )))
    }

    /// Whether a placed model fits its card's budget and the daemon-wide host
    /// and storage budgets alongside every other resident and in-flight load.
    pub(super) fn fits_placed(
        config: ResidencyConfig,
        state: &ResidencyState,
        target: &Arc<ResidentModel>,
        placement: &Placement,
        point: OperatingPoint,
    ) -> bool {
        let (mut device, mut host, mut storage) =
            (point.device_bytes, point.host_bytes, point.model_bytes);
        let others = state
            .entries
            .values()
            .filter(|entry| !Arc::ptr_eq(entry, target))
            .map(|entry| {
                (
                    on_card(entry, &placement.card),
                    Self::effective_point(entry),
                )
            })
            .chain(
                state
                    .reservations
                    .values()
                    .map(|reservation| (reservation.card == placement.card, reservation.point)),
            );
        for (local, other) in others {
            if local {
                device = device.saturating_add(other.device_bytes);
            }
            host = host.saturating_add(other.host_bytes);
            storage = storage.saturating_add(other.model_bytes);
        }
        device <= placement.device_budget
            && host <= config.host_bytes
            && storage <= config.storage_bytes
    }
}
