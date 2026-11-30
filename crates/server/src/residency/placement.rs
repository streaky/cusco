//! Policy-mode GPU placement: per-card admission, in-flight reservations, and
//! reclaim. Each physical card has its own budget; host and storage budgets
//! remain daemon-wide.

use super::{ResidencyConfig, ResidencyState, ResidentEngine, ResidentModel, spill_fits};
use crate::{
    Error, ModelRecord, RequestControl, ResolvedGpuPolicy,
    gpu_policy::{GpuPolicy, supports_gpu_placement},
};
use cusco_executor::{AcceleratorMemory, OperatingPoint};
use std::{
    cmp::Reverse,
    collections::{HashMap, HashSet},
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
    /// Measured executor-owned device buffers, excluding estimated headroom.
    reclaimable_device_bytes: u64,
    pub(super) context_tokens: u32,
}

/// Budget held by an admitted load until its native allocation is committed
/// or abandoned, so concurrent placements cannot spend the same capacity.
pub(super) struct Reservation {
    pub(super) card: String,
    pub(super) point: OperatingPoint,
}

/// Physical PCI address of a backend device ID, without CUDA's `-vN`
/// virtual-device suffix. Other backend IDs are not PCI addresses.
pub(crate) fn physical_pci_id(device_id: &str) -> Option<&str> {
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
    pub(super) fn pooled_usage(&self) -> (u64, u64) {
        self.entries
            .values()
            .map(|entry| ResidentEngine::effective_point(entry))
            .chain(
                self.reservations
                    .values()
                    .map(|reservation| reservation.point),
            )
            .fold((0u64, self.spill_reserved), |(host, storage), point| {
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

fn fits_remaining(
    config: ResidencyConfig,
    card_budget: u64,
    device: u64,
    host: u64,
    storage: u64,
    point: OperatingPoint,
) -> bool {
    device <= card_budget
        && point.device_bytes <= card_budget - device
        && host <= config.host_bytes
        && point.host_bytes <= config.host_bytes - host
        && storage <= config.storage_bytes
        && point.model_bytes <= config.storage_bytes - storage
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Shortfall {
    card: u64,
    /// Physical bytes needed to restore the selected share's live-free room.
    live: u128,
    host: u64,
    storage: u64,
}

impl Shortfall {
    fn reclaim(entry: &ResidentModel, card: &str) -> Self {
        let point = ResidentEngine::effective_point(entry);
        let local = entry
            .placement
            .as_ref()
            .filter(|placement| placement.card == card);
        Self {
            card: local.map_or(0, |_| point.device_bytes),
            live: local.map_or(0, |placement| {
                u128::from(placement.reclaimable_device_bytes)
            }),
            host: point.host_bytes,
            storage: point.model_bytes,
        }
    }

    fn minus(self, rhs: Self) -> Self {
        Self {
            card: self.card.saturating_sub(rhs.card),
            live: self.live.saturating_sub(rhs.live),
            host: self.host.saturating_sub(rhs.host),
            storage: self.storage.saturating_sub(rhs.storage),
        }
    }

    fn plus(self, rhs: Self) -> Self {
        Self {
            card: self.card.saturating_add(rhs.card),
            live: self.live.saturating_add(rhs.live),
            host: self.host.saturating_add(rhs.host),
            storage: self.storage.saturating_add(rhs.storage),
        }
    }
}

/// Removes the loading marker and any reservation, even on early return.
/// Never drop it while the same thread holds the residency lock.
pub(super) struct PendingLoad<'a> {
    engine: &'a ResidentEngine,
    key: (String, u64),
    pub(super) reservation: Option<u64>,
    finished: bool,
}

impl PendingLoad<'_> {
    pub(super) fn finish(&mut self, state: &mut ResidencyState) {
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

pub(super) enum LoadStart<'a> {
    Reuse(Arc<ResidentModel>),
    Pending(PendingLoad<'a>),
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
    /// Spill one idle host context. Accelerator buffers cannot be freed this way.
    Demote((String, u64), Arc<ResidentModel>),
    /// Unload these idle models together, then admit against fresh samples.
    Evict(Vec<(String, u64)>),
}

/// Offloaded layers, then remaining card room, then the lowest device ID.
type PlacementRank<'a> = (i32, u64, Reverse<&'a str>);

struct EligibleDevice<'a> {
    device: &'a AcceleratorMemory,
    effective: ResolvedGpuPolicy,
    shares: u64,
}

fn eligible_devices<'a>(
    policy: &GpuPolicy,
    base: &ResidencyConfig,
    inventory: &'a [AcceleratorMemory],
    model_id: &str,
    slots: Option<u32>,
) -> Vec<EligibleDevice<'a>> {
    // CUDA reports one equal share of total/free memory per virtual device.
    // Count all siblings, even ones ineligible for this model.
    let mut shares = HashMap::new();
    for device in inventory {
        *shares.entry(card_of(&device.device_id)).or_insert(0u64) += 1;
    }
    let mut eligible = inventory
        .iter()
        .filter(|device| supports_gpu_placement(device))
        .filter_map(|device| {
            let effective = policy.resolve_for_model(
                base,
                &device.name,
                physical_pci_id(&device.device_id),
                model_id,
            );
            (effective.enabled
                && effective.allows_model(model_id)
                && slots.is_none_or(|slots| slots == effective.slots)
                && device.total_bytes > 0
                && !device.device_id.is_empty())
            .then(|| EligibleDevice {
                device,
                effective,
                shares: shares[card_of(&device.device_id)],
            })
        })
        .collect::<Vec<_>>();
    // An explicit zero-layer card is used only when no card offers offload.
    if eligible
        .iter()
        .any(|candidate| candidate.effective.gpu_layers > 0)
    {
        eligible.retain(|candidate| candidate.effective.gpu_layers > 0);
    }
    eligible
}

impl ResidentEngine {
    pub(super) fn begin_load(
        &self,
        key: &(String, u64),
        control: Option<&RequestControl>,
    ) -> Result<LoadStart<'_>, Error> {
        let mut state = self.state.lock();
        loop {
            if let Some(entry) = state.entries.get(key).cloned() {
                state.clock = state.clock.wrapping_add(1);
                entry.last_used.store(state.clock, Ordering::Release);
                state.metrics.reuses += 1;
                return Ok(LoadStart::Reuse(entry));
            }
            if state.loading.insert(key.clone()) {
                return Ok(LoadStart::Pending(PendingLoad {
                    engine: self,
                    key: key.clone(),
                    reservation: None,
                    finished: false,
                }));
            }
            self.load_finished.wait_for(&mut state, LOAD_WAIT_POLL);
            if let Some(control) = control {
                control.check()?;
            }
        }
    }

    pub(super) fn load_with_policy(
        &self,
        policy: &GpuPolicy,
        model: &ModelRecord,
        control: Option<&RequestControl>,
    ) -> Result<Arc<ResidentModel>, Error> {
        let key = (model.id.clone(), model.epoch);
        let mut pending = match self.begin_load(&key, control)? {
            LoadStart::Reuse(entry) => return Ok(entry),
            LoadStart::Pending(pending) => pending,
        };
        let dimensions = self.model_dimensions(model)?;
        let mut may_evict = true;
        let mut tried_demotions = HashSet::new();
        let load = loop {
            if let Some(control) = control {
                control.check()?;
            }
            let inventory = self.loader.accelerator_memory();
            let mut state = self.state.lock();
            let pinned_slots = state.slot_counts.get(&key).copied();
            let eligible =
                eligible_devices(policy, &self.config, &inventory, &model.id, pinned_slots);
            if eligible.is_empty() {
                if let Some(slots) = pinned_slots {
                    return Err(Error::State(format!(
                        "no eligible GPU offers the {slots} execution slots assigned to model `{}`",
                        model.id,
                    )));
                }
                return Err(Error::State(format!(
                    "no eligible GPU under placement policy for model `{}`",
                    model.id
                )));
            }
            match self.plan_policy_load(
                &state,
                &eligible,
                model,
                dimensions,
                may_evict,
                &tried_demotions,
            )? {
                PolicyPlan::Load(load) => {
                    let id = state.next_reservation;
                    state.next_reservation = id.wrapping_add(1);
                    state.reservations.insert(
                        id,
                        Reservation {
                            card: load.card.clone(),
                            point: Self::charged_point(
                                load.config,
                                Self::with_headroom(load.estimate),
                            ),
                        },
                    );
                    pending.reservation = Some(id);
                    break load;
                }
                PolicyPlan::Demote(key, entry) => {
                    tried_demotions.insert(key);
                    Self::spill_context(&mut state, &entry)?;
                }
                PolicyPlan::Evict(keys) => {
                    let mut victims = Vec::with_capacity(keys.len());
                    for key in keys {
                        let entry = state.entries.remove(&key).unwrap();
                        let id = state.next_reservation;
                        state.next_reservation = id.wrapping_add(1);
                        state.reservations.insert(
                            id,
                            Reservation {
                                card: entry.placement.as_ref().unwrap().card.clone(),
                                point: Self::effective_point(&entry),
                            },
                        );
                        victims.push((id, entry));
                    }
                    state.metrics.unloads += victims.len() as u64;
                    Self::refresh_metrics(&mut state);
                    // Evict at most once per load. If live memory does not
                    // recover as accounted, fail rather than cascade.
                    may_evict = false;
                    for (id, entry) in victims {
                        // Keep charging the victim until its native buffers are released.
                        parking_lot::MutexGuard::unlocked(&mut state, || drop(entry));
                        state.reservations.remove(&id);
                    }
                }
            }
        };

        // The native load runs without the residency lock; the reservation
        // keeps concurrent placements from spending this card's budget.
        let selected_config = ResidencyConfig {
            gpu_layers: load.estimate.gpu_layers,
            ..load.config
        };
        let id = pending.reservation.unwrap();
        let mut admit = |native| {
            if let Some(control) = control {
                control.check()?;
            }
            let point = Self::charged_point(
                selected_config,
                Self::with_headroom(Self::conservative_point(native, load.estimate)),
            );
            self.reprice_reservation(id, point, |state| {
                let (device, _) = state.card_usage(&load.card);
                let (host, storage) = state.pooled_usage();
                Self::fits_with(selected_config, point, std::iter::empty())
                    && fits_remaining(
                        self.config,
                        load.device_budget,
                        device,
                        host,
                        storage,
                        point,
                    )
            })
        };
        let loaded = self
            .loader
            .load(model, selected_config, Some(&load.device_id), &mut admit);
        let mut state = self.state.lock();
        match loaded {
            Ok((engine, native)) => {
                let point = Self::with_headroom(Self::conservative_point(native, load.estimate));
                let charged = Self::charged_point(selected_config, point);
                // Release only our own estimate. The card and both pooled budgets
                // must still fit alongside every other commit and reservation.
                let mut reservation = state.reservations.remove(&id).unwrap();
                let cancelled = control.and_then(|control| control.check().err());
                let (device, _) = state.card_usage(&load.card);
                let (host, storage) = state.pooled_usage();
                if cancelled.is_some()
                    || point.gpu_layers != selected_config.gpu_layers
                    || (selected_config.require_competent && !point.competent)
                    || !Self::fits_with(selected_config, charged, std::iter::empty())
                    || !fits_remaining(
                        self.config,
                        load.device_budget,
                        device,
                        host,
                        storage,
                        charged,
                    )
                {
                    // Keep charging the measured allocation until it is released.
                    reservation.point = charged;
                    state.reservations.insert(id, reservation);
                    state.metrics.load_failures += 1;
                    drop(state);
                    drop(engine);
                    return Err(cancelled.unwrap_or_else(|| {
                        Error::State(format!(
                            "measured operating point exceeds current placement limits on GPU `{}`",
                            load.device_id
                        ))
                    }));
                }
                pending.finish(&mut state);
                state.slot_counts.insert(key.clone(), selected_config.slots);
                Ok(Self::insert_entry(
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
                        reclaimable_device_bytes: native.device_bytes,
                    }),
                    selected_config,
                ))
            }
            Err(error) => {
                pending.finish(&mut state);
                state.metrics.load_failures += 1;
                Err(error)
            }
        }
    }

    fn plan_policy_load(
        &self,
        state: &ResidencyState,
        eligible: &[EligibleDevice<'_>],
        model: &ModelRecord,
        (model_bytes, model_layers): (u64, u32),
        may_evict: bool,
        tried_demotions: &HashSet<(String, u64)>,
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
        let mut demotion = None;
        let mut eviction: Option<Vec<(String, u64)>> = None;
        for EligibleDevice {
            device,
            effective,
            shares,
        } in eligible
        {
            let card = card_of(&device.device_id);
            let (card_used, card_pending) = state.card_usage(card);
            // Live free memory may not yet show in-flight allocations.
            let live_free = device
                .free_bytes
                .min(device.total_bytes)
                .saturating_sub(card_pending.div_ceil(*shares));
            // The base reserve describes the base context window. Project
            // its per-token cost over this card's effective window; the
            // measured allocation still has the final word.
            let reserve = (u128::from(self.config.context_reserve_bytes)
                * u128::from(effective.context_tokens))
            .div_ceil(u128::from(self.config.n_ctx))
            .min(u128::from(u64::MAX)) as u64;
            let base = ResidencyConfig {
                device_bytes: effective
                    .device_capacity
                    .0
                    .min(device.total_bytes.saturating_mul(*shares)),
                context_reserve_bytes: reserve,
                n_ctx: effective.context_tokens,
                slots: effective.slots,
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
                && Self::fits_with(
                    config,
                    Self::charged_point(config, Self::with_headroom(point)),
                    std::iter::empty(),
                )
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
            if best.is_some() {
                continue;
            }
            let minimum = ResidencyConfig {
                gpu_layers: if base.require_competent {
                    base.gpu_layers
                } else {
                    base.gpu_layers.min(1)
                },
                device_bytes: base.device_bytes.min(device.total_bytes),
                ..base
            };
            let Ok(point) = Self::estimate_with(minimum, model_bytes, model_layers) else {
                continue;
            };
            let point = Self::charged_point(minimum, Self::with_headroom(point));
            // Never reclaim for a placement this card's budget can never hold.
            if (base.gpu_layers > 0 && point.gpu_layers == 0)
                || !Self::fits_with(minimum, point, std::iter::empty())
            {
                continue;
            }
            let need = Shortfall {
                card: point.device_bytes.saturating_sub(card_room),
                live: u128::from(point.device_bytes.saturating_sub(live_free))
                    * u128::from(*shares),
                host: point.host_bytes.saturating_sub(config.host_bytes),
                storage: point.model_bytes.saturating_sub(config.storage_bytes),
            };

            if demotion.is_none() && need.host > 0 && need.card == 0 && need.live == 0 {
                let storage_room = config.storage_bytes.saturating_sub(point.model_bytes);
                demotion = idle
                    .iter()
                    .find(|(key, entry)| {
                        !tried_demotions.contains(*key) && spill_fits(entry, storage_room)
                    })
                    .map(|(key, entry)| ((*key).clone(), Arc::clone(entry)));
            }
            if !may_evict || demotion.is_some() {
                continue;
            }
            // Build an LRU reclaim plan, then remove any victims whose
            // contribution is redundant once all shortfalls are covered.
            let mut remaining = need;
            let mut victims = Vec::new();
            let mut reclaimed = Shortfall::default();
            for (key, entry) in &idle {
                let reclaim = Shortfall::reclaim(entry, card);
                let next = remaining.minus(reclaim);
                if next != remaining {
                    victims.push((*key, reclaim));
                    reclaimed = reclaimed.plus(reclaim);
                    remaining = next;
                    if remaining == Shortfall::default() {
                        break;
                    }
                }
            }
            if remaining != Shortfall::default() || victims.is_empty() {
                continue;
            }
            // Prefer keeping the older choices if either one alone would do.
            for index in (0..victims.len()).rev() {
                let without = reclaimed.minus(victims[index].1);
                if need.minus(without) == Shortfall::default() {
                    reclaimed = without;
                    victims.remove(index);
                }
            }
            if eviction
                .as_ref()
                .is_none_or(|current| victims.len() < current.len())
            {
                eviction = Some(victims.into_iter().map(|(key, _)| key.clone()).collect());
            }
        }
        if let Some((_, load)) = best {
            return Ok(PolicyPlan::Load(load));
        }
        if let Some((key, entry)) = demotion {
            return Ok(PolicyPlan::Demote(key, entry));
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
        let mut device = 0u64;
        let mut host = 0u64;
        let mut storage = state.spill_reserved;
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
        fits_remaining(
            config,
            placement.device_budget,
            device,
            host,
            storage,
            point,
        )
    }
}
