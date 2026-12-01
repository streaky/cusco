//! Policy-mode GPU placement: per-card admission, in-flight reservations, and
//! reclaim. Each physical card has its own budget; host and storage budgets
//! remain daemon-wide.

use super::{
    ResidencyCharge, ResidencyConfig, ResidencyState, ResidentEngine, ResidentModel, spill_fits,
};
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
    pub(super) charge: ResidencyCharge,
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
                total.saturating_add(ResidentEngine::resident_charge(entry).device_bytes)
            });
        let pending = self
            .reservations
            .values()
            .filter(|reservation| reservation.card == card)
            .fold(0u64, |total, reservation| {
                total.saturating_add(reservation.charge.device_bytes)
            });
        (committed.saturating_add(pending), pending)
    }

    /// Daemon-wide host and storage bytes, including in-flight loads.
    pub(super) fn pooled_usage(&self) -> (u64, u64) {
        self.entries
            .values()
            .map(|entry| ResidentEngine::resident_charge(entry))
            .chain(
                self.reservations
                    .values()
                    .map(|reservation| reservation.charge),
            )
            .fold((0u64, self.spill_reserved), |(host, storage), charge| {
                (
                    host.saturating_add(charge.host_bytes),
                    storage.saturating_add(charge.storage_bytes),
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
    charge: ResidencyCharge,
) -> bool {
    device <= card_budget
        && charge.device_bytes <= card_budget - device
        && host <= config.host_bytes
        && charge.host_bytes <= config.host_bytes - host
        && storage <= config.storage_bytes
        && charge.storage_bytes <= config.storage_bytes - storage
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
        let charge = ResidentEngine::resident_charge(entry);
        let local = entry
            .placement
            .as_ref()
            .filter(|placement| placement.card == card);
        Self {
            card: local.map_or(0, |_| charge.device_bytes),
            live: local.map_or(0, |placement| {
                u128::from(placement.reclaimable_device_bytes)
            }),
            host: charge.host_bytes,
            storage: charge.storage_bytes,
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

/// Probe a monotone capacity bound without walking every configured slot.
pub(super) fn largest_fitting_slots<T>(
    mut min: u32,
    mut max: u32,
    mut fit: impl FnMut(u32) -> Option<T>,
) -> Option<(u32, T)> {
    min = min.max(1);
    if min > max {
        return None;
    }
    if let Some(value) = fit(max) {
        return Some((max, value));
    }
    max -= 1;
    let mut best = None;
    while min <= max {
        let slots = min + (max - min) / 2;
        if let Some(value) = fit(slots) {
            best = Some((slots, value));
            min = slots + 1;
        } else {
            max = slots - 1;
        }
    }
    best
}

pub(super) fn report_shortage(
    model: &str,
    device: &str,
    phase: &str,
    config: ResidencyConfig,
    point: OperatingPoint,
    charge: ResidencyCharge,
) {
    eprintln!(
        "Cusco residency: {phase} capacity shortage for model `{model}` on {device}, \
         {} slots × {} tokens: device (model, context and compute) {}/{} B, \
         host {}/{} B, storage (snapshot reserve) {}/{} B; \
         context {} B, GPU layers {}/{} (required: {})",
        config.slots,
        config.n_ctx,
        charge.device_bytes,
        config.device_bytes,
        charge.host_bytes,
        config.host_bytes,
        charge.storage_bytes,
        config.storage_bytes,
        point.context_bytes,
        point.gpu_layers,
        point.model_layers,
        if config.require_competent {
            point.model_layers
        } else {
            config.gpu_layers.signum().abs()
        },
    );
}

pub(super) fn measured_capacity_error(
    device: &str,
    room: ResidencyConfig,
    charge: ResidencyCharge,
) -> Error {
    let (resource, required, available) = if charge.device_bytes > room.device_bytes {
        ("device", charge.device_bytes, room.device_bytes)
    } else if charge.host_bytes > room.host_bytes {
        ("host", charge.host_bytes, room.host_bytes)
    } else {
        ("storage", charge.storage_bytes, room.storage_bytes)
    };
    Error::State(format!(
        "measured operating point exceeds {resource} residency capacity on {device}: \
         requires {required} B, {available} B available"
    ))
}

/// Try adjacent counts for ordinary pools, but never let a huge configured
/// maximum turn persistent native shortages into billions of model opens.
pub(super) fn smaller_slot_limit(slots: u32) -> u32 {
    if slots <= 32 {
        slots.saturating_sub(1)
    } else {
        slots / 2
    }
}

#[derive(Default)]
struct PolicyRetry {
    measured_slots: Option<u32>,
    max_slots: Option<u32>,
    evicted: bool,
    tried_demotions: HashSet<(String, u64)>,
}

struct PolicyLoad {
    device_id: String,
    card: String,
    device_budget: u64,
    requested_slots: u32,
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

pub(super) fn resolve_eligible_gpu(
    policy: &GpuPolicy,
    base: &ResidencyConfig,
    device: &AcceleratorMemory,
    model_id: &str,
) -> Option<ResolvedGpuPolicy> {
    if !supports_gpu_placement(device) || device.total_bytes == 0 || device.device_id.is_empty() {
        return None;
    }
    let effective = policy.resolve_for_model(
        base,
        &device.name,
        physical_pci_id(&device.device_id),
        model_id,
    );
    (effective.enabled && effective.allows_model(model_id)).then_some(effective)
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
        .filter_map(|device| {
            let effective = resolve_eligible_gpu(policy, base, device, model_id)?;
            slots
                .is_none_or(|slots| slots <= effective.slots)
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
        let pinned_slots = self.state.lock().slot_counts.get(&key).copied();
        let mut retry = PolicyRetry::default();
        loop {
            let result = self.try_policy_load(
                policy,
                model,
                control,
                dimensions,
                pinned_slots,
                &mut pending,
                &mut retry,
            );
            let Some(slots) = retry.measured_slots.take() else {
                return result;
            };
            if pinned_slots.is_some() || slots == 1 {
                return result;
            }
            let max_slots = smaller_slot_limit(slots);
            eprintln!(
                "Cusco residency: retrying model `{}` with at most {max_slots} slots after \
                 measured capacity rejected {slots} slots",
                model.id,
            );
            retry.max_slots = Some(max_slots);
        }
    }

    fn try_policy_load(
        &self,
        policy: &GpuPolicy,
        model: &ModelRecord,
        control: Option<&RequestControl>,
        dimensions: (u64, u32),
        pinned_slots: Option<u32>,
        pending: &mut PendingLoad<'_>,
        retry: &mut PolicyRetry,
    ) -> Result<Arc<ResidentModel>, Error> {
        let load = loop {
            if let Some(control) = control {
                control.check()?;
            }
            let inventory = self.loader.accelerator_memory();
            let mut state = self.state.lock();
            let (min_slots, max_slots) = pinned_slots
                .map_or((1, retry.max_slots.unwrap_or(u32::MAX)), |slots| {
                    (slots, slots)
                });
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
                min_slots..=max_slots,
                !retry.evicted,
                &retry.tried_demotions,
            )? {
                PolicyPlan::Load(load) => {
                    let id = state.next_reservation;
                    state.next_reservation = id.wrapping_add(1);
                    state.reservations.insert(
                        id,
                        Reservation {
                            card: load.card.clone(),
                            charge: Self::load_charge(
                                load.config,
                                Self::with_headroom(load.estimate),
                            ),
                        },
                    );
                    pending.reservation = Some(id);
                    break load;
                }
                PolicyPlan::Demote(key, entry) => {
                    retry.tried_demotions.insert(key);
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
                                charge: Self::resident_charge(&entry),
                            },
                        );
                        victims.push((id, entry));
                    }
                    state.metrics.unloads += victims.len() as u64;
                    Self::refresh_metrics(&mut state);
                    // Evict at most once per load. If live memory does not
                    // recover as accounted, fail rather than cascade.
                    retry.evicted = true;
                    for (id, entry) in victims {
                        // Keep charging the victim until its native buffers are released.
                        parking_lot::MutexGuard::unlocked(&mut state, || drop(entry));
                        state.reservations.remove(&id);
                    }
                }
            }
        };
        if pinned_slots.is_none() && load.config.slots < load.requested_slots {
            eprintln!(
                "Cusco residency: model `{}` on {} is trying {} of {} configured slots",
                model.id, load.device_id, load.config.slots, load.requested_slots,
            );
        }

        // The native load runs without the residency lock; the reservation
        // keeps concurrent placements from spending this card's budget.
        let selected_config = ResidencyConfig {
            gpu_layers: load.estimate.gpu_layers,
            ..load.config
        };
        let id = pending.reservation.unwrap();
        let available = |state: &ResidencyState| {
            let (device, _) = state.card_usage(&load.card);
            let (host, storage) = state.pooled_usage();
            ResidencyConfig {
                device_bytes: selected_config
                    .device_bytes
                    .min(load.device_budget.saturating_sub(device)),
                host_bytes: selected_config
                    .host_bytes
                    .min(self.config.host_bytes.saturating_sub(host)),
                storage_bytes: selected_config
                    .storage_bytes
                    .min(self.config.storage_bytes.saturating_sub(storage)),
                ..selected_config
            }
        };
        let compatible = |point: OperatingPoint| {
            point.gpu_layers == selected_config.gpu_layers
                && (!selected_config.require_competent || point.competent)
        };
        let incompatible = || {
            Error::State(format!(
                "native operating point does not meet the requested GPU layer coverage on {}",
                load.device_id
            ))
        };
        let mut measured_shortage = false;
        let mut admit = |native: OperatingPoint| {
            if let Some(control) = control {
                control.check()?;
            }
            if !compatible(native) {
                return Err(incompatible());
            }
            let point = Self::with_headroom(Self::conservative_point(native, load.estimate));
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
                measured_shortage = true;
                report_shortage(&model.id, &load.device_id, "measured", room, point, charge);
                return Err(measured_capacity_error(&load.device_id, room, charge));
            }
            result
        };
        let loaded = self
            .loader
            .load(model, selected_config, Some(&load.device_id), &mut admit);
        let mut state = self.state.lock();
        match loaded {
            Ok((engine, native)) => {
                let point = Self::with_headroom(Self::conservative_point(native, load.estimate));
                let charge = Self::load_charge(selected_config, point);
                // Release only our own estimate. The card and both pooled budgets
                // must still fit alongside every other commit and reservation.
                let mut reservation = state.reservations.remove(&id).unwrap();
                let room = available(&state);
                let mut failure = control.and_then(|control| control.check().err());
                if failure.is_none() {
                    if !compatible(point) {
                        failure = Some(incompatible());
                    } else if !charge.fits(room) {
                        report_shortage(
                            &model.id,
                            &load.device_id,
                            "measured",
                            room,
                            point,
                            charge,
                        );
                        retry.measured_slots = Some(selected_config.slots);
                        failure = Some(measured_capacity_error(&load.device_id, room, charge));
                    }
                }
                if let Some(error) = failure {
                    // Keep charging the measured allocation until it is released.
                    reservation.charge = charge;
                    state.reservations.insert(id, reservation);
                    state.metrics.load_failures += 1;
                    drop(state);
                    drop(engine);
                    self.state.lock().reservations.remove(&id);
                    pending.reservation = None;
                    return Err(error);
                }
                if pinned_slots.is_none() {
                    state
                        .slot_counts
                        .insert(pending.key.clone(), selected_config.slots);
                }
                let key = pending.key.clone();
                pending.finish(&mut state);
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
                    true,
                ))
            }
            Err(error) => {
                state.reservations.remove(&id);
                pending.reservation = None;
                if measured_shortage {
                    retry.measured_slots = Some(selected_config.slots);
                }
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
        slots: std::ops::RangeInclusive<u32>,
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
                slots: effective.slots.min(*slots.end()),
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
            let estimate = |config: ResidencyConfig| {
                // Layer selection already accounts for the device margin:
                // one offloaded layer (or a competent point, if required)
                // and both pooled resources grow monotonically with slots.
                let point = Self::estimate_with(config, model_bytes, model_layers).ok()?;
                ((point.gpu_layers > 0 || config.gpu_layers == 0)
                    && Self::load_charge(config, Self::with_headroom(point)).fits(config))
                .then_some(point)
            };
            let fit = largest_fitting_slots(*slots.start(), config.slots, |slots| {
                estimate(ResidencyConfig { slots, ..config })
            });
            if fit.as_ref().is_none_or(|(count, _)| *count < config.slots) {
                let requested = ResidencyConfig {
                    device_bytes: u64::MAX,
                    // Estimate the requested offload even when the current
                    // room is too small to meet the competence floor.
                    require_competent: false,
                    ..config
                };
                match Self::estimate_with(requested, model_bytes, model_layers) {
                    Ok(point) => {
                        let point = Self::with_headroom(point);
                        report_shortage(
                            &model.id,
                            &device.device_id,
                            "estimated",
                            config,
                            point,
                            Self::load_charge(config, point),
                        );
                    }
                    Err(error) => eprintln!(
                        "Cusco residency: cannot estimate {} slots × {} tokens for model `{}` \
                         on {}: {error}",
                        config.slots, config.n_ctx, model.id, device.device_id,
                    ),
                }
            }
            if let Some((slots, point)) = fit {
                let config = ResidencyConfig { slots, ..config };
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
                            requested_slots: effective.slots,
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
                    i32::from(base.gpu_layers != 0)
                },
                device_bytes: base.device_bytes.min(device.total_bytes),
                slots: *slots.start(),
                ..base
            };
            let Some(point) = estimate(minimum) else {
                continue;
            };
            let charge = Self::load_charge(minimum, Self::with_headroom(point));
            // The estimate above already rejected impossible card budgets.
            let need = Shortfall {
                card: charge.device_bytes.saturating_sub(card_room),
                live: u128::from(charge.device_bytes.saturating_sub(live_free))
                    * u128::from(*shares),
                host: charge.host_bytes.saturating_sub(config.host_bytes),
                storage: charge.storage_bytes.saturating_sub(config.storage_bytes),
            };

            if demotion.is_none() && need.host > 0 && need.card == 0 && need.live == 0 {
                let storage_room = config.storage_bytes.saturating_sub(charge.storage_bytes);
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
        charge: ResidencyCharge,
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
                    Self::resident_charge(entry),
                )
            })
            .chain(
                state
                    .reservations
                    .values()
                    .map(|reservation| (reservation.card == placement.card, reservation.charge)),
            );
        for (local, other) in others {
            if local {
                device = device.saturating_add(other.device_bytes);
            }
            host = host.saturating_add(other.host_bytes);
            storage = storage.saturating_add(other.storage_bytes);
        }
        fits_remaining(
            config,
            placement.device_budget,
            device,
            host,
            storage,
            charge,
        )
    }
}
