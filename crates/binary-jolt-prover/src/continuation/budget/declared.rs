//! Probe exact reservations whenever projecting to family exponents or
//! arithmetic buckets would change the declared shape.

use super::{
    check_family_rows, reservation::rounded, ChunkCensus, DynamicRam, JointBudget, JointRam,
    RecordBudget,
};
use binary_jolt_arith::{
    family::capacity::{CapacityError, RecordEntries},
    FamilyKind, TraceExponent,
};
use binary_jolt_tracer::segment::Census;
use binary_jolt_verifier::{
    admission::{descriptor::DomainContext, Dimensions},
    commitment::BitsCommitmentScheme,
    continuation::Role,
    preprocessing::VerifierPreprocessing,
    statement::CheckedInputs,
};
use std::{
    collections::HashMap,
    hash::{Hash, Hasher},
    num::NonZeroU32,
    sync::PoisonError,
};

const MIN_HEIGHT: u8 = FamilyKind::Keccak.spec().records.n_min();

#[derive(Clone, Copy, PartialEq, Eq)]
struct DeclaredKey {
    census: ChunkCensus,
    ram_bits: u8,
    roles_mask: u8,
    family_rows: Option<u64>,
}

impl Hash for DeclaredKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.census.m.hash(state);
        self.census.bigint.hash(state);
        self.census.calls.keccak.hash(state);
        self.census.calls.gf.hash(state);
        self.census.calls.carryless.hash(state);
        self.census.straddles.hash(state);
        self.ram_bits.hash(state);
        self.roles_mask.hash(state);
        self.family_rows.hash(state);
    }
}

fn roles_mask(roles: &[Role]) -> u8 {
    let mut mask = 0_u8;
    for &role in roles {
        let bit = match role {
            Role::Single => 1 << 0,
            Role::First => 1 << 1,
            Role::Middle => 1 << 2,
            Role::Last => 1 << 3,
        };
        mask |= bit;
    }
    mask
}

#[derive(Default)]
pub(super) struct DeclaredCache {
    admitted: HashMap<DeclaredKey, bool>,
}

/// Cached exact admission for one declared census, RAM exponent and role set.
#[derive(Clone)]
pub(super) struct ExactDeclared {
    census: ChunkCensus,
    roles: &'static [Role],
    ram: u8,
}

impl ExactDeclared {
    fn matches(
        &self,
        census: &ChunkCensus,
        minimum: Option<u8>,
        roles: &[Role],
        ram_cap: Option<u8>,
        ram: &JointRam,
    ) -> bool {
        let Some(min) = minimum else {
            return false;
        };
        if self.roles != roles
            || self.ram < min
            || ram_cap.is_some_and(|cap| self.ram > cap)
            || matches!(ram, JointRam::Pinned(pin) if *pin != Some(self.ram))
        {
            return false;
        }
        self.census == *census
    }
}

fn bucket_steps(old: u64, added: u64) -> u8 {
    if added == 0 {
        return 0;
    }
    let Some(new_total) = old.checked_add(added) else {
        return 2;
    };
    if RecordBudget::stays_in_bucket(old, added) {
        return 0;
    }
    let next_start = if old == 0 {
        1
    } else {
        let Some(start) = old
            .checked_next_power_of_two()
            .and_then(|end| end.checked_add(1))
        else {
            return 2;
        };
        start
    };
    if new_total == next_start {
        1
    } else {
        2
    }
}

fn ladder_steps(old_cap: u64, old_count: u64, added: u64) -> u8 {
    if added == 0 {
        return 0;
    }
    let Some(new_count) = old_count.checked_add(added) else {
        return 2;
    };
    if new_count <= old_cap {
        return 0;
    }
    let Some(next_rung) = old_cap.checked_add(1).and_then(rounded) else {
        return 2;
    };
    if new_count <= next_rung {
        1
    } else {
        2
    }
}

impl ChunkCensus {
    pub(in crate::continuation) fn needs_entries(&self) -> bool {
        let partial = |n: u64| n != 0 && !n.is_power_of_two();
        self.calls
            .keccak
            .iter()
            .any(|&n| n != 0 && n < 1 << MIN_HEIGHT)
            || self.calls.keccak.into_iter().any(|n| partial(n as u64))
            || self
                .calls
                .gf
                .iter()
                .chain(&self.calls.carryless)
                .any(|&n| n != 0)
            || self.straddles.iter().any(|&n| n != 0)
            || self.m.iter().chain(&self.bigint).any(|&n| partial(n))
    }

    // The projected census already contains capacities, including any pinned slots.
    pub(in crate::continuation) fn geometry_records(&self) -> Result<RecordEntries, CapacityError> {
        RecordEntries::new(self.calls.declarations(
            &self.m,
            &self.bigint,
            &self.straddles,
            |_, n| Ok(NonZeroU32::new(n)),
        )?)
    }
}

/// Outcome of classifying one segment for off-thread joint admission verification.
pub(in crate::continuation) enum DeferredSegment {
    /// Segment stayed inside already-checked buckets and RAM exponent, and is committed.
    FastAccepted,
    /// Segment requires checking these exact `(census, ram_bits)` probes off-thread.
    NeedProbes {
        joint: Box<JointBudget>,
        probes: Vec<(ChunkCensus, u8)>,
        m_added: u64,
    },
    /// Segment crossed multiple domains (or needs initial check with transitions);
    /// verify by replaying its rows off-thread from this cloned entry state.
    NeedReplay {
        state: Box<(RecordBudget, JointBudget)>,
        m_added: u64,
    },
    /// Cheap integer limits or RAM bounds failed; handle synchronously on the scout thread.
    SyncRequired,
}

impl RecordBudget {
    /// Counts placement-key transitions across a segment, saturated at 2.
    /// When the return value is 0, every row shares the entry key; when 1,
    /// every row has either the entry key or the exact exit key.
    fn segment_transitions(
        &self,
        added: &[u64],
        m_added: u64,
        joint: &JointBudget,
        highest: u64,
    ) -> u8 {
        let mut transitions = 0_u8;
        if let Some(r) = &self.reservation {
            for (d, (&old, &delta)) in self.counts.iter().zip(added).enumerate() {
                transitions = transitions.saturating_add(ladder_steps(r.capacity(d), old, delta));
                if transitions > 1 {
                    return 2;
                }
            }
        } else {
            for (&old, &delta) in self.counts.iter().zip(added) {
                transitions = transitions.saturating_add(bucket_steps(old, delta));
                if transitions > 1 {
                    return 2;
                }
            }
            transitions = transitions.saturating_add(bucket_steps(self.m_records, m_added));
            if transitions > 1 {
                return 2;
            }
        }
        let ram_before = joint.ram.exponent();
        let Some(ram_after) = joint.ram.after_access(highest) else {
            return 2;
        };
        if ram_before != Some(ram_after) {
            let next_ram = ram_before.and_then(|b| joint.ram.select_above(b));
            transitions =
                transitions.saturating_add(if next_ram == Some(ram_after) { 1 } else { 2 });
        }
        transitions.min(2)
    }

    /// Accepts a whole segment when it fits the budget and joint placement.
    /// Stable keys commit immediately. A single-transition segment has only its
    /// already-checked entry key and its exact exit key, so probing the exact
    /// exit key is identical to row-by-row replay. Segments with two or more
    /// key transitions fall back to exact boundary replay in source order.
    pub(in crate::continuation) fn accept_segment_checked<S: BitsCommitmentScheme>(
        &mut self,
        census: &Census,
        added: &[u64],
        joint: Option<&mut JointBudget>,
        verifier: &VerifierPreprocessing<S>,
    ) -> bool {
        if added.len() != self.counts.len() {
            return false;
        }
        let Some(joint) = joint else {
            return self.accept_segment(census, added, None);
        };
        if joint.checked {
            if let Some(m_added) = self.check_added(added, true) {
                let ram_ok = match &mut joint.ram {
                    JointRam::Pinned(_) => true,
                    JointRam::Dynamic(ram) => {
                        ram.add_window(census.highest_word, &census.nonzero_delta)
                    }
                };
                if ram_ok {
                    self.add_counts(added, m_added);
                    return true;
                }
            }
        }
        #[cfg(test)]
        if joint.refuse_first_at_m.is_some() {
            return false;
        }
        let Some(m_added) = self.check_added(added, false) else {
            return false;
        };
        let Some(ram_after) = joint.ram.after_access(census.highest_word) else {
            return false;
        };
        if let JointRam::Dynamic(ram) = &joint.ram {
            if !ram.can_apply_delta(&census.nonzero_delta) {
                return false;
            }
        }
        let transitions = self.segment_transitions(added, m_added, joint, census.highest_word);
        if transitions > 1 {
            if !self.accept_single_domain_ladder(added, joint, verifier, ram_after) {
                return false;
            }
            if let JointRam::Dynamic(ram) = &mut joint.ram {
                if !ram.apply_delta(&census.nonzero_delta) {
                    return false;
                }
                ram.access = ram.access.max(DynamicRam::word_bits(census.highest_word));
            }
            joint.checked = true;
            self.add_counts(added, m_added);
            return true;
        }
        if !joint.checked && transitions > 0 {
            return false;
        }
        if transitions == 0 && joint.checked {
            if let JointRam::Dynamic(ram) = &mut joint.ram {
                if !ram.apply_delta(&census.nonzero_delta) {
                    return false;
                }
                ram.access = ram.access.max(DynamicRam::word_bits(census.highest_word));
            }
            self.add_counts(added, m_added);
            return true;
        }
        let Ok(projected) = self
            .project_segment(added)
            .and_then(|projection| projection.reserved().census())
        else {
            return false;
        };
        if !joint.admits_exact(verifier, &projected, Some(ram_after)) {
            return false;
        }
        if let JointRam::Dynamic(ram) = &mut joint.ram {
            if !ram.apply_delta(&census.nonzero_delta) {
                return false;
            }
            ram.access = ram.access.max(DynamicRam::word_bits(census.highest_word));
        }
        joint.checked = true;
        self.add_counts(added, m_added);
        true
    }

    /// When only one reserved domain crosses multiple ladder rungs and RAM stays
    /// in the same exponent, the sequence of intermediate declared shapes is
    /// uniquely determined. Checking every intermediate rung preserves exact
    /// non-monotonic cut positions without replaying all segment rows.
    fn accept_single_domain_ladder<S: BitsCommitmentScheme>(
        &self,
        added: &[u64],
        joint: &mut JointBudget,
        verifier: &VerifierPreprocessing<S>,
        ram_after: u8,
    ) -> bool {
        if !joint.checked || joint.ram.exponent() != Some(ram_after) {
            return false;
        }
        let Some(r) = &self.reservation else {
            return false;
        };
        let mut active: Option<(usize, u64, u64)> = None;
        for (d, (&old, &delta)) in self.counts.iter().zip(added).enumerate() {
            if delta == 0 {
                continue;
            }
            let Some(new_total) = old.checked_add(delta) else {
                return false;
            };
            let cap = r.capacity(d);
            if new_total > cap {
                if active.is_some() {
                    return false;
                }
                active = Some((d, old, new_total));
            }
        }
        let Some((domain, old, target)) = active else {
            return false;
        };
        let mut step_cap = r.capacity(domain);
        let mut step_added = vec![0_u64; self.counts.len()];
        while step_cap < target {
            let Some(next_rung) = step_cap.checked_add(1).and_then(rounded) else {
                return false;
            };
            step_added[domain] = next_rung.saturating_sub(old);
            let Ok(projected) = self
                .project_segment(&step_added)
                .and_then(|projection| projection.reserved().census())
            else {
                return false;
            };
            if !joint.admits_exact(verifier, &projected, Some(ram_after)) {
                return false;
            }
            step_cap = next_rung;
        }
        true
    }

    /// Classifies one segment for off-thread joint admission checking without
    /// calling `CheckedInputs::of_record_header` on the scout thread.
    pub(in crate::continuation) fn classify_deferred_segment(
        &mut self,
        census: &Census,
        added: &[u64],
        joint: &mut JointBudget,
    ) -> DeferredSegment {
        if added.len() != self.counts.len() {
            return DeferredSegment::SyncRequired;
        }
        if joint.checked {
            if let Some(m_added) = self.check_added(added, true) {
                let ram_ok = match &mut joint.ram {
                    JointRam::Pinned(_) => true,
                    JointRam::Dynamic(ram) => {
                        ram.add_window(census.highest_word, &census.nonzero_delta)
                    }
                };
                if ram_ok {
                    self.add_counts(added, m_added);
                    return DeferredSegment::FastAccepted;
                }
            }
        }
        #[cfg(test)]
        if joint.refuse_first_at_m.is_some() {
            return DeferredSegment::SyncRequired;
        }
        let Some(m_added) = self.check_added(added, false) else {
            return DeferredSegment::SyncRequired;
        };
        let Some(ram_after) = joint.ram.after_access(census.highest_word) else {
            return DeferredSegment::SyncRequired;
        };
        if let JointRam::Dynamic(ram) = &joint.ram {
            if !ram.can_apply_delta(&census.nonzero_delta) {
                return DeferredSegment::SyncRequired;
            }
        }
        let transitions = self.segment_transitions(added, m_added, joint, census.highest_word);
        if transitions == 0 && joint.checked {
            if let JointRam::Dynamic(ram) = &mut joint.ram {
                if !ram.apply_delta(&census.nonzero_delta) {
                    return DeferredSegment::SyncRequired;
                }
                ram.access = ram.access.max(DynamicRam::word_bits(census.highest_word));
            }
            self.add_counts(added, m_added);
            return DeferredSegment::FastAccepted;
        }
        if transitions > 1 {
            if let Some(probes) = self.collect_single_domain_ladder(added, joint, ram_after) {
                return DeferredSegment::NeedProbes {
                    joint: Box::new(joint.clone()),
                    probes,
                    m_added,
                };
            }
            return DeferredSegment::NeedReplay {
                state: Box::new((self.clone(), joint.clone())),
                m_added,
            };
        }
        if !joint.checked && transitions > 0 {
            return DeferredSegment::NeedReplay {
                state: Box::new((self.clone(), joint.clone())),
                m_added,
            };
        }
        let Ok(projected) = self
            .project_segment(added)
            .and_then(|projection| projection.reserved().census())
        else {
            return DeferredSegment::SyncRequired;
        };
        DeferredSegment::NeedProbes {
            joint: Box::new(joint.clone()),
            probes: vec![(projected, ram_after)],
            m_added,
        }
    }

    fn collect_single_domain_ladder(
        &self,
        added: &[u64],
        joint: &JointBudget,
        ram_after: u8,
    ) -> Option<Vec<(ChunkCensus, u8)>> {
        if !joint.checked || joint.ram.exponent() != Some(ram_after) {
            return None;
        }
        let r = self.reservation.as_ref()?;
        let mut active: Option<(usize, u64, u64)> = None;
        for (d, (&old, &delta)) in self.counts.iter().zip(added).enumerate() {
            if delta == 0 {
                continue;
            }
            let new_total = old.checked_add(delta)?;
            let cap = r.capacity(d);
            if new_total > cap {
                if active.is_some() {
                    return None;
                }
                active = Some((d, old, new_total));
            }
        }
        let (domain, old, target) = active?;
        let mut step_cap = r.capacity(domain);
        let mut step_added = vec![0_u64; self.counts.len()];
        let mut probes = Vec::new();
        while step_cap < target {
            let next_rung = step_cap.checked_add(1).and_then(rounded)?;
            step_added[domain] = next_rung.saturating_sub(old);
            let projected = self
                .project_segment(&step_added)
                .and_then(|projection| projection.reserved().census())
                .ok()?;
            probes.push((projected, ram_after));
            step_cap = next_rung;
        }
        Some(probes)
    }

    /// Optimistically advances counters and RAM state after dispatching an
    /// off-thread probe for a segment.
    pub(in crate::continuation) fn commit_deferred_segment(
        &mut self,
        census: &Census,
        added: &[u64],
        m_added: u64,
        joint: &mut JointBudget,
    ) -> bool {
        if let JointRam::Dynamic(ram) = &mut joint.ram {
            if !ram.apply_delta(&census.nonzero_delta) {
                return false;
            }
            ram.access = ram.access.max(DynamicRam::word_bits(census.highest_word));
        }
        joint.checked = true;
        joint.exact_declared = None;
        self.add_counts(added, m_added);
        true
    }
}

impl JointBudget {
    /// Read-only admission probe for off-thread verification.
    pub(in crate::continuation) fn admits_exact_for<S: BitsCommitmentScheme>(
        &self,
        verifier: &VerifierPreprocessing<S>,
        census: &ChunkCensus,
        minimum: Option<u8>,
    ) -> bool {
        #[cfg(test)]
        if !self.permits(census) {
            return false;
        }
        if !census.needs_entries() {
            return self.admitted_ram(verifier, census, minimum).is_some();
        }
        self.select_declared(verifier, census, minimum, self.roles)
            .is_some()
    }

    /// Checks whether `(census, minimum)` is admitted, reusing the cached
    /// result only for an exact census, role set and eligible RAM exponent.
    pub(super) fn admits_exact<S: BitsCommitmentScheme>(
        &mut self,
        verifier: &VerifierPreprocessing<S>,
        census: &ChunkCensus,
        minimum: Option<u8>,
    ) -> bool {
        #[cfg(test)]
        if !self.permits(census) {
            return false;
        }
        if !census.needs_entries() {
            return self.admitted_ram(verifier, census, minimum).is_some();
        }
        if self.exact_declared.as_ref().is_some_and(|cached| {
            cached.matches(census, minimum, self.roles, self.ram_cap, &self.ram)
        }) {
            return true;
        }
        let Some(ram) = self.select_declared(verifier, census, minimum, self.roles) else {
            return false;
        };
        self.exact_declared = Some(ExactDeclared {
            census: *census,
            roles: self.roles,
            ram,
        });
        true
    }

    pub(super) fn select_declared<S: BitsCommitmentScheme>(
        &self,
        verifier: &VerifierPreprocessing<S>,
        census: &ChunkCensus,
        minimum: Option<u8>,
        roles: &[Role],
    ) -> Option<u8> {
        let metadata = verifier.program().metadata();
        let trace = TraceExponent::try_from(u64::from(self.log_T)).ok()?;
        let bytecode_bits = u8::try_from(metadata.geometry.log_K_bytecode()).ok()?;
        let mask = roles_mask(roles);
        let mut records: Option<RecordEntries> = None;
        self.choices(minimum).find(|&ram_bits| {
            let key = DeclaredKey {
                census: *census,
                ram_bits,
                roles_mask: mask,
                family_rows: self.family_rows,
            };
            if let Some(&cached) = self
                .declared_cache
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .admitted
                .get(&key)
            {
                return cached;
            }
            let dimensions = Dimensions {
                trace_bits: self.log_T,
                ram_bits,
                bytecode_bits,
            };
            let ok = roles.iter().all(|&role| {
                self.row
                    .validate_context::<S>(&DomainContext {
                        dimensions,
                        role,
                        mode: verifier.program().mode(),
                        parameter_set: self.row.fields().parameter_set,
                        metadata,
                    })
                    .is_ok()
            }) && {
                let entries = match records.as_ref() {
                    Some(entries) => Some(entries),
                    None => match census.geometry_records() {
                        Ok(built) => Some(&*records.insert(built)),
                        Err(_) => None,
                    },
                };
                entries.is_some_and(|entries| {
                    CheckedInputs::of_record_header(
                        verifier,
                        &self.genesis,
                        trace,
                        ram_bits,
                        entries.clone(),
                        metadata.entry_pc,
                        true,
                    )
                    .is_ok_and(|checked| {
                        self.family_rows.is_none_or(|cap| {
                            check_family_rows(checked.families().placement().log_rows(), cap)
                                .is_ok()
                        })
                    })
                })
            };
            let _ = self
                .declared_cache
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .admitted
                .insert(key, ok);
            ok
        })
    }
}
