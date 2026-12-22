//! Borrowed counts at a pending row, segment or cut.

use super::reservation::rounded;
use super::{
    ChunkCensus, ChunkingError, CycleFacts, DynamicRam, FamilyCallCounts, JointBudget, JointRam,
    PortRam, RecordBudget, RecordType, RegistrationDescriptor,
};
use crate::continuation::capacity::CapacityProfile;
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::Configuration;
use binary_jolt_tracer::segment::Census;
use binary_jolt_verifier::admission::descriptor::check_integer_record_law;
use binary_jolt_verifier::bitz::plan::BIGINT_CLASSES;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use std::sync::Arc;

#[derive(Default, Clone, Copy)]
struct Headroom {
    remaining: u64,
    integer: bool,
}

/// Counts through the next inclusive power-of-two bucket or hard limit.
/// A K slot can only grow at a domain boundary. Optional family and BitZ
/// caps instead require checking every record.
pub(in crate::continuation) struct Thresholds {
    domains: [Headroom; 256],
    m: u64,
    width: usize,
    every_record: bool,
}

impl Thresholds {
    pub(in crate::continuation) fn new(
        budget: &RecordBudget,
        every_record: bool,
    ) -> Result<Self, ChunkingError> {
        let mut thresholds = Self {
            domains: [Headroom::default(); 256],
            m: Self::remaining(budget.m_records, budget.limits.m_records),
            width: budget.counts.len(),
            every_record,
        };
        if thresholds.width > thresholds.domains.len() {
            return Err(ChunkingError::Dimension);
        }
        for (d, &n) in budget.counts.iter().enumerate() {
            thresholds.domains[d] = Headroom {
                remaining: budget.headroom(d, n),
                integer: budget.is_m(d),
            };
        }
        Ok(thresholds)
    }

    fn remaining(n: u64, limit: u64) -> u64 {
        if n == 0 {
            return 0;
        }
        n.checked_next_power_of_two()
            .unwrap_or(n)
            .min(limit)
            .saturating_sub(n)
    }

    // The bounds are inclusive offsets from the segment entry. Stable records
    // only read them. Debit the touched domains together when the segment commits.
    #[inline]
    pub(in crate::continuation) fn covers(&self, d: usize, added: u64, m_added: &mut u64) -> bool {
        let bound = self.domains[d];
        if self.every_record || added > bound.remaining {
            return false;
        }
        if bound.integer {
            if *m_added >= self.m {
                return false;
            }
            *m_added += 1;
        }
        true
    }

    pub(in crate::continuation) fn refresh(
        &mut self,
        budget: &RecordBudget,
        d: usize,
        growth: &Transition,
    ) {
        let limits = &budget.limits;
        self.domains[d].remaining =
            growth.count - budget.counts[d] + budget.headroom(d, growth.count);
        self.m =
            growth.m_total - budget.m_records + Self::remaining(growth.m_total, limits.m_records);
    }

    pub(in crate::continuation) fn width(&self) -> usize {
        self.width
    }
}

pub(in crate::continuation) struct Transition {
    pub(in crate::continuation) fits: bool,
    pub(in crate::continuation) domain_growth: bool,
    pub(in crate::continuation) m_growth: bool,
    pub(in crate::continuation) count: u64,
    pub(in crate::continuation) m_total: u64,
}

#[derive(Clone, Copy)]
enum Delta<'a> {
    Row(Option<usize>),
    Segment(&'a [u64]),
    Suffix(&'a [u64]),
}

pub(in crate::continuation) struct Projection<'a> {
    records: &'a RecordBudget,
    delta: Delta<'a>,
    round: bool,
}

impl Projection<'_> {
    pub(in crate::continuation) fn reserved(&self) -> Self {
        Self {
            records: self.records,
            delta: self.delta,
            round: self.records.reservation.is_some(),
        }
    }

    pub(super) fn count(&self, domain: usize) -> Option<u64> {
        let base = *self.records.counts.get(domain)?;
        let n = match self.delta {
            Delta::Row(row) => base.checked_add(u64::from(row == Some(domain))),
            Delta::Segment(counts) => base.checked_add(counts[domain]),
            Delta::Suffix(counts) => base.checked_sub(counts[domain]),
        }?;
        if self.round {
            rounded(n)
        } else {
            Some(n)
        }
    }

    fn read<const N: usize>(&self, domains: [Option<usize>; N]) -> Result<[u64; N], ChunkingError> {
        let mut counts = [0; N];
        for (count, domain) in counts.iter_mut().zip(domains) {
            if let Some(domain) = domain {
                *count = self.count(domain).ok_or(ChunkingError::Dimension)?;
            }
        }
        Ok(counts)
    }

    fn native<const N: usize>(
        &self,
        domains: [Option<usize>; N],
    ) -> Result<[usize; N], ChunkingError> {
        let mut counts = [0; N];
        for (count, n) in counts.iter_mut().zip(self.read(domains)?) {
            *count = usize::try_from(n).map_err(|_| ChunkingError::Dimension)?;
        }
        Ok(counts)
    }

    pub(in crate::continuation) fn keccak(&self) -> Result<[usize; 2], ChunkingError> {
        self.native(self.records.keccak_domains)
    }

    pub(in crate::continuation) fn census(&self) -> Result<ChunkCensus, ChunkingError> {
        let [gf, carryless] = self.records.binary_domains;
        Ok(ChunkCensus {
            m: self.read(self.records.m_domains)?,
            bigint: self.read(self.records.bigint_domains)?,
            straddles: self.read(self.records.straddle_domains)?,
            calls: FamilyCallCounts {
                gf: self.native(gf)?,
                carryless: self.native(carryless)?,
                keccak: self.keccak()?,
                ..Default::default()
            },
        })
    }
}

impl RecordBudget {
    pub(super) fn integer_budget_fits(
        &self,
        domain_override: Option<(usize, u64)>,
        added: Option<&[u64]>,
    ) -> bool {
        let Some(configuration) = self.registered_configuration.filter(|c| c.xbigint()) else {
            return true;
        };
        let round = self.reservation.is_some();
        let effective = |d: usize| -> Option<u64> {
            let base = *self.counts.get(d)?;
            let total = if let Some((target, extra)) = domain_override {
                base.checked_add(if d == target { extra } else { 0 })?
            } else if let Some(added) = added {
                base.checked_add(*added.get(d)?)?
            } else {
                base
            };
            if round {
                rounded(total)
            } else {
                Some(total)
            }
        };
        let mut m_counts = [0_u64; MOpcode::ALL.len()];
        for (slot, domain) in m_counts.iter_mut().zip(self.m_domains) {
            if let Some(d) = domain {
                let Some(cap) = effective(d) else {
                    return false;
                };
                *slot = cap;
            }
        }
        let mut bigint_counts = [0_u64; BIGINT_CLASSES];
        for (slot, domain) in bigint_counts.iter_mut().zip(self.bigint_domains) {
            if let Some(d) = domain {
                let Some(cap) = effective(d) else {
                    return false;
                };
                *slot = cap;
            }
        }
        check_integer_record_law(configuration, &m_counts, &bigint_counts).is_ok()
    }

    fn headroom(&self, d: usize, count: u64) -> u64 {
        let limit = self.limits.domains[d];
        if self.reservation.is_some() {
            rounded(count)
                .unwrap_or(count)
                .min(limit)
                .saturating_sub(count)
        } else if self
            .registered_configuration
            .is_some_and(Configuration::xbigint)
            && self.is_integer(d)
        {
            0
        } else {
            Thresholds::remaining(count, limit)
        }
    }

    pub(in crate::continuation) fn pin_capacities(
        &mut self,
        row: &RegistrationDescriptor,
        log_T: u8,
        profile: &CapacityProfile,
    ) -> Result<ChunkCensus, ChunkingError> {
        let limits = row
            .record_limits(log_T)
            .map_err(BinaryJoltVerifierError::from)?;
        self.reservation = None;
        let caps = Arc::make_mut(&mut self.limits);
        for ((key, _), (limit, count)) in limits
            .partitioned_domains()
            .zip(caps.domains.iter_mut().zip(&mut self.counts))
        {
            let ty = key.record_type().ok_or(ChunkingError::Dimension)?;
            *limit = u64::from(profile.capacity(ty).unwrap_or(0));
            *count = *limit;
        }
        let shape = self.totals().census()?;
        self.reset();
        check_integer_record_law(row.fields().configuration, &shape.m, &shape.bigint)
            .map_err(BinaryJoltVerifierError::from)?;
        self.registered_configuration = None;
        Ok(shape)
    }

    pub(in crate::continuation) fn undo(&mut self, fact: &CycleFacts, ports: PortRam<'_>) {
        if let Some(domain) = self.domain(fact, ports) {
            self.counts[domain] -= 1;
            if self.is_m(domain) {
                self.m_records -= 1;
            }
        }
    }

    pub(in crate::continuation) fn project_segment<'a>(
        &'a self,
        added: &'a [u64],
    ) -> Result<Projection<'a>, ChunkingError> {
        if added.len() != self.counts.len() {
            return Err(ChunkingError::Dimension);
        }
        Ok(Projection {
            records: self,
            round: false,
            delta: Delta::Segment(added),
        })
    }

    pub(in crate::continuation) fn is_keccak(&self, domain: usize) -> bool {
        matches!(self.domain_types.get(domain), Some(RecordType::Keccak(_)))
    }

    pub(in crate::continuation) fn next_count(&self, domain: usize) -> Result<u64, ChunkingError> {
        self.counts
            .get(domain)
            .and_then(|n| n.checked_add(1))
            .ok_or(ChunkingError::Dimension)
    }

    pub(in crate::continuation) fn project_fact(&self, domain: Option<usize>) -> Projection<'_> {
        Projection {
            records: self,
            round: false,
            delta: Delta::Row(domain),
        }
    }

    pub(in crate::continuation) fn totals(&self) -> Projection<'_> {
        self.project_fact(None)
    }

    pub(in crate::continuation) fn with_prefix<T>(
        &self,
        carried: &[CycleFacts],
        read: impl FnOnce(&Projection<'_>) -> Result<T, ChunkingError>,
    ) -> Result<T, ChunkingError> {
        if carried.is_empty() {
            return read(&self.totals());
        }
        // Domain numbers are u8. The aligned path needs no scratch.
        let mut suffix = [0_u64; u8::MAX as usize + 1];
        for domain in carried.iter().filter_map(|fact| self.start(fact)) {
            let count = &mut suffix[domain];
            *count = count.checked_add(1).ok_or(ChunkingError::Dimension)?;
        }
        read(&Projection {
            records: self,
            round: false,
            delta: Delta::Suffix(&suffix),
        })
    }

    pub(in crate::continuation) fn checked_chunk_counts(
        &self,
        carried: &[CycleFacts],
    ) -> Result<ChunkCensus, ChunkingError> {
        self.with_prefix(carried, |counts| counts.census())
    }

    #[cfg(test)]
    #[expect(
        clippy::unwrap_used,
        reason = "the fixtures supply a valid carried suffix"
    )]
    pub(super) fn chunk_counts(&self, carried: &[CycleFacts]) -> ChunkCensus {
        self.checked_chunk_counts(carried).unwrap()
    }

    pub(in crate::continuation) fn emitted_counts(
        &self,
        carried: &[CycleFacts],
    ) -> Result<Vec<u64>, ChunkingError> {
        let mut counts = self.counts.clone();
        for domain in carried.iter().filter_map(|fact| self.start(fact)) {
            let count = counts.get_mut(domain).ok_or(ChunkingError::Dimension)?;
            *count = count.checked_sub(1).ok_or(ChunkingError::Dimension)?;
        }
        Ok(counts)
    }

    /// The scout has already included the triggering row in its prefix.
    pub(in crate::continuation) fn transition(
        &self,
        domain: Option<usize>,
        added: &[u64],
        m_added: &mut u64,
    ) -> Result<Transition, ChunkingError> {
        if added.len() != self.counts.len() {
            return Err(ChunkingError::Dimension);
        }
        let limits = &self.limits;
        let mut count = 0;
        let mut domain_growth = false;
        let mut fits = true;
        let mut m_growth = false;
        let mut m_total = self
            .m_records
            .checked_add(*m_added)
            .ok_or(ChunkingError::Dimension)?;
        if let Some(d) = domain {
            let base = self.counts.get(d).ok_or(ChunkingError::Dimension)?;
            let before = added[d].checked_sub(1).ok_or(ChunkingError::Dimension)?;
            count = base.checked_add(added[d]).ok_or(ChunkingError::Dimension)?;
            domain_growth = !Self::stays_in_bucket(base + before, 1);
            fits = count <= limits.domains[d];
            if self.reservation.is_some() && rounded(count - 1) != rounded(count) {
                domain_growth = true;
                fits &= self.check_added(added, false).is_some();
            } else if self.reservation.is_none()
                && self
                    .registered_configuration
                    .is_some_and(Configuration::xbigint)
                && self.is_integer(d)
            {
                fits &= self.check_added(added, false).is_some();
            }
            if self.is_m(d) {
                m_growth = !Self::stays_in_bucket(m_total, 1);
                m_total = m_total.checked_add(1).ok_or(ChunkingError::Dimension)?;
                *m_added = m_total - self.m_records;
            }
        }
        Ok(Transition {
            fits: fits && m_total <= limits.m_records,
            domain_growth,
            m_growth,
            count,
            m_total,
        })
    }

    // The observer checked every increment against this same base and the
    // journal matched its overlay with the emitted slice before any mutation.
    pub(in crate::continuation) fn commit_overlay(
        &mut self,
        added: &[u64],
        dirty: &[u8],
        m_added: u64,
        thresholds: &mut Thresholds,
    ) {
        for &d in dirty {
            let i = usize::from(d);
            thresholds.domains[i].remaining -= added[i];
            self.counts[i] += added[i];
            if let Some(r) = &mut self.reservation {
                r.commit(i, self.counts[i]);
            }
        }
        thresholds.m -= m_added;
        self.m_records += m_added;
    }

    /// The caller checked each transition against its own prospective prefix.
    pub(in crate::continuation) fn commit_checked_segment(
        &mut self,
        census: &Census,
        added: &[u64],
        joint: Option<&mut JointBudget>,
    ) -> bool {
        let Some(m_added) = self.check_added(added, false) else {
            return false;
        };
        if let Some(joint) = joint {
            if let JointRam::Dynamic(ram) = &mut joint.ram {
                if !ram.apply_delta(&census.nonzero_delta) {
                    return false;
                }
                ram.access = ram.access.max(DynamicRam::word_bits(census.highest_word));
            }
            joint.checked = true;
        }
        self.add_counts(added, m_added);
        true
    }

    pub(in crate::continuation) fn restart_empty(
        &mut self,
        joint: Option<&mut JointBudget>,
        pinned_ram: Option<u8>,
    ) {
        self.reset();
        if let Some(joint) = joint {
            joint.successor(&[], pinned_ram);
        }
    }
}

impl JointBudget {
    pub(in crate::continuation) fn commit_access(&mut self, highest: u64) {
        if let JointRam::Dynamic(ram) = &mut self.ram {
            ram.access = ram.access.max(DynamicRam::word_bits(highest));
        }
        self.checked = true;
    }

    pub(in crate::continuation) fn commit_histogram(
        &mut self,
        histogram: &[i64; 65],
        mut touched: u128,
    ) {
        if let JointRam::Dynamic(ram) = &mut self.ram {
            while touched != 0 {
                let bit = touched.trailing_zeros() as usize;
                touched &= touched - 1;
                if bit > usize::from(ram.floor) {
                    ram.nonzero[bit] = histogram[bit];
                }
            }
        }
    }

    pub(in crate::continuation) fn checked(&self) -> bool {
        self.checked
    }

    pub(in crate::continuation) fn after_access(&self, highest: u64) -> Option<u8> {
        self.ram.after_access(highest)
    }

    pub(in crate::continuation) fn seed(
        &mut self,
        nonzero: &[i64; 65],
    ) -> Result<(), ChunkingError> {
        if self.checked || nonzero.iter().any(|&n| n < 0) {
            return Err(ChunkingError::Dimension);
        }
        if let JointRam::Dynamic(ram) = &mut self.ram {
            ram.nonzero = *nonzero;
            ram.initial = ram.initial.max(ram.image_exponent());
            ram.access = ram.initial;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use binary_jolt_arith::{BytecodeRow, KeccakCall, MemoryCall};
    use std::error::Error;

    // keep: (c) Cached headroom ends at the first scalar bucket change or cap violation.
    #[test]
    fn headroom_matches_scalar_limits() {
        for n in (0..=257).chain([1 << 63, u64::MAX]) {
            for limit in [n, n.saturating_add(3), u64::MAX] {
                let room = Thresholds::remaining(n, limit);
                let stable = |added| {
                    RecordBudget::stays_in_bucket(n, added)
                        && n.checked_add(added).is_some_and(|total| total <= limit)
                };
                assert!(stable(room));
                assert!(!stable(room + 1));
            }
        }
    }

    // keep: (c) A split must apply successor limits to the very first resumed operation.
    #[test]
    fn restart_uses_successor_limits_for_each_route() -> Result<(), Box<dyn Error>> {
        let code = [BytecodeRow {
            call: Some(MemoryCall::Keccak(KeccakCall::KeccakF)),
            ..Default::default()
        }];
        let mut budget = RecordBudget::unlimited(&code, false)?;
        let fact = CycleFacts::default();
        let domain = budget.start(&fact).ok_or(ChunkingError::Dimension)?;
        budget.limit_successor(domain, 0);
        assert!(budget.accept(&fact));
        let mut added = vec![0; budget.counts.len()];
        added[domain] = 1;
        for strict in [false, true] {
            let mut resumed = budget.clone();
            if strict {
                resumed.restart_empty(None, None);
            } else {
                resumed.reset();
            }
            assert_eq!(resumed.totals().keccak()?, [0, 0]);
            assert!(!resumed.accept(&fact));
            let mut m_added = 0;
            assert!(!resumed.transition(Some(domain), &added, &mut m_added)?.fits);
            assert!(!resumed.commit_checked_segment(&Census::default(), &added, None));
            assert_eq!(resumed.totals().keccak()?, [0, 0]);
        }
        Ok(())
    }

    // keep: (e) an exact Xbigint budget gives zero scout headroom and refuses a same-bucket W crossing
    #[test]
    fn xbigint_exact_budget_refuses_same_bucket_crossing_with_zero_headroom(
    ) -> Result<(), Box<dyn Error>> {
        use binary_jolt_arith::bytecode::Mode;
        use binary_jolt_arith::family::capacity::{RecordEntries, RecordEntry};
        use binary_jolt_arith::{Addon, Variant};
        use binary_jolt_isa::BigintFlavour;
        use binary_jolt_verifier::admission::descriptor::rows;

        let row = rows::scoped_eth_block(Configuration::ALL_ON.with(Addon::Xbigint))?;
        let flavour = BigintFlavour::from_slot(0, false).ok_or(ChunkingError::Dimension)?;
        let bytecode = [
            BytecodeRow {
                mode: Mode::for_source(MOpcode::REM.source_kind()),
                ..Default::default()
            },
            BytecodeRow {
                variant: Some(Variant::ADVICE),
                call: Some(MemoryCall::Bigint(flavour)),
                ..Default::default()
            },
        ];
        let rem_fact = CycleFacts::default();
        let mul_fact = CycleFacts {
            bytecode_index: 1,
            ..Default::default()
        };
        let mut budget = RecordBudget::new(&bytecode, &row, 26)?;
        let width = budget.counts.len();
        let m_rem = budget.start(&rem_fact).ok_or(ChunkingError::Dimension)?;
        let b_mul = budget.start(&mul_fact).ok_or(ChunkingError::Dimension)?;

        // Seed (2^24 + 3, 3 * 2^22 - 1), one REM below W = 2^35 inside the 2^25 height bucket.
        let seed_rem = (1_u64 << 24) + 3;
        let seed_mul = (3_u64 << 22) - 1;
        budget.add(m_rem, seed_rem);
        budget.add(b_mul, seed_mul);
        assert_eq!(budget.m_records, seed_rem);
        assert_eq!(budget.headroom(m_rem, seed_rem), 0);
        assert_eq!(budget.headroom(b_mul, seed_mul), 0);

        let mut thresholds = Thresholds::new(&budget, false)?;
        let mut covered_m = 0;
        assert!(!thresholds.covers(m_rem, 1, &mut covered_m));
        assert!(!thresholds.covers(b_mul, 1, &mut covered_m));
        assert_eq!(covered_m, 0);

        // Two REMs in one overlay: step 1 hits W = 2^35, step 2 crosses inside the same bucket.
        let mut overlay = vec![0_u64; width];
        let mut overlay_m = 0;
        overlay[m_rem] = 1;
        let step1 = budget.transition(Some(m_rem), &overlay, &mut overlay_m)?;
        assert!(step1.fits);
        assert!(!step1.domain_growth);
        assert_eq!(step1.count, seed_rem + 1);
        assert_eq!(step1.m_total, seed_rem + 1);
        assert_eq!(overlay_m, 1);

        overlay[m_rem] = 2;
        let step2 = budget.transition(Some(m_rem), &overlay, &mut overlay_m)?;
        assert!(!step2.fits);
        assert!(!step2.domain_growth);
        assert_eq!(step2.count, seed_rem + 2);
        assert_eq!(step2.m_total, seed_rem + 2);
        assert_eq!(overlay_m, 2);
        // Aborting the refused overlay leaves the base counts untouched.
        assert_eq!(budget.counts[m_rem], seed_rem);
        assert_eq!(budget.counts[b_mul], seed_mul);
        assert_eq!(budget.m_records, seed_rem);

        // Commit the accepted prefix to (2^24 + 4, 3 * 2^22 - 1), where W = 2^35 exactly.
        let mut one_rem = vec![0_u64; width];
        one_rem[m_rem] = 1;
        let mut m_added = 0;
        let commit_step = budget.transition(Some(m_rem), &one_rem, &mut m_added)?;
        assert!(commit_step.fits && !commit_step.domain_growth);
        thresholds.refresh(&budget, m_rem, &commit_step);
        budget.commit_overlay(&one_rem, &[u8::try_from(m_rem)?], m_added, &mut thresholds);
        let exact_rem = (1_u64 << 24) + 4;
        assert_eq!(budget.counts[m_rem], exact_rem);
        assert_eq!(budget.counts[b_mul], seed_mul);
        assert_eq!(budget.m_records, exact_rem);
        assert_eq!(budget.headroom(m_rem, exact_rem), 0);
        assert!(budget.fits_single());

        let prefix_entries = RecordEntries::new([
            RecordEntry::new(
                RecordType::M(MOpcode::REM),
                u32::try_from(exact_rem)?,
                Some(u32::try_from(exact_rem)?),
            )?,
            RecordEntry::new(
                RecordType::Bigint(flavour),
                u32::try_from(seed_mul)?,
                Some(u32::try_from(seed_mul)?),
            )?,
        ])?;
        assert_eq!(row.check_capacities(26, &prefix_entries), Ok(()));

        // One more REM in the same height bucket must refuse on every entry with no mutation.
        let mut m_added = 0;
        let refused = budget.transition(Some(m_rem), &one_rem, &mut m_added)?;
        assert!(!refused.fits);
        assert!(!refused.domain_growth);
        assert_eq!(refused.count, exact_rem + 1);
        assert_eq!(refused.m_total, exact_rem + 1);
        assert_eq!(m_added, 1);
        assert!(budget.check_added(&one_rem, false).is_none());
        assert!(!budget.commit_checked_segment(&Census::default(), &one_rem, None));
        assert!(!budget.accept(&rem_fact));
        assert_eq!(budget.counts[m_rem], exact_rem);
        assert_eq!(budget.counts[b_mul], seed_mul);
        assert_eq!(budget.m_records, exact_rem);

        // Restarting a fresh chunk accepts the carried REM operation.
        assert!(budget.restart(&[], &rem_fact));
        assert_eq!(budget.counts[m_rem], 1);
        assert_eq!(budget.counts[b_mul], 0);
        assert_eq!(budget.m_records, 1);
        assert!(budget.fits_single());
        Ok(())
    }

    // keep: (e) a ladder Xbigint budget refuses a combined rounded W crossing, keeps the prefix valid, restarts, and rejects an oversized zero-live pin
    #[test]
    fn xbigint_ladder_budget_refuses_combined_rounded_crossing_and_oversized_pin(
    ) -> Result<(), Box<dyn Error>> {
        use crate::continuation::{EdgeRefusal, RunProfile};
        use crate::error::CapacityError;
        use binary_jolt_arith::bytecode::Mode;
        use binary_jolt_arith::family::capacity::{RecordEntries, RecordEntry};
        use binary_jolt_arith::{Addon, TraceExponent, Variant};
        use binary_jolt_isa::BigintFlavour;
        use binary_jolt_verifier::admission::descriptor::{rows, DomainError};

        let row = rows::scoped_eth_block(Configuration::ALL_ON.with(Addon::Xbigint))?;
        let flavour = BigintFlavour::from_slot(0, false).ok_or(ChunkingError::Dimension)?;
        let bytecode = [
            BytecodeRow {
                mode: Mode::for_source(MOpcode::REM.source_kind()),
                ..Default::default()
            },
            BytecodeRow {
                variant: Some(Variant::ADVICE),
                call: Some(MemoryCall::Bigint(flavour)),
                ..Default::default()
            },
        ];
        let rem_fact = CycleFacts::default();
        let mul_fact = CycleFacts {
            bytecode_index: 1,
            ..Default::default()
        };
        let mut budget =
            RecordBudget::new(&bytecode, &row, 26)?.with_ladder(TraceExponent::literal::<26>());
        let width = budget.counts.len();
        let m_rem = budget.start(&rem_fact).ok_or(ChunkingError::Dimension)?;
        let b_mul = budget.start(&mul_fact).ok_or(ChunkingError::Dimension)?;

        // Seed (4 * 2^22, 10 * 2^20): reserved W = 14 * 2^31.
        // REM + 1 rounds to 5 * 2^22 (W = 15 * 2^31); MulMod + 1 rounds to 12 * 2^20 (W = 16 * 2^31);
        // both round to W = 17 * 2^31 > 2^35 while live counts, scalar caps, and cycles all fit.
        let base_rem = 4_u64 << 22;
        let base_mul = 10_u64 << 20;
        let next_rem = 5_u64 << 22;
        let next_mul = 12_u64 << 20;
        budget.add(m_rem, base_rem);
        budget.add(b_mul, base_mul);
        assert_eq!(rounded(base_rem + 1), Some(next_rem));
        assert_eq!(rounded(base_mul + 1), Some(next_mul));
        assert!(next_rem <= budget.limits.domains[m_rem]);
        assert!(next_mul <= budget.limits.domains[b_mul]);
        assert!(next_rem <= budget.limits.m_records);
        assert!(next_rem + next_mul <= (1_u64 << 26));

        let mut live_m = [0_u64; MOpcode::ALL.len()];
        live_m[MOpcode::REM as usize] = base_rem + 1;
        let mut live_b = [0_u64; BIGINT_CLASSES];
        live_b[0] = base_mul + 1;
        assert_eq!(
            check_integer_record_law(row.fields().configuration, &live_m, &live_b),
            Ok(())
        );

        let mut one_rem = vec![0_u64; width];
        one_rem[m_rem] = 1;
        let mut one_mul = vec![0_u64; width];
        one_mul[b_mul] = 1;
        let mut both = vec![0_u64; width];
        both[m_rem] = 1;
        both[b_mul] = 1;

        assert!(budget.fits(m_rem, 1));
        assert_eq!(budget.check_added(&one_rem, false), Some(1));
        assert!(budget.fits(b_mul, 1));
        assert_eq!(budget.check_added(&one_mul, false), Some(0));
        assert_eq!(budget.check_added(&both, false), None);
        assert!(!budget.commit_checked_segment(&Census::default(), &both, None));
        assert!(!budget.accept_all(&[rem_fact, mul_fact]));
        assert_eq!(budget.counts[m_rem], base_rem);
        assert_eq!(budget.counts[b_mul], base_mul);
        assert_eq!(budget.m_records, base_rem);

        // Overlay probe: REM alone passes (15), then MulMod fails (17); abort leaves base intact.
        let mut thresholds = Thresholds::new(&budget, false)?;
        let mut overlay = vec![0_u64; width];
        let mut overlay_m = 0;
        overlay[m_rem] = 1;
        let tr1 = budget.transition(Some(m_rem), &overlay, &mut overlay_m)?;
        assert!(tr1.fits && tr1.domain_growth);
        assert_eq!(tr1.count, base_rem + 1);
        assert_eq!(tr1.m_total, base_rem + 1);
        assert_eq!(overlay_m, 1);
        thresholds.refresh(&budget, m_rem, &tr1);

        overlay[b_mul] = 1;
        let tr2 = budget.transition(Some(b_mul), &overlay, &mut overlay_m)?;
        assert!(!tr2.fits && tr2.domain_growth);
        assert_eq!(tr2.count, base_mul + 1);
        assert_eq!(tr2.m_total, base_rem + 1);
        assert_eq!(overlay_m, 1);
        assert_eq!(budget.counts[m_rem], base_rem);
        assert_eq!(budget.counts[b_mul], base_mul);
        assert_eq!(budget.m_records, base_rem);

        // Commit the REM prefix via overlay, then replay MulMod and verify no partial mutation.
        let mut commit_thresholds = Thresholds::new(&budget, false)?;
        let mut m_added = 0;
        let tr_commit = budget.transition(Some(m_rem), &one_rem, &mut m_added)?;
        assert!(tr_commit.fits);
        commit_thresholds.refresh(&budget, m_rem, &tr_commit);
        budget.commit_overlay(
            &one_rem,
            &[u8::try_from(m_rem)?],
            m_added,
            &mut commit_thresholds,
        );
        assert_eq!(budget.counts[m_rem], base_rem + 1);
        assert_eq!(budget.counts[b_mul], base_mul);
        assert_eq!(budget.m_records, base_rem + 1);
        assert!(!budget.accept(&mul_fact));
        assert_eq!(budget.counts[m_rem], base_rem + 1);
        assert_eq!(budget.counts[b_mul], base_mul);
        assert_eq!(budget.m_records, base_rem + 1);

        // The committed prefix's reserved capacities pass the verifier; the combined shape fails.
        let reserved = budget.totals().reserved().census()?;
        assert_eq!(reserved.m[MOpcode::REM as usize], next_rem);
        assert_eq!(reserved.bigint[0], base_mul);
        let prefix_entries = RecordEntries::new([
            RecordEntry::new(
                RecordType::M(MOpcode::REM),
                u32::try_from(next_rem)?,
                Some(u32::try_from(base_rem + 1)?),
            )?,
            RecordEntry::new(
                RecordType::Bigint(flavour),
                u32::try_from(base_mul)?,
                Some(u32::try_from(base_mul)?),
            )?,
        ])?;
        assert_eq!(row.check_capacities(26, &prefix_entries), Ok(()));
        let oversized_entries = RecordEntries::new([
            RecordEntry::new(
                RecordType::M(MOpcode::REM),
                u32::try_from(next_rem)?,
                Some(0),
            )?,
            RecordEntry::new(
                RecordType::Bigint(flavour),
                u32::try_from(next_mul)?,
                Some(0),
            )?,
        ])?;
        assert_eq!(
            row.check_capacities(26, &oversized_entries),
            Err(DomainError::Resource("bigint records"))
        );

        // Restarting accepts the carried MulMod on the successor chunk.
        assert!(budget.restart(&[], &mul_fact));
        assert_eq!(budget.counts[m_rem], 0);
        assert_eq!(budget.counts[b_mul], 1);
        assert_eq!(budget.m_records, 0);
        assert_eq!(budget.totals().reserved().census()?.bigint[0], 1);

        // Reject the oversized pin with zero live counts in RunProfile::resolve and pin_capacities.
        let oversized_profile = CapacityProfile::from_capacities([
            (RecordType::M(MOpcode::REM), u32::try_from(next_rem)?),
            (RecordType::Bigint(flavour), u32::try_from(next_mul)?),
        ])?;
        let refused_profile = RunProfile::resolve(&row, 26, Some(oversized_profile.clone()));
        assert!(matches!(
            &refused_profile,
            Err(ChunkingError::ProfileRefused {
                single: EdgeRefusal::Verifier(single),
                continuation: Some(EdgeRefusal::Verifier(continuation)),
            }) if matches!(
                **single,
                ChunkingError::Capacity(CapacityError::Resource("bigint records"))
            ) && matches!(
                **continuation,
                ChunkingError::Capacity(CapacityError::Resource("bigint records"))
            )
        ));
        assert!(matches!(
            budget.pin_capacities(&row, 26, &oversized_profile),
            Err(ChunkingError::Capacity(CapacityError::Resource(
                "bigint records"
            )))
        ));
        assert!(budget.registered_configuration.is_some());
        Ok(())
    }
}
