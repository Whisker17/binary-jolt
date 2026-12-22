//! Per-chunk record counters and joint placement checks for continuation cuts.

mod declared;
mod placement;
mod projection;
mod ram;
mod reservation;
pub(in crate::continuation) use declared::DeferredSegment;
use declared::{DeclaredCache, ExactDeclared};
pub(super) use placement::{CutPlacement, PlacementWork};
pub(super) use projection::{Projection, Thresholds};
pub(super) use ram::{access_extent, candidates, exclusive_extent, nonzero_delta, store_rows};
use ram::{DynamicRam, JointRam};
use reservation::Reservation;

use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use binary_jolt_arith::{
    bytecode::Mode,
    family::capacity::RecordType,
    integer::MOpcode,
    keccak::KeccakPartition,
    straddle::{size_byte, Family},
    BytecodeRow, Configuration, CycleFacts, Layout, MemoryCall, TraceExponent,
};
use binary_jolt_isa::BigintFlavour;
use binary_jolt_verifier::{
    admission::descriptor::{
        DomainError, JointAdmission, JointCut, RecordLimits, RegistrationDescriptor,
    },
    bitz::{
        bigint::BigintHeader,
        front::plan_records,
        piop::{BigintCounts, RecordCounts},
        plan::{plan_bigint_records, BitzPlan, PlanError, BIGINT_CLASSES},
    },
    commitment::BitsCommitmentScheme,
    continuation::{Continuation, Role, CHUNK_LOG_RAM_MAX},
    error::BinaryJoltVerifierError,
    key::FamilyEntry,
    preprocessing::VerifierPreprocessing,
    snapshot::SNAPSHOT_WORD_EXPONENTS,
    statement::{CheckedInputs, FamilyDescriptor, Statement},
};
use rayon::prelude::{IndexedParallelIterator, IntoParallelRefIterator, ParallelIterator};

use super::{caps::check_family_rows, cut::PortRam, ChunkCaps, ChunkingError};
use crate::{
    commitment::BitsCommitmentProver,
    family::{exponents_from_counts, FamilyCallCounts},
    prover::ProverPreprocessing,
};
use binary_jolt_tracer::segment::{Census, RecordDomains, SegmentError};

/// A chunk's records in the units its header declares. BitZ uses the class
/// counts in `m` and `bigint`. The family exponents use `calls` and `straddles`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ChunkCensus {
    pub(super) m: RecordCounts,
    pub(super) bigint: BigintCounts,
    pub(super) calls: FamilyCallCounts,
    pub(super) straddles: [u64; RecordType::STRADDLE_CLASSES],
}

impl Default for ChunkCensus {
    fn default() -> Self {
        Self {
            m: Default::default(),
            bigint: Default::default(),
            calls: Default::default(),
            straddles: [0; RecordType::STRADDLE_CLASSES],
        }
    }
}

impl ChunkCensus {
    pub(super) fn straddle_totals(&self) -> [u64; 2] {
        let (loads, stores) = self.straddles.split_at(RecordType::LOAD_CLASSES);
        [loads.iter().sum(), stores.iter().sum()]
    }

    pub(super) fn header(&self) -> BigintHeader {
        BigintHeader {
            counts: self.bigint,
            integer_counts: self.m,
        }
    }

    pub(super) fn exponents(&self, families: &[FamilyEntry]) -> Vec<u8> {
        let mut exponents = exponents_from_counts(self.calls, families);
        for (exponent, entry) in exponents
            .iter_mut()
            .zip(FamilyEntry::exponent_entries(families))
        {
            if let Some((_, count)) = Family::ALL
                .into_iter()
                .zip(self.straddle_totals())
                .find(|(family, _)| family.kind() == entry.kind)
            {
                *exponent =
                    size_byte(count.checked_sub(1).map(|n| n.bit_width() as u8)).unwrap_or(u8::MAX);
            }
        }
        exponents
    }
}

#[derive(Clone, Copy)]
pub(super) struct RecordClasses {
    pub(super) m: [Option<usize>; MOpcode::ALL.len()],
    pub(super) bigint: [Option<usize>; BIGINT_CLASSES],
    pub(super) binary: [[Option<usize>; RecordType::BINARY_CLASSES]; 2],
    pub(super) keccak: [Option<usize>; 2],
    pub(super) straddles: [Option<usize>; RecordType::STRADDLE_CLASSES],
}

#[derive(Clone, Copy, Default)]
pub(super) struct RecordOffsets {
    pub(super) m: [usize; MOpcode::ALL.len()],
    pub(super) bigint: usize,
    pub(super) bigint_by_flavour: [usize; BIGINT_CLASSES],
    pub(super) keccak: usize,
    pub(super) keccak_by_partition: [usize; 2],
    pub(super) gf: usize,
    pub(super) carryless: usize,
    pub(super) ports: usize,
    pub(super) straddles: [usize; Family::ALL.len()],
}

impl RecordClasses {
    pub(super) fn offsets(&self, counts: &[u64]) -> Result<RecordOffsets, ChunkingError> {
        let count = |domain: Option<usize>| -> Result<usize, ChunkingError> {
            domain.map_or(Ok(0), |domain| {
                counts
                    .get(domain)
                    .copied()
                    .and_then(|count| usize::try_from(count).ok())
                    .ok_or(ChunkingError::Dimension)
            })
        };
        let mut m = [0; MOpcode::ALL.len()];
        for (slot, domain) in m.iter_mut().zip(self.m) {
            *slot = count(domain)?;
        }
        let [gf, carryless] = self.binary;
        let total = |domains: &[Option<usize>]| {
            domains.iter().try_fold(0usize, |n, &domain| {
                n.checked_add(count(domain)?)
                    .ok_or(ChunkingError::Dimension)
            })
        };
        let gf = total(&gf)?;
        let carryless = total(&carryless)?;
        let [short, sponge] = self.keccak;
        let keccak_by_partition = [count(short)?, count(sponge)?];
        let keccak = keccak_by_partition[0]
            .checked_add(keccak_by_partition[1])
            .ok_or(ChunkingError::Dimension)?;
        let mut bigint = 0_usize;
        let mut bigint_by_flavour = [0; BIGINT_CLASSES];
        for (slot, domain) in bigint_by_flavour.iter_mut().zip(self.bigint) {
            *slot = count(domain)?;
            bigint = bigint.checked_add(*slot).ok_or(ChunkingError::Dimension)?;
        }
        let mut ports = keccak.checked_add(bigint).ok_or(ChunkingError::Dimension)?;
        let (loads, stores) = self.straddles.split_at(RecordType::LOAD_CLASSES);
        let straddles = [total(loads)?, total(stores)?];
        for n in straddles {
            ports = ports.checked_add(n).ok_or(ChunkingError::Dimension)?;
        }
        Ok(RecordOffsets {
            m,
            bigint,
            bigint_by_flavour,
            keccak,
            keccak_by_partition,
            gf,
            carryless,
            ports,
            straddles,
        })
    }
}

/// The record a bytecode row starts: one per M row, GF pair,
/// carryless row, and Keccak or bigint port call. The same rows carry the header counts.
fn record_type(row: &BytecodeRow) -> Option<RecordType> {
    match (row.call, row.mode) {
        (Some(MemoryCall::Keccak(call)), _) => Some(RecordType::Keccak(KeccakPartition::of(call))),
        (Some(MemoryCall::Bigint(flavour)), _) => Some(RecordType::Bigint(flavour)),
        (None, Some(Mode::Mul(opcode))) => Some(RecordType::M(opcode)),
        (None, Some(Mode::Gf(i))) => Some(RecordType::GfMultiply(i)),
        (None, Some(Mode::Cl(i))) => Some(RecordType::CarrylessMultiply(i)),
        (None, None) => None,
    }
}

/// Compact counter order follows the descriptor, or first use for an unlimited budget.
struct DomainIndex {
    by_id: [Option<usize>; RecordType::COUNT],
    types: Vec<RecordType>,
}

impl DomainIndex {
    fn new() -> Self {
        Self {
            by_id: [None; RecordType::COUNT],
            types: Vec::new(),
        }
    }

    fn insert(&mut self, ty: RecordType) -> Result<usize, DomainError> {
        let slot = self
            .by_id
            .get_mut(usize::from(ty.id()))
            .ok_or(DomainError::RecordDomains)?;
        Ok(*slot.get_or_insert_with(|| {
            self.types.push(ty);
            self.types.len() - 1
        }))
    }

    fn get(&self, ty: RecordType) -> Option<usize> {
        self.by_id.get(usize::from(ty.id())).copied().flatten()
    }
}

#[derive(Clone)]
struct Limits {
    /// One limit per descriptor domain, then zero for records it cannot declare.
    domains: Vec<u64>,
    m_records: u64,
}

impl Limits {
    fn new(limits: RecordLimits) -> Self {
        let mut domains: Vec<u64> = limits
            .partitioned_domains()
            .map(|(_, limit)| limit)
            .collect();
        domains.push(0);
        Self {
            domains,
            m_records: limits.m_records,
        }
    }
}

#[derive(Clone)]
pub struct RecordBudget {
    /// The domain index of the record each bytecode row starts.
    starts: Arc<[Option<u8>]>,
    /// The final, unknown counter has no record type.
    domain_types: Arc<[RecordType]>,
    /// The domain index of each M opcode, in opcode order.
    m_domains: [Option<usize>; MOpcode::ALL.len()],
    /// The domain index of each bigint fixture class, in ordinal order.
    bigint_domains: [Option<usize>; BIGINT_CLASSES],
    /// The GF and carryless domain indices.
    binary_domains: [[Option<usize>; RecordType::BINARY_CLASSES]; 2],
    keccak_domains: [Option<usize>; 2],
    straddle_domains: [Option<usize>; RecordType::STRADDLE_CLASSES],
    /// Every role has the same interval. Scout checkpoints share the cap vector.
    limits: Arc<Limits>,
    #[cfg(test)]
    successor_limits: Option<Arc<Limits>>,
    counts: Vec<u64>,
    reservation: Option<Reservation>,
    m_records: u64,
    xbigint: bool,
    registered_configuration: Option<Configuration>,
    joint_row: Option<RegistrationDescriptor>,
}

impl RecordBudget {
    pub(super) fn current_totals(&self) -> (&[u64], u64) {
        (&self.counts, self.m_records)
    }

    pub(super) fn new(
        bytecode: &[BytecodeRow],
        row: &RegistrationDescriptor,
        trace_bits: u8,
    ) -> Result<Self, DomainError> {
        let joint = row.uses_joint_continuation_budget();
        let limits = row.record_limits(trace_bits)?;
        let mut domains = DomainIndex::new();
        for (i, (key, _)) in limits.partitioned_domains().enumerate() {
            let ty = key.record_type().ok_or(DomainError::RecordDomains)?;
            if domains.insert(ty)? != i {
                return Err(DomainError::RecordDomains);
            }
        }
        let configuration = row.fields().configuration;
        Self::counting(
            bytecode,
            domains,
            Limits::new(limits),
            configuration.xbigint(),
            Some(configuration),
            joint.then(|| row.clone()),
        )
    }

    /// Counts the records of `bytecode`'s kinds without limits, for a program
    /// with no registration.
    pub fn unlimited(bytecode: &[BytecodeRow], xbigint: bool) -> Result<Self, DomainError> {
        let mut domains = DomainIndex::new();
        for ty in (0..RecordType::STRADDLE_CLASSES)
            .filter_map(RecordType::from_straddle_index)
            .chain(bytecode.iter().filter_map(record_type))
        {
            let _ = domains.insert(ty)?;
        }
        let limits = Limits {
            domains: vec![u64::MAX; domains.types.len() + 1],
            m_records: u64::MAX,
        };
        Self::counting(bytecode, domains, limits, xbigint, None, None)
    }

    fn counting(
        bytecode: &[BytecodeRow],
        domains: DomainIndex,
        limits: Limits,
        xbigint: bool,
        registered_configuration: Option<Configuration>,
        joint_row: Option<RegistrationDescriptor>,
    ) -> Result<Self, DomainError> {
        let unknown = u8::try_from(domains.types.len()).map_err(|_| DomainError::RecordDomains)?;
        let starts: Arc<[Option<u8>]> = if bytecode.len() >= 16_384 {
            bytecode
                .par_iter()
                .map(|row| record_type(row).map(|ty| domains.get(ty).map_or(unknown, |d| d as u8)))
                .collect::<Vec<_>>()
                .into()
        } else {
            bytecode
                .iter()
                .map(|row| record_type(row).map(|ty| domains.get(ty).map_or(unknown, |d| d as u8)))
                .collect()
        };
        let m_domains = MOpcode::ALL.map(|op| domains.get(RecordType::M(op)));
        let bigint_domains = std::array::from_fn(|i| {
            BigintFlavour::from_index(i as u8).and_then(|f| domains.get(RecordType::Bigint(f)))
        });
        let binary_domains = [
            std::array::from_fn(|i| domains.get(RecordType::GfMultiply(i as u8))),
            std::array::from_fn(|i| domains.get(RecordType::CarrylessMultiply(i as u8))),
        ];
        let keccak_domains = KeccakPartition::ALL.map(|p| domains.get(RecordType::Keccak(p)));
        let straddle_domains = std::array::from_fn(|i| {
            RecordType::from_straddle_index(i).and_then(|ty| domains.get(ty))
        });
        Ok(Self {
            starts,
            domain_types: domains.types.into(),
            m_domains,
            bigint_domains,
            binary_domains,
            keccak_domains,
            straddle_domains,
            counts: vec![0; limits.domains.len()],
            reservation: None,
            limits: Arc::new(limits),
            #[cfg(test)]
            successor_limits: None,
            m_records: 0,
            xbigint,
            registered_configuration,
            joint_row,
        })
    }

    pub(super) fn classes(&self) -> RecordClasses {
        RecordClasses {
            m: self.m_domains,
            bigint: self.bigint_domains,
            binary: self.binary_domains,
            keccak: self.keccak_domains,
            straddles: self.straddle_domains,
        }
    }

    pub(super) fn joint<S: BitsCommitmentScheme>(
        &mut self,
        preprocessing: &VerifierPreprocessing<S>,
        bytecode: &[BytecodeRow],
        statement: &Statement,
        log_T: TraceExponent,
        ram_exponent: Option<u8>,
    ) -> Option<JointBudget> {
        self.joint_row.take().map(|row| {
            JointBudget::new(row, preprocessing, bytecode, statement, log_T, ram_exponent)
        })
    }

    fn start(&self, fact: &CycleFacts) -> Option<usize> {
        self.start_at(fact.bytecode_index)
    }

    fn start_at(&self, index: u32) -> Option<usize> {
        self.starts
            .get(index as usize)
            .copied()
            .flatten()
            .map(usize::from)
    }

    pub(super) fn domain(&self, fact: &CycleFacts, ports: PortRam<'_>) -> Option<usize> {
        match ports.straddle() {
            Some(pair) => Some(self.straddle_start_domain(
                RecordType::straddle_ordinal(pair).and_then(|i| self.straddle_domains[i]),
            )),
            None => self.start(fact),
        }
    }

    fn straddle_start_domain(&self, domain: Option<usize>) -> usize {
        domain.unwrap_or(self.counts.len() - 1)
    }

    /// Computes the exact scout record-domain table for `preprocessing` at
    /// `trace_bits` without waiting for chunk-builder RAM or advice setup.
    pub fn scout_domains_for<S: BitsCommitmentProver>(
        preprocessing: &ProverPreprocessing<S>,
        trace_bits: u8,
    ) -> Result<RecordDomains, ChunkingError> {
        let bytecode = preprocessing.bytecode();
        let rows = bytecode.rows();
        let row = preprocessing
            .verifier()
            .registration()
            .map_err(BinaryJoltVerifierError::from)?;
        let budget = match row {
            Some(row) => Self::new(rows, row, trace_bits),
            None => Self::unlimited(rows, bytecode.configuration().xbigint()),
        }
        .map_err(BinaryJoltVerifierError::from)?;
        Ok(budget.scout_record_domains(rows)?)
    }

    /// Builds the scout's domain table from the bytecode used to create this budget.
    pub fn scout_record_domains(
        &self,
        bytecode: &[BytecodeRow],
    ) -> Result<RecordDomains, SegmentError> {
        let len = bytecode.len().min(self.starts.len());
        let starts = if len >= 16_384 {
            bytecode[..len]
                .par_iter()
                .zip(self.starts[..len].par_iter())
                .filter_map(|(row, &domain)| row.variant.is_some().then_some((row.pc, domain)))
                .collect()
        } else {
            bytecode
                .iter()
                .zip(self.starts.iter())
                .filter_map(|(row, &domain)| row.variant.is_some().then_some((row.pc, domain)))
                .collect()
        };
        RecordDomains::new(
            starts,
            self.straddle_domains
                .map(|domain| self.straddle_start_domain(domain) as u8),
            self.counts.len(),
        )
    }

    fn is_m(&self, domain: usize) -> bool {
        matches!(self.domain_types.get(domain), Some(RecordType::M(_)))
    }

    fn is_bigint(&self, domain: usize) -> bool {
        matches!(self.domain_types.get(domain), Some(RecordType::Bigint(_)))
    }

    fn is_integer(&self, domain: usize) -> bool {
        self.is_m(domain) || self.is_bigint(domain)
    }

    #[cfg(test)]
    fn limit_successor(&mut self, domain: usize, cap: u64) {
        let next = self
            .successor_limits
            .get_or_insert_with(|| Arc::clone(&self.limits));
        Arc::make_mut(next).domains[domain] = cap;
    }

    // A ladder step can exhaust the joint M budget before the live counts reach it.
    fn m_growth_fits(&self, reservation: &Reservation, growth: u64) -> bool {
        growth == 0
            || self
                .m_domains
                .iter()
                .flatten()
                .map(|&d| reservation.capacity(d))
                .sum::<u64>()
                + growth
                <= self.limits.m_records
    }

    fn fits(&self, domain: usize, added: u64) -> bool {
        let within = |count: u64, limit: u64| count.checked_add(added).is_some_and(|n| n <= limit);
        let scalar = self
            .counts
            .get(domain)
            .zip(self.limits.domains.get(domain))
            .is_some_and(|(&count, &limit)| {
                within(count, limit)
                    && self.reservation.as_ref().is_none_or(|r| {
                        r.growth(domain, count + added, limit)
                            .is_some_and(|delta| !self.is_m(domain) || self.m_growth_fits(r, delta))
                    })
            })
            && (!self.is_m(domain) || within(self.m_records, self.limits.m_records));
        if !scalar || !self.is_integer(domain) {
            return scalar;
        }
        if let Some(r) = &self.reservation {
            if self
                .counts
                .get(domain)
                .is_some_and(|&count| count + added <= r.capacity(domain))
            {
                return true;
            }
        }
        self.integer_budget_fits(Some((domain, added)), None)
    }

    fn add(&mut self, domain: usize, added: u64) {
        if let Some(count) = self.counts.get_mut(domain) {
            *count += added;
            if let Some(r) = &mut self.reservation {
                r.commit(domain, *count);
            }
        }
        if self.is_m(domain) {
            self.m_records += added;
        }
    }

    fn stays_in_bucket(count: u64, added: u64) -> bool {
        match added {
            0 => true,
            1 => count != 0 && !count.is_power_of_two() && count < (1_u64 << 63),
            _ => {
                count != 0
                    && count
                        .checked_next_power_of_two()
                        .is_some_and(|end| added <= end - count)
            }
        }
    }

    /// Counts `fact`'s record, or leaves the counters unchanged and returns false
    /// when the record does not fit.
    pub(super) fn accept(&mut self, fact: &CycleFacts) -> bool {
        self.accept_with_port(fact, PortRam::default())
    }

    pub(super) fn accept_with_port(&mut self, fact: &CycleFacts, ports: PortRam<'_>) -> bool {
        let Some(domain) = self.domain(fact, ports) else {
            return true;
        };
        let fits = self.fits(domain, 1);
        if fits {
            self.add(domain, 1);
        }
        fits
    }

    pub(super) fn accept_checked<S: BitsCommitmentProver>(
        &mut self,
        fact: &CycleFacts,
        ports: PortRam<'_>,
        joint: Option<&mut JointBudget>,
        preprocessing: &ProverPreprocessing<S>,
    ) -> bool {
        self.accept_checked_verifier(fact, ports, joint, preprocessing.verifier())
    }

    pub(in crate::continuation) fn accept_checked_verifier<S: BitsCommitmentScheme>(
        &mut self,
        fact: &CycleFacts,
        ports: PortRam<'_>,
        joint: Option<&mut JointBudget>,
        verifier: &VerifierPreprocessing<S>,
    ) -> bool {
        let Some(joint) = joint else {
            return self.accept_with_port(fact, ports);
        };
        let domain = self.domain(fact, ports);
        if domain.is_none() && joint.checked && matches!(joint.ram, JointRam::Pinned(_)) {
            return true;
        }
        if domain.is_some_and(|d| !self.fits(d, 1)) {
            return false;
        }
        let crosses_bucket = domain.is_some_and(|d| {
            if let Some(r) = &self.reservation {
                self.counts.get(d).is_some_and(|&n| n == r.capacity(d))
            } else {
                self.counts
                    .get(d)
                    .is_some_and(|&n| !Self::stays_in_bucket(n, 1))
                    || (self.is_m(d) && !Self::stays_in_bucket(self.m_records, 1))
            }
        });
        let highest = fact.ram_word_index.max(ports.extent().saturating_sub(1));
        let ram = joint.ram.after_access(highest);
        // Placement is fixed within the key. The domain caps above and the
        // cutter's row limit bound exact live counts and expanded call rows.
        if !joint.checked || crosses_bucket || ram != joint.ram.exponent() {
            #[cfg(test)]
            {
                joint.placement_checks += 1;
            }
            if !self
                .project_fact(domain)
                .reserved()
                .census()
                .is_ok_and(|prefix| joint.admits_exact(verifier, &prefix, ram))
            {
                return false;
            }
        }
        if let Some(d) = domain {
            self.add(d, 1);
        }
        joint.checked = true;
        if let JointRam::Dynamic(ram) = &mut joint.ram {
            ram.access = ram.access.max(DynamicRam::word_bits(highest));
            if ports.straddle().is_none() {
                ram.store(fact, &joint.stores, 1);
            }
            for (word, delta) in ports.deltas() {
                ram.count(word, delta);
            }
        }
        true
    }

    /// Counts all of `facts` when they fit together; otherwise changes nothing.
    pub(super) fn accept_all(&mut self, facts: &[CycleFacts]) -> bool {
        let domains = self.counts.len();
        let this = &*self;
        let added = facts
            .par_iter()
            .fold(
                || vec![0_u64; domains],
                |mut added, fact| {
                    if let Some(count) = this.start(fact).and_then(|d| added.get_mut(d)) {
                        *count += 1;
                    }
                    added
                },
            )
            .reduce(
                || vec![0_u64; domains],
                |mut left, right| {
                    left.iter_mut().zip(right).for_each(|(l, r)| *l += r);
                    left
                },
            );
        let Some(m_added) = self.check_added(&added, false) else {
            return false;
        };
        self.add_counts(&added, m_added);
        true
    }

    #[cfg(test)]
    fn census_with_segment(&self, added: &[u64]) -> Result<ChunkCensus, ChunkingError> {
        self.project_segment(added)?.reserved().census()
    }

    pub(super) fn accept_segment(
        &mut self,
        census: &Census,
        added: &[u64],
        joint: Option<&mut JointBudget>,
    ) -> bool {
        if joint.as_ref().is_some_and(|joint| !joint.checked) || added.len() != self.counts.len() {
            return false;
        }
        let Some(m_added) = self.check_added(added, joint.is_some()) else {
            return false;
        };
        if let Some(JointRam::Dynamic(ram)) = joint.map(|joint| &mut joint.ram) {
            if !ram.add_window(census.highest_word, &census.nonzero_delta) {
                return false;
            }
        }
        self.add_counts(added, m_added);
        true
    }

    pub(super) fn check_added(&self, added: &[u64], stable_bucket: bool) -> Option<u64> {
        if added.len() != self.counts.len() {
            return None;
        }
        let mut m_added = 0_u64;
        let mut growth = 0;
        let mut m_growth = 0;
        let mut integer_grew = false;
        for (domain, ((&count, &limit), &added)) in self
            .counts
            .iter()
            .zip(&self.limits.domains)
            .zip(added)
            .enumerate()
        {
            if count.checked_add(added).is_none_or(|total| total > limit)
                || (stable_bucket
                    && self.reservation.is_none()
                    && !Self::stays_in_bucket(count, added))
            {
                return None;
            }
            if let Some(r) = &self.reservation {
                let delta = r.growth(domain, count + added, limit)?;
                growth += delta;
                if self.is_m(domain) {
                    m_growth += delta;
                }
                if growth > r.remaining() || (stable_bucket && delta != 0) {
                    return None;
                }
                if delta != 0 && self.is_integer(domain) {
                    integer_grew = true;
                }
            } else if added != 0 && self.is_integer(domain) {
                integer_grew = true;
            }
            if self.is_m(domain) {
                m_added = m_added.checked_add(added)?;
            }
        }
        if self
            .reservation
            .as_ref()
            .is_some_and(|r| !self.m_growth_fits(r, m_growth))
        {
            return None;
        }
        if integer_grew && !self.integer_budget_fits(None, Some(added)) {
            return None;
        }
        self.m_records
            .checked_add(m_added)
            .filter(|&total| total <= self.limits.m_records)
            .filter(|_| {
                !stable_bucket
                    || self.reservation.is_some()
                    || Self::stays_in_bucket(self.m_records, m_added)
            })
            .map(|_| m_added)
    }

    fn add_counts(&mut self, added: &[u64], m_added: u64) {
        for (d, (count, added)) in self.counts.iter_mut().zip(added).enumerate() {
            *count += added;
            if let Some(r) = &mut self.reservation {
                r.commit(d, *count);
            }
        }
        self.m_records += m_added;
    }

    /// Whether the counted records fit a Single chunk.
    pub(super) fn fits_single(&self) -> bool {
        self.counts
            .iter()
            .zip(&self.limits.domains)
            .all(|(count, limit)| count <= limit)
            && self.m_records <= self.limits.m_records
            && self.integer_budget_fits(None, None)
    }

    /// Starts a successor chunk with the carried facts and `next`; false when they
    /// alone exceed an empty chunk.
    pub(super) fn restart(&mut self, carried: &[CycleFacts], next: &CycleFacts) -> bool {
        self.reset();
        carried.iter().all(|fact| self.accept(fact)) && self.accept(next)
    }

    pub(super) fn restart_checked<S: BitsCommitmentProver>(
        &mut self,
        carried: &[CycleFacts],
        next: &CycleFacts,
        ports: PortRam<'_>,
        joint: Option<&mut JointBudget>,
        preprocessing: &ProverPreprocessing<S>,
        pinned_ram: Option<u8>,
    ) -> bool {
        let Some(joint) = joint else {
            if ports.straddle().is_none() {
                return self.restart(carried, next);
            }
            self.reset();
            return carried.iter().all(|fact| self.accept(fact))
                && self.accept_with_port(next, ports);
        };
        self.reset();
        joint.successor(carried, pinned_ram);
        carried
            .iter()
            .all(|fact| self.accept_checked(fact, PortRam::default(), Some(joint), preprocessing))
            && self.accept_checked(next, ports, Some(joint), preprocessing)
    }

    pub(super) fn reset(&mut self) {
        #[cfg(test)]
        if let Some(next) = self.successor_limits.take() {
            self.limits = next;
        }
        if let Some(r) = &mut self.reservation {
            r.reset();
        }
        self.counts.fill(0);
        self.m_records = 0;
    }

    /// Whether the canonical integer planner admits the records before `carried`.
    #[cfg(test)]
    pub(super) fn plans(&self, carried: &[CycleFacts], log_T: u8) -> bool {
        let Ok(census) = self.with_prefix(carried, |p| p.reserved().census()) else {
            return false;
        };
        self.plans_geometry(&census, log_T)
    }

    pub(super) fn plans_geometry(&self, census: &ChunkCensus, log_T: u8) -> bool {
        census.m.iter().chain(&census.bigint).all(|&n| n == 0)
            || matches!(integer_plan(census, log_T, self.xbigint), Ok(Some(_)))
    }
}

pub(super) fn ram_minimum(
    configuration: Configuration,
    extents: impl IntoIterator<Item = u64>,
    snapshots: impl IntoIterator<Item = u8>,
) -> Result<u8, ChunkingError> {
    let mut words = 0;
    for n in snapshots {
        if !SNAPSHOT_WORD_EXPONENTS.contains(&n) {
            return Err(ChunkingError::Dimension);
        }
        words = words.max(1_u64 << n);
    }
    configuration
        .ram_exponent(extents.into_iter().chain([words]))
        .ok_or(ChunkingError::Dimension)
}

pub(super) fn select_ram(
    chunk: usize,
    requested: Option<u8>,
    minimum: u8,
    terminal: bool,
) -> Result<u8, ChunkingError> {
    let requested = requested.unwrap_or(minimum);
    if requested < minimum {
        return Err(ChunkingError::RamSize {
            chunk,
            requested,
            minimum,
        });
    }
    if requested > CHUNK_LOG_RAM_MAX && (!terminal || chunk != 0) {
        return Err(ChunkingError::Dimension);
    }
    Ok(requested)
}

/// The canonical integer planner's BitZ plan for `census`'s records.
pub(super) fn integer_plan(
    census: &ChunkCensus,
    log_T: u8,
    xbigint: bool,
) -> Result<Option<BitzPlan>, PlanError> {
    if xbigint {
        plan_bigint_records(&census.m, &census.bigint, log_T)
    } else {
        plan_records(&census.m, log_T)
    }
}

#[derive(Clone)]
pub(super) struct JointBudget {
    #[cfg(test)]
    pub(super) refuse_first_at_m: Option<u64>,
    #[cfg(test)]
    pub(super) placement_checks: u64,
    // Saved scout origins share preparation with replays of this cut.
    cut: Arc<OnceLock<Mutex<JointCut>>>,
    pub(super) genesis: Arc<Statement>,
    row: RegistrationDescriptor,
    ram: JointRam,
    ram_cap: Option<u8>,
    family_rows: Option<u64>,
    stores: Arc<[bool]>,
    roles: &'static [Role],
    log_T: u8,
    /// A checked key remains valid until a record or the RAM exponent grows.
    checked: bool,
    exact_declared: Option<ExactDeclared>,
    declared_cache: Arc<Mutex<DeclaredCache>>,
}

impl JointBudget {
    pub(super) fn current_ram_exponent(&self) -> Option<u8> {
        self.ram.exponent()
    }

    pub(super) fn pin_first(&mut self, exponent: u8) {
        self.ram = JointRam::Pinned(Some(exponent));
        self.exact_declared = None;
    }

    fn new<S: BitsCommitmentScheme>(
        row: RegistrationDescriptor,
        preprocessing: &VerifierPreprocessing<S>,
        bytecode: &[BytecodeRow],
        statement: &Statement,
        log_T: TraceExponent,
        ram_exponent: Option<u8>,
    ) -> Self {
        let metadata = preprocessing.program().metadata();
        let configuration = metadata.profile.configuration();
        let (ram, stores) = if ram_exponent.is_some() {
            (JointRam::Pinned(ram_exponent), Vec::new())
        } else {
            // The genesis header checks the ISA's RAM floor and requires the
            // whole static image above the I/O region to fit.
            let minimum = ram_minimum(configuration, [], []).unwrap_or(u8::MAX);
            let mask = row.fields().sizes.ram_bits;
            let floor = candidates(mask, minimum).find(|&bits| {
                CheckedInputs::of_statement(
                    preprocessing,
                    statement,
                    log_T,
                    bits,
                    metadata.entry_pc,
                )
                .is_ok()
            });
            let ram = floor.map_or(JointRam::Pinned(None), |floor| {
                JointRam::Dynamic(Box::new(DynamicRam::new(floor, mask)))
            });
            (ram, store_rows(bytecode))
        };
        let roles: &[_] = if Continuation::check_admission(
            configuration,
            metadata.pad_index.is_some(),
            log_T.get(),
            ram.exponent().unwrap_or_default(),
        )
        .is_ok()
        {
            &[Role::First, Role::Single]
        } else {
            &[Role::Single]
        };
        Self {
            cut: Arc::default(),
            genesis: Arc::new(statement.clone()),
            row,
            ram,
            ram_cap: None,
            family_rows: None,
            stores: stores.into(),
            roles,
            log_T: log_T.get(),
            #[cfg(test)]
            refuse_first_at_m: None,
            #[cfg(test)]
            placement_checks: 0,
            checked: false,
            exact_declared: None,
            declared_cache: Arc::default(),
        }
    }

    pub(super) fn set_caps(&mut self, caps: ChunkCaps) {
        self.ram_cap = caps.log_K_ram;
        self.family_rows = caps.family_rows;
        self.exact_declared = None;
    }

    fn choices(&self, minimum: Option<u8>) -> impl Iterator<Item = u8> {
        let mask = match self.ram {
            JointRam::Pinned(x) => x.and_then(|x| 1u64.checked_shl(x.into())).unwrap_or(0),
            JointRam::Dynamic(_) => self.row.fields().sizes.ram_bits,
        };
        let cap = self.ram_cap;
        candidates(mask, minimum.unwrap_or(u8::MAX))
            .take_while(move |&x| cap.is_none_or(|c| x <= c))
    }

    fn admitted_ram<S: BitsCommitmentScheme>(
        &self,
        preprocessing: &VerifierPreprocessing<S>,
        census: &ChunkCensus,
        minimum: Option<u8>,
    ) -> Option<u8> {
        self.select_placement(preprocessing, census, minimum, self.roles)
    }

    pub(super) fn select_placement<S: BitsCommitmentScheme>(
        &self,
        preprocessing: &VerifierPreprocessing<S>,
        census: &ChunkCensus,
        minimum: Option<u8>,
        roles: &[Role],
    ) -> Option<u8> {
        #[cfg(test)]
        if !self.permits(census) {
            return None;
        }
        if census.needs_entries() {
            return self.select_declared(preprocessing, census, minimum, roles);
        }
        let exponents = census.exponents(&preprocessing.program().metadata().families);
        let header = census.header();
        self.choices(minimum).find(|&x| {
            self.native(preprocessing, Some(x), &exponents)
                .is_some_and(|native| {
                    roles
                        .iter()
                        .all(|&role| self.admits(preprocessing, &native, role, &header).is_some())
                })
        })
    }

    fn admits<S: BitsCommitmentScheme>(
        &self,
        preprocessing: &VerifierPreprocessing<S>,
        native: &FamilyDescriptor,
        role: Role,
        header: &BigintHeader,
    ) -> Option<JointAdmission> {
        let cut = self.cut.get_or_init(|| Mutex::new(JointCut::new(native)));
        let admitted = cut
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .check(&self.row, preprocessing, native, role, header)
            .ok()?;
        if let Some(cap) = self.family_rows {
            check_family_rows(admitted.families.placement().log_rows(), cap).ok()?;
        }
        Some(admitted)
    }

    #[cfg(test)]
    fn permits(&self, census: &ChunkCensus) -> bool {
        !self.roles.contains(&Role::First) || self.refuse_first_at_m != Some(census.m.iter().sum())
    }

    fn native<S: BitsCommitmentScheme>(
        &self,
        preprocessing: &VerifierPreprocessing<S>,
        ram: Option<u8>,
        exponents: &[u8],
    ) -> Option<FamilyDescriptor> {
        let layout = Self::base_layout(preprocessing, ram?)?;
        self.native_on(preprocessing, &layout, exponents)
    }

    fn base_layout<S: BitsCommitmentScheme>(
        preprocessing: &VerifierPreprocessing<S>,
        ram: u8,
    ) -> Option<Layout> {
        let metadata = preprocessing.program().metadata();
        Layout::new_with_configuration(
            metadata.geometry.log_K_bytecode(),
            usize::from(ram),
            metadata.lowest_address,
            metadata.profile.configuration(),
        )
        .ok()
    }

    fn native_on<S: BitsCommitmentScheme>(
        &self,
        preprocessing: &VerifierPreprocessing<S>,
        layout: &Layout,
        exponents: &[u8],
    ) -> Option<FamilyDescriptor> {
        let families = &preprocessing.program().metadata().families;
        FamilyDescriptor::new(layout, usize::from(self.log_T), families, exponents).ok()
    }

    fn successor(&mut self, carried: &[CycleFacts], pinned_ram: Option<u8>) {
        match &mut self.ram {
            JointRam::Pinned(ram) => *ram = pinned_ram,
            JointRam::Dynamic(ram) => {
                for fact in carried {
                    ram.store(fact, &self.stores, -1);
                }
                ram.initial = ram.image_exponent();
                ram.access = ram.initial;
            }
        }
        self.cut = Arc::default();
        self.roles = &[Role::Middle, Role::Last];
        self.checked = false;
        self.exact_declared = None;
    }
}

#[cfg(test)]
mod tests;
