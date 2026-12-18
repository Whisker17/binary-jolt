//! Caller caps on a chunk's trace length, BitZ domain, family rows, Keccak
//! calls and RAM exponent, and the proof-free cut pass. The caps only move cuts: a chunk's
//! proof depends on its facts, role and RAM exponent, never on which check
//! chose its end.
//!
//! Check BitZ and Keccak once per census. Family placement depends on the
//! candidate RAM exponent, so its row cap is checked at each candidate.

use std::num::NonZeroU32;
use std::sync::Arc;

use binary_jolt_arith::{
    family::segments::MAX_LOG_ROWS, keccak::KeccakNative, Configuration, CycleFacts, Layout,
    TraceExponent,
};
use binary_jolt_pcs::snapshot::Snapshot;
use binary_jolt_tracer::segment::Census;
use binary_jolt_verifier::{
    commitment::BitsCommitmentScheme,
    continuation::Role,
    error::BinaryJoltVerifierError,
    preprocessing::VerifierPreprocessing,
    statement::{CheckedInputs, Statement},
};

use super::{
    budget::{
        access_extent, candidates, integer_plan, nonzero_delta, ram_minimum, select_ram,
        store_rows, ChunkCensus, JointBudget, Projection, RecordBudget,
    },
    cut::PortRam,
    first_passing, fit,
    legality::chunk_role,
    ChunkBuilder, ChunkingError,
};
use crate::{commitment::BitsCommitmentProver, error::CapacityError};

/// Optional maxima for every chunk of an execution. `None` leaves a quantity
/// unbounded, and the default bounds nothing, which leaves every cut unchanged.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ChunkCaps {
    /// The largest trace exponent; see [`select_log_T`].
    pub log_T: Option<u8>,
    /// The largest `layout.log_N` of the canonical BitZ plan of a chunk's M
    /// and bigint records. A chunk without such records has no plan.
    pub log_bitz_bits: Option<u8>,
    /// The largest committed row count of the family geometry a chunk's proof
    /// uses, its sent plan or retained placement, `2^placement.log_rows()`
    /// with padding. No placement exceeds `2^MAX_LOG_ROWS` rows, so a cap at
    /// or above it never binds and the cutters skip it.
    pub family_rows: Option<u64>,
    /// The largest padded Keccak instance count, zero for a chunk without calls.
    /// The CPU planning price is 1,379 bytes per padded call, rounding up the
    /// measured peak requested heap including records in a depth-12 reduction.
    pub keccak_calls: Option<u64>,
    /// The largest chunk RAM exponent, counted in words. No cut lowers an
    /// access, so a chunk above it fails the execution.
    pub log_K_ram: Option<u8>,
}

impl ChunkCaps {
    /// Integration can tighten the ceiling for a particular unbound stream.
    pub(super) fn strict(mut self) -> Self {
        const MAX_PADDED_CALLS: u64 = 1 << 23;
        self.keccak_calls = Some(
            self.keccak_calls
                .map_or(MAX_PADDED_CALLS, |n| n.min(MAX_PADDED_CALLS)),
        );
        self
    }
}

/// The largest trace exponent in `supported` at or below the cap. Call it
/// before building the execution statement.
pub fn select_log_T(
    supported: impl IntoIterator<Item = u8>,
    caps: &ChunkCaps,
) -> Result<u8, CapacityError> {
    supported
        .into_iter()
        .filter(|&log_T| caps.log_T.is_none_or(|cap| log_T <= cap))
        .max()
        .ok_or(CapacityError::Resource("log_T"))
}

/// The row boundary and proof geometry of a planned chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlannedCut {
    /// The number of executed facts up to the end of this chunk.
    pub end: u64,
    pub role: Role,
    /// The RAM exponent the chunk's proof uses.
    pub log_K_ram: u8,
}

/// Where a cut falls: the chunk, its pinned RAM exponent and whether it ends
/// the execution.
pub(super) struct CutAt<'a> {
    pub joint: Option<&'a JointBudget>,
    pub chunk: usize,
    pub pinned: Option<u8>,
    pub terminal: bool,
}

/// A cutter's caps, the RAM extents that size the chunk being cut, as
/// [`super::ChunkAssembler`] sizes it from the replayed image, and its record
/// counts when the cutter has no registration budget.
#[derive(Clone)]
pub(super) struct Capped {
    genesis: Option<Arc<Statement>>,
    caps: ChunkCaps,
    log_T: u8,
    public_words: u64,
    /// Nonzero RAM words after the accepted facts, by bit width of the word
    /// index.
    nonzero: [i64; u64::BITS as usize + 1],
    occupied: u128,
    /// Whether each bytecode row stores, so its fact changes `nonzero`.
    stores: Arc<[bool]>,
    /// The chunk's incoming image extent and snapshot exponent.
    initial: u64,
    snapshot: Option<u8>,
    /// One past the highest RAM word the chunk's accepted facts access.
    access: u64,
    port_access: u64,
    pub(super) tally: Option<RecordBudget>,
}

/// A cap that the candidate chunk exceeds, named for the capacity error.
type Exceeded = Option<&'static str>;

pub(super) fn check_family_rows(bits: usize, cap: u64) -> Result<(), ChunkingError> {
    if bits >= u64::BITS as usize || (1_u64 << bits) > cap {
        return Err(CapacityError::Resource("family_rows").into());
    }
    Ok(())
}

impl Capped {
    /// Whether a record cap can close a chunk early. No cut lowers
    /// a RAM exponent, so the RAM cap is checked only when a chunk is emitted.
    pub(super) fn binds(&self) -> bool {
        self.caps.log_bitz_bits.is_some()
            || self.caps.family_rows.is_some()
            || self.caps.keccak_calls.is_some()
    }

    pub(super) fn caps(&self) -> ChunkCaps {
        self.caps
    }

    pub(super) fn snapshot(&self) -> Option<u8> {
        self.snapshot
    }

    pub(super) fn access(&self) -> u64 {
        self.access
    }

    pub(super) fn nonzero(&self) -> &[i64; 65] {
        &self.nonzero
    }

    pub(super) fn seed_advice(&mut self, word: u64) -> Result<(), ChunkingError> {
        let end = word.checked_add(1).ok_or(ChunkingError::Dimension)?;
        let count = &mut self.nonzero[word.bit_width() as usize];
        *count = count.checked_add(1).ok_or(ChunkingError::Dimension)?;
        self.occupied |= 1_u128 << word.bit_width();
        self.initial = self.initial.max(end);
        Ok(())
    }

    pub(super) fn seed_advice_histogram(
        &mut self,
        counts: &[i64; 65],
        max_end: u64,
    ) -> Result<(), ChunkingError> {
        for (width, &delta) in counts.iter().enumerate() {
            if delta != 0 {
                let slot = &mut self.nonzero[width];
                *slot = slot.checked_add(delta).ok_or(ChunkingError::Dimension)?;
                self.occupied |= 1_u128 << width;
            }
        }
        self.initial = self.initial.max(max_end);
        Ok(())
    }

    pub(super) fn valid_segment(
        &self,
        census: &Census,
        minimum: &[i64; 65],
        mut touched: u128,
    ) -> bool {
        while touched != 0 {
            let i = touched.trailing_zeros() as usize;
            touched &= touched - 1;
            if i >= self.nonzero.len()
                || minimum[i] > census.nonzero_delta[i].min(0)
                || self.nonzero[i]
                    .checked_add(minimum[i])
                    .is_none_or(|n| n < 0)
                || self.nonzero[i]
                    .checked_add(census.nonzero_delta[i])
                    .is_none()
            {
                return false;
            }
        }
        true
    }

    pub(super) fn accept_probed(&mut self, census: &Census, mut touched: u128) {
        self.access = self.access.max(census.highest_word + 1);
        while touched != 0 {
            let i = touched.trailing_zeros() as usize;
            touched &= touched - 1;
            self.update_width(i, census.nonzero_delta[i]);
        }
    }

    fn keccak_only(&self) -> bool {
        self.caps.log_bitz_bits.is_none() && self.caps.family_rows.is_none()
    }

    /// The second partition can raise the native exponent one height earlier.
    pub(super) fn requires_probe(
        &self,
        budget: &RecordBudget,
        domain: Option<usize>,
        count: u64,
        access_changed: bool,
    ) -> bool {
        if !self.keccak_only() {
            return domain.is_some() || access_changed;
        }
        if self.caps.keccak_calls.is_none() || !domain.is_some_and(|d| budget.is_keccak(d)) {
            return false;
        }
        let Ok(after) = u32::try_from(count) else {
            return true;
        };
        let Some(before) = after.checked_sub(1) else {
            return true;
        };
        let height =
            |n| KeccakNative::new([NonZeroU32::new(n), NonZeroU32::new(1)]).map(KeccakNative::n);
        before == 0 || (before.is_power_of_two() && height(before) != height(after))
    }

    pub(super) fn minimum(
        &self,
        configuration: Configuration,
        access: u64,
    ) -> Result<u8, ChunkingError> {
        ram_minimum(
            configuration,
            [self.public_words, self.initial, access],
            self.snapshot,
        )
    }

    pub(super) fn records<'r>(
        &'r self,
        budget: Option<&'r RecordBudget>,
    ) -> Option<&'r RecordBudget> {
        budget.or(self.tally.as_ref())
    }

    pub(super) fn record_excess(
        &self,
        configuration: Configuration,
        census: &ChunkCensus,
    ) -> Exceeded {
        if let Some(cap) = self.caps.log_bitz_bits {
            let plan = integer_plan(census, self.log_T, configuration.xbigint());
            if plan.is_ok_and(|plan| plan.is_some_and(|plan| plan.layout.log_N > cap)) {
                return Some("log bitz_bits");
            }
        }
        self.keccak_excess(census.calls.keccak)
    }

    fn keccak_excess(&self, counts: [usize; 2]) -> Exceeded {
        let cap = self.caps.keccak_calls?;
        let [Ok(short), Ok(sponge)] = counts.map(u32::try_from) else {
            return Some("keccak_calls");
        };
        let native = KeccakNative::new([short, sponge].map(NonZeroU32::new))?;
        ((1_u64 << native.n()) > cap).then_some("keccak_calls")
    }

    fn check_layout<S: BitsCommitmentScheme>(
        &self,
        preprocessing: &VerifierPreprocessing<S>,
        census: &ChunkCensus,
        log_K_ram: u8,
    ) -> Result<(), ChunkingError> {
        self.check_ram(log_K_ram)?;
        if let Some(cap) = self.caps.family_rows {
            let metadata = preprocessing.program().metadata();
            if let Some(genesis) = self.genesis.as_deref().filter(|_| census.needs_entries()) {
                let checked = CheckedInputs::of_record_header(
                    preprocessing,
                    genesis,
                    TraceExponent::try_from(u64::from(self.log_T))
                        .map_err(|_| ChunkingError::Dimension)?,
                    log_K_ram,
                    census
                        .geometry_records()
                        .map_err(|_| ChunkingError::Dimension)?,
                    metadata.entry_pc,
                    preprocessing
                        .admission()
                        .selected_row()
                        .requires_advice_envelope(),
                )?;
                return check_family_rows(checked.families().placement().log_rows(), cap);
            }
            let layout = Layout::new_with_configuration(
                metadata.geometry.log_K_bytecode(),
                usize::from(log_K_ram),
                metadata.lowest_address,
                metadata.profile.configuration(),
            )
            .map_err(|_| ChunkingError::Dimension)?;
            let bits = fit::family_log_rows(preprocessing, &layout, self.log_T, census)
                .ok_or(ChunkingError::Dimension)?;
            check_family_rows(bits, cap)?;
        }
        Ok(())
    }

    fn check_ram(&self, log_K_ram: u8) -> Result<(), ChunkingError> {
        if self.caps.log_K_ram.is_some_and(|cap| log_K_ram > cap) {
            return Err(CapacityError::Resource("log_K_ram").into());
        }
        Ok(())
    }

    /// Whether `fact` may join the candidate chunk, checked before the record
    /// budget counts it. Only a fact that starts a record or moves the RAM
    /// extent's power of two can change the verdict.
    pub(super) fn admits<S: BitsCommitmentScheme>(
        &self,
        preprocessing: &VerifierPreprocessing<S>,
        budget: Option<&RecordBudget>,
        fact: &CycleFacts,
        highest: u64,
        ports: PortRam<'_>,
        pinned: Option<u8>,
    ) -> Result<bool, ChunkingError> {
        if !self.binds() {
            return Ok(true);
        }
        let records = self.records(budget).ok_or(ChunkingError::Dimension)?;
        let domain = records.domain(fact, ports);
        let count = domain.map_or(Ok(0), |d| records.next_count(d))?;
        let access = self
            .access
            .max(highest.checked_add(1).ok_or(ChunkingError::Dimension)?)
            .max(ports.extent());
        let grows = access.checked_next_power_of_two() != self.access.checked_next_power_of_two();
        if !self.requires_probe(records, domain, count, grows) {
            return Ok(true);
        }
        self.fits(preprocessing, &records.project_fact(domain), access, pinned)
    }

    /// Whether the restarted chunk, the carried suffix and `fact`, fits. The
    /// record budget has counted both; the tally holds the suffix.
    pub(super) fn restarts<S: BitsCommitmentScheme>(
        &self,
        preprocessing: &VerifierPreprocessing<S>,
        budget: Option<&RecordBudget>,
        fact: &CycleFacts,
        highest: u64,
        ports: PortRam<'_>,
        pinned: Option<u8>,
    ) -> Result<bool, ChunkingError> {
        if !self.binds() {
            return Ok(true);
        }
        let access = self
            .access
            .max(highest.saturating_add(1))
            .max(ports.extent());
        let census = match (budget, &self.tally) {
            (Some(budget), _) => budget.totals(),
            (None, Some(tally)) => tally.project_fact(tally.domain(fact, ports)),
            (None, None) => return Err(ChunkingError::Dimension),
        };
        self.fits(preprocessing, &census, access, pinned)
    }

    pub(super) fn admits_segment<S: BitsCommitmentScheme>(
        &self,
        preprocessing: &VerifierPreprocessing<S>,
        budget: Option<&RecordBudget>,
        census: &Census,
        added: &[u64],
        pinned: Option<u8>,
    ) -> Result<bool, ChunkingError> {
        if !self.binds() {
            return Ok(true);
        }
        let access = self.access.max(census.highest_word.saturating_add(1));
        let counts = self
            .records(budget)
            .ok_or(ChunkingError::Dimension)?
            .project_segment(added)?;
        self.fits(preprocessing, &counts, access, pinned)
    }

    fn fits<S: BitsCommitmentScheme>(
        &self,
        preprocessing: &VerifierPreprocessing<S>,
        counts: &Projection<'_>,
        access: u64,
        pinned: Option<u8>,
    ) -> Result<bool, ChunkingError> {
        if self.keccak_only() {
            if pinned.is_none() && access.checked_next_power_of_two().is_none() {
                return Err(ChunkingError::Dimension);
            }
            return Ok(self.keccak_excess(counts.reserved().keccak()?).is_none());
        }
        let configuration = preprocessing.program().metadata().profile.configuration();
        let census = counts.reserved().census()?;
        if self.record_excess(configuration, &census).is_some() {
            return Ok(false);
        }
        let fits = |x| self.check_layout(preprocessing, &census, x).is_ok();
        if let Some(x) = pinned {
            return Ok(fits(x));
        }
        let minimum = self.minimum(configuration, access)?;
        if self.caps.family_rows.is_some() {
            if let Some(row) = preprocessing
                .registration()
                .map_err(BinaryJoltVerifierError::from)?
            {
                return Ok(candidates(row.fields().sizes.ram_bits, minimum)
                    .take_while(|&x| self.caps.log_K_ram.is_none_or(|cap| x <= cap))
                    .any(fits));
            }
        }
        Ok(fits(minimum))
    }

    pub(super) fn accept(&mut self, fact: &CycleFacts, highest: u64, ports: PortRam<'_>) {
        self.access = self
            .access
            .max(highest.saturating_add(1))
            .max(ports.extent());
        self.port_access = self.port_access.max(ports.extent());
        if ports.straddle().is_none() {
            self.count(fact.ram_word_index, nonzero_delta(fact, &self.stores));
        }
        for (word, delta) in ports.deltas() {
            self.count(word, delta);
        }
        if let Some(tally) = &mut self.tally {
            // An unlimited tally admits every record.
            let _: bool = tally.accept_with_port(fact, ports);
        }
    }

    pub(super) fn undo(&mut self, fact: &CycleFacts, ports: PortRam<'_>) {
        if ports.straddle().is_none() {
            self.count(fact.ram_word_index, -nonzero_delta(fact, &self.stores));
        }
        for (word, delta) in ports.deltas() {
            self.count(word, -delta);
        }
    }

    pub(super) fn outgoing(&self) -> u8 {
        (self.occupied.bit_width().saturating_sub(1) as u8).max(5)
    }

    pub(super) fn advance(&mut self, snapshot: u8) {
        self.initial = 1_u64 << snapshot;
        self.snapshot = Some(snapshot);
        self.access = 0;
        self.port_access = 0;
    }

    fn count(&mut self, word: u64, delta: i64) {
        self.update_width(word.bit_width() as usize, delta);
    }

    fn update_width(&mut self, width: usize, delta: i64) {
        if delta != 0 {
            let count = &mut self.nonzero[width];
            *count = count.saturating_add(delta);
            if *count > 0 {
                self.occupied |= 1_u128 << width;
            } else {
                self.occupied &= !(1_u128 << width);
            }
        }
    }

    pub(super) fn accept_segment(&mut self, census: &Census, added: &[u64]) {
        self.access = self.access.max(census.highest_word.saturating_add(1));
        for (width, delta) in census.nonzero_delta.into_iter().enumerate() {
            self.update_width(width, delta);
        }
        if let Some(tally) = &mut self.tally {
            let _ = tally.accept_segment(census, added, None);
        }
    }

    /// Checks the emitted chunk, with `census` its records when the cutter
    /// has a registration budget, and returns its RAM exponent, chosen as
    /// [`super::ChunkAssembler`] chooses it. Then starts the carried suffix's
    /// chunk. The successor starts with the emitted image, before carried stores.
    pub(super) fn cut<S: BitsCommitmentScheme>(
        &mut self,
        preprocessing: &VerifierPreprocessing<S>,
        access: u64,
        census: Option<&ChunkCensus>,
        carried: &[CycleFacts],
        at: CutAt<'_>,
    ) -> Result<u8, ChunkingError> {
        let configuration = preprocessing.program().metadata().profile.configuration();
        let minimum = self.minimum(configuration, access.max(self.port_access))?;
        let choose = |census: &ChunkCensus| {
            if let Some(cap) = self.record_excess(configuration, census) {
                return Err(CapacityError::Resource(cap).into());
            }
            if let Some(joint) = at.joint {
                // A carried suffix can change the census and the access floor.
                let floor = select_ram(at.chunk, at.pinned, minimum, at.terminal)?;
                self.check_ram(floor)?;
                let role = chunk_role(at.chunk, at.terminal);
                let x = joint
                    .select_placement(preprocessing, census, Some(floor), &[role])
                    .ok_or(CapacityError::Geometry { chunk: at.chunk })?;
                return select_ram(at.chunk, Some(x), minimum, at.terminal);
            }
            let check = |x| {
                let x = select_ram(at.chunk, Some(x), minimum, at.terminal)?;
                self.check_layout(preprocessing, census, x)?;
                Ok(x)
            };
            match at.pinned {
                Some(pin) => check(pin),
                None => first_passing(
                    preprocessing
                        .registration()
                        .map_err(BinaryJoltVerifierError::from)?,
                    minimum,
                    check,
                ),
            }
        };
        let log_K_ram = match (census, &self.tally) {
            (Some(census), _) => choose(census)?,
            (None, Some(tally)) => tally.with_prefix(carried, |prefix| {
                if self.keccak_only() {
                    let mut census = ChunkCensus::default();
                    census.calls.keccak = prefix.keccak()?;
                    choose(&census)
                } else {
                    choose(&prefix.census()?)
                }
            })?,
            (None, None) => choose(&ChunkCensus::default())?,
        };
        if !at.terminal {
            let mut before;
            let emitted = if carried.is_empty() {
                &self.nonzero
            } else {
                // Port events always end at an aligned boundary, outside this suffix.
                before = self.nonzero;
                for fact in carried {
                    let slot = &mut before[fact.ram_word_index.bit_width() as usize];
                    *slot = slot
                        .checked_sub(nonzero_delta(fact, &self.stores))
                        .ok_or(ChunkingError::Dimension)?;
                }
                &before
            };
            let width = emitted.iter().rposition(|&count| count > 0);
            self.initial = match width {
                None => 0,
                Some(width) => 1_u64
                    .checked_shl(u32::try_from(width).map_err(|_| ChunkingError::Dimension)?)
                    .ok_or(ChunkingError::Dimension)?,
            };
            let extent = usize::try_from(self.initial).map_err(|_| ChunkingError::Dimension)?;
            self.snapshot = Some(Snapshot::word_exponent_for_extent(extent)?);
            self.access = access_extent(carried);
            self.port_access = 0;
            if let Some(tally) = &mut self.tally {
                tally.reset();
                for fact in carried {
                    let _: bool = tally.accept(fact);
                }
            }
        }
        Ok(log_K_ram)
    }
}

impl<S: BitsCommitmentProver> ChunkBuilder<'_, S> {
    /// Configures cut limits before trace admission and replay.
    /// Fails before cutting when the trace length or an empty first chunk, at
    /// its pinned RAM exponent or the public RAM floor, already exceeds a cap.
    /// Set caps before scanning the execution for admission.
    pub fn with_caps(mut self, caps: ChunkCaps) -> Result<Self, ChunkingError> {
        if !self.cut.is_fresh() || self.cut.has_run_profile() {
            return Err(ChunkingError::UnsupportedExecution);
        }
        let capped = self.capped(caps)?;
        if let Some(joint) = &mut self.cut.joint {
            joint.set_caps(capped.caps());
        }
        self.cut.caps = (caps != ChunkCaps::default()).then(|| Box::new(capped));
        Ok(self)
    }

    pub(super) fn capped(&self, mut caps: ChunkCaps) -> Result<Capped, ChunkingError> {
        caps.family_rows = caps.family_rows.filter(|&rows| rows < 1 << MAX_LOG_ROWS);
        let assembly = &self.assembly;
        let preprocessing = assembly.preprocessing.verifier();
        let log_T = assembly.log_T.get();
        if caps.log_T.is_some_and(|cap| log_T > cap) {
            return Err(CapacityError::Resource("log_T").into());
        }
        let bytecode = assembly.preprocessing.bytecode().rows();
        let configuration = assembly.configuration();
        let binds = caps.log_bitz_bits.is_some()
            || caps.family_rows.is_some()
            || caps.keccak_calls.is_some();
        let tally = (binds && self.cut.budget.is_none())
            .then(|| RecordBudget::unlimited(bytecode, configuration.xbigint()))
            .transpose()
            .map_err(BinaryJoltVerifierError::from)?;
        let initial_ram = &assembly.initial_ram;
        let genesis = if caps.family_rows.is_some() && self.cut.budget.is_some() {
            Some(self.cut.joint.as_ref().map_or_else(
                || Arc::new(assembly.statement.clone()),
                |joint| Arc::clone(&joint.genesis),
            ))
        } else {
            None
        };
        let mut capped = Capped {
            genesis,
            caps,
            log_T,
            public_words: assembly.public_words,
            occupied: 0,
            nonzero: [0; u64::BITS as usize + 1],
            stores: store_rows(bytecode).into(),
            initial: initial_ram
                .last()
                .map_or(0, |&(word, _)| word.saturating_add(1)),
            snapshot: None,
            access: 0,
            port_access: 0,
            tally,
        };
        for &(word, value) in initial_ram {
            capped.count(word, i64::from(value != 0));
        }
        let empty = ChunkCensus::default();
        if let Some(cap) = capped.record_excess(configuration, &empty) {
            return Err(CapacityError::Resource(cap).into());
        }
        let check = |x| capped.check_layout(preprocessing, &empty, x);
        match assembly.ram.pin(0) {
            Some(pinned) => check(pinned)?,
            None => first_passing(
                assembly.registration.as_ref(),
                capped.minimum(configuration, 0)?,
                check,
            )?,
        }
        Ok(capped)
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod probes {
    use super::*;
    use crate::witness_fixtures::support::counting_loop;
    use binary_jolt_arith::{Addon, BytecodeRow, KeccakCall, MemoryCall, Variant};
    use binary_jolt_tracer::segment::{watch_allocations, CountingAllocator};
    use binary_jolt_verifier::{admission::descriptor::rows, hash_suite::HashSuite};
    use std::{error::Error, hint::black_box};

    #[global_allocator]
    static ALLOCATOR: CountingAllocator = CountingAllocator;

    // keep: (c) Probes read borrowed partition counts even on overflow and restart.
    #[test]
    fn keccak_cap_probes_are_allocation_free() -> Result<(), Box<dyn Error>> {
        let (_, prover, _) = counting_loop();
        let verifier = prover.verifier();
        let row = rows::scoped_eth_block_for(
            Configuration::ALL_ON.with(Addon::Xbigint),
            HashSuite::Sha3_256,
        )?;
        let code = [KeccakCall::KeccakF, KeccakCall::Sha3_256_64].map(|call| BytecodeRow {
            variant: Some(Variant::ADVICE),
            call: Some(MemoryCall::Keccak(call)),
            ..Default::default()
        });
        let fact = CycleFacts::default();
        let ports = PortRam::default();
        let segment = Census {
            rows: 1,
            ..Default::default()
        };
        assert_eq!(ChunkCaps::default().strict().keccak_calls, Some(1 << 23));
        for registered in [true, false] {
            let records = if registered {
                RecordBudget::new(&code, &row, 26)?
            } else {
                RecordBudget::unlimited(&code, true)?
            };
            let domains = records.scout_record_domains(&code)?;
            let sponge = usize::from(domains.starts()[0].1.ok_or(ChunkingError::Dimension)?);
            let mut budget = Some(records);
            let mut caps = Capped {
                genesis: None,
                caps: ChunkCaps {
                    keccak_calls: Some(512),
                    ..Default::default()
                }
                .strict(),
                log_T: 26,
                public_words: 0,
                occupied: 0,
                nonzero: [0; 65],
                stores: Arc::from([]),
                initial: 0,
                snapshot: None,
                access: 0,
                port_access: 0,
                tally: if registered { None } else { budget.take() },
            };
            let source = caps
                .records(budget.as_ref())
                .ok_or(ChunkingError::Dimension)?;
            let other = usize::from(domains.straddles()[0]);
            assert!(!caps.requires_probe(source, None, 0, true));
            assert!(!caps.requires_probe(source, Some(other), 1, true));
            for count in [1, 2, 3, 256, 257, 511, 512, 513, 514] {
                assert_eq!(
                    caps.requires_probe(source, Some(sponge), count, true),
                    matches!(count, 1 | 257 | 513)
                );
            }
            let mut added = vec![0; domains.count()];
            assert!(watch_allocations(|| black_box(added.clone())).1 > 0);
            for calls in [0, 511, 512] {
                let records = match &mut budget {
                    Some(records) => records,
                    None => caps.tally.as_mut().ok_or(ChunkingError::Dimension)?,
                };
                records.reset();
                added[sponge] = calls;
                assert!(records.accept_segment(&segment, &added, None));
                added[sponge] = 1;
                let accepted = calls < 512;
                let (result, allocations) = watch_allocations(|| -> Result<(), ChunkingError> {
                    assert_eq!(
                        caps.admits_segment(verifier, budget.as_ref(), &segment, &added, None)?,
                        accepted
                    );
                    assert_eq!(
                        caps.admits(verifier, budget.as_ref(), &fact, 0, ports, None)?,
                        accepted
                    );
                    assert!(caps
                        .admits_segment(verifier, budget.as_ref(), &segment, &[], None)
                        .is_err());
                    if calls != 0 {
                        added[sponge] = u64::MAX;
                        assert!(caps
                            .admits_segment(verifier, budget.as_ref(), &segment, &added, None)
                            .is_err());
                    }
                    if let Some(records) = &mut budget {
                        assert!(records.accept(&fact));
                    }
                    assert_eq!(
                        caps.restarts(verifier, budget.as_ref(), &fact, 0, ports, None)?,
                        accepted
                    );
                    if !registered {
                        caps.accept(&fact, 0, ports);
                    }
                    let census = budget
                        .as_ref()
                        .map(|b| b.checked_chunk_counts(&[]))
                        .transpose()?;
                    let at = CutAt {
                        joint: None,
                        chunk: 0,
                        pinned: Some(25),
                        terminal: true,
                    };
                    assert_eq!(
                        caps.cut(verifier, 0, census.as_ref(), &[], at).is_ok(),
                        accepted
                    );
                    let records = match &mut budget {
                        Some(records) => records,
                        None => caps.tally.as_mut().ok_or(ChunkingError::Dimension)?,
                    };
                    assert_eq!(
                        records.checked_chunk_counts(&[fact])?.calls.keccak,
                        [0, calls as usize]
                    );
                    records.restart_empty(None, None);
                    assert!(records.checked_chunk_counts(&[fact]).is_err());
                    Ok(())
                });
                result?;
                assert_eq!(allocations, 0);
            }
        }
        Ok(())
    }
}
