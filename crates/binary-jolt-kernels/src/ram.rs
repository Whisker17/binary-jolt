//! RAM reads for the experiment in RV64I hash-based Jolt over binary fields.
//! Proves `sum_(k,j) eq(r_cycle,j) [addr_j=k] RamVal(k,j)`, binding
//! address bits before cycle bits. Every cycle reads, including index zero
//! without an access; stores read the state before applying their increment.
//! `RamVal(k,j) = lift(initial[k]) + sum_(i<j, addr_i=k, store_i) U[i]`,
//! with a missing initial pair representing zero. Port writes enter that same
//! history, and port reads supply their own separately weighted access factors.

mod checkpoints;
mod cycles;
mod engine;
mod entries;
mod initial;
pub(crate) mod ports;
mod protection;

pub use engine::{RamEngine, RamReply, RamRound};
pub use ports::{RamPortProtection, RamPortValues, RamPortWriteColumn, RamReadPorts};

use crate::error::BinaryJoltKernelError;
use crate::memory::cycles::{zeroed, Columns};
use crate::memory::ports::{RamPortError, RamPortProjection};
use crate::memory::{AddressWeights, MemoryTrace, ReadCycles};
use crate::par::ParError;
use crate::registers::{bind_pair, cycle_message, scan_message};
use crate::round::eq::{eq_round, eq_table};
use crate::round::RoundError;
use binary_jolt_arith::BitLinearMap;
use checkpoints::Phase;
use cycles::{CycleState, CycleTables};
use engine::{port_address_message, port_cycle_message};
use entries::{CycleEq, Entries};
use initial::Initial;
use jolt_field::{Accumulator, F128Accumulator, F128};
use jolt_kernel_algorithms::mem::drop_in_background_thread;
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{ProveRounds, SumcheckError};
use ports::AddressPorts;
use protection::Protection;
use rayon::prelude::*;
use std::cmp::Ordering;
use std::ops::Range;
use std::sync::Arc;
use thiserror::Error;

const ZERO: F128 = F128::from_raw(0);
const RANGES: usize = 64;

#[inline]
fn accumulate(sum: &mut F128Accumulator, a: F128, b: F128) {
    sum.fmadd(a, b);
}

/// Partition widths and target entries per block; neither changes a message.
/// Defaults to 10 bits and 4,096 entries. Construction accepts `1..=12` bits
/// and any positive block size. Single-group 12- and 13-bit phases may raise
/// the effective block size floor (`32,768` and `65,536`) for checkpoint
/// locality.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RamOptions {
    pub phase_bits: usize,
    pub block_entries: usize,
}
impl Default for RamOptions {
    fn default() -> Self {
        Self {
            phase_bits: 10,
            block_entries: 4096,
        }
    }
}

/// Rejected RAM geometry, initial-list order, options or output access.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum RamError {
    #[error("the shared cycle cell is at another point or the cycle rounds began")]
    SharedCycles,
    #[error("RAM address dimension {bits} is outside 1..={supported}")]
    AddressBits { bits: usize, supported: usize },
    #[error("phase width {bits} is outside 1..=12")]
    PhaseBits { bits: usize },
    #[error("block size {entries} must be positive")]
    BlockEntries { entries: usize },
    #[error("initial index {index} is outside {bound} words")]
    InitialIndex { index: u64, bound: u64 },
    #[error("initial index {index} does not follow {previous}")]
    InitialOrder { previous: u64, index: u64 },
    #[error("increment length {actual}, expected {expected}")]
    IncLength { expected: usize, actual: usize },
    #[error("cycle point length {actual}, expected {expected}")]
    PointLength { expected: usize, actual: usize },
    #[error("bit point length {actual}, expected {expected}")]
    BitPointLength { expected: usize, actual: usize },
    #[error("entry count {entries} exceeds the u32 rank capacity")]
    EntryCount { entries: usize },
    #[error(transparent)]
    Ports(#[from] RamPortError),
    #[error("port origin at cycle {cycle} has a nonzero raw native store")]
    PortNativeStore { cycle: usize },
    #[error("protected interval {start}..{end} is invalid within {bound} RAM words")]
    ProtectionRange { start: u64, end: u64, bound: u64 },
    #[error("protected RAM domain has {actual} address bits, expected {expected}")]
    ProtectionDomain { expected: usize, actual: usize },
    #[error("protected port writes require an address separation point")]
    MissingPortProtectionPoint,
    #[error("address separation requires a protected port writer")]
    UnexpectedPortProtectionPoint,
    #[error("port address separation point length {actual}, expected {expected}")]
    PortProtectionPointLength { expected: usize, actual: usize },
    #[error(transparent)]
    Round(#[from] RoundError),
    #[error(transparent)]
    Geometry(#[from] ParError),
    #[error("RAM outputs require successful completion")]
    NotFinished,
}

struct Construction<'a> {
    memory: Arc<MemoryTrace>,
    inc: Arc<Vec<F128>>,
    initial: &'a [(u64, u64)],
    lift: Arc<BitLinearMap<F128>>,
    r_cycle: &'a [F128],
    options: RamOptions,
    protection: Option<(&'a [Range<u64>], F128)>,
    ports: Option<PortInput<'a>>,
    cycles: Option<ReadCycles>,
}

struct PortInput<'a> {
    projection: RamPortProjection,
    q: Option<&'a [F128]>,
}

// At 2^26 cycles the next two columns span 2 GiB. Queued drops can
// keep both the scatter inputs and the final phase resident through their fill.
fn retire_address_data<T: Send + 'static>(log_t: usize, data: T) {
    if log_t >= 26 {
        drop(data);
    } else {
        drop_in_background_thread(data);
    }
}

struct AddressState {
    memory: Arc<MemoryTrace>,
    inc: Arc<Vec<F128>>,
    entries: Entries,
    initial: Initial,
    phase: Phase,
    challenges: Vec<F128>,
    protection: Option<Protection>,
    ports: Option<AddressPorts>,
}

struct Completed {
    values: [F128; 2],
    address_column: Vec<F128>,
    ports: Vec<RamPortValues>,
    port_writes: Vec<RamPortWriteColumn>,
}
enum State {
    Address(Box<AddressState>),
    Cycle(Box<CycleState>),
    Finished(Completed),
    Failed,
}

#[cfg(feature = "test-utils")]
struct Statistics {
    phases: [[usize; 4]; 32],
    len: usize,
}
#[cfg(feature = "test-utils")]
impl Statistics {
    fn new(first: [usize; 4]) -> Self {
        let mut phases = [[0; 4]; 32];
        phases[0] = first;
        Self { phases, len: 1 }
    }
    fn push(&mut self, phase: [usize; 4]) {
        self.phases[self.len] = phase;
        self.len += 1;
    }
    fn as_slice(&self) -> &[[usize; 4]] {
        &self.phases[..self.len]
    }
}

/// Address-first RAM read sum-check, without a table of `K * T` entries.
/// `final_values` returns native `Ra` and the pre-cycle RAM value, or `Z` with
/// protection enabled. Callers drive all rounds in order and finish before
/// taking the endpoints or the unbound address column for value evaluation.
pub struct RamCore {
    state: State,
    options: RamOptions,
    address_bits: usize,
    log_t: usize,
    next_round: usize,
    /// The cycle cell, until the first cycle round opens this member's slot in it.
    cycles: Option<ReadCycles>,
    #[cfg(feature = "test-utils")]
    statistics: Statistics,
}
impl RamCore {
    /// Initial pairs must be strictly increasing and below `2^address_bits`.
    /// Checks options, list order and input lengths. It does not check that
    /// `inc`, `lift`, the groups and `initial` describe the same statement,
    /// or that `inc` is the lift of the protocol's increment word.
    pub fn new(
        memory: Arc<MemoryTrace>,
        inc: Arc<Vec<F128>>,
        initial: &[(u64, u64)],
        lift: Arc<BitLinearMap<F128>>,
        r_cycle: &[F128],
        options: RamOptions,
    ) -> Result<Self, RamError> {
        Self::new_native(memory, inc, initial, lift, r_cycle, options, None, None)
    }
    /// [`Self::new`] with the protected-change term when `protection` is given,
    /// running its cycle rounds in `cycles` when given, a cell that members at
    /// the same cycle point and on the same challenges may share.
    #[expect(
        clippy::too_many_arguments,
        reason = "the native read's inputs plus its protection and cycle cell"
    )]
    pub fn new_native(
        memory: Arc<MemoryTrace>,
        inc: Arc<Vec<F128>>,
        initial: &[(u64, u64)],
        lift: Arc<BitLinearMap<F128>>,
        r_cycle: &[F128],
        options: RamOptions,
        protection: Option<(&[Range<u64>], F128)>,
        cycles: Option<ReadCycles>,
    ) -> Result<Self, RamError> {
        Self::construct(Construction {
            memory,
            inc,
            initial,
            lift,
            r_cycle,
            options,
            protection,
            ports: None,
            cycles,
        })
    }
    /// Prepares the scoped CPU read relation. One bit point lifts the initial
    /// words, raw native increments and port deltas. A port origin with a
    /// nonzero raw native store is refused even when the lift vanishes.
    ///
    /// The caller supplies initial RAM and memory groups, raw increments and
    /// occurrences from the same replay. Replay establishes their common origin
    /// and checks any supplied pre-state words.
    pub fn new_with_ports(
        memory: Arc<MemoryTrace>,
        native_inc: &[u64],
        initial: &[(u64, u64)],
        r_bit: &[F128],
        r_cycle: &[F128],
        options: RamOptions,
        ports: RamReadPorts<'_>,
    ) -> Result<Self, RamError> {
        Self::new_with_lifted_ports(
            memory, native_inc, None, initial, r_bit, r_cycle, options, ports, None,
        )
    }
    /// [`Self::new_with_ports`] with `inc`, when present, already lifted from
    /// `native_inc` at `r_bit`, as the session's shared Inc table is, and with
    /// the cycle cell `cycles` as in [`Self::new_native`].
    #[expect(
        clippy::too_many_arguments,
        reason = "the scoped read's inputs plus its lifted Inc and cycle cell"
    )]
    pub fn new_with_lifted_ports(
        memory: Arc<MemoryTrace>,
        native_inc: &[u64],
        inc: Option<Arc<Vec<F128>>>,
        initial: &[(u64, u64)],
        r_bit: &[F128],
        r_cycle: &[F128],
        options: RamOptions,
        ports: RamReadPorts<'_>,
        cycles: Option<ReadCycles>,
    ) -> Result<Self, RamError> {
        // Rejects bad geometry before the trace-sized lift.
        let log_t = Self::check_geometry(&memory, native_inc.len(), r_cycle, options)?;
        let lift = Self::bit_lift(r_bit)?;
        let inc = match inc {
            Some(inc) if inc.len() != native_inc.len() => {
                return Err(RamError::IncLength {
                    expected: native_inc.len(),
                    actual: inc.len(),
                })
            }
            Some(inc) => inc,
            None => Arc::new(
                native_inc
                    .par_iter()
                    .map(|&word| lift.evaluate(word))
                    .collect(),
            ),
        };
        let protection = ports.protection.map(RamPortProtection::parameters);
        let (projection, q) = tracing::info_span!("rv64i.memory.read.ram.projection")
            .in_scope(|| ports.project_native_checked(&memory, native_inc, &lift))?;
        Self::construct_checked(
            Construction {
                memory,
                inc,
                initial,
                lift,
                r_cycle,
                options,
                protection,
                ports: (!projection.entries().is_empty()).then_some(PortInput { projection, q }),
                cycles,
            },
            log_t,
        )
    }
    /// The word lift at a six-coordinate bit point.
    fn bit_lift(r_bit: &[F128]) -> Result<Arc<BitLinearMap<F128>>, RamError> {
        let expected = u64::BITS.ilog2() as usize;
        if r_bit.len() != expected {
            return Err(RamError::BitPointLength {
                expected,
                actual: r_bit.len(),
            });
        }
        let weights = eq_table(r_bit, None)
            .try_into()
            .map_err(|_| RamError::BitPointLength {
                expected,
                actual: r_bit.len(),
            })?;
        Ok(Arc::new(BitLinearMap::new(&weights)))
    }
    /// Checks options, the increment length and the cycle point before any
    /// trace-sized work, and returns `log_t`.
    fn check_geometry(
        memory: &MemoryTrace,
        inc_len: usize,
        r_cycle: &[F128],
        options: RamOptions,
    ) -> Result<usize, RamError> {
        if !(1..=12).contains(&options.phase_bits) {
            return Err(RamError::PhaseBits {
                bits: options.phase_bits,
            });
        }
        if options.block_entries == 0 {
            return Err(RamError::BlockEntries { entries: 0 });
        }
        if inc_len != memory.cycles() {
            return Err(RamError::IncLength {
                expected: memory.cycles(),
                actual: inc_len,
            });
        }
        let log_t = memory.cycles().ilog2() as usize;
        if r_cycle.len() != log_t {
            return Err(RamError::PointLength {
                expected: log_t,
                actual: r_cycle.len(),
            });
        }
        if r_cycle.is_empty() {
            return Err(RoundError::EmptyPoint.into());
        }
        Ok(log_t)
    }
    fn construct(inputs: Construction<'_>) -> Result<Self, RamError> {
        let log_t = Self::check_geometry(
            &inputs.memory,
            inputs.inc.len(),
            inputs.r_cycle,
            inputs.options,
        )?;
        Self::construct_checked(inputs, log_t)
    }
    fn construct_checked(inputs: Construction<'_>, log_t: usize) -> Result<Self, RamError> {
        let Construction {
            memory,
            inc,
            initial,
            lift,
            r_cycle,
            options,
            protection,
            ports,
            cycles,
        } = inputs;
        let cycles = match cycles {
            Some(cycles) => cycles.admit(r_cycle).ok_or(RamError::SharedCycles)?,
            None => ReadCycles::new(r_cycle)?,
        };
        let eq = CycleEq::new(r_cycle)?;
        let ports = ports.map(|ports| {
            let _span = tracing::info_span!("rv64i.memory.read.ram.ports").entered();
            AddressPorts::new(ports.projection, &eq, ports.q)
        });
        let entries_span = tracing::info_span!("rv64i.memory.read.ram.entries").entered();
        let address_bits = memory.address_bits();
        let initial = Initial::new(initial, &lift, address_bits)?;
        let mut entries = if let Some(ports) = &ports {
            Entries::new::<true>(
                &memory,
                &inc,
                &eq,
                options,
                protection.is_some(),
                ports.rows(),
            )
        } else {
            Entries::new::<false>(&memory, &inc, &eq, options, protection.is_some(), &[])
        }?;
        drop(entries_span);
        // U vanishes at every port origin, so at Boolean cycles only native
        // reads contribute to the product of RA and the correction in Z.
        let protection = protection.map(|(ranges, gamma)| {
            Protection::new(ranges, gamma, std::mem::take(&mut entries.protection))
        });
        let phase = tracing::info_span!("rv64i.memory.read.ram.phase").in_scope(|| {
            Phase::new(
                &mut entries,
                &initial,
                0,
                options.block_entries,
                ports.is_some(),
            )
        });
        #[cfg(feature = "test-utils")]
        let statistics = Statistics::new([
            phase.width,
            entries.weights.len(),
            entries.increments.len(),
            phase.arena.len(),
        ]);
        Ok(Self {
            state: State::Address(Box::new(AddressState {
                memory,
                inc,
                entries,
                initial,
                phase,
                challenges: Vec::with_capacity(address_bits),
                protection,
                ports,
            })),
            options,
            address_bits,
            log_t,
            next_round: 0,
            cycles: Some(cycles),
            #[cfg(feature = "test-utils")]
            statistics,
        })
    }
    /// Return native `Ra` and the pre-cycle RAM value at the bound points,
    /// using `Z` for the value when protection is enabled.
    /// Returns `RamError::NotFinished` before successful completion.
    pub fn final_values(&self) -> Result<[F128; 2], RamError> {
        match &self.state {
            State::Finished(completed) => Ok(completed.values),
            _ => Err(RamError::NotFinished),
        }
    }
    /// The occupied families' independently folded read and protected write shares.
    pub fn port_final_values(&self) -> Result<&[RamPortValues], RamError> {
        match &self.state {
            State::Finished(completed) => Ok(&completed.ports),
            _ => Err(RamError::NotFinished),
        }
    }
    /// Move the unbound table `eq(z,addr_j)` out after successful `finish_rounds`.
    /// Returns `RamError::NotFinished` before successful completion.
    pub fn into_address_column(self) -> Result<Vec<F128>, RamError> {
        self.into_read_columns().map(|(native, _)| native)
    }
    /// Move the unbound native selector and port write columns to value evaluation.
    pub fn into_read_columns(self) -> Result<(Vec<F128>, Vec<RamPortWriteColumn>), RamError> {
        match self.state {
            State::Finished(completed) => Ok((completed.address_column, completed.port_writes)),
            _ => Err(RamError::NotFinished),
        }
    }

    /// Per-phase `[width, entries, stores, checkpoint_cells]`
    /// for the prover's allocation inventory test.
    #[cfg(feature = "test-utils")]
    pub fn phase_statistics(&self) -> &[[usize; 4]] {
        self.statistics.as_slice()
    }

    #[inline(never)]
    fn address_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        let State::Address(address) = &mut self.state else {
            return Err(SumcheckError::MissingEvaluationSource {
                kind: "RAM address state",
            });
        };
        let direct = address.ports.is_some();
        if let Some(r) = bind {
            address.challenges.push(r);
            if let Some(protection) = &mut address.protection {
                protection.bind(r);
            }
            if let Some(ports) = &mut address.ports {
                ports.bind(round - 1, r);
            }
        }
        let bit = round - address.phase.start;
        if bit == address.phase.width {
            let phase_challenges = &address.challenges[address.phase.start..round];
            let old_phase = std::mem::replace(&mut address.phase, Phase::empty());
            retire_address_data(self.log_t, old_phase);
            address.initial.bind(phase_challenges);
            address
                .entries
                .repartition(&eq_table(phase_challenges, None), self.log_t);
            address.phase = Phase::new(
                &mut address.entries,
                &address.initial,
                round,
                self.options.block_entries,
                direct,
            );
            #[cfg(feature = "test-utils")]
            self.statistics.push([
                address.phase.width,
                address.entries.weights.len(),
                address.entries.increments.len(),
                address.phase.arena.len(),
            ]);
        }
        let bit = round - address.phase.start;
        let mut sums = address.phase.scan(
            &address.entries,
            bit,
            if bit == 0 { None } else { bind },
            direct,
        );
        if let Some(protection) = &address.protection {
            let extra = protection.message(direct);
            sums.cross[0] += extra[0];
            sums.cross[1] += extra[1];
            if let Some(diagonal) = &mut sums.diagonal {
                *diagonal += extra[2];
            }
        }
        if let (Some(ports), Some(diagonal)) = (&address.ports, sums.diagonal) {
            let [c0, c1, c2, c3] = ports.message(round, address.protection.as_ref());
            let [low, cross] = sums.cross;
            let message =
                port_address_message([low, cross, diagonal, c0, c1, c2, c3], claim, round);
            if message.is_err() {
                self.state = State::Failed;
            }
            message
        } else {
            Ok(scan_message(sums.cross, claim))
        }
    }
    #[inline(never)]
    fn start_cycles(&mut self, challenge: F128) -> Result<(), SumcheckError<F128>> {
        let old = std::mem::replace(&mut self.state, State::Failed);
        let State::Address(mut address) = old else {
            return Err(SumcheckError::MissingEvaluationSource {
                kind: "RAM address state",
            });
        };
        address.challenges.push(challenge);
        let protection_weight = address.protection.as_mut().map(|protection| {
            protection.mask.bind_low(challenge);
            protection.gamma * protection.mask.at_suffix(0)
        });
        let protection = address.protection.take();
        if let Some(ports) = &mut address.ports {
            ports.bind(self.address_bits - 1, challenge);
        }
        address
            .initial
            .bind(&address.challenges[address.phase.start..]);
        let init = address.initial.values.first().copied().unwrap_or(ZERO);
        retire_address_data(
            self.log_t,
            (address.entries, address.phase, address.initial, protection),
        );
        let weights = AddressWeights::new(&address.memory, &address.challenges)
            .map_err(BinaryJoltKernelError::from)?;
        let (writes, ports) = match address.ports.take() {
            Some(ports) => {
                let (writes, ports) = ports.start_cycles(&weights, protection_weight);
                (Some(writes), Some(ports))
            }
            None => (None, None),
        };
        let tables = CycleTables {
            memory: &address.memory,
            inc: &address.inc,
            zero_weight: weights.at(0),
            weights,
            protection: protection_weight,
            writes: writes.as_ref().map_or(&[], |writes| writes.entries()),
        };
        let mut columns = Columns::new(address.memory.cycles())
            .keeping_a()
            .accumulating(init);
        if ports.is_some() {
            columns = columns.with_one();
        }
        let cycles = self
            .cycles
            .take()
            .ok_or(SumcheckError::MissingEvaluationSource {
                kind: "RAM cycle cell",
            })?;
        let slot = cycles.open(columns, |chunk, ra, values| tables.fill(chunk, ra, values))?;
        drop(tables);
        drop(address.inc);
        drop(address.memory);
        self.state = State::Cycle(Box::new(CycleState { slot, ports }));
        Ok(())
    }

    #[inline(never)]
    fn cycle_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        let State::Cycle(cycle) = &mut self.state else {
            return Err(SumcheckError::MissingEvaluationSource {
                kind: "RAM cycle state",
            });
        };
        if let (Some(r), Some(ports)) = (bind, &mut cycle.ports) {
            ports.bind(r);
        }
        let ports = cycle.ports.as_ref();
        let batch_round = self.address_bits + round;
        let message = cycle.slot.round(round, bind, |eq, columns, sums| {
            let Some(ports) = ports else {
                return cycle_message(eq, sums, claim, batch_round);
            };
            let extra = ports.message(eq, |index| columns.value(index))?;
            port_cycle_message(eq, sums, extra, claim, batch_round)
        })?;
        if ports.is_some() && matches!(message, Err(SumcheckError::RoundCheckFailed { .. })) {
            self.state = State::Failed;
        }
        message
    }
}
impl ProveRounds<F128> for RamCore {
    fn num_rounds(&self) -> usize {
        self.address_bits + self.log_t
    }
    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        if round != self.next_round || round >= self.num_rounds() {
            return Err(SumcheckError::WrongNumberOfRounds {
                expected: self.next_round,
                got: round,
            });
        }
        if (round == 0) != bind.is_none() {
            return Err(SumcheckError::MissingEvaluationSource {
                kind: "RAM previous challenge",
            });
        }
        if matches!(self.state, State::Failed | State::Finished(_)) {
            return Err(SumcheckError::MissingEvaluationSource {
                kind: "RAM active state",
            });
        }
        let message = match round.cmp(&self.address_bits) {
            Ordering::Less => {
                let _span = tracing::info_span!("rv64i.memory.read.ram.address").entered();
                self.address_round(bind, round, previous_claim)?
            }
            Ordering::Equal => {
                let _span = tracing::info_span!("rv64i.memory.read.ram.tables").entered();
                self.start_cycles(bind.unwrap_or(ZERO))?;
                self.cycle_round(None, 0, previous_claim)?
            }
            Ordering::Greater => {
                let _span = tracing::info_span!("rv64i.memory.read.ram.cycle").entered();
                self.cycle_round(bind, round - self.address_bits, previous_claim)?
            }
        };
        self.next_round += 1;
        Ok(message)
    }

    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        if self.next_round != self.num_rounds() {
            return Err(SumcheckError::WrongNumberOfRounds {
                expected: self.num_rounds(),
                got: self.next_round,
            });
        }
        let cycle = match std::mem::replace(&mut self.state, State::Failed) {
            State::Cycle(cycle) => cycle,
            state => {
                self.state = state;
                return Err(SumcheckError::MissingEvaluationSource {
                    kind: "RAM final challenge",
                });
            }
        };
        let closed = cycle.slot.close(bind)?;
        let values = closed.values;
        let address_column = closed
            .unbound_a
            .ok_or(SumcheckError::MissingEvaluationSource {
                kind: "RAM address column",
            })?;
        let (ports, port_writes) = cycle
            .ports
            .map_or_else(|| (Vec::new(), Vec::new()), |ports| ports.finish(bind));
        self.state = State::Finished(Completed {
            values,
            address_column,
            ports,
            port_writes,
        });
        Ok(())
    }
}
