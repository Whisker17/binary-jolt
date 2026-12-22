//! Register reads for the experiment in RV64I hash-based Jolt over binary fields.
//! `RegVal(k,j) = sum_{j' < j, rd_j' = k, store_j' = 0} U[j']` and
//! `Sel(k,j) = c_0[rs1_j=k] + c_1[rs2_j=k] + c_2[rd_j=k]`.
//! The core proves the register read sum over the configuration's register domain;
//! low-first address rounds of degree two precede cycle rounds of degree
//! three. It checks input lengths, not the groups' association with the lifted
//! word or that the word and lift weights are those the protocol means.

use crate::error::BinaryJoltKernelError;
use crate::fold::DenseFoldError;
use crate::memory::cycles::CycleSlot;
use crate::memory::pair::PackedMessage;
use crate::memory::{MemoryTrace, ReadCycles};
use crate::packed::pool::PoolError;
use crate::par::{CycleChunks, ParError};
use crate::round::eq::{eq_round, eq_table, split_eq};
use crate::round::RoundError;
use crate::router::cycle::{SparseCycleColumn, SparseCycleError};
use crate::source::RowDigitError;
use binary_jolt_arith::{BitLinearMap, Configuration};
use jolt_field::F128;
use jolt_poly::{GruenSplitEqPolynomial, UnivariatePoly};
use jolt_sumcheck::{ProveRounds, SumcheckError};
use rayon::prelude::*;
use std::sync::Arc;
#[cfg(feature = "test-utils")]
use std::time::{Duration, Instant};
use thiserror::Error;

mod claims;
mod engine;
mod pair;
mod scan;
pub use claims::{register_claims, register_claims_with_reflection};
pub use engine::{RegisterReply, RegisterRound, RegistersEngine};
use pair::{PairCycle, PairCycleRows};

/// Raw 64-bit per-cycle increments and their GF(2)-linear bit lift for
/// computing chunk checkpoints in `u64` before lifting once per chunk.
pub struct RawInc<'a> {
    pub words: &'a [u64],
    pub lift: &'a BitLinearMap<F128>,
}

const ZERO: F128 = F128::from_raw(0);
const ONE: F128 = F128::from_raw(1);

#[inline]
fn register_indices(memory: &MemoryTrace, cycle: usize) -> [usize; 3] {
    // Array mapping can leave an out-of-line drain call for each operand.
    let [rs1, rs2, rd] = memory.register_store.registers(cycle);
    let mask = memory.configuration().register_count() - 1;
    [rs1 & mask, rs2 & mask, rd & mask]
}

/// Invalid input lengths, register columns, or shared helper geometry.
#[derive(Debug, Error)]
pub enum RegistersError {
    #[error("increment length {actual}, expected {expected}")]
    IncLength { expected: usize, actual: usize },
    #[error("point length {actual}, expected {expected}")]
    PointLength { expected: usize, actual: usize },
    #[error("column {column} is outside {columns} columns")]
    Column { column: usize, columns: usize },
    #[error("column {column} is per-cycle, expected by-row")]
    PerCycle { column: usize },
    #[error("register column {column} has {bits} bits, maximum {maximum}")]
    Width {
        column: usize,
        bits: usize,
        maximum: usize,
    },
    #[error("row weights length {actual}, expected {expected}")]
    RowWeights { expected: usize, actual: usize },
    #[error("pair increments must list increasing cycles within the trace")]
    PairIncrements,
    #[error(transparent)]
    Fold(#[from] DenseFoldError),
    #[error(transparent)]
    SparseCycle(#[from] SparseCycleError),
    #[error("the shared cycle cell is at another point or the cycle rounds began")]
    SharedCycles,
    #[error(transparent)]
    Round(#[from] RoundError),
    #[error(transparent)]
    Geometry(#[from] ParError),
    #[error(transparent)]
    Scratch(#[from] PoolError),
    #[error(transparent)]
    RowDigit(#[from] RowDigitError),
    #[error("register round index {round} is outside the schedule of {rounds} rounds")]
    RoundIndex { round: usize, rounds: usize },
}

/// Lifted high-half writes at the occupied Xgf128 cycles, in cycle order.
pub struct PairReads {
    pub coefficients: [F128; 3],
    pub increments: Vec<(usize, F128)>,
}

impl PairReads {
    fn increments_from(&self, start: usize) -> &[(usize, F128)] {
        &self.increments[self.increments.partition_point(|&(cycle, _)| cycle < start)..]
    }
}

fn pair_delta(increments: &mut &[(usize, F128)], cycle: usize) -> Option<F128> {
    let (&(next, delta), tail) = increments.split_first()?;
    if next == cycle {
        *increments = tail;
        Some(delta)
    } else {
        None
    }
}

struct RegisterRoles {
    coefficients: [F128; 3],
    pair: Option<PairReads>,
}

struct Address {
    memory: Arc<MemoryTrace>,
    inc: Arc<Vec<F128>>,
    checkpoints: Vec<[F128; 64]>,
    constant: Vec<Option<[usize; 3]>>,
    final_state: [F128; 64],
    correlation: Option<CorrelationMatrix>,
    chunks: CycleChunks,
    low: Vec<F128>,
    high: Vec<F128>,
    weights: [F128; 64],
    selectors: [[F128; 64]; 3],
    roles: RegisterRoles,
    reflected: [[F128; 64]; 3],
    /// The scan's message between the two scanned rounds.
    scanned: Option<PackedMessage>,
}

impl Address {
    fn new(
        memory: Arc<MemoryTrace>,
        inc: Arc<Vec<F128>>,
        point: &[F128],
        roles: RegisterRoles,
        initial: &[F128; 64],
        raw_inc: Option<RawInc<'_>>,
    ) -> Result<Self, RegistersError> {
        let chunks = CycleChunks::new(point.len(), 0)?;
        let (low, high) = chunks.split_point(point)?;
        let mut checkpoints = vec![[ZERO; 64]; chunks.len() / chunks.chunk_len()];
        let mut constant = vec![None; checkpoints.len()];
        checkpoints
            .par_iter_mut()
            .zip(&mut constant)
            .enumerate()
            .for_each(|(chunk, (delta, constant))| {
                let start = chunk * chunks.chunk_len();
                let end = start + chunks.chunk_len();
                // Neither a zero net change nor a constant register triple alone
                // rules out an intermediate write or a reflected selector.
                if raw_inc
                    .as_ref()
                    .is_none_or(|raw| raw.words[start..end].iter().all(|&w| w == 0))
                    && inc[start..end].iter().all(|&v| v == ZERO)
                    && roles.pair.as_ref().is_none_or(|p| {
                        p.increments_from(start)
                            .first()
                            .is_none_or(|&(i, _)| i >= end)
                    })
                {
                    let first = register_indices(&memory, start);
                    if (start + 1..end).all(|i| register_indices(&memory, i) == first) {
                        *constant = Some(first);
                        return;
                    }
                }
                let mask = memory.configuration().register_count() - 1;
                if let Some(raw) = &raw_inc {
                    // GF(2)-linearity lets each chunk XOR raw `u64` words per
                    // destination register (including `x0`) and lift once.
                    let mut raw_delta = [0u64; 64];
                    for cycle in start..start + chunks.chunk_len() {
                        if !memory.register_store.store(cycle) {
                            raw_delta[memory.register_store.rd(cycle) & mask] ^= raw.words[cycle];
                        }
                    }
                    for (slot, &word) in delta.iter_mut().zip(&raw_delta) {
                        if word != 0 {
                            *slot = raw.lift.evaluate(word);
                        }
                    }
                } else {
                    for cycle in start..start + chunks.chunk_len() {
                        if !memory.register_store.store(cycle) {
                            delta[memory.register_store.rd(cycle) & mask] += inc[cycle];
                        }
                    }
                }
                if let Some(pair) = &roles.pair {
                    for &(cycle, value) in pair.increments_from(start) {
                        if cycle >= start + chunks.chunk_len() {
                            break;
                        }
                        delta[(memory.register_store.rd(cycle) & mask) ^ 1] += value;
                    }
                }
            });
        let mut running = *initial;
        for checkpoint in &mut checkpoints {
            for (cell, total) in checkpoint.iter_mut().zip(&mut running) {
                let delta = *cell;
                *cell = *total;
                *total += delta;
            }
        }
        let mut weights = [ZERO; 64];
        weights[0] = ONE;
        let selector_tables = |coefficients: [F128; 3]| {
            coefficients.map(|coefficient| {
                let mut table = [ZERO; 64];
                table[0] = coefficient;
                table
            })
        };
        Ok(Self {
            memory,
            inc,
            checkpoints,
            constant,
            final_state: running,
            correlation: None,
            chunks,
            low: eq_table(low, None),
            high: eq_table(high, None),
            weights,
            selectors: selector_tables(roles.coefficients),
            reflected: selector_tables(
                roles
                    .pair
                    .as_ref()
                    .map_or([ZERO; 3], |pair| pair.coefficients),
            ),
            roles,
            scanned: None,
        })
    }

    fn bind(&mut self, bit: usize, r: F128) {
        let cells = self.memory.configuration().register_count() >> bit;
        self.checkpoints.par_iter_mut().for_each(|checkpoint| {
            crate::simd::fold(&mut checkpoint[..cells], r);
        });
        for index in 0..cells / 2 {
            let a = self.final_state[2 * index];
            let b = self.final_state[2 * index + 1];
            self.final_state[index] = a + r * (a + b);
        }
        if let Some(correlation) = &mut self.correlation {
            correlation.bind(r);
        }
        let length = 1 << bit;
        let reflected = &mut self.reflected[..3 * usize::from(self.roles.pair.is_some())];
        for table in std::iter::once(&mut self.weights)
            .chain(&mut self.selectors)
            .chain(reflected)
        {
            for index in 0..length {
                let high = r * table[index];
                table[index + length] = high;
                table[index] += high;
            }
        }
    }

    /// The message of the two scanned address rounds, over unbound registers.
    fn scan<const ROLES: usize>(&self) -> PackedMessage {
        self.scan_reverse::<ROLES>()
    }

    fn gather_correlation<const ROLES: usize>(&self) -> CorrelationMatrix {
        self.gather_correlation_fast::<ROLES>()
    }

    /// The cycle columns' writer, once every address round is bound.
    fn into_fill(self) -> CycleFill {
        CycleFill {
            checkpoints: self.checkpoints,
            constant: self.constant,
            chunk_len: self.chunks.chunk_len(),
            memory: self.memory,
            inc: self.inc,
            weights: self.weights,
            selectors: self.selectors,
            reflected: self.reflected,
            pair: self.roles.pair,
        }
    }
}

/// Writes the selector and pre-write value columns of the cycle rounds a chunk
/// at a time, for the cycle cell's opening and its first bound pass.
struct CycleFill {
    memory: Arc<MemoryTrace>,
    inc: Arc<Vec<F128>>,
    /// Each chunk's bound checkpoint, whose first cell is the chunk's first
    /// pre-write value.
    checkpoints: Vec<[F128; 64]>,
    constant: Vec<Option<[usize; 3]>>,
    chunk_len: usize,
    weights: [F128; 64],
    selectors: [[F128; 64]; 3],
    reflected: [[F128; 64]; 3],
    pair: Option<PairReads>,
}

impl CycleFill {
    #[inline(always)]
    fn next_pair_row(
        &self,
        cycle: usize,
        value: &mut F128,
        increments: &mut &[(usize, F128)],
    ) -> [F128; 3] {
        let [a, b, rd] = register_indices(&self.memory, cycle);
        let selector = self.selectors[0][a] + self.selectors[1][b] + self.selectors[2][rd];
        let reflected =
            self.reflected[0][a ^ 1] + self.reflected[1][b ^ 1] + self.reflected[2][rd ^ 1];
        let row = [selector, *value, reflected];
        if let Some(delta) = pair_delta(increments, cycle) {
            *value += self.weights[rd ^ 1] * delta;
        }
        if !self.memory.register_store.store(cycle) && self.inc[cycle] != ZERO {
            *value += self.weights[rd] * self.inc[cycle];
        }
        row
    }

    fn fill<const PAIR: bool, R>(
        &self,
        chunk: usize,
        rows: impl IntoIterator<Item = R>,
        mut write: impl FnMut(R, [F128; 3]),
    ) {
        let start = chunk * self.chunk_len;
        let mut value = self.checkpoints[chunk][0];
        if let Some([a, b, c]) = self.constant[chunk] {
            let row = [
                self.selectors[0][a] + self.selectors[1][b] + self.selectors[2][c],
                value,
                self.reflected[0][a ^ 1] + self.reflected[1][b ^ 1] + self.reflected[2][c ^ 1],
            ];
            for target in rows {
                write(target, row);
            }
            return;
        }
        if !PAIR {
            let registers = self
                .memory
                .register_store
                .register_rows(start, self.chunk_len);
            let deltas = &self.inc[start..start + self.chunk_len];
            for (row, (([a, b, rd], store), &delta)) in rows.into_iter().zip(registers.zip(deltas))
            {
                let selector = self.selectors[0][a] + self.selectors[1][b] + self.selectors[2][rd];
                write(row, [selector, value, ZERO]);
                if !store && delta != ZERO {
                    value += self.weights[rd] * delta;
                }
            }
            return;
        }
        let mut increments = self
            .pair
            .as_ref()
            .map_or(&[][..], |pair| pair.increments_from(start));
        for (offset, row) in rows.into_iter().enumerate() {
            let entry = self.next_pair_row(start + offset, &mut value, &mut increments);
            write(row, entry);
        }
    }

    fn pair_cycle(self, point: &[F128]) -> Result<PairCycle, RegistersError> {
        let flags = self
            .pair
            .iter()
            .flat_map(|pair| &pair.increments)
            .map(|&(cycle, _)| (cycle, ONE))
            .collect();
        Ok(PairCycle {
            eq: split_eq(point, None)?,
            rows: PairCycleRows::Refill(Box::new(self)),
            pair: SparseCycleColumn::new(point.len(), flags)?,
        })
    }
}

/// Address rounds proved by one [`PackedMessage`] scan, binding the low
/// register-address bits, before the correlation is gathered;
/// [`RegisterRound::of`] names them.
const SCANNED_BITS: usize = 2;
// A packed message covers exactly two rounds.
const _: () = assert!(SCANNED_BITS == 2);
/// Prefix cells of the scanned bits, bound into `weights` and `selectors`.
const SCANNED_CELLS: usize = 1 << SCANNED_BITS;
/// Device register cells after the scanned address rounds bind the low address bits.
pub const CORRELATION_CELLS: usize = Configuration::RV64I.register_count() >> SCANNED_BITS;
/// The same cells over `Configuration::ALL_ON`'s registers. Equal to [`CORRELATION_CELLS`]:
/// every configuration has 32 registers, and 64 belonged to the retired capture convention.
pub const HIDDEN_CORRELATION_CELLS: usize = Configuration::ALL_ON.register_count() >> SCANNED_BITS;
// The host gathers the 32-register correlation alone: `Configuration::hid` is
// false for every configuration.
const _: () = assert!(HIDDEN_CORRELATION_CELLS == CORRELATION_CELLS);

// M[c][v] = sum_j eq(r_cycle, j) * Sel_j(c) * Val_j(v).
// Rows index selectors' remaining register bits; columns use the pre-write
// values' remaining register bits. Both factors include bound-prefix weights.
struct CorrelationMatrix {
    cells: [[F128; CORRELATION_CELLS]; CORRELATION_CELLS],
    len: usize,
}

impl CorrelationMatrix {
    fn message(&self, previous_claim: F128) -> UnivariatePoly<F128> {
        let [constant, leading] = self.sums();
        address_message(constant, leading, previous_claim)
    }

    fn bind(&mut self, r: F128) {
        for row in &mut self.cells[..self.len] {
            crate::simd::fold(&mut row[..self.len], r);
        }
        for row in 0..self.len / 2 {
            for column in 0..self.len / 2 {
                let a = self.cells[2 * row][column];
                let b = self.cells[2 * row + 1][column];
                self.cells[row][column] = a + r * (a + b);
            }
        }
        self.len /= 2;
    }

    // Setting the current bit to zero selects the even diagonal entries (c0).
    // Multiplying both factors' slopes sums each diagonal 2×2 block (c2),
    // including its cross-register products.
    fn sums(&self) -> [F128; 2] {
        let mut sums = [ZERO; 2];
        for cell in (0..self.len).step_by(2) {
            sums[0] += self.cells[cell][cell];
            sums[1] += self.cells[cell][cell]
                + self.cells[cell][cell + 1]
                + self.cells[cell + 1][cell]
                + self.cells[cell + 1][cell + 1];
        }
        sums
    }
}

/// A degree-two address message from its constant and leading coefficients.
fn address_message(constant: F128, leading: F128, previous_claim: F128) -> UnivariatePoly<F128> {
    UnivariatePoly::new(vec![constant, previous_claim + leading, leading])
}

/// A scanned address round's message from the scan's `[s0, s1]`.
pub(crate) fn scan_message(sums: [F128; 2], previous_claim: F128) -> UnivariatePoly<F128> {
    address_message(sums[0], previous_claim + sums[1], previous_claim)
}

/// A cycle round's message from its equality-weighted `[Σ s0 v0, Σ (s0 + s1)(v0 + v1),
/// Σ s1 v1]`; the last sum is read only where the equality endpoint is singular.
pub(crate) fn cycle_message(
    eq: &GruenSplitEqPolynomial<F128>,
    sums: [F128; 3],
    previous_claim: F128,
    round: usize,
) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
    let eq = eq_round(eq)?;
    let one = eq
        .recover_q_one(sums[0], previous_claim, || sums[2])
        .map_err(|actual| SumcheckError::RoundCheckFailed {
            round,
            expected: previous_claim,
            actual,
        })?;
    Ok(eq.gruen_mul(&[sums[0], sums[0] + one + sums[1], sums[1]]))
}

/// `low + r (low + high)`, a pair bound by `r`.
pub(crate) fn bind_pair([low, high]: [F128; 2], r: F128) -> F128 {
    low + r * (low + high)
}

enum State {
    Address(Box<Address>),
    Cycle(CycleSlot),
    PairCycle(Box<PairCycle>),
    Finished,
    Failed,
}

/// A degree-two address check followed by degree-three cycle checks.
/// `new` checks lengths; prepared groups must be from the same trace as `inc`.
/// The protocol meaning of `inc` and its bit-lift weights is not checked.
/// Memory and increment handles are released after the cycle cell's first
/// bound pass, which writes the cycle columns again from them. Final values are available after `finish_rounds`.
pub struct RegistersCore {
    state: State,
    next_round: usize,
    log_t: usize,
    configuration: Configuration,
    /// The cycle cell, until the first cycle round opens this member's slot in it.
    cycles: Option<ReadCycles>,
    final_values: [F128; 2],
    pair_value: Option<F128>,
    pair_point: Option<Vec<F128>>,
    #[cfg(feature = "test-utils")]
    cycle_tables_time: Duration,
}

impl RegistersCore {
    /// Check `inc.len() == memory.cycles()` and `r_cycle.len() == log_t`.
    /// Rejects a single cycle through `RoundError::EmptyPoint`.
    pub fn new(
        memory: Arc<MemoryTrace>,
        inc: Arc<Vec<F128>>,
        r_cycle: &[F128],
        coefficients: [F128; 3],
    ) -> Result<Self, RegistersError> {
        Self::with_initial(memory, inc, r_cycle, coefficients, &[ZERO; 64], None)
    }

    /// Runs the cycle rounds in `cycles` when given, a cell that members at the
    /// same cycle point and on the same challenges may share, and otherwise in
    /// a cell of its own.
    pub fn with_initial(
        memory: Arc<MemoryTrace>,
        inc: Arc<Vec<F128>>,
        r_cycle: &[F128],
        coefficients: [F128; 3],
        initial: &[F128; 64],
        cycles: Option<ReadCycles>,
    ) -> Result<Self, RegistersError> {
        Self::with_pair_reads(memory, inc, r_cycle, coefficients, initial, cycles, None)
    }

    pub fn with_pair_reads(
        memory: Arc<MemoryTrace>,
        inc: Arc<Vec<F128>>,
        r_cycle: &[F128],
        coefficients: [F128; 3],
        initial: &[F128; 64],
        cycles: Option<ReadCycles>,
        pair: Option<PairReads>,
    ) -> Result<Self, RegistersError> {
        Self::with_raw_inc(
            memory,
            inc,
            r_cycle,
            coefficients,
            initial,
            cycles,
            pair,
            None,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "extends with_pair_reads with optional raw u64 increments and linear lift"
    )]
    pub fn with_raw_inc(
        memory: Arc<MemoryTrace>,
        inc: Arc<Vec<F128>>,
        r_cycle: &[F128],
        coefficients: [F128; 3],
        initial: &[F128; 64],
        cycles: Option<ReadCycles>,
        pair: Option<PairReads>,
        raw_inc: Option<RawInc<'_>>,
    ) -> Result<Self, RegistersError> {
        if pair.as_ref().is_some_and(|pair| {
            pair.increments
                .windows(2)
                .any(|window| window[0].0 >= window[1].0)
                || pair
                    .increments
                    .last()
                    .is_some_and(|&(cycle, _)| cycle >= memory.cycles())
        }) {
            return Err(RegistersError::PairIncrements);
        }
        let log_t = memory.cycles().ilog2() as usize;
        if inc.len() != memory.cycles() {
            return Err(RegistersError::IncLength {
                expected: memory.cycles(),
                actual: inc.len(),
            });
        }
        if let Some(raw) = &raw_inc {
            if raw.words.len() != memory.cycles() {
                return Err(RegistersError::IncLength {
                    expected: memory.cycles(),
                    actual: raw.words.len(),
                });
            }
        }
        if r_cycle.len() != log_t {
            return Err(RegistersError::PointLength {
                expected: log_t,
                actual: r_cycle.len(),
            });
        }
        let configuration = memory.configuration();
        let cycles = match cycles {
            Some(cycles) => cycles.admit(r_cycle).ok_or(RegistersError::SharedCycles)?,
            None => ReadCycles::new(r_cycle)?,
        };
        let pair_point = pair.as_ref().map(|_| r_cycle.to_vec());
        let address = Address::new(
            memory,
            inc,
            r_cycle,
            RegisterRoles { coefficients, pair },
            initial,
            raw_inc,
        )?;
        Ok(Self {
            state: State::Address(Box::new(address)),
            next_round: 0,
            log_t,
            configuration,
            cycles: Some(cycles),
            final_values: [ZERO; 2],
            pair_value: None,
            pair_point,
            #[cfg(feature = "test-utils")]
            cycle_tables_time: Duration::ZERO,
        })
    }

    /// `Sel(z,r')` and `RegVal(z,r')` after completion; zero before completion.
    pub fn final_values(&self) -> [F128; 2] {
        self.final_values
    }

    pub fn pair_value(&self) -> Option<F128> {
        self.pair_value
    }

    /// First cycle round's address bind, table construction and address-state
    /// release time, zero before that round. Available for benchmark fixtures;
    /// neither clock is read inside the cycle loop.
    #[cfg(feature = "test-utils")]
    pub fn cycle_tables_time(&self) -> Duration {
        self.cycle_tables_time
    }
}

impl ProveRounds<F128> for RegistersCore {
    fn num_rounds(&self) -> usize {
        self.configuration.log_register_count() + self.log_t
    }

    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        let rounds = self.num_rounds();
        if round >= rounds {
            return Err(
                BinaryJoltKernelError::from(RegistersError::RoundIndex { round, rounds }).into(),
            );
        }
        if round != self.next_round || matches!(self.state, State::Finished | State::Failed) {
            return Err(SumcheckError::WrongNumberOfRounds {
                expected: self.next_round,
                got: round,
            });
        }
        if (round == 0) != bind.is_none() {
            return Err(SumcheckError::MissingEvaluationSource {
                kind: "register previous challenge",
            });
        }
        let kind = RegisterRound::of(round, self.log_t, self.configuration);
        let _span = match kind {
            Some(RegisterRound::Materialise) => {
                tracing::info_span!("rv64i.memory.read.registers.tables")
            }
            Some(RegisterRound::Cycle) => tracing::info_span!("rv64i.memory.read.registers.cycle"),
            _ => tracing::info_span!("rv64i.memory.read.registers.address"),
        }
        .entered();
        let mut state = std::mem::replace(&mut self.state, State::Failed);
        if let State::Address(address) = &mut state {
            let materialise = kind == Some(RegisterRound::Materialise);
            #[cfg(feature = "test-utils")]
            let clock = materialise.then(Instant::now);
            if let Some(r) = bind {
                address.bind(round - 1, r);
            }
            if materialise {
                let cycles = self
                    .cycles
                    .take()
                    .ok_or(SumcheckError::MissingEvaluationSource {
                        kind: "register cycle cell",
                    })?;
                if let State::Address(address) = std::mem::replace(&mut state, State::Failed) {
                    let len = address.chunks.len();
                    let fill = (*address).into_fill();
                    state = if let Some(point) = self.pair_point.take() {
                        State::PairCycle(Box::new(
                            fill.pair_cycle(&point)
                                .map_err(BinaryJoltKernelError::from)?,
                        ))
                    } else {
                        State::Cycle(cycles.open_refilled(len, move |chunk, sel, val| {
                            fill.fill::<false, _>(
                                chunk,
                                sel.iter_mut().zip(val),
                                |(sel, val), [s, v, _]| {
                                    *sel = s;
                                    *val = v;
                                },
                            );
                            ZERO
                        })?)
                    };
                }
            }
            #[cfg(feature = "test-utils")]
            if let Some(clock) = clock {
                self.cycle_tables_time = clock.elapsed();
            }
        }
        let poly = match &mut state {
            State::Address(address) => {
                if let Some(RegisterRound::Scan { bit }) = kind {
                    let sums = match (bit, address.scanned.take(), bind) {
                        (0, _, _) => {
                            let message = if address.roles.pair.is_some() {
                                address.scan::<6>()
                            } else {
                                address.scan::<3>()
                            };
                            let sums = message.first();
                            address.scanned = Some(message);
                            sums
                        }
                        (_, Some(message), Some(r)) => message.second(r),
                        _ => {
                            return Err(SumcheckError::MissingEvaluationSource {
                                kind: "register scan message",
                            })
                        }
                    };
                    scan_message(sums, previous_claim)
                } else {
                    let correlation = if let Some(ref correlation) = address.correlation {
                        correlation
                    } else {
                        let correlation = if address.roles.pair.is_some() {
                            address.gather_correlation::<6>()
                        } else {
                            address.gather_correlation::<3>()
                        };
                        address.correlation.insert(correlation)
                    };
                    correlation.message(previous_claim)
                }
            }
            State::Cycle(slot) => {
                let cycle_round = round - self.configuration.log_register_count();
                let bind = bind.filter(|_| cycle_round > 0);
                slot.round(cycle_round, bind, |eq, _, sums| {
                    cycle_message(eq, sums, previous_claim, round)
                })??
            }
            State::PairCycle(cycle) => {
                if let Some(challenge) = bind.filter(|_| kind != Some(RegisterRound::Materialise)) {
                    cycle.bind(challenge).map_err(BinaryJoltKernelError::from)?;
                }
                cycle.message(previous_claim, round)?
            }
            _ => {
                return Err(SumcheckError::MissingEvaluationSource {
                    kind: "register state",
                })
            }
        };
        self.state = state;
        self.next_round += 1;
        Ok(poly)
    }

    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        if self.next_round != self.num_rounds() {
            return Err(SumcheckError::WrongNumberOfRounds {
                expected: self.num_rounds(),
                got: self.next_round,
            });
        }
        match std::mem::replace(&mut self.state, State::Failed) {
            State::Cycle(slot) => self.final_values = slot.close(bind)?.values,
            State::PairCycle(cycle) => {
                let PairCycle { rows, mut pair, .. } = *cycle;
                let pair_at = pair
                    .bind(bind)
                    .and_then(|()| pair.value())
                    .map_err(RegistersError::from)
                    .map_err(BinaryJoltKernelError::from)?;
                self.final_values = rows.finish(bind);
                self.pair_value = Some(pair_at);
            }
            state => {
                self.state = state;
                return Err(SumcheckError::MissingEvaluationSource {
                    kind: "register final challenge",
                });
            }
        }
        self.state = State::Finished;
        Ok(())
    }
}
