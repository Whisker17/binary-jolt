//! Cycle sum-check for the mirror one-hot test
//! `sum_j eq(r_3, j) sum_c mu_c eq(a_c, digit(c,j)) eq(1 + a_c, digit(c,j))`.
//! Points and challenges list the low index variable first.
//!
//! Each chunk reads one digit per cycle through two lazily folded columns: the
//! chunk's equality table `eq(a_c, ·)` and its mirror `eq(1 + a_c, ·)`, which is
//! the same table read at the complemented digit. The cycle equality is a
//! Gruen split, so the inner message `q` has degree two and is formed from its
//! value at 0, its leading coefficient and the native running claim. Only a
//! zero coordinate with nonzero scale adds the inner value at 1 in the same
//! paired pass. A zero equality scale produces no inner traversal.

pub(crate) mod materialize;

use crate::round::eq::{bind_eq, eq_round, eq_table, split_eq};
use crate::round::RoundError;
use binary_jolt_arith::{BitsRow, Chunk, SHEET_COLUMNS};
use jolt_field::{Accumulator, F128Accumulator, JoltField, Zero, F128};
use jolt_kernel_algorithms::lazy_ra::{
    ChunkIndexSource, GatherRow, LazyFoldedRa, LazyRaError, RetainedMemoryPolicy,
};
use jolt_poly::{GruenSplitEqPolynomial, PreparedLinearRecovery, UnivariatePoly};
use jolt_sumcheck::{ProveRounds, SumcheckError};
use materialize::{bind_lazy_row_major, GroupedBranchTables, RowMajorSource};
use rayon::prelude::*;
use thiserror::Error;

const ZERO: F128 = F128::from_raw(0);

/// The most chunks one mirror family takes: twelve bytecode, twelve RAM and two
/// position chunks, the payload domain of `MirrorChunk` and `MirrorFlip`.
pub const MAX_MIRROR_CHUNKS: usize = 26;
/// The widest digit a mirror chunk reads.
pub const MAX_MIRROR_BITS: usize = 8;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ChunkMirrorError {
    #[error("{chunks} chunks supplied; expected 1..={MAX_MIRROR_CHUNKS}")]
    Chunks { chunks: usize },
    #[error("chunk {chunk} has {bits} digit bits; expected 1..={MAX_MIRROR_BITS}")]
    Width { chunk: usize, bits: usize },
    #[error("expected {expected} {what}, got {actual}")]
    Count {
        what: &'static str,
        expected: usize,
        actual: usize,
    },
    #[error("chunk {chunk} point has {actual} coordinates, expected {expected}")]
    PointLength {
        chunk: usize,
        expected: usize,
        actual: usize,
    },
    #[error("cycle point has {actual} coordinates, expected {expected}")]
    CyclePoint { expected: usize, actual: usize },
    #[error("an evaluated mirror needs a power-of-two count of at least two cycles, not {cycles}")]
    Cycles { cycles: usize },
    #[error("chunk {chunk} at cycle {cycle} has digit {digit} outside its width")]
    Digit {
        chunk: usize,
        cycle: usize,
        digit: u8,
    },
    #[error("chunk {chunk} needs missing sheet {sheet}")]
    MissingSheet { chunk: usize, sheet: usize },
    #[error("chunk {chunk} at cycle {cycle} has multiple stored indicators")]
    MultipleIndicators { chunk: usize, cycle: usize },
    #[error("{cycles} cycles and {chunks} chunks overflow the digit count")]
    CountOverflow { cycles: usize, chunks: usize },
    #[error(transparent)]
    Round(#[from] RoundError),
    #[error(transparent)]
    LazyRa(#[from] LazyRaError),
    #[error("final values require all rounds and the last bind")]
    Unfinished,
}

/// One digit per chunk and cycle, cycle-major, each below `2^width` of its chunk.
/// Column `2c` reads chunk `c`'s digit and column `2c + 1` its complement.
#[derive(Debug, Clone)]
pub struct MirrorDigits {
    widths: Vec<usize>,
    cycles: usize,
    bytes: Vec<u8>,
    prefix_cycles: usize,
}

impl MirrorDigits {
    /// Checks the chunk count, widths, a power-of-two cycle count of at least
    /// two and every digit against its width.
    pub fn new(
        widths: Vec<usize>,
        cycles: usize,
        bytes: Vec<u8>,
    ) -> Result<Self, ChunkMirrorError> {
        let digits = Self::from_shape(widths, cycles, bytes)?;
        let fault = digits
            .bytes
            .par_chunks(digits.chunks())
            .enumerate()
            .find_first(|(_, row)| {
                row.iter()
                    .zip(&digits.widths)
                    .any(|(&digit, &bits)| usize::from(digit) >> bits != 0)
            });
        if let Some((cycle, row)) = fault {
            if let Some((chunk, (&digit, _))) = row
                .iter()
                .zip(&digits.widths)
                .enumerate()
                .find(|(_, (&digit, &bits))| usize::from(digit) >> bits != 0)
            {
                return Err(ChunkMirrorError::Digit {
                    chunk,
                    cycle,
                    digit,
                });
            }
        }
        Ok(digits)
    }

    /// Decodes sheet-major committed rows into cycle-major digits in one pass.
    /// `Chunk::checked_digit` rejects multiple indicators and bounds each digit
    /// by the same descriptor that supplies its width. Missing sheets are errors.
    pub fn from_committed_rows(
        chunks: &[Chunk],
        cycles: usize,
        rows: &[BitsRow],
    ) -> Result<Self, ChunkMirrorError> {
        let widths: Vec<usize> = chunks
            .iter()
            .map(|chunk| usize::from(chunk.bits()))
            .collect();
        let count = Self::checked_shape(&widths, cycles)?;
        let sheets: Vec<&[BitsRow]> = chunks
            .iter()
            .enumerate()
            .map(|(chunk, descriptor)| {
                let sheet = usize::from(descriptor.start()) / SHEET_COLUMNS;
                rows.chunks_exact(cycles)
                    .nth(sheet)
                    .ok_or(ChunkMirrorError::MissingSheet { chunk, sheet })
            })
            .collect::<Result<_, _>>()?;
        let mut bytes = vec![0; count];
        bytes
            .par_chunks_mut(chunks.len())
            .enumerate()
            .try_for_each(|(cycle, digits)| {
                for (chunk, ((digit, descriptor), sheet)) in
                    digits.iter_mut().zip(chunks).zip(&sheets).enumerate()
                {
                    *digit = descriptor
                        .checked_digit(&sheet[cycle])
                        .map_err(|_| ChunkMirrorError::MultipleIndicators { chunk, cycle })?;
                }
                Ok::<_, ChunkMirrorError>(())
            })?;
        Ok(Self {
            widths,
            cycles,
            bytes,
            prefix_cycles: cycles,
        })
    }

    fn from_shape(
        widths: Vec<usize>,
        cycles: usize,
        bytes: Vec<u8>,
    ) -> Result<Self, ChunkMirrorError> {
        let expected = Self::checked_shape(&widths, cycles)?;
        if bytes.len() != expected {
            return Err(ChunkMirrorError::Count {
                what: "digit bytes",
                expected,
                actual: bytes.len(),
            });
        }
        Ok(Self {
            widths,
            cycles,
            bytes,
            prefix_cycles: cycles,
        })
    }

    fn detect_constant_suffix(&mut self) {
        let chunks = self.chunks();
        let tail = &self.bytes[self.bytes.len() - chunks..];
        // Keep the pair containing the last differing row. Every later pair
        // has identical digits on both sides, including after low-variable binds.
        self.prefix_cycles = self
            .bytes
            .par_chunks_exact(chunks)
            .enumerate()
            .find_last(|(_, row)| *row != tail)
            .map_or(0, |(row, _)| (row + 1).next_multiple_of(2));
    }

    fn checked_shape(widths: &[usize], cycles: usize) -> Result<usize, ChunkMirrorError> {
        let chunks = widths.len();
        if !(1..=MAX_MIRROR_CHUNKS).contains(&chunks) {
            return Err(ChunkMirrorError::Chunks { chunks });
        }
        if let Some((chunk, &bits)) = widths
            .iter()
            .enumerate()
            .find(|(_, &bits)| !(1..=MAX_MIRROR_BITS).contains(&bits))
        {
            return Err(ChunkMirrorError::Width { chunk, bits });
        }
        if cycles < 2 || !cycles.is_power_of_two() {
            return Err(ChunkMirrorError::Cycles { cycles });
        }
        cycles
            .checked_mul(chunks)
            .ok_or(ChunkMirrorError::CountOverflow { cycles, chunks })
    }

    #[inline]
    fn complement_mask(&self, chunk: usize) -> usize {
        (1 << self.widths[chunk]) - 1
    }

    #[inline]
    fn gather_column<F: JoltField>(
        &self,
        table: &[F],
        width: usize,
        column: usize,
        row: usize,
    ) -> F {
        let stride = table.len() / width;
        let mut sum = F::Accumulator::default();
        for branch in 0..width {
            if let Some(index) = self.index(column, row * width + branch) {
                sum.add(table[branch * stride + index]);
            }
        }
        sum.reduce()
    }

    pub fn chunks(&self) -> usize {
        self.widths.len()
    }

    pub fn widths(&self) -> &[usize] {
        &self.widths
    }
}

impl ChunkIndexSource for MirrorDigits {
    fn num_columns(&self) -> usize {
        2 * self.widths.len()
    }
    fn cycles(&self) -> usize {
        self.cycles
    }
    fn constant_suffix_start(&self) -> usize {
        self.prefix_cycles
    }
    #[inline]
    fn index(&self, column: usize, cycle: usize) -> Option<usize> {
        let chunk = column / 2;
        let digit = usize::from(self.bytes[cycle * self.widths.len() + chunk]);
        Some(if column.is_multiple_of(2) {
            digit
        } else {
            digit ^ self.complement_mask(chunk)
        })
    }
    fn index_bound(&self, column: usize) -> Option<usize> {
        Some(1 << self.widths[column / 2])
    }

    #[inline]
    fn gather_packed_values<F: JoltField>(
        &self,
        gather: GatherRow<'_, F, (&mut [&mut [F]], usize)>,
    ) -> bool {
        let (tables, width, row, (out, output_row)) = gather.into_parts();
        let chunks = self.widths.len();
        let start = row * width * chunks;
        for (chunk, (tables, output)) in tables
            .as_chunks::<2>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<2>().0)
            .enumerate()
        {
            let [a, b] = tables;
            let a_stride = a.len() / width;
            let b_stride = b.len() / width;
            let mask = self.complement_mask(chunk);
            let mut a_sum = F::zero();
            let mut b_sum = F::zero();
            for branch in 0..width {
                let digit = usize::from(self.bytes[start + branch * chunks + chunk]);
                a_sum += a[branch * a_stride + digit];
                b_sum += b[branch * b_stride + (digit ^ mask)];
            }
            output[0][output_row] = a_sum;
            output[1][output_row] = b_sum;
        }
        let columns = tables.len().min(out.len());
        if !columns.is_multiple_of(2) {
            let column = columns - 1;
            out[column][output_row] = self.gather_column(&tables[column], width, column, row);
        }
        true
    }

    #[inline]
    fn gather_packed_pairs<F: JoltField>(&self, gather: GatherRow<'_, F, &mut [(F, F)]>) -> bool {
        let (tables, width, row, out) = gather.into_parts();
        let chunks = self.widths.len();
        let side_stride = width * chunks;
        let start = 2 * row * side_stride;
        for (chunk, (tables, output)) in tables
            .as_chunks::<2>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<2>().0)
            .enumerate()
        {
            let [a, b] = tables;
            let a_stride = a.len() / width;
            let b_stride = b.len() / width;
            let mask = self.complement_mask(chunk);
            let mut a_sum = (F::zero(), F::zero());
            let mut b_sum = (F::zero(), F::zero());
            for branch in 0..width {
                let offset = start + branch * chunks + chunk;
                let lo = usize::from(self.bytes[offset]);
                let hi = usize::from(self.bytes[offset + side_stride]);
                a_sum.0 += a[branch * a_stride + lo];
                a_sum.1 += a[branch * a_stride + hi];
                b_sum.0 += b[branch * b_stride + (lo ^ mask)];
                b_sum.1 += b[branch * b_stride + (hi ^ mask)];
            }
            output[0] = a_sum;
            output[1] = b_sum;
        }
        let columns = tables.len().min(out.len());
        if !columns.is_multiple_of(2) {
            let column = columns - 1;
            out[column] = (
                self.gather_column(&tables[column], width, column, 2 * row),
                self.gather_column(&tables[column], width, column, 2 * row + 1),
            );
        }
        true
    }
}

enum State {
    Round(usize),
    LastBind,
    Finished { eq: F128, values: Vec<F128> },
    Failed,
}

/// The first round's leading coefficient per chunk: `mu_c (A_c(lo) + A_c(hi))
/// (Abar_c(lo) + Abar_c(hi))` at index `(lo << bits) | hi`, when these tables
/// hold fewer entries than half the cycles.
pub(crate) struct FirstRound {
    pair_tables: Vec<Vec<F128>>,
}

impl FirstRound {
    /// `tables[c]` is chunk `c`'s unscaled equality table, which both of its
    /// columns read.
    pub(crate) fn new<'a>(
        tables: impl Iterator<Item = &'a Vec<F128>> + Clone,
        mu: &[F128],
        cycles: usize,
    ) -> Option<Self> {
        let entries: usize = tables.clone().map(|a| a.len() * a.len()).sum();
        if entries > cycles / 2 {
            return None;
        }

        let pair_tables = tables
            .zip(mu)
            .map(|(a, &mu)| {
                let mask = a.len() - 1;
                (0..a.len())
                    .flat_map(|lo| {
                        let a_lo = a[lo];
                        let b_lo = a[lo ^ mask];
                        (0..a.len()).map(move |hi| mu * (a_lo + a[hi]) * (b_lo + a[hi ^ mask]))
                    })
                    .collect()
            })
            .collect();
        Some(Self { pair_tables })
    }

    pub(crate) fn tables(&self) -> &[Vec<F128>] {
        &self.pair_tables
    }

    fn leading(&self, digits: &MirrorDigits, eq: &GruenSplitEqPolynomial<F128>) -> F128 {
        let chunks = digits.chunks();
        let inner = eq.e_in_current();
        let tables: Vec<_> = self.pair_tables.iter().zip(digits.widths()).collect();
        digits.bytes[..digits.prefix_cycles * chunks]
            .par_chunks(2 * chunks * inner.len())
            .zip(eq.e_out_current().par_iter())
            .map(|(block, &outer)| {
                let mut sum = F128Accumulator::default();
                for (pair, &weight) in block.chunks_exact(2 * chunks).zip(inner) {
                    let (lo, hi) = pair.split_at(chunks);
                    let row = tables
                        .iter()
                        .zip(lo.iter().zip(hi))
                        .map(|(&(table, &bits), (&lo, &hi))| {
                            table[(usize::from(lo) << bits) | usize::from(hi)]
                        })
                        .sum();
                    sum.fmadd(row, weight);
                }
                sum.reduce() * outer
            })
            .sum()
    }
}

/// `sum_c mu_c A_c(lo) Abar_c(hi)` at the all-zero digit, from each chunk's
/// unscaled equality table. On a Boolean cycle, `a_i (1 + a_i)` occurs for each
/// address bit regardless of the digit, so this is every Boolean row's mirror
/// value; binding cycle variables preserves a constant tail.
pub(crate) fn boolean_endpoint<'a>(
    tables: impl Iterator<Item = &'a Vec<F128>>,
    mu: &[F128],
) -> F128 {
    tables
        .zip(mu)
        .map(|(a, &mu)| mu * a[0] * a[a.len() - 1])
        .sum()
}

/// The inner sums a mirror round reads, `[q(0), leading coefficient, q(1)]`,
/// by the state of its cycle equality.
#[derive(Clone, Copy)]
pub(crate) enum MirrorRound<'a> {
    /// A zero equality scale: no inner traversal.
    Zero,
    /// The Boolean first round, through [`FirstRound`]: the leading coefficient alone.
    First,
    /// `q(0)` and the leading coefficient; the claim recovers `q(1)`.
    Linear(PreparedLinearRecovery<'a, F128>),
    /// All three sums: the linear factor vanishes at one.
    Singular,
}

impl<'a> MirrorRound<'a> {
    /// `first` admits the first round's pair tables.
    pub(crate) fn of(
        eq: &'a GruenSplitEqPolynomial<F128>,
        first: bool,
    ) -> Result<Self, RoundError> {
        let round = eq_round(eq)?;
        Ok(if eq.current_scalar().is_zero() {
            Self::Zero
        } else if first {
            Self::First
        } else if let Some(recovery) = round.prepare_linear_q_recovery() {
            Self::Linear(recovery)
        } else {
            Self::Singular
        })
    }

    /// The round message from the sums this mode reads.
    pub(crate) fn message(
        self,
        eq: &GruenSplitEqPolynomial<F128>,
        [at_zero, leading, at_one]: [F128; 3],
        boolean_endpoint: F128,
        claim: F128,
        round: usize,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        let zero = F128::from_raw(0);
        let eq = eq_round(eq)?;
        match self {
            Self::Zero => eq.gruen_poly_deg_3(zero, zero, claim, || zero),
            Self::First => {
                eq.gruen_poly_deg_3(boolean_endpoint, leading, claim, || boolean_endpoint)
            }
            Self::Linear(recovery) => Ok(recovery.gruen_poly_deg_3(at_zero, leading, claim)),
            Self::Singular => eq.gruen_poly_deg_3(at_zero, leading, claim, || at_one),
        }
        .map_err(|actual| SumcheckError::RoundCheckFailed {
            round,
            expected: claim,
            actual,
        })
    }
}

/// Degree-three cycle sum-check of the mirror test over at most
/// [`MAX_MIRROR_CHUNKS`] chunks, with digit ranges enforced by [`MirrorDigits`].
pub struct ChunkMirrorCore {
    columns: LazyFoldedRa<F128, MirrorDigits>,
    first_round: Option<FirstRound>,
    mu: Vec<F128>,
    prefix_cycles: usize,
    boolean_endpoint: F128,
    eq: GruenSplitEqPolynomial<F128>,
    memory_policy: RetainedMemoryPolicy,
    log_t: usize,
    state: State,
}

impl ChunkMirrorCore {
    /// `points[c]` is chunk `c`'s mirror point `a_c`, `mu[c]` its coefficient,
    /// and `r_3` the cycle point of the equality weight.
    pub fn new(
        mut digits: MirrorDigits,
        points: &[Vec<F128>],
        mu: Vec<F128>,
        r_3: &[F128],
    ) -> Result<Self, ChunkMirrorError> {
        let chunks = digits.chunks();
        for (what, actual) in [("chunk points", points.len()), ("coefficients", mu.len())] {
            if actual != chunks {
                return Err(ChunkMirrorError::Count {
                    what,
                    expected: chunks,
                    actual,
                });
            }
        }
        for (chunk, (point, &expected)) in points.iter().zip(digits.widths()).enumerate() {
            if point.len() != expected {
                return Err(ChunkMirrorError::PointLength {
                    chunk,
                    expected,
                    actual: point.len(),
                });
            }
        }
        let log_t = digits.cycles.ilog2() as usize;
        if r_3.len() != log_t {
            return Err(ChunkMirrorError::CyclePoint {
                expected: log_t,
                actual: r_3.len(),
            });
        }
        let tables: Vec<_> = points.iter().map(|point| eq_table(point, None)).collect();
        let boolean_endpoint = boolean_endpoint(tables.iter(), &mu);
        let first_round = FirstRound::new(tables.iter(), &mu, digits.cycles);
        digits.detect_constant_suffix();
        let prefix_cycles = digits.prefix_cycles;
        // Both columns of a chunk read `eq(a_c, ·)`; the mirror column reads it
        // at the complemented digit, which is `eq(1 + a_c, ·)` at the digit.
        let columns = tables
            .into_iter()
            .flat_map(|table| [table.clone(), table])
            .collect();
        Ok(Self {
            columns: LazyFoldedRa::try_new(columns, digits)?,
            first_round,
            mu,
            prefix_cycles,
            boolean_endpoint,
            eq: split_eq(r_3, None)?,
            memory_policy: RetainedMemoryPolicy::Purge,
            log_t,
            state: State::Round(0),
        })
    }

    /// Choose the allocator policy at this family's lazy-to-dense transition.
    pub fn with_memory_policy(mut self, policy: RetainedMemoryPolicy) -> Self {
        self.memory_policy = policy;
        self
    }

    /// Returns `(eq(r_3, r'), [A_c(a_c, r')], [A_c(1 + a_c, r')])` after the last
    /// challenge is bound. Earlier calls return `Unfinished`.
    pub fn final_values(&self) -> Result<(F128, Vec<F128>, Vec<F128>), ChunkMirrorError> {
        let State::Finished { eq, values } = &self.state else {
            return Err(ChunkMirrorError::Unfinished);
        };
        let (chunks, flips) = values
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| (pair[0], pair[1]))
            .unzip();
        Ok((*eq, chunks, flips))
    }

    /// Two regular coefficients, or those coefficients and `q(1)` for a singular round.
    fn inner_sums<const SUMS: usize>(
        &self,
        round: usize,
    ) -> Result<[F128; SUMS], ChunkMirrorError> {
        let mu = &self.mu;
        let inner = self.eq.e_in_current();
        let outer = self.eq.e_out_current();
        let prefix_pairs = self.prefix_cycles.div_ceil(1 << (round + 1));
        let prefix_blocks = prefix_pairs.div_ceil(inner.len());
        let polys = 2 * mu.len();
        let grouped = match &self.columns {
            LazyFoldedRa::Lazy(branches) if branches.width() >= 4 => {
                let source = branches.source();
                let tables = GroupedBranchTables::build(
                    branches.tables(),
                    branches.width(),
                    2 * prefix_pairs,
                    None,
                    false,
                    |col| source.packed_complement_mask(col),
                );
                tables.any_paired().then_some((source, tables))
            }
            _ => None,
        };
        let columns = self
            .columns
            .round_reader(2 * inner.len() * outer.len(), polys)?;
        let mut sums = outer[..prefix_blocks]
            .par_iter()
            .enumerate()
            .map(|(block, &outer)| {
                let mut sums = [F128Accumulator::default(); SUMS];
                let mut values = [(ZERO, ZERO); 2 * MAX_MIRROR_CHUNKS];
                let mut cache = [(ZERO, ZERO, ZERO); MAX_MIRROR_CHUNKS];
                let mut run_value = ZERO;
                let mut run_weight = F128Accumulator::default();
                let mut run_active = false;
                let start = block * inner.len();
                let count = (prefix_pairs - start).min(inner.len());
                for (offset, &weight) in inner[..count].iter().enumerate() {
                    let pair_row = start + offset;
                    if let Some((source, grouped)) = &grouped {
                        source.gather_grouped_pairs(grouped, pair_row, &mut values[..polys]);
                    } else {
                        columns.lo_hi_all(pair_row, &mut values[..polys]);
                    }
                    let mut row = [F128Accumulator::default(); SUMS];
                    let mut const_sum = ZERO;
                    let mut any_varying = false;
                    for (slot, (pair, &coefficient)) in values[..polys]
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .zip(mu)
                        .enumerate()
                    {
                        if coefficient == ZERO {
                            continue;
                        }
                        let ((a_lo, a_hi), (b_lo, b_hi)) = (pair[0], pair[1]);
                        if a_lo == a_hi {
                            if b_lo == b_hi {
                                let cached = &mut cache[slot];
                                if cached.0 != a_lo || cached.1 != b_lo {
                                    *cached = (a_lo, b_lo, coefficient * (a_lo * b_lo));
                                }
                                const_sum += cached.2;
                            } else {
                                any_varying = true;
                                row[0].fmadd(a_lo * b_lo, coefficient);
                                if SUMS == 3 {
                                    row[2].fmadd(a_hi * b_hi, coefficient);
                                }
                            }
                        } else {
                            any_varying = true;
                            row[0].fmadd(a_lo * b_lo, coefficient);
                            if b_lo != b_hi {
                                row[1].fmadd((a_lo + a_hi) * (b_lo + b_hi), coefficient);
                            }
                            if SUMS == 3 {
                                row[2].fmadd(a_hi * b_hi, coefficient);
                            }
                        }
                    }
                    if !any_varying {
                        if run_active && run_value == const_sum {
                            run_weight.add(weight);
                        } else {
                            if run_active {
                                let w = std::mem::take(&mut run_weight).reduce();
                                sums[0].fmadd(run_value, w);
                                if SUMS == 3 {
                                    sums[2].fmadd(run_value, w);
                                }
                            }
                            run_value = const_sum;
                            run_weight = F128Accumulator::default();
                            run_weight.add(weight);
                            run_active = true;
                        }
                    } else {
                        sums[0].fmadd(row[0].reduce() + const_sum, weight);
                        sums[1].fmadd(row[1].reduce(), weight);
                        if SUMS == 3 {
                            sums[2].fmadd(row[2].reduce() + const_sum, weight);
                        }
                    }
                }
                if run_active {
                    let w = run_weight.reduce();
                    sums[0].fmadd(run_value, w);
                    if SUMS == 3 {
                        sums[2].fmadd(run_value, w);
                    }
                }
                sums.map(|sum| sum.reduce() * outer)
            })
            .reduce(
                || [ZERO; SUMS],
                |left, right| std::array::from_fn(|i| left[i] + right[i]),
            );
        if prefix_pairs < inner.len() * outer.len() {
            let endpoint = self.eq.suffix_weight(prefix_pairs) * self.boolean_endpoint;
            sums[0] += endpoint;
            if SUMS == 3 {
                sums[2] += endpoint;
            }
        }
        Ok(sums)
    }
}

impl ProveRounds<F128> for ChunkMirrorCore {
    fn num_rounds(&self) -> usize {
        self.log_t
    }

    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        let State::Round(expected) = self.state else {
            return Err(SumcheckError::WrongNumberOfRounds {
                expected: self.log_t,
                got: round,
            });
        };
        if expected != round {
            return Err(SumcheckError::WrongNumberOfRounds {
                expected,
                got: round,
            });
        }
        if (round == 0) != bind.is_none() {
            return Err(SumcheckError::MissingEvaluationSource {
                kind: "mirror previous challenge",
            });
        }
        self.state = State::Failed;
        if let Some(r) = bind {
            bind_lazy_row_major(&mut self.columns, r, self.memory_policy)
                .map_err(ChunkMirrorError::from)
                .map_err(SumcheckError::backend)?;
            bind_eq(&mut self.eq, r)?;
        }
        let first = self.first_round.is_some() && self.columns.source().is_some();
        let mode = MirrorRound::of(&self.eq, first)?;
        let zero = F128::from_raw(0);
        let sums = match mode {
            MirrorRound::Zero => [zero; 3],
            MirrorRound::First => match (self.first_round.take(), self.columns.source()) {
                (Some(first), Some(digits)) => [zero, first.leading(digits, &self.eq), zero],
                _ => [zero; 3],
            },
            MirrorRound::Linear(_) => {
                let [at_zero, leading] = self
                    .inner_sums::<2>(round)
                    .map_err(SumcheckError::backend)?;
                [at_zero, leading, zero]
            }
            MirrorRound::Singular => self
                .inner_sums::<3>(round)
                .map_err(SumcheckError::backend)?,
        };
        let message = mode.message(&self.eq, sums, self.boolean_endpoint, previous_claim, round)?;
        self.state = if round + 1 == self.log_t {
            State::LastBind
        } else {
            State::Round(round + 1)
        };
        Ok(message)
    }

    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        if !matches!(self.state, State::LastBind) {
            self.state = State::Failed;
            return Err(SumcheckError::MissingEvaluationSource {
                kind: "mirror final challenge",
            });
        }
        self.state = State::Failed;
        self.columns
            .bind_with_memory_policy(bind, self.memory_policy)
            .map_err(ChunkMirrorError::from)
            .map_err(SumcheckError::backend)?;
        bind_eq(&mut self.eq, bind)?;
        self.state = State::Finished {
            eq: self.eq.current_scalar(),
            values: self
                .columns
                .final_values()
                .map_err(LazyRaError::from)
                .map_err(ChunkMirrorError::from)
                .map_err(SumcheckError::backend)?,
        };
        Ok(())
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "fixture failures fail their test")]
mod tests;
