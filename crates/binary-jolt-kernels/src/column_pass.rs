use crate::packed::buckets::{BucketPlacement, ByteBuckets};
use crate::packed::pool::ScratchPool;
use crate::par::CycleChunks;
use crate::round::eq::eq_table;
use binary_jolt_arith::{BitsRow, SHEET_COLUMNS};
use jolt_field::{Accumulator, F128Accumulator, F128};
use rayon::prelude::*;
use std::borrow::Borrow;
use thiserror::Error;

const ZERO: F128 = F128::from_raw(0);
const BUCKETS: usize = 32 * BucketPlacement::Byte.position_offset(1);
const NIBBLE_POSITIONS: usize = SHEET_COLUMNS / 4;

#[inline(always)]
fn nibble_bit_sums(b: &[F128; 16]) -> [F128; 4] {
    #[cfg(all(target_arch = "x86_64", not(feature = "binary-mul-count")))]
    if let Some(bits) = crate::simd::marginals(b) {
        return bits;
    }
    let mut t8 = [ZERO; 8];
    let mut s3 = b[8];
    for i in 1..8 {
        s3 += b[i + 8];
        t8[i] = b[i] + b[i + 8];
    }
    let s2 = t8[4] + t8[5] + t8[6] + t8[7];
    let t4_1 = t8[1] + t8[5];
    let t4_2 = t8[2] + t8[6];
    let t4_3 = t8[3] + t8[7];
    [t4_1 + t4_3, t4_2 + t4_3, s2, s3]
}

/// Rejected packed-row dimensions or cycle-point length.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ColumnPassError {
    /// The rows must span a nonempty Boolean cube.
    #[error("row count {rows} is not a positive power of two")]
    Rows { rows: usize },
    /// Coordinate `i` belongs to bit `i` of the cycle index.
    #[error("cycle point has {actual} coordinates, expected {expected}")]
    PointLength { expected: usize, actual: usize },
    /// The evaluated rows must match the geometry checked by the plan.
    #[error("row count {actual} differs from planned count {expected}")]
    RowsMismatch { expected: usize, actual: usize },
    /// A nonzero sparse word must belong to one of the planned packed rows.
    #[error("nonzero word index {index} is outside {rows} packed rows")]
    WordIndex { index: u64, rows: usize },
}

/// Checked cycle geometry and split equality weights reusable across packed-row passes.
///
/// Only the two half equality tables are retained; evaluation borrows packed rows
/// and releases its byte-bucket scratch before returning.
/// Cycle `j` has weight `low[j % low.len()] * high[j / low.len()]`.
pub struct ColumnPassPlan {
    rows: usize,
    chunks: CycleChunks,
    low: Vec<F128>,
    high: Vec<F128>,
}

impl ColumnPassPlan {
    /// Require a nonempty Boolean cube and one low-first coordinate per cycle bit.
    #[expect(
        clippy::expect_used,
        reason = "a power-of-two row count gives representable geometry and the point length is checked"
    )]
    pub fn new(rows: usize, point: &[F128]) -> Result<Self, ColumnPassError> {
        if !rows.is_power_of_two() {
            return Err(ColumnPassError::Rows { rows });
        }
        let expected = rows.ilog2() as usize;
        if point.len() != expected {
            return Err(ColumnPassError::PointLength {
                expected,
                actual: point.len(),
            });
        }
        let chunks = CycleChunks::new(expected, 0).expect("checked cycle exponent");
        let (low, high) = chunks.split_point(point).expect("checked cycle point");
        Ok(Self {
            rows,
            chunks,
            low: eq_table(low, None),
            high: eq_table(high, None),
        })
    }

    /// Exact number of packed rows accepted by `evaluate`.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Equality weights for the low half of the cycle index.
    pub fn low(&self) -> &[F128] {
        &self.low
    }

    /// Equality weights for the high half of the cycle index.
    pub fn high(&self) -> &[F128] {
        &self.high
    }

    /// Evaluate all packed columns at the checked point using block-factored L1D nibble buckets.
    pub fn evaluate(&self, rows: &[BitsRow]) -> Result<[F128; SHEET_COLUMNS], ColumnPassError> {
        if rows.len() != self.rows() {
            return Err(ColumnPassError::RowsMismatch {
                expected: self.rows(),
                actual: rows.len(),
            });
        }
        let block_len = self.chunks.block_len();
        let blocks_per_chunk = self.chunks.chunk_len() / block_len;
        let low = self.low();
        let totals = rows
            .par_chunks(self.chunks.chunk_len())
            .zip(self.high().par_chunks(blocks_per_chunk))
            .fold(
                || {
                    let buckets: Box<[[F128; 16]; NIBBLE_POSITIONS]> =
                        vec![[ZERO; 16]; NIBBLE_POSITIONS]
                            .into_boxed_slice()
                            .try_into()
                            .ok()
                            .unwrap_or_else(|| unreachable!());
                    let totals: Box<[F128Accumulator; SHEET_COLUMNS]> =
                        vec![F128Accumulator::default(); SHEET_COLUMNS]
                            .into_boxed_slice()
                            .try_into()
                            .ok()
                            .unwrap_or_else(|| unreachable!());
                    (buckets, totals)
                },
                |(mut buckets, mut totals), (chunk_rows, high)| {
                    for (block, &high) in chunk_rows.chunks_exact(block_len).zip(high) {
                        if high == ZERO {
                            continue;
                        }
                        if block[1..] == block[..block.len() - 1] {
                            // The low equality weights sum to one.
                            for (lane, &word) in block[0].iter().enumerate() {
                                let mut bits = word;
                                while bits != 0 {
                                    totals[64 * lane + bits.trailing_zeros() as usize].add(high);
                                    bits &= bits - 1;
                                }
                            }
                            continue;
                        }
                        buckets.fill([ZERO; 16]);
                        let mut sparse = [ZERO; SHEET_COLUMNS];
                        for (row, &low) in block.iter().zip(low) {
                            for (word_slot, &word) in row.iter().enumerate() {
                                if word == 0 {
                                    continue;
                                }
                                // One-hot digits need fewer updates by set bit than by nibble.
                                if word.count_ones() <= 6 {
                                    let mut bits = word;
                                    while bits != 0 {
                                        sparse[64 * word_slot + bits.trailing_zeros() as usize] +=
                                            low;
                                        bits &= bits - 1;
                                    }
                                    continue;
                                }
                                let base = word_slot * 16;
                                let lo = word as u32;
                                if lo != 0 {
                                    buckets[base][(lo & 0xf) as usize] += low;
                                    buckets[base + 1][((lo >> 4) & 0xf) as usize] += low;
                                    buckets[base + 2][((lo >> 8) & 0xf) as usize] += low;
                                    buckets[base + 3][((lo >> 12) & 0xf) as usize] += low;
                                    buckets[base + 4][((lo >> 16) & 0xf) as usize] += low;
                                    buckets[base + 5][((lo >> 20) & 0xf) as usize] += low;
                                    buckets[base + 6][((lo >> 24) & 0xf) as usize] += low;
                                    buckets[base + 7][(lo >> 28) as usize] += low;
                                }
                                let hi = (word >> 32) as u32;
                                if hi != 0 {
                                    buckets[base + 8][(hi & 0xf) as usize] += low;
                                    buckets[base + 9][((hi >> 4) & 0xf) as usize] += low;
                                    buckets[base + 10][((hi >> 8) & 0xf) as usize] += low;
                                    buckets[base + 11][((hi >> 12) & 0xf) as usize] += low;
                                    buckets[base + 12][((hi >> 16) & 0xf) as usize] += low;
                                    buckets[base + 13][((hi >> 20) & 0xf) as usize] += low;
                                    buckets[base + 14][((hi >> 24) & 0xf) as usize] += low;
                                    buckets[base + 15][(hi >> 28) as usize] += low;
                                }
                            }
                        }
                        for (nib, table) in buckets.iter().enumerate() {
                            let bits = nibble_bit_sums(table);
                            let base = nib * 4;
                            for (bit, sum) in bits.into_iter().enumerate() {
                                totals[base + bit].fmadd(high, sum + sparse[base + bit]);
                            }
                        }
                    }
                    (buckets, totals)
                },
            )
            .map(|(_, totals)| totals)
            .reduce(
                || {
                    vec![F128Accumulator::default(); SHEET_COLUMNS]
                        .into_boxed_slice()
                        .try_into()
                        .ok()
                        .unwrap_or_else(|| unreachable!())
                },
                |mut left, right| {
                    for (a, b) in left.iter_mut().zip(*right) {
                        a.merge(b);
                    }
                    left
                },
            );
        Ok((*totals).map(Accumulator::reduce))
    }

    /// Evaluate indexed words without constructing packed rows.
    ///
    /// Word index `i` selects lane `i & 3` of packed row `i >> 2`.
    /// Parts may be unordered and repeated indices accumulate by XOR.
    /// Every nonzero word must fit the plan; zero words are ignored even
    /// outside its domain. Scratch remains bounded by the Rayon worker count.
    pub fn evaluate_sparse(
        &self,
        parts: &[&[(u64, u64)]],
    ) -> Result<[F128; SHEET_COLUMNS], ColumnPassError> {
        let prepared = Prepared::new(self);
        prepared.pass_sparse(parts)?;
        Ok(read_columns(&mut prepared.merge()))
    }
}

struct Prepared<P> {
    plan: P,
    scratch: ScratchPool,
}

impl<P: Borrow<ColumnPassPlan> + Sync> Prepared<P> {
    #[expect(
        clippy::expect_used,
        reason = "the fixed 8224-element scratch length fits"
    )]
    fn new(plan: P) -> Self {
        Self {
            plan,
            scratch: ScratchPool::new(BUCKETS).expect("fixed scratch size"),
        }
    }

    #[expect(
        clippy::expect_used,
        reason = "each chunk holds one sequential loan in the current pool; the fixed scratch length contains whole byte positions"
    )]
    fn pass_sparse(&self, parts: &[&[(u64, u64)]]) -> Result<(), ColumnPassError> {
        let plan = self.plan.borrow();
        let block_len = plan.chunks.block_len();
        parts
            .par_iter()
            .flat_map(|part| part.par_chunks(plan.chunks.chunk_len()))
            .try_for_each(|entries| {
                let mut scratch = self.scratch.take().expect("one loan per worker");
                let buckets: &mut [F128; BUCKETS] = (&mut *scratch)
                    .try_into()
                    .expect("fixed 8224-element bucket layout");
                let mut previous = None;
                for &(index, word) in entries {
                    if word == 0 {
                        continue;
                    }
                    let row_index = usize::try_from(index >> 2)
                        .ok()
                        .filter(|&row| row < plan.rows())
                        .ok_or(ColumnPassError::WordIndex {
                            index,
                            rows: plan.rows(),
                        })?;
                    let e = match previous {
                        Some((row, e)) if row == row_index => e,
                        _ => {
                            let e = plan.low()[row_index & (block_len - 1)]
                                * plan.high()[row_index / block_len];
                            previous = Some((row_index, e));
                            e
                        }
                    };
                    let word_slot = (index & 3) as usize;
                    for (byte_slot, value) in word.to_le_bytes().into_iter().enumerate() {
                        if value == 0 {
                            continue;
                        }
                        let position = word_slot * 8 + byte_slot;
                        buckets[BucketPlacement::Byte.position_offset(position)
                            + usize::from(value)] += e;
                    }
                }
                Ok(())
            })
    }

    #[expect(
        clippy::expect_used,
        reason = "all chunk loans have returned before the exclusive scratch merge"
    )]
    fn merge(&self) -> Vec<F128> {
        self.scratch.merge().expect("no outstanding scratch loans")
    }
}

#[expect(
    clippy::expect_used,
    reason = "only the merged fixed 32-position scratch layout is passed to this private readout"
)]
fn read_columns(sums: &mut [F128]) -> [F128; SHEET_COLUMNS] {
    let mut columns = [F128::from_raw(0); SHEET_COLUMNS];
    for (position, out) in columns.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let base = BucketPlacement::Byte.position_offset(position);
        let buckets = sums[base..base + ByteBuckets::ENTRIES_PER_POSITION]
            .try_into()
            .expect("complete byte position");
        out.copy_from_slice(&ByteBuckets::position_bits(buckets));
    }
    columns
}

/// Return `C[y] = Σ_j eq(r, j) Bits[y, j]` for all 256 packed columns.
///
/// `rows` must have a positive power-of-two length and `r` exactly its base-two
/// logarithm in coordinates, low variable first. Both conditions are checked.
/// The pass borrows the rows and retains no scratch after returning. It uses
/// two half equality tables and at most 8,224 elements (128.5 KiB) of byte buckets
/// per Rayon worker, including 32 padding elements (512 bytes).
pub fn column_pass(rows: &[BitsRow], r: &[F128]) -> Result<[F128; SHEET_COLUMNS], ColumnPassError> {
    ColumnPassPlan::new(rows.len(), r)?.evaluate(rows)
}
