//! Lease-aware arithmetic over shared low-first fold and packed-row plans.

use binary_jolt_arith::fill_subset_sums_with;
use binary_jolt_integer::{
    LazyKernel, LazyOps, LazyResidue, ProductSum, ProofPrime, Reduction, Residue, ResidueSum,
};
use binary_jolt_kernels::fold::fold_adjacent;
use rayon::prelude::*;

use super::ProverError;
use crate::bitz::witness::PackedRows;

/// Appends a new highest coordinate `r` to the eq table `table`:
/// `table[t] (1 - r)` at `t`, `table[t] r` at `t + len`.
pub(super) fn extend_eq<'q>(fq: &ProofPrime<'q>, table: &mut Vec<Residue<'q>>, r: Residue<'q>) {
    let len = table.len();
    table.resize(2 * len, fq.zero());
    let (low, high) = table.split_at_mut(len);
    fq.run_lazy(ExtendEq { low, high, r });
}

struct ExtendEq<'a, 'q> {
    low: &'a mut [Residue<'q>],
    high: &'a mut [Residue<'q>],
    r: Residue<'q>,
}

impl<'q> LazyKernel<'q> for ExtendEq<'_, 'q> {
    type Output = ();

    fn run<K: Reduction>(self, ops: LazyOps<'q, K>) {
        let r = LazyResidue::from(self.r);
        let step = |(low, high): (&mut Residue<'q>, &mut Residue<'q>)| {
            let product = ops.mul((*low).into(), r);
            *high = ops.canonical(product);
            *low = ops.canonical(ops.sub((*low).into(), product));
        };
        if self.low.len() < 1024 {
            self.low.iter_mut().zip(self.high.iter_mut()).for_each(step);
        } else {
            self.low
                .par_iter_mut()
                .zip(self.high.par_iter_mut())
                .for_each(step);
        }
    }
}

/// Maximum inner table size for sumcheck rounds (512 residues, 8 KiB).
const SPLIT_EQ_IN_LOG_MAX: usize = 9;

/// Gruen split equality table representing `scale * eq(point, p)` as
/// `e_out[p >> in_log] * e_in[p & ((1 << in_log) - 1)]`.
///
/// Sumcheck uses an L1-sized inner table. Column sums use a larger tile
/// to amortize spreading their byte histograms over many records.
pub(super) struct SplitEq<'q> {
    e_in: Vec<Residue<'q>>,
    e_out: Vec<Residue<'q>>,
}

impl<'q> SplitEq<'q> {
    pub(super) fn empty() -> Self {
        Self {
            e_in: Vec::new(),
            e_out: Vec::new(),
        }
    }

    pub(super) fn new(fq: &ProofPrime<'q>, scale: Residue<'q>, point: &[Residue<'q>]) -> Self {
        let m = point.len();
        if m <= SPLIT_EQ_IN_LOG_MAX {
            return Self {
                e_in: eq_table(fq, scale, point),
                e_out: vec![fq.one()],
            };
        }
        let in_log = (m / 2).clamp(8, SPLIT_EQ_IN_LOG_MAX);
        Self {
            e_in: eq_table(fq, fq.one(), &point[..in_log]),
            e_out: eq_table(fq, scale, &point[in_log..]),
        }
    }

    /// Each complete column tile reuses the same low weights. Only the
    /// last tile can be short, and its missing rows belong to the dummy mass.
    pub(super) fn for_columns(
        fq: &ProofPrime<'q>,
        scale: Residue<'q>,
        point: &[Residue<'q>],
        live: usize,
    ) -> Self {
        if live <= 1 << 15 {
            return Self {
                e_in: eq_table_prefix(fq, scale, point, live),
                e_out: vec![fq.one()],
            };
        }
        let per_worker = live.div_ceil(rayon::current_num_threads());
        let low = (per_worker.ilog2() as usize).clamp(12, 15);
        let tiles = live.div_ceil(1 << low);
        Self {
            e_in: eq_table(fq, fq.one(), &point[..low]),
            e_out: eq_table_prefix(fq, scale, &point[low..], tiles),
        }
    }

    #[cfg(test)]
    pub(super) fn from_flat(fq: &ProofPrime<'q>, weights: Vec<Residue<'q>>) -> Self {
        if weights.is_empty() {
            Self::empty()
        } else {
            Self {
                e_in: weights,
                e_out: vec![fq.one()],
            }
        }
    }

    pub(super) fn len(&self) -> usize {
        self.e_in.len() * self.e_out.len()
    }

    pub(super) fn is_empty(&self) -> bool {
        self.e_in.is_empty() || self.e_out.is_empty()
    }

    pub(super) fn e_in(&self) -> &[Residue<'q>] {
        &self.e_in
    }

    pub(super) fn e_out(&self) -> &[Residue<'q>] {
        &self.e_out
    }

    /// Sums adjacent equality weights over their lowest coordinate. When `e_in`
    /// collapses to `[1]`, promotes `e_out` into `e_in` so `e_in.len() >= 2`
    /// whenever `self.len() >= 2`.
    pub(super) fn halve(&mut self, fq: &ProofPrime<'q>) -> Result<(), ProverError> {
        if self.e_in.len() >= 2 {
            halve(fq, &mut self.e_in)?;
            if self.e_in.len() == 1 && self.e_out.len() > 1 {
                std::mem::swap(&mut self.e_in, &mut self.e_out);
            }
        } else {
            self.e_in.clear();
            self.e_out.clear();
        }
        Ok(())
    }
}

/// `scale * eq(point, t)` for `0 <= t < live`, avoiding allocation and work on
/// the unused suffix `live..2^point.len()`.
pub(super) fn eq_table_prefix<'q>(
    fq: &ProofPrime<'q>,
    scale: Residue<'q>,
    point: &[Residue<'q>],
    live: usize,
) -> Vec<Residue<'q>> {
    if live == 0 {
        return Vec::new();
    }
    let used = live.next_power_of_two().trailing_zeros() as usize;
    let scaled = fq.mul(scale, eq_zeros(fq, &point[used..]));
    if used == 0 {
        return vec![scaled];
    }
    let mut table = eq_table(fq, scaled, &point[..used - 1]);
    let low_len = table.len();
    table.resize(live, fq.zero());
    let (low, high) = table.split_at_mut(low_len);
    fq.run_lazy(ExtendEqPrefix {
        low,
        high,
        r: point[used - 1],
        one_minus_r: fq.sub(fq.one(), point[used - 1]),
    });
    table
}

struct ExtendEqPrefix<'a, 'q> {
    low: &'a mut [Residue<'q>],
    high: &'a mut [Residue<'q>],
    r: Residue<'q>,
    one_minus_r: Residue<'q>,
}

impl<'q> LazyKernel<'q> for ExtendEqPrefix<'_, 'q> {
    type Output = ();

    fn run<K: Reduction>(self, ops: LazyOps<'q, K>) {
        let r = LazyResidue::from(self.r);
        let one_minus_r = LazyResidue::from(self.one_minus_r);
        let (low_paired, low_tail) = self.low.split_at_mut(self.high.len());
        let step_pair = |(low, high): (&mut Residue<'q>, &mut Residue<'q>)| {
            let product = ops.mul((*low).into(), r);
            *high = ops.canonical(product);
            *low = ops.canonical(ops.sub((*low).into(), product));
        };
        let step_tail = |low: &mut Residue<'q>| {
            *low = ops.canonical(ops.mul((*low).into(), one_minus_r));
        };
        if low_paired.len() < 1024 {
            low_paired
                .iter_mut()
                .zip(self.high.iter_mut())
                .for_each(step_pair);
        } else {
            low_paired
                .par_iter_mut()
                .zip(self.high.par_iter_mut())
                .for_each(step_pair);
        }
        if low_tail.len() < 1024 {
            low_tail.iter_mut().for_each(step_tail);
        } else {
            low_tail.par_iter_mut().for_each(step_tail);
        }
    }
}

/// `scale * eq(point, t)` for every `t`, coordinate 0 lowest.
pub(super) fn eq_table<'q>(
    fq: &ProofPrime<'q>,
    scale: Residue<'q>,
    point: &[Residue<'q>],
) -> Vec<Residue<'q>> {
    let mut table = Vec::with_capacity(1 << point.len());
    table.push(scale);
    for &coordinate in point {
        extend_eq(fq, &mut table, coordinate);
    }
    table
}

/// Binds the lowest variable in disjoint chunk prefixes, retaining capacity.
pub(super) fn fold<'q>(
    fq: &ProofPrime<'q>,
    table: &mut Vec<Residue<'q>>,
    r: Residue<'q>,
) -> Result<(), ProverError> {
    fq.run_lazy(Fold { table, r })
}

struct Fold<'a, 'q> {
    table: &'a mut Vec<Residue<'q>>,
    r: Residue<'q>,
}

impl<'q> LazyKernel<'q> for Fold<'_, 'q> {
    type Output = Result<(), ProverError>;

    fn run<K: Reduction>(self, ops: LazyOps<'q, K>) -> Self::Output {
        let r = LazyResidue::from(self.r);
        fold_adjacent(self.table, |even, odd| {
            ops.canonical(ops.fold(r, even.into(), odd.into()))
        })
        .map_err(ProverError::from)
    }
}

/// Sums adjacent equality weights over their lowest coordinate. The final
/// one-entry weight table is consumed with its block's terminal values.
pub(super) fn halve<'q>(
    fq: &ProofPrime<'q>,
    table: &mut Vec<Residue<'q>>,
) -> Result<(), ProverError> {
    if table.len() < 2 {
        table.clear();
        return Ok(());
    }
    fold_adjacent(table, |even, odd| fq.add(even, odd)).map_err(ProverError::from)
}

pub(super) fn eq_zeros<'q>(fq: &ProofPrime<'q>, coords: &[Residue<'q>]) -> Residue<'q> {
    let one = fq.one();
    coords
        .iter()
        .fold(one, |acc, &c| fq.mul(acc, fq.sub(one, c)))
}

pub(super) fn merge_product_sums<'q>(
    mut left: [ProductSum<'q>; 2],
    right: [ProductSum<'q>; 2],
) -> [ProductSum<'q>; 2] {
    for (left, right) in left.iter_mut().zip(right) {
        left.merge(right);
    }
    left
}

pub(super) fn fold_prefix<'q>(
    fq: &ProofPrime<'q>,
    prefix: &mut Vec<Residue<'q>>,
    scratch: &mut Vec<Residue<'q>>,
    tail: Residue<'q>,
    r: Residue<'q>,
) {
    let new_live = prefix.len().div_ceil(2);
    scratch.resize(new_live, fq.zero());
    fq.run_lazy(FoldPrefix {
        prefix,
        tail,
        out: scratch,
        r,
    });
    std::mem::swap(prefix, scratch);
}

struct FoldPrefix<'a, 'q> {
    prefix: &'a [Residue<'q>],
    tail: Residue<'q>,
    out: &'a mut [Residue<'q>],
    r: Residue<'q>,
}

impl<'q> LazyKernel<'q> for FoldPrefix<'_, 'q> {
    type Output = ();

    fn run<K: Reduction>(self, ops: LazyOps<'q, K>) {
        let r = LazyResidue::from(self.r);
        let prefix = self.prefix;
        let tail = self.tail;
        let step = |(i, slot): (usize, &mut Residue<'q>)| {
            let even = prefix[2 * i];
            let odd = prefix.get(2 * i + 1).copied().unwrap_or(tail);
            *slot = ops.canonical(ops.fold(r, even.into(), odd.into()));
        };
        if self.out.len() < 1024 {
            self.out.iter_mut().enumerate().for_each(step);
        } else {
            self.out.par_iter_mut().enumerate().for_each(step);
        }
    }
}

pub(super) fn fuse_dense_bind<'q>(
    fq: &ProofPrime<'q>,
    prefix: &[Residue<'q>],
    tail: Residue<'q>,
    high: &SplitEq<'q>,
    new_prefix: &mut [Residue<'q>],
    r: Residue<'q>,
) -> [ProductSum<'q>; 2] {
    fq.run_lazy(FuseDenseBind {
        fq: *fq,
        prefix,
        tail,
        high,
        new_prefix,
        r,
    })
}

struct FuseDenseBind<'a, 'q> {
    fq: ProofPrime<'q>,
    prefix: &'a [Residue<'q>],
    tail: Residue<'q>,
    high: &'a SplitEq<'q>,
    new_prefix: &'a mut [Residue<'q>],
    r: Residue<'q>,
}

impl<'q> LazyKernel<'q> for FuseDenseBind<'_, 'q> {
    type Output = [ProductSum<'q>; 2];

    fn run<K: Reduction>(self, ops: LazyOps<'q, K>) -> Self::Output {
        let fq = &self.fq;
        let r = LazyResidue::from(self.r);
        let prefix = self.prefix;
        let tail = self.tail;
        let e_in = self.high.e_in();
        let e_out = self.high.e_out();
        let in_len = e_in.len();
        let at = |i: usize| prefix.get(i).copied().unwrap_or(tail);
        if e_out.len() == 1 {
            let fold_chunk = |mut sums: [ProductSum<'q>; 2],
                              (q, out): (usize, &mut [Residue<'q>])| {
                let y0_lazy = ops.fold(r, at(4 * q).into(), at(4 * q + 1).into());
                let y0 = ops.canonical(y0_lazy);
                out[0] = y0;
                let y1_lazy = if out.len() == 2 {
                    let y1_lazy = ops.fold(r, at(4 * q + 2).into(), at(4 * q + 3).into());
                    out[1] = ops.canonical(y1_lazy);
                    y1_lazy
                } else {
                    tail.into()
                };
                let w = e_in[q];
                sums[0].add(w, y0);
                sums[1].add(w, ops.sub(y1_lazy, y0.into()));
                sums
            };
            let sums = if self.new_prefix.len() < 1024 {
                self.new_prefix
                    .chunks_mut(2)
                    .enumerate()
                    .fold([ProductSum::default(); 2], fold_chunk)
            } else {
                self.new_prefix
                    .par_chunks_mut(2)
                    .enumerate()
                    .fold(|| [ProductSum::default(); 2], fold_chunk)
                    .reduce(|| [ProductSum::default(); 2], merge_product_sums)
            };
            if e_out[0] == fq.one() {
                sums
            } else {
                let mut scaled = [ProductSum::default(); 2];
                for (dst, src) in scaled.iter_mut().zip(sums) {
                    dst.add(e_out[0], src.reduce(fq));
                }
                scaled
            }
        } else {
            self.new_prefix
                .par_chunks_mut(2 * in_len)
                .enumerate()
                .fold(
                    || [ProductSum::default(); 2],
                    |mut outer, (o, block_out)| {
                        let mut inner = [ProductSum::default(); 2];
                        let base_pair = o * in_len;
                        for (i, out) in block_out.chunks_mut(2).enumerate() {
                            let q = base_pair + i;
                            let y0_lazy = ops.fold(r, at(4 * q).into(), at(4 * q + 1).into());
                            let y0 = ops.canonical(y0_lazy);
                            out[0] = y0;
                            let y1_lazy = if out.len() == 2 {
                                let y1_lazy =
                                    ops.fold(r, at(4 * q + 2).into(), at(4 * q + 3).into());
                                out[1] = ops.canonical(y1_lazy);
                                y1_lazy
                            } else {
                                tail.into()
                            };
                            let w = e_in[i];
                            inner[0].add(w, y0);
                            inner[1].add(w, ops.sub(y1_lazy, y0.into()));
                        }
                        let w_out = e_out[o];
                        outer[0].add(w_out, inner[0].reduce(fq));
                        outer[1].add(w_out, inner[1].reduce(fq));
                        outer
                    },
                )
                .reduce(|| [ProductSum::default(); 2], merge_product_sums)
        }
    }
}

/// Evaluates `sum_p high[p] * (x0, x1 - x0)` over a dense piece's live prefix
/// using its L1d-resident [`SplitEq`].
pub(super) fn dense_prefix_sums<'q>(
    fq: &ProofPrime<'q>,
    prefix: &[Residue<'q>],
    tail: Residue<'q>,
    high: &SplitEq<'q>,
) -> [ProductSum<'q>; 2] {
    let e_in = high.e_in();
    let e_out = high.e_out();
    let in_len = e_in.len();
    if e_out.len() == 1 {
        let (complete, boundary) = prefix.as_chunks::<2>();
        let mut sums = if complete.len() < 512 {
            e_in.iter().zip(complete).fold(
                [ProductSum::default(); 2],
                |mut sums, (&h, &[x0, x1])| {
                    sums[0].add(h, x0);
                    sums[1].add(h, fq.sub(x1, x0));
                    sums
                },
            )
        } else {
            e_in.par_iter()
                .zip(complete)
                .fold(
                    || [ProductSum::default(); 2],
                    |mut sums, (&h, &[x0, x1])| {
                        sums[0].add(h, x0);
                        sums[1].add(h, fq.sub(x1, x0));
                        sums
                    },
                )
                .reduce(|| [ProductSum::default(); 2], merge_product_sums)
        };
        if let Some(&even) = boundary.first() {
            let h = e_in[complete.len()];
            sums[0].add(h, even);
            sums[1].add(h, fq.sub(tail, even));
        }
        if e_out[0] == fq.one() {
            sums
        } else {
            let mut scaled = [ProductSum::default(); 2];
            for (dst, src) in scaled.iter_mut().zip(sums) {
                dst.add(e_out[0], src.reduce(fq));
            }
            scaled
        }
    } else {
        prefix
            .par_chunks(2 * in_len)
            .enumerate()
            .fold(
                || [ProductSum::default(); 2],
                |mut outer, (o, block)| {
                    let mut inner = [ProductSum::default(); 2];
                    let (complete, boundary) = block.as_chunks::<2>();
                    for (&h, &[x0, x1]) in e_in.iter().zip(complete) {
                        inner[0].add(h, x0);
                        inner[1].add(h, fq.sub(x1, x0));
                    }
                    if let Some(&even) = boundary.first() {
                        let h = e_in[complete.len()];
                        inner[0].add(h, even);
                        inner[1].add(h, fq.sub(tail, even));
                    }
                    let w_out = e_out[o];
                    outer[0].add(w_out, inner[0].reduce(fq));
                    outer[1].add(w_out, inner[1].reduce(fq));
                    outer
                },
            )
            .reduce(|| [ProductSum::default(); 2], merge_product_sums)
    }
}

/// Per byte of a row, the sum of the bit weights over every byte pattern.
pub(super) type ByteTables<'q> = Vec<[Residue<'q>; 256]>;

/// Byte lookup tables for projecting packed rows: canonical `u128` sums when
/// `row_bytes * (q - 1) <= u128::MAX` guarantees overflow-free accumulation,
/// or Montgomery residues with deferred column reduction otherwise.
pub(super) enum RowTables<'q> {
    Bounded(Vec<[u128; 256]>),
    Wide(ByteTables<'q>),
}

pub(super) fn can_accumulate_u128(row_bytes: usize, q: u128) -> bool {
    u128::try_from(row_bytes)
        .ok()
        .and_then(|bytes| bytes.checked_mul(q - 1))
        .is_some()
}

/// [`ByteTables`] for weights indexed by bit position in a row.
pub(super) fn byte_tables<'q>(fq: &ProofPrime<'q>, weights: &[Residue<'q>]) -> ByteTables<'q> {
    weights
        .chunks(8)
        .map(|byte| {
            let mut table = [fq.zero(); 256];
            fill_subset_sums_with(&mut table, byte, fq.zero(), |left, right| {
                fq.add(left, right)
            });
            table
        })
        .collect()
}

impl<'q> RowTables<'q> {
    pub(super) fn new(fq: &ProofPrime<'q>, weights: &[Residue<'q>]) -> Self {
        let q = fq.modulus().value();
        let row_bytes = weights.len().div_ceil(8);
        if can_accumulate_u128(row_bytes, q) {
            let canonical: Vec<u128> = weights.iter().map(|&w| fq.to_canonical(w)).collect();
            let tables = canonical
                .chunks(8)
                .map(|byte| {
                    let mut table = [0u128; 256];
                    fill_subset_sums_with(&mut table, byte, 0u128, |left, right| {
                        let (sum, overflow) = left.overflowing_add(right);
                        if overflow || sum >= q {
                            sum.wrapping_sub(q)
                        } else {
                            sum
                        }
                    });
                    table
                })
                .collect();
            Self::Bounded(tables)
        } else {
            Self::Wide(byte_tables(fq, weights))
        }
    }

    pub(super) fn project_rows(
        &self,
        fq: &ProofPrime<'q>,
        rows: &PackedRows<'_>,
    ) -> (Vec<Residue<'q>>, Residue<'q>) {
        let prefix = match self {
            Self::Bounded(tables) => fq.run_lazy(ProjectBounded {
                rows,
                tables,
                radix: fq.radix(),
            }),
            Self::Wide(tables) => rows
                .indices()
                .map(|row| {
                    let mut sum = ResidueSum::default();
                    for (byte, table) in tables.iter().enumerate() {
                        sum.add(table[usize::from(rows.byte(row, byte))]);
                    }
                    sum.reduce(fq)
                })
                .collect(),
        };
        (prefix, self.project_dummy(fq, rows))
    }

    pub(super) fn project_dummy(&self, fq: &ProofPrime<'q>, rows: &PackedRows<'_>) -> Residue<'q> {
        match self {
            Self::Bounded(tables) => {
                let mut sum = 0u128;
                for (byte, table) in tables.iter().enumerate() {
                    sum += table[usize::from(rows.dummy_byte(byte))];
                }
                fq.reduce_u128(sum)
            }
            Self::Wide(tables) => {
                let mut dummy = ResidueSum::default();
                for (byte, table) in tables.iter().enumerate() {
                    dummy.add(table[usize::from(rows.dummy_byte(byte))]);
                }
                dummy.reduce(fq)
            }
        }
    }
}

struct ProjectBounded<'a, 'x, 'q> {
    rows: &'a PackedRows<'x>,
    tables: &'a [[u128; 256]],
    radix: Residue<'q>,
}

impl<'q> LazyKernel<'q> for ProjectBounded<'_, '_, 'q> {
    type Output = Vec<Residue<'q>>;

    fn run<K: Reduction>(self, ops: LazyOps<'q, K>) -> Self::Output {
        let radix = LazyResidue::from(self.radix);
        let tables = self.tables;
        let rows = self.rows;
        let (chunks, _) = tables.as_chunks::<8>();
        rows.indices()
            .map(|row| {
                let mut sum = 0u128;
                if let Some(words) = rows.row_words(row).filter(|w| w.len() * 8 == tables.len()) {
                    for (&word, chunk) in words.iter().zip(chunks) {
                        if let Ok(byte) = u8::try_from(word) {
                            sum += chunk[0][usize::from(byte)];
                            continue;
                        }
                        let bytes = word.to_le_bytes();
                        sum += chunk[0][usize::from(bytes[0])]
                            + chunk[1][usize::from(bytes[1])]
                            + chunk[2][usize::from(bytes[2])]
                            + chunk[3][usize::from(bytes[3])]
                            + chunk[4][usize::from(bytes[4])]
                            + chunk[5][usize::from(bytes[5])]
                            + chunk[6][usize::from(bytes[6])]
                            + chunk[7][usize::from(bytes[7])];
                    }
                } else {
                    for (byte, table) in tables.iter().enumerate() {
                        sum += table[usize::from(rows.byte(row, byte))];
                    }
                }
                ops.canonical(ops.mul_unscaled(radix, sum))
            })
            .collect()
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "the fixtures use valid moduli and fold geometry"
)]
mod tests {
    use super::{eq_table, eq_table_prefix, fold, halve, SplitEq};
    use binary_jolt_integer::{Modulus, Residue};

    // keep: (c) SplitEq and eq_table_prefix match flat eq_table across all halvings and edge lengths
    #[test]
    fn split_eq_and_prefix_match_flat_eq_table() {
        for q in [(18_014_398_509_481_932 << 64) | 1, (1 << 118) - 5] {
            Modulus::new(q)
                .unwrap()
                .with_lease(|fq| {
                    fq.lease_pool(2).unwrap().install(|| {
                        let scale = fq.from_u64(19);
                        for m in [0usize, 1, 2, 3, 4, 7, 10] {
                            let point: Vec<_> = (0..m)
                                .map(|i| fq.reduce_u128(q - 3 - 17 * i as u128))
                                .collect();
                            let mut flat = eq_table(&fq, scale, &point);
                            let mut split = SplitEq::new(&fq, scale, &point);
                            for _ in 0..=m {
                                assert_eq!(split.len(), flat.len());
                                let in_len = split.e_in().len();
                                for (idx, &expected) in flat.iter().enumerate() {
                                    let actual = fq.mul(
                                        split.e_out()[idx / in_len],
                                        split.e_in()[idx % in_len],
                                    );
                                    assert_eq!(
                                        actual,
                                        expected,
                                        "m={m} len={} idx={idx}",
                                        flat.len()
                                    );
                                }
                                halve(&fq, &mut flat).unwrap();
                                split.halve(&fq).unwrap();
                            }
                            assert!(split.is_empty());
                            assert_eq!(flat, [] as [Residue<'_>; 0]);
                        }
                        let point: Vec<_> = (0..6).map(|i| fq.from_u64(5 + 3 * i)).collect();
                        let full = eq_table(&fq, scale, &point);
                        for live in [0, 1, 2, 3, 5, 8, 9, 16, 17, 33, 64] {
                            assert_eq!(
                                eq_table_prefix(&fq, scale, &point, live),
                                full[..live],
                                "live={live}"
                            );
                        }
                    });
                })
                .unwrap();
        }
    }

    #[test]
    fn lazy_in_place_folds_equal_multilinear_evaluation_at_modulus_edges() {
        for q in [(1 << 118) - 5, u128::MAX - 158] {
            Modulus::new(q)
                .unwrap()
                .with_lease(|fq| {
                    fq.lease_pool(2).unwrap().install(|| {
                        let point = [fq.zero(), fq.one(), fq.reduce_u128(q - 1), fq.from_u64(7)];
                        for length in [2, 8, 8192] {
                            let original: Vec<_> = (0..length)
                                .map(|index| fq.reduce_u128(q - 1 - index as u128))
                                .collect();
                            for &r in &point {
                                let mut table = original.clone();
                                let capacity = table.capacity();
                                fold(&fq, &mut table, r).unwrap();
                                assert_eq!(table.capacity(), capacity);
                                for (&actual, pair) in table.iter().zip(original.as_chunks::<2>().0)
                                {
                                    let expected = fq.add(
                                        fq.mul(fq.sub(fq.one(), r), pair[0]),
                                        fq.mul(r, pair[1]),
                                    );
                                    assert_eq!(actual, expected);
                                }
                            }
                        }
                        let mut equality = eq_table(&fq, fq.from_u64(3), &point);
                        let capacity = equality.capacity();
                        for remaining in (0..point.len()).rev() {
                            halve(&fq, &mut equality).unwrap();
                            assert_eq!(
                                equality,
                                eq_table(&fq, fq.from_u64(3), &point[point.len() - remaining..])
                            );
                            assert_eq!(equality.capacity(), capacity);
                        }
                        halve(&fq, &mut equality).unwrap();
                        assert_eq!(equality, [] as [Residue<'_>; 0]);
                    });
                })
                .unwrap();
        }
    }
}
