//! The bit query `v = sum_s W(s) x(s)` over the logical bits,
//! binding the bit-vector variables low to high.
//!
//! On rectangle `k` of block `c`, `W(offset_k + t + 2^j i) = R_c(i) D_k(t)`
//! with `R_c(i) = eq(rho, offset_c + i)`. A rectangle passes three phases.
//! While its bit variables bind, its share of every round is the share of
//! `sum_t D_k(t) Y_k(t)` with the column sums `Y_k(t) = sum_i R_c(i) x(i, t)`,
//! which one pass over the packed rows computes, so the rounds touch `2^j`
//! values instead of the rows. Then `W` remains dense over record slots.
//! The prover reads `x(r, i)` from live packed rows in a second pass and
//! stores one constant dummy value for the suffix. Once its last
//! variable binds, it is one point `(index, W, x)` that later rounds pair
//! with its neighbours. No table spans the whole bit vector.

use binary_jolt_integer::{ProductSum, ProofPrime, Residue, ResidueSum};
use binary_jolt_kernels::packed::BytePlan;
use binary_jolt_kernels::round::query::{QueryPhase, QueryRectangle};
use binary_jolt_kernels::round::recipe;
use binary_jolt_verifier::bitz::bridge::weights::dummy_mass;
use binary_jolt_verifier::bitz::piop::{
    block_weight, rectangle_coefficients, IntegerLayout, Rectangle,
};
#[cfg(feature = "test-utils")]
use jolt_sumcheck::ConstantTail;
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::mem::size_of;

use super::ops::{
    dense_prefix_sums, eq_zeros, fold_prefix, fuse_dense_bind, merge_product_sums, RowTables,
    SplitEq,
};
use super::zerocheck::PrimeRecipe;
use super::{extend_eq, fold, pairs, ProverError, QuadraticRounds};
use crate::bitz::witness::{PackedLogical, PackedRows};

/// Spans of the same class and bit range have identical D. Their Y columns
/// add before the bit rounds, while their record selectors stay separate.
struct BitFactor<'q> {
    coefficients: Vec<Residue<'q>>,
    columns: Vec<Residue<'q>>,
}

enum Phase<'q, 'x> {
    Packed {
        rows: PackedRows<'x>,
        factor: usize,
    },
    Dense {
        /// Bound bit values for live slots `0..prefix.len()`; slots
        /// `prefix.len()..len` share `tail`.
        prefix: Vec<Residue<'q>>,
        len: usize,
        tail: Residue<'q>,
        /// Unscaled `eq(rho[bound + 1 .. m], p)` where `2^m = live_0.next_power_of_two()`,
        /// held as an L1d-resident Gruen split equality table.
        high: SplitEq<'q>,
        /// `prod_{j = m..log_records} (1 - rho[j])`.
        suffix: Residue<'q>,
        /// Scalar times the equality prefix of all bound record variables.
        scale: Residue<'q>,
    },
    Dummy {
        scale: Residue<'q>,
        value: Residue<'q>,
    },
    Done,
}

struct Piece<'q, 'x> {
    block: usize,
    geometry: QueryRectangle,
    phase: Phase<'q, 'x>,
}

/// A finished part of the bit vector at the current level: its index and
/// `[W, x]`.
type Point<'q> = (u64, [Residue<'q>; 2]);

pub(super) struct BitQuery<'q, 'x> {
    fq: ProofPrime<'q>,
    rho: Vec<Residue<'q>>,
    record_scales: Vec<Residue<'q>>,
    factors: Vec<BitFactor<'q>>,
    bit_eq: Vec<Residue<'q>>,
    pieces: Vec<Piece<'q, 'x>>,
    /// Sorted by index.
    points: Vec<Point<'q>>,
    /// The buffer the points fold into.
    next_points: Vec<Point<'q>>,
    /// The buffer a table folds into, swapped for its old one.
    scratch: Vec<Residue<'q>>,
    bound: usize,
}

impl<'q, 'x> BitQuery<'q, 'x> {
    pub fn new(
        fq: ProofPrime<'q>,
        layout: &IntegerLayout,
        logical: &'x PackedLogical,
        rho: &[Residue<'q>],
        lambdas: &[Residue<'q>],
    ) -> Result<Self, ProverError> {
        if let Some(width) = layout.shared_width() {
            return Self::new_shared(fq, layout, logical, rho, lambdas, width);
        }
        let blocks: Vec<_> = layout
            .blocks()
            .iter()
            .map(|block| {
                (
                    block.records,
                    block.log_capacity,
                    block_weight(&fq, rho, block),
                )
            })
            .collect();
        let records: Vec<_> = blocks
            .iter()
            .map(|&(live, log_capacity, scale)| {
                SplitEq::for_columns(&fq, scale, &rho[..log_capacity], live as usize)
            })
            .collect();
        let tail_masses: Vec<_> = blocks
            .iter()
            .map(|&(live, log_capacity, scale)| {
                if live == 0 {
                    Ok(scale)
                } else if live == 1u64 << log_capacity {
                    Ok(fq.zero())
                } else {
                    dummy_mass(&rho[..log_capacity], live as usize)
                        .map(|mass| fq.mul(scale, mass))
                        .map_err(|_| ProverError::Shape)
                }
            })
            .collect::<Result<_, _>>()?;
        let mut groups = BTreeMap::new();
        let mut factors = Vec::new();
        let pieces = layout
            .rectangles()
            .iter()
            .map(|rectangle| {
                let rows = logical.rectangle(rectangle);
                let geometry = QueryRectangle::new(
                    rectangle.log_width,
                    rectangle.log_size,
                    rectangle.offset,
                    blocks[rectangle.block].0,
                )
                .ok_or(ProverError::Shape)?;
                let class = layout.blocks()[rectangle.block]
                    .kind
                    .catalog()
                    .ok_or(ProverError::Shape)?;
                let key = (class, rectangle.first_bit, rectangle.log_width);
                let factor = *groups.entry(key).or_insert_with(|| {
                    let index = factors.len();
                    factors.push(BitFactor {
                        coefficients: rectangle_coefficients(&fq, layout, rectangle, lambdas),
                        columns: vec![fq.zero(); geometry.width() as usize],
                    });
                    index
                });
                add_columns(
                    &fq,
                    &rows,
                    &records[rectangle.block],
                    &mut factors[factor].columns,
                    tail_masses[rectangle.block],
                )?;
                Ok(Piece {
                    block: rectangle.block,
                    geometry,
                    phase: Phase::Packed { rows, factor },
                })
            })
            .collect::<Result<_, ProverError>>()?;
        Self::with_pieces(
            fq,
            rho,
            blocks.into_iter().map(|(_, _, scale)| scale).collect(),
            factors,
            pieces,
        )
    }

    fn new_shared(
        fq: ProofPrime<'q>,
        layout: &IntegerLayout,
        logical: &'x PackedLogical,
        rho: &[Residue<'q>],
        lambdas: &[Residue<'q>],
        log_width: usize,
    ) -> Result<Self, ProverError> {
        let mut record_scales = Vec::new();
        let mut pieces = Vec::new();
        let mut factors = Vec::new();
        for (class, block) in layout.blocks().iter().enumerate() {
            let Some(opcode) = block.opcode() else {
                continue;
            };
            let template = Rectangle {
                block: class,
                first_bit: 0,
                log_width,
                log_size: log_width,
                offset: 0,
            };
            let factor = factors.len();
            let tiles = layout
                .shared_record_ranges()
                .filter(|(_, tile)| tile.opcode() == Some(opcode));
            for (_, tile) in tiles {
                let rectangle = Rectangle {
                    log_size: log_width + tile.log_capacity,
                    offset: tile.offset << log_width,
                    ..template
                };
                let geometry = QueryRectangle::new(
                    rectangle.log_width,
                    rectangle.log_size,
                    rectangle.offset,
                    tile.records,
                )
                .ok_or(ProverError::Shape)?;
                let scale = block_weight(&fq, rho, &tile);
                let equality = SplitEq::for_columns(
                    &fq,
                    scale,
                    &rho[..tile.log_capacity],
                    tile.records as usize,
                );
                let rows = logical.shared_rows(rectangle);
                if factor == factors.len() {
                    factors.push(BitFactor {
                        coefficients: rectangle_coefficients(&fq, layout, &template, lambdas),
                        columns: vec![fq.zero(); geometry.width() as usize],
                    });
                }
                add_columns(
                    &fq,
                    &rows,
                    &equality,
                    &mut factors[factor].columns,
                    fq.zero(),
                )?;
                pieces.push(Piece {
                    block: record_scales.len(),
                    geometry,
                    phase: Phase::Packed { rows, factor },
                });
                record_scales.push(scale);
            }
        }
        Self::with_pieces(fq, rho, record_scales, factors, pieces)
    }

    fn with_pieces(
        fq: ProofPrime<'q>,
        rho: &[Residue<'q>],
        record_scales: Vec<Residue<'q>>,
        factors: Vec<BitFactor<'q>>,
        pieces: Vec<Piece<'q, 'x>>,
    ) -> Result<Self, ProverError> {
        let mut query = Self {
            fq,
            rho: rho.to_vec(),
            record_scales,
            factors,
            bit_eq: vec![fq.one()],
            pieces,
            points: Vec::new(),
            next_points: Vec::new(),
            scratch: Vec::new(),
            bound: 0,
        };
        query.settle()?;
        Ok(query)
    }

    /// `u = x(r)`, once every variable is bound.
    pub fn value(&self) -> Residue<'q> {
        self.points
            .first()
            .map_or_else(|| self.fq.zero(), |&(_, [_, bit])| bit)
    }

    /// Moves every piece whose current phase has no variable left to its
    /// next phase.
    fn settle(&mut self) -> Result<(), ProverError> {
        let fq = &self.fq;
        let mut joined = false;
        let mut tables = None;
        for piece in &mut self.pieces {
            let placement = piece.geometry.phase(self.bound);
            if let Phase::Packed { rows, factor } = &piece.phase {
                if !matches!(placement, QueryPhase::Packed) {
                    let scalar = self.factors[*factor].coefficients[0];
                    let tables = tables.get_or_insert_with(|| RowTables::new(fq, &self.bit_eq));
                    let scale = fq.mul(scalar, self.record_scales[piece.block]);
                    piece.phase = if rows.live == 0 {
                        Phase::Dummy {
                            scale,
                            value: tables.project_dummy(fq, rows),
                        }
                    } else {
                        let log_records = rows.capacity.trailing_zeros() as usize;
                        let m = rows.live.next_power_of_two().trailing_zeros() as usize;
                        let high = if m > 0 {
                            SplitEq::new(fq, fq.one(), &self.rho[1..m])
                        } else {
                            SplitEq::empty()
                        };
                        let suffix = eq_zeros(fq, &self.rho[m..log_records]);
                        let (prefix, tail) = tables.project_rows(fq, rows);
                        Phase::Dense {
                            prefix,
                            len: rows.capacity,
                            tail,
                            high,
                            suffix,
                            scale,
                        }
                    };
                }
            }
            if let QueryPhase::Point { index } = placement {
                let point = match &piece.phase {
                    Phase::Dense {
                        prefix,
                        tail,
                        scale,
                        ..
                    } => [*scale, prefix.first().copied().unwrap_or(*tail)],
                    Phase::Dummy { scale, value } => [*scale, *value],
                    Phase::Done => continue,
                    Phase::Packed { .. } => return Err(ProverError::Shape),
                };
                self.points.push((index, point));
                piece.phase = Phase::Done;
                joined = true;
            }
        }
        if joined {
            self.points.sort_unstable_by_key(|&(index, _)| index);
        }
        Ok(())
    }

    /// `(sum W(0) x(0), sum dW dx)` for one piece at the current `self.bound`.
    fn piece_sums(&self, piece: &Piece<'q, 'x>) -> Result<[ProductSum<'q>; 2], ProverError> {
        let fq = &self.fq;
        match &piece.phase {
            Phase::Dense {
                prefix,
                len,
                tail,
                high,
                suffix,
                scale,
            } => {
                let QueryPhase::Dense {
                    bound,
                    log_records,
                    pairs: computed_pairs,
                } = piece.geometry.phase(self.bound)
                else {
                    return Err(ProverError::Shape);
                };
                let rho_b = self.rho[bound];
                let mut part = if !high.is_empty() {
                    let sums = dense_prefix_sums(fq, prefix, *tail, high);
                    scale_dense_sums(fq, sums, *scale, *suffix, rho_b)
                } else {
                    let pair_weight =
                        fq.mul(*scale, eq_zeros(fq, &self.rho[bound + 1..log_records]));
                    let w1 = fq.mul(pair_weight, rho_b);
                    let w0 = fq.sub(pair_weight, w1);
                    pair_sums(fq, [ProductSum::default(); 2], [w0, w1], [prefix[0], *tail])
                };
                if computed_pairs < *len / 2 {
                    add_tail_correction(
                        fq,
                        &mut part[0],
                        &self.rho[bound..log_records],
                        computed_pairs,
                        *scale,
                        *tail,
                    )?;
                }
                Ok(part)
            }
            Phase::Dummy { scale, value } => {
                let QueryPhase::Dense { bound, .. } = piece.geometry.phase(self.bound) else {
                    return Err(ProverError::Shape);
                };
                let correction = recipe::fq_query_tail_correction(
                    &PrimeRecipe(fq),
                    *scale,
                    self.rho[bound],
                    fq.one(),
                    *value,
                );
                let mut part = [ProductSum::default(); 2];
                part[0].add(correction.left, correction.right);
                Ok(part)
            }
            Phase::Packed { .. } | Phase::Done => Ok([ProductSum::default(); 2]),
        }
    }

    fn factor_and_point_sums(&self) -> [ProductSum<'q>; 2] {
        let fq = &self.fq;
        let mut sums = [ProductSum::default(); 2];
        for factor in &self.factors {
            if factor.coefficients.len() > 1 {
                let part = factor
                    .coefficients
                    .as_chunks::<2>()
                    .0
                    .par_iter()
                    .zip(factor.columns.as_chunks::<2>().0)
                    .fold(
                        || [ProductSum::default(); 2],
                        |sums, (&weights, &values)| pair_sums(fq, sums, weights, values),
                    )
                    .reduce(|| [ProductSum::default(); 2], merge);
                sums = merge(sums, part);
            }
        }
        let zero = [fq.zero(); 2];
        for (_, even, odd) in pairs(&self.points) {
            let ([w0, x0], [w1, x1]) = (*even.unwrap_or(&zero), *odd.unwrap_or(&zero));
            sums = pair_sums(fq, sums, [w0, w1], [x0, x1]);
        }
        sums
    }

    /// `(sum W(0) x(0), sum dW dx)` over this round's pairs.
    fn round_sums(&self) -> Result<[Residue<'q>; 2], ProverError> {
        let fq = &self.fq;
        let mut sums = self.factor_and_point_sums();
        for piece in &self.pieces {
            sums = merge(sums, self.piece_sums(piece)?);
        }
        Ok(sums.map(|sum| sum.reduce(fq)))
    }

    fn fold_factors_and_points(&mut self, r: Residue<'q>) -> Result<(), ProverError> {
        let fq = &self.fq;
        let mut packed = false;
        for factor in &mut self.factors {
            if factor.coefficients.len() > 1 {
                packed = true;
                fold(fq, &mut factor.coefficients, r)?;
                fold(fq, &mut factor.columns, r)?;
            }
        }
        if packed {
            extend_eq(fq, &mut self.bit_eq, r);
        }
        let zero = [fq.zero(); 2];
        self.next_points.clear();
        self.next_points
            .extend(pairs(&self.points).map(|(index, even, odd)| {
                let (low, high) = (even.unwrap_or(&zero), odd.unwrap_or(&zero));
                (
                    index,
                    [0, 1].map(|k| fq.add(low[k], fq.mul(r, fq.sub(high[k], low[k])))),
                )
            }));
        std::mem::swap(&mut self.points, &mut self.next_points);
        Ok(())
    }
}

impl<'q> QuadraticRounds<'q> for BitQuery<'q, '_> {
    /// `c0 = sum W(0) x(0)`, `c2 = sum dW dx`, and `c1` from the claim
    /// `p(0) + p(1) = 2 c0 + c1 + c2`.
    fn coefficients(
        &mut self,
        _round: usize,
        claim: Residue<'q>,
    ) -> Result<[Residue<'q>; 3], ProverError> {
        let fq = &self.fq;
        let [c0, c2] = self.round_sums()?;
        Ok(recipe::fq_query(&PrimeRecipe(fq), claim, [c0, c2]))
    }

    fn bind(&mut self, r: Residue<'q>) -> Result<(), ProverError> {
        let fq = &self.fq;
        let scratch = &mut self.scratch;
        for piece in &mut self.pieces {
            let QueryPhase::Dense { bound, .. } = piece.geometry.phase(self.bound) else {
                continue;
            };
            let eq_factor = recipe::fq_query_equality(&PrimeRecipe(fq), self.rho[bound], r);
            match &mut piece.phase {
                Phase::Dense {
                    prefix,
                    len,
                    tail,
                    high,
                    scale,
                    ..
                } => {
                    fold_prefix(fq, prefix, scratch, *tail, r);
                    *len /= 2;
                    high.halve(fq)?;
                    *scale = fq.mul(*scale, eq_factor);
                }
                Phase::Dummy { scale, .. } => {
                    *scale = fq.mul(*scale, eq_factor);
                }
                Phase::Packed { .. } | Phase::Done => {}
            }
        }
        self.fold_factors_and_points(r)?;
        self.bound += 1;
        self.settle()
    }

    /// Fuses binding `r` into dense pieces with accumulating the next round's
    /// sums directly from registers before settling remaining pieces.
    fn bind_and_coefficients(
        &mut self,
        r: Residue<'q>,
        _round: usize,
        claim: Residue<'q>,
    ) -> Result<[Residue<'q>; 3], ProverError> {
        let fq = self.fq;
        let mut sums = [ProductSum::default(); 2];
        let mut summed = vec![false; self.pieces.len()];
        for (piece_idx, piece) in self.pieces.iter_mut().enumerate() {
            let QueryPhase::Dense {
                bound, log_records, ..
            } = piece.geometry.phase(self.bound)
            else {
                continue;
            };
            let eq_factor = recipe::fq_query_equality(&PrimeRecipe(&fq), self.rho[bound], r);
            match &mut piece.phase {
                Phase::Dense {
                    prefix,
                    len,
                    tail,
                    high,
                    suffix,
                    scale,
                } => {
                    *scale = fq.mul(*scale, eq_factor);
                    let next_bound = bound + 1;
                    if next_bound < log_records && high.len() >= 2 {
                        let new_live = prefix.len().div_ceil(2);
                        let new_len = *len / 2;
                        high.halve(&fq)?;
                        self.scratch.resize(new_live, fq.zero());
                        let raw = fuse_dense_bind(&fq, prefix, *tail, high, &mut self.scratch, r);
                        std::mem::swap(prefix, &mut self.scratch);
                        *len = new_len;
                        let mut part =
                            scale_dense_sums(&fq, raw, *scale, *suffix, self.rho[next_bound]);
                        let new_pairs = new_live.div_ceil(2);
                        if new_pairs < new_len / 2 {
                            add_tail_correction(
                                &fq,
                                &mut part[0],
                                &self.rho[next_bound..log_records],
                                new_pairs,
                                *scale,
                                *tail,
                            )?;
                        }
                        sums = merge(sums, part);
                        summed[piece_idx] = true;
                    } else {
                        fold_prefix(&fq, prefix, &mut self.scratch, *tail, r);
                        *len /= 2;
                        high.halve(&fq)?;
                    }
                }
                Phase::Dummy { scale, .. } => {
                    *scale = fq.mul(*scale, eq_factor);
                }
                Phase::Packed { .. } | Phase::Done => {}
            }
        }
        self.fold_factors_and_points(r)?;
        self.bound += 1;
        self.settle()?;
        sums = merge(sums, self.factor_and_point_sums());
        for (piece, already) in self.pieces.iter().zip(summed) {
            if !already {
                sums = merge(sums, self.piece_sums(piece)?);
            }
        }
        let [c0, c2] = sums.map(|sum| sum.reduce(&fq));
        Ok(recipe::fq_query(&PrimeRecipe(&fq), claim, [c0, c2]))
    }
}

/// `Y(t) = sum_i R(i) x(i, t)` for the `width` bit positions `t` of a
/// rectangle with rows `x(i, .)` and record weights `R`, in one pass over the
/// rows: per byte position the records are summed by byte value, then each
/// sum is spread to its byte's set bits.
#[cfg(feature = "test-utils")]
pub(super) fn column_sums<'q>(
    fq: &ProofPrime<'q>,
    rows: &PackedRows<'_>,
    records: &SplitEq<'q>,
    width: usize,
    tail_mass: Residue<'q>,
) -> Result<Vec<Residue<'q>>, ProverError> {
    let mut columns = vec![fq.zero(); width];
    add_columns(fq, rows, records, &mut columns, tail_mass)?;
    Ok(columns)
}

fn add_columns<'q>(
    fq: &ProofPrime<'q>,
    rows: &PackedRows<'_>,
    records: &SplitEq<'q>,
    columns: &mut [Residue<'q>],
    tail_mass: Residue<'q>,
) -> Result<(), ProverError> {
    let plan = BytePlan::new(columns.len())?;
    if plan.row_bytes() != rows.row_bytes() {
        return Err(ProverError::Shape);
    }
    let row_bytes = plan.row_bytes();
    if rows.live < rows.capacity {
        for position in 0..row_bytes {
            let byte = rows.dummy_byte(position);
            for (bit, column) in columns.iter_mut().skip(8 * position).take(8).enumerate() {
                if byte >> bit & 1 == 1 {
                    *column = fq.add(*column, tail_mass);
                }
            }
        }
    }
    if rows.live == 0 {
        return Ok(());
    }
    let width = columns.len();
    let live = rows.live;

    let run_range = |start: usize, weights: &[Residue<'q>]| -> Vec<ResidueSum<'q>> {
        let mut out = vec![ResidueSum::default(); width];
        let mut buckets = vec![[ResidueSum::default(); 256]; row_bytes.min(COLUMN_TILE_BYTES)];
        for byte_start in (0..row_bytes).step_by(COLUMN_TILE_BYTES) {
            let tile_bytes = (row_bytes - byte_start).min(COLUMN_TILE_BYTES);
            if byte_start != 0 {
                for bucket in &mut buckets[..tile_bytes] {
                    bucket.fill(ResidueSum::default());
                }
            }
            if let Some(words) = rows.word_column(start, byte_start / COLUMN_TILE_BYTES) {
                let buckets = &mut buckets[..COLUMN_TILE_BYTES];
                for (word, &record) in words.zip(weights) {
                    if let Ok(byte) = u8::try_from(word) {
                        buckets[0][usize::from(byte)].add(record);
                    } else {
                        // Bucket zero contributes to no output bit.
                        for (bucket, byte) in buckets.iter_mut().zip(word.to_le_bytes()) {
                            bucket[usize::from(byte)].add(record);
                        }
                    }
                }
            } else {
                for (offset, &record) in weights.iter().enumerate() {
                    for (b, bucket) in buckets[..tile_bytes].iter_mut().enumerate() {
                        let byte = rows.byte(start + offset, byte_start + b);
                        if byte != 0 {
                            bucket[usize::from(byte)].add(record);
                        }
                    }
                }
            }
            for (b, bucket) in buckets[..tile_bytes].iter().enumerate() {
                let bit_start = 8 * (byte_start + b);
                let bit_end = (bit_start + 8).min(width);
                spread_byte_bucket(bucket, &mut out[bit_start..bit_end]);
            }
        }
        out
    };

    let totals = if live < 512 {
        run_range(0, &records.e_in()[..live])
    } else {
        let split = records.e_out().len() > 1;
        let chunk = if split {
            records.e_in().len()
        } else {
            live.div_ceil(rayon::current_num_threads()).max(256)
        };
        let workers = live.div_ceil(chunk);
        (0..workers)
            .into_par_iter()
            .map(|tile| {
                let start = tile * chunk;
                let end = (start + chunk).min(live);
                if !split {
                    return run_range(start, &records.e_in()[start..end]);
                }
                let mut sums = run_range(start, &records.e_in()[..end - start]);
                let scale = records.e_out()[tile];
                for sum in &mut sums {
                    let value = fq.mul(scale, sum.reduce(fq));
                    *sum = ResidueSum::default();
                    sum.add(value);
                }
                sums
            })
            .reduce(
                || vec![ResidueSum::default(); width],
                |mut left, right| {
                    for (left, right) in left.iter_mut().zip(right) {
                        left.merge(right);
                    }
                    left
                },
            )
    };

    for (column, sum) in columns.iter_mut().zip(totals) {
        *column = fq.add(*column, sum.reduce(fq));
    }
    Ok(())
}

/// Each pass reads a whole packed word per row. A worker needs at most
/// eight 256-entry histograms, including for the widest bigint classes.
const COLUMN_TILE_BYTES: usize = size_of::<u64>();

fn spread_byte_bucket<'q>(bucket: &[ResidueSum<'q>; 256], out: &mut [ResidueSum<'q>]) {
    let mut lo = [ResidueSum::default(); 16];
    let mut hi = [ResidueSum::default(); 16];
    for (hi_idx, row) in bucket.as_chunks::<16>().0.iter().enumerate() {
        let mut row_sum = ResidueSum::default();
        for (lo_idx, &val) in row.iter().enumerate() {
            lo[lo_idx].merge(val);
            row_sum.merge(val);
        }
        hi[hi_idx] = row_sum;
    }
    let mut bits = [ResidueSum::default(); 8];
    for pattern in 1..16 {
        let lv = lo[pattern];
        let hv = hi[pattern];
        for bit in 0..4 {
            if pattern >> bit & 1 == 1 {
                bits[bit].merge(lv);
                bits[bit + 4].merge(hv);
            }
        }
    }
    for (dst, val) in out.iter_mut().zip(bits) {
        dst.merge(val);
    }
}

/// `x(r, i) = sum_t eq(r, t) x(i, t)` for every row `i`, with `eq` the eq
/// table of the rectangle's bit coordinates `r`.
#[cfg(feature = "test-utils")]
pub(super) fn row_values<'q>(
    fq: &ProofPrime<'q>,
    rows: &PackedRows<'_>,
    eq: &[Residue<'q>],
) -> Result<ConstantTail<Residue<'q>>, ProverError> {
    let tables = RowTables::new(fq, eq);
    let (prefix, dummy) = tables.project_rows(fq, rows);
    Ok(ConstantTail::new(prefix, rows.capacity, dummy)?)
}

fn scale_dense_sums<'q>(
    fq: &ProofPrime<'q>,
    sums: [ProductSum<'q>; 2],
    scale: Residue<'q>,
    suffix: Residue<'q>,
    rho_b: Residue<'q>,
) -> [ProductSum<'q>; 2] {
    let [s0, sd] = sums.map(|sum| sum.reduce(fq));
    let high_scale = fq.mul(scale, suffix);
    let w1 = fq.mul(high_scale, rho_b);
    let w0 = fq.sub(high_scale, w1);
    let dw = fq.sub(w1, w0);
    let mut part = [ProductSum::default(); 2];
    part[0].add(w0, s0);
    part[1].add(dw, sd);
    part
}

fn add_tail_correction<'q>(
    fq: &ProofPrime<'q>,
    target: &mut ProductSum<'q>,
    point: &[Residue<'q>],
    computed_pairs: usize,
    scale: Residue<'q>,
    tail: Residue<'q>,
) -> Result<(), ProverError> {
    let mass = dummy_mass(&point[1..], computed_pairs).map_err(|_| ProverError::Shape)?;
    let correction =
        recipe::fq_query_tail_correction(&PrimeRecipe(fq), scale, point[0], mass, tail);
    target.add(correction.left, correction.right);
    Ok(())
}

fn pair_sums<'q>(
    fq: &ProofPrime<'q>,
    mut sums: [ProductSum<'q>; 2],
    [w0, w1]: [Residue<'q>; 2],
    [x0, x1]: [Residue<'q>; 2],
) -> [ProductSum<'q>; 2] {
    let products = recipe::bit_product(&PrimeRecipe(fq), [w0, w1], [x0, x1]);
    for (sum, product) in sums.iter_mut().zip(products) {
        sum.add(product.left, product.right);
    }
    sums
}

fn merge<'q>(left: [ProductSum<'q>; 2], right: [ProductSum<'q>; 2]) -> [ProductSum<'q>; 2] {
    merge_product_sums(left, right)
}

#[cfg(test)]
mod tests;
