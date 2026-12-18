//! Fused streaming bridge and round-0 affine fold for level 0.
//!
//! Reads the packed four-word rows directly during the bridge pass and round-0
//! bind, avoiding the unfolded `FoldedBridge.message` copy and halving live
//! message storage before handing later rounds to [`AffineLevel`].

use super::*;
use crate::bridge::{PhiTables, DIRECT_PHI_ROWS};
use crate::parallel::{par_init_chunks_exact_with_init, par_init_zip_chunks_exact, SliceWriter};
use crate::rounds::AffineLevel;
use crate::rounds::RoundState;
use binary_jolt_verifier::whir::field::{pack, OpeningField};
use binary_jolt_verifier::whir::projection::{Gather, Projection};
use jolt_field::{Accumulator, WithAccumulator, F128};
use rayon::prelude::*;
use std::sync::Mutex;

type ProductAccumulator = <F128 as WithAccumulator>::Accumulator;

/// Matches `bridge.rs::DIRECT_PHI_ROWS`: below this row count, building a
/// byte-lookup table costs more than `BridgeTables::dense`.
pub(super) const FUSED_AFFINE_MIN_ROWS: usize = DIRECT_PHI_ROWS + 1;

const MIN_TASK: usize = 1024;

#[cfg(all(
    feature = "arch",
    target_arch = "aarch64",
    target_feature = "neon",
    target_feature = "aes",
    target_endian = "little"
))]
mod factor {
    use crate::arch::PreparedFactor;
    use jolt_field::F128;

    #[derive(Clone, Copy)]
    pub(super) struct Factor(PreparedFactor);

    impl Factor {
        #[inline(always)]
        pub(super) fn new(v: F128) -> Self {
            Self(PreparedFactor::new(v))
        }
        #[inline(always)]
        pub(super) fn mul(self, rhs: F128) -> F128 {
            self.0.mul(rhs)
        }
        #[inline(always)]
        pub(super) fn mul_add(self, addend: F128, rhs: F128) -> F128 {
            self.0.mul_add(addend, rhs)
        }
        #[inline(always)]
        pub(super) fn mul_add2(addend: F128, f0: Self, r0: F128, f1: Self, r1: F128) -> F128 {
            PreparedFactor::mul_add2(addend, f0.0, r0, f1.0, r1)
        }
    }
}

#[cfg(not(all(
    feature = "arch",
    target_arch = "aarch64",
    target_feature = "neon",
    target_feature = "aes",
    target_endian = "little"
)))]
mod factor {
    use super::ProductAccumulator;
    use jolt_field::{Accumulator, F128};

    #[derive(Clone, Copy)]
    pub(super) struct Factor(F128);

    impl Factor {
        #[inline(always)]
        pub(super) fn new(v: F128) -> Self {
            Self(v)
        }
        #[inline(always)]
        pub(super) fn mul(self, rhs: F128) -> F128 {
            self.0 * rhs
        }
        #[inline(always)]
        pub(super) fn mul_add(self, addend: F128, rhs: F128) -> F128 {
            addend + self.0 * rhs
        }
        #[inline(always)]
        pub(super) fn mul_add2(addend: F128, f0: Self, r0: F128, f1: Self, r1: F128) -> F128 {
            let mut acc = ProductAccumulator::default();
            acc.fmadd(f0.0, r0);
            acc.fmadd(f1.0, r1);
            addend + acc.reduce()
        }
    }
}

use factor::Factor;

struct AffineSums<'a> {
    sums: [ProductAccumulator; 4],
    scaled: [[ProductAccumulator; 2]; usize::BITS as usize],
    touched: usize,
    scales: &'a [F128],
    total: &'a Mutex<[ProductAccumulator; 4]>,
}

impl Drop for AffineSums<'_> {
    fn drop(&mut self) {
        let mut touched = self.touched;
        while touched != 0 {
            let z = touched.trailing_zeros() as usize;
            touched &= touched - 1;
            for (sum, row_sum) in self.sums[2..].iter_mut().zip(self.scaled[z]) {
                sum.fmadd(self.scales[z], row_sum.reduce());
            }
        }
        let mut total = self.total.lock().unwrap_or_else(|e| e.into_inner());
        for (dst, src) in total.iter_mut().zip(self.sums) {
            dst.merge(src);
        }
    }
}

#[inline]
fn add_products<const N: usize>(base: F128, terms: [[F128; 2]; N]) -> F128 {
    let mut sum = ProductAccumulator::default();
    for [x, y] in terms {
        sum.fmadd(x, y);
    }
    base + sum.reduce()
}

/// Level-0 bridge state for an affine first round: holds round 0's record and
/// combined weights while deferring message materialization until round 0 folds.
pub(super) struct FirstAffine {
    record: [F128; 4],
    weight: Vec<F128>,
    projection: Projection<F128>,
    scales: Vec<F128>,
    c: usize,
    k: usize,
    k_rows: usize,
    half: usize,
}

impl FirstAffine {
    pub(super) fn from_bridge(
        tables: BridgeTables,
        rows: &[[u64; 4]],
        samples: &[SampleWeight],
        c: usize,
        k: usize,
        expected_len: usize,
    ) -> Result<Self, WhirError> {
        if rows.len() != tables.pairs() {
            return Err(WhirError::Shape {
                part: WhirPart::Rows,
                expected: tables.pairs(),
                actual: rows.len(),
            });
        }
        if let Some((phi, low, high)) = tables.byte_parts() {
            if let Some(built) =
                Self::try_build_byte_hoisted(rows, phi, low, high, samples, c, k, expected_len)?
            {
                return Ok(built);
            }
            let low_mask = low.len() - 1;
            let low_bits = low.len().trailing_zeros();
            return Self::build(rows, samples, c, k, expected_len, |idx| {
                phi.evaluate(low[idx & low_mask] * high[idx >> low_bits])
            });
        }
        Self::build(rows, samples, c, k, expected_len, |idx| {
            tables.evaluate_row(idx)
        })
    }

    pub(super) fn from_shared_bridges(
        left: BridgeTables,
        right: BridgeTables,
        rows: &[[u64; 4]],
        samples: &[SampleWeight],
        c: usize,
        k: usize,
        expected_len: usize,
    ) -> Result<Self, WhirError> {
        if left.pairs() != right.pairs() || rows.len() != left.pairs() {
            return Err(WhirError::Shape {
                part: WhirPart::Rows,
                expected: left.pairs(),
                actual: rows.len(),
            });
        }
        if let (Some((lp, ll, lh)), Some((rp, rl, rh))) = (left.byte_parts(), right.byte_parts()) {
            let (lm, lb) = (ll.len() - 1, ll.len().trailing_zeros());
            let (rm, rb) = (rl.len() - 1, rl.len().trailing_zeros());
            return Self::build(rows, samples, c, k, expected_len, |idx| {
                let l = lp.evaluate(ll[idx & lm] * lh[idx >> lb]);
                let r = rp.evaluate(rl[idx & rm] * rh[idx >> rb]);
                [l[0] + r[0], l[1] + r[1]]
            });
        }
        Self::build(rows, samples, c, k, expected_len, |idx| {
            let l = left.evaluate_row(idx);
            let r = right.evaluate_row(idx);
            [l[0] + r[0], l[1] + r[1]]
        })
    }

    fn build(
        rows: &[[u64; 4]],
        samples: &[SampleWeight],
        c: usize,
        k: usize,
        expected_len: usize,
        evaluate: impl Fn(usize) -> [F128; 2] + Sync,
    ) -> Result<Self, WhirError> {
        let total_symbols = checked_product(WhirPart::Rows, &[rows.len(), 2])?;
        if let Some(actual) = samples
            .iter()
            .map(SampleWeight::len)
            .find(|&l| l != total_symbols)
        {
            return Err(WhirError::Shape {
                part: WhirPart::CommitSamples,
                expected: total_symbols,
                actual,
            });
        }
        if total_symbols != expected_len {
            return Err(WhirError::Shape {
                part: WhirPart::FinalValues,
                expected: expected_len,
                actual: total_symbols,
            });
        }
        let k_rows = u32::try_from(c)
            .ok()
            .and_then(|c| 1usize.checked_shl(c))
            .ok_or(WhirError::LengthOverflow {
                part: WhirPart::Overflow,
            })?;
        let available = total_symbols.trailing_zeros() as usize;
        if !total_symbols.is_power_of_two() || k.checked_add(c) != Some(available) {
            return Err(WhirError::Shape {
                part: WhirPart::Rounds,
                expected: available.saturating_sub(c),
                actual: k,
            });
        }
        let lanes = total_symbols / k_rows;
        if lanes < 2 {
            return Err(WhirError::Shape {
                part: WhirPart::Rounds,
                expected: 2,
                actual: lanes,
            });
        }
        let half = lanes / 2;
        let projection = Projection::new(c)?;
        let scales = (0..=c)
            .map(|z| projection.gather(1 << z).map(|g| g.scale))
            .collect::<Option<Vec<F128>>>()
            .ok_or(WhirError::LengthOverflow {
                part: WhirPart::Overflow,
            })?;

        let total = Mutex::new([ProductAccumulator::default(); 4]);
        let min_groups = (MIN_TASK / half).max(1);
        let weight = par_init_chunks_exact_with_init::<[F128; 2], _>(
            WhirPart::CyclePoint,
            rows.len(),
            half,
            min_groups,
            || AffineSums {
                sums: [ProductAccumulator::default(); 4],
                scaled: [[ProductAccumulator::default(); 2]; usize::BITS as usize],
                touched: 0,
                scales: &scales,
                total: &total,
            },
            |acc, w, weight_group| {
                let base = w * half;
                let row_group = &rows[base..base + half];
                if w == 0 {
                    return weight_group.fill_iter(row_group.iter().enumerate().map(|(u, row)| {
                        let idx = base + u;
                        let [delta, w1] = evaluate(idx);
                        let (mut w0, mut w1) = (delta + w1, w1);
                        for sample in samples {
                            w0 += sample.at(2 * idx);
                            w1 += sample.at(2 * idx + 1);
                        }
                        let f0 = pack(row[0], row[1]);
                        let f1 = pack(row[2], row[3]);
                        acc.sums[0].fmadd(f0, w0);
                        acc.sums[1].fmadd(f0 + f1, w0 + w1);
                        [w0, w1]
                    }));
                }
                let prev_group = &rows[(w - 1) * half..base];
                let z = w.trailing_zeros() as usize;
                if z == 0 {
                    weight_group.fill_iter(row_group.iter().zip(prev_group).enumerate().map(
                        |(u, (row, prev))| {
                            let idx = base + u;
                            let [delta, w1] = evaluate(idx);
                            let (mut w0, mut w1) = (delta + w1, w1);
                            for sample in samples {
                                w0 += sample.at(2 * idx);
                                w1 += sample.at(2 * idx + 1);
                            }
                            let f0 = pack(row[0], row[1]);
                            let f1 = pack(row[2], row[3]);
                            let n = pack(prev[2], prev[3]) + f1;
                            acc.sums[0].fmadd(f0, w0);
                            acc.sums[1].fmadd(f0 + f1, w0 + w1);
                            acc.sums[2].fmadd(n, w0);
                            acc.sums[3].fmadd(n, w1);
                            [w0, w1]
                        },
                    ))
                } else {
                    let partner_w = w + ((1usize << z) - 1);
                    let partner_group = &rows[partner_w * half..(partner_w + 1) * half];
                    acc.touched |= 1usize << z;
                    let scaled_pair = &mut acc.scaled[z];
                    weight_group.fill_iter(
                        row_group
                            .iter()
                            .zip(prev_group)
                            .zip(partner_group)
                            .enumerate()
                            .map(|(u, ((row, prev), partner))| {
                                let idx = base + u;
                                let [delta, w1] = evaluate(idx);
                                let (mut w0, mut w1) = (delta + w1, w1);
                                for sample in samples {
                                    w0 += sample.at(2 * idx);
                                    w1 += sample.at(2 * idx + 1);
                                }
                                let f0 = pack(row[0], row[1]);
                                let f1 = pack(row[2], row[3]);
                                let n = pack(prev[2], prev[3]) + pack(partner[2], partner[3]);
                                acc.sums[0].fmadd(f0, w0);
                                acc.sums[1].fmadd(f0 + f1, w0 + w1);
                                scaled_pair[0].fmadd(n, w0);
                                scaled_pair[1].fmadd(n, w1);
                                [w0, w1]
                            }),
                    )
                }
            },
        )?;
        let record = total
            .into_inner()
            .unwrap_or_else(|e| e.into_inner())
            .map(Accumulator::reduce);
        Ok(Self {
            record,
            weight: weight.into_flattened(),
            projection,
            scales,
            c,
            k,
            k_rows,
            half,
        })
    }

    /// Each aligned slab fits in one 128-row sample block and one power-of-two
    /// bridge block. The latter grows past 256 rows for large traces.
    #[expect(
        clippy::too_many_arguments,
        reason = "hoisted bridge and sample tables for the level-0 affine first pass"
    )]
    fn try_build_byte_hoisted(
        rows: &[[u64; 4]],
        phi: &PhiTables,
        low: &[F128],
        high: &[F128],
        samples: &[SampleWeight],
        c: usize,
        k: usize,
        expected_len: usize,
    ) -> Result<Option<Self>, WhirError> {
        let total_symbols = checked_product(WhirPart::Rows, &[rows.len(), 2])?;
        if total_symbols != expected_len
            || !total_symbols.is_power_of_two()
            || low.len() < 128
            || samples.len() > 2
            || samples
                .iter()
                .any(|s| s.len() != total_symbols || s.tables().0.len() != 256)
        {
            return Ok(None);
        }
        let Some(k_rows) = u32::try_from(c).ok().and_then(|c| 1usize.checked_shl(c)) else {
            return Ok(None);
        };
        let available = total_symbols.trailing_zeros() as usize;
        if k.checked_add(c) != Some(available) {
            return Ok(None);
        }
        let lanes = total_symbols / k_rows;
        if lanes < 2 || lanes / 2 > 128 {
            return Ok(None);
        }
        let half = lanes / 2;
        let projection = Projection::new(c)?;
        let scales = (0..=c)
            .map(|z| projection.gather(1 << z).map(|g| g.scale))
            .collect::<Option<Vec<F128>>>()
            .ok_or(WhirError::LengthOverflow {
                part: WhirPart::Overflow,
            })?;

        let sample_tables: [Option<(&[F128], &[F128])>; 2] = [
            samples.first().map(SampleWeight::tables),
            samples.get(1).map(SampleWeight::tables),
        ];
        let total = Mutex::new([ProductAccumulator::default(); 4]);
        let low_mask = low.len() - 1;
        let low_bits = low.len().trailing_zeros();
        let slab_groups = (128 / half).min(k_rows);
        let slab_rows = slab_groups * half;
        let min_slabs = (MIN_TASK / slab_rows).max(1);
        let weight = par_init_chunks_exact_with_init::<[F128; 2], _>(
            WhirPart::CyclePoint,
            rows.len(),
            slab_rows,
            min_slabs,
            || AffineSums {
                sums: [ProductAccumulator::default(); 4],
                scaled: [[ProductAccumulator::default(); 2]; usize::BITS as usize],
                touched: 0,
                scales: &scales,
                total: &total,
            },
            |acc, slab, weight_slab| {
                let slab_w = slab * slab_groups;
                let slab_base = slab_w * half;
                let bridge_h = Factor::new(high[slab_base >> low_bits]);
                let s_hi_idx = slab_base >> 7;
                enum SlabSamples<'s> {
                    Zero,
                    One {
                        h0: Factor,
                        l0: &'s [[F128; 2]],
                    },
                    Two {
                        h0: Factor,
                        h1: Factor,
                        l0: &'s [[F128; 2]],
                        l1: &'s [[F128; 2]],
                    },
                }
                let slab_samples = match sample_tables {
                    [Some((l0, h0)), Some((l1, h1))] => SlabSamples::Two {
                        h0: Factor::new(h0[s_hi_idx]),
                        h1: Factor::new(h1[s_hi_idx]),
                        l0: l0.as_chunks::<2>().0,
                        l1: l1.as_chunks::<2>().0,
                    },
                    [Some((l0, h0)), None] => SlabSamples::One {
                        h0: Factor::new(h0[s_hi_idx]),
                        l0: l0.as_chunks::<2>().0,
                    },
                    _ => SlabSamples::Zero,
                };
                weight_slab.fill_chunks(half, |local_w, weight_group| {
                    let w = slab_w + local_w;
                    let base = w * half;
                    let low_slice = &low[base & low_mask..(base & low_mask) + half];
                    let s_off = base & 127;
                    let eval_weights = |u: usize| -> [F128; 2] {
                        let [delta, mut w1] = phi.evaluate(bridge_h.mul(low_slice[u]));
                        let mut w0 = delta + w1;
                        match slab_samples {
                            SlabSamples::Two { h0, h1, l0, l1 } => {
                                let [s00, s01] = l0[s_off + u];
                                let [s10, s11] = l1[s_off + u];
                                w0 = Factor::mul_add2(w0, h0, s00, h1, s10);
                                w1 = Factor::mul_add2(w1, h0, s01, h1, s11);
                            }
                            SlabSamples::One { h0, l0 } => {
                                let [s00, s01] = l0[s_off + u];
                                w0 = h0.mul_add(w0, s00);
                                w1 = h0.mul_add(w1, s01);
                            }
                            SlabSamples::Zero => {}
                        }
                        [w0, w1]
                    };

                    let row_group = &rows[base..base + half];
                    if w == 0 {
                        return weight_group.fill_iter(row_group.iter().enumerate().map(
                            |(u, row)| {
                                let [w0, w1] = eval_weights(u);
                                let f0 = pack(row[0], row[1]);
                                let f1 = pack(row[2], row[3]);
                                acc.sums[0].fmadd(f0, w0);
                                acc.sums[1].fmadd(f0 + f1, w0 + w1);
                                [w0, w1]
                            },
                        ));
                    }
                    let prev_group = &rows[(w - 1) * half..base];
                    let z = w.trailing_zeros() as usize;
                    if z == 0 {
                        weight_group.fill_iter(row_group.iter().zip(prev_group).enumerate().map(
                            |(u, (row, prev))| {
                                let [w0, w1] = eval_weights(u);
                                let f0 = pack(row[0], row[1]);
                                let f1 = pack(row[2], row[3]);
                                let n = pack(prev[2], prev[3]) + f1;
                                acc.sums[0].fmadd(f0, w0);
                                acc.sums[1].fmadd(f0 + f1, w0 + w1);
                                acc.sums[2].fmadd(n, w0);
                                acc.sums[3].fmadd(n, w1);
                                [w0, w1]
                            },
                        ))
                    } else {
                        let partner_w = w + ((1usize << z) - 1);
                        let partner_group = &rows[partner_w * half..(partner_w + 1) * half];
                        acc.touched |= 1usize << z;
                        let scaled_pair = &mut acc.scaled[z];
                        weight_group.fill_iter(
                            row_group
                                .iter()
                                .zip(prev_group)
                                .zip(partner_group)
                                .enumerate()
                                .map(|(u, ((row, prev), partner))| {
                                    let [w0, w1] = eval_weights(u);
                                    let f0 = pack(row[0], row[1]);
                                    let f1 = pack(row[2], row[3]);
                                    let n = pack(prev[2], prev[3]) + pack(partner[2], partner[3]);
                                    acc.sums[0].fmadd(f0, w0);
                                    acc.sums[1].fmadd(f0 + f1, w0 + w1);
                                    scaled_pair[0].fmadd(n, w0);
                                    scaled_pair[1].fmadd(n, w1);
                                    [w0, w1]
                                }),
                        )
                    }
                })
            },
        )?;
        let record = total
            .into_inner()
            .unwrap_or_else(|e| e.into_inner())
            .map(Accumulator::reduce);
        Ok(Some(Self {
            record,
            weight: weight.into_flattened(),
            projection,
            scales,
            c,
            k,
            k_rows,
            half,
        }))
    }

    pub(super) fn record(&self) -> [F128; 4] {
        self.record
    }

    fn fold_message_row(
        rows: &[[u64; 4]],
        w: usize,
        half: usize,
        a: F128,
        scaled: &[F128],
        out: &mut SliceWriter<'_, F128>,
    ) -> Result<(), WhirError> {
        let base = w * half;
        let row_group = &rows[base..base + half];
        if w == 0 {
            return out.fill_iter(row_group.iter().map(|row| {
                let f0 = pack(row[0], row[1]);
                let f1 = pack(row[2], row[3]);
                f0 + a * (f0 + f1)
            }));
        }
        let prev_group = &rows[(w - 1) * half..base];
        let z = w.trailing_zeros() as usize;
        let bs = scaled[z];
        if z == 0 {
            out.fill_iter(row_group.iter().zip(prev_group).map(|(row, prev)| {
                let f0 = pack(row[0], row[1]);
                let f1 = pack(row[2], row[3]);
                let po = pack(prev[2], prev[3]);
                add_products(f0, [[a, f0 + f1], [bs, po + f1]])
            }))
        } else {
            let partner_w = w + ((1usize << z) - 1);
            let partner_group = &rows[partner_w * half..(partner_w + 1) * half];
            out.fill_iter(row_group.iter().zip(prev_group).zip(partner_group).map(
                |((row, prev), partner)| {
                    let f0 = pack(row[0], row[1]);
                    let f1 = pack(row[2], row[3]);
                    let po = pack(prev[2], prev[3]);
                    let qo = pack(partner[2], partner[3]);
                    add_products(f0, [[a, f0 + f1], [bs, po + qo]])
                },
            ))
        }
    }

    /// Folds round 0 directly from the packed rows and folds `self.weight` in
    /// place without allocating a separate folded weight vector.
    pub(super) fn fold(
        mut self,
        rows: &[[u64; 4]],
        [a, b]: [F128; 2],
    ) -> Result<(FoldedBridge, OverflowCarry), WhirError> {
        let expected_rows = self.k_rows * self.half;
        if rows.len() != expected_rows {
            return Err(WhirError::Shape {
                part: WhirPart::Rows,
                expected: expected_rows,
                actual: rows.len(),
            });
        }
        let half = self.half;

        let bs_carry = b * self.projection.carry();
        let last = &rows[(self.k_rows - 1) * half..expected_rows];
        let mut overflow = try_vec(WhirPart::Overflow, half)?;
        for row in last {
            overflow.push(bs_carry * pack(row[2], row[3]));
        }

        fold_weight_in_place(&mut self.weight, a);
        let scaled: Vec<F128> = self.scales.iter().map(|&scale| b * scale).collect();
        let min_groups = (MIN_TASK / half).max(1);
        let folded_message = par_init_chunks_exact_with_init::<F128, ()>(
            WhirPart::Rows,
            rows.len(),
            half,
            min_groups,
            || (),
            |(), w, out_group| Self::fold_message_row(rows, w, half, a, &scaled, out_group),
        )?;

        Ok((
            FoldedBridge {
                message: folded_message,
                weight: self.weight,
            },
            OverflowCarry {
                projection: self.projection,
                values: overflow,
                spare: Vec::new(),
                lanes: half,
            },
        ))
    }

    /// Folds round 0 into a strided `RoundState` and [`AffineLevel`] for rounds
    /// `1..k` in a single block-parallel pass: folds `self.weight` in place
    /// (retaining its `2N` capacity for level-1 encoding) and computes round 1's
    /// record while each block is hot in cache.
    pub(super) fn fold_into_level(
        mut self,
        rows: &[[u64; 4]],
        [a, b]: [F128; 2],
        release: bool,
    ) -> Result<(RoundState, OverflowCarry, AffineLevel<F128>, [F128; 4]), WhirError> {
        let expected_rows = self.k_rows * self.half;
        if rows.len() != expected_rows {
            return Err(WhirError::Shape {
                part: WhirPart::Rows,
                expected: expected_rows,
                actual: rows.len(),
            });
        }
        let half = self.half;
        let bs_carry = b * self.projection.carry();
        let last = &rows[(self.k_rows - 1) * half..expected_rows];
        let mut overflow = try_vec(WhirPart::Overflow, half)?;
        for row in last {
            overflow.push(bs_carry * pack(row[2], row[3]));
        }

        let mut level =
            AffineLevel::new_strided_first(self.c, self.k_rows, half, self.k - 1, release, 2)?;
        let block_rows = level.block_rows();
        let block_count = level.block_count();
        let block_len = block_rows * half;
        let scaled: Vec<F128> = self.scales.iter().map(|&scale| b * scale).collect();

        if block_count > 1 {
            let edge_half = half / 2;
            let mut edges = try_vec(WhirPart::Overflow, block_count * edge_half)?;
            let bs0 = scaled[0];
            for block in 0..block_count {
                // With `block_count > 1`, `block_rows >= 2`, so every block's last
                // row is odd (`z = 0`, its own partner).
                let w = (block + 1) * block_rows - 1;
                let row_group = &rows[w * half..(w + 1) * half];
                let prev_group = &rows[(w - 1) * half..w * half];
                for j in 0..edge_half {
                    let u = 2 * j + 1;
                    let row = row_group[u];
                    let prev = prev_group[u];
                    let f0 = pack(row[0], row[1]);
                    let f1 = pack(row[2], row[3]);
                    let po = pack(prev[2], prev[3]);
                    edges.push(add_products(f0, [[a, f0 + f1], [bs0, po + f1]]));
                }
            }
            level.set_edges(edges);
        }

        let level_ref = &level;
        let (folded_message, sums) =
            par_init_zip_chunks_exact::<F128, F128, [ProductAccumulator; 4]>(
                WhirPart::Rows,
                expected_rows,
                block_len,
                &mut self.weight,
                2 * block_len,
                |block, msg_writer, wt_chunk| {
                    F128::fold_adjacent(wt_chunk, a);
                    let first_w = block * block_rows;
                    msg_writer.fill_chunks(half, |l, row_out| {
                        Self::fold_message_row(rows, first_w + l, half, a, &scaled, row_out)
                    })?;
                    Ok(level_ref.block_sums_first(
                        msg_writer.initialized(),
                        &wt_chunk[..block_len],
                        block,
                    ))
                },
                || [ProductAccumulator::default(); 4],
                |mut lhs, rhs| {
                    for (l, r) in lhs.iter_mut().zip(rhs) {
                        l.merge(r);
                    }
                    lhs
                },
            )?;

        Ok((
            RoundState {
                message: folded_message,
                weight: self.weight,
            },
            OverflowCarry {
                projection: self.projection,
                values: overflow,
                spare: Vec::new(),
                lanes: half,
            },
            level,
            sums.map(Accumulator::reduce),
        ))
    }
}

fn fold_weight_in_place(weight: &mut Vec<F128>, a: F128) {
    let half_len = weight.len() / 2;
    if rayon::current_num_threads() <= 1 || weight.len() <= 2 * MIN_TASK {
        F128::fold_adjacent(weight, a);
        weight.truncate(half_len);
        return;
    }
    let chunk = (weight.len() / (4 * rayon::current_num_threads()))
        .next_power_of_two()
        .clamp(2 * MIN_TASK, 1 << 16);
    let count = weight.len() / chunk;
    weight
        .par_chunks_exact_mut(chunk)
        .for_each(|slice| F128::fold_adjacent(slice, a));
    let half_chunk = chunk / 2;
    let mut wave = 1usize;
    while wave < count {
        let end = (wave * 2).min(count);
        let (dst_half, src_half) = weight.split_at_mut(wave * chunk);
        let dst = &mut dst_half[wave * half_chunk..end * half_chunk];
        let src = &src_half[..(end - wave) * chunk];
        dst.par_chunks_mut(half_chunk)
            .zip(src.par_chunks(chunk))
            .for_each(|(d, s)| d.copy_from_slice(&s[..half_chunk]));
        wave = end;
    }
    weight.truncate(half_len);
}

/// Homogeneous evolution of round 0's overflow row across rounds `1..k`.
/// By linearity of `fold_overflow`, adding this to `AffineLevel`'s overflow
/// from rounds `1..k` reproduces the exact full-level overflow.
pub(super) struct OverflowCarry {
    projection: Projection<F128>,
    values: Vec<F128>,
    spare: Vec<F128>,
    lanes: usize,
}

impl OverflowCarry {
    pub(super) fn fold(&mut self, [a, b]: [F128; 2]) -> Result<(), WhirError> {
        let lanes = self.lanes;
        let half = lanes / 2;
        let held = self.values.len() / lanes;
        let needed = (held + 1) * half;
        self.spare.clear();
        if self.spare.capacity() < needed {
            self.spare = try_vec(WhirPart::Overflow, needed)?;
        }
        let h = |s: usize| self.values[s * lanes..(s + 1) * lanes].as_chunks::<2>().0;
        for &[e, o] in h(0) {
            self.spare.push(e + a * (e + o));
        }
        for s in 1..=held {
            let Some(Gather {
                scale,
                previous,
                partner,
            }) = self.projection.gather(s)
            else {
                return Err(WhirError::LengthOverflow {
                    part: WhirPart::Overflow,
                });
            };
            let (p, q) = (h(previous), (partner < held).then(|| h(partner)));
            let (bs, base) = (b * scale, (s < held).then(|| h(s)));
            for u in 0..half {
                let mut o = p[u][1];
                if let Some(q) = q {
                    o += q[u][1];
                }
                let mut next = bs * o;
                if let Some(base) = base {
                    let [e, o] = base[u];
                    next += e + a * (e + o);
                }
                self.spare.push(next);
            }
        }
        std::mem::swap(&mut self.values, &mut self.spare);
        self.lanes = half;
        Ok(())
    }

    pub(super) fn combine(mut self, affine_overflow: Vec<F128>) -> Vec<F128> {
        for (dst, src) in self.values.iter_mut().zip(affine_overflow) {
            *dst += src;
        }
        self.values
    }

    pub(super) fn into_vec(self) -> Vec<F128> {
        self.values
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "algebraic equivalence test")]
mod tests {
    use super::*;
    use crate::open::test_support::Words;
    use crate::rounds::RoundState;

    // keep: (c) fused FirstAffine + OverflowCarry matches BridgeTables::dense + AffineLevel bit-for-bit
    #[test]
    fn fused_affine_bridge_matches_dense_and_affine_level() {
        let mut rng = Words(0x7c1f_3a91_5e2b_8d47);
        for (c, k, shared, sample_count) in [
            (6, 1, false, 0),
            (5, 2, false, 2),
            (3, 4, false, 1),
            (4, 3, true, 2),
            (13, 4, false, 2),
        ] {
            let total_symbols = 1usize << (c + k);
            let dim = c + k;
            let rows = rng.rows(dim - 1);
            let point_left = rng.elements(dim);
            let point_right = rng.elements(dim);
            let alpha_left = rng.element();
            let alpha_right = rng.element();
            let lambda = rng.element();
            let sample_points = rng.elements(sample_count);
            let gamma = rng.element();
            let samples = SampleWeight::batch(&sample_points, gamma, dim).unwrap();
            let responses: Vec<AffineResponse<F128>> = (0..k)
                .map(|_| AffineResponse {
                    a: rng.element(),
                    b: rng.element(),
                })
                .collect();

            // Reference: BridgeTables::dense(_shared) + AffineLevel.
            let ref_folded = if shared {
                let l = BridgeTables::new(&point_left, alpha_left).unwrap();
                let r = BridgeTables::new_scaled(&point_right, alpha_right, lambda).unwrap();
                BridgeTables::dense_shared(l, r, &rows, &samples).unwrap()
            } else {
                let t = BridgeTables::new(&point_left, alpha_left).unwrap();
                t.dense(&rows, &samples).unwrap()
            };
            let mut ref_state = RoundState::new(ref_folded.message, ref_folded.weight).unwrap();
            let mut ref_records = Vec::new();
            let mut iter = responses.iter().copied();
            let (ref_overflow, _) = ref_state
                .run_affine_level(c, k, false, &mut |rec| {
                    ref_records.push(rec);
                    Ok(iter.next().unwrap())
                })
                .unwrap();

            // Fused: BridgeTables + FirstAffine + OverflowCarry + AffineLevel(k - 1).
            let first = if shared {
                let l = BridgeTables::new(&point_left, alpha_left).unwrap();
                let r = BridgeTables::new_scaled(&point_right, alpha_right, lambda).unwrap();
                FirstAffine::from_shared_bridges(l, r, &rows, &samples, c, k, total_symbols)
                    .unwrap()
            } else {
                let t = BridgeTables::new(&point_left, alpha_left).unwrap();
                FirstAffine::from_bridge(t, &rows, &samples, c, k, total_symbols).unwrap()
            };
            let mut fused_records = vec![first.record()];
            let (fused_state, fused_overflow) = if k == 1 {
                let (folded, carry) = first.fold(&rows, [responses[0].a, responses[0].b]).unwrap();
                (
                    RoundState::new(folded.message, folded.weight).unwrap(),
                    carry.into_vec(),
                )
            } else {
                let (mut fused_state, mut carry, mut level, rec) = first
                    .fold_into_level(&rows, [responses[0].a, responses[0].b], false)
                    .unwrap();
                let mut cur = Some(rec);
                for resp in &responses[1..] {
                    fused_records.push(cur.unwrap());
                    cur = level.bind_round(&mut fused_state, *resp).unwrap();
                    carry.fold([resp.a, resp.b]).unwrap();
                }
                assert!(cur.is_none());
                let (aff_overflow, _) = level.finish(&mut fused_state);
                (fused_state, carry.combine(aff_overflow))
            };

            assert_eq!(fused_records, ref_records);
            assert_eq!(fused_state.message, ref_state.message);
            assert_eq!(fused_state.weight, ref_state.weight);
            assert_eq!(fused_overflow, ref_overflow);
        }
    }
}
