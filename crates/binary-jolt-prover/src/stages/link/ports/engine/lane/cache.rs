//! Cross-round lane accumulator cache for [`Group`](super::super::Group).
//!
//! Record-only factors and small-domain bucket indices do not change during
//! lane rounds (`round < lanes`). Caching the reduced lane accumulators from
//! the first lane round and folding `SingleVar` / `FullAndSmall` slices in
//! place on each lane bind avoids re-scanning the record axis on rounds
//! `1..lanes`.

use super::super::{mul, Factor, ZERO};
use super::access::{
    convolve_single, eval_pair_slices, precompute_const_lane, LaneFactorAccess, LaneLayout,
    SmallLaneAccess,
};
use binary_jolt_kernels::link::RecordKernelError;
use jolt_field::{Accumulator, F128Accumulator, F128};

#[derive(Clone, Copy, Default)]
pub(super) struct TouchedMask([u64; 4]);

impl TouchedMask {
    #[inline(always)]
    pub(super) fn set(&mut self, bit: usize) {
        self.0[bit >> 6] |= 1u64 << (bit & 63);
    }

    #[inline(always)]
    pub(super) fn merge(&mut self, other: Self) {
        for (dst, src) in self.0.iter_mut().zip(other.0) {
            *dst |= src;
        }
    }

    #[inline(always)]
    pub(super) fn for_each(self, mut f: impl FnMut(usize)) {
        for (word_idx, mut word) in self.0.into_iter().enumerate() {
            let base = word_idx << 6;
            while word != 0 {
                f(base + word.trailing_zeros() as usize);
                word &= word - 1;
            }
        }
    }
}

pub(super) enum MemberAccum {
    Scalar(F128),
    SmallScalars(Vec<F128>),
    Lane {
        acc: Vec<F128Accumulator>,
        touched: bool,
    },
    FullAndSmall {
        /// Flattened `[bucket * low_len + lane]` accumulators.
        acc: Vec<F128Accumulator>,
        touched: TouchedMask,
    },
    None,
}

impl MemberAccum {
    pub(super) fn merge(&mut self, other: Self, low_len: usize) {
        match (self, other) {
            (Self::Scalar(a), Self::Scalar(b)) => *a += b,
            (Self::SmallScalars(a), Self::SmallScalars(b)) => {
                for (dst, src) in a.iter_mut().zip(b) {
                    *dst += src;
                }
            }
            (
                Self::Lane {
                    acc: a,
                    touched: ta,
                },
                Self::Lane {
                    acc: b,
                    touched: tb,
                },
            ) => {
                if tb {
                    *ta = true;
                    for (dst, src) in a.iter_mut().zip(b) {
                        dst.merge(src);
                    }
                }
            }
            (
                Self::FullAndSmall {
                    acc: a,
                    touched: ta,
                },
                Self::FullAndSmall {
                    acc: b,
                    touched: tb,
                },
            ) => {
                tb.for_each(|d| {
                    let base = d * low_len;
                    for (dst, src) in a[base..base + low_len]
                        .iter_mut()
                        .zip(&b[base..base + low_len])
                    {
                        dst.merge(*src);
                    }
                });
                ta.merge(tb);
            }
            _ => {}
        }
    }

    pub(super) fn into_cached(self, low_len: usize) -> CachedAccum {
        match self {
            Self::Scalar(s) => CachedAccum::Scalar(s),
            Self::SmallScalars(v) => CachedAccum::SmallScalars(v),
            Self::Lane { acc, touched } => {
                if touched {
                    CachedAccum::Lane(acc.into_iter().map(Accumulator::reduce).collect())
                } else {
                    CachedAccum::Lane(Vec::new())
                }
            }
            Self::FullAndSmall { acc, touched } => {
                let mut vals = vec![ZERO; acc.len()];
                touched.for_each(|d| {
                    let base = d * low_len;
                    for (dst, src) in vals[base..base + low_len]
                        .iter_mut()
                        .zip(&acc[base..base + low_len])
                    {
                        *dst = src.reduce();
                    }
                });
                CachedAccum::FullAndSmall {
                    vals,
                    touched,
                    low_len,
                }
            }
            Self::None => CachedAccum::Scalar(ZERO),
        }
    }
}

pub(super) enum CachedKind {
    ConstOnly,
    SingleSmall {
        small_idx: usize,
    },
    PairSmall {
        a_idx: usize,
        b_idx: usize,
        b_radix: usize,
    },
    SingleVar {
        var_idx: usize,
    },
    FullAndSmall {
        full_idx: usize,
        small_idx: usize,
    },
}

pub(super) enum CachedAccum {
    Scalar(F128),
    SmallScalars(Vec<F128>),
    Lane(Vec<F128>),
    FullAndSmall {
        vals: Vec<F128>,
        touched: TouchedMask,
        low_len: usize,
    },
}

pub(super) struct CachedGroup {
    pub(super) const_key: Vec<usize>,
    pub(super) deg: usize,
    pub(super) kind: CachedKind,
    pub(super) entries: Vec<(usize, CachedAccum)>,
}

/// Cached record-reduced lane accumulators valid across `round..lanes`.
pub(in super::super) struct LaneCache {
    pub(super) members: Vec<usize>,
    pub(super) groups: Vec<CachedGroup>,
    pub(super) uncached_terms: Vec<(usize, usize)>,
}

impl LaneCache {
    /// Folds cached lane-varying accumulators for lane `variable` before
    /// `factors` themselves are folded.
    pub(in super::super) fn fold(&mut self, factors: &[Factor], variable: usize, challenge: F128) {
        for group in &mut self.groups {
            match group.kind {
                CachedKind::ConstOnly
                | CachedKind::SingleSmall { .. }
                | CachedKind::PairSmall { .. } => {}
                CachedKind::SingleVar { var_idx } => {
                    if !factors[var_idx].depends(variable) {
                        continue;
                    }
                    for (_, accum) in &mut group.entries {
                        if let CachedAccum::Lane(vals) = accum {
                            if vals.len() >= 2 {
                                let half = vals.len() >> 1;
                                for i in 0..half {
                                    let a = vals[2 * i];
                                    let b = vals[2 * i + 1];
                                    vals[i] = a + mul(challenge, a + b);
                                }
                                vals.truncate(half);
                            }
                        }
                    }
                }
                CachedKind::FullAndSmall { full_idx, .. } => {
                    if !factors[full_idx].depends(variable) {
                        continue;
                    }
                    for (_, accum) in &mut group.entries {
                        if let CachedAccum::FullAndSmall {
                            vals,
                            touched,
                            low_len,
                        } = accum
                        {
                            let old_len = *low_len;
                            if old_len < 2 {
                                continue;
                            }
                            let new_len = old_len >> 1;
                            let radix = vals.len() / old_len;
                            touched.for_each(|d| {
                                let src = d * old_len;
                                let dst = d * new_len;
                                for i in 0..new_len {
                                    let a = vals[src + 2 * i];
                                    let b = vals[src + 2 * i + 1];
                                    vals[dst + i] = a + mul(challenge, a + b);
                                }
                            });
                            vals.truncate(radix * new_len);
                            *low_len = new_len;
                        }
                    }
                }
            }
        }
    }

    /// Evaluates the current lane round directly from the cached accumulators.
    pub(super) fn eval(
        &self,
        factors: &[Factor],
        lanes: usize,
        round: usize,
        widths: &[usize],
    ) -> Result<Vec<Vec<F128>>, RecordKernelError> {
        let lane_pairs = 1usize << (lanes - round - 1);
        let max_deg = self.groups.iter().map(|g| g.deg).max().unwrap_or(2).max(2);
        let mut accs: Vec<Vec<F128Accumulator>> = widths
            .iter()
            .map(|&w| vec![F128Accumulator::default(); w])
            .collect();
        let mut v_reduced = Vec::new();
        let mut poly = vec![ZERO; max_deg];

        for group in &self.groups {
            let const_accesses: Vec<LaneFactorAccess<'_>> = group
                .const_key
                .iter()
                .map(|&f_idx| LaneFactorAccess::new(&factors[f_idx], lanes, round))
                .collect();
            let (const_polys, const_sum) = precompute_const_lane(&const_accesses, lane_pairs);
            if const_polys.is_empty() {
                continue;
            }
            match group.kind {
                CachedKind::ConstOnly => {
                    if const_sum.is_empty() || (const_sum.len() == 1 && const_sum[0] == ZERO) {
                        continue;
                    }
                    for &(slot, ref accum) in &group.entries {
                        if let CachedAccum::Scalar(s) = *accum {
                            if s != ZERO {
                                for (acc, &c) in accs[slot].iter_mut().zip(&const_sum) {
                                    if c != ZERO {
                                        acc.fmadd(s, c);
                                    }
                                }
                            }
                        }
                    }
                }
                CachedKind::SingleSmall { small_idx } => {
                    let small = SmallLaneAccess::try_new(&factors[small_idx], lanes, round)
                        .ok_or(RecordKernelError::SharedState)?;
                    let low_len = small.low.low_len;
                    for &(slot, ref accum) in &group.entries {
                        if let CachedAccum::SmallScalars(buckets) = accum {
                            v_reduced.clear();
                            v_reduced.resize(low_len, ZERO);
                            let mut any = false;
                            for (d, &scale) in buckets.iter().enumerate() {
                                if scale != ZERO {
                                    any = true;
                                    for (out, &v) in v_reduced.iter_mut().zip(small.bucket_slice(d))
                                    {
                                        *out += mul(scale, v);
                                    }
                                }
                            }
                            if any {
                                convolve_single(
                                    small.low,
                                    &v_reduced,
                                    &const_polys,
                                    &mut accs[slot],
                                );
                            }
                        }
                    }
                }
                CachedKind::PairSmall {
                    a_idx,
                    b_idx,
                    b_radix,
                } => {
                    let a = SmallLaneAccess::try_new(&factors[a_idx], lanes, round)
                        .ok_or(RecordKernelError::SharedState)?;
                    let b = SmallLaneAccess::try_new(&factors[b_idx], lanes, round)
                        .ok_or(RecordKernelError::SharedState)?;
                    for &(slot, ref accum) in &group.entries {
                        if let CachedAccum::SmallScalars(buckets) = accum {
                            let dst = &mut accs[slot];
                            for (idx, &scale) in buckets.iter().enumerate() {
                                if scale == ZERO {
                                    continue;
                                }
                                let da = idx / b_radix;
                                let db = idx % b_radix;
                                let len = eval_pair_slices(
                                    a.low,
                                    a.bucket_slice(da),
                                    b.low,
                                    b.bucket_slice(db),
                                    &const_polys,
                                    &mut poly,
                                    group.deg,
                                );
                                for (acc, &p) in dst.iter_mut().zip(&poly[..len]) {
                                    if p != ZERO {
                                        acc.fmadd(scale, p);
                                    }
                                }
                            }
                        }
                    }
                }
                CachedKind::SingleVar { var_idx } => {
                    let low = LaneLayout::new(&factors[var_idx], lanes, round);
                    for &(slot, ref accum) in &group.entries {
                        if let CachedAccum::Lane(vals) = accum {
                            if !vals.is_empty() {
                                convolve_single(low, vals, &const_polys, &mut accs[slot]);
                            }
                        }
                    }
                }
                CachedKind::FullAndSmall {
                    full_idx,
                    small_idx,
                } => {
                    let full_low = LaneLayout::new(&factors[full_idx], lanes, round);
                    let small = SmallLaneAccess::try_new(&factors[small_idx], lanes, round)
                        .ok_or(RecordKernelError::SharedState)?;
                    for &(slot, ref accum) in &group.entries {
                        if let CachedAccum::FullAndSmall {
                            vals,
                            touched,
                            low_len,
                        } = accum
                        {
                            let low_len = *low_len;
                            let dst = &mut accs[slot];
                            touched.for_each(|d| {
                                let len = eval_pair_slices(
                                    full_low,
                                    &vals[d * low_len..(d + 1) * low_len],
                                    small.low,
                                    small.bucket_slice(d),
                                    &const_polys,
                                    &mut poly,
                                    group.deg,
                                );
                                for (acc, &p) in dst.iter_mut().zip(&poly[..len]) {
                                    if p != ZERO {
                                        acc.add(p);
                                    }
                                }
                            });
                        }
                    }
                }
            }
        }

        let mut sums: Vec<Vec<F128>> = accs
            .into_iter()
            .map(|row| row.into_iter().map(Accumulator::reduce).collect())
            .collect();
        for total in &mut sums {
            while total.len() > 2 && total.last() == Some(&ZERO) {
                let _ = total.pop();
            }
        }
        Ok(sums)
    }
}
