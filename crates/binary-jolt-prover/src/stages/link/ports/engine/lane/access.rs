//! Lane-round factor accessors and polynomial evaluation kernels.

use super::super::{poly_mul_linear, Factor, FactorStorage, Window, ONE, ZERO};
use jolt_field::{Accumulator, F128Accumulator, F128};

pub(super) const CHUNK_LOG: usize = 8;
const MAX_STACK_FACTORS: usize = 16;
const MAX_SMALL_RADIX: usize = 256;

/// Access pattern for a record-only factor during a lane round (`round < lanes`).
#[derive(Clone, Copy)]
pub(super) enum LaneRecAccess<'a> {
    Const(F128),
    Direct(&'a [F128]),
    Dict {
        digits: &'a [u8],
        dict: &'a [F128],
    },
    Sub {
        values: &'a [F128],
        shift: usize,
        mask: usize,
    },
    General(&'a Factor, Window),
}

impl<'a> LaneRecAccess<'a> {
    pub(super) fn new(factor: &'a Factor, lanes: usize, round: usize) -> Self {
        let low_rem = factor.low.end.saturating_sub(factor.low.start.max(round));
        let high_rem = factor.high.end.saturating_sub(factor.high.start.max(round));
        if low_rem == 0 && high_rem == 0 {
            return Self::Const(factor.at(0));
        }
        if let FactorStorage::Dict { digits, dict, .. } = &factor.storage {
            if low_rem == 0 && factor.high.start == lanes {
                return Self::Dict { digits, dict };
            }
            return Self::General(factor, factor.window(round));
        }
        let FactorStorage::Dense(values) = &factor.storage else {
            unreachable!()
        };
        if low_rem == 0 {
            let start = factor.high.start.max(round);
            if start == lanes && factor.high.end > start {
                let mask = (1usize << high_rem) - 1;
                if !factor.tail.is_empty() {
                    return Self::Direct(values);
                }
                if values.len() > mask {
                    return Self::Sub {
                        values,
                        shift: 0,
                        mask,
                    };
                }
            }
            if start >= lanes {
                return Self::Sub {
                    values,
                    shift: start - lanes,
                    mask: (1usize << high_rem) - 1,
                };
            }
        }
        if high_rem == 0 {
            let start = factor.low.start.max(round);
            if start >= lanes {
                return Self::Sub {
                    values,
                    shift: start - lanes,
                    mask: (1usize << low_rem) - 1,
                };
            }
        }
        Self::General(factor, factor.window(round))
    }

    #[inline(always)]
    pub(super) fn chunk_const(self, start: usize, end: usize) -> Option<F128> {
        match self {
            Self::Const(v) => Some(v),
            Self::Direct(values) => {
                let chunk = &values[start..end];
                let first = *chunk.first()?;
                chunk.iter().all(|&v| v == first).then_some(first)
            }
            Self::Dict { digits, dict } => {
                let chunk = &digits[start..end];
                let first = *chunk.first()?;
                chunk
                    .iter()
                    .all(|&d| d == first)
                    .then(|| dict[usize::from(first)])
            }
            Self::Sub {
                values,
                shift,
                mask,
            } if shift >= CHUNK_LOG => Some(values[(start >> shift) & mask]),
            _ => None,
        }
    }

    #[inline(always)]
    pub(super) fn at(self, g: usize) -> F128 {
        match self {
            Self::Const(v) => v,
            Self::Direct(values) => values[g],
            Self::Dict { digits, dict } => dict[usize::from(digits[g])],
            Self::Sub {
                values,
                shift,
                mask,
            } => values[(g >> shift) & mask],
            Self::General(factor, window) => factor.at(window.index(g << window.high_shift)),
        }
    }
}

/// Indexing geometry within one record's lane slice during round `round < lanes`.
#[derive(Clone, Copy)]
pub(super) struct LaneLayout {
    low_shift: usize,
    low_mask: usize,
    pub(super) low_len: usize,
    depends_round: bool,
    full_lanes: bool,
}

impl LaneLayout {
    pub(super) fn new(factor: &Factor, lanes: usize, round: usize) -> Self {
        let low_start = factor.low.start.max(round);
        let low_rem = factor.low.end.saturating_sub(low_start);
        let low_shift = low_start - round;
        let low_len = 1usize << low_rem;
        let low_mask = low_len - 1;
        let depends_round = factor.depends(round);
        let full_lanes = depends_round && low_rem == lanes - round;
        Self {
            low_shift,
            low_mask,
            low_len,
            depends_round,
            full_lanes,
        }
    }

    #[inline(always)]
    pub(super) fn pair(self, slice: &[F128], p: usize) -> (F128, F128) {
        if self.full_lanes {
            let i = 2 * p;
            (slice[i], slice[i + 1])
        } else if self.depends_round {
            let i = (2 * p) & self.low_mask;
            (slice[i], slice[i | 1])
        } else {
            let v = slice[((2 * p) >> self.low_shift) & self.low_mask];
            (v, v)
        }
    }
}

/// Access pattern for a small-domain lane factor (`<= MAX_SMALL_RADIX` distinct slices).
#[derive(Clone, Copy)]
enum SmallLaneKind<'a> {
    Dict {
        digits: &'a [u8],
        dict: &'a [F128],
    },
    SubRec {
        values: &'a [F128],
        rec_shift: usize,
        rec_mask: usize,
    },
}

#[derive(Clone, Copy)]
pub(super) struct SmallLaneAccess<'a> {
    kind: SmallLaneKind<'a>,
    pub(super) radix: usize,
    pub(super) low: LaneLayout,
}

impl<'a> SmallLaneAccess<'a> {
    pub(super) fn try_new(factor: &'a Factor, lanes: usize, round: usize) -> Option<Self> {
        let low = LaneLayout::new(factor, lanes, round);
        match &factor.storage {
            FactorStorage::Dict {
                digits,
                dict,
                radix,
                stride,
            } if *radix <= MAX_SMALL_RADIX && *stride == low.low_len => Some(Self {
                kind: SmallLaneKind::Dict { digits, dict },
                radix: *radix,
                low,
            }),
            FactorStorage::Dense(values)
                if !factor.high.is_empty()
                    && factor.tail.is_empty()
                    && factor.high.start >= lanes
                    && factor.high.len() <= MAX_SMALL_RADIX.ilog2() as usize =>
            {
                let radix = 1usize << factor.high.len();
                Some(Self {
                    kind: SmallLaneKind::SubRec {
                        values,
                        rec_shift: factor.high.start - lanes,
                        rec_mask: radix - 1,
                    },
                    radix,
                    low,
                })
            }
            _ => None,
        }
    }

    #[inline(always)]
    pub(super) fn bucket(self, g: usize) -> usize {
        match self.kind {
            SmallLaneKind::Dict { digits, .. } => usize::from(digits[g]),
            SmallLaneKind::SubRec {
                rec_shift,
                rec_mask,
                ..
            } => (g >> rec_shift) & rec_mask,
        }
    }

    #[inline(always)]
    pub(super) fn bucket_slice(self, d: usize) -> &'a [F128] {
        let start = d * self.low.low_len;
        match self.kind {
            SmallLaneKind::Dict { dict, .. } => &dict[start..start + self.low.low_len],
            SmallLaneKind::SubRec { values, .. } => &values[start..start + self.low.low_len],
        }
    }
}

/// Access pattern for a general lane-varying factor during a lane round (`round < lanes`).
#[derive(Clone, Copy)]
enum LaneFactorStorage<'a> {
    Dense {
        values: &'a [F128],
        rec_shift: usize,
        rec_mask: usize,
        has_records: bool,
    },
    Dict {
        digits: &'a [u8],
        dict: &'a [F128],
    },
}

#[derive(Clone, Copy)]
pub(super) struct LaneFactorAccess<'a> {
    storage: LaneFactorStorage<'a>,
    pub(super) low: LaneLayout,
}

impl<'a> LaneFactorAccess<'a> {
    pub(super) fn new(factor: &'a Factor, lanes: usize, round: usize) -> Self {
        let low = LaneLayout::new(factor, lanes, round);
        let storage = match &factor.storage {
            FactorStorage::Dict { digits, dict, .. } => LaneFactorStorage::Dict { digits, dict },
            FactorStorage::Dense(values) => {
                let has_records = !factor.high.is_empty();
                let (rec_shift, rec_mask) = if !has_records {
                    (0, 0)
                } else {
                    let high_rem = factor.high.end - factor.high.start;
                    let shift = factor.high.start.saturating_sub(lanes);
                    let mask = if !factor.tail.is_empty() {
                        usize::MAX
                    } else {
                        (1usize << high_rem) - 1
                    };
                    (shift, mask)
                };
                LaneFactorStorage::Dense {
                    values,
                    rec_shift,
                    rec_mask,
                    has_records,
                }
            }
        };
        Self { storage, low }
    }

    #[inline(always)]
    pub(super) fn record_slice(&self, g: usize) -> &'a [F128] {
        match self.storage {
            LaneFactorStorage::Dense {
                values,
                rec_shift,
                rec_mask,
                has_records,
            } => {
                if !has_records {
                    values
                } else {
                    let start = ((g >> rec_shift) & rec_mask) * self.low.low_len;
                    &values[start..start + self.low.low_len]
                }
            }
            LaneFactorStorage::Dict { digits, dict } => {
                let start = usize::from(digits[g]) * self.low.low_len;
                &dict[start..start + self.low.low_len]
            }
        }
    }

    #[inline(always)]
    pub(super) fn pair(&self, slice: &[F128], p: usize) -> (F128, F128) {
        self.low.pair(slice, p)
    }
}

/// Precomputed product of all record-independent lane factors for one lane pair.
pub(super) struct ConstLanePoly {
    pub(super) pair: usize,
    pub(super) coeffs: Vec<F128>,
    pub(super) is_one: bool,
}

pub(super) fn precompute_const_lane(
    accesses: &[LaneFactorAccess<'_>],
    lane_pairs: usize,
) -> (Vec<ConstLanePoly>, Vec<F128>) {
    let deg = accesses.len() + 1;
    let mut active = Vec::with_capacity(lane_pairs);
    let mut sum = vec![ZERO; deg];
    let mut poly = vec![ZERO; deg];

    for p in 0..lane_pairs {
        poly[0] = ONE;
        let mut len = 1usize;
        let mut zero = false;
        for acc in accesses {
            let slice = acc.record_slice(0);
            let (lo, hi) = acc.pair(slice, p);
            if lo == ZERO && hi == ZERO {
                zero = true;
                break;
            }
            len = poly_mul_linear(&mut poly, len, lo, hi);
        }
        if zero {
            continue;
        }
        while len > 1 && poly[len - 1] == ZERO {
            len -= 1;
        }
        if len == 1 && poly[0] == ZERO {
            continue;
        }
        for (dst, &c) in sum[..len].iter_mut().zip(&poly[..len]) {
            *dst += c;
        }
        let is_one = len == 1 && poly[0] == ONE;
        active.push(ConstLanePoly {
            pair: p,
            coeffs: poly[..len].to_vec(),
            is_one,
        });
    }
    while sum.len() > 1 && sum.last() == Some(&ZERO) {
        let _ = sum.pop();
    }
    (active, sum)
}

/// Evaluates `sum_{p in active} (a(p) * b(p)) * const_poly(p)` for two lane slices.
#[inline]
pub(super) fn eval_pair_slices(
    a_layout: LaneLayout,
    sa: &[F128],
    b_layout: LaneLayout,
    sb: &[F128],
    const_polys: &[ConstLanePoly],
    out: &mut [F128],
    deg: usize,
) -> usize {
    out[..deg].fill(ZERO);
    let mut unit0 = F128Accumulator::default();
    let mut unit1_val = F128Accumulator::default();
    let mut unit2 = F128Accumulator::default();
    let mut gen = [F128Accumulator::default(); MAX_STACK_FACTORS];
    let mut has_gen = false;

    for cp in const_polys {
        let p = cp.pair;
        let (a0, a1) = a_layout.pair(sa, p);
        if a0 == ZERO && a1 == ZERO {
            continue;
        }
        let (b0, b1) = b_layout.pair(sb, p);
        if b0 == ZERO && b1 == ZERO {
            continue;
        }
        let da = a0 + a1;
        let db = b0 + b1;
        if cp.is_one {
            unit0.fmadd(a0, b0);
            unit1_val.fmadd(a1, b1);
            unit2.fmadd(da, db);
        } else {
            has_gen = true;
            let ab0 = a0 * b0;
            let ab2 = da * db;
            let ab1 = ab0 + a1 * b1 + ab2;
            for (k, &ck) in cp.coeffs.iter().enumerate() {
                if ck != ZERO {
                    gen[k].fmadd(ab0, ck);
                    gen[k + 1].fmadd(ab1, ck);
                    gen[k + 2].fmadd(ab2, ck);
                }
            }
        }
    }
    let u0 = unit0.reduce();
    let u2 = unit2.reduce();
    let u1 = u0 + unit1_val.reduce() + u2;
    out[0] = u0;
    out[1] = u1;
    out[2] = u2;
    if has_gen {
        for (dst, acc) in out[..deg].iter_mut().zip(&gen[..deg]) {
            *dst += acc.reduce();
        }
    }
    deg
}

#[inline]
pub(super) fn eval_var_lane_multi(
    var_accesses: &[LaneFactorAccess<'_>],
    const_polys: &[ConstLanePoly],
    g: usize,
    out: &mut [F128],
    deg: usize,
) -> usize {
    match var_accesses {
        [a, b] => eval_pair_slices(
            a.low,
            a.record_slice(g),
            b.low,
            b.record_slice(g),
            const_polys,
            out,
            deg,
        ),
        many if many.len() <= MAX_STACK_FACTORS && deg <= MAX_STACK_FACTORS => {
            out[..deg].fill(ZERO);
            let mut slices: [&[F128]; MAX_STACK_FACTORS] = [&[]; MAX_STACK_FACTORS];
            for (dst, acc) in slices.iter_mut().zip(many) {
                *dst = acc.record_slice(g);
            }
            let mut accs = [F128Accumulator::default(); MAX_STACK_FACTORS];
            let mut prod = [ZERO; MAX_STACK_FACTORS];
            for cp in const_polys {
                let p = cp.pair;
                let (lo0, hi0) = many[0].pair(slices[0], p);
                if lo0 == ZERO && hi0 == ZERO {
                    continue;
                }
                prod[0] = lo0;
                prod[1] = lo0 + hi0;
                let mut len = if prod[1] == ZERO { 1 } else { 2 };
                let mut zero = false;
                for (acc, &slice) in many[1..].iter().zip(&slices[1..many.len()]) {
                    let (lo, hi) = acc.pair(slice, p);
                    if lo == ZERO && hi == ZERO {
                        zero = true;
                        break;
                    }
                    len = poly_mul_linear(&mut prod, len, lo, hi);
                }
                if zero {
                    continue;
                }
                if cp.is_one {
                    for (acc, &v) in accs[..len].iter_mut().zip(&prod[..len]) {
                        acc.add(v);
                    }
                } else {
                    for (k, &ck) in cp.coeffs.iter().enumerate() {
                        if ck != ZERO {
                            for (i, &v) in prod[..len].iter().enumerate() {
                                if v != ZERO {
                                    accs[k + i].fmadd(v, ck);
                                }
                            }
                        }
                    }
                }
            }
            for (dst, acc) in out[..deg].iter_mut().zip(&accs[..deg]) {
                *dst = acc.reduce();
            }
            deg
        }
        many => {
            out[..deg].fill(ZERO);
            let slices: Vec<&[F128]> = many.iter().map(|acc| acc.record_slice(g)).collect();
            let mut prod = vec![ZERO; deg];
            for cp in const_polys {
                let p = cp.pair;
                let (lo0, hi0) = many[0].pair(slices[0], p);
                if lo0 == ZERO && hi0 == ZERO {
                    continue;
                }
                prod[0] = lo0;
                prod[1] = lo0 + hi0;
                let mut len = if prod[1] == ZERO { 1 } else { 2 };
                let mut zero = false;
                for (acc, &slice) in many[1..].iter().zip(&slices[1..]) {
                    let (lo, hi) = acc.pair(slice, p);
                    if lo == ZERO && hi == ZERO {
                        zero = true;
                        break;
                    }
                    len = poly_mul_linear(&mut prod, len, lo, hi);
                }
                if zero {
                    continue;
                }
                for (k, &ck) in cp.coeffs.iter().enumerate() {
                    if ck != ZERO {
                        for (i, &v) in prod[..len].iter().enumerate() {
                            out[k + i] += super::super::mul(v, ck);
                        }
                    }
                }
            }
            deg
        }
    }
}

#[inline]
pub(super) fn convolve_single(
    layout: LaneLayout,
    v_reduced: &[F128],
    const_polys: &[ConstLanePoly],
    dst: &mut [F128Accumulator],
) {
    for cp in const_polys {
        let (lo, hi) = layout.pair(v_reduced, cp.pair);
        if lo == ZERO && hi == ZERO {
            continue;
        }
        let slope = lo + hi;
        if cp.is_one {
            dst[0].add(lo);
            dst[1].add(slope);
        } else {
            for (k, &ck) in cp.coeffs.iter().enumerate() {
                if ck != ZERO {
                    if lo != ZERO {
                        dst[k].fmadd(lo, ck);
                    }
                    if slope != ZERO {
                        dst[k + 1].fmadd(slope, ck);
                    }
                }
            }
        }
    }
}
