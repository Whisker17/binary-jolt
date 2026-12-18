//! Factor storage, dictionary compression, and folding for [`PortFamilyEngine`].

use binary_jolt_kernels::link::FamilyFactor;
use jolt_field::{Accumulator, F128Accumulator, F128};
use jolt_utils::unsafe_allocate_zero_vec;
use rayon::prelude::*;
use std::ops::Range;
use std::sync::Arc;

pub(super) const ZERO: F128 = F128::from_raw(0);
pub(super) const ONE: F128 = F128::from_raw(1);
pub(super) const SERIAL_FOLD: usize = 4096;
/// Factors larger than this fold across threads into a fresh half-sized buffer
/// when few factors are active; smaller factors fold in place in parallel.
pub(super) const PARALLEL_FOLD_THRESHOLD: usize = 1 << 19;

#[inline]
pub(super) fn mul(a: F128, b: F128) -> F128 {
    if a == ZERO || b == ZERO {
        ZERO
    } else if a == ONE {
        b
    } else if b == ONE {
        a
    } else {
        a * b
    }
}

#[inline(always)]
pub(super) fn fold_pair(low: F128, high: F128, r: F128) -> F128 {
    let diff = low + high;
    if diff == ZERO {
        low
    } else {
        low + r * diff
    }
}

#[inline]
pub(super) fn add_pairs([a, b]: [F128; 2], [c, d]: [F128; 2]) -> [F128; 2] {
    [a + c, b + d]
}

/// Multiplies `acc[..len]` by linear polynomial `lo + (lo + hi) * X` in place,
/// returning the new length.
#[inline(always)]
pub(super) fn poly_mul_linear(acc: &mut [F128], len: usize, lo: F128, hi: F128) -> usize {
    let slope = lo + hi;
    if slope == ZERO {
        if lo == ZERO {
            acc[0] = ZERO;
            return 1;
        }
        if lo != ONE {
            for c in &mut acc[..len] {
                *c *= lo;
            }
        }
        return len;
    }
    let mut prev = acc[0];
    acc[0] = prev * lo;
    for c in &mut acc[1..len] {
        let cur = *c;
        let mut sum = F128Accumulator::default();
        sum.fmadd(cur, lo);
        sum.fmadd(prev, slope);
        *c = sum.reduce();
        prev = cur;
    }
    acc[len] = prev * slope;
    len + 1
}

#[derive(Clone, Copy)]
pub(super) struct Window {
    pub(super) low_shift: usize,
    pub(super) low_mask: usize,
    pub(super) low_width: usize,
    pub(super) high_shift: usize,
    pub(super) high_mask: usize,
}

impl Window {
    #[inline(always)]
    pub(super) fn index(self, row: usize) -> usize {
        ((row >> self.low_shift) & self.low_mask)
            | (((row >> self.high_shift) & self.high_mask) << self.low_width)
    }
}

/// Builder input for one factor of a port family: either dense or a single-chunk
/// dictionary-compressed pointer table (`digits[g] -> dict[d * width..(d+1) * width]`).
pub(in super::super) enum FactorInput {
    Dense(FamilyFactor),
    Dict {
        low: Range<usize>,
        high: Range<usize>,
        digits: Arc<[u8]>,
        dict: Vec<F128>,
        radix: usize,
        tail: Vec<F128>,
    },
}

impl FactorInput {
    #[cfg(test)]
    pub(in super::super) fn low(&self) -> &Range<usize> {
        match self {
            Self::Dense(f) => &f.low,
            Self::Dict { low, .. } => low,
        }
    }

    #[cfg(test)]
    pub(in super::super) fn high(&self) -> &Range<usize> {
        match self {
            Self::Dense(f) => &f.high,
            Self::Dict { high, .. } => high,
        }
    }

    #[cfg(test)]
    pub(in super::super) fn at(&self, index: usize) -> F128 {
        match self {
            Self::Dense(f) => f.at(index),
            Self::Dict {
                low,
                digits,
                dict,
                tail,
                ..
            } => {
                let low_len = 1usize << low.len();
                let g = index >> low.len();
                let l = index & (low_len - 1);
                if let Some(&d) = digits.get(g) {
                    dict[usize::from(d) * low_len + l]
                } else {
                    tail.get(l).copied().unwrap_or(ZERO)
                }
            }
        }
    }
}

#[derive(Clone)]
pub(super) enum FactorStorage {
    Dense(Vec<F128>),
    /// Dictionary-compressed record factor: `digits.len() == live`,
    /// `dict.len() == radix * stride`, `stride == 1 << remaining_low_vars`.
    Dict {
        digits: Arc<[u8]>,
        dict: Vec<F128>,
        radix: usize,
        stride: usize,
    },
}

#[derive(Clone)]
pub(super) struct Factor {
    pub(super) low: Range<usize>,
    pub(super) high: Range<usize>,
    pub(super) storage: FactorStorage,
    pub(super) tail: Vec<F128>,
    /// True when the factor vanishes past `live` (e.g., flags / tiles).
    pub(super) vanishes_tail: bool,
    /// Heuristic flag for binary `{0, 1}` vanishing indicators (sorted first for zero-skip).
    pub(super) is_indicator: bool,
}

impl Factor {
    pub(super) fn from_family(factor: FamilyFactor) -> Self {
        let vanishes_tail = !factor.tail.is_empty() && factor.tail.iter().all(|&v| v == ZERO);
        let is_indicator = vanishes_tail
            && factor.low.is_empty()
            && factor
                .values
                .iter()
                .take(32)
                .all(|&v| v == ZERO || v == ONE);
        Self {
            low: factor.low,
            high: factor.high,
            storage: FactorStorage::Dense(factor.values),
            tail: factor.tail,
            vanishes_tail,
            is_indicator,
        }
    }

    pub(super) fn from_input(input: FactorInput) -> Self {
        match input {
            FactorInput::Dense(factor) => Self::from_family(factor),
            FactorInput::Dict {
                low,
                high,
                digits,
                dict,
                radix,
                tail,
            } => {
                let stride = 1usize << low.len();
                let vanishes_tail = !tail.is_empty() && tail.iter().all(|&v| v == ZERO);
                let is_indicator =
                    vanishes_tail && low.is_empty() && dict.iter().all(|&v| v == ZERO || v == ONE);
                Self {
                    low,
                    high,
                    storage: FactorStorage::Dict {
                        digits,
                        dict,
                        radix,
                        stride,
                    },
                    tail,
                    vanishes_tail,
                    is_indicator,
                }
            }
        }
    }

    pub(super) fn logical_len(&self) -> usize {
        match &self.storage {
            FactorStorage::Dense(values) => values.len(),
            FactorStorage::Dict { digits, stride, .. } => digits.len() * stride,
        }
    }

    pub(super) fn dict_valid(&self) -> bool {
        match &self.storage {
            FactorStorage::Dense(_) => true,
            FactorStorage::Dict {
                digits,
                dict,
                radix,
                stride,
            } => {
                *radix > 0
                    && *radix <= 256
                    && *stride == (1usize << self.low.len())
                    && dict.len() == radix * stride
                    && digits.iter().all(|&d| usize::from(d) < *radix)
            }
        }
    }

    pub(super) fn to_family(&self) -> FamilyFactor {
        let values = match &self.storage {
            FactorStorage::Dense(values) => values.clone(),
            FactorStorage::Dict {
                digits,
                dict,
                stride,
                ..
            } => {
                let mut out = unsafe_allocate_zero_vec::<F128>(digits.len() * stride);
                for (dst, &d) in out.chunks_exact_mut(*stride).zip(digits.iter()) {
                    let start = usize::from(d) * stride;
                    dst.copy_from_slice(&dict[start..start + stride]);
                }
                out
            }
        };
        FamilyFactor {
            low: self.low.clone(),
            high: self.high.clone(),
            values,
            tail: self.tail.clone(),
        }
    }

    pub(super) fn materialize_dense(&mut self) {
        if let FactorStorage::Dict {
            digits,
            dict,
            stride,
            ..
        } = &self.storage
        {
            let mut out = unsafe_allocate_zero_vec::<F128>(digits.len() * stride);
            for (dst, &d) in out.chunks_exact_mut(*stride).zip(digits.iter()) {
                let start = usize::from(d) * stride;
                dst.copy_from_slice(&dict[start..start + stride]);
            }
            self.storage = FactorStorage::Dense(out);
        }
    }

    #[inline(always)]
    pub(super) fn at(&self, index: usize) -> F128 {
        match &self.storage {
            FactorStorage::Dense(values) => match values.get(index) {
                Some(&value) => value,
                None => self
                    .tail
                    .get(index % self.tail.len().max(1))
                    .copied()
                    .unwrap_or(ZERO),
            },
            FactorStorage::Dict {
                digits,
                dict,
                stride,
                ..
            } => {
                let shift = stride.trailing_zeros();
                let g = index >> shift;
                let l = index & (stride - 1);
                if let Some(&d) = digits.get(g) {
                    dict[usize::from(d) * stride + l]
                } else {
                    self.tail.get(l).copied().unwrap_or(ZERO)
                }
            }
        }
    }

    #[inline]
    pub(super) fn depends(&self, variable: usize) -> bool {
        self.low.contains(&variable) || self.high.contains(&variable)
    }

    #[inline]
    pub(super) fn width(&self) -> usize {
        self.low.len() + self.high.len()
    }

    #[inline]
    pub(super) fn remaining(&self, round: usize) -> usize {
        let from = |range: &Range<usize>| range.end.saturating_sub(range.start.max(round));
        from(&self.low) + from(&self.high)
    }

    #[inline]
    pub(super) fn pending(&self, bound: usize, round: usize) -> bool {
        let before = |range: &Range<usize>| range.start.max(bound) < range.end.min(round);
        before(&self.low) || before(&self.high)
    }

    #[inline]
    pub(super) fn depends_in(&self, range: Range<usize>) -> bool {
        self.low.start < range.end && range.start < self.low.end
            || self.high.start < range.end && range.start < self.high.end
    }

    pub(super) fn window(&self, round: usize) -> Window {
        let low_start = self.low.start.max(round);
        let high_start = self.high.start.max(round);
        let low_width = self.low.end.saturating_sub(low_start);
        let high_width = self.high.end.saturating_sub(high_start);
        Window {
            low_shift: low_start - round,
            low_mask: (1usize << low_width) - 1,
            low_width,
            high_shift: high_start - round,
            high_mask: if self.tail.is_empty() {
                (1usize << high_width) - 1
            } else {
                usize::MAX
            },
        }
    }

    pub(super) fn masses(&self) -> [F128; 2] {
        match &self.storage {
            FactorStorage::Dense(values) => {
                let sum = |start: usize, slice: &[F128]| {
                    let mut masses = [ZERO; 2];
                    for (index, &value) in (start..).zip(slice) {
                        masses[index & 1] += value;
                    }
                    masses
                };
                if values.len() <= SERIAL_FOLD {
                    sum(0, values)
                } else {
                    (values.par_chunks(SERIAL_FOLD).enumerate())
                        .map(|(chunk, slice)| sum(chunk * SERIAL_FOLD, slice))
                        .reduce(|| [ZERO; 2], add_pairs)
                }
            }
            FactorStorage::Dict {
                digits,
                dict,
                stride,
                ..
            } => {
                let mut masses = [ZERO; 2];
                for (g, &d) in digits.iter().enumerate() {
                    let base = usize::from(d) * stride;
                    for l in 0..*stride {
                        let idx = g * stride + l;
                        masses[idx & 1] += dict[base + l];
                    }
                }
                masses
            }
        }
    }

    pub(super) fn fold(
        &mut self,
        variable: usize,
        lanes: usize,
        challenge: F128,
        masses: Option<&mut [F128; 2]>,
        parallel: bool,
    ) {
        match &mut self.storage {
            FactorStorage::Dense(_) => {
                if parallel {
                    self.fold_dense_parallel(challenge, masses);
                } else {
                    self.fold_dense_in_place(challenge, masses);
                }
            }
            FactorStorage::Dict {
                digits,
                dict,
                radix,
                stride,
            } => {
                if variable < lanes {
                    F128::fold_adjacent_assign(dict, challenge);
                    *stride /= 2;
                    dict.truncate(*radix * *stride);
                    self.fold_tail(challenge);
                    if let Some(m) = masses {
                        *m = self.masses();
                    }
                } else {
                    // First record bind: `stride == 1`, fold pairs directly into half-sized dense.
                    debug_assert_eq!(*stride, 1);
                    let tail = self.tail.first().copied().unwrap_or(ZERO);
                    let len = digits.len();
                    let pairs = len.div_ceil(2);
                    let full_pairs = len / 2;
                    let has_odd = len & 1 == 1;
                    let mut folded = unsafe_allocate_zero_vec::<F128>(pairs);
                    let summed = masses.is_some();
                    let mut sums = if parallel && full_pairs > SERIAL_FOLD {
                        let dict_ref: &[F128] = dict;
                        folded[..full_pairs]
                            .par_chunks_mut(SERIAL_FOLD)
                            .zip(digits[..2 * full_pairs].par_chunks(2 * SERIAL_FOLD))
                            .enumerate()
                            .map(|(chunk, (dst, src))| {
                                let start = chunk * SERIAL_FOLD;
                                let mut s = [ZERO; 2];
                                for (offset, (&[a, b], out)) in src
                                    .as_chunks::<2>()
                                    .0
                                    .iter()
                                    .zip(dst.iter_mut())
                                    .enumerate()
                                {
                                    let v = fold_pair(
                                        dict_ref[usize::from(a)],
                                        dict_ref[usize::from(b)],
                                        challenge,
                                    );
                                    *out = v;
                                    if summed {
                                        s[(start + offset) & 1] += v;
                                    }
                                }
                                s
                            })
                            .reduce(|| [ZERO; 2], add_pairs)
                    } else {
                        let mut s = [ZERO; 2];
                        for i in 0..full_pairs {
                            let lo = dict[usize::from(digits[2 * i])];
                            let hi = dict[usize::from(digits[2 * i + 1])];
                            let v = fold_pair(lo, hi, challenge);
                            folded[i] = v;
                            if summed {
                                s[i & 1] += v;
                            }
                        }
                        s
                    };
                    if has_odd {
                        let v =
                            fold_pair(dict[usize::from(digits[2 * full_pairs])], tail, challenge);
                        folded[full_pairs] = v;
                        if summed {
                            sums[full_pairs & 1] += v;
                        }
                    }
                    self.storage = FactorStorage::Dense(folded);
                    self.fold_tail(challenge);
                    if let Some(m) = masses {
                        *m = sums;
                    }
                }
            }
        }
    }

    fn fold_dense_in_place(&mut self, challenge: F128, masses: Option<&mut [F128; 2]>) {
        let FactorStorage::Dense(values) = &mut self.storage else {
            return;
        };
        let tail = self.tail.first().copied().unwrap_or(ZERO);
        let len = values.len();
        let pairs = len.div_ceil(2);
        let full_pairs = len / 2;
        let has_odd = len & 1 == 1;
        let mut sums = [ZERO; 2];

        if masses.is_some() {
            for i in 0..full_pairs {
                let v = fold_pair(values[2 * i], values[2 * i + 1], challenge);
                values[i] = v;
                sums[i & 1] += v;
            }
        } else if !self.is_indicator {
            F128::fold_adjacent_assign(values, challenge);
        } else {
            for i in 0..full_pairs {
                values[i] = fold_pair(values[2 * i], values[2 * i + 1], challenge);
            }
        }
        if has_odd {
            let v = fold_pair(values[2 * full_pairs], tail, challenge);
            values[full_pairs] = v;
            if masses.is_some() {
                sums[full_pairs & 1] += v;
            }
        }
        values.truncate(pairs);
        if values.capacity() >= 65_536 && values.len() * 4 <= values.capacity() {
            values.shrink_to_fit();
        }
        self.fold_tail(challenge);
        if let Some(masses) = masses {
            *masses = sums;
        }
    }

    fn fold_dense_parallel(&mut self, challenge: F128, masses: Option<&mut [F128; 2]>) {
        let FactorStorage::Dense(values) = &self.storage else {
            return;
        };
        let tail = self.tail.first().copied().unwrap_or(ZERO);
        let pairs = values.len().div_ceil(2);
        let full_pairs = values.len() / 2;
        let has_odd = values.len() & 1 == 1;
        let mut folded = unsafe_allocate_zero_vec::<F128>(pairs);
        let summed = masses.is_some();

        let fold_slice = |start: usize, src: &[F128], dst: &mut [F128]| -> [F128; 2] {
            let mut sums = [ZERO; 2];
            let chunks = src.as_chunks::<2>().0;
            if summed {
                for (offset, (&[lo, hi], out)) in chunks.iter().zip(dst.iter_mut()).enumerate() {
                    let v = fold_pair(lo, hi, challenge);
                    *out = v;
                    sums[(start + offset) & 1] += v;
                }
            } else {
                for (&[lo, hi], out) in chunks.iter().zip(dst.iter_mut()) {
                    *out = fold_pair(lo, hi, challenge);
                }
            }
            sums
        };

        let mut sums = folded[..full_pairs]
            .par_chunks_mut(SERIAL_FOLD)
            .zip(values[..2 * full_pairs].par_chunks(2 * SERIAL_FOLD))
            .enumerate()
            .map(|(chunk, (dst, src))| fold_slice(chunk * SERIAL_FOLD, src, dst))
            .reduce(|| [ZERO; 2], add_pairs);
        if has_odd {
            let v = fold_pair(values[2 * full_pairs], tail, challenge);
            folded[full_pairs] = v;
            if summed {
                sums[full_pairs & 1] += v;
            }
        }
        self.storage = FactorStorage::Dense(folded);
        self.fold_tail(challenge);
        if let Some(masses) = masses {
            *masses = sums;
        }
    }

    fn fold_tail(&mut self, challenge: F128) {
        if self.tail.len() > 1 {
            let pairs = self.tail.len() / 2;
            for i in 0..pairs {
                self.tail[i] = fold_pair(self.tail[2 * i], self.tail[2 * i + 1], challenge);
            }
            self.tail.truncate(pairs);
        }
    }
}
