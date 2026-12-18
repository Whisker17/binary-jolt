//! Shared low-first slot sum-check over complete folds and sparse public routing tensors.

use super::shape::{RouteEntry, RouterError, RouterShape};
use jolt_field::{Accumulator, F128Accumulator, F128};
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{ProveRounds, SumcheckError};
use jolt_utils::unsafe_allocate_zero_vec;
use rayon::prelude::*;
use std::cmp::Ordering;

const ZERO: F128 = F128::from_raw(0);
const ONE: F128 = F128::from_raw(1);

/// Canonical low-first occupancy and compact source-list schedule for one router.
#[derive(Clone, Debug)]
pub struct ShortShapeSchedule {
    occupied: Vec<usize>,
    slots: usize,
}

/// The compact cube presented to one round after its preceding bind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShortRoundRecipe {
    pub length: usize,
    pub active: bool,
    pub bind_previous: bool,
    pub alternate: bool,
}

impl ShortShapeSchedule {
    pub fn new(shape: &RouterShape) -> Self {
        Self {
            occupied: shape.slot_map().iter().map(|&(slot, _)| slot).collect(),
            slots: shape.slots(),
        }
    }

    /// The inner descriptor carries the exact canonical occupied-slot mask.
    pub fn from_mask(occupied: u32, slots: usize) -> Result<Self, RouterError> {
        if slots > 32 {
            return Err(RouterError::SlotCount {
                expected: 32,
                actual: slots,
            });
        }
        if slots < 32 && occupied >> slots != 0 {
            return Err(RouterError::SlotCount {
                expected: slots,
                actual: (32 - occupied.leading_zeros()) as usize,
            });
        }
        Ok(Self {
            occupied: (0..slots)
                .filter(|&slot| occupied & (1 << slot) != 0)
                .collect(),
            slots,
        })
    }

    pub fn active(&self, slot: usize) -> bool {
        self.occupied.binary_search(&slot).is_ok()
    }

    pub fn round(&self, slot: usize) -> Option<ShortRoundRecipe> {
        if slot >= self.slots {
            return None;
        }
        let bound = self.occupied.partition_point(|&occupied| occupied < slot);
        Some(ShortRoundRecipe {
            length: 1 << (self.occupied.len() - bound),
            active: self.active(slot),
            bind_previous: slot != 0 && self.active(slot - 1),
            alternate: bound % 2 != 0,
        })
    }
}

struct ShapeState {
    schedule: ShortShapeSchedule,
    tables: ShapeTables,
    sum: F128,
    scalar: F128,
    polynomial: [F128; 3],
}

struct SparseTable {
    values: Vec<(usize, F128)>,
    buffer: Vec<(usize, F128)>,
}

impl SparseTable {
    fn new(values: Vec<(usize, F128)>) -> Self {
        let buffer = Vec::with_capacity(values.len());
        Self { values, buffer }
    }

    fn pairs(&self) -> SparsePairs<'_> {
        SparsePairs {
            values: &self.values,
        }
    }

    fn bind(&mut self, challenge: F128) {
        self.buffer.clear();
        for (index, [left, right]) in (SparsePairs {
            values: &self.values,
        }) {
            let value = left + challenge * (left + right);
            if value != ZERO {
                self.buffer.push((index, value));
            }
        }
        std::mem::swap(&mut self.values, &mut self.buffer);
    }

    fn final_value(&self) -> F128 {
        self.values.first().map_or(ZERO, |&(_, value)| value)
    }
}

struct SparsePairs<'a> {
    values: &'a [(usize, F128)],
}

impl Iterator for SparsePairs<'_> {
    type Item = (usize, [F128; 2]);

    fn next(&mut self) -> Option<Self::Item> {
        let &(index, value) = self.values.first()?;
        self.values = &self.values[1..];
        let mut pair = [ZERO; 2];
        pair[index & 1] = value;
        if let Some(&(next, value)) = self.values.first() {
            if next >> 1 == index >> 1 {
                pair[next & 1] = value;
                self.values = &self.values[1..];
            }
        }
        Some((index >> 1, pair))
    }
}

enum ShapeTables {
    Dense {
        fold: Vec<F128>,
        weight: Vec<F128>,
        fold_buffer: Vec<F128>,
        weight_buffer: Vec<F128>,
    },
    Sparse {
        fold: SparseTable,
        weight: SparseTable,
    },
}

impl ShapeTables {
    fn new(shape: &RouterShape, fold: Vec<F128>, output_weights: &[F128]) -> Self {
        let mut weight = unsafe_allocate_zero_vec(shape.fold_len());
        let mut routed = vec![0u64; fold.len().div_ceil(64)];
        let mut weight_support = 0;
        let source_bits = shape.sources().len() << 6;
        let selectors = shape.selectors();
        if source_bits <= 2048 && selectors <= 2048 {
            let source_map: Vec<usize> = (0..source_bits).map(|s| shape.fold_index(s, 0)).collect();
            let selector_map: Vec<usize> = (0..selectors).map(|h| shape.fold_index(0, h)).collect();
            for &RouteEntry {
                column: output,
                source,
                selector,
            } in shape.route()
            {
                let index = source_map[source] | selector_map[selector];
                let word = index >> 6;
                let bit = 1u64 << (index & 63);
                if routed[word] & bit == 0 {
                    routed[word] |= bit;
                    weight_support += 1;
                }
                weight[index] += output_weights[output];
            }
        } else {
            for &RouteEntry {
                column: output,
                source,
                selector,
            } in shape.route()
            {
                let index = shape.fold_index(source, selector);
                let word = index >> 6;
                let bit = 1u64 << (index & 63);
                if routed[word] & bit == 0 {
                    routed[word] |= bit;
                    weight_support += 1;
                }
                weight[index] += output_weights[output];
            }
        }
        let sparse_limit = fold.len() / 2;
        if weight_support <= sparse_limit {
            let max_fold = sparse_limit - weight_support;
            let mut sparse_fold = Vec::new();
            let mut too_dense = false;
            for (index, &value) in fold.iter().enumerate() {
                if value != ZERO {
                    if sparse_fold.len() >= max_fold {
                        too_dense = true;
                        break;
                    }
                    sparse_fold.push((index, value));
                }
            }
            if !too_dense {
                let mut sparse_weight = Vec::with_capacity(weight_support);
                for (word_idx, &bits_init) in routed.iter().enumerate() {
                    let mut bits = bits_init;
                    let base = word_idx << 6;
                    while bits != 0 {
                        let bit = bits.trailing_zeros() as usize;
                        let index = base + bit;
                        sparse_weight.push((index, weight[index]));
                        bits &= bits - 1;
                    }
                }
                return Self::Sparse {
                    fold: SparseTable::new(sparse_fold),
                    weight: SparseTable::new(sparse_weight),
                };
            }
        }
        let half = fold.len() / 2;
        Self::Dense {
            fold,
            weight,
            fold_buffer: unsafe_allocate_zero_vec(half),
            weight_buffer: unsafe_allocate_zero_vec(half),
        }
    }

    fn sum(&self) -> F128 {
        match self {
            Self::Dense { fold, weight, .. } if fold.len() <= 4096 => {
                let mut sum = F128Accumulator::default();
                for (&fold, &weight) in fold.iter().zip(weight) {
                    sum.fmadd(fold, weight);
                }
                sum.reduce()
            }
            Self::Dense { fold, weight, .. } => fold
                .par_chunks(4096)
                .zip(weight.par_chunks(4096))
                .map(|(fold, weight)| {
                    let mut sum = F128Accumulator::default();
                    for (&fold, &weight) in fold.iter().zip(weight) {
                        sum.fmadd(fold, weight);
                    }
                    sum
                })
                .reduce(F128Accumulator::default, |mut left, right| {
                    left.merge(right);
                    left
                })
                .reduce(),
            Self::Sparse { fold, weight } => {
                let mut sum = F128Accumulator::default();
                let mut weights = weight.values.iter().peekable();
                for &(index, value) in &fold.values {
                    while weights.peek().is_some_and(|&&(key, _)| key < index) {
                        let _ = weights.next();
                    }
                    if let Some(&&(key, weight)) = weights.peek() {
                        if key == index {
                            sum.fmadd(value, weight);
                        }
                    }
                }
                sum.reduce()
            }
        }
    }

    fn bind(&mut self, challenge: F128) {
        match self {
            Self::Dense {
                fold,
                weight,
                fold_buffer,
                weight_buffer,
            } => {
                let half = fold.len() / 2;
                fold_buffer.truncate(half);
                weight_buffer.truncate(half);
                if half <= 4096 {
                    for (((fold_out, weight_out), fold), weight) in fold_buffer
                        .iter_mut()
                        .zip(weight_buffer.iter_mut())
                        .zip(fold.as_chunks::<2>().0.iter())
                        .zip(weight.as_chunks::<2>().0.iter())
                    {
                        *fold_out = fold[0] + challenge * (fold[0] + fold[1]);
                        *weight_out = weight[0] + challenge * (weight[0] + weight[1]);
                    }
                } else {
                    fold_buffer
                        .par_chunks_mut(4096)
                        .zip(weight_buffer.par_chunks_mut(4096))
                        .zip(fold.par_chunks(8192))
                        .zip(weight.par_chunks(8192))
                        .for_each(|(((fold_out, weight_out), fold), weight)| {
                            for (((fold_out, weight_out), fold), weight) in fold_out
                                .iter_mut()
                                .zip(weight_out)
                                .zip(fold.as_chunks::<2>().0.iter())
                                .zip(weight.as_chunks::<2>().0.iter())
                            {
                                *fold_out = fold[0] + challenge * (fold[0] + fold[1]);
                                *weight_out = weight[0] + challenge * (weight[0] + weight[1]);
                            }
                        });
                }
                std::mem::swap(fold, fold_buffer);
                std::mem::swap(weight, weight_buffer);
            }
            Self::Sparse { fold, weight } => {
                fold.bind(challenge);
                weight.bind(challenge);
            }
        }
    }

    fn message(&self) -> [F128; 2] {
        match self {
            Self::Dense { fold, weight, .. } if fold.len() <= 4096 => {
                let mut sums = [F128Accumulator::default(); 2];
                for (fold, weight) in fold
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .zip(weight.as_chunks::<2>().0.iter())
                {
                    sums[0].fmadd(fold[0], weight[0]);
                    sums[1].fmadd(fold[0] + fold[1], weight[0] + weight[1]);
                }
                sums.map(Accumulator::reduce)
            }
            Self::Dense { fold, weight, .. } => fold
                .par_chunks(4096)
                .zip(weight.par_chunks(4096))
                .map(|(fold, weight)| {
                    let mut sums = [F128Accumulator::default(); 2];
                    for (fold, weight) in fold
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .zip(weight.as_chunks::<2>().0.iter())
                    {
                        sums[0].fmadd(fold[0], weight[0]);
                        sums[1].fmadd(fold[0] + fold[1], weight[0] + weight[1]);
                    }
                    sums
                })
                .reduce(
                    || [F128Accumulator::default(); 2],
                    |mut left, right| {
                        for (left, right) in left.iter_mut().zip(right) {
                            left.merge(right);
                        }
                        left
                    },
                )
                .map(Accumulator::reduce),
            Self::Sparse { fold, weight } => {
                let mut folds = fold.pairs().peekable();
                let mut weights = weight.pairs().peekable();
                let mut sums = [F128Accumulator::default(); 2];
                while let (Some(&(fold_index, fold)), Some(&(weight_index, weight))) =
                    (folds.peek(), weights.peek())
                {
                    match fold_index.cmp(&weight_index) {
                        Ordering::Less => {
                            let _ = folds.next();
                        }
                        Ordering::Greater => {
                            let _ = weights.next();
                        }
                        Ordering::Equal => {
                            let _ = folds.next();
                            let _ = weights.next();
                            sums[0].fmadd(fold[0], weight[0]);
                            sums[1].fmadd(fold[0] + fold[1], weight[0] + weight[1]);
                        }
                    }
                }
                sums.map(Accumulator::reduce)
            }
        }
    }

    fn final_values(&self) -> (F128, F128) {
        match self {
            Self::Dense { fold, weight, .. } => (fold[0], weight[0]),
            Self::Sparse { fold, weight } => (fold.final_value(), weight.final_value()),
        }
    }
}

impl ShapeState {
    fn bind(&mut self, slot: usize, challenge: F128) {
        if !self.schedule.active(slot) {
            self.scalar *= ONE + challenge;
            return;
        }
        self.sum =
            self.polynomial[0] + challenge * (self.polynomial[1] + challenge * self.polynomial[2]);
        self.tables.bind(challenge);
    }

    fn message(&mut self, slot: usize) -> [F128; 3] {
        if !self.schedule.active(slot) {
            let constant = self.scalar * self.sum;
            return [constant, constant, ZERO];
        }
        let [constant, leading] = self.tables.message();
        self.polynomial = [constant, self.sum + leading, leading];
        self.polynomial.map(|value| self.scalar * value)
    }
}

/// One degree-two member over shared slots, storing only each shape's occupied cube.
/// Complete fold tables and public route supports are checked before allocation.
pub struct RouterShortCore {
    shapes: Vec<ShapeState>,
    slots: usize,
    input_claim: F128,
    next: usize,
    values: Option<Vec<(F128, F128)>>,
    failed: bool,
}

impl RouterShortCore {
    /// Builds each `W` by scattering the explicit column weights over the shape's
    /// route set, one weight per output in `0..2^log_outputs`. Checks one complete
    /// fold per shape, common slot counts and output-weight dimensions. Agreement
    /// of the supplied folds with the committed source is required of the caller,
    /// not checked. Detection rests on the verifier's final evaluation check
    /// against the committed source, with the sum-check's soundness error.
    pub fn with_output_weights(
        shapes: &[RouterShape],
        output_weights: &[F128],
        folds: Vec<Vec<F128>>,
    ) -> Result<Self, RouterError> {
        let first = shapes.first().ok_or(RouterError::EmptyShapes)?;
        if folds.len() != shapes.len() {
            return Err(RouterError::TableLength {
                table: "fold list",
                expected: shapes.len(),
                actual: folds.len(),
            });
        }
        let slots = first.slots();
        for (shape, fold) in shapes.iter().zip(&folds) {
            if shape.slots() != slots {
                return Err(RouterError::SlotCount {
                    expected: slots,
                    actual: shape.slots(),
                });
            }
            if output_weights.len() != 1 << shape.log_outputs() {
                return Err(RouterError::TableLength {
                    table: "output weights",
                    expected: 1 << shape.log_outputs(),
                    actual: output_weights.len(),
                });
            }
            if fold.len() != shape.fold_len() {
                return Err(RouterError::TableLength {
                    table: "fold",
                    expected: shape.fold_len(),
                    actual: fold.len(),
                });
            }
        }
        let build_state = |(shape, fold): (&RouterShape, Vec<F128>)| {
            let tables = ShapeTables::new(shape, fold, output_weights);
            let sum = tables.sum();
            ShapeState {
                schedule: ShortShapeSchedule::new(shape),
                tables,
                sum,
                scalar: ONE,
                polynomial: [ZERO; 3],
            }
        };
        let total_fold: usize = folds.iter().map(Vec::len).sum();
        let states: Vec<ShapeState> = if shapes.len() > 1 && total_fold >= 4096 {
            shapes
                .par_iter()
                .zip(folds.into_par_iter())
                .map(build_state)
                .collect()
        } else {
            shapes.iter().zip(folds).map(build_state).collect()
        };
        let input_claim = states.iter().map(|state| state.sum).sum();
        Ok(Self {
            shapes: states,
            input_claim,
            slots,
            next: 0,
            values: None,
            failed: false,
        })
    }

    /// The sum of the complete folds against their public route weights.
    /// Fixed at construction; this is the claim supplied to round zero.
    pub fn input_claim(&self) -> F128 {
        self.input_claim
    }

    /// After the final bind, returns `(Fold(x), Idle(x) * W(x))` in shape order.
    /// Calls before completion return `RouterError::Unfinished`.
    pub fn final_values(&self) -> Result<Vec<(F128, F128)>, RouterError> {
        self.values.clone().ok_or(RouterError::Unfinished)
    }
}

impl ProveRounds<F128> for RouterShortCore {
    fn num_rounds(&self) -> usize {
        self.slots
    }
    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        if self.failed || self.values.is_some() || round != self.next || round >= self.slots {
            return Err(SumcheckError::WrongNumberOfRounds {
                expected: self.next,
                got: round,
            });
        }
        if (round == 0) != bind.is_none() {
            return Err(SumcheckError::MissingEvaluationSource {
                kind: "short previous challenge",
            });
        }
        if let Some(challenge) = bind {
            for shape in &mut self.shapes {
                shape.bind(round - 1, challenge);
            }
        }
        let mut coefficients = [ZERO; 3];
        for shape in &mut self.shapes {
            for (dest, value) in coefficients.iter_mut().zip(shape.message(round)) {
                *dest += value;
            }
        }
        let actual = coefficients[1] + coefficients[2];
        if actual != previous_claim {
            self.failed = true;
            return Err(SumcheckError::RoundCheckFailed {
                round,
                expected: previous_claim,
                actual,
            });
        }
        self.next += 1;
        Ok(UnivariatePoly::new(coefficients.to_vec()))
    }
    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        if self.next != self.slots || self.values.is_some() || self.failed {
            return Err(SumcheckError::MissingEvaluationSource {
                kind: "short final challenge",
            });
        }
        for shape in &mut self.shapes {
            shape.bind(self.slots - 1, bind);
        }
        self.values = Some(
            self.shapes
                .iter()
                .map(|shape| {
                    let (fold, weight) = shape.tables.final_values();
                    (fold, shape.scalar * weight)
                })
                .collect(),
        );
        drop(std::mem::take(&mut self.shapes));
        Ok(())
    }
}
