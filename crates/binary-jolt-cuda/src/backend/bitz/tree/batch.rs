use std::ffi::c_void;

use binary_jolt_kernels::product_tree::{
    linear_quotient, ProductRoundInterpolation, ProductTreeError,
};
use jolt_field::F128;

use crate::device::schedule::SchedulePlan;

pub(crate) const FOREST_STATE_FIELDS: usize = 11;
pub(super) const NATIVE_CHILDREN_FIRST: usize = 7;
pub(crate) const GLOBAL_STATE_FIELDS: usize = 6;
#[cfg(test)]
pub(super) const GLOBAL_QUARTIC_FIRST: usize = 1;
#[cfg(test)]
pub(super) const RAW_QUARTIC_FIELDS: usize = 5;
pub(crate) const MATRIX_FIELDS: usize = 25;

#[repr(u32)]
#[derive(Clone, Copy)]
pub(super) enum ForestPhase {
    Native,
    Claim,
    Children,
}

#[repr(u32)]
#[derive(Clone, Copy)]
pub(super) enum PreviousRound {
    None,
    Native,
    Padding,
}

pub(super) struct ForestRound {
    pub(super) weight: F128,
    pub(super) phase: ForestPhase,
    pub(super) previous: PreviousRound,
    pub(super) arity: u32,
    pub(super) capture_children: bool,
}

impl ForestRound {
    pub(super) fn encode(self) -> [F128; 2] {
        let layout = self.phase as u128
            | (self.previous as u128) << 32
            | u128::from(self.arity) << 64
            | u128::from(self.capture_children) << 96;
        [self.weight, F128::from_raw(layout)]
    }
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BatchPhase {
    Forest,
    Slot,
    Finish,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct BatchRound {
    pub(crate) metadata: u64,
    pub(crate) states: u64,
    pub(crate) replies: u64,
    pub(crate) slots: u64,
    pub(crate) global: u64,
    pub(crate) forest_matrices: u64,
    pub(crate) matrix: u64,
    pub(crate) challenge: u64,
    pub(crate) equality: u64,
    pub(crate) output: u64,
    pub(crate) forests: u32,
    pub(crate) active_slots: u32,
    pub(crate) phase: BatchPhase,
    pub(crate) endpoint_one: u32,
}

const _: () = assert!(size_of::<BatchRound>() == 96);

/// Rows are quotient coefficients. Columns are the native claim and round nodes.
pub(crate) fn interpolation(
    arity: usize,
    coordinate: F128,
) -> Result<[F128; MATRIX_FIELDS], ProductTreeError> {
    if !matches!(arity, 1 | 2 | 4) {
        return Err(ProductTreeError::TableShape { vars: arity });
    }
    let one = F128::from_raw(1);
    let mut matrix = [F128::default(); MATRIX_FIELDS];
    let plan = if arity == 1 {
        None
    } else {
        Some(ProductRoundInterpolation::new(arity.ilog2())?)
    };
    for column in 0..=arity {
        let mut basis = [F128::default(); 5];
        basis[column] = one;
        let coefficients = if let Some(plan) = plan {
            plan.coefficients(coordinate, basis[0], &basis[1..=arity])?
        } else {
            linear_quotient(coordinate, basis[0], basis[1])
        };
        for (row, coefficient) in coefficients.into_iter().enumerate() {
            matrix[5 * row + column] = coefficient;
        }
    }
    Ok(matrix)
}

/// Extract the full 5-coefficient raw quartic from `folded_batch.cuh`'s `global[1..6]` state,
/// preserving the constant term omitted from standalone cofactor round wires.
#[cfg(test)]
pub(super) fn raw_quartic(global: &[F128; GLOBAL_STATE_FIELDS]) -> [F128; RAW_QUARTIC_FIELDS] {
    std::array::from_fn(|i| global[GLOBAL_QUARTIC_FIRST + i])
}

/// Evaluate a 5-coefficient raw quartic in Horner order, matching `folded_batch.cuh::batch_polynomial`.
#[cfg(test)]
pub(super) fn eval_raw_quartic(coeffs: &[F128; RAW_QUARTIC_FIELDS], x: F128) -> F128 {
    coeffs
        .iter()
        .rev()
        .fold(F128::default(), |acc, &c| acc * x + c)
}

/// Compute the full 5-coefficient raw quartic from a native claim and round evaluations
/// using [`interpolation`], matching `folded_batch.cuh::batch_interpolate`.
#[cfg(test)]
pub(super) fn interpolate_raw_quartic(
    arity: usize,
    coordinate: F128,
    claim: F128,
    evals: &[F128],
) -> Result<[F128; RAW_QUARTIC_FIELDS], ProductTreeError> {
    if evals.len() != arity {
        return Err(ProductTreeError::TableShape { vars: evals.len() });
    }
    let matrix = interpolation(arity, coordinate)?;
    let mut poly = [F128::default(); RAW_QUARTIC_FIELDS];
    for (row, slot) in poly.iter_mut().enumerate().take(arity + 1) {
        let base = 5 * row;
        let mut acc = matrix[base] * claim;
        for (col, &value) in evals.iter().enumerate() {
            acc += matrix[base + 1 + col] * value;
        }
        *slot = acc;
    }
    Ok(poly)
}

#[expect(
    unsafe_code,
    reason = "launch signature matches the folded tree batch CUDA ABI"
)]
unsafe extern "C" {
    fn binary_jolt_launch_bitz_tree_batch(stream: *mut c_void, args: *const BatchRound) -> i32;
}

/// The producer must retain all argument tables and their planned extents on `stream`.
#[expect(
    unsafe_code,
    reason = "the tree producer keeps all batch tables leased"
)]
pub(super) unsafe fn launch(stream: *mut c_void, args: &BatchRound) -> i32 {
    SchedulePlan::bitz_launch("binary_jolt_launch_bitz_tree_batch", || {
        // SAFETY: the caller supplies addresses of the retained and sized batch tables.
        unsafe { binary_jolt_launch_bitz_tree_batch(stream, args) }
    })
}
