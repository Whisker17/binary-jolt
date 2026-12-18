//! Folded projections expand only compact transcript points and explicit row factors.

#[cfg(feature = "cuda")]
use std::ffi::c_void;

#[cfg(feature = "cuda")]
use super::PARTIALS;
use super::{DeviceTable, FoldedReductionError, Projection, SYMBOL_LOG};
use crate::device::encoding::limbs;
#[cfg(feature = "cuda")]
use crate::device::schedule::SchedulePlan;
use binary_jolt_verifier::bitz::exponent::claims::TensorTerm;
use jolt_field::F128;

#[repr(C)]
pub(super) struct Weights {
    equality: u64,
    rows: u64,
    factors: u64,
    width: u64,
    prefix: u64,
    low_log: u64,
    high_log: u64,
    point: [[u64; 2]; 64],
}

#[repr(C)]
pub(super) struct Lift {
    pub(super) output: u64,
    pub(super) point: [[u64; 2]; SYMBOL_LOG],
}

const _: () = assert!(size_of::<Weights>() == 1080 && size_of::<Lift>() == 120);

#[cfg(feature = "cuda")]
#[expect(
    unsafe_code,
    reason = "the launch arguments match the auxiliary CUDA ABI"
)]
unsafe extern "C" {
    fn binary_jolt_launch_bitz_aux_weights(stream: *mut c_void, args: *const Weights) -> i32;
    fn binary_jolt_launch_bitz_aux_lift(stream: *mut c_void, args: *const Lift) -> i32;
}

pub(super) fn window(
    table: &DeviceTable<F128>,
    first: usize,
    len: usize,
) -> Result<u64, FoldedReductionError> {
    if first.checked_add(len).is_none_or(|end| end > table.len()) {
        return Err(FoldedReductionError::Geometry);
    }
    Ok(table.device().cast::<F128>().wrapping_add(first).addr() as u64)
}

impl Weights {
    pub(super) fn split(
        output: &DeviceTable<F128>,
        point: &[F128],
        projection: Projection,
    ) -> Result<Self, FoldedReductionError> {
        let low_log = projection.low.ilog2();
        let high_log = projection.columns.ilog2() - low_log;
        let len = (projection.low + projection.columns / projection.low) as usize;
        let prefix = point
            .len()
            .checked_sub((low_log + high_log) as usize)
            .ok_or(FoldedReductionError::Geometry)?;
        if output.is_read_only() || point.len() > 64 {
            return Err(FoldedReductionError::Geometry);
        }
        let mut coordinates = [[0; 2]; 64];
        for (coordinate, &value) in coordinates.iter_mut().zip(point) {
            *coordinate = limbs(value);
        }
        Ok(Self {
            equality: window(output, projection.eq_base as usize, len)?,
            rows: 0,
            factors: 0,
            width: 0,
            prefix: prefix as u64,
            low_log: u64::from(low_log),
            high_log: u64::from(high_log),
            point: coordinates,
        })
    }

    pub(super) fn project(
        output: &DeviceTable<F128>,
        term: &TensorTerm,
        projection: Projection,
        factors: &DeviceTable<F128>,
        first: usize,
    ) -> Result<(), FoldedReductionError> {
        let mut args = Self::split(output, &term.columns, projection)?;
        let width = term.rows.len();
        if !width.is_power_of_two()
            || width.checked_shl(args.prefix as u32) != Some(projection.rows as usize)
        {
            return Err(FoldedReductionError::Geometry);
        }
        if args.prefix == 0 {
            return Self::launch(&args, output, None);
        }
        args.rows = window(
            output,
            projection.row_base as usize,
            projection.rows as usize,
        )?;
        args.factors = window(factors, first, width)?;
        args.width = width as u64;
        Self::launch(&args, output, Some(factors))
    }

    pub(super) fn endpoint(
        output: &DeviceTable<F128>,
        point: &[F128],
        projection: Projection,
    ) -> Result<(), FoldedReductionError> {
        let args = Self::split(output, point, projection)?;
        if args.prefix != 0 {
            return Err(FoldedReductionError::Geometry);
        }
        Self::launch(&args, output, None)
    }

    #[cfg(not(feature = "cuda"))]
    fn launch(
        _: &Self,
        _: &DeviceTable<F128>,
        _: Option<&DeviceTable<F128>>,
    ) -> Result<(), FoldedReductionError> {
        Err(FoldedReductionError::Geometry)
    }

    #[cfg(feature = "cuda")]
    #[expect(unsafe_code, reason = "split and project check every table window")]
    fn launch(
        args: &Self,
        output: &DeviceTable<F128>,
        factors: Option<&DeviceTable<F128>>,
    ) -> Result<(), FoldedReductionError> {
        output.ctx.launch(
            "BitZ auxiliary factors",
            std::iter::once(output).chain(factors),
            |stream| {
                // SAFETY: the context holds the output and optional row factors through this launch.
                SchedulePlan::bitz_launch("binary_jolt_launch_bitz_aux_weights", || unsafe {
                    binary_jolt_launch_bitz_aux_weights(stream, args)
                })
            },
        )?;
        Ok(())
    }

    #[cfg(not(feature = "cuda"))]
    pub(super) fn lift(_: &DeviceTable<F128>, _: &[F128]) -> Result<(), FoldedReductionError> {
        Err(FoldedReductionError::Geometry)
    }

    #[cfg(feature = "cuda")]
    #[expect(unsafe_code, reason = "the lift writes one field per byte and subset")]
    pub(super) fn lift(
        output: &DeviceTable<F128>,
        point: &[F128],
    ) -> Result<(), FoldedReductionError> {
        let point: [F128; SYMBOL_LOG] = point
            .try_into()
            .map_err(|_| FoldedReductionError::Geometry)?;
        if output.is_read_only() {
            return Err(FoldedReductionError::Geometry);
        }
        let args = Lift {
            output: window(output, 0, PARTIALS / 8 * 256)?,
            point: point.map(limbs),
        };
        output
            .ctx
            .launch("BitZ auxiliary lift", std::iter::once(output), |stream| {
                // SAFETY: the context holds all 4096 output fields, and the launch copies the point.
                SchedulePlan::bitz_launch("binary_jolt_launch_bitz_aux_lift", || unsafe {
                    binary_jolt_launch_bitz_aux_lift(stream, &raw const args)
                })
            })?;
        Ok(())
    }
}
