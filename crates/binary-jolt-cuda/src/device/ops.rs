//! Field operations on planned F128 tables. Equality points pair coordinate
//! `i` with bit `i`; dense rounds bind the low variable first.

use std::ffi::c_void;
use std::mem::size_of;
use std::ptr;

use jolt_field::F128;

use crate::device::context::ProofContext;
use crate::device::error::{GpuError, OpError};
use crate::device::ffi::{
    bjg_bind, bjg_eq_tables, bjg_f128_add, bjg_f128_mul, bjg_f128_sum, bjg_round, EqJob, Handle,
    RoundBind, Status,
};
use crate::device::plan::{TableId, SCRATCH_PARTIALS};
use crate::device::table::DeviceTable;

const MAX_VARS: usize = 64;
const ONE: F128 = F128::from_raw(1);

/// A launch-time field element or an entry produced by earlier device work.
#[derive(Clone, Copy, Debug)]
pub enum Scalar<'a> {
    Host(F128),
    Device(&'a DeviceTable<F128>, usize),
}

impl<'a> Scalar<'a> {
    fn table(self) -> Option<&'a DeviceTable<F128>> {
        match self {
            Self::Host(_) => None,
            Self::Device(table, _) => Some(table),
        }
    }

    pub(crate) fn prepare(self) -> Result<(*const c_void, u64, u64), GpuError> {
        match self {
            Self::Host(value) => {
                let bits = value.to_raw();
                Ok((ptr::null(), bits as u64, (bits >> 64) as u64))
            }
            Self::Device(table, index) => {
                if index >= table.len() {
                    return Err(OpError::ScalarIndex {
                        index,
                        len: table.len(),
                    }
                    .into());
                }
                let address = index
                    .checked_mul(size_of::<F128>())
                    .and_then(|offset| table.lease.address().checked_add(offset))
                    .ok_or(OpError::Address)?;
                Ok((ptr::without_provenance(address), 0, 0))
            }
        }
    }
}

fn common_len(left: usize, right: usize) -> Result<usize, OpError> {
    if left != right {
        return Err(OpError::LengthMismatch { left, right });
    }
    Ok(left)
}

type ZipKernel = unsafe extern "C" fn(*const c_void, *const c_void, Handle, u64, Handle) -> Status;

fn zip(
    a: &DeviceTable<F128>,
    b: &DeviceTable<F128>,
    target: TableId<F128>,
    name: &'static str,
    kernel: ZipKernel,
) -> Result<DeviceTable<F128>, GpuError> {
    let len = common_len(a.len(), b.len())?;
    let out = a.ctx.reserve(target, len)?;
    a.ctx.launch(name, [a, b, &out].into_iter(), |stream| {
        // SAFETY: both inputs contain len entries and out has space for len
        // entries. Its exclusive lease excludes aliasing with either input.
        unsafe { kernel(a.device(), b.device(), out.device_mut(), len as u64, stream) }
    })?;
    Ok(out)
}

pub fn mul(
    a: &DeviceTable<F128>,
    b: &DeviceTable<F128>,
    target: TableId<F128>,
) -> Result<DeviceTable<F128>, GpuError> {
    zip(a, b, target, "bjg_f128_mul", bjg_f128_mul)
}

pub fn add(
    a: &DeviceTable<F128>,
    b: &DeviceTable<F128>,
    target: TableId<F128>,
) -> Result<DeviceTable<F128>, GpuError> {
    zip(a, b, target, "bjg_f128_add", bjg_f128_add)
}

/// Reduces the whole input to one field element (zero for an empty input).
pub fn sum(
    input: &DeviceTable<F128>,
    target: TableId<F128>,
) -> Result<DeviceTable<F128>, GpuError> {
    let ctx = &input.ctx;
    let out = ctx.reserve(target, 1)?;
    ctx.launch("bjg_f128_sum", [input, &out].into_iter(), |stream| {
        // SAFETY: the input, reduction scratch and output are disjoint and
        // ordered on the compute stream.
        unsafe {
            bjg_f128_sum(
                input.device(),
                input.len() as u64,
                ctx.scratch(),
                SCRATCH_PARTIALS,
                out.device_mut(),
                stream,
            )
        }
    })?;
    Ok(out)
}

fn eq_vars(vars: usize) -> Result<(), OpError> {
    if vars > MAX_VARS {
        return Err(OpError::PointTooLong {
            vars,
            max: MAX_VARS,
        });
    }
    Ok(())
}

fn eq_prefix(vars: usize, len: usize) -> Result<(), OpError> {
    eq_vars(vars)?;
    if 1u128 << vars < len as u128 {
        return Err(OpError::PrefixTooLong { len, vars });
    }
    Ok(())
}

fn split_geometry(vars: usize) -> Result<(usize, usize), OpError> {
    eq_vars(vars)?;
    let rest = vars.checked_sub(1).ok_or(OpError::EmptyPoint)?;
    let outer = vars / 2;
    Ok((rest - outer, outer))
}

fn domain_size(vars: usize) -> Result<usize, OpError> {
    usize::checked_shl(1, vars as u32).ok_or(OpError::Address)
}

impl EqJob {
    fn build(
        point: &DeviceTable<F128>,
        start: usize,
        vars: usize,
        scale: Scalar<'_>,
        out: &DeviceTable<F128>,
    ) -> Result<Self, GpuError> {
        let address = start
            .checked_mul(size_of::<F128>())
            .and_then(|offset| point.lease.address().checked_add(offset))
            .ok_or(OpError::Address)?;
        let (scale, scale_lo, scale_hi) = scale.prepare()?;
        Ok(Self {
            point: ptr::without_provenance(address),
            vars: vars as u32,
            len: out.len() as u64,
            scale,
            scale_lo,
            scale_hi,
            out: out.device_mut(),
        })
    }
}

fn launch_eq<'a>(
    ctx: &ProofContext,
    jobs: &[EqJob],
    tables: impl Iterator<Item = &'a DeviceTable<F128>> + Clone,
) -> Result<(), GpuError> {
    ctx.launch("bjg_eq_tables", tables, |stream| {
        // SAFETY: eq and split_eq submit one or two jobs, each containing
        // live views of a point and a disjoint output.
        unsafe { bjg_eq_tables(jobs.as_ptr(), jobs.len() as u32, stream) }
    })
}

/// Writes the first `len` entries of the scaled equality table.
pub fn eq(
    point: &DeviceTable<F128>,
    scale: Scalar<'_>,
    len: usize,
    target: TableId<F128>,
) -> Result<DeviceTable<F128>, GpuError> {
    eq_prefix(point.len(), len)?;
    let ctx = &point.ctx;
    let out = ctx.reserve(target, len)?;
    let job = EqJob::build(point, 0, point.len(), scale, &out)?;
    launch_eq(ctx, &[job], [point, &out].into_iter().chain(scale.table()))?;
    Ok(out)
}

/// Writes the two unscaled Gruen factors for the first active round. The
/// coordinate at index zero is the active variable, outside both factors.
pub fn split_eq(
    point: &DeviceTable<F128>,
    inner: TableId<F128>,
    outer: TableId<F128>,
) -> Result<[DeviceTable<F128>; 2], GpuError> {
    let (inner_vars, outer_vars) = split_geometry(point.len())?;
    let ctx = &point.ctx;
    let inner = ctx.reserve(inner, domain_size(inner_vars)?)?;
    let outer = ctx.reserve(outer, domain_size(outer_vars)?)?;
    let jobs = [
        EqJob::build(point, 1, inner_vars, Scalar::Host(ONE), &inner)?,
        EqJob::build(point, 1 + inner_vars, outer_vars, Scalar::Host(ONE), &outer)?,
    ];
    launch_eq(ctx, &jobs, [point, &inner, &outer].into_iter())?;
    Ok([inner, outer])
}

/// Folds adjacent entries. An unpaired final entry folds against `boundary`.
pub fn bind(
    input: &DeviceTable<F128>,
    challenge: Scalar<'_>,
    boundary: Scalar<'_>,
    target: TableId<F128>,
) -> Result<DeviceTable<F128>, GpuError> {
    let ctx = &input.ctx;
    let out = ctx.reserve(target, input.len().div_ceil(2))?;
    let tables = [input, &out]
        .into_iter()
        .chain(challenge.table())
        .chain(boundary.table());
    let (challenge, challenge_lo, challenge_hi) = challenge.prepare()?;
    let (boundary, boundary_lo, boundary_hi) = boundary.prepare()?;
    ctx.launch("bjg_bind", tables, |stream| {
        // SAFETY: the live tables are ordered on the compute stream and the
        // output holds ceil(input.len / 2) entries.
        unsafe {
            bjg_bind(
                input.device(),
                input.len() as u64,
                challenge,
                challenge_lo,
                challenge_hi,
                boundary,
                boundary_lo,
                boundary_hi,
                out.device_mut(),
                stream,
            )
        }
    })?;
    Ok(out)
}

/// Evaluates the degree-2 product round at field elements 0, 1 and 2.
/// An absent partner at the end of either table is zero.
pub fn round(
    left: &DeviceTable<F128>,
    right: &DeviceTable<F128>,
    target: TableId<F128>,
) -> Result<DeviceTable<F128>, GpuError> {
    product_round(left, right, None, target)
}

/// Binds both inputs and returns the two bound halves and the next round
/// evaluations in one launch. Missing partners contribute zero.
pub fn bind_round(
    left: &DeviceTable<F128>,
    right: &DeviceTable<F128>,
    challenge: Scalar<'_>,
    bound_left: TableId<F128>,
    bound_right: TableId<F128>,
    target: TableId<F128>,
) -> Result<[DeviceTable<F128>; 3], GpuError> {
    let len = common_len(left.len(), right.len())?.div_ceil(2);
    let ctx = &left.ctx;
    let a = ctx.reserve(bound_left, len)?;
    let b = ctx.reserve(bound_right, len)?;
    let result = product_round(left, right, Some((challenge, &a, &b)), target)?;
    Ok([a, b, result])
}

fn product_round(
    left: &DeviceTable<F128>,
    right: &DeviceTable<F128>,
    bound: Option<(Scalar<'_>, &DeviceTable<F128>, &DeviceTable<F128>)>,
    target: TableId<F128>,
) -> Result<DeviceTable<F128>, GpuError> {
    let len = common_len(left.len(), right.len())?;
    let ctx = &left.ctx;
    let out = ctx.reserve(target, 3)?;
    let binding = if let Some((challenge, a, b)) = bound {
        let (challenge, challenge_lo, challenge_hi) = challenge.prepare()?;
        Some(RoundBind {
            challenge,
            challenge_lo,
            challenge_hi,
            left: a.device_mut(),
            right: b.device_mut(),
        })
    } else {
        None
    };
    let tables = [left, right, &out].into_iter().chain(
        bound
            .into_iter()
            .flat_map(|(challenge, a, b)| [a, b].into_iter().chain(challenge.table())),
    );
    let binding = binding.as_ref().map_or(ptr::null(), ptr::from_ref);
    ctx.launch("bjg_round", tables, |stream| {
        // SAFETY: the leases cover the inputs, the three evaluations, and
        // both optional bound outputs. The stream orders prior uses.
        unsafe {
            bjg_round(
                left.device(),
                right.device(),
                len as u64,
                binding,
                ctx.scratch(),
                SCRATCH_PARTIALS,
                out.device_mut(),
                stream,
                false,
                ptr::null(),
            )
        }
    })?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::{eq_prefix, split_geometry, OpError, MAX_VARS};
    use proptest::prelude::*;

    proptest! {
        // keep: (e) eq rejects dimensions that could overflow its power-of-two domain
        #[test]
        fn arbitrary_eq_geometry_is_typed(
            vars in prop_oneof![0_usize..80, any::<usize>()],
            len in any::<usize>(),
        ) {
            match eq_prefix(vars, len) {
                Ok(()) => {
                    prop_assert!(vars <= MAX_VARS);
                    prop_assert!((len as u128) <= (1_u128 << vars));
                }
                Err(OpError::PointTooLong { .. }) => prop_assert!(vars > MAX_VARS),
                Err(OpError::PrefixTooLong { .. }) => prop_assert!((len as u128) > (1_u128 << vars)),
                Err(other) => prop_assert!(false, "unexpected error {other}"),
            }
            match split_geometry(vars) {
                Ok((inner, outer)) => prop_assert_eq!(inner + outer + 1, vars),
                Err(OpError::EmptyPoint) => prop_assert_eq!(vars, 0),
                Err(OpError::PointTooLong { .. }) => prop_assert!(vars > MAX_VARS),
                Err(other) => prop_assert!(false, "unexpected error {other}"),
            }
        }
    }
}
