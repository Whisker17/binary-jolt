use binary_jolt_arith::SHEET_COLUMNS;
use jolt_field::F128;

use super::{DeviceTable, FoldedWhirError, Span};
use crate::device::ProofContext;

const MAX_BLOCKS: usize = 4_096;

fn blocks(rows: usize) -> usize {
    rows.div_ceil(256).min(MAX_BLOCKS)
}

pub(super) fn workspace(rows: usize) -> Result<u64, FoldedWhirError> {
    let log = rows.ilog2();
    let equality = (1_u64 << (log / 2)) + (1_u64 << log.div_ceil(2));
    let partials = (blocks(rows) + 1) as u64 * SHEET_COLUMNS as u64;
    (equality + partials)
        .checked_mul(16)
        .ok_or(FoldedWhirError::Geometry)
}

#[cfg(feature = "cuda")]
pub(super) fn evaluate(
    rows: &DeviceTable<[u64; 4]>,
    scratch: Span,
    point: &[F128],
) -> Result<Box<[F128; SHEET_COLUMNS]>, FoldedWhirError> {
    use binary_jolt_kernels::column_pass::ColumnPassPlan;

    use crate::device::encoding::limbs;
    use crate::device::whir::stream::{ArenaStream, WhirStream};
    use native::{enqueue_snapshot_columns, BitsColumnsLaunch, BitsColumnsReduceLaunch, DevicePtr};

    let plan = ColumnPassPlan::new(rows.len(), point).map_err(|_| FoldedWhirError::Geometry)?;
    let equality = plan
        .low()
        .iter()
        .chain(plan.high())
        .flat_map(|&value| limbs(value))
        .collect::<Vec<_>>();
    let blocks = blocks(rows.len());
    let partials_len = blocks * SHEET_COLUMNS;
    let partials = scratch.offset + size_of_val(equality.as_slice()) as u64;
    let out = partials + partials_len as u64 * 16;
    if !scratch.holds(out, SHEET_COLUMNS as u64 * 16) {
        return Err(FoldedWhirError::Geometry);
    }
    let base = rows.ctx.device().arena.addr() as u64;
    let cols = BitsColumnsLaunch {
        rows: DevicePtr(rows.lease.address() as u64),
        rows_len: rows.len() as u64 * 4,
        equalities: DevicePtr(base + scratch.offset),
        equalities_len: (equality.len() / 2) as u64,
        low_len: plan.low().len() as u64,
        high_len: plan.high().len() as u64,
        partials: DevicePtr(base + partials),
        partials_len: partials_len as u64,
        cycles: plan.rows() as u64,
        live_rows: plan.rows() as u64,
        suffix_weight: F128::from_raw(0),
        sheet: 0,
        blocks: blocks as u32,
    };
    let reduce = BitsColumnsReduceLaunch {
        partials: cols.partials,
        partials_len: cols.partials_len,
        blocks: u64::from(cols.blocks),
        out: DevicePtr(base + out),
        out_len: SHEET_COLUMNS as u64,
    };
    let stream = ArenaStream(rows.ctx.clone());
    stream.upload(scratch.offset, &equality)?;
    rows.ctx
        .launch("snapshot column pass", std::iter::empty(), |stream| {
            // SAFETY: the packed row and scratch leases cover the checked ranges.
            unsafe { enqueue_snapshot_columns(stream, &cols, &reduce) }
        })?;
    let mut result = [0; 2 * SHEET_COLUMNS];
    stream.download(out, &mut result)?;
    Ok(Box::new(std::array::from_fn(|i| {
        super::super::element([result[2 * i], result[2 * i + 1]])
    })))
}

#[cfg(feature = "cuda")]
pub(super) fn evaluate_resident(
    rows: &DeviceTable<[u64; 4]>,
    scratch: Span,
    point: &DeviceTable<F128>,
    out: &DeviceTable<F128>,
) -> Result<(), FoldedWhirError> {
    use std::ptr;

    use crate::device::ffi::{bjg_eq_tables, EqJob, SUCCESS};
    use native::{enqueue_snapshot_columns, BitsColumnsLaunch, BitsColumnsReduceLaunch, DevicePtr};

    let row_count = rows.len();
    if !row_count.is_power_of_two()
        || point.len() != row_count.ilog2() as usize
        || out.len() != SHEET_COLUMNS
        || out.is_read_only()
        || !rows.ctx.same_context(&point.ctx)
        || !rows.ctx.same_context(&out.ctx)
    {
        return Err(FoldedWhirError::Geometry);
    }
    let log = row_count.ilog2();
    let low_vars = log / 2;
    let high_vars = log - low_vars;
    let low_len = 1_u64 << low_vars;
    let high_len = 1_u64 << high_vars;
    let eq_len = low_len + high_len;
    let blocks = blocks(row_count);
    let partials_len = blocks * SHEET_COLUMNS;
    let partials = scratch.offset + eq_len * 16;
    if !scratch.holds(partials, partials_len as u64 * 16) {
        return Err(FoldedWhirError::Geometry);
    }
    let base = rows.ctx.device().arena.addr() as u64;
    let eq_ptr = (base + scratch.offset) as usize;
    let high_point_addr = point
        .lease
        .address()
        .checked_add(
            (low_vars as usize)
                .checked_mul(size_of::<F128>())
                .ok_or(FoldedWhirError::Geometry)?,
        )
        .ok_or(FoldedWhirError::Geometry)?;
    let jobs = [
        EqJob {
            point: point.device(),
            vars: low_vars,
            len: low_len,
            scale: ptr::null(),
            scale_lo: 1,
            scale_hi: 0,
            out: ptr::without_provenance_mut(eq_ptr),
        },
        EqJob {
            point: ptr::without_provenance(high_point_addr),
            vars: high_vars,
            len: high_len,
            scale: ptr::null(),
            scale_lo: 1,
            scale_hi: 0,
            out: ptr::without_provenance_mut(eq_ptr + (low_len as usize) * 16),
        },
    ];
    let cols = BitsColumnsLaunch {
        rows: DevicePtr(rows.lease.address() as u64),
        rows_len: row_count as u64 * 4,
        equalities: DevicePtr(base + scratch.offset),
        equalities_len: eq_len,
        low_len,
        high_len,
        partials: DevicePtr(base + partials),
        partials_len: partials_len as u64,
        cycles: row_count as u64,
        live_rows: row_count as u64,
        suffix_weight: F128::from_raw(0),
        sheet: 0,
        blocks: blocks as u32,
    };
    let reduce = BitsColumnsReduceLaunch {
        partials: cols.partials,
        partials_len: cols.partials_len,
        blocks: u64::from(cols.blocks),
        out: DevicePtr(out.device_mut().addr() as u64),
        out_len: SHEET_COLUMNS as u64,
    };
    let ordered_rows = rows.ordered_fields();
    rows.ctx.launch(
        "snapshot column pass (resident)",
        [&ordered_rows, point, out].into_iter(),
        |stream| {
            // SAFETY: point, scratch, packed rows, and out are bound to `rows.ctx` and validated.
            let status = unsafe { bjg_eq_tables(jobs.as_ptr(), jobs.len() as u32, stream) };
            if status != SUCCESS {
                return status;
            }
            // SAFETY: equalities were written on this stream; partials and out cover checked extents.
            unsafe { enqueue_snapshot_columns(stream, &cols, &reduce) }
        },
    )?;
    Ok(())
}

#[cfg(not(feature = "cuda"))]
pub(super) fn evaluate_resident(
    rows: &DeviceTable<[u64; 4]>,
    _: Span,
    point: &DeviceTable<F128>,
    out: &DeviceTable<F128>,
) -> Result<(), FoldedWhirError> {
    use crate::device::ffi::ERROR_NO_DEVICE;
    use crate::device::GpuError;

    let row_count = rows.len();
    if !row_count.is_power_of_two()
        || point.len() != row_count.ilog2() as usize
        || out.len() != SHEET_COLUMNS
        || out.is_read_only()
        || !rows.ctx.same_context(&point.ctx)
        || !rows.ctx.same_context(&out.ctx)
    {
        return Err(FoldedWhirError::Geometry);
    }
    Err(GpuError::from_status("snapshot column pass (resident)", ERROR_NO_DEVICE).into())
}

#[cfg(not(feature = "cuda"))]
pub(super) fn evaluate(
    _: &DeviceTable<[u64; 4]>,
    _: Span,
    _: &[F128],
) -> Result<Box<[F128; SHEET_COLUMNS]>, FoldedWhirError> {
    use crate::device::ffi::ERROR_NO_DEVICE;
    use crate::device::GpuError;

    Err(GpuError::from_status("snapshot column pass", ERROR_NO_DEVICE).into())
}

#[cfg(feature = "cuda")]
pub(in crate::device::whir) fn evaluate_resident_sheet(
    ctx: &ProofContext,
    rows_addr: u64,
    cycles: usize,
    point: &[F128],
) -> Result<[F128; SHEET_COLUMNS], FoldedWhirError> {
    use binary_jolt_kernels::column_pass::ColumnPassPlan;

    use crate::device::encoding::limbs;
    use crate::device::plan::SCRATCH_PARTIALS;
    use crate::device::whir::stream::{ArenaStream, WhirStream};
    use crate::device::whir::OPEN;
    use native::{enqueue_snapshot_columns, BitsColumnsLaunch, BitsColumnsReduceLaunch, DevicePtr};

    let plan = ColumnPassPlan::new(cycles, point).map_err(|_| FoldedWhirError::Geometry)?;
    let equality = plan
        .low()
        .iter()
        .chain(plan.high())
        .flat_map(|&value| limbs(value))
        .collect::<Vec<_>>();
    let scratch = ctx
        .device()
        .plan
        .regions()
        .iter()
        .find(|(region, _)| region.name == OPEN)
        .map_or(
            Span {
                offset: 0,
                bytes: SCRATCH_PARTIALS * 16,
            },
            |(region, offset)| Span {
                offset: *offset,
                bytes: region.bytes,
            },
        );
    let eq_bytes = size_of_val(equality.as_slice()) as u64;
    let out_bytes = SHEET_COLUMNS as u64 * 16;
    let avail = scratch
        .bytes
        .checked_sub(eq_bytes.saturating_add(out_bytes))
        .ok_or(FoldedWhirError::Geometry)?;
    let max_blocks = usize::try_from(avail / out_bytes).unwrap_or(MAX_BLOCKS);
    if max_blocks == 0 {
        return Err(FoldedWhirError::Geometry);
    }
    let blocks = blocks(cycles).clamp(1, max_blocks);
    let partials_len = blocks * SHEET_COLUMNS;
    let partials = scratch.offset + eq_bytes;
    let out = partials + partials_len as u64 * 16;
    if !scratch.holds(out, out_bytes) {
        return Err(FoldedWhirError::Geometry);
    }
    let base = ctx.device().arena.addr() as u64;
    let cols = BitsColumnsLaunch {
        rows: DevicePtr(rows_addr),
        rows_len: cycles as u64 * 4,
        equalities: DevicePtr(base + scratch.offset),
        equalities_len: (equality.len() / 2) as u64,
        low_len: plan.low().len() as u64,
        high_len: plan.high().len() as u64,
        partials: DevicePtr(base + partials),
        partials_len: partials_len as u64,
        cycles: plan.rows() as u64,
        live_rows: plan.rows() as u64,
        suffix_weight: F128::from_raw(0),
        sheet: 0,
        blocks: blocks as u32,
    };
    let reduce = BitsColumnsReduceLaunch {
        partials: cols.partials,
        partials_len: cols.partials_len,
        blocks: u64::from(cols.blocks),
        out: DevicePtr(base + out),
        out_len: SHEET_COLUMNS as u64,
    };
    let stream = ArenaStream(ctx.clone());
    stream.upload(scratch.offset, &equality)?;
    ctx.launch("resident column pass", std::iter::empty(), |stream| {
        // SAFETY: `rows_addr` points to a checked committed sheet in the resident WHIR arena
        // and `scratch` is reserved for `overwriting_expansion`.
        unsafe { enqueue_snapshot_columns(stream, &cols, &reduce) }
    })?;
    let mut result = [0; 2 * SHEET_COLUMNS];
    stream.download(out, &mut result)?;
    Ok(std::array::from_fn(|i| {
        super::super::element([result[2 * i], result[2 * i + 1]])
    }))
}

#[cfg(not(feature = "cuda"))]
pub(in crate::device::whir) fn evaluate_resident_sheet(
    _ctx: &ProofContext,
    rows_addr: u64,
    cycles: usize,
    point: &[F128],
) -> Result<[F128; SHEET_COLUMNS], FoldedWhirError> {
    use binary_jolt_arith::BitsRow;
    use binary_jolt_verifier::points::equality_table;
    use jolt_field::Zero;
    use std::ptr;

    let weights = equality_table(point).map_err(|_| FoldedWhirError::Geometry)?;
    if weights.len() != cycles {
        return Err(FoldedWhirError::Geometry);
    }
    let ptr = ptr::with_exposed_provenance::<BitsRow>(rows_addr as usize);
    // SAFETY: under `not(feature = "cuda")`, `rows_addr` comes from the host-backed arena in
    // `ResidentTraceRows`, whose bounds were checked against `claim.rows()` by the caller.
    let rows = unsafe { std::slice::from_raw_parts(ptr, cycles) };
    let mut out = [F128::zero(); SHEET_COLUMNS];
    for (row, &weight) in rows.iter().zip(&weights) {
        for (word_idx, &word) in row.iter().enumerate() {
            let mut bits = word;
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                out[word_idx * 64 + bit] += weight;
                bits &= bits - 1;
            }
        }
    }
    Ok(out)
}

#[cfg(any(test, feature = "cuda"))]
mod native;
