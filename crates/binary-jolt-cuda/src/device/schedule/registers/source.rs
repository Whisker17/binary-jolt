use std::ffi::c_void;

use binary_jolt_arith::BitLinearMap;
use binary_jolt_transcript::schedule::Failure;
use jolt_field::F128;

use super::equality;
#[cfg(not(feature = "cuda"))]
use crate::device::ffi::ERROR_NO_DEVICE;
use crate::device::ffi::{Handle, Status};
use crate::device::schedule::ScheduleError;
use crate::device::{DeviceTable, ProofContext, TableId};

pub(crate) const INC_MAP_FIELDS: usize = 8 * 256;

/// Byte lookup table (`8 * 256` fields) lifting a 64-bit word at `r_bit`.
pub fn inc_map_table(r_bit: &[F128]) -> Result<Vec<F128>, ScheduleError> {
    let weights: [F128; 64] = equality(r_bit)
        .try_into()
        .map_err(|_| ScheduleError::at(0, Failure::TableShape))?;
    Ok(BitLinearMap::new(&weights).tables().as_flattened().to_vec())
}

/// Packs G1's 32-cycle binary directory (`lo = gf_mask | (cl_mask << 32)`,
/// `hi = gf_base | (cl_base << 32)`). Rejects unsorted, out-of-range, or overlapping calls.
pub fn pack_directory(
    cycles: usize,
    gf_cycles: &[usize],
    cl_cycles: &[usize],
) -> Result<Vec<F128>, ScheduleError> {
    directory_from(
        cycles,
        [gf_cycles.iter().copied(), cl_cycles.iter().copied()],
    )
}

pub(crate) fn directory_from(
    cycles: usize,
    families: [impl Iterator<Item = usize>; 2],
) -> Result<Vec<F128>, ScheduleError> {
    let invalid = || ScheduleError::at(0, Failure::TableShape);
    if cycles == 0 || !cycles.is_power_of_two() || cycles > (1 << 26) {
        return Err(invalid());
    }
    let tiles = cycles.div_ceil(32);
    let mut masks = vec![[0u32; 2]; tiles];
    for (slot, xs) in families.into_iter().enumerate() {
        let mut previous = None;
        for c in xs {
            if c >= cycles || previous.is_some_and(|last| last >= c) {
                return Err(invalid());
            }
            masks[c >> 5][slot] |= 1u32 << (c & 31);
            previous = Some(c);
        }
    }
    let mut bases = [0u32; 2];
    let mut out = Vec::with_capacity(tiles);
    for [gf, cl] in masks {
        if (gf & cl) != 0 {
            return Err(invalid());
        }
        let lo = u64::from(gf) | (u64::from(cl) << 32);
        let hi = u64::from(bases[0]) | (u64::from(bases[1]) << 32);
        out.push(F128::from_raw(u128::from(lo) | (u128::from(hi) << 64)));
        bases[0] = bases[0].checked_add(gf.count_ones()).ok_or_else(invalid)?;
        bases[1] = bases[1].checked_add(cl.count_ones()).ok_or_else(invalid)?;
    }
    Ok(out)
}

/// Verifies that a packed 32-cycle binary directory has monotonic bases,
/// non-overlapping GF/CL masks, zero out-of-range lanes, and total GF rank `live_gf`.
pub fn validate_directory_live_gf(
    directory: &[F128],
    cycles: usize,
    live_gf: usize,
) -> Result<(), ScheduleError> {
    let invalid = || ScheduleError::at(0, Failure::TableShape);
    if cycles == 0
        || !cycles.is_power_of_two()
        || cycles > (1 << 26)
        || live_gf > cycles
        || directory.len() != cycles.div_ceil(32)
    {
        return Err(invalid());
    }
    let mut gf_base = 0u32;
    let mut cl_base = 0u32;
    for (tile_idx, field) in directory.iter().enumerate() {
        let raw = field.to_raw();
        let lo = raw as u64;
        let hi = (raw >> 64) as u64;
        let gf = lo as u32;
        let cl = (lo >> 32) as u32;
        let stored_gf = hi as u32;
        let stored_cl = (hi >> 32) as u32;
        if (gf & cl) != 0 || stored_gf != gf_base || stored_cl != cl_base {
            return Err(invalid());
        }
        let tile_cycles = (cycles - tile_idx * 32).min(32);
        if tile_cycles < 32 {
            let valid_mask = (1u32 << tile_cycles) - 1;
            if ((gf | cl) & !valid_mask) != 0 {
                return Err(invalid());
            }
        }
        gf_base = gf_base.checked_add(gf.count_ones()).ok_or_else(invalid)?;
        cl_base = cl_base.checked_add(cl.count_ones()).ok_or_else(invalid)?;
    }
    if gf_base as usize != live_gf {
        return Err(invalid());
    }
    Ok(())
}

/// Packs compact 64-bit high increments two per `F128` (low word first).
pub fn pack_inc_hi(words: &[u64]) -> Vec<F128> {
    increments_from(words.iter().copied())
}

pub(crate) fn increments_from(mut words: impl ExactSizeIterator<Item = u64>) -> Vec<F128> {
    let mut out = Vec::with_capacity(words.len().div_ceil(2).max(1));
    while let Some(lo) = words.next() {
        let hi = words.next().unwrap_or_default();
        out.push(F128::from_raw(u128::from(lo) | (u128::from(hi) << 64)));
    }
    if out.is_empty() {
        out.push(F128::default());
    }
    out
}

pub(crate) fn gather_operands(
    ctx: &ProofContext,
    index: &DeviceTable<u32>,
    statics: &DeviceTable<F128>,
    rows: usize,
    cycles: usize,
    output: TableId<F128>,
) -> Result<DeviceTable<F128>, ScheduleError> {
    if cycles > index.len() || rows.div_ceil(4) > statics.len() {
        return Err(ScheduleError::at(0, Failure::TableShape));
    }
    let fields = index.len().div_ceil(4);
    let out = ctx.reserve(output, fields)?;
    let lease = index.ordered_fields();
    ctx.launch(
        "bjg_memory_gather_operands",
        [&lease, statics, &out].into_iter(),
        |stream| {
            #[cfg(feature = "cuda")]
            crate::device::telemetry::called("bjg_memory_gather_operands");
            // SAFETY: the launch tracks all three uses. The kernel bounds
            // each fetch by rows and zeros padding without reading its index.
            unsafe {
                bjg_memory_gather_operands(
                    index.device().cast(),
                    statics.device(),
                    out.device_mut(),
                    rows as u64,
                    cycles as u64,
                    fields as u64 * 4,
                    stream,
                )
            }
        },
    )?;
    Ok(out.into_read_only())
}

pub(crate) fn lift_inc(
    ctx: &ProofContext,
    words: &DeviceTable<u64>,
    map: &DeviceTable<F128>,
    output: TableId<F128>,
) -> Result<DeviceTable<F128>, ScheduleError> {
    if map.len() != INC_MAP_FIELDS {
        return Err(ScheduleError::at(0, Failure::TableShape));
    }
    let out = ctx.reserve(output, words.len())?;
    let lease = words.ordered_fields();
    ctx.launch(
        "bjg_memory_lift_inc",
        [&lease, map, &out].into_iter(),
        |stream| {
            #[cfg(feature = "cuda")]
            crate::device::telemetry::called("bjg_memory_lift_inc");
            // SAFETY: the launch tracks each table use. The map has one entry
            // per byte value at each position and out has one field per word.
            unsafe {
                bjg_memory_lift_inc(
                    words.device().cast(),
                    map.device(),
                    out.device_mut(),
                    words.len() as u64,
                    stream,
                )
            }
        },
    )?;
    Ok(out.into_read_only())
}

#[cfg(feature = "cuda")]
extern "C" {
    fn bjg_memory_gather_operands(
        index: *const u32,
        statics: *const c_void,
        out: Handle,
        rows: u64,
        cycles: u64,
        slots: u64,
        stream: Handle,
    ) -> Status;

    fn bjg_memory_lift_inc(
        words: *const u64,
        map: *const c_void,
        out: Handle,
        cycles: u64,
        stream: Handle,
    ) -> Status;
}

#[cfg(not(feature = "cuda"))]
unsafe fn bjg_memory_gather_operands(
    _: *const u32,
    _: *const c_void,
    _: Handle,
    _: u64,
    _: u64,
    _: u64,
    _: Handle,
) -> Status {
    ERROR_NO_DEVICE
}

#[cfg(not(feature = "cuda"))]
unsafe fn bjg_memory_lift_inc(
    _: *const u64,
    _: *const c_void,
    _: Handle,
    _: u64,
    _: Handle,
) -> Status {
    ERROR_NO_DEVICE
}
