use crate::device::encoding::limbs;
#[cfg(feature = "cuda")]
use crate::device::ffi::{Handle, Status};
use jolt_field::F128;
use std::mem::size_of;

/// A device address. Never dereferenced on the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct DevicePtr(pub(crate) u64);

/// All 256 columns of original packed rows, weighted by the concatenated
/// low/high equality tables supplied by BK. Each block writes 256 partials.
/// Pointers name distinct allocation bases; `valid` checks every extent.
#[derive(Clone, Debug)]
pub(crate) struct BitsColumnsLaunch {
    pub rows: DevicePtr,
    pub rows_len: u64,
    pub equalities: DevicePtr,
    pub equalities_len: u64,
    pub low_len: u64,
    pub high_len: u64,
    pub partials: DevicePtr,
    pub partials_len: u64,
    pub cycles: u64,
    pub live_rows: u64,
    pub suffix_weight: F128,
    pub sheet: u32,
    pub blocks: u32,
}

impl BitsColumnsLaunch {
    pub(crate) fn valid(&self) -> bool {
        let pointers = [self.rows, self.equalities, self.partials];
        self.cycles.is_power_of_two()
            && (1..=self.cycles).contains(&self.live_rows)
            && self.low_len.is_power_of_two()
            && self.high_len.is_power_of_two()
            && u128::from(self.low_len) * u128::from(self.high_len) == u128::from(self.cycles)
            && u128::from(self.low_len) + u128::from(self.high_len)
                <= u128::from(self.equalities_len)
            && self.sheet < 2
            && 4 * u128::from(self.cycles) * (u128::from(self.sheet) + 1)
                <= u128::from(self.rows_len)
            && u128::from(self.rows_len) * 8 <= u128::from(u64::MAX)
            && u128::from(self.equalities_len) * 16 <= u128::from(u64::MAX)
            && u128::from(self.partials_len) * 16 <= u128::from(u64::MAX)
            && self.partials_len >= u64::from(self.blocks) * 256
            && u64::from(self.blocks) == self.live_rows.div_ceil(256).min(4096)
            && pointers.iter().all(|pointer| pointer.0 != 0)
            && pointers
                .iter()
                .enumerate()
                .all(|(i, pointer)| !pointers[..i].contains(pointer))
    }
}

/// Reduce each of the 256 columns across the initialized partial records.
#[derive(Clone, Debug)]
pub(crate) struct BitsColumnsReduceLaunch {
    pub partials: DevicePtr,
    pub partials_len: u64,
    pub blocks: u64,
    pub out: DevicePtr,
    pub out_len: u64,
}

impl BitsColumnsReduceLaunch {
    pub(crate) fn valid(&self) -> bool {
        (1..=4096).contains(&self.blocks)
            && u128::from(self.blocks) * 256 <= u128::from(self.partials_len)
            && u128::from(self.partials_len) * 16 <= u128::from(u64::MAX)
            && self.out_len >= 256
            && u128::from(self.out_len) * 16 <= u128::from(u64::MAX)
            && self.partials.0 != 0
            && self.out.0 != 0
            && self.partials != self.out
    }
}

#[repr(C)]
pub(super) struct BitsColumnsArgs {
    rows: u64,
    equalities: u64,
    partials: u64,
    rows_len: u64,
    equalities_len: u64,
    partials_len: u64,
    cycles: u64,
    low_len: u64,
    high_len: u64,
    live_rows: u64,
    suffix_weight: [u64; 2],
    blocks: u32,
    sheet: u32,
}

#[repr(C)]
pub(super) struct BitsColumnsReduceArgs {
    partials: u64,
    out: u64,
    partials_len: u64,
    blocks: u64,
    out_len: u64,
}

const _: () = {
    assert!(size_of::<BitsColumnsArgs>() == 104);
    assert!(size_of::<BitsColumnsReduceArgs>() == 40);
};

#[cfg(feature = "cuda")]
extern "C" {
    pub(super) fn binary_jolt_launch_bits_columns(
        stream: Handle,
        args: *const BitsColumnsArgs,
    ) -> Status;
    pub(super) fn binary_jolt_launch_bits_columns_reduce(
        stream: Handle,
        args: *const BitsColumnsReduceArgs,
    ) -> Status;
}

pub(super) fn bits_columns_args(launch: &BitsColumnsLaunch) -> Option<BitsColumnsArgs> {
    if !launch.valid() {
        return None;
    }
    Some(BitsColumnsArgs {
        rows: launch.rows.0,
        equalities: launch.equalities.0,
        partials: launch.partials.0,
        rows_len: launch.rows_len,
        equalities_len: launch.equalities_len,
        partials_len: launch.partials_len,
        cycles: launch.cycles,
        low_len: launch.low_len,
        high_len: launch.high_len,
        live_rows: launch.live_rows,
        suffix_weight: limbs(launch.suffix_weight),
        blocks: launch.blocks,
        sheet: launch.sheet,
    })
}

/// # Safety
/// The descriptor ranges must stay live on the supplied stream until both
/// launches complete. Only the partials output and the reduction input may
/// overlap, and they must refer to the same partials buffer.
#[cfg(feature = "cuda")]
pub(crate) unsafe fn enqueue_snapshot_columns(
    stream: Handle,
    columns: &BitsColumnsLaunch,
    reduce: &BitsColumnsReduceLaunch,
) -> Status {
    let (Some(columns), Some(reduce)) =
        (bits_columns_args(columns), bits_columns_reduce_args(reduce))
    else {
        return 1; // cudaErrorInvalidValue
    };
    crate::device::count_launch("binary_jolt_launch_bits_columns");
    // SAFETY: the caller keeps the checked arena ranges leased through the launches.
    let status = unsafe { binary_jolt_launch_bits_columns(stream, &raw const columns) };
    if status == 0 {
        crate::device::count_launch("binary_jolt_launch_bits_columns_reduce");
        // SAFETY: the reduction reads the leased partials on the same stream.
        return unsafe { binary_jolt_launch_bits_columns_reduce(stream, &raw const reduce) };
    }
    status
}

pub(super) fn bits_columns_reduce_args(
    launch: &BitsColumnsReduceLaunch,
) -> Option<BitsColumnsReduceArgs> {
    if !launch.valid() {
        return None;
    }
    Some(BitsColumnsReduceArgs {
        partials: launch.partials.0,
        out: launch.out.0,
        partials_len: launch.partials_len,
        blocks: launch.blocks,
        out_len: launch.out_len,
    })
}

#[cfg(test)]
mod tests;
