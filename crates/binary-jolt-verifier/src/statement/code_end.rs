use binary_jolt_arith::Grid;

/// Exclusive RAM word index of the PC range's end: the least `K_ram` whose
/// domain holds the code. `None` when the code starts below `lowest`.
pub fn code_ram_end(lowest: u64, grid: &Grid) -> Option<u64> {
    let start = grid.pc_base().checked_sub(lowest)?;
    u64::try_from((u128::from(start) + grid.code_bytes()).div_ceil(8)).ok()
}
