//! C++17 host conformance wrappers over `cuda/device/router_cycles/bridge_host.cpp`.

use super::{
    BridgeError, MappedGatherDirectory, MappedTerm, SparseEntry, WeightedPacking, FACTORS,
    ROLE_COUNTS, SHAPES,
};
use jolt_field::{Zero, F128};

const FULL_COLUMNS: usize = SHAPES + FACTORS + 1;
pub const BYTE_TABLE_FIELDS: usize = 8 * 256;
pub type CompactBindTriple = (
    [F128; FULL_COLUMNS],
    [F128; FULL_COLUMNS],
    [F128; FULL_COLUMNS],
);

/// Inputs for 4 cycles into the 52-byte planar `CompactR0Tile` R0 -> R1 -> R2 bridge.
#[derive(Clone, Copy, Debug)]
pub struct CompactR0Inputs {
    pub variant: [F128; 4],
    pub memory: [F128; 4],
    pub compare: [F128; 4],
    pub codes: [u32; 4],
    pub rs2: [u64; 4],
    pub branch: [F128; 4],
}

extern "C" {
    fn binary_jolt_bridge_project_host(
        gather_count: u32,
        source_count: u32,
        gather_starts: *const u64,
        gather_sources: *const u32,
        terms: *const MappedTerm,
        term_count: u64,
        tables: *const F128,
        table_len: u64,
        points: *const F128,
        points_len: u64,
        eq_bit: *const F128,
        alphas: *const F128,
        record_cycles: *const u32,
        live_records: u64,
        cycles: u64,
        unscaled_out: *mut F128,
        combined_out: *mut F128,
    );
    fn binary_jolt_bridge_sparse_round_host(
        entries: *const SparseEntry,
        missing_sources: *const F128,
        count: u64,
        r: *const F128,
        sums_out: *mut F128,
        next_entries: *mut SparseEntry,
        next_count: *mut u64,
    );
    fn binary_jolt_bridge_sparse_materialize_host(
        entries: *const SparseEntry,
        count: u64,
        gap_sources: *const F128,
        dense_len: u64,
        dense_sources: *mut F128,
        dense_weights: *mut F128,
    );
    fn binary_jolt_bridge_pack_code_host(codes: *const u8, exit_flag: bool, out: *mut u32) -> bool;
    fn binary_jolt_bridge_unpack_code_host(word: u32, codes: *mut u8, exit_flag: *mut bool)
        -> bool;
    fn binary_jolt_bridge_compact_r0_r1_r2_host(
        variant: *const F128,
        memory: *const F128,
        compare: *const F128,
        codes: *const u32,
        rs2: *const u64,
        branch: *const F128,
        byte_tables: *const F128,
        factor_tables: *const F128,
        factor_len: u64,
        factor_offsets: *const u32,
        exit_scale: *const F128,
        r0: *const F128,
        r1: *const F128,
        full_r1_even: *mut F128,
        full_r1_odd: *mut F128,
        full_r2: *mut F128,
    );
}

/// Runs the C++17 `project_mapped_gathers_record` kernel across `record_cycles`,
/// returning `(unscaled[gather * cycles + cycle], combined[source * cycles + cycle])`.
pub fn project_mapped_gathers(
    directory: &MappedGatherDirectory,
    eq_bit: &[F128; 64],
    record_cycles: &[u32],
    cycles: usize,
) -> Result<(Vec<F128>, Vec<F128>), BridgeError> {
    directory.validate_buffers()?;
    if cycles == 0 {
        return Err(BridgeError::InvalidBuffer("cycles must be nonzero"));
    }
    let gather_count = directory.alphas.len();
    let source_count = directory.sources.len();
    let unscaled_len = gather_count
        .checked_mul(cycles)
        .ok_or(BridgeError::Overflow)?;
    let combined_len = source_count
        .checked_mul(cycles)
        .ok_or(BridgeError::Overflow)?;
    let mut unscaled = vec![F128::zero(); unscaled_len];
    let mut combined = vec![F128::zero(); combined_len];
    // SAFETY: `validate_buffers` verified every table, point, and source index, and
    // every slice pointer covers the exact count passed to the C++17 host wrapper.
    unsafe {
        binary_jolt_bridge_project_host(
            u32::try_from(gather_count).map_err(|_| BridgeError::Overflow)?,
            u32::try_from(source_count).map_err(|_| BridgeError::Overflow)?,
            directory.gather_starts.as_ptr(),
            directory.gather_sources.as_ptr(),
            directory.terms.as_ptr(),
            directory.terms.len() as u64,
            directory.tables.as_ptr(),
            directory.tables.len() as u64,
            directory.points.as_ptr(),
            directory.points.len() as u64,
            eq_bit.as_ptr(),
            directory.alphas.as_ptr(),
            record_cycles.as_ptr(),
            record_cycles.len() as u64,
            cycles as u64,
            unscaled.as_mut_ptr(),
            combined.as_mut_ptr(),
        );
    }
    Ok((unscaled, combined))
}

/// Runs one sparse quadratic round step with missing-sibling sources.
pub fn sparse_round(
    entries: &[SparseEntry],
    missing_sources: &[F128],
    r: F128,
) -> Result<([F128; 3], Vec<SparseEntry>), BridgeError> {
    if entries.len() != missing_sources.len() {
        return Err(BridgeError::InvalidBuffer(
            "sparse entries and missing_sources length mismatch",
        ));
    }
    for pair in entries.windows(2) {
        if pair[0].index >= pair[1].index {
            return Err(BridgeError::InvalidBuffer(
                "sparse entries must have strictly increasing indices",
            ));
        }
    }
    let mut sums = [F128::zero(); 3];
    let mut next = vec![SparseEntry::default(); entries.len()];
    let mut next_count = 0_u64;
    // SAFETY: `next` has length `entries.len()`, which bounds the compacted pair count.
    unsafe {
        binary_jolt_bridge_sparse_round_host(
            entries.as_ptr(),
            missing_sources.as_ptr(),
            entries.len() as u64,
            &raw const r,
            sums.as_mut_ptr(),
            next.as_mut_ptr(),
            &raw mut next_count,
        );
    }
    next.truncate(next_count as usize);
    Ok((sums, next))
}

/// Materializes a sparse frontier into dense `(sources, weights)` banks,
/// populating every gap index with its exact source and zero weight.
pub fn sparse_materialize(
    entries: &[SparseEntry],
    gap_sources: &[F128],
) -> Result<(Vec<F128>, Vec<F128>), BridgeError> {
    let len = gap_sources.len();
    for pair in entries.windows(2) {
        if pair[0].index >= pair[1].index {
            return Err(BridgeError::InvalidBuffer(
                "sparse entries must have strictly increasing indices",
            ));
        }
    }
    if let Some(last) = entries.last() {
        if usize::try_from(last.index).is_err_and(|_| true) || (last.index as usize) >= len {
            return Err(BridgeError::InvalidBuffer(
                "sparse entry index exceeds dense length",
            ));
        }
    }
    let mut dense_sources = vec![F128::zero(); len];
    let mut dense_weights = vec![F128::zero(); len];
    // SAFETY: `entries` is strictly sorted inside `0..len` and all dense slices have length `len`.
    unsafe {
        binary_jolt_bridge_sparse_materialize_host(
            entries.as_ptr(),
            entries.len() as u64,
            gap_sources.as_ptr(),
            len as u64,
            dense_sources.as_mut_ptr(),
            dense_weights.as_mut_ptr(),
        );
    }
    Ok((dense_sources, dense_weights))
}

/// Runs the C++17 `pack_weighted_code` helper.
pub fn pack_code(codes: [u8; FACTORS], exit: bool) -> Option<u32> {
    let mut out = 0_u32;
    // SAFETY: `codes` has `FACTORS` bytes and `out` is a valid `u32`.
    let ok = unsafe { binary_jolt_bridge_pack_code_host(codes.as_ptr(), exit, &raw mut out) };
    ok.then_some(out)
}

/// Runs the C++17 `unpack_weighted_code` helper.
pub fn unpack_code(word: u32) -> Option<([u8; FACTORS], bool)> {
    let mut codes = [0_u8; FACTORS];
    let mut exit = false;
    // SAFETY: `codes` has `FACTORS` bytes and `exit` is a valid `bool`.
    let ok =
        unsafe { binary_jolt_bridge_unpack_code_host(word, codes.as_mut_ptr(), &raw mut exit) };
    ok.then_some((codes, exit))
}

/// Runs the C++17 52-byte planar `CompactR0Tile` -> R1 -> R2 bind &
/// reconstruction path over four cycles, reconstructing `Shift` from `rs2`
/// via `byte_tables` and taking `Branch` from the row image.
pub fn compact_r0_r1_r2(
    inputs: &CompactR0Inputs,
    byte_tables: &[F128],
    factor_tables: &[F128],
    factor_offsets: [u32; FACTORS],
    exit_scale: F128,
    r0: F128,
    r1: F128,
) -> Result<CompactBindTriple, BridgeError> {
    if byte_tables.len() != BYTE_TABLE_FIELDS {
        return Err(BridgeError::InvalidBuffer(
            "byte_tables must hold 8 * 256 fields",
        ));
    }
    for &code in &inputs.codes {
        let _ = WeightedPacking::unpack(code)?;
    }
    for role in 0..FACTORS {
        let start = factor_offsets[role] as usize;
        let end = start
            .checked_add(usize::from(ROLE_COUNTS[role]))
            .ok_or(BridgeError::InvalidBuffer("factor offset overflow"))?;
        if end > factor_tables.len() {
            return Err(BridgeError::InvalidBuffer(
                "factor_tables shorter than role range",
            ));
        }
    }
    let mut full_r1_even = [F128::zero(); FULL_COLUMNS];
    let mut full_r1_odd = [F128::zero(); FULL_COLUMNS];
    let mut full_r2 = [F128::zero(); FULL_COLUMNS];
    // SAFETY: `byte_tables`, `factor_tables`, and every packed role code were
    // bounds-checked above against `ROLE_COUNTS` and `BYTE_TABLE_FIELDS`.
    unsafe {
        binary_jolt_bridge_compact_r0_r1_r2_host(
            inputs.variant.as_ptr(),
            inputs.memory.as_ptr(),
            inputs.compare.as_ptr(),
            inputs.codes.as_ptr(),
            inputs.rs2.as_ptr(),
            inputs.branch.as_ptr(),
            byte_tables.as_ptr(),
            factor_tables.as_ptr(),
            factor_tables.len() as u64,
            factor_offsets.as_ptr(),
            &raw const exit_scale,
            &raw const r0,
            &raw const r1,
            full_r1_even.as_mut_ptr(),
            full_r1_odd.as_mut_ptr(),
            full_r2.as_mut_ptr(),
        );
    }
    Ok((full_r1_even, full_r1_odd, full_r2))
}
