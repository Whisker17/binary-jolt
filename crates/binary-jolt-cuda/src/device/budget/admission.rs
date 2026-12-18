use super::{
    Refusal, Shape, Storage, COMMIT, EXPAND, MEMORY_BYTECODE, MEMORY_READ, MEMORY_VALUE, OPEN,
    OUTER, REDUCE_CYCLES, ROUTER_CYCLES, ROUTER_SLOTS,
};
use crate::device::expand::ExpandLayout;
use crate::device::plan::{align_up, ArenaPlan, Region, ALIGN};
use crate::device::whir::{
    AUX_CODEWORD, AUX_GROUPS, AUX_OPEN, AUX_TREE, COMMIT_SAMPLES, STATIC_CODEWORD, STATIC_GROUPS,
    STATIC_OPEN, STATIC_ROWS, STATIC_TREE,
};

/// RTX 5090 capacity after a margin for the CUDA context and kernel images.
pub const DEVICE_BYTES: u64 = 31 << 30;

/// Headroom the device fit check reserves outside the packed arena and paired external overhead.
pub const ARENA_RESERVE_BYTES: u64 = 256 << 20;

/// 29.5 GiB forecast proxy for reporting only; never rejects, splits, or slows admission.
pub const FORECAST_PROXY_BYTES: u64 = 30_208 << 20;

/// Paired external VRAM bounds for the single device fit decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rule49Bounds {
    /// Concurrent external VRAM outside the packed arena.
    pub overhead: u64,
    /// Available device free bytes before allocating the arena.
    pub free: u64,
    /// Measured peak VRAM across the active device session.
    pub measured: u64,
}

/// Outcome of the single device fit check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rule49Fit {
    pub packed: u64,
    pub allowance: u64,
    pub headroom: u64,
    pub exceeds_forecast_proxy: bool,
}

/// Single owner of the device fit rule: rejects `measured >= 31 GiB` or
/// `packed > min(31,744 MiB - overhead - 256 MiB, free)`.
pub fn check_rule49_fit(packed: u64, bounds: Rule49Bounds) -> Result<Rule49Fit, Refusal> {
    if bounds.measured >= DEVICE_BYTES {
        return Err(Refusal::MeasuredPeak {
            measured: bounds.measured,
            limit: DEVICE_BYTES,
        });
    }
    let budget = arena_budget(bounds.overhead)?;
    let allowance = budget.min(bounds.free);
    if packed > allowance {
        return Err(Refusal::Exceeds {
            peak: packed,
            capacity: allowance,
        });
    }
    Ok(Rule49Fit {
        packed,
        allowance,
        headroom: allowance - packed,
        exceeds_forecast_proxy: packed > FORECAST_PROXY_BYTES,
    })
}

fn arena_budget(overhead: u64) -> Result<u64, Refusal> {
    let ceiling = DEVICE_BYTES - ARENA_RESERVE_BYTES;
    ceiling.checked_sub(overhead).ok_or(Refusal::Exceeds {
        peak: overhead,
        capacity: ceiling,
    })
}

/// Places `shape` and checks the resulting packed arena against [`check_rule49_fit`].
pub fn fits_rule49(shape: &Shape, bounds: Rule49Bounds) -> Result<(ArenaPlan, Rule49Fit), Refusal> {
    let plan = fits(shape)?;
    let fit = check_rule49_fit(plan.bytes(), bounds)?;
    Ok((plan, fit))
}

/// Estimated compact checkpoint and tape bytes per eight cycles (168 MiB at
/// log T 26). The first-read census will replace this coefficient.
const CHECKPOINT_TAPE_BYTES_PER_EIGHT_CYCLES: u64 = 21;

/// Family record width estimate in bytes.
pub(super) const RECORD_BYTES: u64 = 128;

/// Estimated expanded trace bytes per cycle when a shape has not declared
/// expansion: eight words and the bytecode index.
const EXPANDED_BYTES_PER_CYCLE: u64 = 8 * 8 + 4;

/// Estimated static program region, rounded above the 0.1 GiB estimate.
const PROGRAM_BYTES: u64 = 128 << 20;

/// Places the shape's live regions and admits the exact size that the device
/// will allocate. The census and batch lanes refine each estimated region.
pub fn fits(shape: &Shape) -> Result<ArenaPlan, Refusal> {
    if shape.whir.is_some() {
        return place(shape, OPEN).or_else(|_| place(shape, COMMIT));
    }
    place(shape, COMMIT)
}

pub(crate) fn fits_regenerating(shape: &Shape) -> Result<ArenaPlan, Refusal> {
    place(shape, COMMIT)
}

fn place(shape: &Shape, codeword_last: u32) -> Result<ArenaPlan, Refusal> {
    if matches!(shape.storage, Storage::Oracles) {
        let plan = shape
            .tables
            .finish(Vec::new(), 16 * 1024 * 1024, [0; 3])
            .map_err(|_| Refusal::Overflow)?;
        return check_size(plan, shape);
    }
    if shape.committed_sheets == 0 {
        return Err(Refusal::NoSheets);
    }
    let sheets = u64::from(shape.committed_sheets);
    let trace = 1_u64.checked_shl(shape.log_t).ok_or(Refusal::Overflow)?;
    let scaled = |bytes: u64| trace.checked_mul(bytes).ok_or(Refusal::Overflow);
    let estimate = |declared, bytes| if declared { Ok(0) } else { scaled(bytes) };
    let all_sheets = |bytes: u64| scaled(bytes)?.checked_mul(sheets).ok_or(Refusal::Overflow);
    let rows = all_sheets(32)?;
    let whir = shape.whir.map_or(Ok([0; 4]), |whir| {
        let committed = u32::try_from(whir.log_rows)
            .ok()
            .and_then(|log_rows| 1_u64.checked_shl(log_rows));
        if committed != Some(trace.checked_mul(sheets).ok_or(Refusal::Overflow)?) {
            return Err(Refusal::CommitRows);
        }
        Ok([whir.codeword, whir.tree, whir.open, whir.open_region])
    })?;
    let [codeword, tree, open_leaves, open_region] = whir;
    let open_region = if shape.whir.is_some() {
        open_region
    } else {
        scaled(79)?
    };
    let commit_samples = shape.whir.map_or(0, |whir| whir.commit_samples);
    let records = shape
        .family_domain_exponents
        .iter()
        .copied()
        .chain(
            shape
                .integer_record_estimate
                .filter(|_| !shape.holds_record_rows()),
        )
        .try_fold(0_u64, |sum, exponent| {
            1_u64
                .checked_shl(exponent)
                .and_then(|domain| domain.checked_mul(RECORD_BYTES))
                .and_then(|bytes| sum.checked_add(bytes))
        })
        .ok_or(Refusal::Overflow)?;
    let compact = align_up(
        scaled(CHECKPOINT_TAPE_BYTES_PER_EIGHT_CYCLES)?
            .div_ceil(8)
            .max(ALIGN),
    )
    .ok_or(Refusal::Overflow)?;
    let upload_bytes = usize::try_from(compact)
        .map_err(|_| Refusal::Overflow)?
        .max(shape.expand.as_ref().map_or(0, ExpandLayout::upload_bytes));
    let expanded = shape.expand.is_some();
    let memory_trace = shape.memory_trace.is_some();
    let ram_addresses = estimate(memory_trace, 16)?;
    let compact_estimate = if expanded { 0 } else { compact };
    let continuation = !shape.continuation_cuts.is_empty();
    let memory_read = shape.memory.declared_read() || continuation;
    let memory_value = shape.memory.declared_value() || continuation;
    let memory_bytecode = shape.memory.declared_bytecode() || continuation;
    let ram_image_estimate = estimate(memory_read, 4)?;

    // The RAM estimates assume K_ram = T/2, the reference block's shape.
    // Batch rows exclude the cross-batch tables listed separately.
    let statics = shape.whir.and_then(|trace| trace.statics);
    let reservations = [
        ("committed rows", rows, EXPAND, OPEN, false),
        ("family records", records, EXPAND, OPEN, true),
        (
            "checkpoint and value tape A",
            compact_estimate,
            EXPAND,
            OPEN,
            true,
        ),
        (
            "checkpoint and value tape B",
            compact_estimate,
            EXPAND,
            OPEN,
            true,
        ),
        ("static program", PROGRAM_BYTES, EXPAND, OPEN, true),
        ("initial RAM image", ram_image_estimate, EXPAND, OPEN, true),
        ("final RAM image", ram_image_estimate, EXPAND, OPEN, true),
        (
            "memory trace",
            estimate(expanded && memory_trace, 10)?,
            EXPAND,
            REDUCE_CYCLES,
            true,
        ),
        (
            "bytecode groups",
            estimate(expanded && memory_bytecode, 4)?,
            EXPAND,
            REDUCE_CYCLES,
            true,
        ),
        ("level-0 Merkle tree", tree, COMMIT, OPEN, false),
        (
            "WHIR commit codeword",
            codeword,
            COMMIT,
            codeword_last,
            false,
        ),
        (
            COMMIT_SAMPLES,
            if codeword_last == OPEN {
                commit_samples
            } else {
                0
            },
            COMMIT,
            COMMIT,
            false,
        ),
        ("WHIR opening lane groups", open_leaves, OPEN, OPEN, false),
        (
            "cross-batch Inc",
            estimate(memory_read && memory_value, 16)?,
            ROUTER_CYCLES,
            MEMORY_VALUE,
            false,
        ),
        (
            "cross-batch RAM addresses",
            ram_addresses,
            MEMORY_READ,
            MEMORY_VALUE,
            false,
        ),
        (
            "scatter plan",
            scaled(4)?,
            ROUTER_SLOTS,
            MEMORY_BYTECODE,
            false,
        ),
        (
            "spartan.outer",
            estimate(shape.outer.is_some(), 73)?,
            OUTER,
            OUTER,
            true,
        ),
        (
            "trace.expand",
            estimate(expanded, EXPANDED_BYTES_PER_CYCLE)?,
            OUTER,
            REDUCE_CYCLES,
            true,
        ),
        (
            "router.slots",
            estimate(shape.routers.slots.is_some() || continuation, 21)?,
            ROUTER_SLOTS,
            ROUTER_SLOTS,
            true,
        ),
        // The bigint banks and the record-proportional members are unsized.
        (
            "router.cycles native and links",
            estimate(shape.routers.cycles.is_some() || continuation, 63)?,
            ROUTER_CYCLES,
            ROUTER_CYCLES,
            true,
        ),
        (
            "memory.read",
            estimate(memory_read, 100)?,
            MEMORY_READ,
            MEMORY_READ,
            true,
        ),
        (
            "memory.value",
            estimate(memory_value, 24)?,
            MEMORY_VALUE,
            MEMORY_VALUE,
            true,
        ),
        (
            "memory.bytecode",
            estimate(memory_bytecode, 21)?,
            MEMORY_BYTECODE,
            MEMORY_BYTECODE,
            true,
        ),
        (
            "reduce.cycles native",
            estimate(shape.reduce.cycles.is_some() || continuation, 103)?,
            REDUCE_CYCLES,
            REDUCE_CYCLES,
            true,
        ),
        ("WHIR open", open_region, OPEN, OPEN, shape.whir.is_none()),
    ]
    .into_iter()
    .chain(statics.into_iter().flat_map(|s| {
        [
            (STATIC_ROWS, s.rows, EXPAND, u32::MAX, false),
            (STATIC_TREE, s.tree, EXPAND, u32::MAX, false),
            (STATIC_CODEWORD, s.codeword, EXPAND, u32::MAX, false),
            (STATIC_OPEN, s.open, OPEN, OPEN, false),
            (STATIC_GROUPS, s.groups, OPEN, OPEN, false),
        ]
    }))
    .chain(shape.auxiliary_extents().into_iter().flat_map(|aux| {
        [
            (AUX_CODEWORD, aux.codeword, EXPAND, u32::MAX, false),
            (AUX_TREE, aux.tree, EXPAND, u32::MAX, false),
            (AUX_GROUPS, aux.open, EXPAND, u32::MAX, false),
            (AUX_OPEN, aux.open_region, EXPAND, u32::MAX, false),
        ]
    }))
    .map(|(name, bytes, first, last, estimated)| Region {
        name,
        bytes,
        first,
        last,
        estimated,
    })
    .collect();

    let whir_readback_bytes = [
        shape.whir.as_ref().map_or(0, |trace| trace.readback_bytes),
        shape
            .auxiliary_extents()
            .map_or(0, |aux| aux.readback_bytes),
        statics.map_or(0, |s| s.replies),
    ];
    let mut plan = shape
        .tables
        .finish(reservations, upload_bytes, whir_readback_bytes)
        .map_err(|_| Refusal::Overflow)?;
    plan.whir_openings.clone_from(&shape.whir_openings);
    plan.trace_log_rows.clone_from(&shape.trace_log_rows);
    plan.variable_trace_rows = shape.variable_trace_rows;
    if shape.holds_record_rows() {
        plan.expose_committed_rows("committed rows")
            .map_err(|_| Refusal::Overflow)?;
    }
    check_size(plan, shape)
}

fn check_size(plan: ArenaPlan, shape: &Shape) -> Result<ArenaPlan, Refusal> {
    let peak = plan.bytes();
    let capacity = match shape.storage {
        Storage::Integrated => DEVICE_BYTES,
        Storage::Oracles => arena_budget(0)?,
        Storage::Working { oracle_bytes } => arena_budget(oracle_bytes)?,
    };
    if peak > capacity || peak == DEVICE_BYTES {
        return Err(Refusal::Exceeds { peak, capacity });
    }
    Ok(plan)
}
