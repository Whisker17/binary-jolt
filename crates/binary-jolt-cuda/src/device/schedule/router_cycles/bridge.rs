//! Active-router resident bridge:
//! - Uncapped mapped M gather directory lowering (matching `bridge.cuh::MappedTerm`)
//! - Owner-set prefix pricing and `[344, 408) MiB` registration lease checks
//! - Sparse-to-dense switching policy and compact R0/R1/R2 weighted code packing
//! - Interface-first seams (`ResidentPrefixProvider`, `ResidentCycleBridge`) and
//!   hosted member order validation (`RouterBridgeHandoff`).

#[cfg(all(test, not(feature = "cuda")))]
mod probe;
#[cfg(all(test, not(feature = "cuda")))]
pub(crate) use probe::{check_projection, ProjectionProbe};

use std::collections::HashMap;
use std::mem::size_of;
use std::ops::Range;

use binary_jolt_transcript::schedule::Failure;
use binary_jolt_verifier::bitz::bridge::claims::{SourceGather, SourceId};
use binary_jolt_verifier::bitz::bridge::weights::{Omega, TableBits, MAX_TERMS};
use binary_jolt_verifier::points::equality_table;
use jolt_field::F128;
use thiserror::Error;

use super::{HostedCyclesCapacity, ScheduleError, TableId, FACTORS, ROUTER_CYCLES, SHAPES};
use crate::device::{DeviceCopy, DeviceTable, GpuError, ProofContext, Shape};

/// Registration lease window `[344 MiB, 408 MiB)` in the L2 arena (64 MiB).
pub const REGISTRATION_LEASE_START: usize = 344 << 20;
pub const REGISTRATION_LEASE_END: usize = 408 << 20;
pub const REGISTRATION_LEASE_BYTES: usize = REGISTRATION_LEASE_END - REGISTRATION_LEASE_START;
pub const LEASE_ALIGN: usize = 256;

/// Checked prefix bounds across the catalogue.
pub const PREFIX_CATALOGUE_PAIRS_BOUND: usize = 36_699;
pub const PREFIX_PARTIAL_VECTORS_BOUND: usize = 49_152;
pub const PARTIAL_CONTRIBUTION_BATCH: usize = 2048;

/// L2 compact tile byte extents.
pub const TILE_512_BYTES: usize = 43_008;
pub const HALF_TILE_256_BYTES: usize = 21_504;
pub const COMPACT_R0_CYCLE_BYTES: usize = 52;
pub const COMPACT_R0_TILE_BYTES: usize = 256 * COMPACT_R0_CYCLE_BYTES;

/// L2 weighted code bit packing geometry.
pub const ROLE_COUNTS: [u8; FACTORS] = [65, 9, 9, 9, 9, 17, 2, 2];
pub const ROLE_WIDTHS: [u32; FACTORS] = [7, 4, 4, 4, 4, 5, 1, 1];
pub const ROLE_OFFSETS: [u32; FACTORS] = [0, 7, 11, 15, 19, 23, 28, 29];
pub const EXIT_BIT: u32 = 30;
pub const RESERVED_BIT: u32 = 31;

const GEOM_WORD_BIT: u64 = 1 << 32;
const GEOM_ACTIVE_BIT: u64 = 1 << 33;

/// Errors raised when lowering, pricing, or checking L2 bridge inputs.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum BridgeError {
    #[error("compact single-endpoint omega has {terms} terms, exceeding {MAX_TERMS}")]
    CompactTermLimit { terms: usize },
    #[error("mapped gather count {gathers} does not match alpha count {alphas}")]
    AlphaCount { gathers: usize, alphas: usize },
    #[error("mapped gather geometry overflowed device bounds")]
    Overflow,
    #[error("registration directory requires {bytes} bytes, exceeding {REGISTRATION_LEASE_BYTES}")]
    LeaseOverflow { bytes: usize },
    #[error("lease offset {offset} is not {LEASE_ALIGN}-byte aligned")]
    Unaligned { offset: usize },
    #[error("prefix plan exceeds catalogue bound: {pairs} pairs (max {PREFIX_CATALOGUE_PAIRS_BOUND}), {partials} partials (max {PREFIX_PARTIAL_VECTORS_BOUND})")]
    PrefixCapacity { pairs: usize, partials: usize },
    #[error("invalid weighted role code at role {role}: {code}")]
    RoleCode { role: usize, code: u8 },
    #[error("weighted code has reserved bit 31 set")]
    ReservedBitSet,
    #[error("weighted role column permutation is invalid")]
    RolePermutation,
    #[error("hosted member handoff order violated: {0}")]
    HandoffOrder(&'static str),
    #[error("prefix residual or advice coverage check failed: {0}")]
    Verification(String),
    #[error("invalid bridge buffer: {0}")]
    InvalidBuffer(&'static str),
    #[error("device launch failed: {0}")]
    Device(String),
    #[error("CUDA device projection unavailable in non-CUDA build")]
    DeviceUnavailable,
}

/// `bjg_bridge::MappedTerm` in `cuda/device/router_cycles/bridge.cuh` (64 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MappedTerm {
    pub scale: F128,
    pub global_start: u64,
    pub table_offset: u64,
    pub row_offset: u64,
    pub point_offset: u64,
    pub endpoint_index: u64,
    pub packed_geometry: u64,
}

/// `bjg_bridge::SparseEntry` in `cuda/device/router_cycles/bridge.cuh` (48 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SparseEntry {
    pub index: u64,
    pub pad: u64,
    pub source: F128,
    pub weight: F128,
}

/// `bjg_bridge::CompactR0Tile` in `cuda/device/router_cycles/bridge.cuh` (13,312 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CompactR0Tile {
    pub variant: [F128; 256],
    pub memory: [F128; 256],
    pub compare: [F128; 256],
    pub codes: [u32; 256],
}

impl Default for CompactR0Tile {
    fn default() -> Self {
        Self {
            variant: [F128::default(); 256],
            memory: [F128::default(); 256],
            compare: [F128::default(); 256],
            codes: [0; 256],
        }
    }
}

/// `bjg_bridge::CompactR1Pair` in `cuda/device/router_cycles/bridge.cuh` (176 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CompactR1Pair {
    pub kept: [F128; 10],
    pub code_even: u32,
    pub code_odd: u32,
    pub pad: [u32; 2],
}

// SAFETY: `MappedTerm` is `#[repr(C)]` with `F128` followed by six `u64` fields (64 bytes, no padding).
unsafe impl DeviceCopy for MappedTerm {}
// SAFETY: `SparseEntry` is `#[repr(C)]` with two `u64` fields and two `F128` fields (48 bytes, no padding).
unsafe impl DeviceCopy for SparseEntry {}
// SAFETY: `CompactR0Tile` is `#[repr(C)]` with three `[F128; 256]` planes and `[u32; 256]` (13,312 bytes, no padding).
unsafe impl DeviceCopy for CompactR0Tile {}
// SAFETY: `CompactR1Pair` is `#[repr(C)]` with `[F128; 10]` followed by four `u32` fields (176 bytes, no padding).
unsafe impl DeviceCopy for CompactR1Pair {}

const _: () = {
    assert!(size_of::<MappedTerm>() == 64);
    assert!(size_of::<SparseEntry>() == 48);
    assert!(size_of::<CompactR0Tile>() == COMPACT_R0_TILE_BYTES);
    assert!(size_of::<CompactR1Pair>() == 176);
    assert!(COMPACT_R0_TILE_BYTES == 13_312);
    assert!(TILE_512_BYTES == 2 * HALF_TILE_256_BYTES);
};

fn align_up(value: usize, align: usize) -> Result<usize, BridgeError> {
    let rem = value % align;
    if rem == 0 {
        Ok(value)
    } else {
        value.checked_add(align - rem).ok_or(BridgeError::Overflow)
    }
}

/// Checks the verifier's [`MAX_TERMS`] (64) limit for a single compact endpoint.
/// Combined and mapped gathers bypass this cap via [`MappedGatherDirectory`].
pub fn check_compact_term_limit(omega: &Omega) -> Result<(), BridgeError> {
    let terms = omega.table_tensors().len();
    if terms > MAX_TERMS {
        return Err(BridgeError::CompactTermLimit { terms });
    }
    Ok(())
}

/// Device tables backing a resident [`MappedGatherDirectory::launch_project_device`] launch.
pub struct BridgeProjectTables<'a> {
    pub gather_starts: &'a DeviceTable<u64>,
    pub gather_sources: &'a DeviceTable<u32>,
    pub terms: &'a DeviceTable<MappedTerm>,
    pub tables: &'a DeviceTable<F128>,
    pub points: &'a DeviceTable<F128>,
    pub eq_bit: &'a DeviceTable<F128>,
    pub alphas: &'a DeviceTable<F128>,
    pub record_cycles: &'a DeviceTable<u32>,
    pub unscaled_out: &'a DeviceTable<F128>,
    pub combined_out: &'a DeviceTable<F128>,
}

/// Uncapped device directory for mapped M/X gathers and pointer combination.
///
/// Combined weights are grouped per distinct [`SourceId`] (matching
/// `prover::sources::projection::cycle::projected_cycle_sources`) so equal-weight
/// gathers for distinct sources never cancel in `F_2^128`.
#[derive(Clone, Debug)]
pub struct MappedGatherDirectory {
    pub gather_starts: Vec<u64>,
    pub sources: Vec<SourceId>,
    pub gather_sources: Vec<u32>,
    pub terms: Vec<MappedTerm>,
    pub tables: Vec<F128>,
    pub points: Vec<F128>,
    pub alphas: Vec<F128>,
}

impl MappedGatherDirectory {
    /// Lowers mapped `gathers` with combination weights `alphas` without any
    /// 64-term cap, interning source groups, table owners, and high points in
    /// first-use order.
    pub fn compile(gathers: &[SourceGather], alphas: &[F128]) -> Result<Self, BridgeError> {
        if gathers.len() != alphas.len() {
            return Err(BridgeError::AlphaCount {
                gathers: gathers.len(),
                alphas: alphas.len(),
            });
        }
        let mut gather_starts = Vec::with_capacity(gathers.len() + 1);
        let mut sources = Vec::new();
        let mut gather_sources = Vec::with_capacity(gathers.len());
        let mut terms = Vec::new();
        let mut tables = Vec::new();
        let mut points = Vec::new();
        let mut source_intern: HashMap<SourceId, u32> = HashMap::new();
        let mut table_intern: HashMap<(usize, usize), u64> = HashMap::new();
        let mut point_intern: HashMap<Vec<u128>, u64> = HashMap::new();

        gather_starts.push(0);
        for (gather_index, gather) in gathers.iter().enumerate() {
            let source_index = if let Some(&index) = source_intern.get(&gather.source) {
                index
            } else {
                let index = u32::try_from(sources.len()).map_err(|_| BridgeError::Overflow)?;
                sources.push(gather.source);
                let _ = source_intern.insert(gather.source, index);
                index
            };
            gather_sources.push(source_index);
            for tensor in gather.omega.table_tensors() {
                let low_log = u16::try_from(tensor.low_log()).map_err(|_| BridgeError::Overflow)?;
                let point_len =
                    u16::try_from(tensor.point().len()).map_err(|_| BridgeError::Overflow)?;
                if usize::from(low_log)
                    .checked_add(usize::from(point_len))
                    .is_none_or(|sum| sum >= 64)
                {
                    return Err(BridgeError::Overflow);
                }
                let table_slice = tensor.table();
                let table_key = (table_slice.as_ptr().addr(), table_slice.len());
                let table_offset = if let Some(&offset) = table_intern.get(&table_key) {
                    offset
                } else {
                    let offset = u64::try_from(tables.len()).map_err(|_| BridgeError::Overflow)?;
                    tables.extend_from_slice(table_slice);
                    let _ = table_intern.insert(table_key, offset);
                    offset
                };
                let point_key: Vec<u128> = tensor.point().iter().map(|v| v.to_raw()).collect();
                let point_offset = if let Some(&offset) = point_intern.get(&point_key) {
                    offset
                } else {
                    let offset = u64::try_from(points.len()).map_err(|_| BridgeError::Overflow)?;
                    points.extend_from_slice(tensor.point());
                    let _ = point_intern.insert(point_key, offset);
                    offset
                };
                let is_word = matches!(tensor.bits(), TableBits::Word);
                let packed_geometry = u64::from(low_log)
                    | (u64::from(point_len) << 16)
                    | (if is_word { GEOM_WORD_BIT } else { 0 })
                    | GEOM_ACTIVE_BIT;
                terms.push(MappedTerm {
                    scale: tensor.coefficient,
                    global_start: u64::try_from(tensor.start())
                        .map_err(|_| BridgeError::Overflow)?,
                    table_offset,
                    row_offset: 0,
                    point_offset,
                    endpoint_index: gather_index as u64,
                    packed_geometry,
                });
            }
            let end = u64::try_from(terms.len()).map_err(|_| BridgeError::Overflow)?;
            gather_starts.push(end);
        }

        let directory = Self {
            gather_starts,
            sources,
            gather_sources,
            terms,
            tables,
            points,
            alphas: alphas.to_vec(),
        };
        directory.validate_buffers()?;
        Ok(directory)
    }

    /// Validates every directory offset, index, and term extent before host or
    /// device C++ kernels dereference any table or point buffer.
    pub fn validate_buffers(&self) -> Result<(), BridgeError> {
        let gather_count = self.alphas.len();
        if self.gather_starts.len() != gather_count + 1
            || self.gather_sources.len() != gather_count
            || self.gather_starts.first().copied() != Some(0)
        {
            return Err(BridgeError::InvalidBuffer(
                "gather_starts/gather_sources length mismatch",
            ));
        }
        for pair in self.gather_starts.windows(2) {
            if pair[0] > pair[1] {
                return Err(BridgeError::InvalidBuffer("gather_starts not monotonic"));
            }
        }
        let Some(&last_start) = self.gather_starts.last() else {
            return Err(BridgeError::InvalidBuffer("missing gather_starts sentinel"));
        };
        if usize::try_from(last_start).is_err_and(|_| true)
            || (last_start as usize) > self.terms.len()
        {
            return Err(BridgeError::InvalidBuffer(
                "gather_starts exceeds terms length",
            ));
        }
        for &src in &self.gather_sources {
            if (src as usize) >= self.sources.len() {
                return Err(BridgeError::InvalidBuffer(
                    "gather_sources index out of bounds",
                ));
            }
        }
        for term in &self.terms {
            if (term.packed_geometry & GEOM_ACTIVE_BIT) == 0 {
                continue;
            }
            let low_log = (term.packed_geometry & 0xffff) as u32;
            let point_len = ((term.packed_geometry >> 16) & 0xffff) as u32;
            let is_word = (term.packed_geometry & GEOM_WORD_BIT) != 0;
            if low_log.saturating_add(point_len) >= 64 || low_log >= usize::BITS {
                return Err(BridgeError::InvalidBuffer("term bit geometry overflow"));
            }
            let width = if is_word { 64_usize } else { 1_usize };
            let rows = 1_usize
                .checked_shl(low_log)
                .ok_or(BridgeError::InvalidBuffer("term low_log shift overflow"))?;
            let span = rows
                .checked_mul(width)
                .ok_or(BridgeError::InvalidBuffer("term table span overflow"))?;
            let table_offset = usize::try_from(term.table_offset)
                .map_err(|_| BridgeError::InvalidBuffer("term table_offset overflow"))?;
            let row_offset = usize::try_from(term.row_offset)
                .map_err(|_| BridgeError::InvalidBuffer("term row_offset overflow"))?;
            let table_end = table_offset
                .checked_add(row_offset)
                .and_then(|o| o.checked_add(span))
                .ok_or(BridgeError::InvalidBuffer("term table end overflow"))?;
            if table_end > self.tables.len() {
                return Err(BridgeError::InvalidBuffer("term table slice out of bounds"));
            }
            let point_offset = usize::try_from(term.point_offset)
                .map_err(|_| BridgeError::InvalidBuffer("term point_offset overflow"))?;
            let point_end = point_offset
                .checked_add(point_len as usize)
                .ok_or(BridgeError::InvalidBuffer("term point end overflow"))?;
            if point_end > self.points.len() {
                return Err(BridgeError::InvalidBuffer("term point slice out of bounds"));
            }
        }
        let _ = self.lease_bytes()?;
        Ok(())
    }

    /// Validates all device table lengths and context ownership and launches
    /// `bjg_router_cycles_bridge_project` on `ctx`'s compute stream.
    pub fn launch_project_device(
        &self,
        ctx: &ProofContext,
        dev: &BridgeProjectTables<'_>,
        live_records: usize,
        cycles: usize,
    ) -> Result<(), BridgeError> {
        self.validate_buffers()?;
        if cycles == 0 {
            return Err(BridgeError::InvalidBuffer("cycles must be nonzero"));
        }
        let gather_count = self.alphas.len();
        let source_count = self.sources.len();
        let unscaled_len = gather_count
            .checked_mul(cycles)
            .ok_or(BridgeError::Overflow)?;
        let combined_len = source_count
            .checked_mul(cycles)
            .ok_or(BridgeError::Overflow)?;
        if dev.gather_starts.len() < self.gather_starts.len()
            || dev.gather_sources.len() < self.gather_sources.len()
            || dev.terms.len() < self.terms.len()
            || dev.tables.len() < self.tables.len()
            || dev.points.len() < self.points.len()
            || dev.eq_bit.len() < 64
            || dev.alphas.len() < gather_count
            || dev.record_cycles.len() < live_records
            || dev.unscaled_out.len() < unscaled_len
            || dev.combined_out.len() < combined_len
            || dev.unscaled_out.is_read_only()
            || dev.combined_out.is_read_only()
        {
            return Err(BridgeError::InvalidBuffer(
                "device projection buffer too small or read-only",
            ));
        }
        if !ctx.same_context(&dev.gather_starts.ctx)
            || !ctx.same_context(&dev.gather_sources.ctx)
            || !ctx.same_context(&dev.terms.ctx)
            || !ctx.same_context(&dev.tables.ctx)
            || !ctx.same_context(&dev.points.ctx)
            || !ctx.same_context(&dev.eq_bit.ctx)
            || !ctx.same_context(&dev.alphas.ctx)
            || !ctx.same_context(&dev.record_cycles.ctx)
            || !ctx.same_context(&dev.unscaled_out.ctx)
            || !ctx.same_context(&dev.combined_out.ctx)
        {
            return Err(BridgeError::InvalidBuffer(
                "device projection table belongs to another ProofContext",
            ));
        }
        // Reject aliased outputs (or output aliasing any input) so XOR accumulation
        // can never cancel identical contributions or corrupt inputs.
        if dev.unscaled_out.lease.same_claim(&dev.combined_out.lease)
            || [
                &dev.gather_starts.lease,
                &dev.gather_sources.lease,
                &dev.terms.lease,
                &dev.tables.lease,
                &dev.points.lease,
                &dev.eq_bit.lease,
                &dev.alphas.lease,
                &dev.record_cycles.lease,
            ]
            .into_iter()
            .any(|input| {
                input.same_claim(&dev.unscaled_out.lease)
                    || input.same_claim(&dev.combined_out.lease)
            })
        {
            return Err(BridgeError::InvalidBuffer(
                "device projection outputs must not alias each other or inputs",
            ));
        }
        #[cfg(feature = "cuda")]
        {
            let gather_count_u32 =
                u32::try_from(gather_count).map_err(|_| BridgeError::Overflow)?;
            let source_count_u32 =
                u32::try_from(source_count).map_err(|_| BridgeError::Overflow)?;
            let ordered = [
                dev.gather_starts.ordered_fields(),
                dev.gather_sources.ordered_fields(),
                dev.terms.ordered_fields(),
                dev.record_cycles.ordered_fields(),
            ];
            let tables = ordered.iter().chain([
                dev.tables,
                dev.points,
                dev.eq_bit,
                dev.alphas,
                dev.unscaled_out,
                dev.combined_out,
            ]);
            ctx.launch("bjg_router_cycles_bridge_project", tables, |stream| {
                // SAFETY: `validate_buffers` and length/context checks above guarantee every
                // device pointer covers the exact counts passed to the CUDA launcher.
                unsafe {
                    device_ffi::bjg_router_cycles_bridge_project(
                        gather_count_u32,
                        source_count_u32,
                        dev.gather_starts.device().cast(),
                        dev.gather_sources.device().cast(),
                        dev.terms.device().cast(),
                        dev.terms.len() as u64,
                        dev.tables.device().cast(),
                        dev.tables.len() as u64,
                        dev.points.device().cast(),
                        dev.points.len() as u64,
                        dev.eq_bit.device().cast(),
                        dev.alphas.device().cast(),
                        dev.record_cycles.device().cast(),
                        live_records as u64,
                        cycles as u64,
                        dev.unscaled_out.device_mut().cast(),
                        dev.combined_out.device_mut().cast(),
                        stream,
                    )
                }
            })
            .map_err(|error| BridgeError::Device(error.to_string()))?;
            Ok(())
        }
        #[cfg(not(feature = "cuda"))]
        {
            Err(BridgeError::DeviceUnavailable)
        }
    }

    /// Computes the 256-byte aligned byte footprint inside `[344 MiB, 408 MiB)`
    /// and rejects any overflow past [`REGISTRATION_LEASE_BYTES`].
    pub fn lease_bytes(&self) -> Result<usize, BridgeError> {
        let terms_bytes = self
            .terms
            .len()
            .checked_mul(size_of::<MappedTerm>())
            .ok_or(BridgeError::Overflow)?;
        let starts_bytes = self
            .gather_starts
            .len()
            .checked_mul(size_of::<u64>())
            .ok_or(BridgeError::Overflow)?;
        let sources_bytes = self
            .gather_sources
            .len()
            .checked_mul(size_of::<u32>())
            .ok_or(BridgeError::Overflow)?;
        let alphas_bytes = self
            .alphas
            .len()
            .checked_mul(size_of::<F128>())
            .ok_or(BridgeError::Overflow)?;
        let tables_bytes = self
            .tables
            .len()
            .checked_mul(size_of::<F128>())
            .ok_or(BridgeError::Overflow)?;
        let points_bytes = self
            .points
            .len()
            .checked_mul(size_of::<F128>())
            .ok_or(BridgeError::Overflow)?;
        let total = align_up(terms_bytes, LEASE_ALIGN)?
            .checked_add(align_up(starts_bytes, LEASE_ALIGN)?)
            .and_then(|n| n.checked_add(align_up(sources_bytes, LEASE_ALIGN).ok()?))
            .and_then(|n| n.checked_add(align_up(alphas_bytes, LEASE_ALIGN).ok()?))
            .and_then(|n| n.checked_add(align_up(tables_bytes, LEASE_ALIGN).ok()?))
            .and_then(|n| n.checked_add(align_up(points_bytes, LEASE_ALIGN).ok()?))
            .ok_or(BridgeError::Overflow)?;
        if total > REGISTRATION_LEASE_BYTES {
            return Err(BridgeError::LeaseOverflow { bytes: total });
        }
        Ok(total)
    }

    /// Validates a placement range inside `[REGISTRATION_LEASE_START, REGISTRATION_LEASE_END)`.
    pub fn check_lease_placement(&self, start: usize) -> Result<Range<usize>, BridgeError> {
        if !start.is_multiple_of(LEASE_ALIGN) {
            return Err(BridgeError::Unaligned { offset: start });
        }
        let bytes = self.lease_bytes()?;
        let end = start.checked_add(bytes).ok_or(BridgeError::Overflow)?;
        if start < REGISTRATION_LEASE_START || end > REGISTRATION_LEASE_END {
            return Err(BridgeError::LeaseOverflow { bytes });
        }
        Ok(start..end)
    }
}

/// Owner-set prefix pricing helpers.
pub struct PrefixOwnerPlan;

impl PrefixOwnerPlan {
    /// Nonshared rectangle layout rows per original word: `min(n, 2^u)` where
    /// `u = min(height_log, max(0, row_exp - width_log))`.
    pub fn nonshared_rectangle_rows(
        live_records: usize,
        row_exp: usize,
        width_log: usize,
        height_log: usize,
    ) -> usize {
        let u = height_log.min(row_exp.saturating_sub(width_log));
        if u >= usize::BITS as usize {
            live_records
        } else {
            live_records.min(1_usize << u)
        }
    }

    /// Shared dyadic layout rows per original word: `b * [n >= b] + (n mod b)`
    /// where `b = 2^max(0, row_exp - shared_width)`.
    pub fn shared_dyadic_rows(live_records: usize, row_exp: usize, shared_width: usize) -> usize {
        let shift = row_exp.saturating_sub(shared_width);
        if shift >= usize::BITS as usize {
            return live_records;
        }
        let b = 1_usize << shift;
        let full = if live_records >= b { b } else { 0 };
        full + (live_records % b)
    }

    /// Simultaneous partial vectors required for `weighted_visits` across `pairs`
    /// slots, bounded by `floor(Vw / 2048) + pairs`.
    pub fn partial_vectors(weighted_visits: usize, pairs: usize) -> usize {
        (weighted_visits / PARTIAL_CONTRIBUTION_BATCH).saturating_add(pairs)
    }

    /// Verifies that `(pairs, partials)` stays within the catalogue bounds.
    pub fn check_capacity(pairs: usize, weighted_visits: usize) -> Result<usize, BridgeError> {
        let partials = Self::partial_vectors(weighted_visits, pairs);
        if pairs > PREFIX_CATALOGUE_PAIRS_BOUND || partials > PREFIX_PARTIAL_VECTORS_BOUND {
            return Err(BridgeError::PrefixCapacity { pairs, partials });
        }
        Ok(partials)
    }
}

/// L2 sparse-to-dense round transition policy.
pub struct SparseSwitchPolicy;

impl SparseSwitchPolicy {
    /// Returns true once a column may switch from sparse frontier representation
    /// to dense banks: never before round 5, only at `>= 50%` occupancy, and
    /// only when remaining sparse bytes strictly exceed dense bank bytes.
    pub const fn should_switch(
        round: usize,
        occupied: usize,
        dense_pairs: usize,
        remaining_sparse_bytes: usize,
        dense_bytes: usize,
    ) -> bool {
        round >= 5
            && occupied.saturating_mul(2) >= dense_pairs
            && remaining_sparse_bytes > dense_bytes
    }
}

/// L2 compact weighted code packer and role permutation validator.
pub struct WeightedPacking;

impl WeightedPacking {
    /// Packs 8 role codes + exit flag into a 32-bit word with bit 31 clear.
    pub fn pack(codes: [u8; FACTORS], exit: bool) -> Result<u32, BridgeError> {
        let mut word = 0_u32;
        for (role, &code) in codes.iter().enumerate() {
            if code >= ROLE_COUNTS[role] {
                return Err(BridgeError::RoleCode { role, code });
            }
            word |= u32::from(code) << ROLE_OFFSETS[role];
        }
        if exit {
            word |= 1_u32 << EXIT_BIT;
        }
        Ok(word)
    }

    /// Unpacks a 32-bit weighted code word, rejecting bit 31 set or out-of-range codes.
    pub fn unpack(word: u32) -> Result<([u8; FACTORS], bool), BridgeError> {
        if (word & (1_u32 << RESERVED_BIT)) != 0 {
            return Err(BridgeError::ReservedBitSet);
        }
        let mut codes = [0_u8; FACTORS];
        for role in 0..FACTORS {
            let mask = (1_u32 << ROLE_WIDTHS[role]) - 1;
            let code = ((word >> ROLE_OFFSETS[role]) & mask) as u8;
            if code >= ROLE_COUNTS[role] {
                return Err(BridgeError::RoleCode { role, code });
            }
            codes[role] = code;
        }
        let exit = ((word >> EXIT_BIT) & 1) != 0;
        Ok((codes, exit))
    }

    /// Validates that `columns` is a bijection on `0..FACTORS` and returns its inverse.
    pub fn invert_roles(columns: [usize; FACTORS]) -> Result<[usize; FACTORS], BridgeError> {
        let mut inverse = [usize::MAX; FACTORS];
        for (role, &column) in columns.iter().enumerate() {
            let slot = inverse
                .get_mut(column)
                .ok_or(BridgeError::RolePermutation)?;
            if *slot != usize::MAX {
                return Err(BridgeError::RolePermutation);
            }
            *slot = role;
        }
        Ok(inverse)
    }
}

/// Hosted member class for checking exact canonical handoff order in `router.cycles`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum HostedMemberKind {
    /// Port links (Keccak flag families then Xbigint classes).
    PortLink = 0,
    /// M/X registered gathers.
    BridgeGather = 1,
    /// Zicclsm straddle links (load then store).
    StraddleLink = 2,
}

/// Verifier-owned handoff validator across `router.slots` and `router.cycles`.
pub struct RouterBridgeHandoff;

impl RouterBridgeHandoff {
    /// Enforces canonical hosted member order: `PortLink -> BridgeGather -> StraddleLink`.
    pub fn check_member_order(kinds: &[HostedMemberKind]) -> Result<(), BridgeError> {
        for pair in kinds.windows(2) {
            if pair[0] > pair[1] {
                return Err(BridgeError::HandoffOrder(
                    "hosted members must follow Ports -> M/X Gathers -> Straddles",
                ));
            }
        }
        Ok(())
    }
}

/// Interface-first seam for device-resident prefix providers (K2 / X3 / I3).
pub trait ResidentPrefixProvider {
    /// Number of gather pairs this provider contributes to `router.slots`.
    fn pair_count(&self) -> usize;
    /// Disjoint exit share ranges into the provider's pair table.
    fn exit_share_ranges(&self) -> &[Range<usize>];
    /// Total simultaneous partial vectors priced for this provider.
    fn priced_partials(&self) -> usize;
}

/// Interface-first seam for device-resident cycle bridge members (K2 / X3 / I3).
pub trait ResidentCycleBridge {
    /// Canonical hosted member kind for handoff order validation.
    fn member_kind(&self) -> HostedMemberKind;
    /// Wire fields published into the `router.cycles` transcript receipt.
    fn wire_fields(&self) -> usize;
    /// Number of quadratic source/weight columns folded by this bridge.
    fn columns(&self) -> usize;
}

/// Validated resident prefix member implementing [`ResidentPrefixProvider`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResidentPrefixMember {
    pairs: usize,
    exit_shares: Vec<Range<usize>>,
    priced_partials: usize,
}

impl ResidentPrefixMember {
    /// Checks share bounds and catalogue capacity before admitting a prefix member.
    pub fn new(
        pairs: usize,
        exit_shares: Vec<Range<usize>>,
        weighted_visits: usize,
    ) -> Result<Self, BridgeError> {
        for range in &exit_shares {
            if range.start > range.end || range.end > pairs {
                return Err(BridgeError::InvalidBuffer(
                    "resident prefix exit share out of range",
                ));
            }
        }
        let priced_partials = PrefixOwnerPlan::check_capacity(pairs, weighted_visits)?;
        Ok(Self {
            pairs,
            exit_shares,
            priced_partials,
        })
    }
}

impl ResidentPrefixProvider for ResidentPrefixMember {
    fn pair_count(&self) -> usize {
        self.pairs
    }

    fn exit_share_ranges(&self) -> &[Range<usize>] {
        &self.exit_shares
    }

    fn priced_partials(&self) -> usize {
        self.priced_partials
    }
}

/// Concrete resident cycle-bridge descriptor implementing [`ResidentCycleBridge`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResidentLinkBridge {
    kind: HostedMemberKind,
    wire_fields: usize,
    columns: usize,
}

impl ResidentLinkBridge {
    pub fn new(kind: HostedMemberKind, capacity: HostedCyclesCapacity) -> Self {
        Self {
            kind,
            wire_fields: capacity.wire_fields,
            columns: capacity.columns,
        }
    }
}

impl ResidentCycleBridge for ResidentLinkBridge {
    fn member_kind(&self) -> HostedMemberKind {
        self.kind
    }

    fn wire_fields(&self) -> usize {
        self.wire_fields
    }

    fn columns(&self) -> usize {
        self.columns
    }
}

mod layout;
pub use layout::{
    BridgeProjectionCapacity, BridgeProjectionLayout, CompactBridgeLayout, CompactR1Tables,
    CompactR2Tables, ProjectedCycleWeights,
};

#[cfg(feature = "cuda")]
pub mod device_ffi {
    //! CUDA device launcher bindings for `cuda/device/router_cycles/bridge.cuh`.

    use super::{CompactR0Tile, CompactR1Pair, MappedTerm, F128};
    use crate::device::ffi::{Handle, Status};

    extern "C" {
        pub fn bjg_router_cycles_bridge_project(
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
            stream: Handle,
        ) -> Status;
        pub fn bjg_router_cycles_bridge_compact_r1(
            tiles: *const CompactR0Tile,
            rs2: *const u64,
            branch: *const F128,
            byte_tables: *const F128,
            factor_tables: *const F128,
            factor_len: u64,
            factor_offsets: *const u32,
            exit_scale: *const F128,
            r0: *const F128,
            pairs: u64,
            full_r1_out: *mut F128,
            compact_r1_out: *mut CompactR1Pair,
            stream: Handle,
        ) -> Status;
        pub fn bjg_router_cycles_bridge_compact_r2(
            compact_r1: *const CompactR1Pair,
            factor_tables: *const F128,
            factor_len: u64,
            factor_offsets: *const u32,
            exit_scale: *const F128,
            r0: *const F128,
            r1: *const F128,
            r2_pairs: u64,
            full_r2_out: *mut F128,
            stream: Handle,
        ) -> Status;
    }
}

#[cfg(feature = "test-utils")]
pub mod host;

#[cfg(test)]
#[expect(clippy::expect_used, clippy::unwrap_used, reason = "fixed test values")]
mod tests;
