//! Compact M histogram/scatter with u32 bytecode index input, checked class+rd
//! table, verifier-ordered nonshared layout, device-side prebound count validation,
//! shared proof failure-latch propagation, and conditional 5-word Raw M mirror
//! written into the separate overflow alias.

#[cfg(feature = "cuda")]
use std::ffi::c_void;
use std::mem::size_of;

use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::{Bytecode, BytecodeRow};
use binary_jolt_verifier::bitz::piop::IntegerLayout;
use jolt_field::F128;

use super::{check_disjoint_device_ranges, Geometry, Launch, ReplayError};
use crate::bitz::compact::PayloadLayout;
#[cfg(feature = "cuda")]
use crate::device::ffi::{binary_jolt_device_trace_expand, SUCCESS};
use crate::device::{DeviceTable, ProofContext};

pub(crate) const M_CLASSES: usize = MOpcode::ALL.len();
pub(crate) const M_TILE: usize = 256;
pub(crate) const M_STATUS_WORDS: usize = 1 + M_CLASSES;
pub(crate) const M_FAILURE_BIT: u32 = 1 << 11;
pub(crate) const RAW_M_WORDS: usize = 5;
pub(crate) const RAW_M_BYTES: usize = RAW_M_WORDS * size_of::<u64>();
/// Common replay mode flag rejecting any nonzero-`rd` M instruction directly
/// inside the common replay receipt without launching separate M grids.
pub(crate) const EMPTY_M_REPLAY_MODE: u64 = 1 << 18;

const RECORDS_MODE: u64 = 1 << 62;
const MODE_PREBOUND: u64 = 1 << 2;
const MODE_RAW_MIRROR: u64 = 1 << 3;
const U32_INDEX_MODE: u64 = 2;

/// Controls whether the 40-byte Raw M mirror is emitted during scatter.
/// When both readers are absent, zero Raw stores, clears, or loads occur.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct RawReaderMask {
    pub split: bool,
    pub sparse: bool,
}

impl RawReaderMask {
    pub const fn emits_raw(self) -> bool {
        self.split || self.sparse
    }

    pub const fn raw_bytes(self, total_records: u64) -> Option<u64> {
        if !self.emits_raw() {
            return Some(0);
        }
        total_records.checked_mul(RAW_M_BYTES as u64)
    }
}

/// Per-bytecode-row compact M class lookup: `0` for non-M or `rd == x0`,
/// `1..=13` for M with `rd != x0` in [`MOpcode::ALL`] order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MClassTable {
    classes: Vec<u8>,
}

impl MClassTable {
    pub fn from_bytecode(bytecode: &Bytecode) -> Result<Self, ReplayError> {
        Self::from_rows(bytecode.rows())
    }

    pub fn from_rows(rows: &[BytecodeRow]) -> Result<Self, ReplayError> {
        if rows.is_empty() {
            return Err(ReplayError::Program);
        }
        let mut classes = Vec::with_capacity(rows.len());
        for row in rows {
            let code = if row.rd == 0 {
                0
            } else {
                match row.mode.and_then(MOpcode::from_mode) {
                    Some(op) => (op as u8) + 1,
                    None => 0,
                }
            };
            classes.push(code);
        }
        Ok(Self { classes })
    }

    pub fn from_raw(classes: Vec<u8>) -> Result<Self, ReplayError> {
        if classes.is_empty() || classes.iter().any(|&c| usize::from(c) > M_CLASSES) {
            return Err(ReplayError::Program);
        }
        Ok(Self { classes })
    }

    pub fn as_slice(&self) -> &[u8] {
        &self.classes
    }
}

/// Checked compact M scatter plan sharing [`PayloadLayout`] and
/// [`IntegerLayout::ordered_m_blocks`] with verifier/BitZ ingress. Each live
/// class appears once in catalog order. Raw M is bound to a separate
/// overflow alias (`raw_bytes`), never appended to `slab_bytes`. All derived
/// fields are private so validated sizes cannot be tampered with after planning.
#[derive(Clone, Debug)]
pub struct MScatterPlan {
    trace_rows: usize,
    active_rows: usize,
    counts: [u32; M_CLASSES],
    total_records: u32,
    raw_readers: RawReaderMask,
    logical_offsets: [u64; M_CLASSES],
    pointer_offsets: [u64; M_CLASSES],
    first_ordinals: [u32; M_CLASSES],
    catalog_slots: [u8; M_CLASSES],
    refs_offset: u64,
    advice_offset: u64,
    raw_bytes: u64,
    slab_bytes: usize,
    tile_words: usize,
}

impl MScatterPlan {
    pub fn new(
        trace_rows: usize,
        active_rows: usize,
        counts: [u64; M_CLASSES],
        raw_readers: RawReaderMask,
    ) -> Result<Self, ReplayError> {
        if !trace_rows.is_power_of_two() || active_rows > trace_rows || trace_rows > (1 << 26) {
            return Err(ReplayError::LaunchGeometry);
        }
        let ordered =
            IntegerLayout::ordered_m_blocks(&counts).map_err(|_| ReplayError::LaunchGeometry)?;
        let mut narrow = [0u32; M_CLASSES];
        let mut first_ordinals = [0u32; M_CLASSES];
        let mut catalog_slots = [0u8; M_CLASSES];
        let mut total = 0u32;
        for (slot, &(opcode, count)) in ordered.iter().enumerate() {
            let idx = opcode as usize;
            let count = u32::try_from(count).map_err(|_| ReplayError::LaunchGeometry)?;
            first_ordinals[idx] = total;
            total = total
                .checked_add(count)
                .ok_or(ReplayError::LaunchGeometry)?;
            narrow[idx] = count;
            catalog_slots[idx] = slot as u8;
        }
        // Assign remaining empty opcodes distinct valid slots in 0..13 so status writes never collide.
        let mut next_slot = ordered.len() as u8;
        for (idx, &count) in narrow.iter().enumerate() {
            if count == 0 {
                catalog_slots[idx] = next_slot;
                next_slot += 1;
            }
        }
        if usize::try_from(total).is_err() || (total as usize) > active_rows {
            return Err(ReplayError::LaunchGeometry);
        }
        let payload = PayloadLayout::from_counts(ordered.into_iter())
            .map_err(|_| ReplayError::LaunchGeometry)?;
        let mut logical_offsets = [0u64; M_CLASSES];
        let mut pointer_offsets = [0u64; M_CLASSES];
        for class in &payload.classes {
            let idx = class.opcode as usize;
            logical_offsets[idx] = class.logical.start as u64;
            pointer_offsets[idx] = class.pointers.start as u64;
        }
        let refs_offset = payload.bytes;
        let refs_end = trace_rows
            .checked_mul(size_of::<u32>())
            .and_then(|bytes| refs_offset.checked_add(bytes))
            .ok_or(ReplayError::LaunchGeometry)?;
        let advice_offset = refs_end.next_multiple_of(size_of::<u64>());
        let slab_bytes = (total as usize)
            .checked_mul(size_of::<u64>())
            .and_then(|bytes| advice_offset.checked_add(bytes))
            .ok_or(ReplayError::LaunchGeometry)?;
        let raw_bytes = raw_readers
            .raw_bytes(u64::from(total))
            .ok_or(ReplayError::LaunchGeometry)?;
        let tile_words =
            Self::required_tile_words(active_rows).ok_or(ReplayError::LaunchGeometry)?;
        Ok(Self {
            trace_rows,
            active_rows,
            counts: narrow,
            total_records: total,
            raw_readers,
            logical_offsets,
            pointer_offsets,
            first_ordinals,
            catalog_slots,
            refs_offset: refs_offset as u64,
            advice_offset: advice_offset as u64,
            raw_bytes,
            slab_bytes,
            tile_words,
        })
    }

    /// Required scratch `u64` words (`13` per 256-row tile per `records.cuh`).
    pub const fn required_tile_words(active_rows: usize) -> Option<usize> {
        let tiles = if active_rows == 0 {
            1
        } else {
            active_rows.div_ceil(M_TILE)
        };
        tiles.checked_mul(M_CLASSES)
    }

    pub const fn trace_rows(&self) -> usize {
        self.trace_rows
    }

    pub const fn active_rows(&self) -> usize {
        self.active_rows
    }

    pub const fn counts(&self) -> &[u32; M_CLASSES] {
        &self.counts
    }

    pub const fn raw_readers(&self) -> RawReaderMask {
        self.raw_readers
    }

    pub const fn first_ordinals(&self) -> &[u32; M_CLASSES] {
        &self.first_ordinals
    }

    pub const fn refs_offset(&self) -> u64 {
        self.refs_offset
    }

    pub const fn advice_offset(&self) -> u64 {
        self.advice_offset
    }

    pub const fn raw_bytes(&self) -> u64 {
        self.raw_bytes
    }

    pub const fn slab_bytes(&self) -> usize {
        self.slab_bytes
    }

    pub const fn tile_words(&self) -> usize {
        self.tile_words
    }

    /// Aligns the appended advice tail to the placed BitZ slab offset (`placed_advice`).
    pub fn with_advice_offset(mut self, advice_offset: usize) -> Result<Self, ReplayError> {
        let min_offset =
            usize::try_from(self.advice_offset).map_err(|_| ReplayError::LaunchGeometry)?;
        if advice_offset < min_offset || !advice_offset.is_multiple_of(size_of::<u64>()) {
            return Err(ReplayError::LaunchGeometry);
        }
        let slab_bytes = (self.total_records as usize)
            .checked_mul(size_of::<u64>())
            .and_then(|bytes| advice_offset.checked_add(bytes))
            .ok_or(ReplayError::LaunchGeometry)?;
        self.advice_offset = advice_offset as u64;
        self.slab_bytes = slab_bytes;
        Ok(self)
    }

    /// Packs compact M records strictly on device from resident `ExpandedTrace`
    /// columns into `slab` (`DeviceTable<F128>`) with zero host witness upload.
    /// Enforces disjoint device ranges across all inputs and outputs and checks
    /// both `status[0]` and the shared `fault` latch before returning.
    #[expect(
        clippy::too_many_arguments,
        reason = "resident device input/scratch/output tables for the 3-phase M scatter"
    )]
    pub fn launch_on_device(
        &self,
        ctx: &ProofContext,
        class_table: &DeviceTable<u8>,
        indices: &DeviceTable<u32>,
        rs1: &DeviceTable<u64>,
        rs2: &DeviceTable<u64>,
        rd_pre: &DeviceTable<u64>,
        inc: &DeviceTable<u64>,
        slab: &DeviceTable<F128>,
        tiles: &DeviceTable<u64>,
        status: &DeviceTable<u64>,
        fault: &DeviceTable<F128>,
    ) -> Result<(), ReplayError> {
        if self.total_records == 0 {
            return Ok(());
        }
        let min_tiles =
            Self::required_tile_words(self.active_rows).ok_or(ReplayError::LaunchGeometry)?;
        if class_table.is_empty()
            || indices.len() < self.trace_rows
            || rs1.len() < self.trace_rows
            || rs2.len() < self.trace_rows
            || rd_pre.len() < self.trace_rows
            || inc.len() < self.trace_rows
            || slab.len().saturating_mul(size_of::<F128>()) < self.slab_bytes
            || tiles.len() < min_tiles
            || status.len() < M_STATUS_WORDS
            || fault.is_empty()
        {
            return Err(ReplayError::LaunchGeometry);
        }
        check_disjoint_device_ranges(
            ctx,
            &[
                (
                    class_table.device().addr() as u64,
                    class_table.len(),
                    &class_table.ctx,
                ),
                (
                    indices.device().addr() as u64,
                    indices.len().saturating_mul(size_of::<u32>()),
                    &indices.ctx,
                ),
                (
                    rs1.device().addr() as u64,
                    rs1.len().saturating_mul(size_of::<u64>()),
                    &rs1.ctx,
                ),
                (
                    rs2.device().addr() as u64,
                    rs2.len().saturating_mul(size_of::<u64>()),
                    &rs2.ctx,
                ),
                (
                    rd_pre.device().addr() as u64,
                    rd_pre.len().saturating_mul(size_of::<u64>()),
                    &rd_pre.ctx,
                ),
                (
                    inc.device().addr() as u64,
                    inc.len().saturating_mul(size_of::<u64>()),
                    &inc.ctx,
                ),
            ],
            &[
                (
                    slab.device_mut().addr() as u64,
                    slab.len().saturating_mul(size_of::<F128>()),
                    slab.is_read_only(),
                    &slab.ctx,
                ),
                (
                    tiles.device_mut().addr() as u64,
                    tiles.len().saturating_mul(size_of::<u64>()),
                    tiles.is_read_only(),
                    &tiles.ctx,
                ),
                (
                    status.device_mut().addr() as u64,
                    status.len().saturating_mul(size_of::<u64>()),
                    status.is_read_only(),
                    &status.ctx,
                ),
                (
                    fault.device_mut().addr() as u64,
                    fault.len().saturating_mul(size_of::<F128>()),
                    fault.is_read_only(),
                    &fault.ctx,
                ),
            ],
        )?;
        ctx.zero_table(slab)
            .map_err(|_| ReplayError::LaunchGeometry)?;
        ctx.zero_table(status)
            .map_err(|_| ReplayError::LaunchGeometry)?;
        let mut phases = Vec::with_capacity(3);
        for phase in 0..3u64 {
            phases.push(self.build_launch(
                phase,
                class_table.device().addr() as u64,
                class_table.len(),
                indices.device().addr() as u64,
                rs1.device().addr() as u64,
                rs2.device().addr() as u64,
                rd_pre.device().addr() as u64,
                inc.device().addr() as u64,
                slab.device_mut().addr() as u64,
                0,
                tiles.device_mut().addr() as u64,
                tiles.len(),
                status.device_mut().addr() as u64,
                fault.device_mut().addr() as u64,
            )?);
        }
        #[cfg(feature = "cuda")]
        {
            let tables = [
                class_table.ordered_fields(),
                indices.ordered_fields(),
                rs1.ordered_fields(),
                rs2.ordered_fields(),
                rd_pre.ordered_fields(),
                inc.ordered_fields(),
                slab.ordered_fields(),
                tiles.ordered_fields(),
                status.ordered_fields(),
                fault.ordered_fields(),
            ];
            let ordinal = ctx.device().ordinal as u32;
            ctx.launch("cuda.m.records", tables.iter(), |stream| {
                for launch in &phases {
                    // SAFETY: all tables belong to `ctx`, are verified disjoint, and are ordered on `stream`.
                    let code = unsafe {
                        binary_jolt_device_trace_expand(
                            ordinal,
                            stream.addr() as u64,
                            (&raw const *launch).cast::<c_void>(),
                            0,
                        )
                    };
                    if code != SUCCESS {
                        return code;
                    }
                }
                SUCCESS
            })
            .map_err(|_| ReplayError::LaunchGeometry)?;
            let status_host = status.to_host().map_err(|_| ReplayError::LaunchGeometry)?;
            let fault_host = fault.to_host().map_err(|_| ReplayError::LaunchGeometry)?;
            let fault_bits = fault_host[0].to_raw() as u32;
            if status_host[0] != 0 || fault_bits != 0 {
                return Err(ReplayError::KernelFlags {
                    flags: (status_host[0] as u32) | fault_bits,
                });
            }
            Ok(())
        }
        #[cfg(all(not(feature = "cuda"), feature = "test-utils"))]
        {
            let _ = ctx;
            unsafe extern "C" {
                fn binary_jolt_device_trace_host_expand(args: *const Launch, padding: u32);
            }
            for launch in &phases {
                // SAFETY: emulated arena tables back every verified-disjoint pointer in `launch`.
                unsafe { binary_jolt_device_trace_host_expand(&raw const *launch, 0) };
            }
            let status_host = status.to_host().map_err(|_| ReplayError::LaunchGeometry)?;
            let fault_host = fault.to_host().map_err(|_| ReplayError::LaunchGeometry)?;
            let fault_bits = fault_host[0].to_raw() as u32;
            if status_host[0] != 0 || fault_bits != 0 {
                return Err(ReplayError::KernelFlags {
                    flags: (status_host[0] as u32) | fault_bits,
                });
            }
            Ok(())
        }
        #[cfg(all(not(feature = "cuda"), not(feature = "test-utils")))]
        {
            let _ = (ctx, phases);
            Err(ReplayError::LaunchGeometry)
        }
    }

    /// Empty-M cuts launch zero M grids; common replay enforces emptiness via
    /// [`EMPTY_M_REPLAY_MODE`].
    pub const fn grid_count(&self) -> usize {
        if self.total_records == 0 {
            0
        } else {
            3
        }
    }

    /// Replay mode bits to OR into the common replay launch (`EMPTY_M_REPLAY_MODE`
    /// when this cut declares zero M records).
    pub const fn replay_mode_bits(&self) -> u64 {
        if self.total_records == 0 {
            EMPTY_M_REPLAY_MODE
        } else {
            0
        }
    }

    /// Builds the checked `DeviceTraceLaunch` for phase `0` (census), `1` (prefix +
    /// prebound validation), or `2` (compact scatter + separate Raw M overflow alias).
    /// Any device error propagates into both `status_addr[0]` and the shared proof
    /// `failure_latch_addr` (`M_FAILURE_BIT`).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the flat DeviceTraceLaunch pointer table"
    )]
    pub fn build_launch(
        &self,
        phase: u64,
        class_table_addr: u64,
        class_table_len: usize,
        indices_u32_addr: u64,
        rs1_addr: u64,
        rs2_addr: u64,
        rd_pre_addr: u64,
        inc_addr: u64,
        slab_addr: u64,
        raw_alias_addr: u64,
        tiles_addr: u64,
        tiles_words: usize,
        status_addr: u64,
        failure_latch_addr: u64,
    ) -> Result<Launch, ReplayError> {
        let min_tiles =
            Self::required_tile_words(self.active_rows).ok_or(ReplayError::LaunchGeometry)?;
        if phase > 2
            || self.total_records == 0
            || class_table_len == 0
            || tiles_addr == 0
            || tiles_words < min_tiles
            || status_addr == 0
        {
            return Err(ReplayError::LaunchGeometry);
        }
        if (self.raw_bytes != 0) != (raw_alias_addr != 0) {
            return Err(ReplayError::LaunchGeometry);
        }
        let mut chunks = [0u64; 44];
        let mut catalog_map = 0u64;
        for kind in 0..M_CLASSES {
            chunks[kind] = self.logical_offsets[kind];
            chunks[13 + kind] = self.pointer_offsets[kind];
            chunks[26 + kind] =
                (u64::from(self.first_ordinals[kind]) << 32) | u64::from(self.counts[kind]);
            catalog_map |= u64::from(self.catalog_slots[kind]) << (4 * kind);
        }
        let mut mode = RECORDS_MODE | MODE_PREBOUND | phase;
        if self.raw_bytes != 0 {
            mode |= MODE_RAW_MIRROR;
        }
        let lanes = self.active_rows.div_ceil(M_TILE).max(1) as u64;
        Ok(Launch {
            code: class_table_addr,
            payload: rs1_addr,
            replay: rs2_addr,
            digits: indices_u32_addr,
            bits: slab_addr,
            status: status_addr,
            first: tiles_addr,
            rows: self.active_rows as u64,
            c: 0,
            lanes,
            log_base: 0,
            logs: self.slab_bytes as u64,
            capacity: class_table_len as u64,
            g: Geometry {
                t: self.trace_rows as u64,
                entry: rd_pre_addr,
                lowest: inc_addr,
                kb: self.refs_offset,
                kr: self.advice_offset,
                keys: u64::from(self.total_records),
                branch: failure_latch_addr,
                jalr: u64::from(M_FAILURE_BIT),
                nb: catalog_map,
                nr: raw_alias_addr,
                np: self.raw_bytes,
                wrap_upper: U32_INDEX_MODE,
                mode,
                chunks,
            },
        })
    }

    /// Runs the host-model C++ census, prebound count check, and scatter from
    /// `cuda/device/replay/records.cuh` for byte-exact parity tests.
    #[cfg(feature = "test-utils")]
    pub fn run_host(
        &self,
        table: &MClassTable,
        indices: &[u32],
        rs1: &[u64],
        rs2: &[u64],
        rd_pre: &[u64],
        inc: &[u64],
    ) -> Result<MScatterOutput, ReplayError> {
        unsafe extern "C" {
            fn binary_jolt_device_trace_host_expand(args: *const Launch, padding: u32);
        }
        if indices.len() < self.active_rows
            || rs1.len() < self.active_rows
            || rs2.len() < self.active_rows
            || rd_pre.len() < self.active_rows
            || inc.len() < self.active_rows
        {
            return Err(ReplayError::LaunchGeometry);
        }
        let mut slab = vec![0u8; self.slab_bytes.max(1)];
        let mut raw =
            vec![0u8; usize::try_from(self.raw_bytes).map_err(|_| ReplayError::LaunchGeometry)?];
        let raw_addr = if raw.is_empty() {
            0
        } else {
            raw.as_mut_ptr() as u64
        };
        let mut tiles = vec![0u64; self.tile_words];
        let mut status = [0u64; M_STATUS_WORDS];
        let mut failure_latch = 0u32;
        for phase in 0..3u64 {
            let launch = self.build_launch(
                phase,
                table.as_slice().as_ptr() as u64,
                table.as_slice().len(),
                indices.as_ptr() as u64,
                rs1.as_ptr() as u64,
                rs2.as_ptr() as u64,
                rd_pre.as_ptr() as u64,
                inc.as_ptr() as u64,
                slab.as_mut_ptr() as u64,
                raw_addr,
                tiles.as_mut_ptr() as u64,
                tiles.len(),
                status.as_mut_ptr() as u64,
                (&raw mut failure_latch) as u64,
            )?;
            // SAFETY: all slices outlive the synchronous host-model call and match plan bounds.
            unsafe { binary_jolt_device_trace_host_expand(&raw const launch, 0) };
        }
        if status[0] != 0 || failure_latch != 0 {
            return Err(ReplayError::KernelFlags {
                flags: (status[0] as u32) | failure_latch,
            });
        }
        slab.truncate(self.slab_bytes);
        let mut counts = [0u64; M_CLASSES];
        for (kind, &slot) in self.catalog_slots.iter().enumerate() {
            counts[kind] = status[1 + usize::from(slot)];
        }
        Ok(MScatterOutput { slab, raw, counts })
    }
}

/// Compact M slab, optional separate Raw M overflow alias, and scanned counts.
#[cfg(feature = "test-utils")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MScatterOutput {
    pub slab: Vec<u8>,
    pub raw: Vec<u8>,
    pub counts: [u64; M_CLASSES],
}

#[cfg(feature = "test-utils")]
impl MScatterOutput {
    pub fn raw_words(&self) -> Option<Vec<[u64; RAW_M_WORDS]>> {
        if self.raw.is_empty() {
            return None;
        }
        let mut out = Vec::with_capacity(self.raw.len() / RAW_M_BYTES);
        for chunk in self.raw.as_chunks::<RAW_M_BYTES>().0 {
            let mut row = [0u64; RAW_M_WORDS];
            for (dst, word) in row.iter_mut().zip(chunk.as_chunks::<8>().0) {
                *dst = u64::from_le_bytes(*word);
            }
            out.push(row);
        }
        Some(out)
    }
}
