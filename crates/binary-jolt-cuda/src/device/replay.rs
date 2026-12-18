//! Geometry and checked buffers for checkpoint-chain device replay.

mod geometry;
pub use geometry::GeometryRefusal;
pub mod batch;
pub mod bigint;
pub mod fragment;
#[cfg(test)]
mod i2_tests;
pub mod m_records;
pub mod merge;
mod placement;
pub mod program_views;
pub mod resident;
pub(crate) mod session;
#[cfg(all(test, feature = "test-utils"))]
pub(in crate::device) mod tests;
pub mod x_ingress;

pub use crate::device::budget::MixedCut;
pub use crate::device::schedule::joint_abi::{
    ContinuationHandles, JointAbiError, LeaseBounds, PlanBinding, ProofGeneration,
};
pub use merge::{canonical_pad_words, NativeSuffix};
pub use session::{
    issue_resident_source_ticket, ContinuationTables, MStageBuffers, MergeStageBuffers,
    MixedStreamAdmission, PreparationError, ReplayInputAdapter, ResidentAdapterSpec,
    ResidentContinuationSpec, ResidentMSpec, ResidentMergeSpec, ResidentReplayInputs,
    ResidentReplaySpec, ResidentRowLease, ResidentSourceSpec, ResidentSourceTicket, ResidentXSpec,
    XStageBuffers, FRAGMENT_BOUNDARY_WORDS, FROZEN_BOUNDARY_WORDS,
};

use crate::device::ProofContext;
use thiserror::Error;

/// Verifies every table belongs to `ctx`, every writable table is mutable,
/// and no writable `[addr, addr + bytes)` range overlaps any other writable or
/// read-only range.
pub(crate) fn check_disjoint_device_ranges(
    ctx: &ProofContext,
    readonly: &[(u64, usize, &ProofContext)],
    writable: &[(u64, usize, bool, &ProofContext)],
) -> Result<(), ReplayError> {
    let mut ro_ranges = Vec::with_capacity(readonly.len());
    for &(addr, bytes, table_ctx) in readonly {
        if !ctx.same_context(table_ctx) || addr == 0 {
            return Err(ReplayError::LaunchGeometry);
        }
        let end = addr
            .checked_add(bytes as u64)
            .ok_or(ReplayError::LaunchGeometry)?;
        if bytes > 0 {
            ro_ranges.push((addr, end));
        }
    }
    let mut rw_ranges = Vec::with_capacity(writable.len());
    for &(addr, bytes, is_read_only, table_ctx) in writable {
        if !ctx.same_context(table_ctx) || is_read_only || addr == 0 {
            return Err(ReplayError::LaunchGeometry);
        }
        let end = addr
            .checked_add(bytes as u64)
            .ok_or(ReplayError::LaunchGeometry)?;
        if bytes > 0 {
            for &(prev_start, prev_end) in &rw_ranges {
                if addr < prev_end && prev_start < end {
                    return Err(ReplayError::LaunchGeometry);
                }
            }
            for &(ro_start, ro_end) in &ro_ranges {
                if addr < ro_end && ro_start < end {
                    return Err(ReplayError::LaunchGeometry);
                }
            }
            rw_ranges.push((addr, end));
        }
    }
    Ok(())
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum ReplayError {
    #[error("unsupported replay program or layout")]
    Program,
    #[error("malformed or oversized replay window")]
    Window,
    #[error("invalid replay launch geometry")]
    LaunchGeometry,
    #[error("replay rejected the checkpoint chain with flags {flags:#x}")]
    KernelFlags { flags: u32 },
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Geometry {
    pub t: u64,
    pub entry: u64,
    pub lowest: u64,
    pub kb: u64,
    pub kr: u64,
    pub keys: u64,
    pub branch: u64,
    pub jalr: u64,
    pub nb: u64,
    pub nr: u64,
    pub np: u64,
    pub wrap_upper: u64,
    /// `FACTS_MODE` with the facts phase on a facts launch, otherwise zero.
    pub mode: u64,
    pub chunks: [u64; 44],
}
#[repr(C)]
pub struct Launch {
    pub code: u64,
    pub payload: u64,
    pub replay: u64,
    pub digits: u64,
    pub bits: u64,
    pub status: u64,
    pub first: u64,
    pub rows: u64,
    pub c: u64,
    pub lanes: u64,
    pub log_base: u64,
    pub logs: u64,
    pub capacity: u64,
    pub g: Geometry,
}

const _: () = {
    assert!(size_of::<Geometry>() == 456);
    assert!(size_of::<Launch>() == 560);
};
