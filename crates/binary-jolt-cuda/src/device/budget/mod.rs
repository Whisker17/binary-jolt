//! Shape admission uses the placed live regions (`docs/book/src/implementation/cuda.md`).

mod admission;
mod bitz;
mod continuation;
mod memory;
pub(crate) mod mixed;
mod outer;
mod reduce;
#[cfg(all(test, not(feature = "cuda")))]
pub(crate) use self::reduce::placed_reduce_program;
mod release;
mod router;
pub(crate) use router::family_prefix_shares;
mod rv64i;
mod trace;
mod whir;

#[cfg(test)]
mod tests;

use std::ops::RangeInclusive;
use std::sync::Arc;

use binary_jolt_arith::MAX_CHUNKS;
use jolt_field::F128;
use thiserror::Error;

pub(crate) use self::admission::fits_regenerating;
pub use self::admission::{
    check_rule49_fit, fits, fits_rule49, Rule49Bounds, Rule49Fit, ARENA_RESERVE_BYTES,
    DEVICE_BYTES, FORECAST_PROXY_BYTES,
};
pub(crate) use self::continuation::admit_mixed_stream_cut;
pub use self::continuation::{
    advice_identity_bytes, advice_slot_bytes, role_external_ingress_bound,
    scheduled_identity_bytes, snapshot_identity_bytes, snapshot_slot_bytes, ContinuationCapacity,
    ContinuationCut, ContinuationPlanError, StreamFitReceipt, ADVICE_SLOT_BYTES,
    MAX_CHECKPOINTS_PER_CUT, MAX_SOURCE_COPY_NODES, RAM25_SNAPSHOT_SLOT_BYTES,
    SOURCE_EXTENSION_BYTES, WARM_CONTROL_CAP_BYTES, WORKER_AUTH_BYTES, X_WARM_CONTROL_SHARE_BYTES,
};
use self::continuation::{ContinuationLayouts, StreamGeometry};
pub use self::mixed::declaration::Cut as MixedCut;
#[cfg(all(test, feature = "test-utils", not(feature = "cuda")))]
pub(crate) use self::mixed::declaration::MixedPlan;
#[cfg(any(test, feature = "test-utils"))]
pub(crate) use self::mixed::graph::joint::{
    gf_read_slots, gf_value_slots, GF_READ_HISTORICAL_SLOTS, GF_VALUE_HISTORICAL_SLOTS,
};
pub(crate) use self::mixed::graph::{
    joint::Joint, Budget as GraphBudget, CaptureKey, Manifest, Submission,
};
#[cfg(all(test, feature = "test-utils", not(feature = "cuda")))]
pub(crate) use self::mixed::graph::{
    joint::Keccak as GraphKeccak, Id as GraphId, Kind as GraphKind, Launch as GraphLaunch,
    Node as GraphNode,
};
use self::release::StrictReleaseBinding;
pub use self::release::StrictReleaseCapacities;
use self::rv64i::ProofBinding;
pub use self::rv64i::Rv64iPlanError;
pub use self::trace::ExpandRefusal;
use self::whir::WhirExtents;
use crate::backend::bitz::BitzLayouts;
use crate::backend::{JointBatch, MemoryLayouts, OuterLayout, ReduceLayouts, RouterLayouts};
use crate::device::advice::AdviceLayout;
use crate::device::expand::ExpandLayout;
use crate::device::plan::{PlanBuilder, PlanError, StaticInput, TableId};
use crate::device::table::DeviceCopy;
use crate::device::whir::snapshot::ContinuationSlots;
use crate::device::whir::{AuxiliaryWhir, OpeningPlan};

const EXPAND: u32 = 0;
pub(crate) const COMMIT: u32 = 1;
// Populated M proofs expand the trace before the front gathers its records.
pub(crate) const BITZ_FRONT: u32 = 2;
pub(crate) const OUTER: u32 = 3;
pub(crate) const ROUTER_SLOTS: u32 = 4;
pub(crate) const ROUTER_CYCLES: u32 = 5;
pub(crate) const MEMORY_READ: u32 = 6;
pub(crate) const MEMORY_VALUE: u32 = 7;
pub(crate) const MEMORY_BYTECODE: u32 = 8;
pub(crate) const REDUCE_CYCLES: u32 = 9;
pub(crate) const OPEN: u32 = 10;

#[derive(Debug)]
enum Storage {
    Integrated,
    Oracles,
    Working { oracle_bytes: u64 },
}

/// A chunk proof and the typed tables its driver declares before device setup.
#[derive(Debug)]
pub struct Shape {
    binding: Option<ProofBinding>,
    release: Option<StrictReleaseBinding>,
    storage: Storage,
    log_t: u32,
    committed_sheets: u32,
    family_domain_exponents: Vec<u32>,
    integer_record_estimate: Option<u32>,
    whir: Option<WhirExtents>,
    trace_log_rows: Vec<usize>,
    whir_openings: Vec<Arc<OpeningPlan>>,
    auxiliary_whir: Option<(WhirExtents, Vec<AuxiliaryWhir>)>,
    continuation_advice: Option<AdviceLayout>,
    continuation_snapshots: Option<ContinuationSlots>,
    outer: Option<OuterLayout>,
    pub(crate) outer_products: Option<Arc<JointBatch>>,
    memory: MemoryLayouts,
    memory_trace: Option<TableId<F128>>,
    bitz: Option<BitzLayouts>,
    pub(crate) keccak: Option<(TableId<u8>, usize)>,
    reduce: ReduceLayouts,
    expand: Option<ExpandLayout>,
    routers: RouterLayouts,
    stream: Option<StreamGeometry>,
    continuation_cuts: Vec<ContinuationLayouts>,
    continuation_auxiliary: Option<(WhirExtents, TableId<[u64; 4]>)>,
    variable_trace_rows: bool,
    tables: PlanBuilder,
}

impl Shape {
    pub fn new(log_t: u32, committed_sheets: u32, family_domain_exponents: Vec<u32>) -> Self {
        Self {
            binding: None,
            release: None,
            storage: Storage::Integrated,
            log_t,
            committed_sheets,
            family_domain_exponents,
            integer_record_estimate: None,
            whir: None,
            trace_log_rows: Vec::new(),
            whir_openings: Vec::new(),
            auxiliary_whir: None,
            continuation_advice: None,
            continuation_snapshots: None,
            outer: None,
            outer_products: None,
            memory: MemoryLayouts::default(),
            memory_trace: None,
            bitz: None,
            keccak: None,
            reduce: ReduceLayouts::default(),
            expand: None,
            routers: RouterLayouts::default(),
            stream: None,
            continuation_cuts: Vec::new(),
            continuation_auxiliary: None,
            variable_trace_rows: false,
            tables: PlanBuilder::new(),
        }
    }

    /// Runs `declare` on this shape and withdraws every table it declared when
    /// it fails.
    pub(crate) fn declaring<R, E>(
        &mut self,
        declare: impl FnOnce(&mut Self) -> Result<R, E>,
    ) -> Result<R, E> {
        let checkpoint = self.tables.len();
        let memory_trace = self.memory_trace;
        let declared = declare(self);
        if declared.is_err() {
            self.tables.truncate(checkpoint);
            self.memory_trace = memory_trace;
        }
        declared
    }

    /// The shape's `log T`.
    pub fn log_t(&self) -> u32 {
        self.log_t
    }

    /// Runs `declare` on the shape and, when it fails, withdraws every table it
    /// declared, so the shape plans as if it never ran.
    pub(crate) fn declare_or_withdraw<R, E>(
        &mut self,
        declare: impl FnOnce(&mut Self) -> Result<R, E>,
    ) -> Result<R, E> {
        self.declaring(declare)
    }

    pub(crate) fn static_input(
        &mut self,
        input: StaticInput,
        len: usize,
        live: RangeInclusive<u32>,
    ) -> Result<TableId<F128>, PlanError> {
        self.tables
            .static_input(input, len, live, self.requires_device())
    }

    /// Declares a table that is live from [`RangeInclusive::start`] through
    /// [`RangeInclusive::end`] of `live`.
    pub fn table<T: DeviceCopy>(
        &mut self,
        len: usize,
        live: RangeInclusive<u32>,
    ) -> Result<TableId<T>, PlanError> {
        self.tables.table(len, live)
    }

    /// Declares a typed destination for a mixed-mode host table entering the proof.
    pub fn adoption<T: DeviceCopy>(
        &mut self,
        capacity: usize,
        live: RangeInclusive<u32>,
    ) -> Result<(), PlanError> {
        self.tables.adoption::<T>(capacity, live)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum Refusal {
    #[error("a proof commits at least one sheet")]
    NoSheets,
    #[error("the shape's byte counts overflow the address space")]
    Overflow,
    #[error("the WHIR commit's row count differs from the shape's committed rows")]
    CommitRows,
    #[error("the shape already declares an auxiliary WHIR slot")]
    AuxiliaryWhirDeclared,
    #[error("the auxiliary WHIR slot requires a checked one-symbol leaf schedule")]
    AuxiliaryWhirShape,
    #[error("the shape already declares a genesis advice slot")]
    AdviceWhirDeclared,
    #[error("the advice region does not have a checked CUDA schedule")]
    AdviceWhirShape,
    #[error("the shape already declares continuation snapshot slots")]
    ContinuationSnapshotsDeclared,
    #[error("continuation snapshots require a word exponent in 5..=31 and a slot count in 3..={MAX_CHUNKS}")]
    ContinuationSnapshotShape,
    #[error("the shape peaks at {peak} bytes; the device has {capacity}")]
    Exceeds { peak: u64, capacity: u64 },
    #[error("measured VRAM reached the hard limit at {measured} bytes (limit {limit})")]
    MeasuredPeak { measured: u64, limit: u64 },
}
