use std::mem;
use std::sync::Arc;

use crate::capability::{continuation_capability, native_configuration};
use crate::CapabilityMiss;
use binary_jolt_arith::bytecode::Grid;
use binary_jolt_arith::{Bytecode, Configuration, LOG_ROW_WORDS, MAX_CHUNKS};
use binary_jolt_pcs::backend::CheckedCommitShape;
use binary_jolt_verifier::advice::AdviceRegion;
use binary_jolt_verifier::bitz::prepared::PreparedInteger;
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::commitment::{BitsGeometry, StaticGeometry};
use binary_jolt_verifier::continuation::Role;
use binary_jolt_verifier::preprocessing::VerifierPreprocessing;
use binary_jolt_verifier::statement::{CheckedInputs, FamilyDescriptor};
use binary_jolt_verifier::whir::params::{Schedule, SetRole};
use binary_jolt_verifier::whir::wire::WhirCommitment;
use binary_jolt_verifier::whir::WhirBits;
use binary_jolt_verifier::HashSuite;
use thiserror::Error;

use crate::backend::bitz::{BitzError, BitzLayouts};
use crate::backend::{JointBatch, MemoryLayouts, ReduceLayouts, RouterLayouts};
use crate::device::schedule::reduce_family::FamilyCapacity;
use crate::device::schedule::router_cycles::bridge::BridgeProjectionCapacity;
use crate::device::schedule::router_cycles::{HostedCyclesCapacity, ResidentProgram};
use crate::device::schedule::ScheduleError;

use super::mixed::{
    arena::Arena as MixedArena,
    declaration::{Cut as MixedCut, MixedPlan},
};
use super::router::family_prefix_shares;
use super::{
    check_rule49_fit, ExpandRefusal, PlanError, Refusal, Rule49Bounds, Rule49Fit, Shape, Storage,
    WhirExtents, EXPAND,
};
use crate::device::advice::AdviceLayout;
use crate::device::expand::{ExpandCapacity, ExpandLayout, StreamInputs};
use crate::device::whir::{self, snapshot::ContinuationSlots};

/// Continuation budget caps and transfer bounds.
pub const RAM25_SNAPSHOT_SLOT_BYTES: u64 = 1_428_959_232;
pub const ADVICE_SLOT_BYTES: u64 = 512 << 20;
pub const WARM_CONTROL_CAP_BYTES: u64 = 65_536;
pub const X_WARM_CONTROL_SHARE_BYTES: u64 = 4_096;
pub const WORKER_AUTH_BYTES: u64 = 32;
pub const MAX_SOURCE_COPY_NODES: usize = 6;
pub const MAX_CHECKPOINTS_PER_CUT: usize = 65_539;
pub const SOURCE_EXTENSION_BYTES: u64 = 224 << 20;

const FIRST_EXTERNAL_INGRESS_BOUND: u64 = 695_103_792;
const MIDDLE_EXTERNAL_INGRESS_BOUND: u64 = 688_818_032;
const LAST_EXTERNAL_INGRESS_BOUND: u64 = 481_014_360;

/// Aligned device bytes for one continuation snapshot slot of `2^log_words` words,
/// sized through the single [`ContinuationSlots`] placement owner.
pub fn snapshot_slot_bytes(log_words: u8) -> Result<u64, Refusal> {
    if !(5..=31).contains(&log_words) {
        return Err(Refusal::ContinuationSnapshotShape);
    }
    let shape = CheckedCommitShape::snapshot(BitsGeometry {
        log_rows: usize::from(log_words) - LOG_ROW_WORDS,
    })
    .map_err(|_| Refusal::ContinuationSnapshotShape)?;
    ContinuationSlots::slot_bytes(&shape).map_err(|_| Refusal::Overflow)
}

/// Aligned device bytes for one genesis advice slot sized through the single
/// [`AdviceRegion`] and [`ContinuationSlots`] owners.
pub fn advice_slot_bytes(region: AdviceRegion) -> Result<u64, Refusal> {
    let parameters = region.parameters().map_err(|_| Refusal::AdviceWhirShape)?;
    let shape = CheckedCommitShape::trace(region.geometry(), parameters, AdviceRegion::OPENING)
        .map_err(|_| Refusal::AdviceWhirShape)?;
    ContinuationSlots::slot_bytes(&shape).map_err(|_| Refusal::Overflow)
}

/// Scheduled WHIR identity bytes (`32 + 16 * commit_samples()`) for framed
/// untrusted advice, consuming [`AdviceRegion::schedule`] and
/// [`WhirCommitment::canonical_length`] directly.
pub fn advice_identity_bytes(region: AdviceRegion) -> Result<usize, Refusal> {
    let schedule = region.schedule().map_err(|_| Refusal::AdviceWhirShape)?;
    Ok(WhirCommitment::canonical_length(&schedule))
}

/// Scheduled WHIR identity bytes (`32 + 16 * commit_samples()`) for a snapshot
/// of `2^log_words` words, consuming [`WhirCommitment::canonical_length`].
pub fn snapshot_identity_bytes(log_words: u8) -> Result<usize, Refusal> {
    if !(5..=31).contains(&log_words) {
        return Err(Refusal::ContinuationSnapshotShape);
    }
    let schedule = Schedule::snapshot(usize::from(log_words) - LOG_ROW_WORDS)
        .map_err(|_| Refusal::ContinuationSnapshotShape)?;
    Ok(WhirCommitment::canonical_length(&schedule))
}

/// Combined identity-graph bytes transferred for one cut's newly committed
/// oracles. Incoming snapshot identities are reused without transfer; `Last`
/// has no identity graph.
pub fn scheduled_identity_bytes(
    role: Role,
    advice: Option<AdviceRegion>,
    outgoing_snapshot_log_words: Option<u8>,
) -> Result<usize, Refusal> {
    if role.has_input() && advice.is_some() {
        return Err(Refusal::AdviceWhirShape);
    }
    if role.has_output() != outgoing_snapshot_log_words.is_some() {
        return Err(Refusal::ContinuationSnapshotShape);
    }
    let advice = advice.map(advice_identity_bytes).transpose()?.unwrap_or(0);
    let snapshot = outgoing_snapshot_log_words
        .map(snapshot_identity_bytes)
        .transpose()?
        .unwrap_or(0);
    Ok(advice + snapshot)
}

/// Production external ingress ceiling for one cut role.
pub const fn role_external_ingress_bound(role: Role) -> u64 {
    match role {
        Role::Single | Role::First => FIRST_EXTERNAL_INGRESS_BOUND,
        Role::Middle => MIDDLE_EXTERNAL_INGRESS_BOUND,
        Role::Last => LAST_EXTERNAL_INGRESS_BOUND,
    }
}

/// Receipt from admitting a mixed continuation stream under the device fit check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamFitReceipt {
    pub cuts: usize,
    pub peak_bytes: u64,
    pub fit: Rule49Fit,
}

/// Validates a full mixed continuation stream against verifier joint admission,
/// the shared mixed arena, and the single device fit check, returning both the
/// stream fit receipt and the declared [`MixedPlan`] for `cuts[cut_index]`.
pub(crate) fn admit_mixed_stream_cut(
    pp: &VerifierPreprocessing<WhirBits>,
    cuts: &[MixedCut],
    cut_index: usize,
    bounds: Rule49Bounds,
) -> Result<(StreamFitReceipt, MixedPlan), ContinuationPlanError> {
    if cuts.is_empty() {
        return Err(ContinuationPlanError::NoCuts);
    }
    if cut_index >= cuts.len() {
        return Err(ContinuationPlanError::CutGeometry { index: cut_index });
    }
    let mut plans = Vec::with_capacity(cuts.len());
    for (index, cut) in cuts.iter().enumerate() {
        let plan = MixedPlan::declare(pp, cut)
            .map_err(|_| ContinuationPlanError::CutGeometry { index })?;
        plans.push(plan);
    }
    let peak_bytes =
        MixedArena::stream(&plans).map_err(|_| ContinuationPlanError::CutGeometry {
            index: plans.len() - 1,
        })?;
    let fit = check_rule49_fit(peak_bytes, bounds)?;
    let selected = plans.swap_remove(cut_index);
    Ok((
        StreamFitReceipt {
            cuts: cuts.len(),
            peak_bytes,
            fit,
        },
        selected,
    ))
}

/// Validates a full mixed continuation stream against verifier joint admission,
/// the shared mixed arena, and the single device fit check.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "consumed by mixed stream budget tests")
)]
pub(crate) fn admit_mixed_stream(
    pp: &VerifierPreprocessing<WhirBits>,
    cuts: &[MixedCut],
    bounds: Rule49Bounds,
) -> Result<StreamFitReceipt, ContinuationPlanError> {
    admit_mixed_stream_cut(pp, cuts, 0, bounds).map(|(receipt, _)| receipt)
}

/// Shared arena capacities for a continuation stream of fixed cycle exponent.
#[derive(Clone, Copy, Debug)]
pub struct ContinuationCapacity {
    pub log_t: u32,
    pub statics: StaticGeometry,
    pub advice: Option<AdviceRegion>,
    pub snapshot_log_words: u8,
    /// Zero slots and zero log words indicate a stream without snapshots.
    pub snapshot_slots: usize,
    pub expand: ExpandCapacity,
    pub outer_patches: usize,
}

/// The admitted geometry and native batch requirements of one cut.
/// A record-free cut has no integer arithmetic and uses the native router and reduce batches.
pub struct ContinuationCut<'a> {
    pub commit: &'a CheckedCommitShape,
    pub families: &'a FamilyDescriptor,
    pub bytecode: &'a Bytecode,
    pub integer: Option<&'a PreparedInteger>,
    pub prefix_members: usize,
    pub prefix_pairs: usize,
    pub projection: Option<BridgeProjectionCapacity>,
    pub hosted_cycles: &'a [HostedCyclesCapacity],
    pub reduce_family: Option<FamilyCapacity>,
}

#[derive(Debug, Error)]
pub enum ContinuationPlanError {
    #[error(transparent)]
    Capability(#[from] CapabilityMiss),
    #[error("a continuation shape requires at least one cut")]
    NoCuts,
    #[error("continuation cut {index} disagrees with the stream or commitment geometry")]
    CutGeometry { index: usize },
    #[error("cannot plan live cut {index}: {reason}")]
    StreamCut { index: usize, reason: String },
    #[error(
        "continuation cuts {first} and {second} require different layouts for the same families"
    )]
    AmbiguousCut { first: usize, second: usize },
    #[error(transparent)]
    Capacity(#[from] Refusal),
    #[error(transparent)]
    Expand(#[from] ExpandRefusal),
    #[error(transparent)]
    Plan(#[from] PlanError),
    #[error(transparent)]
    Schedule(#[from] ScheduleError),
    #[error(transparent)]
    Bitz(#[from] BitzError),
}

#[derive(Debug)]
pub(super) struct StreamGeometry {
    statics: StaticGeometry,
    suite: HashSuite,
    records: bool,
    grid: Grid,
    role: Option<Role>,
}

#[derive(Debug)]
pub(super) struct ContinuationLayouts {
    pub(super) outer_products: Option<Arc<JointBatch>>,
    pub(super) families: FamilyDescriptor,
    pub(super) late_expansion: Option<ExpandLayout>,
    pub(super) memory: MemoryLayouts,
    pub(super) routers: RouterLayouts,
    pub(super) reduce: ReduceLayouts,
    pub(super) bitz: Option<BitzLayouts>,
}

impl Shape {
    /// Declares native batches for the cuts of a stream. [`super::fits`] places
    /// their working tables over one another and checks the device byte limit.
    /// Snapshot and advice rows remain independent of every cut's working tables.
    pub fn continuation(
        capacity: ContinuationCapacity,
        cuts: &[ContinuationCut<'_>],
    ) -> Result<Self, ContinuationPlanError> {
        let first = cuts.first().ok_or(ContinuationPlanError::NoCuts)?;
        let suite = first.commit.plan().hash_suite();
        let mut openings = Vec::new();
        let mut trace = WhirExtents::record(first.commit, &mut openings)?;
        let mut auxiliary: Option<WhirExtents> = None;
        let mut variable_trace_rows = false;
        let mut distinct = Vec::<(usize, &ContinuationCut<'_>)>::new();
        for (index, cut) in cuts.iter().enumerate() {
            let layout = cut.families.layout();
            continuation_capability(cut.families)?;
            native_configuration(cut.bytecode.configuration())?;
            let commit = cut.commit.plan();
            let log_t = capacity.log_t as usize;
            let has_arithmetic = cut.integer.is_some_and(|integer| {
                integer.plan().is_some()
                    && integer
                        .layout()
                        .is_some_and(|layout| layout.bigint().is_none())
            });
            if cut.families.log_T() != log_t
                || !cut.families.binary().is_empty()
                || !cut.families.keccak_ports().is_empty()
                || layout.configuration().m() != cut.families.integer_placement().is_some()
                || cut.bytecode.configuration() != layout.configuration()
                || first.bytecode.grid() != cut.bytecode.grid()
                || (!std::ptr::eq(first.bytecode, cut.bytecode)
                    && first.bytecode.rows() != cut.bytecode.rows())
                || commit.hash_suite() != suite
                || cut.families.placement().log_rows() != commit.geometry().log_rows
                || commit
                    .trace_parameter_set()
                    .is_none_or(|set| set.role() != SetRole::Trace)
                || commit
                    .context()
                    .committed(commit.geometry(), capacity.statics)
                    .is_err()
                || layout.configuration() != first.families.layout().configuration()
                || layout.configuration().zicclsm() != capacity.expand.zicclsm
                || layout.log_K_bytecode() != capacity.statics.log_K_bytecode()
                || cut.bytecode.rows().len() > capacity.expand.bytecode_rows
                || cut.families.has_integer_records() != has_arithmetic
                || cut.families.has_bigint_records()
            {
                return Err(ContinuationPlanError::CutGeometry { index });
            }
            let extents = WhirExtents::record(cut.commit, &mut openings)?;
            variable_trace_rows |= trace != extents;
            trace = trace.max(extents);
            if let Some(source) = cut.integer.and_then(PreparedInteger::auxiliary) {
                let extents = WhirExtents::record(&whir::auxiliary_shape(source)?, &mut openings)?;
                auxiliary = Some(auxiliary.map_or(extents, |current| current.max(extents)));
            }
            if let Some(&(first, same)) = distinct
                .iter()
                .find(|(_, same)| same.families == cut.families)
            {
                if !same.requirements_match(cut) {
                    return Err(ContinuationPlanError::AmbiguousCut {
                        first,
                        second: index,
                    });
                }
            } else {
                distinct.push((index, cut));
            }
        }
        let log_sheets = trace
            .log_rows
            .checked_sub(capacity.log_t as usize)
            .and_then(|log| u32::try_from(log).ok())
            .ok_or(Refusal::CommitRows)?;
        let sheets = 1_u32.checked_shl(log_sheets).ok_or(Refusal::Overflow)?;
        let mut shape = Self::new(capacity.log_t, sheets, Vec::new());
        shape.stream = Some(StreamGeometry {
            statics: capacity.statics,
            suite,
            records: cuts.iter().any(|cut| cut.families.has_integer_records()),
            grid: *first.bytecode.grid(),
            role: None,
        });
        shape.whir = Some(trace);
        shape.whir_openings = openings;
        shape.declare_whir_schedule()?;
        shape.variable_trace_rows = variable_trace_rows;
        if capacity.snapshot_slots != 0 || capacity.snapshot_log_words != 0 {
            shape.continuation_snapshots(capacity.snapshot_log_words, capacity.snapshot_slots)?;
        }
        if let Some(region) = capacity.advice {
            shape.continuation_advice(region)?;
        }
        shape.outer(capacity.outer_patches)?;
        shape.expand(capacity.expand)?;
        let _ = shape.declare_memory_trace()?;
        if let Some(extents) = auxiliary {
            let log_rows = u32::try_from(extents.log_rows).map_err(|_| Refusal::Overflow)?;
            let rows = 1_usize.checked_shl(log_rows).ok_or(Refusal::Overflow)?;
            let rows = shape.table(rows, EXPAND..=u32::MAX)?;
            shape.continuation_auxiliary = Some((extents, rows));
        }
        for (index, (_, cut)) in distinct.into_iter().enumerate() {
            shape.tables.set_variant(Some(index));
            let layouts = shape.declare_cut(cut)?;
            shape.continuation_cuts.push(layouts);
        }
        shape.tables.set_variant(None);
        shape.memory_image(capacity.statics.log_image_words())?;
        Ok(shape)
    }

    fn declare_cut(
        &mut self,
        cut: &ContinuationCut<'_>,
    ) -> Result<ContinuationLayouts, ContinuationPlanError> {
        let layout = cut.families.layout();
        let late_expansion = if self.has_bitz_layouts() && !cut.families.has_integer_records() {
            let shared = self.expand_layout().ok_or(Refusal::Overflow)?.clone();
            Some(shared.declare_late_scratch(self)?)
        } else {
            None
        };
        self.native_memory(cut.families)?;
        self.router_slots_for_families(
            layout,
            cut.bytecode,
            cut.families,
            cut.prefix_members,
            cut.prefix_pairs,
            family_prefix_shares(cut.families),
        )?;
        self.router_cycles(layout, cut.bytecode, cut.families, cut.hosted_cycles)?;
        self.declare_router_bridge_if_fits(cut.prefix_members, cut.projection)?;
        self.reduce_cycles(layout, cut.reduce_family)?;
        if let Some(integer) = cut.integer {
            self.declare_bitz(integer, true)?;
        }
        Ok(ContinuationLayouts {
            outer_products: None,
            families: cut.families.clone(),
            late_expansion,
            memory: mem::take(&mut self.memory),
            routers: mem::take(&mut self.routers),
            reduce: mem::take(&mut self.reduce),
            bitz: self.bitz.take(),
        })
    }

    fn continuation_cut(&self, families: &FamilyDescriptor) -> Option<&ContinuationLayouts> {
        self.continuation_cuts
            .iter()
            .find(|cut| &cut.families == families)
    }

    pub(crate) fn outer_products_for(&self, families: &FamilyDescriptor) -> Option<&JointBatch> {
        match self.continuation_cut(families) {
            Some(cut) => cut.outer_products.as_deref(),
            None => self.outer_products.as_deref(),
        }
    }

    pub(crate) fn memory_layouts_for(&self, families: &FamilyDescriptor) -> &MemoryLayouts {
        self.continuation_cut(families)
            .map_or(self.memory_layouts(), |cut| &cut.memory)
    }

    pub(crate) fn continuation_memory_layouts(&self) -> impl Iterator<Item = &MemoryLayouts> {
        self.continuation_cuts.iter().map(|cut| &cut.memory)
    }

    pub(crate) fn router_layouts_for(&self, families: &FamilyDescriptor) -> &RouterLayouts {
        self.continuation_cut(families)
            .map_or(self.router_layouts(), |cut| &cut.routers)
    }

    pub(crate) fn has_z3_router_configuration(&self, configuration: Configuration) -> bool {
        self.router_layouts().covers_z3_configuration(configuration)
            || self
                .continuation_cuts
                .iter()
                .any(|cut| cut.routers.covers_z3_configuration(configuration))
    }

    pub(crate) fn has_z3_router_program(&self, program: &Bytecode) -> bool {
        self.router_layouts().covers_z3_program(program)
            || self
                .continuation_cuts
                .iter()
                .any(|cut| cut.routers.covers_z3_program(program))
    }

    pub(crate) fn reduce_layouts_for(&self, families: &FamilyDescriptor) -> &ReduceLayouts {
        self.continuation_cut(families)
            .map_or(self.reduce_layouts(), |cut| &cut.reduce)
    }

    pub(crate) fn has_reduce_cycles(&self) -> bool {
        self.reduce.cycles.is_some() || !self.continuation_cuts.is_empty()
    }

    pub(crate) fn bitz_layouts_for(&self, families: &FamilyDescriptor) -> Option<&BitzLayouts> {
        if let Some(cut) = self.continuation_cut(families) {
            cut.bitz.as_ref()
        } else {
            self.bitz_layouts()
        }
    }

    pub(crate) fn router_programs(&self) -> impl Iterator<Item = &Arc<ResidentProgram>> {
        self.continuation_cuts
            .iter()
            .filter_map(|cut| Some(&cut.routers.cycles.as_ref()?.program))
    }

    pub(crate) fn stream_inputs(&self) -> Option<StreamInputs> {
        let program = self.router_programs().next().or_else(|| {
            (self.binding.is_some() || self.release.is_some())
                .then(|| self.routers.cycles.as_ref().map(|cycles| &cycles.program))
                .flatten()
        })?;
        Some(StreamInputs::new(program.shared_rows(), program.origin()))
    }

    /// Oracle-only shape for a native continuation stream whose seam snapshots
    /// outlive per-cut working arena replans. Carries an empty cut list so any
    /// direct proof on the oracle session fails closed.
    pub(crate) fn native_oracles(
        statics: StaticGeometry,
        suite: HashSuite,
        grid: Grid,
    ) -> Result<Self, Refusal> {
        let mut shape = Self::new(0, 1, Vec::new());
        shape.stream = Some(StreamGeometry {
            statics,
            suite,
            records: false,
            grid,
            role: None,
        });
        shape.storage = Storage::Oracles;
        // Reserve one non-zero table so the oracle device gets a non-null arena
        // pointer tracked cleanly by `cudaMalloc`/`cudaFree` and VRAM auditing.
        let _ = shape
            .table::<u64>(1, 0..=0)
            .map_err(|_| Refusal::Overflow)?;
        Ok(shape)
    }

    pub(crate) fn set_working_cut(&mut self, role: Role, oracle_bytes: u64) {
        self.external_oracles(oracle_bytes);
        if let Some(stream) = &mut self.stream {
            stream.role = Some(role);
        }
    }

    pub(crate) fn is_stream(&self) -> bool {
        self.stream.is_some()
    }

    pub(super) fn check_stream<S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
    ) -> Result<(), CapabilityMiss> {
        let Some(stream) = &self.stream else {
            return Err(CapabilityMiss::Continuation);
        };
        let program = checked.preprocessing().program();
        let role_mismatch = match stream.role {
            Some(role) => checked.role() != role,
            None => {
                checked.continuation().is_some() != self.continuation_snapshot_slots().is_some()
            }
        };
        if checked.static_geometry() != Some(stream.statics)
            || program.metadata().grid() != stream.grid
            || checked.preprocessing().hash_suite() != stream.suite
            || self.continuation_cut(checked.families()).is_none()
            || role_mismatch
        {
            return Err(CapabilityMiss::Continuation);
        }
        Ok(())
    }

    pub(crate) fn expand_layout_for(&self, families: &FamilyDescriptor) -> Option<&ExpandLayout> {
        if self.is_stream() {
            let cut = self.continuation_cut(families)?;
            if let Some(layout) = &cut.late_expansion {
                return Some(layout);
            }
        }
        self.expand_layout()
    }

    pub(crate) fn has_bitz_layouts(&self) -> bool {
        self.bitz_layouts().is_some()
            || self.stream.as_ref().is_some_and(|stream| stream.records)
            || self.continuation_cuts.iter().any(|cut| cut.bitz.is_some())
    }
}

impl ContinuationCut<'_> {
    fn requirements_match(&self, other: &Self) -> bool {
        self.prefix_members == other.prefix_members
            && self.prefix_pairs == other.prefix_pairs
            && self.projection == other.projection
            && self.reduce_family == other.reduce_family
            && self
                .hosted_cycles
                .iter()
                .map(hosted_extents)
                .eq(other.hosted_cycles.iter().map(hosted_extents))
            && self.integer.and_then(PreparedInteger::plan)
                == other.integer.and_then(PreparedInteger::plan)
            && self.integer.and_then(PreparedInteger::layout)
                == other.integer.and_then(PreparedInteger::layout)
    }
}

fn hosted_extents(capacity: &HostedCyclesCapacity) -> (usize, usize, usize, usize) {
    (
        capacity.columns,
        capacity.input_fields,
        capacity.wire_fields,
        capacity.resident_wire_fields,
    )
}

impl Shape {
    /// Declares one resident genesis advice oracle and its reduction scratch.
    pub fn continuation_advice(&mut self, region: AdviceRegion) -> Result<(), Refusal> {
        if self.continuation_advice.is_some() {
            return Err(Refusal::AdviceWhirDeclared);
        }
        self.continuation_advice =
            Some(self.declaring(|shape| AdviceLayout::declare(shape, region))?);
        Ok(())
    }

    pub(crate) fn advice_layout(&self) -> Option<&AdviceLayout> {
        self.continuation_advice.as_ref()
    }

    /// Reserves snapshot slots for streaming continuations. Three slots cover
    /// the incoming cut, the outgoing cut and the certificate worker. The
    /// producer waits at a cut only when a certificate can release a slot.
    pub fn continuation_snapshots(
        &mut self,
        max_log_words: u8,
        slots: usize,
    ) -> Result<(), Refusal> {
        if !(3..=MAX_CHUNKS).contains(&slots) {
            return Err(Refusal::ContinuationSnapshotShape);
        }
        self.declare_snapshots(max_log_words, slots)
    }

    pub(crate) fn release_snapshot_slot(max_log_words: u8) -> Result<Self, Refusal> {
        let mut shape = Self::new(0, 1, Vec::new());
        shape.storage = Storage::Oracles;
        shape.declare_snapshots(max_log_words, 1)?;
        Ok(shape)
    }

    pub(crate) fn declare_snapshots(
        &mut self,
        max_log_words: u8,
        slots: usize,
    ) -> Result<(), Refusal> {
        if self.continuation_snapshots.is_some() {
            return Err(Refusal::ContinuationSnapshotsDeclared);
        }
        if !(5..=31).contains(&max_log_words) || !(1..=MAX_CHUNKS).contains(&slots) {
            return Err(Refusal::ContinuationSnapshotShape);
        }
        let shape = CheckedCommitShape::snapshot(BitsGeometry {
            log_rows: usize::from(max_log_words) - LOG_ROW_WORDS,
        })
        .map_err(|_| Refusal::ContinuationSnapshotShape)?;
        self.continuation_snapshots = Some(ContinuationSlots::declare(self, &shape, slots)?);
        Ok(())
    }

    pub(crate) fn continuation_snapshot_slots(&self) -> Option<&ContinuationSlots> {
        self.continuation_snapshots.as_ref()
    }
}

#[cfg(test)]
mod tests {
    use std::error::Error;

    use binary_jolt_arith::integer::{placement::RecordPlacement, MOpcode};
    use binary_jolt_arith::{Addon, Configuration, Layout};
    use binary_jolt_verifier::commitment::BitsGeometry;
    use binary_jolt_verifier::whir::params::{ParameterSet, TraceOpening};

    use super::*;
    use crate::device::{fits, DEVICE_BYTES};

    // keep: (b) distinct integer domains and a record-free cut reuse one working arena.
    #[test]
    fn continuation_cuts_reuse_working_tables() -> Result<(), Box<dyn Error>> {
        let log_t = 10;
        let layout = Layout::new_with_configuration(4, 5, 0, Configuration::RV64I.with(Addon::M))?;
        let bytecode = Bytecode::with_rows_for_test(Vec::new(), &layout);
        let statics = StaticGeometry::configured(layout.configuration(), 4, 5)?;
        let opening = TraceOpening::Committed { statics };
        let parameters = ParameterSet::trace(1)?;
        let capacity = ContinuationCapacity {
            log_t,
            statics,
            advice: None,
            snapshot_log_words: 5,
            snapshot_slots: 3,
            expand: ExpandCapacity::for_trace(log_t, false, bytecode.rows().len()),
            outer_patches: 64,
        };
        let cuts = [4, 32, 0]
            .map(|records| {
                let counts =
                    MOpcode::ALL.map(|opcode| if opcode == MOpcode::MUL { records } else { 0 });
                let families = FamilyDescriptor::new(&layout, log_t as usize, &[], &[])?
                    .with_integer_counts(&counts)?;
                let integer = PreparedInteger::new(&families)?;
                let commit = CheckedCommitShape::trace(
                    BitsGeometry {
                        log_rows: families.placement().log_rows(),
                    },
                    parameters,
                    opening,
                )?;
                Ok::<_, Box<dyn Error>>((families, integer, commit))
            })
            .into_iter()
            .collect::<Result<Vec<_>, _>>()?;
        let declarations = cuts
            .iter()
            .map(|(families, integer, commit)| ContinuationCut {
                commit,
                families,
                bytecode: &bytecode,
                integer: integer.plan().map(|_| integer),
                prefix_members: 0,
                prefix_pairs: 0,
                projection: None,
                hosted_cycles: &[],
                reduce_family: families.has_integer_records().then_some(FamilyCapacity {
                    job_fields: 2,
                    const_fields: 2,
                    work_fields: 2,
                }),
            })
            .collect::<Vec<_>>();
        let domains = declarations
            .iter()
            .map(|cut| {
                cut.families
                    .integer_placement()
                    .and_then(RecordPlacement::log_records)
            })
            .collect::<Vec<_>>();
        assert_eq!(domains, [Some(2), Some(5), None]);
        let shape = Shape::continuation(capacity, &declarations)?;
        for cut in &shape.continuation_cuts {
            assert_eq!(
                cut.late_expansion.is_some(),
                !cut.families.has_integer_records()
            );
        }
        let programs = shape.router_programs().collect::<Vec<_>>();
        assert_eq!(programs.len(), 3);
        assert!(programs.iter().all(|p| Arc::ptr_eq(p, programs[0])));
        let combined = fits(&shape)?.bytes();
        let largest = declarations.iter().try_fold(0, |peak, declaration| {
            let shape = Shape::continuation(capacity, std::slice::from_ref(declaration))?;
            Ok::<_, Box<dyn Error>>(peak.max(fits(&shape)?.bytes()))
        })?;
        assert_eq!(combined, largest);
        assert!(combined < DEVICE_BYTES);
        for (layouts, domain) in shape.continuation_cuts.iter().zip(domains) {
            assert_eq!(layouts.memory.declared_records(), domain.is_some());
            assert!(layouts.memory.declared_read());
            assert!(layouts.memory.declared_value());
            assert!(layouts.memory.declared_bytecode());
            assert!(layouts.routers.slots.is_some());
            assert!(layouts.routers.cycles.is_some());
            assert!(layouts.reduce.cycles.is_some());
            assert_eq!(layouts.bitz.is_some(), domain.is_some());
        }
        Ok(())
    }
}
