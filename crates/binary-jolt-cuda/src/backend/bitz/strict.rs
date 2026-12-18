//! Strict Xbigint admission, one-use binding, packed family reduction, and WHIR close checks.
//!
//! Keeps public `capability.rs` closed while providing the crate-internal strict
//! binding seam for Xbigint verification and integration.

use std::error::Error;
use std::fmt::{Debug, Formatter, Result as FmtResult};
use std::ops::Range;
use std::sync::atomic::Ordering;
use std::sync::{Mutex, PoisonError};

use binary_jolt_isa::{BigintOperation, PortCall, PortCycle};
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_pcs::backend::CheckedCommitShape;
use binary_jolt_prover::bitz::front::{IntegerRun, PlacedGeometry};
use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_prover::family::{FamilyWitness, ResidentBigintSource};
use binary_jolt_prover::prover::bigint::ports::class_flavour;
use binary_jolt_prover::prover::bigint::{
    ResidentBigintBridge, ResidentBigintRun, SharedKeccakDriver,
};
use binary_jolt_prover::prover::{CpuBackend, ProvingBackend};
use binary_jolt_prover::stages::reduce::cycles::family::device_bank_recipes;
use binary_jolt_prover::state::ProofScope;
use binary_jolt_transcript::schedule::{EndState, Output};
use binary_jolt_verifier::bitz::auxiliary::AuxSource;
use binary_jolt_verifier::bitz::bigint::reads::advice_claims as bigint_advice_claims;
use binary_jolt_verifier::bitz::bridge::bigint::log_class_records;
use binary_jolt_verifier::bitz::bridge::claims::SourceId;
use binary_jolt_verifier::bitz::leaves::{NormalizedLeaves, PieceClass};
use binary_jolt_verifier::bitz::piop::{IntegerLayout, BIGINT_CLASSES};
use binary_jolt_verifier::bitz::plan::BitzPlan;
use binary_jolt_verifier::bitz::prepared::{ArithmeticShape, PreparedInteger};
use binary_jolt_verifier::commitment::{BitsCommitmentScheme, BitsGeometry};
use binary_jolt_verifier::grinding::{PhaseSite, VectorProver};
use binary_jolt_verifier::stages::reduce::cycles::family::{FamilyMember, TensorClaim};
use binary_jolt_verifier::statement::{CheckedInputs, FamilyDescriptor};
use binary_jolt_verifier::transcript::{BinaryJoltTranscript, PreparedTranscript};
use binary_jolt_verifier::whir::params::{OracleContext, ParameterSet, SetRole, TraceContext};
use binary_jolt_verifier::HashSuite;
use jolt_field::F128;
use rayon::prelude::*;

#[cfg(feature = "cuda")]
use super::native::writer::submit::Input as SubmitInput;
use super::native::MissingPlacement;
#[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
use super::shared::Shared;
use super::tree::{Front, JointPlan};
use super::{device_error, BitzError};
use crate::backend::{CudaSession, ResidentReplayBigint};
#[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
use crate::bitz::aux_reduce::records_projection::ScatterRows;
use crate::bitz::compact::folded::PayloadWriter;
use crate::bitz::compact::CompactSource;
use crate::device::replay::m_records::{
    MClassTable, MScatterPlan, RawReaderMask, M_CLASSES, M_STATUS_WORDS,
};
use crate::device::replay::x_ingress::{DeviceBigintStream, XIngressPlan};
use crate::device::schedule::bigint::{
    expected_draw_ranges, BigintRegistrationReceipt, ClassDrawRange, CursorToken,
    KeccakCursorAdvance, KeccakSplitReceipt, PortScheduleHandlesInput, RegistrationGate,
    RegistrationRoute, ResidentBigintPortView, ResidentBridge,
};
use crate::device::schedule::ram::ports::{history::HistoryIdentity, FamilyHistory};
use crate::device::schedule::reduce_family::{FamilyCapacity, FamilyProgram};
use crate::device::telemetry::{self, Stage};
use crate::device::{
    fits, whir, DeviceCopy, DeviceTable, GpuError, OpError, ProofContext, Shape, TableId,
};

pub(crate) type StrictScatter =
    Box<dyn FnMut(PayloadWriter<'_>, Option<PayloadWriter<'_>>) -> Result<(), BitzError> + Send>;

#[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
fn forward_scatter(
    scatter: &mut StrictScatter,
) -> impl FnMut(PayloadWriter<'_>, Option<PayloadWriter<'_>>) -> Result<(), BitzError> + '_ {
    move |primary, secondary| scatter(primary, secondary)
}

/// Device-resident payload tables staged on a `CudaSession` so production
/// `ProvingBackend::prepare_bigint_resident` installs a strict binding using
/// zero-transfer `PayloadWriter::write_from_device`.
pub(crate) struct ResidentBigintPayloads {
    pub(crate) source: CompactSource,
    pub(crate) commit: CheckedCommitShape,
    pub(crate) primary: DeviceTable<F128>,
    pub(crate) secondary: Option<DeviceTable<F128>>,
    pub(crate) fault: Option<DeviceTable<F128>>,
}

impl Debug for ResidentBigintPayloads {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("ResidentBigintPayloads")
            .field("source", &self.source)
            .field("primary_len", &self.primary.len())
            .field("has_secondary", &self.secondary.is_some())
            .field("has_fault", &self.fault.is_some())
            .finish_non_exhaustive()
    }
}

/// Native M record replay inputs required alongside `CompactSource` for mixed M+X proofs.
pub(crate) struct StrictNativeBinding {
    pub(crate) active: usize,
    pub(crate) fault: DeviceTable<F128>,
}

/// Single-owner checked arithmetic view extracted from `CheckedInputs` using
/// verifier-owned `record_arithmetic`, `bigint_*`, and both live predicates.
#[derive(Clone, Copy)]
pub(crate) struct AdmittedArithmetic<'a> {
    shape: Option<&'a ArithmeticShape>,
    layout: Option<&'a IntegerLayout>,
    has_m: bool,
    has_x: bool,
    is_bigint: bool,
}

impl<'a> AdmittedArithmetic<'a> {
    pub(crate) fn from_checked<S: BitsCommitmentScheme>(
        checked: &'a CheckedInputs<'_, S>,
    ) -> Result<Self, BitzError> {
        let families = checked.families();
        let prepared = checked.prepared_integer().ok();
        let shape = families.record_arithmetic(prepared);
        let has_m = families.has_integer_records();
        let has_x = families.has_bigint_records();
        let bigint_plan = checked.bigint_plan();
        let bigint_layout = checked.bigint_layout();
        let bigint_aux = checked.bigint_auxiliary();

        if bigint_plan.is_some() != bigint_layout.is_some() || (has_x && bigint_plan.is_none()) {
            return Err(BitzError::Shape);
        }
        if bigint_plan.is_some() {
            if shape.map(ArithmeticShape::plan) != bigint_plan
                || shape.and_then(ArithmeticShape::auxiliary) != bigint_aux
            {
                return Err(BitzError::Shape);
            }
        } else if let Some(prepared) = prepared {
            if shape.map(ArithmeticShape::plan) != prepared.plan()
                || shape.and_then(ArithmeticShape::auxiliary) != prepared.auxiliary()
            {
                return Err(BitzError::Shape);
            }
        }
        let layout = bigint_layout.or_else(|| prepared.and_then(PreparedInteger::layout));
        if layout.is_some() != shape.is_some() || ((has_m || has_x) && layout.is_none()) {
            return Err(BitzError::Shape);
        }
        if let Some(shape) = shape {
            let needs_aux = shape.plan().schedule.levels.len() > 1;
            if shape.auxiliary().is_some() != needs_aux {
                return Err(BitzError::Shape);
            }
        }
        let is_bigint = checked.layout().configuration().xbigint()
            || has_x
            || bigint_plan.is_some()
            || layout.is_some_and(IntegerLayout::is_bigint);
        Ok(Self {
            shape,
            layout,
            has_m,
            has_x,
            is_bigint,
        })
    }

    pub(in crate::backend) fn is_bigint_route(&self) -> bool {
        self.is_bigint
    }

    pub(in crate::backend) fn has_live_arithmetic(&self) -> bool {
        self.has_m || self.has_x || self.shape.is_some()
    }

    pub(in crate::backend) fn has_auxiliary(&self) -> bool {
        self.auxiliary().is_some()
    }

    #[cfg(all(test, feature = "test-utils", not(feature = "cuda")))]
    pub(in crate::backend) fn shape(&self) -> Option<&'a ArithmeticShape> {
        self.shape
    }

    pub(in crate::backend) fn layout(&self) -> Option<&'a IntegerLayout> {
        self.layout
    }

    pub(crate) fn plan(&self) -> Option<&'a BitzPlan> {
        self.shape.map(ArithmeticShape::plan)
    }

    pub(crate) fn auxiliary(&self) -> Option<&'a AuxSource> {
        self.shape.and_then(ArithmeticShape::auxiliary)
    }

    pub(crate) fn piece_classes(&self) -> &'a [PieceClass] {
        self.shape
            .map_or(&[], |shape| shape.leaves.combined_classes.as_slice())
    }

    pub(crate) fn placed_geometry(&self) -> Option<PlacedGeometry<'a>> {
        let shape = self.shape?;
        Some(PlacedGeometry {
            layout: self.layout?,
            plan: shape.plan(),
            sparse: &shape.sparse,
            auxiliary: shape.auxiliary(),
        })
    }

    pub(in crate::backend) fn expected_counts(
        &self,
        families: &FamilyDescriptor,
    ) -> StrictCompletionCounts {
        StrictCompletionCounts {
            arithmetic: usize::from(self.shape.is_some()),
            auxiliary_commit: usize::from(self.has_auxiliary()),
            auxiliary_open: usize::from(self.has_auxiliary()),
            registration: usize::from(families.has_bigint_records()),
            family_reduction: usize::from(families.has_live_records()),
            whir_close: 1,
        }
    }
}

/// Outcome of checking the private strict Xbigint binding on `prove_bitz`.
pub(in crate::backend) enum StrictDispatch {
    NotInstalled,
    Completed(Box<IntegerRun>),
}

/// Exact expected and observed stage completions for one strict Xbigint proof.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct StrictCompletionCounts {
    pub arithmetic: usize,
    pub auxiliary_commit: usize,
    pub auxiliary_open: usize,
    pub registration: usize,
    pub family_reduction: usize,
    pub whir_close: usize,
}

impl StrictCompletionCounts {
    pub(crate) fn check_complete(&self, expected: &Self) -> Result<(), BitzError> {
        if self != expected {
            return Err(BitzError::ScheduleReceipt);
        }
        Ok(())
    }
}

fn commit_shape_matches(expected: &CheckedCommitShape, actual: &CheckedCommitShape) -> bool {
    let (a, b) = (expected.plan(), actual.plan());
    a.hash_suite() == b.hash_suite() && a.geometry() == b.geometry() && a.context() == b.context()
}

/// Validates trace and auxiliary WHIR close bindings directly against
/// verifier-owned `checked.trace_opening()` and the arena plan in either hash suite.
pub(crate) fn check_whir_close<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    admitted: &AdmittedArithmetic<'_>,
    commit: &CheckedCommitShape,
    shape: &Shape,
) -> Result<(), BitzError> {
    let plan = commit.plan();
    if plan.hash_suite() != checked.preprocessing().hash_suite()
        || plan.geometry().log_rows != checked.families().placement().log_rows()
    {
        return Err(BitzError::Shape);
    }
    let parameters = plan
        .trace_parameter_set()
        .filter(|set| set.role() == SetRole::Trace)
        .ok_or(BitzError::Shape)?;
    let context = TraceContext::for_opening(plan.geometry(), parameters, checked.trace_opening())
        .map_err(device_error)?;
    if plan.context() != &OracleContext::Trace(context) {
        return Err(BitzError::Shape);
    }
    match admitted.auxiliary() {
        Some(aux) => {
            if !shape.admits_auxiliary(checked.families(), aux) {
                return Err(BitzError::Shape);
            }
        }
        None => {
            if shape.expects_auxiliary(checked.families()) {
                return Err(BitzError::Shape);
            }
        }
    }
    let arena = fits(shape)?;
    if !whir::admits(&arena, commit) {
        return Err(BitzError::Shape);
    }
    Ok(())
}

/// Derives the packed family-reduction capacity for an admitted Xbigint
/// (or mixed M+X) statement from verifier-owned advice claims, caller-supplied
/// record/port claims, and prover-owned packed recipes.
#[cfg_attr(
    not(all(test, feature = "test-utils", not(feature = "cuda"))),
    expect(dead_code, reason = "private I3/I4/T2 strict Xbigint seam")
)]
pub(crate) fn bigint_family_capacity(
    families: &FamilyDescriptor,
    layout: &IntegerLayout,
    normalized: &NormalizedLeaves,
    extra_claims: Vec<TensorClaim>,
    transcript: &mut BinaryJoltTranscript,
) -> Result<FamilyCapacity, BitzError> {
    let placement = families.bigint_placement().ok_or(BitzError::Shape)?;
    let mut claims = bigint_advice_claims(layout, normalized, placement).map_err(device_error)?;
    claims.extend(extra_claims);
    if claims.is_empty() {
        return Err(BitzError::Shape);
    }
    let log_t = families.log_T();
    let sheets = families.placement().log_committed_sheets();
    let family =
        FamilyMember::draw(claims, log_t, sheets, sheets, transcript).map_err(device_error)?;
    let recipes = device_bank_recipes(&family).map_err(device_error)?;
    let program = FamilyProgram::from_recipes(&family, &recipes).map_err(device_error)?;
    Ok(FamilyCapacity::for_program(&program))
}

fn derive_registration_route<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
) -> Result<RegistrationRoute, BitzError> {
    let families = checked.families();
    let has_bigint = families.has_bigint_records();
    if families.keccak_ports().is_empty() {
        return Ok(RegistrationRoute::BigintOnly { has_bigint });
    }
    let chains = checked.chains().map_err(device_error)?;
    if chains.has_shared_ticks() {
        Ok(RegistrationRoute::SharedKeccak { has_bigint })
    } else {
        Ok(RegistrationRoute::StandaloneKeccak { has_bigint })
    }
}

/// Pre-bound per-proof strict Xbigint input installed before invoking
/// `CudaSession::prove_bitz` without widening `capability.rs`.
pub(crate) struct StrictBigintBinding {
    pub(crate) proof: ProofScope,
    pub(crate) source: CompactSource,
    pub(crate) suite: HashSuite,
    pub(crate) families: FamilyDescriptor,
    pub(crate) route: RegistrationRoute,
    pub(crate) commit: CheckedCommitShape,
    pub(crate) auxiliary: Option<AuxSource>,
    pub(crate) expected: StrictCompletionCounts,
    pub(crate) duplex_token: EndState,
    pub(crate) native: Option<StrictNativeBinding>,
    pub(crate) scatter: Option<StrictScatter>,
}

impl StrictBigintBinding {
    pub(crate) fn from_checked<S: BitsCommitmentScheme>(
        checked: &CheckedInputs<'_, S>,
        proof: ProofScope,
        source: CompactSource,
        commit: CheckedCommitShape,
        duplex_token: EndState,
        native: Option<StrictNativeBinding>,
        scatter: Option<StrictScatter>,
    ) -> Result<Self, BitzError> {
        let admitted = AdmittedArithmetic::from_checked(checked)?;
        let route = derive_registration_route(checked)?;
        let families = checked.families();
        let expected_rows = 1u64
            .checked_shl(families.log_T() as u32)
            .ok_or(BitzError::Shape)?;
        let has_m_blocks = admitted.layout().is_some_and(IntegerLayout::has_m_blocks);
        if !admitted.is_bigint_route()
            || source.trace_rows != expected_rows
            || has_m_blocks != native.is_some()
            || (has_m_blocks && families.integer_placement().is_none())
            || native.as_ref().is_some_and(|n| {
                n.active == 0 || n.active as u64 > expected_rows || n.fault.len() != 1
            })
        {
            return Err(BitzError::Shape);
        }
        Ok(Self {
            proof,
            source,
            suite: checked.preprocessing().hash_suite(),
            families: families.clone(),
            route,
            commit,
            auxiliary: admitted.auxiliary().cloned(),
            expected: admitted.expected_counts(families),
            duplex_token,
            native,
            scatter,
        })
    }
}

pub(in crate::backend) struct StrictBigintState {
    proof: ProofScope,
    source: CompactSource,
    suite: HashSuite,
    families: FamilyDescriptor,
    route: RegistrationRoute,
    prior_cursor: Option<KeccakCursorAdvance>,
    commit: CheckedCommitShape,
    auxiliary: Option<AuxSource>,
    expected: StrictCompletionCounts,
    observed: StrictCompletionCounts,
    duplex_token: Option<EndState>,
    native: Option<StrictNativeBinding>,
    scatter: Option<StrictScatter>,
    invalidated: bool,
}

impl Debug for StrictBigintState {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("StrictBigintState")
            .field("proof", &self.proof)
            .field("source", &self.source)
            .field("suite", &self.suite)
            .field("route", &self.route)
            .field("prior_cursor", &self.prior_cursor)
            .field("expected", &self.expected)
            .field("observed", &self.observed)
            .field("token_live", &self.duplex_token.is_some())
            .field("native_bound", &self.native.is_some())
            .field("invalidated", &self.invalidated)
            .finish_non_exhaustive()
    }
}

impl StrictBigintState {
    pub(in crate::backend) fn invalidated(&self) -> bool {
        self.invalidated
    }

    fn invalidate(&mut self) {
        self.invalidated = true;
        self.duplex_token = None;
        self.prior_cursor = None;
        drop(self.native.take());
        drop(self.scatter.take());
    }

    /// Derives expected `(vector_start, proof_start)` independently from the
    /// pre-bound registration route and any validated preceding K6 cursor.
    fn expected_registration_starts(&self) -> Result<(usize, usize), BitzError> {
        match self.route {
            RegistrationRoute::BigintOnly { has_bigint: true }
            | RegistrationRoute::StandaloneKeccak { has_bigint: true } => {
                if self.prior_cursor.is_some() {
                    return Err(BitzError::ScheduleReceipt);
                }
                Ok((0, 0))
            }
            RegistrationRoute::SharedKeccak { has_bigint: true } => {
                let prior = self.prior_cursor.ok_or(BitzError::ScheduleReceipt)?;
                Ok((prior.vector_draws, prior.proof_fields))
            }
            _ => Err(BitzError::ScheduleReceipt),
        }
    }
}

fn device(error: impl Error + Send + Sync + 'static) -> BinaryJoltProverError {
    BinaryJoltProverError::Device(Box::new(error))
}

impl CudaSession<'_> {
    /// Constructs a production `ResidentBridge` bound via `with_registration`
    /// to a move-only `RegistrationGate` and `CursorToken` so `register` emits
    /// independent receipt provenance verified against the strict binding.
    #[cfg_attr(
        not(all(test, feature = "test-utils", not(feature = "cuda"))),
        expect(dead_code, reason = "I3/I4/T2 resident bridge registration seam")
    )]
    pub(crate) fn build_resident_bridge<S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
        views: Vec<ResidentBigintPortView>,
        gate: RegistrationGate,
        token: CursorToken,
    ) -> Result<ResidentBridge, BitzError> {
        if views
            .iter()
            .any(|view| !self.context.same_context(&view.headers().ctx))
        {
            return Err(BitzError::Shape);
        }
        let placement = checked
            .families()
            .bigint_placement()
            .ok_or(BitzError::Shape)?;
        ResidentBridge::with_bound_registration(placement, views, None, gate, token)
            .map_err(device_error)
    }

    /// Stages device-resident payload tables on this session so production
    /// `ProvingBackend::prepare_bigint_resident` installs the per-proof strict
    /// binding and scatters via `PayloadWriter::write_from_device`.
    #[cfg_attr(
        not(all(test, feature = "test-utils", not(feature = "cuda"))),
        expect(dead_code, reason = "I3/I4/T2 resident payload staging seam")
    )]
    pub(crate) fn stage_resident_bigint(
        &self,
        payloads: ResidentBigintPayloads,
    ) -> Result<(), BitzError> {
        if !self.context.same_context(&payloads.primary.ctx)
            || payloads
                .secondary
                .as_ref()
                .is_some_and(|t| !self.context.same_context(&t.ctx))
            || payloads
                .fault
                .as_ref()
                .is_some_and(|t| !self.context.same_context(&t.ctx) || t.len() != 1)
        {
            return Err(BitzError::Shape);
        }
        let mut slot = self
            .strict_bigint_source
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if slot.is_some() {
            return Err(BitzError::Declared);
        }
        *slot = Some(payloads);
        Ok(())
    }

    /// Production `ProvingBackend::promote_bigint_resident` hook: reuses already
    /// device-resident Z2 Xbigint port views attached for `proof` (or captured
    /// from Stage A replay) with zero host upload, fails closed on resident GPU
    /// release proofs when those views are absent, and stages host-prepared views
    /// only on explicit CPU-source runs.
    pub(in crate::backend) fn promote_strict_bigint_resident<S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
        proof: ProofScope,
        family: &FamilyWitness,
    ) -> Result<Option<ResidentBigintSource>, BinaryJoltProverError> {
        if let Some(existing) = self.resident_bigint_session(proof) {
            existing.verify_views().map_err(device)?;
            let source = existing.source().ok_or_else(|| device(BitzError::Shape))?;
            return Ok(Some(source));
        }
        if let Some(replay) = self.take_resident_replay_bigint(proof) {
            return self.attach_resident_replay_bigint(checked, proof, replay);
        }
        if !checked.families().has_bigint_records() {
            return Ok(None);
        }
        if self.is_resident_proof() {
            telemetry::decline("bitz.missing_resident_bigint", true);
            return Err(device(MissingPlacement));
        }
        if !self.binding.as_ref().is_some_and(|binding| {
            binding.resident_generation.is_none()
                && binding
                    .rows
                    .as_ref()
                    .is_some_and(|rows| rows.strong_count() != 0)
        }) {
            return Err(device(MissingPlacement));
        }
        if family.host_bigint_rows_and_pointers().is_none() {
            // A supplied resident bridge needs no host promotion.
            return Ok(None);
        }
        self.stage_host_bigint_views(checked, proof, family)
    }

    fn attach_resident_replay_bigint<S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
        proof: ProofScope,
        replay: ResidentReplayBigint,
    ) -> Result<Option<ResidentBigintSource>, BinaryJoltProverError> {
        let Some(placement) = checked.families().bigint_placement() else {
            return Ok(None);
        };
        let ported: Vec<_> = placement.ported().collect();
        if replay.classes.len() != ported.len() {
            telemetry::decline("bitz.missing_resident_bigint", true);
            return Err(device(MissingPlacement));
        }
        let mut views = Vec::with_capacity(ported.len());
        for (class, (history, fault)) in ported.into_iter().zip(replay.classes) {
            let view = ResidentBigintPortView::from_history(
                replay.identity,
                replay.invocation,
                class,
                history,
                fault,
            )
            .map_err(device)?
            .with_handles(PortScheduleHandlesInput::default())
            .map_err(device)?;
            views.push(view);
        }
        let source = self
            .attach_resident_bigint(
                proof,
                checked,
                views,
                replay.identity,
                replay.invocation,
                None,
            )
            .map_err(device)?;
        Ok(Some(source))
    }

    fn stage_host_bigint_replay_tables<S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
        proof: ProofScope,
        family: &FamilyWitness,
    ) -> Result<Option<ResidentReplayBigint>, BinaryJoltProverError> {
        let Some(port_layout) = self.shape.bigint_ports_for(checked.families()) else {
            return Ok(None);
        };
        if port_layout.staged_views.is_empty() {
            return Ok(None);
        }
        let Some(placement) = checked.families().bigint_placement() else {
            return Ok(None);
        };
        let Some(host) = family.host_bigint_rows_and_pointers() else {
            return Ok(None);
        };
        // Release any prior cut's resident port views before re-reserving staged_views slots.
        self.clear_resident_bigint();
        port_layout.bytecode_plans.clear_port_views();
        let generation = self.resident_session_binding().active_generation.max(1);
        let invocation = generation;
        let layout = checked.layout();
        let identity = HistoryIdentity {
            proof,
            cut: checked
                .continuation()
                .map_or(0, |header| u64::from(header.index())),
            generation,
            statement: *checked.preprocessing().program().binding_digest(),
            program: *checked.preprocessing().program().binding_digest(),
            descriptor: checked
                .preprocessing()
                .descriptor_digest()
                .map_or([0; 32], |d| d.0),
            suite: checked.preprocessing().hash_suite(),
            incoming: [0; 32],
            lowest_address: layout.lowest_address(),
            address_bits: u32::try_from(layout.log_K_ram())
                .map_err(|_| device(BitzError::Shape))?,
            log_t: u32::try_from(checked.log_T()).map_err(|_| device(BitzError::Shape))?,
        };
        let lowest = host.witness.layout().lowest_address();
        let calls = host.witness.port_calls();
        let max_cycles = 1usize
            .checked_shl(identity.log_t)
            .ok_or_else(|| device(BitzError::Shape))?;
        #[derive(Clone, Copy)]
        struct ClassMeta {
            live: usize,
            words: usize,
            accessors: usize,
            writer: usize,
            flavour_bits: u32,
        }
        let mut class_meta = Vec::with_capacity(port_layout.staged_views.len());
        let mut flavour_to_class = [None; 64];
        for (class, slots) in placement.ported().zip(&port_layout.staged_views) {
            if class.ordinal() != slots.ordinal {
                return Err(device(BitzError::Shape));
            }
            let tiles = class.ports().ok_or_else(|| device(BitzError::Shape))?;
            let flavour = class_flavour(class).map_err(|_| device(BitzError::Shape))?;
            let live = usize::try_from(class.live()).map_err(|_| device(BitzError::Shape))?;
            let words = tiles.words();
            let accessors = tiles.bases().len();
            let flavour_idx = usize::from(flavour.index());
            if accessors > 3 || flavour_idx >= 64 {
                return Err(device(BitzError::Shape));
            }
            let slot_idx = &mut flavour_to_class[flavour_idx];
            if slot_idx.is_some() {
                return Err(device(BitzError::Shape));
            }
            *slot_idx = Some(class_meta.len());
            class_meta.push(ClassMeta {
                live,
                words,
                accessors,
                writer: tiles.writer(),
                flavour_bits: u32::from(flavour.index()),
            });
        }

        #[derive(Default)]
        struct ClassChunk {
            headers: Vec<u32>,
            old: Vec<u64>,
            deltas: Vec<u64>,
        }
        let num_classes = class_meta.len();
        let pack_chunk = |slice: &[PortCycle]| -> Result<Vec<ClassChunk>, BitzError> {
            let mut out = Vec::with_capacity(num_classes);
            out.resize_with(num_classes, ClassChunk::default);
            for call in slice {
                let PortCall::Bigint(flavour) = call.call else {
                    continue;
                };
                let Some(ci) = flavour_to_class
                    .get(usize::from(flavour.index()))
                    .copied()
                    .flatten()
                else {
                    continue;
                };
                let meta = class_meta[ci];
                let chunk = &mut out[ci];
                if call.cycle >= max_cycles || call.cycle >= (1usize << 26) {
                    return Err(BitzError::Shape);
                }
                let cyc = u32::try_from(call.cycle).map_err(|_| BitzError::Shape)?;
                if call.ports.len() != meta.accessors {
                    return Err(BitzError::Shape);
                }
                chunk.headers.push(cyc | (meta.flavour_bits << 26));
                for port in &call.ports {
                    let offset = port
                        .first_address
                        .checked_sub(lowest)
                        .filter(|off| off % 8 == 0)
                        .ok_or(BitzError::Shape)?;
                    let base = u32::try_from(offset / 8).map_err(|_| BitzError::Shape)?;
                    chunk.headers.push(base);
                    if port.pre_words.len() != meta.words {
                        return Err(BitzError::Shape);
                    }
                    chunk.old.extend_from_slice(&port.pre_words);
                }
                chunk
                    .headers
                    .extend(std::iter::repeat_n(0, 3 - meta.accessors));
                let writer_deltas = call
                    .ports
                    .get(meta.writer)
                    .and_then(|port| port.xor_deltas.as_ref())
                    .filter(|d| d.len() == meta.words)
                    .ok_or(BitzError::Shape)?;
                chunk.deltas.extend_from_slice(writer_deltas);
            }
            Ok(out)
        };

        const CHUNK_CALLS: usize = 16_384;
        let packed_chunks: Vec<Vec<ClassChunk>> = if calls.len() < 2 * CHUNK_CALLS {
            vec![pack_chunk(calls).map_err(device)?]
        } else {
            calls
                .par_chunks(CHUNK_CALLS)
                .map(pack_chunk)
                .collect::<Result<Vec<_>, _>>()
                .map_err(device)?
        };

        fn stage_chunked_slices<T: DeviceCopy + Copy>(
            ctx: &ProofContext,
            slot: TableId<T>,
            total: usize,
            slices: &[&[T]],
        ) -> Result<DeviceTable<T>, GpuError> {
            let table = ctx.reserve(slot, total)?;
            if total == 0 {
                return Ok(table);
            }
            let mut si = 0usize;
            let mut soff = 0usize;
            let mut expected = 0usize;
            ctx.stage_with(&table, total, |first, dst: &mut [T]| {
                if first != expected {
                    return Err(GpuError::from(OpError::Address));
                }
                expected += dst.len();
                let mut written = 0usize;
                while written < dst.len() {
                    while si < slices.len() && soff == slices[si].len() {
                        si += 1;
                        soff = 0;
                    }
                    let Some(src) = slices.get(si) else {
                        return Err(GpuError::from(OpError::Address));
                    };
                    let take = (dst.len() - written).min(src.len() - soff);
                    dst[written..written + take].copy_from_slice(&src[soff..soff + take]);
                    written += take;
                    soff += take;
                }
                Ok::<_, GpuError>(())
            })?;
            Ok(table)
        }

        let mut classes = Vec::with_capacity(num_classes);
        let mut hdr_slices: Vec<&[u32]> = Vec::with_capacity(packed_chunks.len());
        let mut old_slices: Vec<&[u64]> = Vec::with_capacity(packed_chunks.len());
        let mut delta_slices: Vec<&[u64]> = Vec::with_capacity(packed_chunks.len());
        for (ci, (meta, slots)) in class_meta.iter().zip(&port_layout.staged_views).enumerate() {
            hdr_slices.clear();
            old_slices.clear();
            delta_slices.clear();
            let mut hdr_len = 0usize;
            let mut old_len = 0usize;
            let mut delta_len = 0usize;
            for chunk in &packed_chunks {
                let c = &chunk[ci];
                if !c.headers.is_empty() {
                    hdr_len += c.headers.len();
                    hdr_slices.push(&c.headers);
                }
                if !c.old.is_empty() {
                    old_len += c.old.len();
                    old_slices.push(&c.old);
                }
                if !c.deltas.is_empty() {
                    delta_len += c.deltas.len();
                    delta_slices.push(&c.deltas);
                }
            }
            if hdr_len != meta.live * 4
                || old_len != meta.live * meta.accessors * meta.words
                || delta_len != meta.live * meta.words
            {
                return Err(device(BitzError::Shape));
            }
            let headers_dev =
                stage_chunked_slices(&self.context, slots.headers, hdr_len, &hdr_slices)
                    .map_err(device)?;
            let old_dev = stage_chunked_slices(&self.context, slots.old, old_len, &old_slices)
                .map_err(device)?;
            let deltas_dev =
                stage_chunked_slices(&self.context, slots.deltas, delta_len, &delta_slices)
                    .map_err(device)?;
            let fault_dev =
                DeviceTable::from_host(&self.context, slots.fault, &[0u32, 0]).map_err(device)?;
            classes.push((
                FamilyHistory::Bigint {
                    headers: headers_dev,
                    old: old_dev,
                    deltas: deltas_dev,
                },
                fault_dev,
            ));
        }
        Ok(Some(ResidentReplayBigint {
            identity,
            invocation,
            classes,
        }))
    }

    #[cfg(all(test, not(feature = "cuda"), feature = "test-utils"))]
    pub(in crate::backend) fn stage_resident_replay_bigint_for_test<S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
        proof: ProofScope,
        family: &FamilyWitness,
    ) -> Result<bool, BinaryJoltProverError> {
        let Some(replay) = self.stage_host_bigint_replay_tables(checked, proof, family)? else {
            return Ok(false);
        };
        self.seed_resident_replay_bigint_for_test(replay);
        Ok(true)
    }

    /// Stages Xbigint port views from a host [`FamilyWitness`] into the arena's
    /// `staged_views` slots (for `SourcePreparation::Cpu` parity runs).
    fn stage_host_bigint_views<S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
        proof: ProofScope,
        family: &FamilyWitness,
    ) -> Result<Option<ResidentBigintSource>, BinaryJoltProverError> {
        let Some(replay) = self.stage_host_bigint_replay_tables(checked, proof, family)? else {
            return Ok(None);
        };
        self.attach_resident_replay_bigint(checked, proof, replay)
    }

    /// Production `ProvingBackend::prepare_bigint_resident` hook: validates an
    /// already-installed strict binding or constructs and installs one from
    /// staged resident device payloads using zero-transfer `write_from_device`.
    pub(in crate::backend) fn prepare_strict_bigint_resident<
        S: BitsCommitmentScheme,
        T: PreparedTranscript,
    >(
        &self,
        checked: &CheckedInputs<'_, S>,
        proof: ProofScope,
        active_cycles: usize,
        _family: Option<&FamilyWitness>,
        transcript: &mut T,
    ) -> Result<(), BinaryJoltProverError> {
        let admitted = AdmittedArithmetic::from_checked(checked).map_err(device)?;
        if !admitted.is_bigint_route() {
            return Ok(());
        }
        let actual_duplex = EndState::capture(transcript.integer_prover_transcript())
            .map_err(|_| device(BitzError::ScheduleReceipt))?;
        {
            let mut slot = self
                .strict_bigint
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if let Some(state) = slot.as_mut() {
                if state.invalidated
                    || state.proof != proof
                    || state.families != *checked.families()
                    || state.suite != checked.preprocessing().hash_suite()
                    || state.auxiliary.as_ref() != admitted.auxiliary()
                    || state.expected != admitted.expected_counts(checked.families())
                    || state.observed.arithmetic != 0
                    || state.duplex_token.as_ref() != Some(&actual_duplex)
                {
                    telemetry::decline("bitz.stale_binding", true);
                    state.invalidate();
                    return Err(device(BitzError::ScheduleReceipt));
                }
                return Ok(());
            }
        }
        let staged = self
            .strict_bigint_source
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if let Some(payloads) = staged {
            let native = payloads.fault.map(|fault| StrictNativeBinding {
                active: active_cycles,
                fault,
            });
            let ctx = self.context.clone();
            let source = payloads.source;
            let primary_tbl = payloads.primary;
            let secondary_tbl = payloads.secondary;
            let scatter: StrictScatter = Box::new(move |primary, secondary| {
                primary
                    .write_from_device(&ctx, source, &primary_tbl)
                    .map_err(BitzError::from)?;
                match (secondary, secondary_tbl.as_ref()) {
                    (Some(writer), Some(table)) => writer
                        .write_from_device(&ctx, source, table)
                        .map_err(BitzError::from),
                    (None, None) => Ok(()),
                    _ => Err(BitzError::Shape),
                }
            });
            let binding = StrictBigintBinding::from_checked(
                checked,
                proof,
                source,
                payloads.commit,
                actual_duplex,
                native,
                Some(scatter),
            )
            .map_err(device)?;
            self.install_strict_bigint(checked, binding)
                .map_err(device)?;
            return Ok(());
        }
        if admitted.has_live_arithmetic() {
            let geometry = admitted
                .placed_geometry()
                .ok_or_else(|| device(BitzError::Shape))?;
            let has_m = geometry.layout.has_m_blocks();
            let has_x = geometry.layout.bigint_blocks().next().is_some();
            let bigint_session = if has_x {
                self.resident_bigint_session(proof)
            } else {
                None
            };
            let has_expanded = !has_m
                || self
                    .expanded
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .as_ref()
                    .is_some_and(|e| e.belongs_to_proof(proof));
            if has_expanded && (!has_x || bigint_session.is_some()) {
                let layouts = self
                    .shape
                    .bitz_layouts_for(checked.families())
                    .ok_or_else(|| {
                        telemetry::decline("bitz.missing_placement", true);
                        device(MissingPlacement)
                    })?;
                let scratch = layouts.resident_pack_scratch().ok_or_else(|| {
                    telemetry::decline("bitz.missing_placement", true);
                    device(MissingPlacement)
                })?;
                let trace_rows_usize = 1_usize
                    .checked_shl(
                        u32::try_from(checked.log_T()).map_err(|_| device(BitzError::Shape))?,
                    )
                    .ok_or_else(|| device(BitzError::Shape))?;
                let trace_rows = trace_rows_usize as u64;
                let active_rows = active_cycles.min(trace_rows_usize);
                let (advice_bytes, primary_fields, secondary_fields) = layouts
                    .placed_payload_capacities(trace_rows)
                    .map_err(device)?;
                let (primary_slot, secondary_slot) = layouts.staged_payload_slots();
                let primary_slot = primary_slot.ok_or_else(|| device(BitzError::Shape))?;
                let primary_tbl = self
                    .context
                    .reserve(primary_slot, primary_fields)
                    .map_err(device)?;
                let secondary_tbl = match (secondary_slot, secondary_fields) {
                    (Some(slot), Some(fields)) => {
                        Some(self.context.reserve(slot, fields).map_err(device)?)
                    }
                    (None, None) => None,
                    _ => return Err(device(BitzError::Shape)),
                };
                let fault_slot = layouts
                    .fault_slot()
                    .ok_or_else(|| device(BitzError::Shape))?;
                let shared_fault = self.context.reserve(fault_slot, 1).map_err(device)?;
                self.context.zero_table(&shared_fault).map_err(device)?;
                if has_m {
                    let m_scratch = scratch.m.ok_or_else(|| {
                        telemetry::decline("bitz.missing_placement", true);
                        device(MissingPlacement)
                    })?;
                    let bytecode_rows = self
                        .shape
                        .router_layouts_for(checked.families())
                        .cycles
                        .as_ref()
                        .map(|c| c.program.rows())
                        .ok_or_else(|| {
                            telemetry::decline("bitz.missing_placement", true);
                            device(MissingPlacement)
                        })?;
                    if bytecode_rows.len() > m_scratch.max_bytecode_rows {
                        return Err(device(BitzError::Shape));
                    }
                    let expanded_guard =
                        self.expanded.lock().unwrap_or_else(PoisonError::into_inner);
                    let expanded = expanded_guard
                        .as_ref()
                        .filter(|e| e.belongs_to_proof(proof))
                        .ok_or_else(|| device(MissingPlacement))?;
                    let class_table_dev = if let Some(table) = &expanded.replay_classes {
                        table.clone()
                    } else {
                        let class_table = MClassTable::from_rows(bytecode_rows).map_err(device)?;
                        DeviceTable::from_host(
                            &self.context,
                            m_scratch.class_table,
                            class_table.as_slice(),
                        )
                        .map_err(device)?
                    };
                    let mut m_counts = [0u64; M_CLASSES];
                    for (op, block) in geometry.layout.m_blocks() {
                        m_counts[op as usize] = block.records;
                    }
                    let m_plan = MScatterPlan::new(
                        trace_rows_usize,
                        active_rows,
                        m_counts,
                        RawReaderMask::default(),
                    )
                    .and_then(|plan| plan.with_advice_offset(advice_bytes))
                    .map_err(device)?;
                    let tiles_dev = self
                        .context
                        .reserve(m_scratch.tiles, m_scratch.tile_words.max(1))
                        .map_err(device)?;
                    let status_dev = self
                        .context
                        .reserve(m_scratch.status, M_STATUS_WORDS)
                        .map_err(device)?;
                    let words = expanded.words();
                    let rs1 = words
                        .get(TraceLayout::rs1_value())
                        .ok_or_else(|| device(BitzError::Shape))?;
                    let rs2 = words
                        .get(TraceLayout::rs2_value())
                        .ok_or_else(|| device(BitzError::Shape))?;
                    let rd_pre = words
                        .get(TraceLayout::rd_pre_value())
                        .ok_or_else(|| device(BitzError::Shape))?;
                    let inc = words
                        .get(TraceLayout::inc_word())
                        .ok_or_else(|| device(BitzError::Shape))?;
                    m_plan
                        .launch_on_device(
                            &self.context,
                            &class_table_dev,
                            expanded.index(),
                            rs1,
                            rs2,
                            rd_pre,
                            inc,
                            &primary_tbl,
                            &tiles_dev,
                            &status_dev,
                            &shared_fault,
                        )
                        .map_err(device)?;
                }
                if has_x {
                    let x_scratch = scratch.x.ok_or_else(|| {
                        telemetry::decline("bitz.missing_placement", true);
                        device(MissingPlacement)
                    })?;
                    let bigint = bigint_session.as_ref().ok_or_else(|| {
                        telemetry::decline("bitz.missing_placement", true);
                        device(MissingPlacement)
                    })?;
                    bigint.verify_views().map_err(device)?;
                    let mut x_counts = [0u64; BIGINT_CLASSES];
                    for (class, block) in geometry.layout.bigint_blocks() {
                        x_counts[class.ordinal()] = block.records;
                    }
                    let x_plan = XIngressPlan::for_cut(trace_rows, active_rows as u64, x_counts)
                        .map_err(device)?;
                    let views = bigint.views();
                    let mut streams = Vec::with_capacity(views.len());
                    for view in &views {
                        let old_words = view.old().ok_or_else(|| device(MissingPlacement))?;
                        let old_stride = match view.flavour().operation() {
                            BigintOperation::MulMod => 12,
                            BigintOperation::InvMod => 8,
                        };
                        streams.push(DeviceBigintStream {
                            cls: u32::try_from(view.ordinal())
                                .map_err(|_| device(BitzError::Shape))?,
                            old_stride,
                            headers: view.headers(),
                            old_words,
                            deltas: view.deltas(),
                        });
                    }
                    let x_dst = if has_m {
                        secondary_tbl
                            .as_ref()
                            .ok_or_else(|| device(BitzError::Shape))?
                    } else {
                        &primary_tbl
                    };
                    let events_dev = self
                        .context
                        .reserve(x_scratch.events, x_scratch.events_words.max(1))
                        .map_err(device)?;
                    let port_side_dev = self
                        .context
                        .reserve(x_scratch.port_side, x_scratch.port_side_words.max(1))
                        .map_err(device)?;
                    let tiles_dev = self
                        .context
                        .reserve(x_scratch.tile_counts, x_scratch.tile_words.max(1))
                        .map_err(device)?;
                    x_plan
                        .launch_on_device(
                            &self.context,
                            &streams,
                            &events_dev,
                            x_dst,
                            &port_side_dev,
                            &tiles_dev,
                            &shared_fault,
                        )
                        .map_err(device)?;
                }
                let generation = self.resident_session_binding().active_generation.max(1);
                let source = CompactSource {
                    epoch: generation,
                    source_id: generation,
                    trace_rows,
                };
                let commit = CheckedCommitShape::trace(
                    BitsGeometry {
                        log_rows: checked.families().placement().log_rows(),
                    },
                    ParameterSet::default(),
                    checked.trace_opening(),
                )
                .map_err(|_| device(BitzError::Shape))?
                .with_hash_suite(checked.preprocessing().hash_suite());
                let native = if has_m {
                    Some(StrictNativeBinding {
                        active: active_cycles,
                        fault: shared_fault,
                    })
                } else {
                    None
                };
                let ctx = self.context.clone();
                let scatter: StrictScatter = Box::new(move |primary, secondary| {
                    primary
                        .write_from_device(&ctx, source, &primary_tbl)
                        .map_err(BitzError::from)?;
                    match (secondary, secondary_tbl.as_ref()) {
                        (Some(writer), Some(table)) => writer
                            .write_from_device(&ctx, source, table)
                            .map_err(BitzError::from),
                        (None, None) => Ok(()),
                        _ => Err(BitzError::Shape),
                    }
                });
                let binding = StrictBigintBinding::from_checked(
                    checked,
                    proof,
                    source,
                    commit,
                    actual_duplex,
                    native,
                    Some(scatter),
                )
                .map_err(device)?;
                self.install_strict_bigint(checked, binding)
                    .map_err(device)?;
                return Ok(());
            }
        }
        if self.shape.requires_device() && admitted.has_live_arithmetic() {
            telemetry::decline("bitz.missing_placement", true);
            return Err(device(MissingPlacement));
        }
        Ok(())
    }

    /// Installs a private one-use strict Xbigint binding for one proof.
    /// Rejects mismatched WHIR close geometry, missing/mismatched placed
    /// arithmetic or family reduction layouts, mismatched mixed M+X native
    /// inputs, or an already-active binding.
    pub(crate) fn install_strict_bigint(
        &self,
        checked: &CheckedInputs<'_, impl BitsCommitmentScheme>,
        binding: StrictBigintBinding,
    ) -> Result<(), BitzError> {
        let admitted = AdmittedArithmetic::from_checked(checked)?;
        let route = derive_registration_route(checked)?;
        let has_m_blocks = admitted.layout().is_some_and(IntegerLayout::has_m_blocks);
        if binding.families != *checked.families()
            || binding.route != route
            || binding.suite != checked.preprocessing().hash_suite()
            || binding.auxiliary.as_ref() != admitted.auxiliary()
            || binding.expected != admitted.expected_counts(checked.families())
            || has_m_blocks != binding.native.is_some()
            || binding
                .native
                .as_ref()
                .is_some_and(|n| !n.fault.ctx.same_context(&self.context) || n.fault.len() != 1)
        {
            return Err(BitzError::Shape);
        }
        check_whir_close(checked, &admitted, &binding.commit, self.shape)?;
        let layouts = self.shape.bitz_layouts_for(&binding.families);
        match (admitted.placed_geometry(), layouts) {
            (Some(geometry), Some(layouts)) => {
                if !layouts.admits_placed(&geometry) {
                    return Err(BitzError::Shape);
                }
            }
            (None, None) => {}
            _ => return Err(BitzError::Shape),
        }
        let cycles = self
            .shape
            .reduce_layouts_for(&binding.families)
            .cycles
            .as_ref();
        if binding.families.has_live_records() {
            let cycles = cycles.ok_or(BitzError::Shape)?;
            if !cycles.admits(binding.families.layout(), binding.families.log_T(), true) {
                return Err(BitzError::Shape);
            }
        } else if let Some(cycles) = cycles {
            if !cycles.admits(binding.families.layout(), binding.families.log_T(), false) {
                return Err(BitzError::Shape);
            }
        }
        let mut slot = self
            .strict_bigint
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if slot.is_some() {
            return Err(BitzError::Declared);
        }
        *slot = Some(StrictBigintState {
            proof: binding.proof,
            source: binding.source,
            suite: binding.suite,
            families: binding.families,
            route: binding.route,
            prior_cursor: None,
            commit: binding.commit,
            auxiliary: binding.auxiliary,
            expected: binding.expected,
            observed: StrictCompletionCounts::default(),
            duplex_token: Some(binding.duplex_token),
            native: binding.native,
            scatter: binding.scatter,
            invalidated: false,
        });
        Ok(())
    }

    /// Consumes and invalidates any active strict Xbigint binding and drops
    /// pending placed leases after a failure.
    pub(crate) fn invalidate_strict_bigint(&self) {
        if let Some(state) = self
            .strict_bigint
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_mut()
        {
            state.invalidate();
        }
        drop(
            self.strict_bigint_source
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take(),
        );
        drop(
            self.placed_sparse
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take(),
        );
        drop(
            self.placed_carry
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take(),
        );
    }

    pub(in crate::backend) fn has_strict_bigint(&self) -> bool {
        self.strict_bigint
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_some()
    }

    /// Dispatches resident Xbigint (or mixed M+X) arithmetic through the
    /// installed one-use strict binding. Returns `NotInstalled` when no strict
    /// binding is installed; any error or mismatch invalidates the binding and
    /// fails closed before CPU dispatch.
    pub(in crate::backend) fn prove_strict_bigint<
        S: BitsCommitmentScheme,
        T: PreparedTranscript,
    >(
        &self,
        checked: &CheckedInputs<'_, S>,
        admitted: &AdmittedArithmetic<'_>,
        transcript: &mut T,
        keccak: Option<&mut (dyn SharedKeccakDriver + '_)>,
        vectors: Option<&mut VectorProver>,
        wire: &mut Output,
    ) -> Result<StrictDispatch, BinaryJoltProverError> {
        let mut slot = self
            .strict_bigint
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let Some(state) = slot.as_mut() else {
            return Ok(StrictDispatch::NotInstalled);
        };
        let reject = |state: &mut StrictBigintState, err: BitzError| {
            state.invalidate();
            Err(device(err))
        };
        if state.invalidated
            || state.families != *checked.families()
            || state.suite != checked.preprocessing().hash_suite()
            || state.auxiliary.as_ref() != admitted.auxiliary()
            || state.expected != admitted.expected_counts(checked.families())
            || state.observed.arithmetic != 0
        {
            telemetry::decline("bitz.stale_binding", true);
            return reject(state, BitzError::ScheduleReceipt);
        }
        let Some(expected_duplex) = state.duplex_token.take() else {
            telemetry::decline("bitz.stale_binding", true);
            return reject(state, BitzError::ScheduleReceipt);
        };
        let actual_duplex = EndState::capture(transcript.integer_prover_transcript())
            .map_err(|_| device(BitzError::ScheduleReceipt))?;
        if actual_duplex != expected_duplex {
            telemetry::decline("bitz.stale_binding", true);
            return reject(state, BitzError::ScheduleReceipt);
        }
        let shared = matches!(state.route, RegistrationRoute::SharedKeccak { .. });
        if shared != keccak.is_some() {
            return reject(state, BitzError::ScheduleReceipt);
        }
        let Some(geometry) = admitted.placed_geometry() else {
            // Configured empty X with empty M: no arithmetic, no fake bridge.
            if shared || state.expected.arithmetic != 0 {
                return reject(state, BitzError::Shape);
            }
            return Ok(StrictDispatch::Completed(Box::new(IntegerRun::empty())));
        };
        let Some(layouts) = self.shape.bitz_layouts_for(checked.families()) else {
            telemetry::decline("bitz.missing_placement", true);
            return reject(state, device_error(MissingPlacement));
        };
        if !layouts.admits_placed(&geometry) {
            return reject(state, BitzError::Shape);
        }
        let proof = state.proof;
        let source = state.source;
        let native_binding = state.native.take();
        if geometry.layout.has_m_blocks() != native_binding.is_some() {
            telemetry::decline("bitz.missing_placement", true);
            return reject(state, device_error(MissingPlacement));
        }
        let Some(mut scatter) = state.scatter.take() else {
            telemetry::decline("bitz.missing_placement", true);
            return reject(state, device_error(MissingPlacement));
        };
        drop(slot);

        #[cfg(not(any(feature = "cuda", all(test, feature = "test-utils"))))]
        let _ = (&keccak, &vectors);
        #[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
        let mut receipt = None;
        #[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
        let result = {
            let keccak = keccak.map(|driver| Shared {
                session: self,
                driver,
                receipt: &mut receipt,
            });
            let expanded_guard = if geometry.layout.has_m_blocks() {
                Some(self.expanded.lock().unwrap_or_else(PoisonError::into_inner))
            } else {
                None
            };
            let native = match (native_binding.as_ref(), expanded_guard.as_ref()) {
                (Some(native_binding), Some(guard)) => {
                    let Some(trace) = guard.as_ref().filter(|trace| trace.belongs_to_proof(proof))
                    else {
                        drop(expanded_guard);
                        self.invalidate_strict_bigint();
                        telemetry::decline("bitz.missing_expansion", true);
                        return Err(device(BitzError::Shape));
                    };
                    let Some(placement) = checked.families().integer_placement() else {
                        drop(expanded_guard);
                        self.invalidate_strict_bigint();
                        return Err(device(BitzError::Shape));
                    };
                    Some((
                        self,
                        ScatterRows {
                            trace,
                            proof,
                            placement,
                            source,
                            active: native_binding.active,
                            fault: &native_binding.fault,
                        },
                        geometry,
                    ))
                }
                (None, None) => None,
                _ => {
                    drop(expanded_guard);
                    self.invalidate_strict_bigint();
                    return Err(device(BitzError::Shape));
                }
            };
            let mut run_scatter = forward_scatter(&mut scatter);
            #[cfg(feature = "cuda")]
            let res = layouts.submit_placed(
                &self.context,
                Some(SubmitInput {
                    source,
                    native,
                    transcript: transcript.integer_prover_transcript(),
                    scatter: &mut run_scatter,
                    keccak,
                    vectors,
                    wire,
                }),
            );
            #[cfg(all(not(feature = "cuda"), test, feature = "test-utils"))]
            let res = layouts.submit_placed_host(
                &self.context,
                source,
                native,
                transcript.integer_prover_transcript(),
                &mut run_scatter,
                keccak,
                vectors,
                wire,
            );
            drop(expanded_guard);
            res.and_then(|run| {
                if shared != receipt.is_some() {
                    return Err(device(BitzError::ScheduleReceipt));
                }
                Ok(run)
            })
        };
        #[cfg(all(not(feature = "cuda"), not(all(test, feature = "test-utils"))))]
        let result: Result<IntegerRun, BinaryJoltProverError> = {
            let _ = (
                proof,
                source,
                layouts,
                native_binding,
                &mut scatter,
                keccak,
                wire,
            );
            telemetry::decline("bitz.missing_placement", true);
            Err(device(MissingPlacement))
        };

        let run = match result {
            Ok(run) => run,
            Err(error) => {
                self.invalidate_strict_bigint();
                return Err(error);
            }
        };
        if let Err(error) = run.validate_front(admitted.plan(), admitted.auxiliary()) {
            self.invalidate_strict_bigint();
            return Err(error);
        }
        let mut slot = self
            .strict_bigint
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let Some(state) = slot.as_mut() else {
            return Err(device(BitzError::ScheduleReceipt));
        };
        if state.invalidated || state.proof != proof || state.source != source {
            return Err(device(BitzError::ScheduleReceipt));
        }
        state.observed.arithmetic += 1;
        state.observed.auxiliary_commit += usize::from(admitted.has_auxiliary());
        let _ = self.bitz_runs.fetch_add(1, Ordering::Relaxed);
        drop(slot);
        self.note_front_completion();
        #[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
        if let Some(receipt) = receipt {
            self.note_shared_ticks_completion(receipt);
        }
        if !checked.families().has_bigint_records() {
            self.note_bridge_absent();
        }
        Ok(StrictDispatch::Completed(Box::new(run)))
    }

    /// Binds a deferred mixed M+X resident sparse prologue after X registration
    /// completes and before `ArithmeticFronts::verify_outer` / `outer`.
    pub(in crate::backend) fn bind_deferred_placed_outer<
        S: BitsCommitmentScheme,
        T: PreparedTranscript,
    >(
        &self,
        checked: &CheckedInputs<'_, S>,
        run: IntegerRun,
        transcript: &mut T,
    ) -> Result<IntegerRun, BinaryJoltProverError> {
        {
            let mut slot = self
                .strict_bigint
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if let Some(state) = slot.as_mut() {
                if state.invalidated
                    || state.families != *checked.families()
                    || state.observed.arithmetic != state.expected.arithmetic
                    || state.observed.registration != state.expected.registration
                {
                    state.invalidate();
                    return Err(device(BitzError::ScheduleReceipt));
                }
            }
        }
        if run.placed_outer().is_some() {
            return Ok(run);
        }
        let joint = self
            .placed_sparse
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_ref()
            .and_then(|lease| lease.writer.clone());
        let Some(joint) = joint else {
            return Ok(run);
        };
        let admitted = AdmittedArithmetic::from_checked(checked).map_err(device)?;
        let Some(prepared) = admitted.placed_geometry() else {
            self.invalidate_strict_bigint();
            return Err(device(BitzError::Shape));
        };
        let Some(layouts) = self.shape.bitz_layouts_for(checked.families()) else {
            self.invalidate_strict_bigint();
            return Err(device(BitzError::Shape));
        };
        if !layouts.admits_placed(&prepared) {
            self.invalidate_strict_bigint();
            return Err(device(BitzError::Shape));
        }
        #[cfg(feature = "cuda")]
        {
            joint
                .bind(
                    &self.context,
                    run,
                    prepared,
                    transcript,
                    layouts.auxiliary_reduction(),
                    &layouts.sparse,
                )
                .map_err(|error| {
                    self.invalidate_strict_bigint();
                    device(error)
                })
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (joint, prepared, layouts, transcript);
            Ok(run)
        }
    }

    #[cfg(not(target_os = "zkvm"))]
    pub(in crate::backend) fn prove_strict_bigint_with_keccak<
        S: BitsCommitmentScheme,
        T: PreparedTranscript,
    >(
        &self,
        checked: &CheckedInputs<'_, S>,
        admitted: &AdmittedArithmetic<'_>,
        transcript: &mut T,
        mut keccak: Option<&mut dyn SharedKeccakDriver>,
        vectors: Option<&mut VectorProver>,
        wire: &mut Output,
    ) -> Result<IntegerRun, BinaryJoltProverError> {
        if let Some(driver) = keccak.as_deref() {
            let chains = driver.plan();
            if chains.has_shared_ticks() {
                let plan = admitted.plan().ok_or_else(|| device(BitzError::Shape))?;
                let front = Front {
                    mixed: checked.families().keccak_ports().len() > 1,
                    registration: checked.families().has_bigint_records(),
                };
                let _ = JointPlan::lower(chains, &plan.schedule.levels, front, 0, false)
                    .map_err(device)?;
            }
        }
        let shared = keccak
            .as_deref()
            .is_some_and(|driver| driver.plan().has_shared_ticks());
        let run = {
            let driver_opt: Option<&mut (dyn SharedKeccakDriver + '_)> =
                if shared { keccak.as_deref_mut() } else { None };
            let mut exec =
                |session: &CudaSession<'_>,
                 driver_opt: Option<&mut (dyn SharedKeccakDriver + '_)>,
                 vectors: Option<&mut VectorProver>| match session
                    .prove_strict_bigint(checked, admitted, transcript, driver_opt, vectors, wire)?
                {
                    StrictDispatch::Completed(run) => Ok(*run),
                    StrictDispatch::NotInstalled => Err(device(BitzError::ScheduleReceipt)),
                };
            if admitted.has_live_arithmetic() {
                if self.binding.is_some() {
                    self.track(Stage::Bitz, || exec(self, driver_opt, vectors))
                } else {
                    let proof = self.for_proof(checked)?;
                    proof.track(Stage::Bitz, || exec(&proof, driver_opt, vectors))
                }
            } else {
                exec(self, driver_opt, vectors)
            }
        }?;
        if let Some(driver) = keccak {
            if !shared {
                while driver.layer() < driver.depth() {
                    if let Err(step_err) =
                        driver.prove_layer(transcript.integer_prover_transcript())
                    {
                        self.invalidate_strict_bigint();
                        return Err(step_err);
                    }
                }
            }
            if driver.layer() != driver.depth() {
                self.invalidate_strict_bigint();
                return Err(device(BitzError::ScheduleReceipt));
            }
        }
        Ok(run)
    }

    /// Dispatches resident bigint arithmetic through `ProvingBackend`.
    /// When a strict binding is active, arithmetic executes exclusively through
    /// the placed device path (`prove_strict_bigint`) under `Stage::Bitz`
    /// tracking so BitZ telemetry and completion counts reflect real device work.
    pub(in crate::backend) fn prove_strict_bigint_resident<
        S: BitsCommitmentScheme,
        T: PreparedTranscript,
    >(
        &self,
        checked: &CheckedInputs<'_, S>,
        bridge: &dyn ResidentBigintBridge,
        transcript: &mut T,
        vectors: &mut VectorProver,
        #[cfg(not(target_os = "zkvm"))] keccak: Option<&mut dyn SharedKeccakDriver>,
        wire: &mut Output,
    ) -> Result<IntegerRun, BinaryJoltProverError> {
        let admitted = AdmittedArithmetic::from_checked(checked).map_err(device)?;
        if self.has_strict_bigint() {
            #[cfg(not(target_os = "zkvm"))]
            {
                return self.prove_strict_bigint_with_keccak(
                    checked,
                    &admitted,
                    transcript,
                    keccak,
                    Some(vectors),
                    wire,
                );
            }
            #[cfg(target_os = "zkvm")]
            {
                let mut dispatch = |session: &CudaSession<'_>| match session.prove_strict_bigint(
                    checked,
                    &admitted,
                    transcript,
                    None,
                    Some(vectors),
                    wire,
                )? {
                    StrictDispatch::Completed(run) => Ok(*run),
                    StrictDispatch::NotInstalled => Err(device(BitzError::ScheduleReceipt)),
                };
                return if admitted.has_live_arithmetic() {
                    if self.binding.is_some() {
                        self.track(Stage::Bitz, || dispatch(self))
                    } else {
                        let proof = self.for_proof(checked)?;
                        proof.track(Stage::Bitz, || dispatch(&proof))
                    }
                } else {
                    dispatch(self)
                };
            }
        }
        if self.is_strict() {
            telemetry::decline("bitz.missing_placement", true);
            return Err(device(MissingPlacement));
        }
        CpuBackend.prove_bigint_resident(
            checked,
            bridge,
            transcript,
            vectors,
            #[cfg(not(target_os = "zkvm"))]
            keccak,
            wire,
        )
    }

    /// Production hook wired from `BigintSchedule::prepare` on `SharedKeccak`
    /// routes to record the observed K6 split cursor advance before X registration.
    pub(in crate::backend) fn record_strict_shared_keccak_split<S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
        vector_draws: usize,
        proof_fields: usize,
    ) -> Result<(), BinaryJoltProverError> {
        let mut slot = self
            .strict_bigint
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let Some(state) = slot.as_mut() else {
            return Ok(());
        };
        if state.invalidated
            || state.families != *checked.families()
            || !matches!(state.route, RegistrationRoute::SharedKeccak { .. })
            || state.prior_cursor.is_some()
            || state.observed.registration != 0
        {
            state.invalidate();
            return Err(device(BitzError::ScheduleReceipt));
        }
        state.prior_cursor = Some(KeccakCursorAdvance {
            vector_draws,
            proof_fields,
        });
        Ok(())
    }

    /// Runs resident Xbigint registration through the `ProvingBackend` dispatcher
    /// and validates independent receipt provenance (`proof`, `generation`,
    /// `vector_start`, `proof_start..proof_end`), live phase draw ranges,
    /// transcript advance, and gather membership counts against the active proof binding.
    pub(in crate::backend) fn register_strict_bigint_resident<
        S: BitsCommitmentScheme,
        T: PreparedTranscript,
    >(
        &self,
        checked: &CheckedInputs<'_, S>,
        bridge: &dyn ResidentBigintBridge,
        normalized: &NormalizedLeaves,
        transcript: &mut T,
        vectors: &mut VectorProver,
    ) -> Result<Box<dyn ResidentBigintRun>, BinaryJoltProverError> {
        let active_meta = {
            let mut slot = self
                .strict_bigint
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if let Some(state) = slot.as_mut() {
                let fail = |state: &mut StrictBigintState, err: BitzError| {
                    state.invalidate();
                    Err(device(err))
                };
                if state.invalidated
                    || state.families != *checked.families()
                    || state.observed.arithmetic != state.expected.arithmetic
                    || state.expected.registration == 0
                    || state.observed.registration != 0
                {
                    return fail(state, BitzError::ScheduleReceipt);
                }
                Some((
                    state.proof,
                    state.source.epoch,
                    state.route,
                    state.prior_cursor,
                ))
            } else {
                None
            }
        };
        let vector_start = vectors.drawn_elements();
        let phases_before = vectors.completed_phases().len();
        let transcript_before = EndState::capture(transcript.integer_prover_transcript())
            .map_err(|_| device(BitzError::ScheduleReceipt))?;
        if let Some((proof, generation, route, prior_cursor)) = active_meta {
            let resident_session = self
                .resident_bigint
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clone();
            if let Some(resident_session) = resident_session.filter(|s| s.proof() == proof) {
                let placement = checked
                    .families()
                    .bigint_placement()
                    .ok_or_else(|| device(BitzError::ScheduleReceipt))?;
                let cut = checked
                    .continuation()
                    .map_or(0, |header| u64::from(header.index()));
                let mut gate = RegistrationGate::new(
                    proof,
                    cut,
                    generation,
                    route,
                    Some(placement),
                    &normalized.bigint_native,
                )
                .map_err(device)?;
                let token = match route {
                    RegistrationRoute::SharedKeccak { .. } => {
                        let advance =
                            prior_cursor.ok_or_else(|| device(BitzError::ScheduleReceipt))?;
                        let split = KeccakSplitReceipt {
                            proof,
                            cut,
                            generation,
                            split_digest: [0; 32],
                            proof_range: 0..advance.proof_fields,
                            vector_draws: advance.vector_draws,
                            poisoned: false,
                        };
                        gate.issue_after_observed_keccak_split(
                            transcript.integer_prover_transcript(),
                            vector_start,
                            split,
                            None,
                        )
                        .map_err(device)?
                    }
                    RegistrationRoute::StandaloneKeccak { .. }
                    | RegistrationRoute::BigintOnly { .. } => gate
                        .issue_after_normalize(
                            transcript.integer_prover_transcript(),
                            vector_start,
                            0,
                            None,
                        )
                        .map_err(device)?,
                };
                resident_session
                    .arm_registration(gate, token)
                    .map_err(device)?;
            }
        }
        let active_proof = active_meta.map(|(proof, _, _, _)| proof);
        let run = match bridge.register(
            checked.families(),
            normalized,
            transcript.integer_prover_transcript(),
            vectors,
        ) {
            Ok(run) => run,
            Err(error) => {
                self.invalidate_strict_bigint();
                return Err(error);
            }
        };
        if let Some(expected_proof) = active_proof {
            let placement = checked
                .families()
                .bigint_placement()
                .ok_or_else(|| device(BitzError::ScheduleReceipt))?;
            let new_phases = vectors
                .completed_phases()
                .get(phases_before..)
                .unwrap_or(&[]);
            let [phase] = new_phases else {
                self.invalidate_strict_bigint();
                return Err(device(BitzError::ScheduleReceipt));
            };
            if phase.site() != PhaseSite::BigintRegistration {
                self.invalidate_strict_bigint();
                return Err(device(BitzError::ScheduleReceipt));
            }
            let mut groups = phase.groups().iter();
            let mut observed_cursor = vector_start;
            let mut observed_draw_ranges = Vec::with_capacity(placement.classes().len());
            for class in placement.classes() {
                let len = if log_class_records(class) == 0 {
                    0
                } else {
                    let Some(group) = groups.next() else {
                        self.invalidate_strict_bigint();
                        return Err(device(BitzError::ScheduleReceipt));
                    };
                    group.len()
                };
                observed_draw_ranges.push(ClassDrawRange {
                    ordinal: class.ordinal(),
                    start: observed_cursor,
                    len,
                });
                let Some(next) = observed_cursor.checked_add(len) else {
                    self.invalidate_strict_bigint();
                    return Err(device(BitzError::ScheduleReceipt));
                };
                observed_cursor = next;
            }
            if groups.next().is_some() {
                self.invalidate_strict_bigint();
                return Err(device(BitzError::ScheduleReceipt));
            }
            let transcript_after = EndState::capture(transcript.integer_prover_transcript())
                .map_err(|_| device(BitzError::ScheduleReceipt))?;
            let observed_membership_fields: usize = run
                .registered()
                .gathers()
                .iter()
                .filter(|g| {
                    matches!(
                        g.source,
                        SourceId::GlobalTag | SourceId::Advice | SourceId::Imm
                    )
                })
                .map(|g| g.weights.len())
                .sum();
            let Some(observed) = run.registration_provenance() else {
                self.invalidate_strict_bigint();
                return Err(device(BitzError::ScheduleReceipt));
            };
            if observed.vector_start != vector_start
                || observed.proof_start.checked_add(observed_membership_fields)
                    != Some(observed.proof_end)
                || vectors.drawn_elements() != observed_cursor
                || transcript_after == transcript_before
            {
                self.invalidate_strict_bigint();
                return Err(device(BitzError::ScheduleReceipt));
            }
            self.record_strict_registration_checked(
                expected_proof,
                observed.proof,
                observed.generation,
                observed.vector_start,
                &observed_draw_ranges,
                observed.proof_start..observed.proof_end,
                run.registered().gathers().len(),
            )
            .map_err(device)?;
        }
        Ok(run)
    }

    /// Records a completed `BigintRegistrationReceipt` bound to its
    /// originating proof handle, generation (`source.epoch`), route-derived
    /// contiguous draw ranges, and exact membership field span.
    #[cfg_attr(
        not(all(test, feature = "test-utils", not(feature = "cuda"))),
        expect(dead_code, reason = "I3/I4/T2 strict registration seam")
    )]
    pub(crate) fn record_strict_bigint_registration(
        &self,
        proof: ProofScope,
        receipt: &BigintRegistrationReceipt,
    ) -> Result<(), BitzError> {
        self.record_strict_registration_checked(
            proof,
            receipt.proof,
            receipt.generation,
            receipt.vector_start,
            &receipt.draw_ranges,
            receipt.proof_range.clone(),
            receipt.registered.gathers().len(),
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "shared strict registration provenance check for receipts and live resident runs"
    )]
    fn record_strict_registration_checked(
        &self,
        proof: ProofScope,
        receipt_proof: ProofScope,
        generation: u64,
        vector_start: usize,
        draw_ranges: &[ClassDrawRange],
        proof_range: Range<usize>,
        gather_count: usize,
    ) -> Result<(), BitzError> {
        let mut slot = self
            .strict_bigint
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let state = slot
            .as_mut()
            .ok_or_else(|| device_error(MissingPlacement))?;
        let Some(placement) = state.families.bigint_placement() else {
            state.invalidate();
            return Err(BitzError::ScheduleReceipt);
        };
        let Ok((expected_vector_start, expected_proof_start)) =
            state.expected_registration_starts()
        else {
            state.invalidate();
            return Err(BitzError::ScheduleReceipt);
        };
        let expected = expected_draw_ranges(placement, expected_vector_start);
        let ranges_match = expected.is_ok_and(|(ranges, _, fields)| {
            vector_start == expected_vector_start
                && draw_ranges == ranges.as_slice()
                && expected_proof_start
                    .checked_add(fields)
                    .is_some_and(|end| proof_range == (expected_proof_start..end))
        });
        if state.invalidated
            || state.proof != proof
            || receipt_proof != state.proof
            || generation != state.source.epoch
            || state.expected.registration == 0
            || state.observed.registration != 0
            || !ranges_match
            || gather_count == 0
        {
            state.invalidate();
            return Err(BitzError::ScheduleReceipt);
        }
        state.observed.registration += 1;
        drop(slot);
        self.note_bridge_registered();
        Ok(())
    }

    /// Records a completed packed family reduction terminal bound to
    /// the active proof handle.
    pub(in crate::backend) fn record_strict_bigint_family_reduction(
        &self,
        proof: ProofScope,
    ) -> Result<(), BitzError> {
        let mut slot = self
            .strict_bigint
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let Some(state) = slot.as_mut() else {
            return Ok(());
        };
        if state.invalidated
            || state.proof != proof
            || state.observed.family_reduction >= state.expected.family_reduction
        {
            state.invalidate();
            return Err(BitzError::ScheduleReceipt);
        }
        state.observed.family_reduction += 1;
        Ok(())
    }

    /// Checks that an auxiliary WHIR opening matches the installed binding's
    /// admitted `AuxSource` and commit state before mutating the transcript.
    pub(in crate::backend) fn check_strict_bigint_auxiliary_open(
        &self,
        source: &AuxSource,
    ) -> Result<(), BitzError> {
        let mut slot = self
            .strict_bigint
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let Some(state) = slot.as_mut() else {
            return Ok(());
        };
        if state.invalidated
            || state.auxiliary.as_ref() != Some(source)
            || state.observed.auxiliary_commit == 0
            || state.observed.auxiliary_open >= state.expected.auxiliary_open
        {
            state.invalidate();
            return Err(BitzError::ScheduleReceipt);
        }
        Ok(())
    }

    /// Validates and records a completed resident auxiliary WHIR opening.
    pub(in crate::backend) fn record_strict_bigint_auxiliary_open(
        &self,
        source: &AuxSource,
    ) -> Result<(), BitzError> {
        let mut slot = self
            .strict_bigint
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let Some(state) = slot.as_mut() else {
            return Ok(());
        };
        if state.invalidated
            || state.auxiliary.as_ref() != Some(source)
            || state.observed.auxiliary_commit == 0
            || state.observed.auxiliary_open >= state.expected.auxiliary_open
        {
            state.invalidate();
            return Err(BitzError::ScheduleReceipt);
        }
        state.observed.auxiliary_open += 1;
        Ok(())
    }

    /// Verifies that a trace WHIR commitment matches the installed strict
    /// binding's checked commit shape and suite.
    pub(in crate::backend) fn check_strict_bigint_commit_shape(
        &self,
        shape: Option<&CheckedCommitShape>,
    ) -> Result<(), BitzError> {
        let mut slot = self
            .strict_bigint
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let Some(state) = slot.as_mut() else {
            return Ok(());
        };
        if state.invalidated
            || !shape.is_some_and(|actual| commit_shape_matches(&state.commit, actual))
        {
            state.invalidate();
            return Err(BitzError::ScheduleReceipt);
        }
        Ok(())
    }

    /// Checks that a resident trace WHIR opening belongs to the exact
    /// installed proof handle and checked commit shape before mutating the
    /// transcript.
    pub(in crate::backend) fn check_strict_bigint_whir_close(
        &self,
        shape: Option<&CheckedCommitShape>,
        scope: Option<ProofScope>,
    ) -> Result<(), BitzError> {
        let mut slot = self
            .strict_bigint
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let Some(state) = slot.as_mut() else {
            return Ok(());
        };
        if state.invalidated
            || scope != Some(state.proof)
            || !shape.is_some_and(|actual| commit_shape_matches(&state.commit, actual))
            || state.observed.whir_close >= state.expected.whir_close
        {
            state.invalidate();
            return Err(BitzError::ScheduleReceipt);
        }
        Ok(())
    }

    /// Records a completed resident trace WHIR close bound to the
    /// active proof handle.
    pub(in crate::backend) fn record_strict_bigint_whir_close(
        &self,
        scope: Option<ProofScope>,
    ) -> Result<(), BitzError> {
        let mut slot = self
            .strict_bigint
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let Some(state) = slot.as_mut() else {
            return Ok(());
        };
        if state.invalidated
            || scope != Some(state.proof)
            || state.observed.whir_close >= state.expected.whir_close
        {
            state.invalidate();
            return Err(BitzError::ScheduleReceipt);
        }
        state.observed.whir_close += 1;
        Ok(())
    }

    /// Validates exact completion counts across arithmetic, auxiliary WHIR,
    /// Xbigint registration, packed family reduction, and WHIR close, then
    /// retires the binding.
    #[cfg_attr(
        not(all(test, feature = "test-utils", not(feature = "cuda"))),
        expect(
            dead_code,
            reason = "direct test wrapper over finish_strict_bigint_slot"
        )
    )]
    pub(crate) fn finish_strict_bigint(
        &self,
        proof: ProofScope,
    ) -> Result<StrictCompletionCounts, BitzError> {
        finish_strict_bigint_slot(&self.strict_bigint, proof)
    }
}

/// Invalidates an active strict Xbigint state slot in place (shared by
/// `open_tracked` late-failure cleanup and `CudaSession::invalidate_strict_bigint`).
pub(in crate::backend) fn invalidate_strict_bigint_slot(slot: &Mutex<Option<StrictBigintState>>) {
    if let Some(state) = slot.lock().unwrap_or_else(PoisonError::into_inner).as_mut() {
        state.invalidate();
    }
}

/// Single-owner strict Xbigint completion check invoked by `open_tracked` in
/// `backend/history.rs` after all openings complete, retiring the one-use binding.
pub(in crate::backend) fn finish_strict_bigint_slot(
    slot: &Mutex<Option<StrictBigintState>>,
    proof: ProofScope,
) -> Result<StrictCompletionCounts, BitzError> {
    let state = slot
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .take()
        .ok_or_else(|| device_error(MissingPlacement))?;
    if state.invalidated || state.proof != proof {
        return Err(BitzError::ScheduleReceipt);
    }
    if state.expected.arithmetic != 0 && state.duplex_token.is_some() {
        return Err(BitzError::ScheduleReceipt);
    }
    state.observed.check_complete(&state.expected)?;
    Ok(state.observed)
}

#[cfg(all(test, feature = "test-utils", not(feature = "cuda")))]
mod tests;
