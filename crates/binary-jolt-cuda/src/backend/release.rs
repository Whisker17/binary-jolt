//! Lane I4 strict release front activation, single proof writer enforcement,
//! positive device completion tracking, `reduce_family` close verification,
//! and resident WHIR (`S0.2b`) close orchestration.

use std::collections::BTreeSet;
use std::sync::PoisonError;

use binary_jolt_prover::bitz::front::IntegerRun;
use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_prover::prover::{FrontTicket, FrontTicketKey, ResidentRowHandle};
use binary_jolt_verifier::bitz::auxiliary::AuxSource;
use binary_jolt_verifier::bitz::plan::BitzPlan;
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::statement::{CheckedInputs, FamilyDescriptor};
use binary_jolt_verifier::whir::wire::WhirCommitment;

#[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
use super::bitz::shared::Completed;
use super::bitz::{
    AbsenceReceipt, AdmittedArithmetic, BridgeExit, Front, JointPlan, RegistrationReceipt,
};
use super::front::commit::ResidentTraceLease;
use super::front::setup::{
    ArithmeticRanges, ArithmeticRoute, ByteRange, ComposeHandoff, EventId, FrontError,
    IssuedFrontSpec, MainOpenReceipt, OutcomeViews, ProofRanges, RawArithmeticSpec, RawAuxSpec,
    RawLease, ResidentFront, ResidentFrontAdapter,
};
use super::{device, CudaSession};
use crate::device::telemetry;
use crate::device::whir::FoldedWhirError;
use crate::CapabilityMiss;

/// Positive device completion counters recorded for one strict release generation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StrictReleaseCompletions {
    pub generation: u64,
    pub front: usize,
    pub shared_ticks: usize,
    /// Synchronized device endpoints in completed shared reductions.
    pub keccak_layers: usize,
    pub reduce_family: usize,
    pub whir_commit: usize,
    pub whir_open: usize,
    pub whir_aux_open: usize,
    pub published: bool,
}

#[derive(Debug, Default)]
pub(super) struct StrictReleaseTracker {
    current: StrictReleaseCompletions,
    active_cut: Option<FamilyDescriptor>,
    joint_plan: Option<JointPlan>,
    bridge_exit: Option<BridgeExit>,
    poisoned: BTreeSet<u64>,
}

impl StrictReleaseTracker {
    pub(super) fn reset_for_generation(&mut self, generation: u64) -> Result<(), FoldedWhirError> {
        if generation == 0 || self.poisoned.contains(&generation) {
            return Err(FoldedWhirError::Binding);
        }
        self.current = StrictReleaseCompletions {
            generation,
            ..StrictReleaseCompletions::default()
        };
        self.active_cut = None;
        self.joint_plan = None;
        self.bridge_exit = None;
        Ok(())
    }

    pub(super) fn poison(&mut self, generation: u64) {
        let _ = self.poisoned.insert(generation);
        if self.current.generation == generation {
            self.current.published = false;
            self.joint_plan = None;
            self.bridge_exit = None;
        }
    }

    pub(super) fn is_poisoned(&self, generation: u64) -> bool {
        self.poisoned.contains(&generation)
    }

    pub(super) fn record_cut_started(
        &mut self,
        generation: u64,
        families: FamilyDescriptor,
        joint_plan: Option<JointPlan>,
    ) {
        if self.current.generation == generation {
            self.active_cut = Some(families);
            if joint_plan.is_some() {
                self.joint_plan = joint_plan;
            }
        }
    }

    pub(super) fn record_front(&mut self, generation: u64) {
        if self.current.generation == generation {
            self.current.front += 1;
        }
    }

    #[cfg(any(feature = "cuda", test))]
    fn record_shared_ticks(&mut self, generation: u64, layers: usize) {
        if self.current.generation == generation {
            self.current.shared_ticks += 1;
            self.current.keccak_layers += layers;
        }
    }

    pub(super) fn record_bridge_exit(&mut self, generation: u64, exit: BridgeExit) {
        if self.current.generation == generation {
            self.bridge_exit = Some(exit);
        }
    }

    pub(super) fn active_cut(&self) -> Option<&FamilyDescriptor> {
        self.active_cut.as_ref()
    }

    #[cfg(all(test, not(feature = "cuda")))]
    pub(super) fn joint_plan(&self) -> Option<&JointPlan> {
        self.joint_plan.as_ref()
    }

    pub(super) fn bridge_exit(&self) -> Option<BridgeExit> {
        self.bridge_exit
    }

    pub(super) fn record_whir_commit(&mut self, generation: u64) {
        if self.current.generation == generation {
            self.current.whir_commit += 1;
        }
    }

    pub(super) fn record_reduce_family(&mut self, generation: u64) {
        if self.current.generation == generation {
            self.current.reduce_family += 1;
        }
    }

    pub(super) fn record_whir_main_open(&mut self, generation: u64) {
        if self.current.generation == generation {
            self.current.whir_open += 1;
        }
    }

    pub(super) fn record_whir_aux_open(&mut self, generation: u64) {
        if self.current.generation == generation {
            self.current.whir_aux_open += 1;
        }
    }

    pub(super) fn mark_published(&mut self, generation: u64) {
        if self.current.generation == generation {
            self.current.published = true;
        }
    }

    pub(super) fn snapshot(&self) -> StrictReleaseCompletions {
        self.current
    }
}

/// Checked inputs for closing a strict release proof from its one-use [`FrontTicket`]
/// through `Front -> Validated -> ReadyForOuter -> Reduced -> Open -> Publish`.
#[cfg_attr(
    any(not(test), feature = "cuda"),
    expect(
        dead_code,
        reason = "strict release compose/close handoff is wired for resident drivers and I4 tests"
    )
)]
pub(crate) struct StrictReleaseClose<'a, 'p> {
    pub ticket: FrontTicket,
    pub plan: Option<&'a BitzPlan>,
    pub aux_source: Option<&'a AuxSource>,
    pub handoff: ComposeHandoff<'p>,
    pub outcomes: OutcomeViews,
    pub main_open: MainOpenReceipt,
}

impl CudaSession<'_> {
    /// Positive device completion counters for the session's active strict release proof.
    pub fn strict_release_completions(&self) -> StrictReleaseCompletions {
        self.release_completions
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .snapshot()
    }

    /// Active cut's family descriptor bound to the current strict release generation.
    pub(crate) fn active_strict_release_cut(&self) -> Option<FamilyDescriptor> {
        self.release_completions
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .active_cut()
            .cloned()
    }

    /// Whether a lowered shared-tick [`JointPlan`] is retained for the active
    /// strict release generation.
    #[cfg(all(test, not(feature = "cuda")))]
    pub(crate) fn has_active_strict_release_joint_plan(&self) -> bool {
        self.release_completions
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .joint_plan()
            .is_some()
    }

    /// Starts a fresh strict release generation on host-staged ingress so every
    /// cut's real device receipts are tracked and enforced on `open_trace`.
    pub(super) fn begin_strict_release_cut(
        &self,
        families: FamilyDescriptor,
    ) -> Result<u64, BinaryJoltProverError> {
        self.clear_resident_bigint();
        self.clear_resident_k2_headers();
        self.clear_all_compact_ports();
        let generation = self
            .resident_session_binding()
            .active_generation
            .saturating_add(1)
            .max(1);
        let _ = self
            .begin_resident_generation(generation, generation)
            .map_err(device)?;
        self.release_completions
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .record_cut_started(generation, families, None);
        Ok(generation)
    }

    /// Verifies that the active strict release generation recorded positive
    /// device completions across front (when planned), shared ticks (when planned),
    /// bridge exit (when arithmetic is planned), `reduce_family` (when planned),
    /// WHIR commit, main WHIR open, and auxiliary WHIR open (when planned).
    /// Marks the generation published on success or poisons the active generation
    /// on any missing stage.
    pub fn verify_strict_release_completions(
        &self,
    ) -> Result<StrictReleaseCompletions, CapabilityMiss> {
        let generation = self.resident_session_binding().active_generation;
        let check = {
            let mut tracker = self
                .release_completions
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let active_cut = tracker.active_cut().cloned();
            let expect = self
                .shape
                .strict_release_expectations_for(active_cut.as_ref())
                .ok_or(CapabilityMiss::Stage {
                    stage: "release.close",
                })?;
            let snap = tracker.snapshot();
            let bridge_ok = if !expect.has_arithmetic {
                true
            } else {
                let needs_bigint = active_cut
                    .as_ref()
                    .is_some_and(FamilyDescriptor::has_bigint_records);
                match tracker.bridge_exit() {
                    Some(BridgeExit::Registered(receipt)) if needs_bigint => {
                        receipt.generation() == generation
                    }
                    Some(BridgeExit::Absent(receipt)) if !needs_bigint => {
                        receipt.generation() == generation
                    }
                    _ => false,
                }
            };
            if generation == 0
                || snap.generation != generation
                || tracker.is_poisoned(generation)
                || (expect.has_arithmetic && snap.front == 0)
                || (expect.has_shared_ticks && snap.shared_ticks == 0)
                || !bridge_ok
                || (expect.has_reduce_family && snap.reduce_family == 0)
                || snap.whir_commit == 0
                || snap.whir_open == 0
                || (expect.has_whir_auxiliary && snap.whir_aux_open == 0)
            {
                Err(CapabilityMiss::Stage {
                    stage: "release.completions",
                })
            } else {
                tracker.mark_published(generation);
                Ok(tracker.snapshot())
            }
        };
        self.clear_resident_bigint();
        self.clear_resident_k2_headers();
        self.clear_all_compact_ports();
        if check.is_err() && generation != 0 {
            self.poison_resident_generation(generation);
        }
        check
    }

    /// Verifies pre-auxiliary completions right after main WHIR opening (`open_trace`).
    /// Cuts without a planned auxiliary WHIR opening close and publish immediately;
    /// cuts with an auxiliary WHIR opening enforce all pre-auxiliary stages now and
    /// defer auxiliary completion + publication until `open_bitz_auxiliary`.
    pub(super) fn verify_strict_release_after_main_open(&self) -> Result<(), CapabilityMiss> {
        let generation = self.resident_session_binding().active_generation;
        let active_cut = self.active_strict_release_cut();
        let expect = self
            .shape
            .strict_release_expectations_for(active_cut.as_ref())
            .ok_or(CapabilityMiss::Stage {
                stage: "release.close",
            })?;
        if !expect.has_whir_auxiliary {
            return self.verify_strict_release_completions().map(|_| ());
        }
        let check = {
            let tracker = self
                .release_completions
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let snap = tracker.snapshot();
            let bridge_ok = if !expect.has_arithmetic {
                true
            } else {
                let needs_bigint = active_cut
                    .as_ref()
                    .is_some_and(FamilyDescriptor::has_bigint_records);
                match tracker.bridge_exit() {
                    Some(BridgeExit::Registered(receipt)) if needs_bigint => {
                        receipt.generation() == generation
                    }
                    Some(BridgeExit::Absent(receipt)) if !needs_bigint => {
                        receipt.generation() == generation
                    }
                    _ => false,
                }
            };
            if generation == 0
                || snap.generation != generation
                || tracker.is_poisoned(generation)
                || (expect.has_arithmetic && snap.front == 0)
                || (expect.has_shared_ticks && snap.shared_ticks == 0)
                || !bridge_ok
                || (expect.has_reduce_family && snap.reduce_family == 0)
                || snap.whir_commit == 0
                || snap.whir_open == 0
            {
                Err(CapabilityMiss::Stage {
                    stage: "release.completions",
                })
            } else {
                Ok(())
            }
        };
        self.clear_resident_bigint();
        self.clear_resident_k2_headers();
        self.clear_all_compact_ports();
        if check.is_err() && generation != 0 {
            self.poison_resident_generation(generation);
        }
        check
    }

    pub(super) fn note_front_completion(&self) {
        let generation = self.resident_session_binding().active_generation;
        if generation != 0 {
            self.release_completions
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .record_front(generation);
        }
    }

    #[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
    pub(super) fn note_shared_ticks_completion(&self, receipt: Completed) {
        let generation = self.resident_session_binding().active_generation;
        if generation != 0 {
            self.release_completions
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .record_shared_ticks(generation, receipt.layers());
        }
    }

    pub(super) fn note_bridge_registered(&self) {
        let generation = self.resident_session_binding().active_generation;
        if generation != 0 {
            self.release_completions
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .record_bridge_exit(
                    generation,
                    BridgeExit::Registered(RegistrationReceipt::new(generation)),
                );
        }
    }

    pub(super) fn note_bridge_absent(&self) {
        let generation = self.resident_session_binding().active_generation;
        if generation != 0 {
            self.release_completions
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .record_bridge_exit(
                    generation,
                    BridgeExit::Absent(AbsenceReceipt::new(generation)),
                );
        }
    }

    pub(super) fn note_reduce_family_completion(&self) {
        let generation = self.resident_session_binding().active_generation;
        if generation != 0 {
            self.release_completions
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .record_reduce_family(generation);
        }
    }

    pub(super) fn note_whir_main_open_completion(&self) {
        let generation = self.resident_session_binding().active_generation;
        if generation != 0 {
            self.release_completions
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .record_whir_main_open(generation);
        }
    }

    pub(super) fn note_whir_aux_open_completion(&self) {
        let generation = self.resident_session_binding().active_generation;
        if generation != 0 {
            self.release_completions
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .record_whir_aux_open(generation);
        }
    }

    pub(super) fn note_whir_commit_completion(&self) {
        let generation = self.resident_session_binding().active_generation;
        if generation != 0 {
            self.release_completions
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .record_whir_commit(generation);
        }
    }

    pub(crate) fn record_auxiliary_commitment(
        &self,
        source: &AuxSource,
        root_bytes: Vec<u8>,
    ) -> Result<(), BinaryJoltProverError> {
        let valid = WhirCommitment::read_for(&root_bytes, source.geometry(), AuxSource::OPENING)
            .is_some_and(|root| root.parameters == source.parameters());
        if !valid {
            return Err(device(FrontError::AuxRootInvalid));
        }
        *self
            .release_aux_root
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some((source.clone(), root_bytes));
        Ok(())
    }

    /// Strict release resident front execution activated by Lane I4.
    /// Validates the session's Stage A release binding, `ResidentTraceLease`,
    /// generation non-poisoning, and `CheckedInputs::chains()`, then issues a
    /// single-writer one-use [`FrontTicket`] without touching any host witness.
    pub(super) fn prove_strict_release_front<S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
        handle: &ResidentRowHandle,
    ) -> Result<IntegerRun, BinaryJoltProverError> {
        let log_rows = checked.families().placement().log_rows();
        let expected_rows = 1_usize
            .checked_shl(log_rows as u32)
            .ok_or_else(|| device(FoldedWhirError::Geometry))?;
        let session = self.resident_session_binding();
        let lease =
            ResidentTraceLease::validate_handle_ref(&self.context, &session, handle, expected_rows)
                .map_err(device)?;
        if !self.shape.is_strict_release() {
            telemetry::decline("bitz.resident_front", true);
            return Err(device(CapabilityMiss::Stage {
                stage: "bitz.resident_front",
            }));
        }
        self.shape
            .check_strict_release_binding(checked)
            .map_err(device)?;
        let generation = lease.generation;
        if self.release_arena.is_poisoned(generation)
            || self
                .release_completions
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .is_poisoned(generation)
        {
            return Err(device(FrontError::WriterPoisoned));
        }

        let chains = checked
            .chains()
            .map_err(BinaryJoltVerifierError::ProofShape)?;
        let shared_ticks = chains.has_shared_ticks();
        let families = checked.families();
        let admitted = AdmittedArithmetic::from_checked(checked).map_err(device)?;
        let aux_source = admitted.auxiliary();
        let has_arithmetic = admitted.plan().is_some();
        let joint_plan = admitted
            .plan()
            .map(|plan| {
                let front = Front {
                    mixed: families.keccak_ports().len() > 1,
                    registration: families.has_bigint_records(),
                };
                JointPlan::lower(chains, &plan.schedule.levels, front, 0, false).map_err(device)
            })
            .transpose()?;

        let preprocessing = checked.preprocessing();
        let descriptor = preprocessing
            .registration()
            .map_err(BinaryJoltVerifierError::from)?
            .map_or([0_u8; 32], |row| row.digest().0);
        let program = *preprocessing.program().binding_digest();
        let suite = preprocessing.hash_suite() as u8;
        let mut statement_tag = [0_u8; 32];
        statement_tag[..8].copy_from_slice(&checked.final_pc().to_le_bytes());
        statement_tag[8..16].copy_from_slice(&(checked.log_T() as u64).to_le_bytes());
        let mut placement_tag = [0_u8; 32];
        placement_tag[..8].copy_from_slice(&families.placement().committed_sheets().to_le_bytes());
        placement_tag[8..16]
            .copy_from_slice(&(families.placement().rects().len() as u64).to_le_bytes());

        let key = FrontTicketKey {
            descriptor,
            statement: statement_tag,
            program,
            suite,
            placement: placement_tag,
            plan: self.context.device().plan.bytes().max(1),
            proof: lease.owner_id.max(1),
            cut: u64::from(lease.cut.unwrap_or(0)),
            arena: self.release_arena.id(),
            generation,
        };

        let route = if checked.layout().configuration().xbigint() {
            ArithmeticRoute::Bigint
        } else {
            ArithmeticRoute::Integer
        };
        let arena_bytes = self.release_arena.capacity();
        let stride = 256_u64;
        if arena_bytes < stride * 12 {
            return Err(device(FrontError::LeaseBounds));
        }
        let ready = EventId(lease.ready_event);
        let mk_lease = |region: &'static str, slot: u64| RawLease {
            region,
            offset: slot * stride,
            len: stride,
            ready,
            last_reader: ready,
        };
        let wire_ranges = ProofRanges {
            arithmetic: ByteRange {
                offset: 0,
                len: 128,
            },
            ticks: shared_ticks.then_some(ByteRange {
                offset: 128,
                len: 64,
            }),
        };
        let arithmetic = has_arithmetic.then(|| RawArithmeticSpec {
            plan_id: key.plan,
            route,
            wire: wire_ranges,
            records: mk_lease("front.records", 1),
            decoder: mk_lease("front.decoder", 2),
            native: mk_lease("front.native", 3),
            bigint_native: checked
                .layout()
                .configuration()
                .xbigint()
                .then(|| mk_lease("front.bigint_native", 4)),
            auxiliary: aux_source.map(|_| mk_lease("front.aux", 5)),
            sparse: mk_lease("front.sparse", 6),
            advice: mk_lease("front.advice", 7),
            normalized_identities: vec![1],
            decoder_separated: true,
        });
        let aux = match aux_source {
            Some(source) => {
                let root_bytes = self
                    .release_aux_root
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .as_ref()
                    .filter(|(recorded, _)| recorded == source)
                    .map(|(_, bytes)| bytes.clone())
                    .ok_or_else(|| device(FrontError::AuxRootInvalid))?;
                RawAuxSpec::Committed {
                    source: source.clone(),
                    root_bytes,
                    state: mk_lease("front.aux_state", 8),
                }
            }
            None => RawAuxSpec::Absent,
        };
        let spec = IssuedFrontSpec {
            key,
            ready,
            duplex: mk_lease("front.duplex", 0),
            writer_ranges: wire_ranges,
            arithmetic,
            aux,
        };
        let ticket = self
            .release_registry
            .issue_with_ticks(spec, shared_ticks)
            .map_err(device)?;
        // Bind the active cut and lowered joint plan only; real producer
        // completions (`front`, `shared_ticks`, `bridge_exit`) are recorded
        // strictly when the device stages actually finish.
        self.release_completions
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .record_cut_started(generation, families.clone(), joint_plan);
        Ok(IntegerRun::from_resident_ticket(ticket))
    }

    /// Executes the consuming strict release lifecycle (`resolve -> validate_front
    /// -> compose -> finish_outer -> open`) on the session's single-writer
    /// [`ProofArena`], checks positive device completions including `reduce_family`
    /// and resident WHIR close (`S0.2b`), and poisons the generation on any error.
    #[cfg_attr(
        any(not(test), feature = "cuda"),
        expect(
            dead_code,
            reason = "strict release compose/close handoff is wired for resident drivers and I4 tests"
        )
    )]
    pub(crate) fn close_strict_release(
        &self,
        close: StrictReleaseClose<'_, '_>,
    ) -> Result<Option<ArithmeticRanges>, BinaryJoltProverError> {
        if !self.shape.is_strict_release() {
            return Err(device(CapabilityMiss::Stage {
                stage: "release.close",
            }));
        }
        let generation = close.ticket.key().generation;
        let expected_bridge = self
            .release_completions
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .bridge_exit();
        let result = (|| {
            match expected_bridge {
                Some(BridgeExit::Registered(receipt))
                    if receipt.generation() == generation
                        && close.handoff.registration_scheduled => {}
                Some(BridgeExit::Absent(receipt))
                    if receipt.generation() == generation
                        && !close.handoff.registration_scheduled => {}
                _ => {
                    return Err(device(FrontError::RegistrationOrder));
                }
            }
            let setup = ResidentFrontAdapter::resolve(
                &self.release_registry,
                close.ticket,
                &self.release_arena,
            )
            .map_err(device)?;
            let validated =
                ResidentFrontAdapter::validate_front(setup, close.plan, close.aux_source)
                    .map_err(device)?;
            let ready = ResidentFrontAdapter::compose(validated, close.handoff).map_err(device)?;
            let reduced =
                ResidentFrontAdapter::finish_outer(ready, close.outcomes).map_err(device)?;
            let (_writer, ranges) =
                ResidentFrontAdapter::open(reduced, close.main_open).map_err(device)?;
            let snap = self.verify_strict_release_completions().map_err(device)?;
            if snap.generation != generation || !snap.published {
                return Err(device(CapabilityMiss::Stage {
                    stage: "release.completions",
                }));
            }
            Ok(ranges)
        })();
        if result.is_err() {
            self.poison_resident_generation(generation);
        }
        result
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test fixtures assert checked setup")]
mod tests;
