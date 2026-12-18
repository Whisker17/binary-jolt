//! Tie submission and opening telemetry to the proof that staged each row lease.
use super::bitz::{
    finish_strict_bigint_slot, invalidate_strict_bigint_slot, BitzError, StrictBigintState,
};
use super::front::commit::ResidentTraceLease;
use super::{
    device, scheme, CudaOracle, CudaResidentRows, CudaSession, History, ProofBinding,
    ReplayAdmission, TraceSource,
};
use crate::device::replay::{PreparationError, ResidentRowLease};
use crate::device::telemetry::{
    self, Execution, Observation, Outcome, Producer, ProofExecution, Stage,
};
use crate::device::whir::FoldedWhirError;
use crate::{CapabilityMiss, DeviceTelemetry};
use binary_jolt_prover::commitment::{BitsCommitmentProver, PcsDispatchError};
use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_prover::prover::{TraceOpeningRequest, TraceRows};
use binary_jolt_prover::state::ProofScope;
use binary_jolt_transcript::schedule::Output as WireOutput;
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::statement::CheckedInputs;
use binary_jolt_verifier::transcript::PreparedTranscript;
use std::fmt::Debug;
use std::sync::{Arc, Mutex, PoisonError, Weak};
use std::thread;

impl History {
    fn resolve(
        &self,
        matches: impl Fn(&ProofBinding) -> bool,
    ) -> Result<Arc<ProofBinding>, BinaryJoltProverError> {
        let mut found = self
            .bindings
            .iter()
            .filter_map(Weak::upgrade)
            .filter(|binding| matches(binding));
        let binding = found
            .next()
            .ok_or_else(|| device(FoldedWhirError::Binding))?;
        if found.next().is_some() {
            return Err(device(FoldedWhirError::Binding));
        }
        Ok(binding)
    }

    pub(super) fn commit(
        &mut self,
        rows: &TraceRows<'_, CudaResidentRows>,
    ) -> Result<Option<Arc<ProofBinding>>, PcsDispatchError> {
        let thread = thread::current().id();
        let mut matches = self.pending.iter().enumerate().filter(|(_, entry)| {
            entry.thread == thread
                && entry.resident_generation.is_none()
                && match rows {
                    TraceRows::Resident { resident, .. } => resident.proof == Some(entry.proof),
                    TraceRows::Host(host) => entry
                        .rows
                        .as_ref()
                        .is_some_and(|rows| rows.ptr_eq(&Arc::downgrade(host))),
                }
        });
        let Some((index, _)) = matches.next() else {
            return Ok(None);
        };
        if matches.next().is_some() {
            return Err(scheme(FoldedWhirError::Binding));
        }
        let binding = Arc::new(self.pending.remove(index));
        self.bindings.retain(|weak| weak.strong_count() != 0);
        self.bindings.push(Arc::downgrade(&binding));
        Ok(Some(binding))
    }

    /// Resolves or creates a strict-compatible [`ProofBinding`] for a private
    /// resident commit lease, binding its `history` back to this session.
    /// Strict sessions (`strict == true`) require a prior tracked resident
    /// ingress matching both `generation` and `ready_event` with valid device
    /// ingress telemetry; non-strict sessions observe actual ingress telemetry
    /// instead of fabricating H2D traffic.
    pub(in crate::backend) fn commit_resident(
        &mut self,
        lease: &ResidentTraceLease,
        strict: bool,
        #[cfg(any(test, feature = "test-utils"))] session: u64,
        #[cfg(any(test, feature = "test-utils"))] diagnostic: bool,
        history: Weak<Mutex<History>>,
    ) -> Result<Arc<ProofBinding>, PcsDispatchError> {
        if lease.generation == 0 || lease.ready_event == 0 || lease.row_count == 0 {
            return Err(scheme(FoldedWhirError::Binding));
        }
        let thread = thread::current().id();
        let mut matches = self.pending.iter().enumerate().filter(|(_, entry)| {
            entry.thread == thread
                && entry.resident_generation == Some(lease.generation)
                && entry.resident_ready_event == Some(lease.ready_event)
        });
        if let Some((index, _)) = matches.next() {
            if matches.next().is_some() {
                return Err(scheme(FoldedWhirError::Binding));
            }
            let entry = self.pending.remove(index);
            if lease
                .program
                .is_some_and(|program| program != entry.program)
                || lease
                    .admission
                    .as_ref()
                    .is_some_and(|admission| !admission.ptr_eq(&entry.admission))
            {
                return Err(scheme(FoldedWhirError::Binding));
            }
            let valid_ingress = self
                .proofs
                .get(entry.proof)
                .is_some_and(|report| has_valid_ingress(&report.events, strict));
            if !valid_ingress {
                return Err(scheme(FoldedWhirError::Binding));
            }
            let binding = Arc::new(entry);
            self.bindings.retain(|weak| weak.strong_count() != 0);
            self.bindings.push(Arc::downgrade(&binding));
            return Ok(binding);
        }
        if strict {
            return Err(scheme(FoldedWhirError::Binding));
        }
        if let Some(program) = lease.program {
            if self.program.is_some_and(|prior| prior != program) {
                return Err(scheme(FoldedWhirError::Binding));
            }
        }
        #[cfg(any(test, feature = "test-utils"))]
        let diag = diagnostic;
        #[cfg(not(any(test, feature = "test-utils")))]
        let diag = false;
        let (_, events) = run_observed(diag, || {
            observe_batch(Stage::Ingress, || Ok::<(), FoldedWhirError>(()))
        });
        let proof = self.proofs.len();
        self.proofs.push(ProofExecution {
            #[cfg(any(test, feature = "test-utils"))]
            session,
            proof,
            cut: lease.cut,
            scope: None,
            integer: lease.integer,
            image: lease.image,
            #[cfg(any(test, feature = "test-utils"))]
            diagnostic: diag,
            events,
        });
        let binding = Arc::new(ProofBinding {
            ram_ports: Default::default(),
            compact_ports: Default::default(),
            proof,
            #[cfg(any(test, feature = "test-utils"))]
            diagnostic: diag,
            admission: lease.admission.clone().unwrap_or_default(),
            rows: None,
            thread,
            program: lease.program.unwrap_or_default(),
            resident_generation: Some(lease.generation),
            resident_ready_event: Some(lease.ready_event),
            history,
        });
        self.bindings.retain(|weak| weak.strong_count() != 0);
        self.bindings.push(Arc::downgrade(&binding));
        Ok(binding)
    }
}

fn has_valid_ingress(events: &[Execution], require_device_work: bool) -> bool {
    events.iter().any(|event| {
        event.stage == Stage::Ingress
            && event.producer == Producer::Batch
            && event.outcome == Outcome::Resident
            && (!require_device_work || event.traffic.h2d_bytes > 0 || event.traffic.launches > 0)
    })
}

fn run_observed<R>(diag: bool, body: impl FnOnce() -> R) -> R {
    #[cfg(any(test, feature = "test-utils"))]
    return telemetry::with_diagnostic(diag, body);
    #[cfg(not(any(test, feature = "test-utils")))]
    {
        let _ = diag;
        body()
    }
}

fn frozen_diagnostic(session: &CudaSession<'_>, active: Option<usize>) -> bool {
    #[cfg(any(test, feature = "test-utils"))]
    return active
        .and_then(|index| {
            session
                .proofs
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .proofs
                .get(index)
                .map(|report| report.diagnostic)
        })
        .unwrap_or_else(|| session.diagnostic());
    #[cfg(not(any(test, feature = "test-utils")))]
    {
        let _ = (session, active);
        false
    }
}

pub(super) fn observe_batch<R, E: Debug>(
    stage: Stage,
    body: impl FnOnce() -> Result<R, E>,
) -> (Result<R, E>, Vec<Execution>) {
    telemetry::observe(stage, Producer::Batch, body)
}

impl CudaSession<'_> {
    #[cfg(any(test, feature = "test-utils"))]
    pub fn executions(&self) -> Vec<ProofExecution> {
        self.proofs
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .proofs
            .clone()
    }

    pub(super) fn scoped(
        &self,
        matches: impl Fn(&ProofBinding) -> bool,
    ) -> Result<Self, BinaryJoltProverError> {
        let history = self.proofs.lock().unwrap_or_else(PoisonError::into_inner);
        Ok(Self {
            shared: Arc::clone(&self.shared),
            binding: Some(history.resolve(matches)?),
            source: TraceSource::Host,
        })
    }

    pub(super) fn for_proof<S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
    ) -> Result<Self, BinaryJoltProverError> {
        let admission = Arc::downgrade(checked.shared_io());
        self.scoped(|binding| binding.admission.ptr_eq(&admission))
    }

    pub(super) fn bind_scope(&self, scope: ProofScope) -> Result<(), BinaryJoltProverError> {
        let binding = self
            .binding
            .as_ref()
            .ok_or_else(|| device(FoldedWhirError::Binding))?;
        let mut history = self.proofs.lock().unwrap_or_else(PoisonError::into_inner);
        if history
            .bindings
            .iter()
            .filter_map(Weak::upgrade)
            .any(|other| {
                other.proof != binding.proof && history.proofs[other.proof].scope == Some(scope)
            })
        {
            return Err(device(FoldedWhirError::Binding));
        }
        let proof = &mut history.proofs[binding.proof];
        if *proof.scope.get_or_insert(scope) != scope {
            return Err(device(FoldedWhirError::Binding));
        }
        Ok(())
    }

    pub(super) fn run_in_session_mode<R>(&self, body: impl FnOnce() -> R) -> R {
        run_observed(
            frozen_diagnostic(self, self.binding.as_ref().map(|binding| binding.proof)),
            body,
        )
    }

    pub(super) fn track<R, E: Debug>(
        &self,
        stage: Stage,
        body: impl FnOnce() -> Result<R, E>,
    ) -> Result<R, E> {
        self.track_for(
            self.binding.as_ref().map(|binding| binding.proof),
            stage,
            body,
        )
    }

    pub(super) fn track_for<R, E: Debug>(
        &self,
        active: Option<usize>,
        stage: Stage,
        body: impl FnOnce() -> Result<R, E>,
    ) -> Result<R, E> {
        let (result, events) = run_observed(frozen_diagnostic(self, active), || {
            observe_batch(stage, body)
        });
        if let Some(index) = active {
            if let Some(report) = self
                .proofs
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .proofs
                .get_mut(index)
            {
                report.events.extend(events);
            }
        }
        result
    }

    pub(super) fn track_ingress<'a, S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
        stage: impl FnOnce() -> Result<TraceRows<'a, CudaResidentRows>, BinaryJoltProverError>,
    ) -> Result<TraceRows<'a, CudaResidentRows>, BinaryJoltProverError> {
        #[cfg(any(test, feature = "test-utils"))]
        let diag = self.diagnostic();
        #[cfg(not(any(test, feature = "test-utils")))]
        let diag = false;
        let (mut result, events) = run_observed(diag, || observe_batch(Stage::Ingress, stage));
        let mut history = self.proofs.lock().unwrap_or_else(PoisonError::into_inner);
        let proof = history.proofs.len();
        history.proofs.push(ProofExecution {
            #[cfg(any(test, feature = "test-utils"))]
            session: self.session_id(),
            proof,
            cut: checked.continuation().map(|header| header.index()),
            scope: None,
            integer: checked.families().has_integer_records()
                || checked.families().has_bigint_records(),
            image: checked.preprocessing().key().is_some() && !checked.role().has_input(),
            #[cfg(any(test, feature = "test-utils"))]
            diagnostic: diag,
            events,
        });
        if let Ok(rows) = &mut result {
            if let TraceRows::Resident { resident, .. } = rows {
                resident.proof = Some(proof);
            }
            history.pending.retain(|entry| {
                entry.admission.strong_count() != 0
                    && (entry.resident_generation.is_some()
                        || entry
                            .rows
                            .as_ref()
                            .is_some_and(|rows| rows.strong_count() != 0))
            });
            history.pending.push(ProofBinding {
                ram_ports: Default::default(),
                compact_ports: Default::default(),
                rows: Some(Arc::downgrade(rows.host())),
                admission: Arc::downgrade(checked.shared_io()),
                proof,
                #[cfg(any(test, feature = "test-utils"))]
                diagnostic: diag,
                thread: thread::current().id(),
                program: *checked.preprocessing().program().binding_digest(),
                resident_generation: None,
                resident_ready_event: None,
                history: Arc::downgrade(&self.proofs),
            });
        }
        result
    }

    pub(super) fn commit_resident_binding(
        &self,
        lease: &ResidentTraceLease,
    ) -> Result<Arc<ProofBinding>, PcsDispatchError> {
        let mut history = self.proofs.lock().unwrap_or_else(PoisonError::into_inner);
        history.commit_resident(
            lease,
            self.shape.requires_device(),
            #[cfg(any(test, feature = "test-utils"))]
            self.session_id(),
            #[cfg(any(test, feature = "test-utils"))]
            self.diagnostic(),
            Arc::downgrade(&self.proofs),
        )
    }

    #[cfg_attr(
        any(not(test), feature = "cuda"),
        expect(
            dead_code,
            reason = "resident ingress tracking is wired for strict release resident drivers and tests"
        )
    )]
    pub(super) fn track_resident_ingress<S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
        generation: u64,
        ready_event: u64,
        stage: impl FnOnce() -> Result<(), BinaryJoltProverError>,
    ) -> Result<(), BinaryJoltProverError> {
        #[cfg(any(test, feature = "test-utils"))]
        let diag = self.diagnostic();
        #[cfg(not(any(test, feature = "test-utils")))]
        let diag = false;
        let (result, events) = run_observed(diag, || observe_batch(Stage::Ingress, stage));
        let strict = self.shape.requires_device();
        let invalid_ingress = result.is_ok() && !has_valid_ingress(&events, strict);
        let mut history = self.proofs.lock().unwrap_or_else(PoisonError::into_inner);
        let proof = history.proofs.len();
        history.proofs.push(ProofExecution {
            #[cfg(any(test, feature = "test-utils"))]
            session: self.session_id(),
            proof,
            cut: checked.continuation().map(|header| header.index()),
            scope: None,
            integer: checked.families().has_integer_records(),
            image: checked.preprocessing().key().is_some() && !checked.role().has_input(),
            #[cfg(any(test, feature = "test-utils"))]
            diagnostic: diag,
            events,
        });
        if invalid_ingress {
            return Err(device(CapabilityMiss::Stage { stage: "ingress" }));
        }
        if result.is_ok() {
            history.pending.retain(|entry| {
                entry.resident_generation.is_some()
                    || (entry.admission.strong_count() != 0
                        && entry
                            .rows
                            .as_ref()
                            .is_some_and(|rows| rows.strong_count() != 0))
            });
            history.pending.push(ProofBinding {
                ram_ports: Default::default(),
                compact_ports: Default::default(),
                rows: None,
                admission: Arc::downgrade(checked.shared_io()),
                proof,
                #[cfg(any(test, feature = "test-utils"))]
                diagnostic: diag,
                thread: thread::current().id(),
                program: *checked.preprocessing().program().binding_digest(),
                resident_generation: Some(generation),
                resident_ready_event: Some(ready_event),
                history: Arc::downgrade(&self.proofs),
            });
        }
        result
    }

    pub(super) fn open_tracked<S: BitsCommitmentProver, T: PreparedTranscript>(
        &self,
        setup: &S::ProverSetup,
        oracle: CudaOracle<S>,
        request: TraceOpeningRequest<'_, '_, S>,
        transcript: &mut T,
        wire: &mut WireOutput,
    ) -> Result<(), PcsDispatchError> {
        let resident = matches!(&oracle, CudaOracle::Device(_));
        let mut oracle = oracle;
        let binding = oracle.binding().take();
        let strict = self.is_strict();
        if (strict && binding.is_none())
            || binding
                .as_ref()
                .is_some_and(|binding| !binding.history.ptr_eq(&Arc::downgrade(&self.proofs)))
        {
            return Err(scheme(FoldedWhirError::Binding));
        }
        let history = Arc::clone(&self.proofs);
        let scope = binding.as_ref().and_then(|binding| {
            history
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .proofs[binding.proof]
                .scope
        });
        if ProofScope::opening_scope().is_some_and(|expected| scope != Some(expected)) {
            return Err(scheme(FoldedWhirError::Binding));
        }
        #[cfg(any(test, feature = "test-utils"))]
        let diag = binding
            .as_ref()
            .map_or_else(|| self.diagnostic(), |b| b.diagnostic);
        #[cfg(not(any(test, feature = "test-utils")))]
        let diag = false;
        let (opened, observation) = run_observed(diag, || {
            let observation = Observation::start();
            // A CPU oracle's opening releases the words too. A device oracle's
            // opening also excludes readers while it runs.
            self.context.whir_workspace().overwriting_expansion(|| ());
            let opened = self.measure(2, || {
                self.open_rows(setup, oracle, request, transcript, wire)
            });
            (opened, observation)
        });
        if resident && opened.is_ok() {
            self.record(2);
        }
        if opened.is_ok() {
            self.record_strict_bigint_whir_close(scope)
                .map_err(scheme)?;
        }
        let Some(binding) = binding else {
            return opened;
        };
        let trace_error = opened.as_ref().err().map(|error| format!("{error:?}"));
        let strict_bigint = Arc::clone(&self.strict_bigint);
        let finish = move |error: Option<&BinaryJoltProverError>| {
            let late_failure = trace_error.is_none() && error.is_some();
            let has_error = trace_error.is_some() || late_failure;
            let error = trace_error.or_else(|| error.map(|error| format!("{error:?}")));
            let mut events = observation.finish(Stage::Open, Producer::Batch, error);
            if let Some(open) = events.last_mut().filter(|_| late_failure) {
                open.outcome = if open.traffic == DeviceTelemetry::default() {
                    Outcome::Failed
                } else {
                    Outcome::FailedAfterSubmission
                };
            }
            finish_proof_execution(
                &history,
                binding.proof,
                strict,
                &strict_bigint,
                scope,
                events,
                has_error,
            )
        };
        match scope {
            Some(scope) => scope.finish_after_openings(finish)?,
            None => finish(None)?,
        }
        opened
    }

    /// Executes Stage A resident replay preparation under observed `Stage::Ingress`
    /// telemetry and registers the matching pending resident `ProofBinding` so
    /// strict `commit_resident_trace` sees valid ingress for `(generation, ready_event)`.
    pub(super) fn record_resident_replay_ingress(
        &self,
        program: [u8; 32],
        cut: Option<u32>,
        integer: bool,
        batch: Option<ReplayAdmission>,
        stage: impl FnOnce() -> Result<ResidentRowLease, PreparationError>,
    ) -> Result<ResidentRowLease, PreparationError> {
        #[cfg(any(test, feature = "test-utils"))]
        let diag = self.diagnostic();
        #[cfg(not(any(test, feature = "test-utils")))]
        let diag = false;
        let (result, events) = run_observed(diag, || observe_batch(Stage::Ingress, stage));
        let strict = self.shape.requires_device();
        let invalid_ingress = result.is_ok() && !has_valid_ingress(&events, strict);
        let lease = match result {
            Ok(lease) => lease,
            Err(err) => {
                let mut history = self.proofs.lock().unwrap_or_else(PoisonError::into_inner);
                let proof = history.proofs.len();
                history.proofs.push(ProofExecution {
                    #[cfg(any(test, feature = "test-utils"))]
                    session: self.session_id(),
                    proof,
                    cut,
                    scope: batch.as_ref().map(|b| b.scope),
                    integer,
                    image: batch.as_ref().is_some_and(|b| b.image),
                    #[cfg(any(test, feature = "test-utils"))]
                    diagnostic: diag,
                    events,
                });
                return Err(err);
            }
        };
        let generation = lease.generation().0;
        let binding = self.resident_session_binding();
        let active_binding =
            if binding.active_generation != generation || binding.ready_events.is_empty() {
                self.begin_resident_generation(generation, generation)?
            } else if binding.poisoned {
                return Err(FoldedWhirError::Binding.into());
            } else {
                binding
            };
        let ready_event = active_binding
            .ready_events
            .last()
            .copied()
            .ok_or(FoldedWhirError::Binding)?;
        let mut history = self.proofs.lock().unwrap_or_else(PoisonError::into_inner);
        let proof = history.proofs.len();
        history.proofs.push(ProofExecution {
            #[cfg(any(test, feature = "test-utils"))]
            session: self.session_id(),
            proof,
            cut,
            scope: batch.as_ref().map(|b| b.scope),
            integer,
            image: batch.as_ref().is_some_and(|b| b.image),
            #[cfg(any(test, feature = "test-utils"))]
            diagnostic: diag,
            events,
        });
        if invalid_ingress {
            return Err(FoldedWhirError::Binding.into());
        }
        history.pending.retain(|entry| {
            entry.resident_generation.is_some()
                || (entry.admission.strong_count() != 0
                    && entry
                        .rows
                        .as_ref()
                        .is_some_and(|rows| rows.strong_count() != 0))
        });
        history.pending.push(ProofBinding {
            ram_ports: Default::default(),
            compact_ports: Default::default(),
            rows: batch.as_ref().map(|b| b.rows.clone()),
            admission: batch.map(|b| b.admission).unwrap_or_default(),
            proof,
            #[cfg(any(test, feature = "test-utils"))]
            diagnostic: diag,
            thread: thread::current().id(),
            program,
            resident_generation: Some(generation),
            resident_ready_event: Some(ready_event),
            history: Arc::downgrade(&self.proofs),
        });
        Ok(lease)
    }
}

/// Single-owner proof-closing audit called by `open_tracked` after all openings
/// complete: appends `Stage::Open` events, enforces strict `ProofExecution::complete()`,
/// and retires/validates any active strict Xbigint binding via `finish_strict_bigint_slot`.
pub(super) fn finish_proof_execution(
    history: &Mutex<History>,
    proof: usize,
    strict: bool,
    strict_bigint: &Mutex<Option<StrictBigintState>>,
    scope: Option<ProofScope>,
    events: Vec<Execution>,
    has_error: bool,
) -> Result<(), PcsDispatchError> {
    let mut history = history.lock().unwrap_or_else(PoisonError::into_inner);
    let report = &mut history.proofs[proof];
    report.events.extend(events);
    if strict && !report.complete() {
        invalidate_strict_bigint_slot(strict_bigint);
        return Err(scheme(CapabilityMiss::Stage {
            stage: "proof.execution",
        }));
    }
    if has_error {
        invalidate_strict_bigint_slot(strict_bigint);
    } else if strict_bigint
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .is_some()
    {
        let expected_scope = scope.ok_or_else(|| scheme(BitzError::ScheduleReceipt))?;
        let _ = finish_strict_bigint_slot(strict_bigint, expected_scope).map_err(scheme)?;
    }
    Ok(())
}
