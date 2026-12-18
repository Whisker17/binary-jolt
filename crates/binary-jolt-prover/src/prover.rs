//! Ordered proving over shared packed witnesses and the nine kernel registries.
//!
//! [`prove_admitted_in`] is the general entry and takes the [`ProvingBackend`]
//! explicitly, in every build. [`prove_wide`], [`prove_owned`],
//! [`prove_with_untrusted_advice_in`] and the integer transcript entry take it
//! too. The statement-only conveniences ([`prove`], [`prove_with_parameters`],
//! [`prove_with_untrusted_advice`] and the test-utils variants) prove with
//! [`CpuBackend`].
mod admission;
pub(crate) mod advice;
pub use advice::advice_identity;
use advice::ProverAdvice;
pub mod backend;
#[cfg(not(target_os = "zkvm"))]
use crate::stages::link::keccak::framework::KeccakChain;
pub use backend::{
    BoundSourcePayload, CpuBackend, CpuKernels, FrontTicket, FrontTicketKey, FrontTicketMeta,
    ProvingBackend, ResidentRowHandle, SourceTicket, SourceTicketBinding, TraceCommit,
    TraceOpeningRequest, TraceRows,
};
#[cfg(not(target_os = "zkvm"))]
pub use backend::{IntegerRun, SharedBitzAdapter, SharedBitzSource};
pub mod bigint;
pub(crate) mod execution;
#[cfg(test)]
use admission::admit;
use admission::AdmittedFamily;
pub use admission::{admit_resident_statement, ResidentAdmissionSpec, WitnessAdmission};
#[cfg(any(test, feature = "test-utils"))]
pub use admission::{family_commitment, CommittedFamily};
use execution::ProofExecution;

mod descriptor;
pub use descriptor::PendingAdviceCommit;
#[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
pub mod mutant;

use crate::key::ProverStatic;
use crate::key::StaticBytecode;
use crate::optimized::source::SourcePreparation;
use crate::plane::clear_spare_columns;
use crate::{
    backend::BinaryJoltBackend,
    commitment::{BitsCommitmentProver, CommitExecution, PcsDispatchError},
    error::BinaryJoltProverError,
    family::{BigintRecordSource, FamilyWitness},
    plane::{BinaryJoltPlane, BinaryJoltWitness, DigitWord, InitialRam, TraceRef, WitnessTrace},
    stages::reduce::cycles::family::{prove_columns_stream, FamilyProver},
    state::{
        BinaryProofState, CompleteBytecode, CompleteDeviceBatch, CompleteImage, CompleteTail,
        DeviceBatch, HostMembers, ProofScope, TakeBytecode, TakeHostedOutcomes, TakeImage,
        TakeReadChecks, TakeRouterSlots, TakeRouters, TakeTail,
    },
};
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::BitsRow;
use binary_jolt_arith::Bytecode;
use binary_jolt_arith::LOG_SHEET_COLUMNS;
use binary_jolt_keccak::{EventSchedule, Shape};
use binary_jolt_kernels::product_tree::ProductRoundInterpolation;
#[cfg(feature = "test-utils")]
use binary_jolt_pcs::open::fault::HostClosingWork;
#[cfg(feature = "test-utils")]
use binary_jolt_verifier::key::ProgramKey;
#[cfg(feature = "test-utils")]
use binary_jolt_verifier::proof::header_probe;
use binary_jolt_verifier::{
    admission::descriptor::DomainError,
    commitment::{BitsCommitmentScheme, BitsGeometry, BitsOpening, OpeningRequest, StaticOpening},
    continuation,
    error::{BinaryJoltVerifierError, ProofDecodeError},
    grinding::VectorProver,
    preprocessing::VerifierPreprocessing,
    program::ProgramShape,
    public::bytecode::HaltSuccessor,
    stages::reduce::cycles::family::FamilyMember,
    statement::{CheckedInputs, Statement},
    transcript::{BinaryJoltTranscript, PreparedTranscript},
    verifier::SheetFold,
};
use jolt_field::F128;
use jolt_kernels::{KernelContext, KernelError};
use std::any::Any;
use std::io::{Error as IoError, ErrorKind};
use std::mem;
use std::ops::Deref;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread;
use tracing::Span;

struct WarmScopeEntry {
    fault: Arc<WarmRequestFault>,
    watchdog: Option<Arc<dyn WarmTeardownWatchdog>>,
}

static WARM_FAULT_ACTIVE: AtomicBool = AtomicBool::new(false);
static ACTIVE_WARM_FAULT: Mutex<Option<WarmScopeEntry>> = Mutex::new(None);

/// Request-scoped watchdog hook registered by the warm runner so lower crates
/// can bound cancellation and cleanup joins without depending on recursion.
pub trait WarmTeardownWatchdog: Send + Sync {
    /// Latches a request-wide teardown deadline that stays armed until request
    /// cleanup completes (`fault = true` selects the shorter fault/panic budget).
    fn latch_request(&self, fault: bool);

    /// Arms an independent normal teardown deadline for one blocking worker join,
    /// separate from any persistent request deadline or other concurrent joins.
    /// Passing the returned token to [`release_request_join`] disarms only this
    /// join's entry.
    fn latch_request_join(&self) -> Option<u64> {
        self.latch_request(false);
        None
    }

    /// Releases the independent normal teardown deadline identified by `token`,
    /// leaving every other concurrent join and any persistent request or fault
    /// deadline armed.
    fn release_request_join(&self, _token: u64) {}

    /// Enters a scoped teardown deadline that disarms when the returned token drops.
    fn enter_scoped(&self, fault: bool) -> Box<dyn Any + Send>;
}

/// Guard for a normal-mode request latch installed around one warm worker join.
/// Calling [`release`](Self::release) disarms only the deadline installed by
/// this join, preserving any pre-existing or escalated request deadline.
pub struct WarmJoinLatch {
    watchdog: Arc<dyn WarmTeardownWatchdog>,
    token: Option<u64>,
}

impl WarmJoinLatch {
    pub fn release(mut self) {
        if let Some(token) = self.token.take() {
            self.watchdog.release_request_join(token);
        }
    }
}

impl Drop for WarmJoinLatch {
    fn drop(&mut self) {
        if thread::panicking() {
            self.watchdog.latch_request(true);
        }
    }
}

/// Scoped warm teardown lease; dropping it disarms the lease and checks its deadline.
pub struct WarmTeardownLease {
    _token: Box<dyn Any + Send>,
}

/// Disposes of a secondary panic payload caught during cleanup or worker join
/// without ever dropping an arbitrary payload during active unwinding.
pub fn dispose_panic_payload(payload: Box<dyn Any + Send>) {
    if thread::panicking() {
        mem::forget(payload);
        return;
    }
    if let Err(double_payload) = catch_unwind(AssertUnwindSafe(move || drop(payload))) {
        mem::forget(double_payload);
    }
}

/// Request-scoped teardown fault flag shared by warm-runner cleanup guards and
/// Drop-only worker retirement paths.
#[derive(Debug, Default)]
pub struct WarmRequestFault {
    faulted: AtomicBool,
    first_error: Mutex<Option<String>>,
}

impl WarmRequestFault {
    pub fn record(&self, message: impl Into<String>) {
        self.faulted.store(true, Ordering::Release);
        let mut slot = self
            .first_error
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if slot.is_none() {
            *slot = Some(message.into());
        }
    }

    pub fn is_faulted(&self) -> bool {
        self.faulted.load(Ordering::Acquire)
    }

    pub fn take_error(&self) -> Option<String> {
        if !self.is_faulted() {
            return None;
        }
        let mut slot = self
            .first_error
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        Some(
            slot.take()
                .unwrap_or_else(|| "warm teardown fault".to_owned()),
        )
    }
}

/// Installs a [`WarmRequestFault`] for the duration of one warm request so any
/// Drop-only worker join or CUDA teardown error reaches the request's fault flag.
pub struct WarmFaultScope {
    previous: Option<WarmScopeEntry>,
}

impl WarmFaultScope {
    pub fn enter(flag: Arc<WarmRequestFault>) -> Self {
        Self::enter_inner(flag, None)
    }

    pub fn enter_with_watchdog(
        flag: Arc<WarmRequestFault>,
        watchdog: Arc<dyn WarmTeardownWatchdog>,
    ) -> Self {
        Self::enter_inner(flag, Some(watchdog))
    }

    fn enter_inner(
        fault: Arc<WarmRequestFault>,
        watchdog: Option<Arc<dyn WarmTeardownWatchdog>>,
    ) -> Self {
        let mut slot = ACTIVE_WARM_FAULT
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let previous = slot.replace(WarmScopeEntry { fault, watchdog });
        WARM_FAULT_ACTIVE.store(true, Ordering::Release);
        Self { previous }
    }
}

impl Drop for WarmFaultScope {
    fn drop(&mut self) {
        let mut slot = ACTIVE_WARM_FAULT
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        *slot = self.previous.take();
        WARM_FAULT_ACTIVE.store(slot.is_some(), Ordering::Release);
    }
}

/// Records a teardown or worker-retirement failure on the active warm request.
/// Cold processes never enter a [`WarmFaultScope`], so this returns immediately
/// on a single atomic load without locking.
pub fn record_warm_teardown_fault(message: impl FnOnce() -> String) {
    if !WARM_FAULT_ACTIVE.load(Ordering::Acquire) {
        return;
    }
    let active = ACTIVE_WARM_FAULT
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_ref()
        .map(|entry| Arc::clone(&entry.fault));
    if let Some(flag) = active {
        flag.record(message());
    }
}

/// Latches a request-wide teardown watchdog deadline on the active warm request.
/// Cold processes never enter a [`WarmFaultScope`], so this returns immediately
/// on a single atomic load without locking.
pub fn latch_warm_teardown(fault: bool) {
    if !WARM_FAULT_ACTIVE.load(Ordering::Acquire) {
        return;
    }
    let watchdog = ACTIVE_WARM_FAULT
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_ref()
        .and_then(|entry| entry.watchdog.clone());
    if let Some(watchdog) = watchdog {
        watchdog.latch_request(fault);
    }
}

/// Arms an independent normal teardown deadline around one warm worker join.
/// Calling [`WarmJoinLatch::release`] on clean retirement releases only the
/// deadline installed by this call.
pub fn latch_warm_teardown_join() -> Option<WarmJoinLatch> {
    if !WARM_FAULT_ACTIVE.load(Ordering::Acquire) {
        return None;
    }
    let watchdog = ACTIVE_WARM_FAULT
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_ref()
        .and_then(|entry| entry.watchdog.clone())?;
    let token = watchdog.latch_request_join();
    Some(WarmJoinLatch { watchdog, token })
}

/// Enters a scoped teardown watchdog lease on the active warm request.
/// Cold processes never enter a [`WarmFaultScope`], so this returns `None`
/// immediately on a single atomic load without locking.
pub fn enter_warm_teardown_lease(fault: bool) -> Option<WarmTeardownLease> {
    if !WARM_FAULT_ACTIVE.load(Ordering::Acquire) {
        return None;
    }
    let watchdog = ACTIVE_WARM_FAULT
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_ref()
        .and_then(|entry| entry.watchdog.clone());
    watchdog.map(|watchdog| WarmTeardownLease {
        _token: watchdog.enter_scoped(fault),
    })
}

#[cfg(feature = "test-utils")]
static PROGRAM_TABLES_PRIMED: AtomicBool = AtomicBool::new(false);

/// Populates the Keccak schedule table over all legal shapes via the existing
/// public `EventSchedule::shared` API, primes prover/arith/kernel math tables,
/// and starts the deferred-drop worker once at runner setup.
pub fn prime_program_tables() -> Result<(), &'static str> {
    const KECCAK_GKR_DEPTH: usize = 12;
    let all_layers = (1_u32 << KECCAK_GKR_DEPTH) - 1;
    for log_instances in Shape::MIN_LOG_INSTANCES..=Shape::MAX_LOG_INSTANCES {
        let shape = Shape::new(log_instances, KECCAK_GKR_DEPTH)
            .map_err(|_| "failed to build Keccak schedule shape during setup")?;
        for ticks in 0..=KECCAK_GKR_DEPTH {
            let standalone = (1_u32 << (KECCAK_GKR_DEPTH - ticks)) - 1;
            let ticked = all_layers & !standalone;
            let schedule = EventSchedule::shared(shape, ticked)
                .map_err(|_| "failed to prime Keccak event schedule during setup")?;
            let _ = schedule.events();
            let _ = schedule
                .nonce_bits()
                .map_err(|_| "failed to prime Keccak nonce widths during setup")?;
        }
    }
    for opcode in MOpcode::ALL {
        let _ = opcode.class();
    }
    let _ = ProductRoundInterpolation::new(1);
    let _ = ProductRoundInterpolation::new(2);
    execution::warm_deferred_drop_worker();
    #[cfg(feature = "test-utils")]
    PROGRAM_TABLES_PRIMED.store(true, Ordering::Release);
    Ok(())
}

/// Whether `prime_program_tables` completed successfully at setup.
#[cfg(feature = "test-utils")]
pub fn program_tables_primed() -> bool {
    PROGRAM_TABLES_PRIMED.load(Ordering::Acquire)
}

/// Flushes asynchronous deferred drops and clears process-wide and thread-local
/// block-derived caches so no block state crosses a persistent runner boundary.
/// Fails closed if any cleanup step does not succeed on every worker.
pub fn clear_request_caches() -> Result<(), &'static str> {
    let mut error = None;
    if let Err(err) = execution::flush_deferred_drops() {
        let _ = error.get_or_insert(err);
    }
    if let Err(err) = crate::optimized::routers::attached::clear_router_tile_caches() {
        let _ = error.get_or_insert(err);
    }
    let clear_thread_locals = || -> Result<(), &'static str> {
        #[cfg(feature = "test-utils")]
        {
            let _ = header_probe::observe(|| ());
            let _ = header_probe::observe_class_projections(|| ());
            HostClosingWork::reset();
        }
        batches::openings::shrink_openings_stack()
    };
    if let Err(err) = clear_thread_locals() {
        let _ = error.get_or_insert(err);
    }
    for worker_result in rayon::broadcast(|_| clear_thread_locals()) {
        if let Err(err) = worker_result {
            let _ = error.get_or_insert(err);
        }
    }
    match error {
        None => Ok(()),
        Some(err) => Err(err),
    }
}

#[cfg(feature = "test-utils")]
pub fn expand_table_caches_empty() -> bool {
    crate::continuation::expand_table_caches_empty()
}

#[cfg(feature = "test-utils")]
pub fn router_tile_caches_empty_all_threads() -> bool {
    crate::optimized::routers::attached::router_tile_caches_empty()
}

#[cfg(feature = "test-utils")]
pub fn seed_router_tile_caches_for_test() {
    crate::optimized::routers::attached::seed_router_tile_caches_for_test();
}

#[cfg(feature = "test-utils")]
pub fn defer_drop_for_test<T: Send + 'static>(value: T) {
    execution::defer_drop_for_test(value);
}

/// Shared verifier preprocessing and scheme-specific prover setup for a single program.
pub struct ProverPreprocessing<S: BitsCommitmentProver> {
    verifier: VerifierPreprocessing<S>,
    scheme: S::ProverSetup,
    statics: ProverStatic<S>,
    #[cfg(feature = "test-utils")]
    verifier_generation: u64,
}

impl<S: BitsCommitmentProver> Deref for ProverPreprocessing<S> {
    type Target = VerifierPreprocessing<S>;
    fn deref(&self) -> &Self::Target {
        &self.verifier
    }
}
impl<S: BitsCommitmentProver> ProverPreprocessing<S> {
    pub fn verifier(&self) -> &VerifierPreprocessing<S> {
        &self.verifier
    }

    /// Rebuilds the verifier view from the immutable committed key so per-request
    /// census, shape, and port-plan caches start empty on the next request.
    /// Fails closed when no committed key is bound.
    pub fn reset_verifier_caches(&mut self) -> Result<(), DomainError>
    where
        S::VerifierSetup: Clone,
    {
        let key = self
            .verifier
            .key()
            .cloned()
            .ok_or(DomainError::NotAdmitted)?;
        let verifier = VerifierPreprocessing::committed(
            key,
            self.verifier.scheme().clone(),
            self.verifier.admission(),
        );
        let _row = verifier.registration()?;
        self.verifier = verifier;
        #[cfg(feature = "test-utils")]
        {
            self.verifier_generation += 1;
        }
        Ok(())
    }

    #[cfg(feature = "test-utils")]
    pub fn verifier_generation(&self) -> u64 {
        self.verifier_generation
    }

    /// Trace options for the parameter set bound by the selected registration.
    pub fn registered_parameters(&self) -> Result<S::TraceParameters, BinaryJoltProverError> {
        let id = self.admission().selected_row().fields().parameter_set;
        u8::try_from(id)
            .ok()
            .and_then(S::registered_parameters)
            .ok_or_else(|| {
                BinaryJoltVerifierError::Descriptor(DomainError::Unknown("parameter set")).into()
            })
    }

    /// Borrowed program rows, and a committed program's state for static reductions and openings.
    pub fn statics(&self) -> &ProverStatic<S> {
        &self.statics
    }

    pub fn prover_setup(&self) -> &S::ProverSetup {
        &self.scheme
    }

    /// Deliberately pairs foreign verifier key material with this prover's static state.
    #[cfg(feature = "test-utils")]
    pub fn with_foreign_key(self, foreign_key: Arc<ProgramKey<S>>) -> Self
    where
        S::VerifierSetup: Clone,
    {
        Self {
            verifier: VerifierPreprocessing::committed(
                foreign_key,
                self.verifier.scheme().clone(),
                self.verifier.admission(),
            ),
            scheme: self.scheme,
            statics: self.statics,
            verifier_generation: 0,
        }
    }

    fn image_words(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.statics.image.iter().copied()
    }

    pub(crate) fn initial_ram_words<'a>(
        &'a self,
        checked: &'a CheckedInputs<'_, S>,
    ) -> impl Iterator<Item = (u64, u64)> + 'a {
        checked
            .input_words()
            .iter()
            .copied()
            .chain(self.image_words())
    }

    /// Initial witness words: public inputs followed by the program image.
    pub fn initial_ram(&self, checked: &CheckedInputs<'_, S>) -> Vec<(u64, u64)> {
        self.initial_ram_words(checked).collect()
    }
    pub fn bytecode(&self) -> &Bytecode {
        self.statics.bytecode.bytecode()
    }
    pub fn shared_bytecode(&self) -> &StaticBytecode {
        &self.statics.bytecode
    }
}

/// Proves the statement using the reference protocol transcript and the supplied kernel registries.
/// Returns the first witness, batch
/// or commitment error; output agreement is checked by the protocol.
pub fn prove<S: BitsCommitmentProver>(
    preprocessing: &ProverPreprocessing<S>,
    statement: &Statement,
    witness: &BinaryJoltWitness,
    backend: &BinaryJoltBackend<F128>,
) -> Result<Vec<u8>, BinaryJoltProverError> {
    prove_with_parameters(
        preprocessing,
        statement,
        witness,
        backend,
        &preprocessing.registered_parameters()?,
    )
}

/// Proves with per-proof trace options while reusing the program's static preprocessing.
pub fn prove_with_parameters<S: BitsCommitmentProver>(
    preprocessing: &ProverPreprocessing<S>,
    statement: &Statement,
    witness: &BinaryJoltWitness,
    backend: &BinaryJoltBackend<F128>,
    parameters: &S::TraceParameters,
) -> Result<Vec<u8>, BinaryJoltProverError> {
    prove_inner::<S, BinaryJoltTranscript>(
        preprocessing,
        statement,
        witness,
        None,
        backend,
        &CpuBackend,
        parameters,
        SourcePreparation::Cpu,
        |_| {},
    )
    .map(|(proof, _)| proof)
}

/// Proves the checked statement using the witness's RAM exponent and final PC.
/// Checks row count, layout and initial RAM before commitment; public outputs remain protocol obligations.
#[cfg(any(test, feature = "test-utils"))]
pub fn prove_with_transcript<S: BitsCommitmentProver, T: PreparedTranscript>(
    preprocessing: &ProverPreprocessing<S>,
    statement: &Statement,
    witness: &BinaryJoltWitness,
    backend: &BinaryJoltBackend,
) -> Result<(Vec<u8>, T), BinaryJoltProverError> {
    prove_inner(
        preprocessing,
        statement,
        witness,
        None,
        backend,
        &CpuBackend,
        &preprocessing.registered_parameters()?,
        SourcePreparation::Cpu,
        |_| {},
    )
}

/// Observes phase boundaries on the canonical proving path without changing its transcript.
/// Names are `admit`, `commit`, the batch labels, `open`, `static_open` and `complete`;
/// a public program has no `memory.image` or `static_open`. Each callback starts the named phase;
/// `complete` ends the openings.
#[cfg(any(test, feature = "test-utils"))]
pub fn prove_observed<S: BitsCommitmentProver>(
    preprocessing: &ProverPreprocessing<S>,
    statement: &Statement,
    witness: &BinaryJoltWitness,
    backend: &BinaryJoltBackend,
    observe: impl FnMut(&'static str),
) -> Result<Vec<u8>, BinaryJoltProverError> {
    prove_inner::<S, BinaryJoltTranscript>(
        preprocessing,
        statement,
        witness,
        None,
        backend,
        &CpuBackend,
        &preprocessing.registered_parameters()?,
        SourcePreparation::Cpu,
        observe,
    )
    .map(|(proof, _)| proof)
}

mod entry;
mod genesis;
pub(crate) use entry::prove_cpu_owned;
use entry::prove_inner;
pub use entry::{
    prove_admitted_in, prove_owned, prove_staged, prove_wide, prove_with_untrusted_advice,
    prove_with_untrusted_advice_in,
};
pub(crate) use execution::bridged::prove_integer_admitted;
#[cfg(feature = "test-utils")]
pub use genesis::prove_admitted_imported;
pub(crate) use genesis::{
    prove_admitted_imported_owned, prove_admitted_with_advice, prove_admitted_with_advice_owned,
};

/// Prepares a cut's committed rows and device views directly from an opaque
/// [`SourceTicket`] before any `SourcePreparation::Cpu`, `trace.relayout`,
/// `family.committed_trace`, or `TraceRows::Host` host witness path runs.
pub fn prepare_resident_cut<S: BitsCommitmentProver>(
    preprocessing: &ProverPreprocessing<S>,
    checked: &CheckedInputs<'_, S>,
    ticket: SourceTicket,
    proving: &impl ProvingBackend,
) -> Result<ResidentRowHandle, BinaryJoltProverError> {
    if checked.preprocessing().program().binding_digest()
        != preprocessing.verifier().program().binding_digest()
        || checked.preprocessing().descriptor_digest()
            != preprocessing.verifier().descriptor_digest()
    {
        return Err(BinaryJoltProverError::Device(Box::new(IoError::new(
            ErrorKind::InvalidInput,
            "resident preparation preprocessing disagrees with checked inputs",
        ))));
    }
    let expected = SourceTicketBinding::from_checked(checked)?;
    if ticket.binding() != expected {
        return Err(BinaryJoltProverError::Device(Box::new(IoError::new(
            ErrorKind::InvalidInput,
            "resident source ticket binding disagrees with admitted statement, role, program, or geometry",
        ))));
    }
    proving.prepare_resident_source(ticket)
}

/// Commits device-resident rows owned by [`ResidentRowHandle`] through the
/// backend's private commitment entry without constructing host `BitsRow`
/// buffers, `SourcePreparation::Cpu`, or `TraceRows::Host`.
pub fn commit_resident_cut<S: BitsCommitmentProver, T: PreparedTranscript, B: ProvingBackend>(
    preprocessing: &ProverPreprocessing<S>,
    checked: &CheckedInputs<'_, S>,
    parameters: &S::TraceParameters,
    rows: ResidentRowHandle,
    proving: &B,
    transcript: &mut T,
) -> Result<(S::Commitment, B::Oracle<S>), BinaryJoltProverError> {
    if checked.preprocessing().program().binding_digest()
        != preprocessing.verifier().program().binding_digest()
    {
        return Err(BinaryJoltProverError::Device(Box::new(IoError::new(
            ErrorKind::InvalidInput,
            "resident commit preprocessing disagrees with checked inputs",
        ))));
    }
    let geometry = BitsGeometry {
        log_rows: checked.families().placement().log_rows(),
    };
    let commit = TraceCommit::<S> {
        setup: &preprocessing.scheme,
        suite: preprocessing.hash_suite(),
        parameters,
        geometry,
        trace_opening: checked.trace_opening(),
    };
    proving
        .commit_resident_trace(commit, rows, transcript)
        .map_err(|error| BinaryJoltProverError::Scheme(Box::new(error)))
}

/// Routes a device-resident [`ResidentRowHandle`] through the strict front
/// adapter, enforcing admitted chain ticks, non-host residency, and
/// [`IntegerRun::validate_front`].
#[cfg(not(target_os = "zkvm"))]
pub fn prove_resident_front<S: BitsCommitmentScheme, T: PreparedTranscript>(
    checked: &CheckedInputs<'_, S>,
    handle: &ResidentRowHandle,
    proving: &impl ProvingBackend,
    transcript: &mut T,
    chains: Option<(&mut KeccakChain<'_>, &mut VectorProver)>,
) -> Result<IntegerRun, BinaryJoltProverError> {
    let (plan, auxiliary) = if checked.bigint_plan().is_some() {
        (checked.bigint_plan(), checked.bigint_auxiliary())
    } else if checked.families().integer_placement().is_some() {
        let prepared = checked.prepared_integer()?;
        (prepared.plan(), prepared.auxiliary())
    } else {
        (None, None)
    };
    ProofExecution::prove_resident_front(
        checked, handle, plan, auxiliary, proving, transcript, chains,
    )
}

fn proof_preamble<S: BitsCommitmentProver, T: PreparedTranscript>(
    checked: &CheckedInputs<'_, S>,
    parameters: &S::TraceParameters,
) -> Result<T, BinaryJoltProverError> {
    tracing::info_span!("rv64i.preamble")
        .in_scope(|| {
            binary_jolt_verifier::bitz::placement::commit_preamble::<S, T>(
                checked,
                S::transcript_parameter_set(parameters),
            )
        })
        .map_err(BinaryJoltVerifierError::from)
        .map_err(BinaryJoltProverError::from)
}

/// Commits and proves an admitted trace; admission has fixed its digit width.
#[expect(
    clippy::too_many_arguments,
    reason = "the admitted inputs of `prove_inner`, passed through unchanged"
)]
fn prove_typed<S: BitsCommitmentProver, T: PreparedTranscript, D: DigitWord>(
    preprocessing: &ProverPreprocessing<S>,
    checked: CheckedInputs<'_, S>,
    log_K_ram: u8,
    trace: TraceRef<'_, D>,
    family: Option<FamilyWitness>,
    backend: &BinaryJoltBackend<F128, D>,
    proving: &impl ProvingBackend,
    parameters: &S::TraceParameters,
    preparation: SourcePreparation,
    mut observe: impl FnMut(&'static str),
) -> Result<(Vec<u8>, T), BinaryJoltProverError> {
    ProofExecution::new(preparation).run(|execution| {
        prove_in_execution(
            preprocessing,
            checked,
            log_K_ram,
            trace,
            family.as_ref().map(|family| (family, None)),
            backend,
            proving,
            parameters,
            execution,
            None,
            &mut observe,
        )
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "checked proof inputs and the owning execution"
)]
fn prove_in_execution<S: BitsCommitmentProver, T: PreparedTranscript, D: DigitWord>(
    preprocessing: &ProverPreprocessing<S>,
    checked: CheckedInputs<'_, S>,
    log_K_ram: u8,
    trace: TraceRef<'_, D>,
    admitted_family: Option<AdmittedFamily<'_>>,
    backend: &BinaryJoltBackend<F128, D>,
    proving: &impl ProvingBackend,
    parameters: &S::TraceParameters,
    execution: &ProofExecution,
    transcript: Option<T>,
    observe: impl FnMut(&'static str),
) -> Result<(Vec<u8>, T), BinaryJoltProverError> {
    prove_in_execution_with(
        preprocessing,
        checked,
        log_K_ram,
        trace,
        admitted_family,
        backend,
        proving,
        parameters,
        execution,
        transcript,
        (),
        observe,
    )
}

struct ResidentBigintGuard<'a, B: ProvingBackend> {
    backend: &'a B,
    proof: ProofScope,
}

impl<B: ProvingBackend> Drop for ResidentBigintGuard<'_, B> {
    fn drop(&mut self) {
        self.backend.release_bigint_resident(self.proof);
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "checked proof inputs and the owning execution"
)]
fn prove_in_execution_with<S: BitsCommitmentProver, T: PreparedTranscript, D: DigitWord>(
    preprocessing: &ProverPreprocessing<S>,
    checked: CheckedInputs<'_, S>,
    log_K_ram: u8,
    trace: TraceRef<'_, D>,
    admitted_family: Option<AdmittedFamily<'_>>,
    backend: &BinaryJoltBackend<F128, D>,
    proving: &impl ProvingBackend,
    parameters: &S::TraceParameters,
    execution: &ProofExecution,
    transcript: Option<T>,
    advice: impl ProverAdvice,
    mut observe: impl FnMut(&'static str),
) -> Result<(Vec<u8>, T), BinaryJoltProverError> {
    proving.check_configuration(checked.layout().configuration())?;
    if !checked.role().has_output()
        && !HaltSuccessor::ends_at(
            preprocessing.bytecode(),
            checked.final_pc(),
            checked.statement().device.panic,
        )
    {
        return Err(BinaryJoltVerifierError::FinalPcNotHalt {
            final_pc: checked.final_pc(),
        }
        .into());
    }
    let (family, admitted_rows) = match admitted_family {
        Some((family, rows)) => (Some(family), rows),
        None => (None, None),
    };
    let trace_setup = tracing::info_span!("rv64i.trace_setup").entered();
    let initialized_rows = match (family, admitted_rows) {
        (Some(family), None)
            if matches!(
                family.bigint_source(),
                Some(BigintRecordSource::Resident(_))
            ) && checked.families().integer_placement().is_none()
                && checked.families().binary().is_empty()
                && checked.families().keccak_ports().is_empty() =>
        {
            None
        }
        (Some(family), None) => Some(family.committed_trace(trace, checked.families())?),
        _ => None,
    };
    let relaid = match &initialized_rows {
        Some(rows) => trace.with_relayout_rows(checked.layout(), Arc::clone(rows))?,
        None => trace.relayout(checked.layout())?,
    };
    let trace = relaid
        .as_ref()
        .map_or(trace, |relaid| relaid.trace_ref(trace));
    drop(trace_setup);
    // Unentered lifetime spans preserve the existing stage-root paths.
    let source_through_slots = tracing::info_span!("rv64i.source_through_router_slots");
    // The producer needs unique ownership of admitted rows after sealing.
    let family_rows = admitted_rows.or(initialized_rows.as_ref());
    // CPU stages borrow the native prefix. Clear stale spare columns if a
    // previously family-carrying witness is re-proved with no family.
    let trace_rows: Option<Arc<[BitsRow]>> =
        if family_rows.is_none() && trace.plane_view().has_family_columns {
            let _clear = tracing::info_span!("rv64i.trace.clear").entered();
            let view = trace.plane_view();
            let mut clean: Arc<[BitsRow]> = view.host_bits()?.to_vec().into();
            clear_spare_columns(Arc::make_mut(&mut clean), view.layout(), view.cycle_count());
            Some(clean)
        } else {
            None
        };
    let trace = match (&trace_rows, family_rows) {
        (Some(rows), _) => trace.with_host_bits(rows),
        (None, Some(rows)) => trace.with_native_prefix(rows)?,
        (None, None) => trace,
    };
    let witness = trace.plane_view();
    let log_rows = checked.log_T()
        + if family.is_some() {
            checked.families().placement().log_committed_sheets()
        } else {
            checked.layout().log_sheets()
        };
    let mut transcript = match transcript {
        Some(transcript) => transcript,
        None => proof_preamble::<S, T>(&checked, parameters)?,
    };
    advice.bind_identity(
        &checked,
        S::transcript_parameter_set(parameters),
        &mut transcript,
    )?;
    let geometry = BitsGeometry { log_rows };
    let trace_commit = || TraceCommit::<S> {
        setup: &preprocessing.scheme,
        suite: preprocessing.hash_suite(),
        parameters,
        geometry,
        trace_opening: checked.trace_opening(),
    };
    observe("commit");
    let setup = tracing::info_span!("rv64i.proof_state").entered();
    let routes = checked
        .preprocessing()
        .route_tensors(checked.layout(), checked.families().has_straddle_load())?;
    let proof_state = preprocessing
        .statics
        .proof_state(trace, &routes)
        .map(|state| state.with_preparation(execution.preparation.clone()));
    #[cfg(feature = "test-utils")]
    let proof_state =
        proof_state.and_then(|state| execution.preparation.step_fault("setup").map(|()| state));
    let mut proof_state =
        proof_state.map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
    proof_state.straddle_present = checked
        .families()
        .straddle_records()
        .map(|count| count.is_some());
    if let Some(family) = family {
        proof_state.straddle_counts = Arc::new(
            family
                .straddle_counts()
                .map_err(|error| BinaryJoltProverError::Prover(error.into()))?,
        );
    }
    drop(setup);
    let rows = witness
        .bits
        .host()
        .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
    let scope = proof_state.proof_scope();
    let _bigint = if checked.families().has_bigint_records() {
        Some(ResidentBigintGuard {
            backend: proving,
            proof: scope,
        })
    } else {
        None
    };
    let (bits_commitment, state) = tracing::info_span!("rv64i.commit").in_scope(|| {
        let replay = proving.prepare_batch_replay(&checked, scope, witness, rows)?;
        tracing::info_span!("commit.pcs")
            .in_scope(|| {
                if let Some(handle) = replay {
                    proving.commit_resident_trace(trace_commit(), handle, &mut transcript)
                } else {
                    let compact = trace.compact_ingress_inputs(rows);
                    let rects = if family.is_some() {
                        checked.families().placement().rects()
                    } else {
                        &[]
                    };
                    proving.ingress_and_commit_compact(
                        &checked,
                        trace_commit(),
                        rows,
                        compact,
                        rects,
                        trace.try_reader(),
                        &mut transcript,
                        CommitExecution::Cpu,
                    )
                }
            })
            .map_err(|error| BinaryJoltProverError::Scheme(Box::new(error)))
    })?;
    let state = if checked.continuation().is_some() {
        proving.defer_trace::<S>(state)
    } else {
        state
    };
    let setup = tracing::info_span!("rv64i.setup").entered();
    let mut kernels = KernelContext::<_, _, BinaryJoltPlane, _>::with_plane(
        backend,
        Box::new(witness),
        proof_state,
    );
    let family = FamilyInput::prepare(family, family_rows)?;
    drop(setup);
    let proved = prove_batches(
        preprocessing,
        &checked,
        &mut kernels,
        transcript,
        state,
        geometry,
        (
            log_K_ram,
            witness.final_pc,
            bits_commitment,
            witness.initial_ram,
            witness.final_ram.as_slice(),
        ),
        witness,
        &mut observe,
        source_through_slots,
        (family, execution),
        advice,
        proving,
    );
    observe("complete");
    tracing::info_span!("rv64i.kernels_finish").in_scope(|| kernels.finish());
    tracing::info_span!("rv64i.host_locals_drop").in_scope(|| {
        if trace_rows.is_some() || initialized_rows.is_some() || relaid.is_some() {
            execution::defer_drop((trace_rows, initialized_rows, relaid));
        }
    });
    proved
}

mod batches;
#[cfg(feature = "test-utils")]
pub mod wire_log;
pub use batches::family_inputs::ResidentFamilyHandle;
#[cfg(all(test, feature = "test-utils"))]
pub(crate) use batches::gf as gf_fixture;
use batches::{prove_batches, FamilyInput};

#[cfg(all(test, feature = "test-utils"))]
mod planner_admission_tests;

#[cfg(all(test, feature = "test-utils"))]
#[expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "fixture construction and verification must succeed"
)]
mod tests;

#[cfg(all(test, feature = "test-utils"))]
mod p7_tests;

#[cfg(all(test, feature = "test-utils"))]
mod coverage_tests;
