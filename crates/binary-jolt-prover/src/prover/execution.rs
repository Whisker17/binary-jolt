use super::backend::BitzInput;
#[cfg(not(target_os = "zkvm"))]
use super::backend::{ResidentRowHandle, SharedBitzAdapter, SharedBitzSource};
use super::*;
use crate::bitz::bridge::committed::CoverageSlot;
#[cfg(not(target_os = "zkvm"))]
use crate::bitz::front::ChainInput;
use crate::bitz::front::{IntegerRun, IntegerSlot};
use crate::family::BigintRecords;
use binary_jolt_transcript::schedule::Output as Wire;
#[cfg(not(target_os = "zkvm"))]
use binary_jolt_verifier::bitz::auxiliary::AuxSource;
#[cfg(not(target_os = "zkvm"))]
use binary_jolt_verifier::bitz::plan::BitzPlan;
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
#[cfg(not(target_os = "zkvm"))]
use binary_jolt_verifier::error::{BinaryJoltVerifierError, ProofDecodeError};
use binary_jolt_verifier::statement::CheckedInputs;

#[path = "bridged.rs"]
pub(crate) mod bridged;

#[cfg(not(target_os = "zkvm"))]
enum JointRequest<'a> {
    Prepared(&'a IntegerSlot),
    Bigint(&'a BigintRecords),
    Resident(&'a ResidentRowHandle),
}

/// One proof's finalization and the selection it was attached with: its source
/// preparation, the record of every proof context it admits and the epochs its
/// commit and outer member took. Built before the commit; [`Self::run`] is the
/// proof's only exit.
pub(super) struct ProofExecution {
    pub(super) preparation: SourcePreparation,
    pub(super) coverage: Option<CoverageSlot>,
}

impl ProofExecution {
    pub(super) fn new(preparation: SourcePreparation) -> Self {
        Self {
            preparation,
            coverage: None,
        }
    }

    pub(super) fn coverage(&self) -> Option<&CoverageSlot> {
        self.coverage.as_ref()
    }

    pub(super) fn prove_integer<T: PreparedTranscript>(
        checked: &CheckedInputs<'_, impl BitsCommitmentScheme>,
        slot: &IntegerSlot,
        proving: &impl ProvingBackend,
        transcript: &mut T,
        wire: &mut Wire,
        #[cfg(not(target_os = "zkvm"))] chains: ChainInput<'_, '_>,
    ) -> Result<IntegerRun, BinaryJoltProverError> {
        let prepared = checked.prepared_integer()?;
        #[cfg(not(target_os = "zkvm"))]
        {
            Self::prove_front(
                checked,
                JointRequest::Prepared(slot),
                prepared.plan(),
                prepared.auxiliary(),
                proving,
                (transcript, Some(wire)),
                chains,
            )
        }
        #[cfg(target_os = "zkvm")]
        {
            let run =
                proving.prove_bitz_stream(checked, BitzInput::Prepared(slot), transcript, wire)?;
            run.validate_front(prepared.plan(), prepared.auxiliary())?;
            Ok(run)
        }
    }

    pub(super) fn prove_bigint<T: PreparedTranscript>(
        checked: &CheckedInputs<'_, impl BitsCommitmentScheme>,
        records: &BigintRecords,
        proving: &impl ProvingBackend,
        transcript: &mut T,
        wire: &mut Wire,
        #[cfg(not(target_os = "zkvm"))] chains: ChainInput<'_, '_>,
    ) -> Result<IntegerRun, BinaryJoltProverError> {
        #[cfg(not(target_os = "zkvm"))]
        {
            Self::prove_front(
                checked,
                JointRequest::Bigint(records),
                checked.bigint_plan(),
                checked.bigint_auxiliary(),
                proving,
                (transcript, Some(wire)),
                chains,
            )
        }
        #[cfg(target_os = "zkvm")]
        {
            let input = BitzInput::Bigint {
                rows: &records.rows,
                witness: &records.witness,
            };
            let run = proving.prove_bitz_stream(checked, input, transcript, wire)?;
            run.validate_front(checked.bigint_plan(), checked.bigint_auxiliary())?;
            Ok(run)
        }
    }

    /// Private strict resident front entry built on [`Self::prove_front`].
    /// Routes a device-resident [`ResidentRowHandle`] through `proving.prove_bitz`,
    /// refuses any host fallback, and enforces [`IntegerRun::validate_front`].
    #[cfg(not(target_os = "zkvm"))]
    pub(crate) fn prove_resident_front<S: BitsCommitmentScheme, T: PreparedTranscript>(
        checked: &CheckedInputs<'_, S>,
        handle: &ResidentRowHandle,
        plan: Option<&BitzPlan>,
        auxiliary: Option<&AuxSource>,
        proving: &impl ProvingBackend,
        transcript: &mut T,
        chains: ChainInput<'_, '_>,
    ) -> Result<IntegerRun, BinaryJoltProverError> {
        let run = Self::prove_front(
            checked,
            JointRequest::Resident(handle),
            plan,
            auxiliary,
            proving,
            (transcript, None),
            chains,
        )?;
        if !run.is_resident() {
            return Err(BinaryJoltVerifierError::from(ProofDecodeError::ProofShape).into());
        }
        Ok(run)
    }

    #[cfg(not(target_os = "zkvm"))]
    fn check_chain_input(
        admitted_shared: bool,
        supplied_shared: Option<bool>,
    ) -> Result<(), BinaryJoltProverError> {
        match supplied_shared {
            Some(true) if admitted_shared => Ok(()),
            None if !admitted_shared => Ok(()),
            _ => Err(BinaryJoltVerifierError::from(ProofDecodeError::ProofShape).into()),
        }
    }

    /// Single joint-driver front dispatch shared by prepared integer, bigint,
    /// and resident routes. Validates `checked.chains()` as the sole source of
    /// shared ticks and routes every shared or resident request through
    /// `proving.prove_bitz` with [`BitzInput::Shared`].
    #[cfg(not(target_os = "zkvm"))]
    fn prove_front<S: BitsCommitmentScheme, T: PreparedTranscript>(
        checked: &CheckedInputs<'_, S>,
        request: JointRequest<'_>,
        plan: Option<&BitzPlan>,
        auxiliary: Option<&AuxSource>,
        proving: &impl ProvingBackend,
        (transcript, wire): (&mut T, Option<&mut Wire>),
        chains: ChainInput<'_, '_>,
    ) -> Result<IntegerRun, BinaryJoltProverError> {
        let admitted_shared = if plan.is_some() {
            let admitted = checked.chains().map_err(BinaryJoltVerifierError::from)?;
            let shared = admitted.has_shared_ticks();
            Self::check_chain_input(
                shared,
                chains.as_ref().map(|(chain, _)| chain.has_shared_ticks()),
            )?;
            shared
        } else {
            false
        };
        let mut chains = chains;
        let source = match request {
            JointRequest::Prepared(slot) => SharedBitzSource::Prepared(slot),
            JointRequest::Bigint(records) => SharedBitzSource::Bigint {
                rows: &records.rows,
                witness: &records.witness,
            },
            JointRequest::Resident(handle) => SharedBitzSource::Resident(handle),
        };
        let input = match (source, chains.as_mut()) {
            (SharedBitzSource::Prepared(slot), None) => BitzInput::Prepared(slot),
            (SharedBitzSource::Bigint { rows, witness }, None) => {
                BitzInput::Bigint { rows, witness }
            }
            (SharedBitzSource::Resident(handle), None) => {
                BitzInput::Shared(SharedBitzAdapter::resident(handle))
            }
            (source, Some(chain)) => BitzInput::Shared(SharedBitzAdapter::new(source, Some(chain))),
        };
        let run = match wire {
            Some(wire) => proving.prove_bitz_stream(checked, input, transcript, wire)?,
            None => proving.prove_bitz(checked, input, transcript)?,
        };
        run.validate_front_with_chains(plan, auxiliary, admitted_shared)?;
        Ok(run)
    }

    /// Runs `prove` and releases the execution.
    pub(super) fn run<R>(
        mut self,
        prove: impl FnOnce(&mut Self) -> Result<R, BinaryJoltProverError>,
    ) -> Result<R, BinaryJoltProverError> {
        prove(&mut self)
    }
}

/// Releases a proof-local `WitnessAdmission`, offloading owned trace/family buffers
/// off the timed proof path while dropping lightweight admissions inline.
pub(super) fn drop_fresh_admission(fresh: Option<WitnessAdmission>) {
    if let Some(fresh) = fresh {
        tracing::info_span!("rv64i.admission_drop").in_scope(|| {
            if fresh.has_owned_buffers() {
                defer_drop(fresh);
            } else {
                drop(fresh);
            }
        });
    }
}

#[cfg(not(any(target_os = "zkvm", feature = "continuation-heap")))]
use std::sync::{
    mpsc::{SyncSender, TrySendError},
    Arc, Condvar, Mutex, OnceLock, PoisonError,
};
#[cfg(not(any(target_os = "zkvm", feature = "continuation-heap")))]
enum DeferredWork {
    Drop(Box<dyn Send + 'static>),
    Flush(Arc<(Mutex<bool>, Condvar)>),
}
#[cfg(not(any(target_os = "zkvm", feature = "continuation-heap")))]
static DROPPER: OnceLock<Option<SyncSender<DeferredWork>>> = OnceLock::new();

#[cfg(not(any(target_os = "zkvm", feature = "continuation-heap")))]
fn init_deferred_drop_worker() -> Option<&'static SyncSender<DeferredWork>> {
    use std::sync::mpsc;
    use std::thread::Builder;

    DROPPER
        .get_or_init(|| {
            let (tx, rx) = mpsc::sync_channel::<DeferredWork>(1);
            Builder::new()
                .name("prover-deferred-drop".to_owned())
                .spawn(move || {
                    while let Ok(item) = rx.recv() {
                        match item {
                            DeferredWork::Drop(value) => drop(value),
                            DeferredWork::Flush(barrier) => {
                                let (lock, cvar) = &*barrier;
                                *lock.lock().unwrap_or_else(PoisonError::into_inner) = true;
                                cvar.notify_all();
                            }
                        }
                    }
                })
                .ok()
                .map(|_| tx)
        })
        .as_ref()
}

/// Starts the background drop worker during program setup so it is never
/// spawned lazily on the first block request.
pub(crate) fn warm_deferred_drop_worker() {
    #[cfg(not(any(target_os = "zkvm", feature = "continuation-heap")))]
    let _ = init_deferred_drop_worker();
}

/// Hands a large host buffer off to a single bounded background drop worker
/// so multi-GiB `munmap` / TLB shootdowns do not stall timed proof spans.
pub(super) fn defer_drop<T: Send + 'static>(value: T) {
    #[cfg(any(target_os = "zkvm", feature = "continuation-heap"))]
    {
        drop(value);
    }
    #[cfg(not(any(target_os = "zkvm", feature = "continuation-heap")))]
    {
        let sender = init_deferred_drop_worker();
        if let Some(tx) = sender {
            if let Err(err) = tx.send(DeferredWork::Drop(Box::new(value))) {
                drop(err.0);
            }
        } else {
            drop(value);
        }
    }
}

/// Waits up to a bounded deadline until every buffer already queued on
/// `prover-deferred-drop` has been dropped and explicitly acknowledged by the
/// worker. Fails closed if the worker stopped or did not acknowledge in time.
pub(crate) fn flush_deferred_drops() -> Result<(), &'static str> {
    #[cfg(not(any(target_os = "zkvm", feature = "continuation-heap")))]
    if let Some(Some(tx)) = DROPPER.get() {
        use std::thread;
        use std::time::{Duration, Instant};

        let timeout = if thread::panicking() {
            Duration::from_secs(2)
        } else {
            Duration::from_secs(15)
        };
        let deadline = Instant::now() + timeout;
        let state = Arc::new((Mutex::new(false), Condvar::new()));
        let mut message = DeferredWork::Flush(Arc::clone(&state));
        loop {
            match tx.try_send(message) {
                Ok(()) => break,
                Err(TrySendError::Disconnected(_)) => {
                    return Err("prover-deferred-drop worker stopped unexpectedly");
                }
                Err(TrySendError::Full(unsent)) => {
                    message = unsent;
                    let remaining = deadline.saturating_duration_since(Instant::now());
                    if remaining.is_zero() {
                        return Err("prover-deferred-drop flush send timed out");
                    }
                    thread::sleep(remaining.min(Duration::from_millis(1)));
                }
            }
        }
        let (lock, cvar) = &*state;
        let mut done = lock.lock().unwrap_or_else(PoisonError::into_inner);
        while !*done {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err("prover-deferred-drop flush timed out");
            }
            let (guard, waited) = cvar
                .wait_timeout(done, remaining)
                .unwrap_or_else(PoisonError::into_inner);
            done = guard;
            if waited.timed_out() && !*done {
                return Err("prover-deferred-drop flush timed out");
            }
        }
    }
    Ok(())
}

#[cfg(feature = "test-utils")]
pub(crate) fn defer_drop_for_test<T: Send + 'static>(value: T) {
    defer_drop(value);
}

#[cfg(test)]
mod tests {
    use super::defer_drop;
    use std::sync::{Arc, Condvar, Mutex, PoisonError};
    use std::time::Duration;

    struct Signal(Arc<(Mutex<bool>, Condvar)>);

    impl Drop for Signal {
        fn drop(&mut self) {
            let (lock, cvar) = &*self.0;
            *lock.lock().unwrap_or_else(PoisonError::into_inner) = true;
            cvar.notify_all();
        }
    }

    // keep: (a) deferred host drops execute and release owned resources
    #[test]
    fn defer_drop_releases_owned_values() {
        let state = Arc::new((Mutex::new(false), Condvar::new()));
        defer_drop(Signal(Arc::clone(&state)));
        let (lock, cvar) = &*state;
        let guard = lock.lock().unwrap_or_else(PoisonError::into_inner);
        let (guard, _) = cvar
            .wait_timeout_while(guard, Duration::from_secs(5), |done| !*done)
            .unwrap_or_else(PoisonError::into_inner);
        assert!(*guard);
    }

    #[cfg(not(target_os = "zkvm"))]
    mod front_tests {
        use super::super::ProofExecution;
        use crate::bitz::front::{FrontTicket, FrontTicketKey, FrontTicketMeta, IntegerRun};
        use crate::prover::backend::{BitzInput, CpuBackend, ResidentRowHandle, SharedBitzAdapter};
        use binary_jolt_verifier::bitz::auxiliary::AuxSource;
        use binary_jolt_verifier::bitz::plan::{AuxRoot, BitzVersion, Levels};

        // keep: (e) Reject dropped or mismatched shared-tick chain inputs against admitted CheckedInputs::chains
        #[test]
        fn front_chain_input_matches_admitted_shared_ticks() {
            assert!(ProofExecution::check_chain_input(true, Some(true)).is_ok());
            assert!(ProofExecution::check_chain_input(false, None).is_ok());
            for (admitted, supplied) in [
                (true, None),
                (true, Some(false)),
                (false, Some(true)),
                (false, Some(false)),
            ] {
                assert!(ProofExecution::check_chain_input(admitted, supplied).is_err());
            }
        }

        // keep: (e) Resident IntegerRun enforces validate_front predicates and refuses host-only consumers
        #[test]
        fn resident_integer_run_validates_front_and_blocks_host_escape() {
            let key = FrontTicketKey {
                descriptor: [1; 32],
                statement: [2; 32],
                program: [3; 32],
                suite: 1,
                placement: [4; 32],
                plan: 1,
                proof: 1,
                cut: 1,
                arena: 1,
                generation: 1,
            };
            let meta = FrontTicketMeta {
                arithmetic_present: false,
                auxiliary_source: None,
                auxiliary_committed: false,
                auxiliary_pending: false,
                has_auxiliary_proof: false,
                has_normalized_auxiliary: false,
                decoder_separated: true,
                shared_ticks: false,
            };
            let run = IntegerRun::from_resident_ticket(FrontTicket::new(key, meta.clone(), 7_u64));
            assert!(run.is_resident());
            assert!(run.validate_front(None, None).is_ok());
            assert!(run.validate_front_with_chains(None, None, false).is_ok());
            assert!(run.validate_front_with_chains(None, None, true).is_err());
            assert!(run.host_normalized().is_err());
            assert!(run.validate_auxiliary(false).is_err());
            assert!(run.validate_auxiliary(true).is_err());

            // AuxSource mismatch fails validate_front.
            if let Ok(levels) = Levels::checked(16, &[8, 8], &BitzVersion::DEFAULT) {
                if let Ok(Some(root)) = AuxRoot::planned(&levels, &BitzVersion::DEFAULT) {
                    if let Ok(Some(aux)) = AuxSource::new(&levels, Some(&root)) {
                        assert!(run.validate_front(None, Some(&aux)).is_err());
                    }
                }
            }

            // Zero generation ticket fails validate_front.
            let mut bad_key = key;
            bad_key.generation = 0;
            let bad_run = IntegerRun::from_resident_ticket(FrontTicket::new(bad_key, meta, 8_u64));
            assert!(bad_run.validate_front(None, None).is_err());

            // SharedBitzAdapter::resident exposes handle and has no shared ticks.
            let handle = ResidentRowHandle::new(9_u64);
            let adapter = SharedBitzAdapter::resident(&handle);
            assert!(adapter.resident_handle().is_some());
            assert!(!adapter.has_shared_ticks());
            let _ = BitzInput::Shared(adapter);
            let _ = CpuBackend;
        }
    }
}
