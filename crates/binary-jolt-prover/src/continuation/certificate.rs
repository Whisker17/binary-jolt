use super::{resources, seal::SealSnapshot, ChunkingError, ProvenChunk};
use crate::error::BinaryJoltProverError;
use binary_jolt_verifier::{
    continuation::Continuation,
    hash_suite::HashSuite,
    join::ChunkProof,
    snapshot::{SnapshotCertificate, SnapshotContext, SnapshotRequest},
    verifier::VerifiedChunk,
};
use jolt_field::CanonicalBytes;
use std::{
    error::Error as StdError,
    io::{Error as IoError, Result as IoResult},
    marker::PhantomData,
    rc::Rc,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{sync_channel, Receiver, SyncSender},
        Arc, Mutex, PoisonError,
    },
    thread::{self, Builder, JoinHandle},
};

const WORKER_AUTH_DOMAIN: &[u8] = b"binary-jolt.c2.worker-auth.v1";

/// Computes the 32-byte domain-separated, length-framed SHA3-256 worker
/// authorization digest over the verified seam pair, generation, and seals.
/// This is a local consistency check outside every protocol transcript.
pub fn worker_authorization_digest(
    context: &SnapshotContext,
    generation: u64,
    out: &SnapshotRequest,
    input: &SnapshotRequest,
    seals: &[[u8; 32]; 2],
) -> Result<[u8; 32], ChunkingError> {
    if context.cut == 0
        || generation == 0
        || out.chunk.checked_add(1) != Some(context.cut)
        || input.chunk != context.cut
        || out.snapshot != input.snapshot
    {
        return Err(ChunkingError::Dimension);
    }
    out.validate()?;
    input.validate()?;
    let mut payload = Vec::with_capacity(9_000);
    push_framed(&mut payload, WORKER_AUTH_DOMAIN);
    push_framed(&mut payload, &context.identity.session_id(false));
    push_framed(&mut payload, &context.key_digest);
    payload.extend_from_slice(&context.cut.to_le_bytes());
    payload.extend_from_slice(&generation.to_le_bytes());

    payload.push(out.snapshot.n());
    payload.extend_from_slice(&out.snapshot.root());
    match out.snapshot.samples() {
        None => payload.extend_from_slice(&0_u32.to_le_bytes()),
        Some(samples) => {
            payload.extend_from_slice(&2_u32.to_le_bytes());
            for sample in samples {
                let mut buf = [0_u8; 16];
                sample.to_bytes_le(&mut buf);
                payload.extend_from_slice(&buf);
            }
        }
    }

    for request in [out, input] {
        payload.extend_from_slice(&request.chunk.to_le_bytes());
        payload.extend_from_slice(&(request.row_point.len() as u32).to_le_bytes());
        for &coord in &request.row_point {
            let mut buf = [0_u8; 16];
            coord.to_bytes_le(&mut buf);
            payload.extend_from_slice(&buf);
        }
        for &coord in &request.column_point {
            let mut buf = [0_u8; 16];
            coord.to_bytes_le(&mut buf);
            payload.extend_from_slice(&buf);
        }
        for &col in request.columns.as_ref() {
            let mut buf = [0_u8; 16];
            col.to_bytes_le(&mut buf);
            payload.extend_from_slice(&buf);
        }
    }

    push_framed(&mut payload, &seals[0]);
    push_framed(&mut payload, &seals[1]);
    Ok(HashSuite::Sha3_256.digest(&payload))
}

fn push_framed(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(bytes);
}

pub(super) enum ChunkReceipt {
    Verified(VerifiedChunk),
}

impl ChunkReceipt {
    fn request_in(&self) -> Option<&SnapshotRequest> {
        match self {
            Self::Verified(receipt) => receipt.request_in(),
        }
    }

    fn request_out(&self) -> Option<&SnapshotRequest> {
        match self {
            Self::Verified(receipt) => receipt.request_out(),
        }
    }

    fn seal(&self) -> Option<[u8; 32]> {
        match self {
            Self::Verified(receipt) => receipt.seal(),
        }
    }
}

pub(super) struct CertificateInput {
    pub context: SnapshotContext,
    pub generation: u64,
    pub authorization: [u8; 32],
    pub out: SnapshotRequest,
    pub input: SnapshotRequest,
    pub seals: [[u8; 32]; 2],
}

impl CertificateInput {
    pub fn new(
        context: SnapshotContext,
        generation: u64,
        previous: &ChunkReceipt,
        receipt: &ChunkReceipt,
    ) -> Result<Self, ChunkingError> {
        let out = previous
            .request_out()
            .ok_or(ChunkingError::Dimension)?
            .clone();
        let input = receipt
            .request_in()
            .ok_or(ChunkingError::Dimension)?
            .clone();
        let seals = [
            previous.seal().ok_or(ChunkingError::Dimension)?,
            receipt.seal().ok_or(ChunkingError::Dimension)?,
        ];
        let authorization =
            worker_authorization_digest(&context, generation, &out, &input, &seals)?;
        Ok(Self {
            context,
            generation,
            authorization,
            out,
            input,
            seals,
        })
    }

    pub fn open(&self, snapshot: SealSnapshot) -> Result<SnapshotCertificate, ChunkingError> {
        // Recompute authorization from immutable seam inputs before opening.
        let expected = worker_authorization_digest(
            &self.context,
            self.generation,
            &self.out,
            &self.input,
            &self.seals,
        )?;
        if expected != self.authorization {
            snapshot.cancel();
            return Err(ChunkingError::Dimension);
        }
        tracing::info_span!(
            "continuation.certificate.open",
            chunk = u64::from(self.context.cut)
        )
        .in_scope(|| {
            resources::record_snapshot("opening_snapshot", snapshot.host());
            let result = snapshot.prove_certificate_authorized(
                &self.context,
                self.generation,
                self.authorization,
                &self.out,
                &self.input,
                &self.seals,
            );
            resources::record_snapshot("opening_snapshot", None);
            result
        })
    }
}

type CertificateResult = Result<SnapshotCertificate, ChunkingError>;

struct Job {
    snapshot: SealSnapshot,
    input: CertificateInput,
    result: SyncSender<CertificateResult>,
}

type WorkerThread = (SyncSender<Job>, JoinHandle<()>);

type CancelHook = Arc<dyn Fn() + Send + Sync>;

/// Opens snapshot certificates on one worker, using the snapshot's backend.
/// Construct and use the worker outside Rayon. Submission waits if the worker
/// still has a certificate to open.
pub struct CertificateWorker {
    thread: Option<WorkerThread>,
    cancelled: Arc<AtomicBool>,
    active_cancel: Arc<Mutex<Option<CancelHook>>>,
    warm: bool,
    caller: PhantomData<Rc<()>>,
}

fn cancelled_error() -> ChunkingError {
    worker_error(IoError::other("snapshot certificate worker cancelled"))
}

impl CertificateWorker {
    pub fn new() -> IoResult<Self> {
        Self::new_with_policy(false)
    }

    pub fn new_warm() -> IoResult<Self> {
        Self::new_with_policy(true)
    }

    pub(crate) const fn is_warm(&self) -> bool {
        self.warm
    }

    fn new_with_policy(warm: bool) -> IoResult<Self> {
        if rayon::current_thread_index().is_some() {
            return Err(IoError::other(
                "certificate worker must start outside Rayon",
            ));
        }
        let (submit, jobs) = sync_channel::<Job>(0);
        let cancelled = Arc::new(AtomicBool::new(false));
        let worker_cancelled = Arc::clone(&cancelled);
        let active_cancel: Arc<Mutex<Option<CancelHook>>> = Arc::new(Mutex::new(None));
        let worker_active = Arc::clone(&active_cancel);
        let dispatch = tracing::dispatcher::get_default(Clone::clone);
        let worker = Builder::new()
            .name("snapshot-certificate".into())
            .stack_size(16 << 20)
            .spawn(move || {
                tracing::dispatcher::with_default(&dispatch, || {
                    for job in jobs {
                        if worker_cancelled.load(Ordering::Acquire) {
                            job.snapshot.cancel();
                            let _ = job.result.send(Err(cancelled_error()));
                            continue;
                        }
                        let hook = job.snapshot.cancel_handle();
                        {
                            let mut guard =
                                worker_active.lock().unwrap_or_else(PoisonError::into_inner);
                            (*guard).clone_from(&hook);
                        }
                        if worker_cancelled.load(Ordering::Acquire) {
                            let _ = worker_active
                                .lock()
                                .unwrap_or_else(PoisonError::into_inner)
                                .take();
                            job.snapshot.cancel();
                            let _ = job.result.send(Err(cancelled_error()));
                            continue;
                        }
                        let result = tracing::info_span!(
                            "continuation.certificate.worker",
                            chunk = u64::from(job.input.context.cut)
                        )
                        .in_scope(|| job.input.open(job.snapshot));
                        let _ = worker_active
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner)
                            .take();
                        let published = if worker_cancelled.load(Ordering::Acquire) {
                            if let Some(cancel) = hook {
                                cancel();
                            }
                            Err(cancelled_error())
                        } else {
                            result
                        };
                        let _ = job.result.send(published);
                    }
                });
            })?;
        Ok(Self {
            thread: Some((submit, worker)),
            cancelled,
            active_cancel,
            warm,
            caller: PhantomData,
        })
    }

    /// Closes submission, invalidates queued and in-flight work (including both
    /// copy destinations via the active snapshot hook), drains the worker, and
    /// ensures no cancelled or buffered certificate can be released by `PendingChunk::finish`.
    pub fn cancel_and_drain(&mut self) {
        if self.warm {
            crate::prover::latch_warm_teardown(true);
        }
        self.cancelled.store(true, Ordering::Release);
        let hook = self
            .active_cancel
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if let Some(cancel) = hook {
            cancel();
        }
        if let Some((submit, worker)) = self.thread.take() {
            drop(submit);
            if !self.warm {
                let _ = worker.join();
            } else if let Err(payload) = worker.join() {
                crate::prover::record_warm_teardown_fault(|| {
                    "snapshot certificate worker panicked".to_owned()
                });
                crate::prover::dispose_panic_payload(payload);
            }
        }
    }

    pub(super) fn submit(
        &self,
        snapshot: SealSnapshot,
        input: CertificateInput,
    ) -> Result<PendingCertificate, ChunkingError> {
        if self.cancelled.load(Ordering::Acquire) {
            snapshot.cancel();
            return Err(cancelled_error());
        }
        let Some((submit, _)) = &self.thread else {
            snapshot.cancel();
            return Err(worker_error(IoError::other(
                "snapshot certificate worker closed",
            )));
        };
        let (result, receive) = sync_channel(1);
        tracing::info_span!("continuation.certificate.submit")
            .in_scope(|| {
                submit.send(Job {
                    snapshot,
                    input,
                    result,
                })
            })
            .map_err(|_| worker_error(IoError::other("snapshot certificate worker stopped")))?;
        Ok(PendingCertificate::Scheduled {
            result: receive,
            cancelled: Arc::clone(&self.cancelled),
        })
    }
}

impl Drop for CertificateWorker {
    fn drop(&mut self) {
        if let Some((submit, worker)) = self.thread.take() {
            if !self.warm {
                drop(submit);
                let _ = worker.join();
                return;
            }
            let _lease = crate::prover::enter_warm_teardown_lease(
                thread::panicking() || self.cancelled.load(Ordering::Acquire),
            );
            drop(submit);
            if let Err(payload) = worker.join() {
                crate::prover::record_warm_teardown_fault(|| {
                    "snapshot certificate worker panicked".to_owned()
                });
                crate::prover::dispose_panic_payload(payload);
            }
        }
    }
}

fn worker_error(error: impl StdError + Send + Sync + 'static) -> ChunkingError {
    BinaryJoltProverError::Scheme(Box::new(error)).into()
}

pub(super) enum PendingCertificate {
    Ready(SnapshotCertificate),
    Scheduled {
        result: Receiver<CertificateResult>,
        cancelled: Arc<AtomicBool>,
    },
}

impl PendingCertificate {
    pub(super) fn resolve(self, chunk: u32) -> Result<SnapshotCertificate, ChunkingError> {
        match self {
            Self::Ready(certificate) => Ok(certificate),
            Self::Scheduled { result, cancelled } => {
                if rayon::current_thread_index().is_some() {
                    return Err(worker_error(IoError::other(
                        "certificate wait must run outside Rayon",
                    )));
                }
                if cancelled.load(Ordering::Acquire) {
                    return Err(cancelled_error());
                }
                let certificate = tracing::info_span!("continuation.certificate.wait", chunk)
                    .in_scope(|| result.recv())
                    .map_err(worker_error)??;
                if cancelled.load(Ordering::Acquire) {
                    return Err(cancelled_error());
                }
                Ok(certificate)
            }
        }
    }
}

/// A verified chunk waiting for its incoming snapshot certificate. A certificate
/// error invalidates the execution, including previously published chunks.
pub struct PendingChunk {
    pub(super) chunk: ChunkProof,
    pub(super) certificate: Option<PendingCertificate>,
}

impl PendingChunk {
    /// Waits outside Rayon for the certificate before releasing the proof.
    pub fn finish(self) -> Result<ProvenChunk, ChunkingError> {
        let chunk = self
            .chunk
            .statement
            .continuation
            .as_ref()
            .map_or(0, Continuation::index);
        let certificate = self
            .certificate
            .map(|pending| pending.resolve(chunk))
            .transpose()?;
        Ok(ProvenChunk {
            chunk: self.chunk,
            certificate,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::continuation::ResidentSnapshot;
    use binary_jolt_arith::Configuration;
    use binary_jolt_kernels::column_pass::column_pass;
    use binary_jolt_pcs::snapshot::Snapshot;
    use binary_jolt_verifier::{
        snapshot::SnapshotIdentity,
        transcript::{Identity, ProgramMode},
    };
    use jolt_field::F128;
    use std::sync::{Barrier, Condvar};

    struct BlockingSnapshot {
        id: SnapshotIdentity,
        entered: Arc<Barrier>,
        cancelled: Arc<(Mutex<bool>, Condvar)>,
    }

    impl ResidentSnapshot for BlockingSnapshot {
        fn identity(&self) -> SnapshotIdentity {
            self.id
        }

        fn cancel(&self) {
            let (lock, cvar) = &*self.cancelled;
            *lock.lock().unwrap_or_else(PoisonError::into_inner) = true;
            cvar.notify_all();
        }

        fn cancel_handle(&self) -> Option<Arc<dyn Fn() + Send + Sync>> {
            let state = Arc::clone(&self.cancelled);
            Some(Arc::new(move || {
                let (lock, cvar) = &*state;
                *lock.lock().unwrap_or_else(PoisonError::into_inner) = true;
                cvar.notify_all();
            }))
        }

        fn prove_certificate(
            self: Box<Self>,
            context: &SnapshotContext,
            out: &SnapshotRequest,
            input: &SnapshotRequest,
            seals: &[[u8; 32]; 2],
        ) -> Result<SnapshotCertificate, ChunkingError> {
            let _ = self.entered.wait();
            let (lock, cvar) = &*self.cancelled;
            let mut flag = lock.lock().unwrap_or_else(PoisonError::into_inner);
            while !*flag {
                flag = cvar.wait(flag).unwrap_or_else(PoisonError::into_inner);
            }
            drop(flag);
            let cpu = Snapshot::commit(&[1_u64; 32])?;
            Ok(cpu.prove_certificate(context, out, input, seals)?)
        }
    }

    fn sample_input(cpu: &Snapshot) -> CertificateInput {
        let context = SnapshotContext {
            identity: Identity::new(Configuration::RV64I, ProgramMode::Public, 1),
            key_digest: [5; 32],
            cut: 1,
        };
        let req = |chunk, seed: u128| {
            let row_point = vec![F128::from_raw(seed); 3];
            #[expect(clippy::unwrap_used, reason = "fixed 32-word snapshot fixture")]
            let columns = Box::new(column_pass(cpu.rows(), &row_point).unwrap());
            SnapshotRequest {
                chunk,
                snapshot: cpu.identity(),
                row_point,
                column_point: [F128::from_raw(seed + 1); 8],
                columns,
            }
        };
        let (out, input) = (req(0, 7), req(1, 19));
        let seals = [[1; 32], [2; 32]];
        #[expect(clippy::unwrap_used, reason = "valid adjacent cut fixture")]
        let authorization = worker_authorization_digest(&context, 1, &out, &input, &seals).unwrap();
        CertificateInput {
            context,
            generation: 1,
            authorization,
            out,
            input,
            seals,
        }
    }

    // keep: (e) cancel_and_drain propagates to both in-flight and buffered certificates so neither can resolve Ok.
    #[test]
    #[expect(clippy::unwrap_used, reason = "deterministic cancellation race test")]
    fn cancel_and_drain_rejects_in_flight_and_buffered_certificates() {
        let cpu = Snapshot::commit(&[1_u64; 32]).unwrap();
        let entered = Arc::new(Barrier::new(2));
        let cancelled = Arc::new((Mutex::new(false), Condvar::new()));
        let snap = SealSnapshot::Resident(Box::new(BlockingSnapshot {
            id: cpu.identity(),
            entered: Arc::clone(&entered),
            cancelled: Arc::clone(&cancelled),
        }));

        // In-flight cancellation race: worker is blocked mid-open until cancel_and_drain fires its cancel_handle.
        let mut worker = CertificateWorker::new().unwrap();
        let pending = worker.submit(snap, sample_input(&cpu)).unwrap();
        let _ = entered.wait();
        worker.cancel_and_drain();
        assert!(*cancelled.0.lock().unwrap());
        assert!(pending.resolve(1).is_err());

        // Buffered-completion cancellation race: submit a second blocking job on the
        // rendezvous channel and wait on its entry barrier so job 1 is guaranteed to
        // have finished open() and buffered Ok(cert) before cancel_and_drain runs.
        let mut worker2 = CertificateWorker::new().unwrap();
        let snap_buffered = SealSnapshot::Host(Box::new(Snapshot::commit(&[1_u64; 32]).unwrap()));
        let pending_buffered = worker2.submit(snap_buffered, sample_input(&cpu)).unwrap();
        let entered2 = Arc::new(Barrier::new(2));
        let cancelled2 = Arc::new((Mutex::new(false), Condvar::new()));
        let snap_gate = SealSnapshot::Resident(Box::new(BlockingSnapshot {
            id: cpu.identity(),
            entered: Arc::clone(&entered2),
            cancelled: Arc::clone(&cancelled2),
        }));
        let pending_gate = worker2.submit(snap_gate, sample_input(&cpu)).unwrap();
        let _ = entered2.wait();
        worker2.cancel_and_drain();
        assert!(*cancelled2.0.lock().unwrap());
        assert!(pending_buffered.resolve(1).is_err());
        assert!(pending_gate.resolve(1).is_err());
    }
}
