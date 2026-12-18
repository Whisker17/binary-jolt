//! Ownership of staged trace rows, committed oracles and their opening dispatch.

use std::error::Error as StdError;
use std::fmt::{Debug, Formatter, Result as FmtResult};
use std::io::Error as IoError;
use std::ptr;
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::{self, scope, Builder};

use binary_jolt_arith::family::segments::Rect;
use binary_jolt_arith::BitsRow;
use binary_jolt_pcs::backend::CheckedCommitShape;
use binary_jolt_prover::commitment::{BitsCommitmentProver, CommitExecution, PcsDispatchError};
use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_prover::plane::{BinaryWitnessView, CompactIngressInputs, CycleReader, DigitWord};
#[cfg(feature = "cuda")]
use binary_jolt_prover::prover::backend::AuxiliaryCommitted;
use binary_jolt_prover::prover::{
    latch_warm_teardown, latch_warm_teardown_join, CpuBackend, CpuKernels, ProvingBackend,
    TraceCommit, TraceOpeningRequest, TraceRows,
};
use binary_jolt_transcript::schedule::Output as WireOutput;
use binary_jolt_verifier::bitz::auxiliary::AuxSource;
use binary_jolt_verifier::commitment::BitsWire;
use binary_jolt_verifier::statement::{CheckedInputs, FamilyDescriptor};
use binary_jolt_verifier::transcript::PreparedTranscript;
use jolt_field::F128;

use super::front::commit::ResidentTraceLease;
use super::proving::{spawn_prebuild, OverlapPrebuildGuard};
use super::{device, CudaOracle, CudaResidentRows, CudaSession, DeviceOracle, ProofBinding};
use crate::device::telemetry::Stage;
use crate::device::whir::{
    self, FoldedAuxiliaryOracle, FoldedWhirError, PopulatedAuxiliaryRows, RecordRows,
    RecordRowsLease, RowsClaim, WhirWorkspace,
};
use crate::device::{
    expand, ConstantSuffix, DeviceTable, ExpandSource, ExpandedTrace, OpError, PendingPrebuild,
    Prebuilt,
};
#[cfg(all(test, feature = "cuda"))]
use crate::device::{CpuWords, GpuError};

impl CudaResidentRows {
    pub(super) fn matches(&self, workspace: &Arc<WhirWorkspace>, host: &Arc<[BitsRow]>) -> bool {
        self.claimed.belongs_to(workspace)
            && Arc::ptr_eq(&self.host, host)
            && host.len() == self.claimed.rows()
    }
}

/// Committed rows that a [`CudaSession`] keeps for its trace expansion. They
/// share the claim under which ingress staged them, so no other ingress can
/// replace the region's contents before expansion publishes the trace under
/// that claim, whether the CPU or the device committed them.
pub(super) struct StagedRows {
    /// The staged host rows, held so that their address stays theirs.
    pub(super) host: Arc<[BitsRow]>,
    pub(super) claim: RowsClaim,
    pub(super) owner: Arc<()>,
    pub(super) cpu_committed: bool,
}

impl StagedRows {
    pub(super) fn new(resident: &CudaResidentRows) -> Self {
        Self {
            host: Arc::clone(&resident.host),
            claim: resident.claimed.share(),
            owner: Arc::new(()),
            cpu_committed: false,
        }
    }

    /// Whether the region still holds these rows under `workspace`'s claim
    /// and they begin with the witness's `native` rows.
    pub(super) fn holds(&self, workspace: &Arc<WhirWorkspace>, native: &[BitsRow]) -> bool {
        self.claim.belongs_to(workspace)
            && ptr::eq(self.host.as_ptr(), native.as_ptr())
            && native.len() <= self.host.len()
    }
}

impl Debug for StagedRows {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("StagedRows")
            .field("rows", &self.host.len())
            .finish_non_exhaustive()
    }
}

pub(super) fn scheme(error: impl StdError + Send + Sync + 'static) -> PcsDispatchError {
    PcsDispatchError::Scheme(Box::new(error))
}

/// The scheme's CPU commit of `host`.
fn commit_on_cpu<S: BitsCommitmentProver, T: PreparedTranscript>(
    commit: TraceCommit<'_, S>,
    host: &Arc<[BitsRow]>,
    transcript: &mut T,
    execution: CommitExecution,
    expansion_owner: Option<Arc<()>>,
    record_rows: Option<RecordRowsLease>,
) -> Result<(S::Commitment, CudaOracle<S>), PcsDispatchError> {
    S::commit_dispatched(
        commit.setup,
        commit.suite,
        commit.parameters,
        commit.geometry,
        commit.trace_opening,
        host,
        transcript,
        execution,
    )
    .map(|(commitment, state)| {
        (
            commitment,
            CudaOracle::Host {
                binding: None,
                state,
                expansion_owner,
                record_rows,
            },
        )
    })
}

pub(super) struct CudaAuxiliaryCommitted {
    pub(super) source: AuxSource,
    pub(super) oracle: FoldedAuxiliaryOracle,
}

impl CudaAuxiliaryCommitted {
    pub(super) fn commit<T: PreparedTranscript>(
        source: &AuxSource,
        rows: PopulatedAuxiliaryRows,
        transcript: &mut T,
        wire: Option<&mut WireOutput>,
    ) -> Result<(Vec<u8>, Self), BinaryJoltProverError> {
        let (root, oracle) = rows.commit(transcript).map_err(device)?;
        if let Some(out) = wire {
            out.append("bitz.auxiliary", "digest", &root.root);
            if !root.samples.is_empty() {
                out.fields("bitz.auxiliary.samples", &root.samples);
            }
        }
        let mut commitment = Vec::new();
        BitsWire::write(&root, &mut commitment);
        Ok((
            commitment,
            Self {
                source: source.clone(),
                oracle,
            },
        ))
    }
}

pub(super) struct CompactCommitInput<'a, D: DigitWord> {
    pub(super) rows: &'a Arc<[BitsRow]>,
    pub(super) compact: Option<CompactIngressInputs<'a>>,
    pub(super) rects: &'a [Rect],
    pub(super) reader: Option<CycleReader<'a, D>>,
}

/// Runs the host BitZ arithmetic with a standalone device auxiliary slot.
#[cfg(feature = "cuda")]
pub(super) struct HostBitzWithDeviceAuxiliary<'session, 'device>(
    pub(super) &'session CudaSession<'device>,
);

#[cfg(feature = "cuda")]
impl ProvingBackend for HostBitzWithDeviceAuxiliary<'_, '_> {
    type Oracle<S: BitsCommitmentProver> = S::DispatchState;
    type Resident = ();

    fn from_host_state<S: BitsCommitmentProver>(state: S::DispatchState) -> S::DispatchState {
        state
    }

    fn host_state<S: BitsCommitmentProver>(
        state: S::DispatchState,
    ) -> Result<S::DispatchState, S::DispatchState> {
        Ok(state)
    }

    fn commit_bitz_auxiliary<T: PreparedTranscript>(
        &self,
        source: &AuxSource,
        rows: Arc<[[u64; 4]]>,
        transcript: &mut T,
    ) -> Result<AuxiliaryCommitted, BinaryJoltProverError> {
        self.0.commit_bitz_auxiliary(source, rows, transcript)
    }
}

struct StrictTeardownUnwindGuard;

impl Drop for StrictTeardownUnwindGuard {
    fn drop(&mut self) {
        if thread::panicking() {
            latch_warm_teardown(true);
        }
    }
}

type PrebuildResult<T> = Result<Option<T>, &'static str>;
type CommitWithPrebuild<C, E, T> = (Result<C, E>, PrebuildResult<T>);

trait PendingSlot {
    type Output;

    fn try_take_ready(&self) -> Option<Self::Output>;

    fn finish(self) -> PrebuildResult<Self::Output>;
}

impl PendingSlot for PendingPrebuild {
    type Output = Prebuilt;

    fn try_take_ready(&self) -> Option<Prebuilt> {
        PendingPrebuild::try_take_ready(self)
    }

    fn finish(self) -> PrebuildResult<Prebuilt> {
        PendingPrebuild::finish(self)
    }
}

struct CommitPrebuilds<'a, 's, P: PendingSlot> {
    prepared: &'a mut Option<P::Output>,
    pending: &'a mut Option<P>,
    worker: &'a mut OverlapPrebuildGuard<'s, P::Output>,
}

impl<P: PendingSlot> CommitPrebuilds<'_, '_, P> {
    fn try_take_ready(&mut self) -> Option<P::Output> {
        self.prepared
            .take()
            .or_else(|| self.pending.as_ref().and_then(PendingSlot::try_take_ready))
            .or_else(|| self.worker.try_take_ready())
    }

    fn finish_pending(&mut self) -> Option<PrebuildResult<P::Output>> {
        if self.pending.is_none() {
            return None;
        }
        let join_latch = latch_warm_teardown_join();
        let _wait = tracing::info_span!("cuda.expand.producer_join").entered();
        let result = self.pending.take().map(PendingSlot::finish);
        if matches!(result, Some(Err(_))) {
            latch_warm_teardown(true);
        } else if let Some(latch) = join_latch {
            latch.release();
        }
        result
    }

    fn retire_strict(&mut self) -> PrebuildResult<P::Output> {
        let mut built = self.prepared.take();
        let mut error = None;
        if let Some(result) = self.finish_pending() {
            match result {
                Ok(Some(prebuilt)) if built.is_none() => built = Some(prebuilt),
                Ok(_) => {}
                Err(err) => error = Some(err),
            }
        }
        if self.worker.is_some() {
            let join_latch = latch_warm_teardown_join();
            let _wait = tracing::info_span!("cuda.expand.prebuild_join").entered();
            match self.worker.finish() {
                Ok(Some(prebuilt)) => {
                    if let Some(latch) = join_latch {
                        latch.release();
                    }
                    if built.is_none() {
                        built = Some(prebuilt);
                    }
                }
                Ok(None) => {
                    if let Some(latch) = join_latch {
                        latch.release();
                    }
                }
                Err(err) => {
                    latch_warm_teardown(true);
                    let _ = error.get_or_insert(err);
                }
            }
        }
        match error {
            Some(err) => Err(err),
            None => Ok(built),
        }
    }
}

fn commit_with_prebuild<P: PendingSlot, C, E>(
    mut prebuilds: CommitPrebuilds<'_, '_, P>,
    stage_enabled: bool,
    mut stage: impl FnMut(&mut P::Output),
    commit: impl FnOnce(Option<&mut dyn FnMut()>) -> Result<C, E>,
) -> CommitWithPrebuild<C, E, P::Output> {
    let mut staged = None;
    let committed = if stage_enabled {
        let mut stage_during_commit = || {
            if let Some(mut prebuilt) = prebuilds.try_take_ready() {
                stage(&mut prebuilt);
                staged = Some(prebuilt);
            }
        };
        commit(Some(&mut stage_during_commit))
    } else {
        commit(None)
    };
    if committed.is_err() {
        latch_warm_teardown(true);
    }
    let built = prebuilds.retire_strict().map(|late| staged.or(late));
    (committed, built)
}

impl CudaSession<'_> {
    pub(super) fn record_rows_lease(&self) -> Option<Arc<RecordRows>> {
        self.record_rows
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_ref()?
            .upgrade()
    }

    pub(super) fn committed_record_rows(
        &self,
        expanded: &RowsClaim,
        integer_rows: Option<&Arc<[BitsRow]>>,
    ) -> Result<Option<DeviceTable<F128>>, BinaryJoltProverError> {
        let Some(records) = self.record_rows_lease() else {
            return Ok(None);
        };
        if !records.matches(self.context.whir_workspace(), expanded, integer_rows) {
            return Ok(None);
        }
        let Some(id) = self.context.device().plan.committed_rows() else {
            return Ok(None);
        };
        let len = expanded
            .rows()
            .checked_mul(2)
            .ok_or_else(|| device(OpError::Address))?;
        let table = self
            .context
            .reserve(id, len)
            .map_err(device)?
            .into_read_only();
        Ok(Some(table))
    }

    pub(super) fn stage_ingress<'a>(
        &self,
        rows: TraceRows<'a, CudaResidentRows>,
    ) -> Result<TraceRows<'a, CudaResidentRows>, BinaryJoltProverError> {
        self.stage_ingress_compact(rows, None, &[])
    }

    pub(super) fn stage_ingress_compact<'a>(
        &self,
        rows: TraceRows<'a, CudaResidentRows>,
        compact: Option<CompactIngressInputs<'_>>,
        rects: &[Rect],
    ) -> Result<TraceRows<'a, CudaResidentRows>, BinaryJoltProverError> {
        let workspace = self.context.whir_workspace();
        let host = match rows {
            TraceRows::Host(host) => host,
            TraceRows::Resident { host, resident } => {
                if !resident.matches(workspace, host) {
                    return Err(device(FoldedWhirError::Binding));
                }
                return Ok(TraceRows::Resident { host, resident });
            }
        };
        // A second proof may not displace rows that a live proof has yet to
        // expand. A running expansion has taken its rows out of the session,
        // and their claim refuses the upload below.
        {
            let mut staged = self.staged.lock().unwrap_or_else(PoisonError::into_inner);
            drop(staged.take_if(|rows| rows.can_replace()));
            if staged.is_some() {
                return Err(device(FoldedWhirError::Claimed));
            }
        }
        let Some(offset) = whir::rows_offset(&self.context.device().plan, host.len()) else {
            self.allow_host("ingress")?;
            return Ok(TraceRows::Host(host));
        };
        #[cfg(feature = "cuda")]
        let compact_claimed = {
            let staged = self
                .staged_ingress
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take();
            let expand_gate = self
                .expand_gate
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take();
            let result = match compact {
                Some(inputs) => whir::stage_rows_compact_or_staged(
                    &self.context,
                    offset,
                    host,
                    inputs,
                    rects,
                    staged,
                )
                .map_err(device),
                None if staged.is_some() => self
                    .context
                    .drain_staged_ingress()
                    .map_err(device)
                    .map(|()| None),
                None => Ok(None),
            };
            if let Some(gate) = expand_gate {
                if result.is_ok() {
                    gate.signal_ready();
                } else {
                    gate.cancel();
                }
            }
            result?
        };
        #[cfg(not(feature = "cuda"))]
        let compact_claimed = {
            let _ = (compact, rects);
            None
        };
        let claimed = match compact_claimed {
            Some(claimed) => claimed,
            None => whir::stage_rows(&self.context, offset, host.len(), host.as_flattened())
                .map_err(device)?,
        };
        self.record(0);
        Ok(TraceRows::Resident {
            host,
            resident: CudaResidentRows {
                proof: None,
                claimed,
                host: Arc::clone(host),
            },
        })
    }

    pub(super) fn ingress_and_commit_compact_stream<
        S: BitsCommitmentProver,
        T: PreparedTranscript,
        D: DigitWord,
    >(
        &self,
        checked: &CheckedInputs<'_, S>,
        commit: TraceCommit<'_, S>,
        input: CompactCommitInput<'_, D>,
        transcript: &mut T,
        execution: CommitExecution,
    ) -> Result<(S::Commitment, CudaOracle<S>), PcsDispatchError> {
        let CompactCommitInput {
            rows,
            compact,
            rects,
            reader,
        } = input;
        let Some(stream) = self.stream.as_ref() else {
            let staged = self
                .ingress_compact(checked, TraceRows::Host(rows), compact, rects)
                .map_err(|error| PcsDispatchError::Scheme(Box::new(error)))?;
            return self.commit_trace_with(commit, staged, transcript, execution, None);
        };
        let strict_teardown = self.context.is_strict_teardown();
        if !strict_teardown {
            let mut pending = stream.take_pending(rows);
            if let Some(job) = pending.as_ref() {
                job.boost();
            }
            stream.set_host_quiet(false);
            let mut prepared = stream.take_prepared(rows);
            let upload_bytes = self.context.device().plan.upload_bytes();
            let prebuild = self.shape.expand_layout().zip(reader);
            let stage_layout = self
                .shape
                .expand_layout_for(checked.families())
                .filter(|layout| {
                    layout.can_stage_at_commit()
                        && (!self.shape.has_bitz_layouts()
                            || (self.is_strict() && checked.families().has_integer_records()))
                });
            let (committed, built) = scope(|threads| {
                let mut worker = None;
                let staged = self.checked_ingress(checked, || {
                    worker = prebuild.and_then(|(layout, reader)| {
                        if upload_bytes == 0 || prepared.is_some() || pending.is_some() {
                            return None;
                        }
                        let dispatch = tracing::dispatcher::get_default(Clone::clone);
                        let build = move || {
                            tracing::dispatcher::with_default(&dispatch, || {
                                let span =
                                    tracing::info_span!("continuation.expand.prebuild.overlap");
                                let _entered = span.enter();
                                stream.build_input(layout, upload_bytes, rows, &reader)
                            })
                        };
                        spawn_prebuild(|| Builder::new().spawn_scoped(threads, build))
                    });
                    self.stage_ingress_compact(TraceRows::Host(rows), compact, rects)
                });
                let mut built = None;
                let mut collect = || {
                    prepared.take().or_else(|| {
                        if let Some(job) = pending.take() {
                            let _wait = tracing::info_span!("cuda.expand.producer_join").entered();
                            job.finish().ok().flatten()
                        } else {
                            worker.take().and_then(|worker| {
                                let _wait =
                                    tracing::info_span!("cuda.expand.prebuild_join").entered();
                                worker.join().ok().flatten()
                            })
                        }
                    })
                };
                let committed = staged
                    .map_err(|error| PcsDispatchError::Scheme(Box::new(error)))
                    .and_then(|staged| {
                        if let Some(layout) = stage_layout {
                            let mut stage_during_commit = || {
                                if let Some(mut prebuilt) = collect() {
                                    prebuilt.stage_on(&self.context, layout, stream);
                                    built = Some(prebuilt);
                                }
                            };
                            self.commit_trace_with(
                                commit,
                                staged,
                                transcript,
                                execution,
                                Some(&mut stage_during_commit),
                            )
                        } else {
                            self.commit_trace_with(commit, staged, transcript, execution, None)
                        }
                    });
                let built = built.or_else(collect);
                (committed, built)
            });
            let mut committed = committed?;
            if let (CudaOracle::Device(device), Some(input)) = (&mut committed.1, built) {
                device.oracle.prebuilt = Some(stream.bind_prebuilt(input));
            }
            return Ok(committed);
        }
        let mut pending = stream.take_pending_warm(rows);
        let _pending_unwind = StrictTeardownUnwindGuard;
        if let Some(job) = pending.as_ref() {
            job.boost();
        }
        stream.set_host_quiet(false);
        let mut prepared = stream.take_prepared(rows);
        let upload_bytes = self.context.device().plan.upload_bytes();
        let prebuild = self.shape.expand_layout().zip(reader);
        let stage_layout = self
            .shape
            .expand_layout_for(checked.families())
            .filter(|layout| {
                layout.can_stage_at_commit()
                    && (!self.shape.has_bitz_layouts()
                        || (self.is_strict() && checked.families().has_integer_records()))
            });
        let (committed, built) = scope(|threads| {
            let mut worker = OverlapPrebuildGuard::new(true);
            let staged = self.checked_ingress(checked, || {
                worker.set(prebuild.and_then(|(layout, reader)| {
                    if upload_bytes == 0 || prepared.is_some() || pending.is_some() {
                        return None;
                    }
                    let ready = Arc::new(Mutex::new(None));
                    let ready_slot = Arc::clone(&ready);
                    let dispatch = tracing::dispatcher::get_default(Clone::clone);
                    let build = move || {
                        let built = tracing::dispatcher::with_default(&dispatch, || {
                            let span = tracing::info_span!("continuation.expand.prebuild.overlap");
                            let _entered = span.enter();
                            stream.build_input(layout, upload_bytes, rows, &reader)
                        });
                        drop(dispatch);
                        if let Some(prebuilt) = built {
                            *ready_slot.lock().unwrap_or_else(PoisonError::into_inner) =
                                Some(prebuilt);
                        }
                    };
                    spawn_prebuild(|| Builder::new().spawn_scoped(threads, build))
                        .map(|handle| (handle, ready))
                }));
                self.stage_ingress_compact(TraceRows::Host(rows), compact, rects)
            });
            commit_with_prebuild(
                CommitPrebuilds {
                    prepared: &mut prepared,
                    pending: &mut pending,
                    worker: &mut worker,
                },
                stage_layout.is_some(),
                |prebuilt| {
                    if let Some(layout) = stage_layout {
                        prebuilt.stage_on(&self.context, layout, stream);
                    }
                },
                |after_encode| {
                    staged
                        .map_err(|error| PcsDispatchError::Scheme(Box::new(error)))
                        .and_then(|staged| {
                            self.commit_trace_with(
                                commit,
                                staged,
                                transcript,
                                execution,
                                after_encode,
                            )
                        })
                },
            )
        });
        let mut committed = committed?;
        let built = match built {
            Ok(prebuilt) => prebuilt,
            Err(message) => return Err(scheme(IoError::other(message))),
        };
        if let (CudaOracle::Device(device), Some(input)) = (&mut committed.1, built) {
            device.oracle.prebuilt = Some(stream.bind_prebuilt(input));
        }
        Ok(committed)
    }

    pub(super) fn commit_trace_with<S: BitsCommitmentProver, T: PreparedTranscript>(
        &self,
        commit: TraceCommit<'_, S>,
        rows: TraceRows<'_, CudaResidentRows>,
        transcript: &mut T,
        execution: CommitExecution,
        after_encode: Option<&mut dyn FnMut()>,
    ) -> Result<(S::Commitment, CudaOracle<S>), PcsDispatchError> {
        let binding = self
            .proofs
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .commit(&rows)?;
        let proof = binding.as_ref().map(|binding| binding.proof);
        let mut committed = self.track_for(proof, Stage::Commit, || {
            self.measure(1, || {
                self.commit_rows(commit, rows, transcript, execution, after_encode)
            })
        })?;
        *committed.1.binding() = binding;
        self.check_strict_bigint_commit_shape(committed.1.device_shape())
            .map_err(scheme)?;
        #[cfg(feature = "cuda")]
        self.bind_bitz_trace(&committed.1, transcript);
        Ok(committed)
    }

    pub(super) fn commit_rows<S: BitsCommitmentProver, T: PreparedTranscript>(
        &self,
        commit: TraceCommit<'_, S>,
        rows: TraceRows<'_, CudaResidentRows>,
        transcript: &mut T,
        execution: CommitExecution,
        after_encode: Option<&mut dyn FnMut()>,
    ) -> Result<(S::Commitment, CudaOracle<S>), PcsDispatchError> {
        let (host, resident) = match rows {
            TraceRows::Host(host) => {
                self.allow_host("whir.commit").map_err(scheme)?;
                return commit_on_cpu(commit, host, transcript, execution, None, None);
            }
            TraceRows::Resident { host, resident } => (host, resident),
        };
        if !resident.matches(self.context.whir_workspace(), host) {
            return Err(scheme(FoldedWhirError::Binding));
        }
        // Later stages borrow the staged rows under the commit's claim.
        let owner = self.keep_rows_after_commit().then(|| {
            let staged = StagedRows::new(&resident);
            let owner = Arc::clone(&staged.owner);
            *self.staged.lock().unwrap_or_else(PoisonError::into_inner) = Some(staged);
            owner
        });
        self.commit_resident(
            commit,
            (host, resident),
            transcript,
            execution,
            owner.as_ref(),
            after_encode,
        )
        .inspect_err(|_| self.release_staged(owner.as_ref()))
    }

    /// Private resident trace commit entry of the resident front. Validates session owner,
    /// arena/generation, enrolled ready event, exact row bounds, and WHIR
    /// output non-overlap from `ResidentTraceLease` without borrowing or
    /// comparing any host `Arc<[BitsRow]>`, synchronizes `ready_event` before
    /// commit reads, and returns a strict-compatible [`DeviceOracle`] binding.
    pub(super) fn commit_resident_handle<S: BitsCommitmentProver, T: PreparedTranscript>(
        &self,
        commit: TraceCommit<'_, S>,
        lease: ResidentTraceLease,
        binding: Arc<ProofBinding>,
        transcript: &mut T,
    ) -> Result<(S::Commitment, CudaOracle<S>), PcsDispatchError> {
        let session = self.resident_session_binding();
        let expected_rows = 1_usize
            .checked_shl(commit.geometry.log_rows as u32)
            .ok_or_else(|| scheme(FoldedWhirError::Geometry))?;
        lease
            .validate(&self.context, &session, expected_rows)
            .map_err(scheme)?;
        let types = S::whir().ok_or(PcsDispatchError::UnsupportedScheme)?;
        let parameters = (types.parameters)(commit.parameters);
        let shape = CheckedCommitShape::trace(commit.geometry, parameters, commit.trace_opening)
            .map_err(|_| scheme(FoldedWhirError::Geometry))?
            .with_hash_suite(commit.suite);
        if !whir::admits(&self.context.device().plan, &shape) {
            return Err(PcsDispatchError::MissingResidentLease);
        }
        lease
            .synchronize_ready(&self.context, &session)
            .map_err(scheme)?;
        let staged = if lease.expanded.is_some() {
            let host = binding
                .rows
                .as_ref()
                .and_then(|rows| rows.upgrade())
                .filter(|rows| rows.len() == expected_rows)
                .ok_or_else(|| scheme(FoldedWhirError::Binding))?;
            Some(StagedRows {
                host,
                claim: lease.claimed.share(),
                owner: Arc::new(()),
                cpu_committed: false,
            })
        } else {
            None
        };
        let record_rows = staged
            .as_ref()
            .filter(|_| self.shape.holds_record_rows())
            .map(|rows| RecordRowsLease::new(&lease.claimed, Arc::clone(&rows.host)));
        let generation = lease.generation;
        let (commitment, oracle) = {
            let _span = tracing::info_span!("cuda.whir.commit").entered();
            whir::commit_claimed(&self.context, lease.claimed, shape.clone(), transcript)
                .inspect_err(|_| self.poison_resident_generation(generation))
                .map_err(scheme)?
        };
        if let Some(expanded) = lease.expanded {
            *self.expanded.lock().unwrap_or_else(PoisonError::into_inner) = Some(expanded);
            *self.staged.lock().unwrap_or_else(PoisonError::into_inner) = staged;
            *self
                .record_rows
                .lock()
                .unwrap_or_else(PoisonError::into_inner) =
                record_rows.as_ref().map(RecordRowsLease::downgrade);
            self.record(4);
        }
        self.record(1);
        self.note_whir_commit_completion();
        Ok((
            (types.commitment)(commitment),
            CudaOracle::Device(Box::new(DeviceOracle {
                binding: Some(binding),
                shape,
                oracle: oracle.retain_record_rows(record_rows),
            })),
        ))
    }

    /// Commits ingress's rows: on the device when the plan admits the commit,
    /// and on the CPU otherwise.
    fn commit_resident<S: BitsCommitmentProver, T: PreparedTranscript>(
        &self,
        commit: TraceCommit<'_, S>,
        (host, resident): (&Arc<[BitsRow]>, CudaResidentRows),
        transcript: &mut T,
        execution: CommitExecution,
        expansion_owner: Option<&Arc<()>>,
        after_encode: Option<&mut dyn FnMut()>,
    ) -> Result<(S::Commitment, CudaOracle<S>), PcsDispatchError> {
        let device = S::whir().and_then(|types| {
            let parameters = (types.parameters)(commit.parameters);
            CheckedCommitShape::trace(commit.geometry, parameters, commit.trace_opening)
                .ok()
                .map(|shape| shape.with_hash_suite(commit.suite))
                .filter(|shape| whir::admits(&self.context.device().plan, shape))
                .map(|shape| (types, shape))
        });
        let record_rows = self.shape.holds_record_rows().then(|| {
            let lease = RecordRowsLease::new(&resident.claimed, Arc::clone(host));
            *self
                .record_rows
                .lock()
                .unwrap_or_else(PoisonError::into_inner) = Some(lease.downgrade());
            lease
        });
        let Some((types, shape)) = device else {
            self.allow_host("whir.commit").map_err(scheme)?;
            // The staged readers and oracle keep any shares they still need.
            drop(resident);
            let result = commit_on_cpu(
                commit,
                host,
                transcript,
                execution,
                expansion_owner.cloned(),
                record_rows,
            );
            if result.is_ok() {
                self.mark_cpu_reduce_rows(expansion_owner);
            }
            return result;
        };
        let committed_shape = shape.clone();
        let (commitment, oracle) = {
            let _span = tracing::info_span!("cuda.whir.commit").entered();
            whir::commit_claimed_with(
                &self.context,
                resident.claimed,
                shape,
                transcript,
                after_encode,
            )
            .map_err(scheme)?
        };
        self.record(1);
        self.note_whir_commit_completion();
        Ok((
            (types.commitment)(commitment),
            CudaOracle::Device(Box::new(DeviceOracle {
                binding: None,
                shape: committed_shape,
                oracle: oracle.retain_record_rows(record_rows),
            })),
        ))
    }

    pub(super) fn open_rows<S: BitsCommitmentProver, T: PreparedTranscript>(
        &self,
        setup: &S::ProverSetup,
        oracle: CudaOracle<S>,
        request: TraceOpeningRequest<'_, '_, S>,
        transcript: &mut T,
        wire: &mut WireOutput,
    ) -> Result<(), PcsDispatchError> {
        let oracle = match oracle {
            CudaOracle::Host {
                state,
                expansion_owner,
                record_rows,
                ..
            } => {
                self.release_staged(expansion_owner.as_ref());
                drop(record_rows);
                self.allow_host("whir.open").map_err(scheme)?;
                return CpuBackend.open_trace_stream(setup, state, request, transcript, wire);
            }
            CudaOracle::Device(device) => device.oracle,
        };
        if !oracle.belongs_to(self.context.whir_workspace()) {
            return Err(scheme(FoldedWhirError::Binding));
        }
        drop(self.take_staged());
        drop(
            self.record_rows
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take(),
        );
        let Some(types) = S::whir() else {
            return Err(PcsDispatchError::DeviceOracle);
        };
        match request {
            TraceOpeningRequest::Public(trace) => {
                oracle.open_stream(trace, transcript, wire).map_err(scheme)
            }
            TraceOpeningRequest::Committed {
                trace,
                static_state: state,
                statics,
            } => oracle
                .open_committed_stream(
                    (types.static_state)(state),
                    trace,
                    statics,
                    transcript,
                    wire,
                )
                .map_err(scheme),
        }
        .inspect_err(|_| {
            let generation = self.resident_session_binding().active_generation;
            if generation != 0 {
                self.poison_resident_generation(generation);
            }
        })?;
        self.note_whir_main_open_completion();
        Ok(())
    }

    pub(super) fn release_staged(&self, owner: Option<&Arc<()>>) {
        if let Some(owner) = owner {
            let mut staged = self.staged.lock().unwrap_or_else(PoisonError::into_inner);
            drop(staged.take_if(|rows| Arc::ptr_eq(&rows.owner, owner)));
        }
    }

    pub(super) fn take_staged(&self) -> Option<StagedRows> {
        self.staged
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
    }

    /// Expands the trace words into the shape's expansion tables when the
    /// shape declared them and ingress staged this witness's rows: committed
    /// rows that begin with the witness's native rows, which family growth
    /// sheets may follow. Leaves the CPU's words as the only copy otherwise.
    pub(super) fn expand_trace<D: DigitWord>(
        &self,
        kernels: &CpuKernels<'_, D>,
        witness: BinaryWitnessView<'_>,
        native: &[BitsRow],
        staged: StagedRows,
        late: Option<&FamilyDescriptor>,
    ) -> Result<Option<ExpandedTrace>, BinaryJoltProverError> {
        let Some(layout) = late.map_or_else(
            || self.shape.expand_layout(),
            |families| self.shape.expand_layout_for(families),
        ) else {
            return Ok(None);
        };
        let Ok(reader) = kernels.session().cycle_reader(witness) else {
            return Ok(None);
        };
        let suffix = ConstantSuffix::of_reader(&reader, witness.cycle_count());
        let source = ExpandSource {
            layout: witness.layout(),
            bytecode: witness.bytecode().rows(),
            rows: native,
            claim: staged.claim,
            cycles: witness.cycle_count(),
            ram_trace: self.shape.memory_trace(),
            truth: &reader,
            suffix,
        };
        let scope = kernels.session().proof_scope();
        let expanded = expand(&self.context, layout, source, self.stream.as_ref())
            .map_err(device)?
            .map(|trace| trace.bind_proof(scope));
        if expanded.is_some() {
            let existing = self.reserved_replay_invocation(scope);
            self.clear_proof_router_state();
            // Preserve a Z2 ReplayTargets::invocation() reservation already
            // saved before scatter; otherwise draw from Z2's single monotonic
            // replay invocation counter before any outer/router stage runs.
            let invocation = match existing {
                Some(invocation) => invocation,
                None => crate::device::schedule::ram::ports::indexed::replay::next_invocation()
                    .map_err(device)?,
            };
            self.reserve_replay_invocation(scope, invocation);
        }
        if expanded.is_some() && self.stream.is_some() {
            // Expansion checked the witness against the planned bytecode before staging.
            let mut history = self.proofs.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(binding) = &self.binding {
                history.program = Some(binding.program);
            }
        }
        Ok(expanded)
    }

    /// Expands and publishes the trace under the lock shared with its readers
    /// and openings.
    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn publish_expansion<T: CpuWords>(
        &self,
        source: ExpandSource<'_, T>,
    ) -> Result<(), GpuError> {
        let Some(layout) = self.shape.expand_layout() else {
            return Ok(());
        };
        let mut slot = self.expanded.lock().unwrap_or_else(PoisonError::into_inner);
        let expanded = expand(&self.context, layout, source, self.stream.as_ref())?;
        if expanded.is_some() {
            self.record(4);
        }
        *slot = expanded;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::any::Any;
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc::channel;
    use std::sync::{Arc, Condvar, Mutex, PoisonError};
    use std::thread::scope;
    use std::time::Duration;

    use binary_jolt_prover::prover::{
        latch_warm_teardown_join, WarmFaultScope, WarmRequestFault, WarmTeardownWatchdog,
    };
    use tracing::span::{Attributes, Id, Record};
    use tracing::{Dispatch, Event, Metadata, Subscriber};

    use super::super::proving::OverlapPrebuildGuard;
    use super::{
        commit_with_prebuild, CommitPrebuilds, PendingSlot, PrebuildResult,
        StrictTeardownUnwindGuard,
    };

    struct TestPending<T> {
        ready: Arc<Mutex<Option<T>>>,
        retired: Arc<AtomicBool>,
        watchdog: Option<Arc<LatchWatchdog>>,
        drop_observed_latch: Option<Arc<AtomicBool>>,
        finish_result: Option<PrebuildResult<T>>,
    }

    impl<T> PendingSlot for TestPending<T> {
        type Output = T;

        fn try_take_ready(&self) -> Option<T> {
            self.ready.try_lock().ok().and_then(|mut slot| slot.take())
        }

        fn finish(mut self) -> PrebuildResult<T> {
            self.retired.store(true, Ordering::Release);
            if let Some(result) = self.finish_result.take() {
                return result;
            }
            Ok(self
                .ready
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take())
        }
    }

    impl<T> Drop for TestPending<T> {
        fn drop(&mut self) {
            if let (Some(watchdog), Some(observed)) = (&self.watchdog, &self.drop_observed_latch) {
                observed.store(watchdog.is_latched(), Ordering::Release);
            }
        }
    }

    struct PanicOnProducerJoinEnter;

    impl Subscriber for PanicOnProducerJoinEnter {
        fn enabled(&self, _metadata: &Metadata<'_>) -> bool {
            true
        }

        fn new_span(&self, span: &Attributes<'_>) -> Id {
            if span.metadata().name() == "cuda.expand.producer_join" {
                Id::from_u64(2)
            } else {
                Id::from_u64(1)
            }
        }

        fn record(&self, _span: &Id, _values: &Record<'_>) {}

        fn record_follows_from(&self, _span: &Id, _follows: &Id) {}

        fn event(&self, _event: &Event<'_>) {}

        fn enter(&self, span: &Id) {
            assert!(
                *span != Id::from_u64(2),
                "simulated producer join span panic"
            );
        }

        fn exit(&self, _span: &Id) {}
    }

    #[derive(Default)]
    struct LatchState {
        next_token: u64,
        request: Option<bool>,
        joins: Vec<u64>,
    }

    #[derive(Default)]
    struct LatchWatchdog {
        state: Mutex<LatchState>,
        notify: Condvar,
    }

    impl LatchWatchdog {
        fn is_latched(&self) -> bool {
            let state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            state.request.is_some() || !state.joins.is_empty()
        }

        fn is_fault_latched(&self) -> bool {
            self.state
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .request
                == Some(true)
        }

        fn join_count(&self) -> usize {
            self.state
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .joins
                .len()
        }

        fn wait_joins(&self, expected: usize) -> bool {
            let guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            let (guard, _) = self
                .notify
                .wait_timeout_while(guard, Duration::from_secs(2), |state| {
                    state.joins.len() < expected
                })
                .unwrap_or_else(PoisonError::into_inner);
            guard.joins.len() >= expected
        }

        fn wait_latched(&self) -> bool {
            let guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            let (guard, _) = self
                .notify
                .wait_timeout_while(guard, Duration::from_secs(2), |state| {
                    state.request.is_none() && state.joins.is_empty()
                })
                .unwrap_or_else(PoisonError::into_inner);
            guard.request.is_some() || !guard.joins.is_empty()
        }

        fn wait_fault_latched(&self) -> bool {
            let guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            let (guard, _) = self
                .notify
                .wait_timeout_while(guard, Duration::from_secs(2), |state| {
                    state.request != Some(true)
                })
                .unwrap_or_else(PoisonError::into_inner);
            guard.request == Some(true)
        }
    }

    impl WarmTeardownWatchdog for LatchWatchdog {
        fn latch_request(&self, fault: bool) {
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            let needs_arm = match state.request {
                None => true,
                Some(is_fault) => fault && !is_fault,
            };
            if needs_arm {
                state.request = Some(fault);
                self.notify.notify_all();
            }
        }

        fn latch_request_join(&self) -> Option<u64> {
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            state.next_token = state.next_token.wrapping_add(1);
            let token = state.next_token;
            state.joins.push(token);
            self.notify.notify_all();
            Some(token)
        }

        fn release_request_join(&self, token: u64) {
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(index) = state.joins.iter().position(|&id| id == token) {
                let _ = state.joins.swap_remove(index);
                self.notify.notify_all();
            }
        }

        fn enter_scoped(&self, _fault: bool) -> Box<dyn Any + Send> {
            Box::new(())
        }
    }

    // keep: (b) strict commit latches teardown before joins, stages ready slots without waiting,
    // retires workers after commit, and latches before pending drop on join-span panic.
    #[test]
    fn strict_commit_latches_before_prebuild_join() {
        let watchdog = Arc::new(LatchWatchdog::default());
        let hook = Arc::clone(&watchdog);
        let fault = Arc::new(WarmRequestFault::default());
        let _scope = WarmFaultScope::enter_with_watchdog(fault, hook);
        let staged = AtomicBool::new(false);
        let (committed, built) = scope(|threads| {
            let mut prepared: Option<bool> = None;
            let mut pending: Option<TestPending<bool>> = None;
            let ready = Arc::new(Mutex::new(None));
            let ready_slot = Arc::clone(&ready);
            let worker_watchdog = Arc::clone(&watchdog);
            let handle = threads.spawn(move || {
                let latched = worker_watchdog.wait_fault_latched();
                *ready_slot.lock().unwrap_or_else(PoisonError::into_inner) = Some(latched);
            });
            let mut worker = OverlapPrebuildGuard::new(true);
            worker.set(Some((handle, ready)));
            commit_with_prebuild(
                CommitPrebuilds {
                    prepared: &mut prepared,
                    pending: &mut pending,
                    worker: &mut worker,
                },
                true,
                |_| staged.store(true, Ordering::Release),
                |after_encode| -> Result<(), &'static str> {
                    if let Some(hook) = after_encode {
                        hook();
                    }
                    assert!(!watchdog.is_latched());
                    Err("simulated root download failure")
                },
            )
        });
        assert!(committed.is_err());
        assert_eq!(built, Ok(Some(true)));
        assert!(!staged.load(Ordering::Acquire));

        let ready_retired = Arc::new(AtomicBool::new(false));
        let mut prepared: Option<u8> = None;
        let mut pending = Some(TestPending {
            ready: Arc::new(Mutex::new(Some(9_u8))),
            retired: Arc::clone(&ready_retired),
            watchdog: None,
            drop_observed_latch: None,
            finish_result: None,
        });
        let mut worker = OverlapPrebuildGuard::new(true);
        let mut staged_ready = false;
        let (committed, built) = commit_with_prebuild(
            CommitPrebuilds {
                prepared: &mut prepared,
                pending: &mut pending,
                worker: &mut worker,
            },
            true,
            |_| staged_ready = true,
            |after_encode| -> Result<(), &'static str> {
                if let Some(hook) = after_encode {
                    hook();
                }
                assert!(!ready_retired.load(Ordering::Acquire));
                Ok(())
            },
        );
        assert!(committed.is_ok());
        assert!(staged_ready);
        assert!(ready_retired.load(Ordering::Acquire));
        assert_eq!(built, Ok(Some(9)));

        let panic_retired = Arc::new(AtomicBool::new(false));
        let mut prepared: Option<u8> = None;
        let mut pending = Some(TestPending {
            ready: Arc::new(Mutex::new(Some(11_u8))),
            retired: Arc::clone(&panic_retired),
            watchdog: None,
            drop_observed_latch: None,
            finish_result: Some(Err("expansion prebuild worker panicked")),
        });
        let mut worker = OverlapPrebuildGuard::new(true);
        let (committed, built) = commit_with_prebuild(
            CommitPrebuilds {
                prepared: &mut prepared,
                pending: &mut pending,
                worker: &mut worker,
            },
            true,
            |_| {},
            |after_encode| -> Result<(), &'static str> {
                if let Some(hook) = after_encode {
                    hook();
                }
                Ok(())
            },
        );
        assert!(committed.is_ok());
        assert!(panic_retired.load(Ordering::Acquire));
        assert_eq!(built, Err("expansion prebuild worker panicked"));

        let unwind_watchdog = Arc::new(LatchWatchdog::default());
        let unwind_hook = Arc::clone(&unwind_watchdog);
        let unwind_fault = Arc::new(WarmRequestFault::default());
        let _unwind_scope = WarmFaultScope::enter_with_watchdog(unwind_fault, unwind_hook);
        let latched_on_drop = Arc::new(AtomicBool::new(false));
        let dispatch = Dispatch::new(PanicOnProducerJoinEnter);
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            tracing::dispatcher::with_default(&dispatch, || {
                let mut pending = Some(TestPending {
                    ready: Arc::new(Mutex::new(None)),
                    retired: Arc::new(AtomicBool::new(false)),
                    watchdog: Some(Arc::clone(&unwind_watchdog)),
                    drop_observed_latch: Some(Arc::clone(&latched_on_drop)),
                    finish_result: None,
                });
                let _pending_unwind = StrictTeardownUnwindGuard;
                let mut prepared: Option<u8> = None;
                let mut worker = OverlapPrebuildGuard::new(true);
                let _ = commit_with_prebuild(
                    CommitPrebuilds {
                        prepared: &mut prepared,
                        pending: &mut pending,
                        worker: &mut worker,
                    },
                    true,
                    |_| {},
                    |after_encode| -> Result<(), &'static str> {
                        if let Some(hook) = after_encode {
                            hook();
                        }
                        Ok(())
                    },
                );
            });
        }));
        assert!(outcome.is_err());
        assert!(latched_on_drop.load(Ordering::Acquire));

        // Normal post-commit join latches normal mode and releases only its own deadline.
        let normal_wd = Arc::new(LatchWatchdog::default());
        let normal_fault = Arc::new(WarmRequestFault::default());
        let _normal_scope = WarmFaultScope::enter_with_watchdog(
            Arc::clone(&normal_fault),
            Arc::clone(&normal_wd) as Arc<dyn WarmTeardownWatchdog>,
        );
        let (committed, built) = scope(|threads| {
            let mut prepared: Option<bool> = None;
            let mut pending: Option<TestPending<bool>> = None;
            let ready = Arc::new(Mutex::new(None));
            let ready_slot = Arc::clone(&ready);
            let worker_wd = Arc::clone(&normal_wd);
            let handle = threads.spawn(move || {
                let saw_latch = worker_wd.wait_latched();
                *ready_slot.lock().unwrap_or_else(PoisonError::into_inner) = Some(saw_latch);
            });
            let mut worker = OverlapPrebuildGuard::new(true);
            worker.set(Some((handle, ready)));
            commit_with_prebuild(
                CommitPrebuilds {
                    prepared: &mut prepared,
                    pending: &mut pending,
                    worker: &mut worker,
                },
                false,
                |_| {},
                |_| Ok::<(), &'static str>(()),
            )
        });
        assert!(committed.is_ok());
        assert_eq!(built, Ok(Some(true)));
        assert!(!normal_wd.is_latched());

        // Pre-existing normal deadline is preserved across clean post-commit retirement.
        normal_wd.latch_request(false);
        let mut prepared: Option<u8> = None;
        let mut pending = Some(TestPending {
            ready: Arc::new(Mutex::new(Some(3_u8))),
            retired: Arc::new(AtomicBool::new(false)),
            watchdog: None,
            drop_observed_latch: None,
            finish_result: None,
        });
        let mut worker = OverlapPrebuildGuard::new(true);
        let (committed, built) = commit_with_prebuild(
            CommitPrebuilds {
                prepared: &mut prepared,
                pending: &mut pending,
                worker: &mut worker,
            },
            false,
            |_| {},
            |_| Ok::<(), &'static str>(()),
        );
        assert!(committed.is_ok());
        assert_eq!(built, Ok(Some(3)));
        assert!(normal_wd.is_latched());
        assert!(!normal_wd.is_fault_latched());

        // Worker panic during normal post-commit join escalates to fault latch and keeps it.
        let panic_wd = Arc::new(LatchWatchdog::default());
        let panic_fault = Arc::new(WarmRequestFault::default());
        let _panic_scope = WarmFaultScope::enter_with_watchdog(
            panic_fault,
            Arc::clone(&panic_wd) as Arc<dyn WarmTeardownWatchdog>,
        );
        let mut prepared: Option<u8> = None;
        let mut pending = Some(TestPending {
            ready: Arc::new(Mutex::new(None)),
            retired: Arc::new(AtomicBool::new(false)),
            watchdog: None,
            drop_observed_latch: None,
            finish_result: Some(Err("expansion prebuild worker panicked")),
        });
        let mut worker = OverlapPrebuildGuard::new(true);
        let (committed, built) = commit_with_prebuild(
            CommitPrebuilds {
                prepared: &mut prepared,
                pending: &mut pending,
                worker: &mut worker,
            },
            false,
            |_| {},
            |_| Ok::<(), &'static str>(()),
        );
        assert!(committed.is_ok());
        assert!(built.is_err());
        assert!(panic_wd.is_fault_latched());
    }

    // keep: (b) concurrent planner release must not disarm a consumer prebuild join deadline.
    #[test]
    fn warm_prebuild_join_survives_concurrent_planner_release() {
        let watchdog = Arc::new(LatchWatchdog::default());
        let fault = Arc::new(WarmRequestFault::default());
        let _scope = WarmFaultScope::enter_with_watchdog(
            Arc::clone(&fault),
            Arc::clone(&watchdog) as Arc<dyn WarmTeardownWatchdog>,
        );
        let planner_latch = latch_warm_teardown_join();
        assert_eq!(watchdog.join_count(), 1);
        let (consumer_armed_tx, consumer_armed_rx) = channel();
        let (planner_released_tx, planner_released_rx) = channel();
        let (committed, built) = scope(|threads| {
            let releaser = threads.spawn(move || {
                let _ = consumer_armed_rx.recv();
                if let Some(latch) = planner_latch {
                    latch.release();
                }
                let _ = planner_released_tx.send(());
            });
            let mut prepared: Option<(bool, bool)> = None;
            let mut pending: Option<TestPending<(bool, bool)>> = None;
            let ready = Arc::new(Mutex::new(None));
            let ready_slot = Arc::clone(&ready);
            let worker_wd = Arc::clone(&watchdog);
            let handle = threads.spawn(move || {
                let saw_both = worker_wd.wait_joins(2);
                let _ = consumer_armed_tx.send(());
                let _ = planner_released_rx.recv();
                let still_armed = worker_wd.join_count() >= 1 && worker_wd.is_latched();
                *ready_slot.lock().unwrap_or_else(PoisonError::into_inner) =
                    Some((saw_both, still_armed));
            });
            let mut worker = OverlapPrebuildGuard::new(true);
            worker.set(Some((handle, ready)));
            let outcome = commit_with_prebuild(
                CommitPrebuilds {
                    prepared: &mut prepared,
                    pending: &mut pending,
                    worker: &mut worker,
                },
                false,
                |_| {},
                |_| Ok::<(), &'static str>(()),
            );
            let _ = releaser.join();
            outcome
        });
        assert!(committed.is_ok());
        assert_eq!(built, Ok(Some((true, true))));
        assert_eq!(watchdog.join_count(), 0);
        assert!(!watchdog.is_latched());
        assert!(!fault.is_faulted());
    }
}
