use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

use binary_jolt_arith::SHEET_COLUMNS;
use binary_jolt_pcs::backend::CheckedCommitShape;
use binary_jolt_pcs::commit::BackendProverState;
use binary_jolt_pcs::open::{open_backend_oracle, open_backend_oracle_stream};
use binary_jolt_pcs::snapshot::{BackendSnapshot, SnapshotExecutionError};
use binary_jolt_transcript::schedule::Output as WireOutput;
use binary_jolt_verifier::commitment::{BitsGeometry, BitsOpening};
use binary_jolt_verifier::snapshot::{
    SnapshotCertificate, SnapshotContext, SnapshotIdentity, SnapshotRequest,
};
use binary_jolt_verifier::transcript::PreparedTranscript;
use binary_jolt_verifier::whir::wire::{WhirCommitment, WhirOpeningProof};
use jolt_field::F128;
use jolt_transcript::FieldTranscript;

use self::resident::{
    AdvicePackArgs, PackSnapshotArgs, C2_ADVICE_PACK_FAILURE_BIT, C2_PACK_FAILURE_BIT,
};
use super::levels::OpeningPlan;
use super::stream::WorkerWhirStream;
use super::{
    bytes, commit_state, ArenaStream, Failure, FoldedCommit, FoldedWhirError, ResidentLevelZero,
    Span, WhirArena, WhirRegions, WhirStream, DIGEST_BYTES, LANES,
};
use crate::device::plan::align_up;
use crate::device::{DeviceTable, GpuError, OpError, ProofContext, Refusal, Shape, TableId};

/// Independent leases for the current boundary, adjacent boundary and certificate
/// worker. Advice declares a separate slot whose rows last through its opening.
#[derive(Clone, Debug)]
pub(crate) struct ContinuationSlots {
    slots: Vec<(TableId<[u64; 4]>, TableId<u64>)>,
    layouts: Vec<SlotLayout>,
}

#[derive(Clone, Debug)]
struct SlotLayout {
    regions: WhirRegions,
    words: usize,
    opening: Arc<OpeningPlan>,
}

impl SlotLayout {
    fn bind(
        &self,
        shape: &CheckedCommitShape,
        rows: u64,
        workspace: u64,
    ) -> Result<WhirArena, FoldedWhirError> {
        let mut regions = self.regions;
        regions.rows.offset = rows;
        for span in [
            &mut regions.codeword,
            &mut regions.tree,
            &mut regions.groups,
            &mut regions.open,
            &mut regions.scratch,
        ] {
            span.offset = span
                .offset
                .checked_add(workspace)
                .ok_or(FoldedWhirError::Geometry)?;
        }
        WhirArena::placed(shape, regions, Arc::clone(&self.opening))
    }
}

impl ContinuationSlots {
    pub(crate) fn declare(
        shape: &mut Shape,
        maximum: &CheckedCommitShape,
        count: usize,
    ) -> Result<Self, Refusal> {
        let largest = Self::placement(maximum).map_err(|_| Refusal::Overflow)?;
        let rows = largest.regions.rows.bytes as usize / 32;
        let mut words = largest.words;
        let mut layouts = vec![largest];
        // A snapshot slot can rotate through every smaller boundary. Genesis
        // advice has one fixed trace geometry.
        if maximum.plan().trace_parameter_set().is_none() {
            for log_rows in 3..maximum.plan().geometry().log_rows {
                let commit = CheckedCommitShape::snapshot(BitsGeometry { log_rows })
                    .map_err(|_| Refusal::ContinuationSnapshotShape)?;
                let layout = Self::placement(&commit).map_err(|_| Refusal::Overflow)?;
                words = words.max(layout.words);
                layouts.push(layout);
            }
        }
        shape.declaring(|shape| {
            let mut slots = Vec::with_capacity(count);
            for _ in 0..count {
                let packed = shape.table(rows, 0..=u32::MAX);
                let workspace = shape.table(words, 0..=u32::MAX);
                slots.push((
                    packed.map_err(|_| Refusal::Overflow)?,
                    workspace.map_err(|_| Refusal::Overflow)?,
                ));
            }
            shape.declare_whir_schedule()?;
            Ok(Self { slots, layouts })
        })
    }

    /// Total aligned device bytes for one snapshot or advice slot of `shape`.
    pub(crate) fn slot_bytes(shape: &CheckedCommitShape) -> Result<u64, FoldedWhirError> {
        let layout = Self::placement(shape)?;
        let rows = align_up(layout.regions.rows.bytes).ok_or(FoldedWhirError::Geometry)?;
        let workspace = align_up(
            (layout.words as u64)
                .checked_mul(8)
                .ok_or(FoldedWhirError::Geometry)?,
        )
        .ok_or(FoldedWhirError::Geometry)?;
        rows.checked_add(workspace).ok_or(FoldedWhirError::Geometry)
    }

    fn placement(shape: &CheckedCommitShape) -> Result<SlotLayout, FoldedWhirError> {
        let commit = shape.plan();
        if !commit.lanes().is_power_of_two()
            || commit.lanes() > LANES
            || commit.leaf_bytes() != 16 * commit.lanes()
        {
            return Err(FoldedWhirError::Layout {
                lanes: commit.lanes(),
                leaf_bytes: commit.leaf_bytes(),
            });
        }
        let row_count = WhirArena::row_count(shape)?;
        let mut end = 0;
        let mut place = |bytes| -> Result<Span, FoldedWhirError> {
            let offset = align_up(end).ok_or(FoldedWhirError::Geometry)?;
            end = offset.checked_add(bytes).ok_or(FoldedWhirError::Geometry)?;
            Ok(Span { offset, bytes })
        };
        let codeword = place(bytes(shape.codeword_len(), 16)?)?;
        let tree = place(bytes(shape.node_count(), DIGEST_BYTES)?)?;
        let opening = OpeningPlan::new(shape)?;
        let groups = place(opening.groups())?;
        let open = place(opening.open_bytes(shape)?)?;
        let sample_scratch =
            super::arena::commit_sample_bytes(shape).ok_or(FoldedWhirError::Geometry)?;
        let scratch = place(columns::workspace(row_count)?.max(sample_scratch))?;
        let rows = Span {
            offset: 0,
            bytes: bytes(row_count, 32)?,
        };
        let words = usize::try_from(end.div_ceil(8)).map_err(|_| FoldedWhirError::Geometry)?;
        Ok(SlotLayout {
            regions: WhirRegions {
                rows,
                codeword,
                tree,
                groups,
                open,
                scratch,
            },
            words,
            opening: Arc::new(opening),
        })
    }

    pub(crate) fn reserve(
        &self,
        ctx: &ProofContext,
        shape: CheckedCommitShape,
    ) -> Result<ContinuationRows, FoldedWhirError> {
        let row_count = WhirArena::row_count(&shape)?;
        let layout = self
            .layouts
            .iter()
            .find(|layout| layout.opening.matches(&shape))
            .ok_or(FoldedWhirError::Geometry)?;
        for (slot_index, &(packed, workspace)) in self.slots.iter().enumerate() {
            let rows = match ctx.reserve(packed, row_count) {
                Ok(rows) => rows,
                Err(GpuError::Op(OpError::Taken { .. })) => continue,
                Err(error) => return Err(error.into()),
            };
            let workspace = match ctx.reserve(workspace, layout.words) {
                Ok(workspace) => workspace,
                Err(GpuError::Op(OpError::Taken { .. })) => continue,
                Err(error) => return Err(error.into()),
            };
            let base = ctx.device().arena.addr();
            let arena = layout.bind(
                &shape,
                (rows.lease.address() - base) as u64,
                (workspace.lease.address() - base) as u64,
            )?;
            return Ok(ContinuationRows {
                slot_index,
                workspace,
                rows,
                arena,
                shape,
            });
        }
        Err(FoldedWhirError::Claimed)
    }
}

pub(crate) struct ContinuationRows {
    slot_index: usize,
    workspace: DeviceTable<u64>,
    rows: DeviceTable<[u64; 4]>,
    arena: WhirArena,
    shape: CheckedCommitShape,
}

impl ContinuationRows {
    pub(crate) fn in_physical_slot(mut self, index: usize) -> Self {
        self.slot_index = index;
        self
    }

    pub(crate) fn upload(
        self,
        rows: &[[u64; 4]],
    ) -> Result<PopulatedContinuationRows, FoldedWhirError> {
        let expected = self.rows.len();
        if rows.len() != expected {
            return Err(FoldedWhirError::Rows {
                rows: rows.len(),
                expected,
            });
        }
        self.rows.ctx.write_host(&self.rows, rows)?;
        Ok(PopulatedContinuationRows(self))
    }

    #[cfg(all(test, not(feature = "cuda")))]
    pub(crate) fn commit_model_snapshot(
        self,
        words: &[u64],
    ) -> Result<FoldedSnapshot, SnapshotExecutionError<FoldedWhirError>> {
        use crate::device::whir::tests::Model;

        let model = Model::new(&self.rows.ctx.device().plan);
        model
            .upload(self.arena.rows.offset, words)
            .map_err(|error| Failure::Backend(FoldedWhirError::from(error)))?;
        PopulatedContinuationRows(self).commit_snapshot_on(model)
    }

    #[cfg(all(test, not(feature = "cuda")))]
    pub(crate) fn commit_model_advice<T: FieldTranscript<F128>>(
        self,
        words: &[u64],
        transcript: &mut T,
    ) -> Result<(WhirCommitment, FoldedContinuationOracle), Failure> {
        use crate::device::whir::tests::Model;

        let model = Model::new(&self.rows.ctx.device().plan);
        model
            .upload(self.arena.rows.offset, words)
            .map_err(|error| Failure::Backend(FoldedWhirError::from(error)))?;
        PopulatedContinuationRows(self).commit_advice_on(model, transcript)
    }

    /// Packs the RAM replay's final-ready RAM image directly into this outgoing snapshot
    /// slot on device, reducing the full nonzero extent and checking the
    /// reserved exponent and zero tail without host padding or upload.
    pub(crate) fn pack_from_final_ram(
        self,
        final_ram: &DeviceTable<F128>,
        out_used_words: &DeviceTable<u64>,
        failure_latch: &DeviceTable<u32>,
        expected_exponent: u8,
    ) -> Result<PopulatedContinuationRows, FoldedWhirError> {
        let ctx = &self.rows.ctx;
        if !ctx.same_context(&final_ram.ctx)
            || !ctx.same_context(&out_used_words.ctx)
            || !ctx.same_context(&failure_latch.ctx)
            || out_used_words.is_read_only()
            || failure_latch.is_read_only()
            || out_used_words.is_empty()
            || failure_latch.is_empty()
        {
            return Err(FoldedWhirError::Binding);
        }
        let snapshot_words = (self.rows.len() as u64)
            .checked_mul(4)
            .ok_or(FoldedWhirError::Geometry)?;
        let ram_words = (final_ram.len() as u64)
            .checked_mul(2)
            .ok_or(FoldedWhirError::Geometry)?;
        let args = PackSnapshotArgs {
            final_ram: final_ram.device().cast::<u64>(),
            packed_rows: self.rows.device_mut().cast::<u64>(),
            out_used_words: out_used_words.device_mut().cast::<u64>(),
            failure_latch: failure_latch.device_mut().cast::<u32>(),
            ram_words,
            snapshot_words,
            expected_exponent: u32::from(expected_exponent),
            failure_bit: C2_PACK_FAILURE_BIT,
        };
        let ordered_rows = self.rows.ordered_fields();
        let ordered_used = out_used_words.ordered_fields();
        let ordered_latch = failure_latch.ordered_fields();
        resident::submit_pack_snapshot(
            ctx,
            &args,
            [final_ram, &ordered_rows, &ordered_used, &ordered_latch].into_iter(),
        )
        .map_err(|_| FoldedWhirError::Geometry)?;
        Ok(PopulatedContinuationRows(self))
    }

    /// Packs device-staged framed genesis advice bytes directly into this
    /// advice slot, masking any partial final word and clearing the unused tail.
    pub(crate) fn pack_from_advice_bytes(
        self,
        framed_bytes: &DeviceTable<u64>,
        byte_length: u64,
        failure_latch: &DeviceTable<u32>,
    ) -> Result<PopulatedContinuationRows, FoldedWhirError> {
        let ctx = &self.rows.ctx;
        if !ctx.same_context(&framed_bytes.ctx)
            || !ctx.same_context(&failure_latch.ctx)
            || failure_latch.is_read_only()
            || failure_latch.is_empty()
            || byte_length == 0
            || (framed_bytes.len() as u64)
                .checked_mul(8)
                .is_none_or(|cap| cap < byte_length)
        {
            return Err(FoldedWhirError::Binding);
        }
        let padded_words = (self.rows.len() as u64)
            .checked_mul(4)
            .ok_or(FoldedWhirError::Geometry)?;
        let args = AdvicePackArgs {
            framed_bytes: framed_bytes.device().cast::<u8>(),
            packed_rows: self.rows.device_mut().cast::<u64>(),
            failure_latch: failure_latch.device_mut().cast::<u32>(),
            byte_length,
            padded_words,
            failure_bit: C2_ADVICE_PACK_FAILURE_BIT,
            pad: 0,
        };
        let ordered_framed = framed_bytes.ordered_fields();
        let ordered_rows = self.rows.ordered_fields();
        let ordered_latch = failure_latch.ordered_fields();
        resident::submit_pack_advice(
            ctx,
            &args,
            [&ordered_framed, &ordered_rows, &ordered_latch].into_iter(),
        )
        .map_err(|_| FoldedWhirError::Geometry)?;
        Ok(PopulatedContinuationRows(self))
    }
}

pub(crate) struct PopulatedContinuationRows(ContinuationRows);

impl PopulatedContinuationRows {
    /// Commits this snapshot on a dedicated, isolated [`WorkerWhirStream`]
    /// (private non-blocking CUDA stream, handoff event ordered after
    /// `device.compute`, and private pinned host staging buffer) so async
    /// certificate openings never contend with the main cut's `ProofContext`
    /// stream or WHIR transfer slab.
    pub(crate) fn commit_snapshot(
        self,
    ) -> Result<FoldedSnapshot, SnapshotExecutionError<FoldedWhirError>> {
        let cancelled = Arc::new(AtomicBool::new(false));
        let worker = Arc::new(
            WorkerWhirStream::new(self.0.rows.ctx.clone(), cancelled)
                .map_err(|error| Failure::Backend(FoldedWhirError::from(error)))?,
        );
        let ordered_rows = self.0.rows.ordered_fields();
        worker
            .fence_from_compute(std::iter::once(&ordered_rows))
            .map_err(|error| Failure::Backend(FoldedWhirError::from(error)))?;
        let stream: Arc<dyn WhirStream> = Arc::clone(&worker) as Arc<dyn WhirStream>;
        self.commit_snapshot_with(stream, Some(worker))
    }

    #[cfg(all(test, not(feature = "cuda")))]
    fn commit_snapshot_on(
        self,
        stream: Arc<dyn WhirStream>,
    ) -> Result<FoldedSnapshot, SnapshotExecutionError<FoldedWhirError>> {
        self.commit_snapshot_with(stream, None)
    }

    fn commit_snapshot_with(
        self,
        stream: Arc<dyn WhirStream>,
        worker_stream: Option<Arc<WorkerWhirStream>>,
    ) -> Result<FoldedSnapshot, SnapshotExecutionError<FoldedWhirError>> {
        let ContinuationRows {
            slot_index,
            rows,
            workspace,
            arena,
            shape,
        } = self.0;
        let scratch = arena.scratch;
        let source = Arc::new(());
        let input = shape
            .attach_backend_oracle(rows.len(), Arc::clone(&source))
            .map_err(Failure::from)?;
        let mut backend = FoldedCommit {
            stream,
            arena,
            source,
            binding: None,
            after_encode: None,
        };
        let snapshot = BackendSnapshot::commit(&mut backend, input)?;
        let rows =
            ResidentPackedRows::new(slot_index, rows, workspace, scratch, worker_stream.clone());
        Ok(FoldedSnapshot {
            snapshot,
            rows,
            worker_stream,
        })
    }

    pub(crate) fn commit_advice<T: FieldTranscript<F128>>(
        self,
        transcript: &mut T,
    ) -> Result<(WhirCommitment, FoldedContinuationOracle), Failure> {
        let stream = Arc::new(ArenaStream(self.0.rows.ctx.clone()));
        self.commit_advice_on(stream, transcript)
    }

    fn commit_advice_on<T: FieldTranscript<F128>>(
        self,
        stream: Arc<dyn WhirStream>,
        transcript: &mut T,
    ) -> Result<(WhirCommitment, FoldedContinuationOracle), Failure> {
        let ContinuationRows {
            slot_index,
            rows,
            workspace,
            arena,
            shape,
        } = self.0;
        let scratch = arena.scratch;
        let (commitment, state) = commit_state(stream, arena, rows.len(), shape, transcript, None)?;
        Ok((
            commitment,
            FoldedContinuationOracle {
                state,
                rows: ResidentPackedRows::new(slot_index, rows, workspace, scratch, None),
            },
        ))
    }
}

pub(crate) struct FoldedContinuationOracle {
    state: BackendProverState<ResidentLevelZero>,
    rows: ResidentPackedRows,
}

impl FoldedContinuationOracle {
    pub(crate) fn rows(&self) -> &DeviceTable<[u64; 4]> {
        &self.rows.rows
    }

    pub(crate) fn evaluate_columns(
        &self,
        point: &[F128],
    ) -> Result<Box<[F128; SHEET_COLUMNS]>, FoldedWhirError> {
        self.rows.evaluate_columns(point)
    }

    pub(crate) fn open<T: PreparedTranscript>(
        self,
        opening: &BitsOpening<'_>,
        transcript: &mut T,
    ) -> Result<WhirOpeningProof, Failure> {
        let Self { state, rows } = self;
        let proof = open_backend_oracle(state, opening, transcript);
        drop(rows);
        proof
    }

    pub(crate) fn open_stream<T: PreparedTranscript>(
        self,
        opening: &BitsOpening<'_>,
        transcript: &mut T,
        wire: &mut WireOutput,
    ) -> Result<(), Failure> {
        let Self { state, rows } = self;
        let proof = open_backend_oracle_stream(state, opening, transcript, wire);
        drop(rows);
        proof
    }
}

pub(crate) struct FoldedSnapshot {
    snapshot: BackendSnapshot<ResidentLevelZero>,
    rows: ResidentPackedRows,
    worker_stream: Option<Arc<WorkerWhirStream>>,
}

impl FoldedSnapshot {
    pub(crate) fn slot_index(&self) -> usize {
        self.rows.slot_index
    }

    pub(crate) fn identity(&self) -> SnapshotIdentity {
        self.snapshot.identity()
    }

    pub(crate) fn rows_table(&self) -> DeviceTable<[u64; 4]> {
        self.rows.rows.clone()
    }

    /// Returns a thread-safe cancellation hook that immediately invalidates the
    /// private worker stream and scrubs its pinned host transfer buffer.
    pub(crate) fn cancel_hook(&self) -> Option<Arc<dyn Fn() + Send + Sync>> {
        self.worker_stream.as_ref().map(|worker| {
            let worker = Arc::clone(worker);
            Arc::new(move || worker.cancel()) as Arc<dyn Fn() + Send + Sync>
        })
    }

    pub(crate) fn cancel(&self) {
        if let Some(worker) = &self.worker_stream {
            worker.cancel();
        }
    }

    pub(crate) fn evaluate_columns(
        &self,
        point: &[F128],
    ) -> Result<Box<[F128; SHEET_COLUMNS]>, FoldedWhirError> {
        self.rows.evaluate_columns(point)
    }

    /// Evaluates the 256 snapshot columns directly from a device-resident row
    /// point into a device-resident output table without host equality upload
    /// or host result bounce.
    pub(crate) fn evaluate_columns_resident(
        &self,
        point: &DeviceTable<F128>,
        out: &DeviceTable<F128>,
    ) -> Result<(), FoldedWhirError> {
        self.rows.evaluate_columns_resident(point, out)
    }

    pub(crate) fn prove_certificate(
        self,
        context: &SnapshotContext,
        out: &SnapshotRequest,
        input: &SnapshotRequest,
        seals: &[[u8; 32]; 2],
    ) -> Result<SnapshotCertificate, SnapshotExecutionError<FoldedWhirError>> {
        let Self {
            snapshot,
            rows,
            worker_stream,
        } = self;
        if let Some(worker) = &worker_stream {
            if worker.is_cancelled() {
                drop(rows);
                return Err(Failure::Backend(FoldedWhirError::Binding).into());
            }
            let ordered_rows = rows.rows.ordered_fields();
            worker
                .fence_from_compute(std::iter::once(&ordered_rows))
                .map_err(|error| Failure::Backend(FoldedWhirError::from(error)))?;
        }
        let proof = snapshot.prove_certificate(context, out, input, seals);
        if worker_stream
            .as_ref()
            .is_some_and(|worker| worker.is_cancelled())
        {
            drop(rows);
            return Err(Failure::Backend(FoldedWhirError::Binding).into());
        }
        drop(rows);
        proof
    }

    /// Verifies the 32-byte domain-separated SHA3-256 authorization digest,
    /// proves the paired opening on the snapshot's isolated private worker
    /// stream with event-guarded DMA, and checks the canonical unprefixed
    /// verifier wire encoding via `SnapshotCertificate::{to_bytes, from_bytes}`.
    pub(crate) fn prove_certificate_authorized(
        self,
        context: &SnapshotContext,
        generation: u64,
        authorization: [u8; 32],
        out: &SnapshotRequest,
        input: &SnapshotRequest,
        seals: &[[u8; 32]; 2],
    ) -> Result<(Vec<u8>, SnapshotCertificate), SnapshotExecutionError<FoldedWhirError>> {
        let expected =
            resident::worker_authorization_digest(context, generation, out, input, seals)
                .map_err(|_| Failure::Backend(FoldedWhirError::Binding))?;
        if expected != authorization {
            return Err(Failure::Backend(FoldedWhirError::Binding).into());
        }
        let n = self.identity().n();
        let worker_stream = self.worker_stream.clone();
        let certificate = self.prove_certificate(context, out, input, seals)?;
        if worker_stream
            .as_ref()
            .is_some_and(|worker| worker.is_cancelled())
        {
            return Err(Failure::Backend(FoldedWhirError::Binding).into());
        }
        let wire = certificate
            .to_bytes(n)
            .map_err(|_| Failure::Backend(FoldedWhirError::Geometry))?;
        let canonical = SnapshotCertificate::from_bytes(n, &wire)
            .map_err(|_| Failure::Backend(FoldedWhirError::Geometry))?;
        Ok((wire, canonical))
    }
}

struct WorkerDrainGuard(Option<Arc<WorkerWhirStream>>);

impl Drop for WorkerDrainGuard {
    fn drop(&mut self) {
        if let Some(worker) = &self.0 {
            worker.drain();
        }
    }
}

struct ResidentPackedRows {
    // Declared first so any outstanding private-stream kernels finish before
    // `_workspace` and `rows` release their arena slot leases on any exit path.
    _drain_before_release: WorkerDrainGuard,
    slot_index: usize,
    _workspace: DeviceTable<u64>,
    rows: DeviceTable<[u64; 4]>,
    scratch: Span,
    columns: Mutex<()>,
}

impl ResidentPackedRows {
    fn new(
        slot_index: usize,
        rows: DeviceTable<[u64; 4]>,
        workspace: DeviceTable<u64>,
        scratch: Span,
        worker_stream: Option<Arc<WorkerWhirStream>>,
    ) -> Self {
        Self {
            _drain_before_release: WorkerDrainGuard(worker_stream),
            slot_index,
            _workspace: workspace,
            rows: rows.into_read_only(),
            scratch,
            columns: Mutex::new(()),
        }
    }

    fn evaluate_columns(
        &self,
        row: &[F128],
    ) -> Result<Box<[F128; SHEET_COLUMNS]>, FoldedWhirError> {
        let _guard = crate::device::context::lock(&self.columns);
        columns::evaluate(&self.rows, self.scratch, row)
    }

    fn evaluate_columns_resident(
        &self,
        point: &DeviceTable<F128>,
        out: &DeviceTable<F128>,
    ) -> Result<(), FoldedWhirError> {
        let _guard = crate::device::context::lock(&self.columns);
        columns::evaluate_resident(&self.rows, self.scratch, point, out)
    }
}

#[cfg(test)]
mod c2_tests;
pub(super) mod columns;
pub(crate) mod resident;

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "fixtures use canonical snapshot shapes")]
pub(crate) mod tests {
    use binary_jolt_verifier::advice::AdviceRegion;
    use binary_jolt_verifier::whir::fold::FoldForm;
    use binary_jolt_verifier::whir::params::{ParameterSet, Schedule, TraceOpening};
    use common::jolt_device::{MemoryConfig, MemoryLayout};

    use super::*;
    use crate::device::whir::levels::KeptLevels;
    use crate::device::{fits, DEVICE_BYTES};

    pub(crate) fn check_scalar_opening<T>(schedule: &Schedule, open: impl FnOnce() -> T) -> T {
        check_resident_opening(schedule, FoldForm::Scalar, open)
    }

    pub(crate) fn check_resident_opening<T>(
        schedule: &Schedule,
        form: FoldForm,
        open: impl FnOnce() -> T,
    ) -> T {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tracing::span::{Attributes, Id};
        use tracing::Subscriber;
        use tracing_subscriber::layer::{Context, Layer, SubscriberExt};
        use tracing_subscriber::registry::LookupSpan;

        use crate::device::whir::LEVEL_ZERO_CHALLENGE_FOLD;
        use crate::DeviceTelemetry;

        struct Folds {
            span: &'static str,
            rounds: usize,
            count: Arc<AtomicUsize>,
        }

        impl<S: Subscriber + for<'a> LookupSpan<'a>> Layer<S> for Folds {
            fn on_new_span(&self, attrs: &Attributes<'_>, _: &Id, _: Context<'_, S>) {
                assert_ne!(attrs.metadata().name(), "cuda.whir.open.host_fold");
            }

            fn on_enter(&self, id: &Id, ctx: Context<'_, S>) {
                if let Some(span) = ctx.span(id).filter(|s| s.name() == self.span) {
                    span.extensions_mut()
                        .insert((DeviceTelemetry::now(), DeviceTelemetry::local_waits()));
                }
            }

            fn on_exit(&self, id: &Id, ctx: Context<'_, S>) {
                if let Some(span) = ctx.span(id).filter(|s| s.name() == self.span) {
                    let (before, waits) = span
                        .extensions_mut()
                        .remove::<(DeviceTelemetry, u64)>()
                        .unwrap();
                    if cfg!(feature = "cuda") {
                        let work = DeviceTelemetry::now().since(before);
                        assert_eq!(work.launches, 1);
                        assert_eq!(DeviceTelemetry::local_waits() - waits, 1, "window receipt");
                        assert!(work.graph_nodes > 0);
                        assert_eq!(work.whir_level_zero_rounds, self.rounds as u64);
                    }
                    let _ = self.count.fetch_add(1, Ordering::Relaxed);
                }
            }
        }

        let level = schedule.levels().first().unwrap();
        assert_eq!(level.kind.fold_form(), form);
        assert!(level.k > 0);
        let (span, expected) = if cfg!(feature = "cuda") {
            ("cuda.whir.open.level_zero_batch", 1)
        } else {
            (LEVEL_ZERO_CHALLENGE_FOLD, level.k)
        };
        let folds = Arc::new(AtomicUsize::new(0));
        let subscriber = tracing_subscriber::registry().with(Folds {
            span,
            rounds: level.k,
            count: Arc::clone(&folds),
        });
        let result = tracing::subscriber::with_default(subscriber, open);
        assert_eq!(folds.load(Ordering::Relaxed), expected, "{span}");
        result
    }

    // keep: (c) all T26 boundary slots fit and the certificate keeps later levels.
    #[test]
    fn t26_snapshot_slots_keep_later_levels() {
        let checkpoint = CheckedCommitShape::snapshot(BitsGeometry { log_rows: 23 }).unwrap();
        let trace = CheckedCommitShape::trace(
            BitsGeometry { log_rows: 26 },
            ParameterSet::trace(1).unwrap(),
            TraceOpening::Public,
        )
        .unwrap();
        let mut shape = Shape::new(26, 1, Vec::new());
        shape.commit(&trace).unwrap();
        let slots = ContinuationSlots::declare(&mut shape, &checkpoint, 3).unwrap();
        assert!(fits(&shape).unwrap().bytes() <= DEVICE_BYTES);
        let arena = slots.layouts[0].bind(&checkpoint, 0, 0).unwrap();
        assert!(KeptLevels::plan(&arena, checkpoint.plan().schedule()).is_some());
    }

    fn advice_region(advice_bytes: u64) -> AdviceRegion {
        let memory = MemoryLayout::new(&MemoryConfig {
            max_input_size: 8,
            max_output_size: 8,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: advice_bytes,
            stack_size: 8,
            heap_size: 8,
            program_size: Some(32),
        });
        AdviceRegion::new(&memory, advice_bytes).unwrap()
    }

    // keep: (b) 32 MiB of genesis advice retains both later affine levels.
    #[test]
    fn maximum_advice_slot_keeps_every_affine_level() {
        let advice_bytes = 32 << 20;
        let region = advice_region(advice_bytes);
        let advice = CheckedCommitShape::trace(
            region.geometry(),
            region.parameters().unwrap(),
            AdviceRegion::OPENING,
        )
        .unwrap();
        let schedule = advice.plan().schedule();
        assert_eq!(schedule.levels().len(), 3);
        let layout = ContinuationSlots::placement(&advice).unwrap();
        let arena = layout.bind(&advice, 0, advice_bytes).unwrap();
        assert!(KeptLevels::plan(&arena, schedule).is_some());
    }

    // keep: (b) scalar advice openings must fold resident rows and preserve CPU proof bytes.
    #[cfg(not(feature = "cuda"))]
    #[test]
    fn scalar_advice_opens_like_cpu_without_row_downloads() {
        let region = advice_region(256);
        let packed = (0..1 << region.geometry().log_rows)
            .map(|i| [i, i + 1, i + 2, i + 3])
            .collect();
        check_model_advice(region, FoldForm::Scalar, &packed);
    }

    #[cfg(not(feature = "cuda"))]
    pub(crate) fn check_model_advice(
        region: AdviceRegion,
        form: FoldForm,
        packed: &Arc<[[u64; 4]]>,
    ) {
        use binary_jolt_kernels::column_pass::column_pass;
        use binary_jolt_prover::prover::{CpuBackend, ProvingBackend};
        use binary_jolt_verifier::transcript::BinaryJoltTranscript;

        use crate::device::whir::tests::Model;
        use crate::device::Device;

        let geometry = region.geometry();
        let commit = CheckedCommitShape::trace(
            geometry,
            region.parameters().unwrap(),
            AdviceRegion::OPENING,
        )
        .unwrap();
        let mut shape = Shape::new(10, 1, Vec::new());
        let slots = ContinuationSlots::declare(&mut shape, &commit, 1).unwrap();
        let device = Device::emulated(&shape).unwrap();
        let ctx = device.begin().unwrap();
        let slot = slots.reserve(&ctx, commit).unwrap();
        let rows = slot.arena.rows;
        let model = Model::new(&ctx.device().plan);
        model.upload(rows.offset, packed.as_flattened()).unwrap();
        let mut cpu: BinaryJoltTranscript = region.commit_session().unwrap();
        let mut gpu: BinaryJoltTranscript = region.commit_session().unwrap();
        let (expected, host) = CpuBackend.commit_advice(region, packed, &mut cpu).unwrap();
        let (actual, resident) = PopulatedContinuationRows(slot)
            .commit_advice_on(model.clone(), &mut gpu)
            .unwrap();
        assert_eq!(actual, expected);
        let row_point = vec![F128::from_raw(17); geometry.log_rows];
        let opening = BitsOpening {
            geometry,
            row_point: &row_point,
            column_point: &[F128::from_raw(31); 8],
            columns: &column_pass(packed, &row_point).unwrap(),
        };
        let expected = CpuBackend.open_advice(host, &opening, &mut cpu).unwrap();
        let actual = check_resident_opening(&region.schedule().unwrap(), form, || {
            resident.open(&opening, &mut gpu)
        })
        .unwrap();
        assert_eq!(actual, expected);
        model.assert_fold(rows, form);
    }

    // keep: (b) exact two-point openings must fold on device without reading back packed rows.
    #[cfg(not(feature = "cuda"))]
    #[test]
    fn scalar_snapshot_certificates_match_cpu_without_row_downloads() {
        use binary_jolt_arith::Configuration;
        use binary_jolt_kernels::column_pass::column_pass;
        use binary_jolt_pcs::snapshot::Snapshot;
        use binary_jolt_verifier::transcript::{Identity, ProgramMode};

        use crate::device::whir::tests::Model;
        use crate::device::Device;

        let context = SnapshotContext {
            identity: Identity::new(Configuration::RV64I, ProgramMode::Public, 1),
            key_digest: [7; 32],
            cut: 1,
        };
        let seals = [[11; 32], [13; 32]];
        let maximum = CheckedCommitShape::snapshot(BitsGeometry { log_rows: 11 }).unwrap();
        let mut shape = Shape::new(10, 1, Vec::new());
        let slots = ContinuationSlots::declare(&mut shape, &maximum, 1).unwrap();
        let device = Device::emulated(&shape).unwrap();
        let ctx = device.begin().unwrap();
        for log_rows in 3..=11 {
            let commit = CheckedCommitShape::snapshot(BitsGeometry { log_rows }).unwrap();
            let words: Vec<_> = (1..=4_u64 << log_rows).collect();
            let cpu = Snapshot::commit(&words).unwrap();
            let slot = slots.reserve(&ctx, commit).unwrap();
            let rows = slot.arena.rows;
            let model = Model::new(&ctx.device().plan);
            model
                .upload(rows.offset, cpu.rows().as_flattened())
                .unwrap();
            let gpu = PopulatedContinuationRows(slot)
                .commit_snapshot_on(model.clone())
                .unwrap();
            assert_eq!(gpu.identity(), cpu.identity());
            let request = |chunk, value| {
                let row_point = vec![F128::from_raw(value); log_rows];
                SnapshotRequest {
                    chunk,
                    snapshot: cpu.identity(),
                    columns: Box::new(column_pass(cpu.rows(), &row_point).unwrap()),
                    row_point,
                    column_point: [F128::from_raw(value + 1); 8],
                }
            };
            let (out, input) = (request(0, 17), request(1, 31));
            let schedule = Schedule::snapshot(log_rows).unwrap();
            let actual = check_scalar_opening(&schedule, || {
                gpu.prove_certificate(&context, &out, &input, &seals)
            })
            .unwrap();
            let expected = cpu
                .prove_certificate(&context, &out, &input, &seals)
                .unwrap();
            assert_eq!(actual, expected);
            model.assert_fold(rows, FoldForm::Scalar);
        }
    }

    // keep: (b) a narrow snapshot rotates independently of a wide affine snapshot.
    #[cfg(not(feature = "cuda"))]
    #[test]
    fn continuation_slots_accept_narrow_and_wide_snapshots() {
        use crate::device::Device;

        let small = CheckedCommitShape::snapshot(BitsGeometry { log_rows: 3 }).unwrap();
        let large = CheckedCommitShape::snapshot(BitsGeometry { log_rows: 12 }).unwrap();
        let mut shape = Shape::new(10, 1, Vec::new());
        let slots = ContinuationSlots::declare(&mut shape, &large, 2).unwrap();
        let device = Device::emulated(&shape).unwrap();
        let ctx = device.begin().unwrap();
        let first = slots.reserve(&ctx, small.clone()).unwrap();
        let second = slots.reserve(&ctx, large.clone()).unwrap();
        assert_ne!(first.arena.rows.offset, second.arena.rows.offset);
        for slot in [&first, &second] {
            let arena = &slot.arena;
            assert!(arena.banks.fold.bytes >= 2 * arena.rows.bytes);
            assert!(arena.banks.affine.end() <= arena.scratch.offset);
        }
        assert!(matches!(
            slots.reserve(&ctx, large),
            Err(FoldedWhirError::Claimed)
        ));
        let offset = first.arena.rows.offset;
        drop(first);
        assert_eq!(
            slots.reserve(&ctx, small).unwrap().arena.rows.offset,
            offset
        );
    }
}
