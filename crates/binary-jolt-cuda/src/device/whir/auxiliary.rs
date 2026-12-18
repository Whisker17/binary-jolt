use std::fmt::{Debug, Formatter, Result as FmtResult};
use std::sync::Arc;

use binary_jolt_pcs::backend::{CheckedCommitShape, PcsExecutionError};
use binary_jolt_pcs::commit::BackendProverState;
use binary_jolt_pcs::open::{open_backend_oracle, open_backend_oracle_stream};
use binary_jolt_transcript::schedule::Output as WireOutput;
use binary_jolt_verifier::bitz::auxiliary::AuxSource;
use binary_jolt_verifier::commitment::BitsOpening;
use binary_jolt_verifier::hash_suite::SUB_PROTOCOL_SUITE;
use binary_jolt_verifier::transcript::PreparedTranscript;
use binary_jolt_verifier::whir::wire::{WhirCommitment, WhirOpeningProof};
use jolt_field::F128;
use jolt_transcript::FieldTranscript;

use super::{
    bytes, commit_state, ArenaStream, Failure, FoldedWhirError, ResidentLevelZero, Span, WhirArena,
    WhirStream, LANES,
};
use crate::device::{DeviceTable, ProofContext, Refusal, TableId};

pub(in crate::device) fn auxiliary_shape(
    source: &AuxSource,
) -> Result<CheckedCommitShape, Refusal> {
    let shape =
        CheckedCommitShape::trace(source.geometry(), source.parameters(), AuxSource::OPENING)
            .map_err(|_| Refusal::AuxiliaryWhirShape)?
            .with_hash_suite(SUB_PROTOCOL_SUITE);
    if shape.plan().lanes() > LANES {
        return Err(Refusal::AuxiliaryWhirShape);
    }
    Ok(shape)
}

/// A slot for the auxiliary WHIR oracle.
#[derive(Clone)]
pub struct AuxiliaryWhir {
    source: AuxSource,
    shape: CheckedCommitShape,
    rows: TableId<[u64; 4]>,
}

impl Debug for AuxiliaryWhir {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("AuxiliaryWhir")
            .field("geometry", &self.shape.plan().geometry())
            .field("rows", &self.rows)
            .finish_non_exhaustive()
    }
}

impl AuxiliaryWhir {
    pub(in crate::device) fn new(
        source: &AuxSource,
        shape: CheckedCommitShape,
        rows: TableId<[u64; 4]>,
    ) -> Self {
        Self {
            source: source.clone(),
            shape,
            rows,
        }
    }

    pub(crate) fn matches_source(&self, source: &AuxSource) -> bool {
        &self.source == source
    }

    #[cfg(test)]
    pub(super) fn row_slot(&self) -> TableId<[u64; 4]> {
        self.rows
    }

    /// Acquires the slot for a producer. The row lease excludes reuse until
    /// the last row handle or oracle is dropped, independently of the trace.
    pub fn reserve(&self, ctx: &ProofContext) -> Result<AuxiliaryRows, FoldedWhirError> {
        let plan = &ctx.device().plan;
        let len = 1_usize << self.shape.plan().geometry().log_rows;
        let rows = ctx.reserve(self.rows, len)?;
        let offset = (rows.lease.address() - ctx.device().arena.addr()) as u64;
        let arena = WhirArena::with_rows(
            plan,
            &self.shape,
            Some(Span {
                offset,
                bytes: bytes(len, 32)?,
            }),
        )?;
        Ok(AuxiliaryRows {
            rows,
            arena,
            shape: self.shape.clone(),
        })
    }
}

/// The auxiliary row slot before a producer initializes it.
pub struct AuxiliaryRows {
    rows: DeviceTable<[u64; 4]>,
    arena: WhirArena,
    shape: CheckedCommitShape,
}

impl AuxiliaryRows {
    #[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
    pub(crate) fn table(&self) -> &DeviceTable<[u64; 4]> {
        &self.rows
    }

    /// Uploads every packed row and releases the lease on failure.
    pub fn upload(self, rows: &[[u64; 4]]) -> Result<PopulatedAuxiliaryRows, FoldedWhirError> {
        let expected = self.rows.len();
        if rows.len() != expected {
            return Err(FoldedWhirError::Rows {
                rows: rows.len(),
                expected,
            });
        }
        self.rows
            .ctx
            .whir_upload(self.arena.rows.offset, rows.as_flattened())?;
        super::super::telemetry::auxiliary_rows_h2d(size_of_val(rows) as u64);
        Ok(PopulatedAuxiliaryRows(self))
    }

    /// The device address and row count for the exponent producer. The
    /// producer must enqueue all writes on this proof context's compute stream
    /// before committing. The address grants write access only under this lease.
    #[cfg(all(test, not(feature = "cuda")))]
    pub(crate) fn device_destination(&mut self) -> (*mut [u64; 4], usize) {
        (self.rows.device_mut().cast(), self.rows.len())
    }

    /// Transitions the lease after a device producer submits its writes.
    ///
    /// # Safety
    ///
    /// The proof context's compute stream must have accepted writes that initialize
    /// every word of every row. The producer must not use the destination after
    /// submitting those writes.
    pub unsafe fn assume_populated(self) -> PopulatedAuxiliaryRows {
        PopulatedAuxiliaryRows(self)
    }
}

/// A fully initialized auxiliary row slot ready to commit.
pub struct PopulatedAuxiliaryRows(AuxiliaryRows);

impl PopulatedAuxiliaryRows {
    /// Commits the rows after the caller binds the source descriptor to the transcript.
    pub fn commit<T: FieldTranscript<F128>>(
        self,
        transcript: &mut T,
    ) -> Result<(WhirCommitment, FoldedAuxiliaryOracle), PcsExecutionError<FoldedWhirError>> {
        let stream = Arc::new(ArenaStream(self.0.rows.ctx.clone()));
        self.commit_on(stream, transcript)
    }

    pub(super) fn commit_on<T: FieldTranscript<F128>>(
        self,
        stream: Arc<dyn WhirStream>,
        transcript: &mut T,
    ) -> Result<(WhirCommitment, FoldedAuxiliaryOracle), Failure> {
        let Self(AuxiliaryRows { rows, arena, shape }) = self;
        let _span = tracing::info_span!("cuda.whir.auxiliary.commit").entered();
        let (commitment, state) = commit_state(stream, arena, rows.len(), shape, transcript, None)?;
        Ok((
            commitment,
            FoldedAuxiliaryOracle {
                state,
                rows: rows.into_read_only(),
            },
        ))
    }
}

/// The auxiliary oracle, with its rows available for auxiliary reduction.
pub struct FoldedAuxiliaryOracle {
    state: BackendProverState<ResidentLevelZero>,
    rows: DeviceTable<[u64; 4]>,
}

impl FoldedAuxiliaryOracle {
    pub fn rows(&self) -> &DeviceTable<[u64; 4]> {
        &self.rows
    }

    /// Opens the auxiliary oracle and releases the slot even if opening fails.
    pub fn open<T: PreparedTranscript>(
        self,
        opening: &BitsOpening<'_>,
        transcript: &mut T,
    ) -> Result<WhirOpeningProof, PcsExecutionError<FoldedWhirError>> {
        let _span = tracing::info_span!("cuda.whir.auxiliary.open").entered();
        let Self { state, rows } = self;
        let result = open_backend_oracle(state, opening, transcript);
        drop(rows);
        result
    }

    pub(crate) fn open_stream<T: PreparedTranscript>(
        self,
        opening: &BitsOpening<'_>,
        transcript: &mut T,
        wire: &mut WireOutput,
    ) -> Result<(), PcsExecutionError<FoldedWhirError>> {
        let _span = tracing::info_span!("cuda.whir.auxiliary.open").entered();
        let Self { state, rows } = self;
        let result = open_backend_oracle_stream(state, opening, transcript, wire);
        drop(rows);
        result
    }
}
