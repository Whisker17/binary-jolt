//! Test stand-in for the binary-field RV64I protocol. Packed opening rows enforce
//! bit values, and collision resistance of their digest binds a unique table.
//! Commitment absorption binds that digest before the front-end challenges;
//! opening verifies its evaluation at the supplied points. The retained prover
//! state shares the rows. This scheme is not succinct: opening uses 32 bytes per
//! cycle and verification is linear in the trace length. It exists for end-to-end
//! protocol tests before a production scheme is attached, and is not for use
//! outside tests. The trace resource bound is 20, checked before allocation.

use super::{BitsCommitmentProver, PcsDispatchError};
use binary_jolt_arith::family::segments::MAX_LOG_ROWS;
use binary_jolt_arith::{BitsRow, Configuration};
use binary_jolt_transcript::schedule::Output;
use binary_jolt_verifier::admission::wire_bound::{BackendWireBound, OpeningWireBound};
use binary_jolt_verifier::commitment::{
    BitsCommitmentScheme, BitsGeometry, BitsOpening, BitsWire, ByteSink, CommittedInput, Face,
    OpeningInput, OpeningRequest, StaticGeometry, StaticOpening, StaticOpeningWire, StaticWire,
};
use binary_jolt_verifier::error::{BinaryJoltVerifierError, ProofDecodeError};
use binary_jolt_verifier::hash_suite::{HashSuite, SuiteHasher};
use binary_jolt_verifier::points::{eq_index, PointsError};
use binary_jolt_verifier::proof::stream::Stream;
use binary_jolt_verifier::transcript::{absorb, Digest256, PreparedTranscript};
use binary_jolt_verifier::whir::{merkle::MerkleScratch, params::TraceOpening};
use jolt_field::{One, Zero, F128};
use jolt_transcript::FieldTranscript;
use std::{ops::Deref, sync::Arc};
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
/// Digest of the row exponent followed by packed rows in row and word order.
pub struct TransparentCommitment(
    /// Exactly 32 canonical commitment bytes, absorbed raw after the preamble.
    pub [u8; 32],
);
#[derive(Clone, Debug, PartialEq, Eq)]
/// The complete packed table opened by the test scheme; its digest and multilinear evaluation are verified.
pub struct TransparentOpening<R = Arc<[BitsRow]>>(
    /// Exactly `2^log_rows` rows, shared with retained prover state and encoded as four little-endian words per row.
    pub R,
);
/// Retained prover commitment state sharing the packed table allocation until `open` consumes it.
pub struct TransparentState<R = Arc<[BitsRow]>> {
    geometry: BitsGeometry,
    commitment: TransparentCommitment,
    bits: R,
}
/// Immutable static table authenticated by the key's preprocessing transcript.
pub struct TransparentStaticState {
    geometry: StaticGeometry,
    bits: Arc<Vec<BitsRow>>,
}

/// The static key already contains all rows, so the opening carries no bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TransparentStaticOpening;

impl StaticOpeningWire for TransparentStaticOpening {
    fn write(&self, _out: &mut Vec<u8>) {}
    fn read(bytes: &[u8], _geometry: StaticGeometry) -> Option<Self> {
        bytes.is_empty().then_some(Self)
    }
}

impl TransparentStaticState {
    fn verify(&self, opening: &StaticOpening<'_>) -> Result<(), TransparentError> {
        if self.geometry != opening.geometry {
            return Err(TransparentError::Geometry);
        }
        for (face, claim) in std::iter::once((Face::Bytecode, &opening.bytecode))
            .chain(opening.image.as_ref().map(|image| (Face::Image, image)))
        {
            let point = self
                .geometry
                .embed(face, claim)
                .map_err(|_| TransparentError::OpeningShape)?;
            let request = BitsOpening {
                geometry: self.geometry.table(),
                row_point: &point[1..],
                column_point: claim.column_point,
                columns: claim.columns,
            };
            TransparentCore::<25>::verify_partials(&request, &self.bits)?;
        }
        Ok(())
    }
}

/// Test-only bit-table scheme admitting exponents at most 20 and opening the complete packed table.
/// Commit absorbs its digest before front-end challenges; open consumes retained state after column absorption and point drawing.
pub struct TransparentBits;
impl TransparentBits {
    /// Checks the supplied face claims against the table in the static key.
    pub fn verify_static_opening<T: FieldTranscript<F128>>(
        _setup: &(),
        state: &TransparentStaticState,
        opening: &StaticOpening<'_>,
        _proof: &TransparentStaticOpening,
        _transcript: &mut T,
    ) -> Result<(), TransparentError> {
        state.verify(opening)
    }

    pub(crate) fn absorb_static_rows<T: FieldTranscript<F128>>(
        geometry: StaticGeometry,
        rows: &[BitsRow],
        transcript: &mut T,
    ) -> Result<(), TransparentError> {
        let commitment = TransparentCore::<25>::digest(geometry.table(), rows)?;
        let _ = TransparentCore::<25>::verify_commit(
            &(),
            geometry.table(),
            TraceOpening::Public,
            &commitment,
            transcript,
        )?;
        Ok(())
    }
}
struct TransparentCore<const LIMIT: usize>;
#[derive(Debug, Error)]
/// Unsupported geometry, malformed table shape or a rejected digest or evaluation claim.
pub enum TransparentError {
    #[error("unsupported transparent bit-table exponent {log_rows}")]
    /// The requested exponent exceeds the scheme's bound, checked before allocation.
    Dimension { log_rows: usize },
    #[error("bit-table row count differs from its geometry")]
    /// The packed table does not contain the number of rows selected by its geometry.
    RowCount,
    #[error("opening has invalid point or column dimensions")]
    /// Opening points are not of widths `LOG_SHEET_COLUMNS` and `log_rows`, or the column vector does not have `SHEET_COLUMNS` values.
    OpeningShape,
    #[error("opening geometry differs from the retained commitment geometry")]
    /// The opening's row exponent differs from the retained commitment geometry.
    Geometry,
    #[error("opening table digest differs from the commitment")]
    /// The disclosed packed table is not bound by the retained digest.
    Digest,
    #[error("opening value differs from the committed bit table")]
    /// A table partial disagrees with the corresponding folded column pair.
    Evaluation,
    #[error(transparent)]
    /// A supplied point does not fit the integer-index domain needed for evaluation.
    Points(#[from] PointsError),
}
impl<const LIMIT: usize> TransparentCore<LIMIT> {
    fn rows(geometry: BitsGeometry) -> Result<usize, TransparentError> {
        if geometry.log_rows > LIMIT
            || geometry.log_rows > MAX_LOG_ROWS
            || geometry.log_rows >= usize::BITS as usize
        {
            return Err(TransparentError::Dimension {
                log_rows: geometry.log_rows,
            });
        }
        Ok(1_usize << geometry.log_rows)
    }
    fn digest(
        geometry: BitsGeometry,
        bits: &[BitsRow],
    ) -> Result<TransparentCommitment, TransparentError> {
        if bits.len() != Self::rows(geometry)? {
            return Err(TransparentError::RowCount);
        }
        let mut hash = SuiteHasher::new(HashSuite::Sha3_256);
        hash.update((geometry.log_rows as u64).to_le_bytes());
        for row in bits {
            for word in row {
                hash.update(word.to_le_bytes());
            }
        }
        Ok(TransparentCommitment(hash.finalize()))
    }
    fn read_commitment(bytes: &[u8], geometry: BitsGeometry) -> Option<TransparentCommitment> {
        let _ = Self::rows(geometry).ok()?;
        Some(TransparentCommitment(bytes.try_into().ok()?))
    }
    fn read_rows(bytes: &[u8], geometry: BitsGeometry) -> Option<Vec<BitsRow>> {
        let count = Self::rows(geometry).ok()?;
        if bytes.len() != count.checked_mul(size_of::<BitsRow>())? {
            return None;
        }
        let mut rows = Vec::new();
        rows.try_reserve_exact(count).ok()?;
        for row in bytes.as_chunks::<{ size_of::<BitsRow>() }>().0 {
            let mut words = BitsRow::default();
            for (word, bytes) in words
                .iter_mut()
                .zip(row.as_chunks::<{ size_of::<u64>() }>().0)
            {
                *word = u64::from_le_bytes(*bytes);
            }
            rows.push(words);
        }
        Some(rows)
    }
    fn read_opening(bytes: &[u8], geometry: BitsGeometry) -> Option<TransparentOpening> {
        Self::read_rows(bytes, geometry).map(|rows| TransparentOpening(rows.into()))
    }
    fn verify_commit<T: FieldTranscript<F128>>(
        _setup: &(),
        geometry: BitsGeometry,
        _trace_opening: TraceOpening,
        commitment: &TransparentCommitment,
        transcript: &mut T,
    ) -> Result<(BitsGeometry, TransparentCommitment), TransparentError> {
        let _ = Self::rows(geometry)?;
        absorb(transcript, &Digest256(commitment.0));
        Ok((geometry, *commitment))
    }
    fn verify_opening<T: FieldTranscript<F128>>(
        _setup: &(),
        state: (BitsGeometry, TransparentCommitment),
        opening: &BitsOpening<'_>,
        proof: &TransparentOpening,
        _transcript: &mut T,
    ) -> Result<(), TransparentError> {
        let _ = Self::rows(opening.geometry)?;
        if state.0.log_rows != opening.geometry.log_rows {
            return Err(TransparentError::Geometry);
        }
        if Self::digest(opening.geometry, &proof.0)? != state.1 {
            return Err(TransparentError::Digest);
        }
        Self::verify_partials(opening, &proof.0)
    }
    fn verify_partials(
        opening: &BitsOpening<'_>,
        bits: &[BitsRow],
    ) -> Result<(), TransparentError> {
        let mut partials = [F128::zero(); 128];
        let claim = opening
            .claim(&mut partials)
            .map_err(|_| TransparentError::OpeningShape)?;
        claim
            .validate_geometry(opening.geometry)
            .map_err(|_| TransparentError::OpeningShape)?;
        let mut expected = [F128::zero(); 128];
        for (j, row) in bits.iter().enumerate() {
            let cycle = eq_index(claim.row_point, j)?;
            let low_weight = cycle * (F128::one() + claim.column_point_high);
            let high_weight = cycle * claim.column_point_high;
            for (b, partial) in expected.iter_mut().enumerate() {
                if row
                    .get(b / 64)
                    .is_some_and(|word| (word >> (b % 64)) & 1 != 0)
                {
                    *partial += low_weight;
                }
                if row
                    .get((b + 128) / 64)
                    .is_some_and(|word| (word >> (b % 64)) & 1 != 0)
                {
                    *partial += high_weight;
                }
            }
        }
        if &expected != claim.partials {
            return Err(TransparentError::Evaluation);
        }
        Ok(())
    }
    fn commit<T: PreparedTranscript>(
        _setup: &(),
        geometry: BitsGeometry,
        bits: &Arc<[BitsRow]>,
        transcript: &mut T,
    ) -> Result<(TransparentCommitment, TransparentState), TransparentError> {
        let commitment = Self::digest(geometry, bits)?;
        let _ = Self::verify_commit(&(), geometry, TraceOpening::Public, &commitment, transcript)?;
        Ok((
            commitment,
            TransparentState {
                geometry,
                commitment,
                bits: Arc::clone(bits),
            },
        ))
    }
    fn open<T: PreparedTranscript>(
        _setup: &(),
        state: TransparentState,
        opening: &BitsOpening<'_>,
        transcript: &mut T,
    ) -> Result<TransparentOpening, TransparentError> {
        let proof = TransparentOpening(state.bits);
        Self::verify_opening(
            &(),
            (state.geometry, state.commitment),
            opening,
            &proof,
            transcript,
        )?;
        Ok(proof)
    }
}
impl<R> TransparentOpening<R>
where
    R: Deref,
    R::Target: AsRef<[BitsRow]>,
{
    fn write_canonical(&self, out: &mut impl ByteSink) {
        for row in self.0.deref().as_ref() {
            for word in row {
                out.append(&word.to_le_bytes());
            }
        }
    }
}
impl StaticWire for TransparentOpening<Arc<Vec<BitsRow>>> {
    fn write(&self, out: &mut impl ByteSink) {
        self.write_canonical(out);
    }
    fn read(bytes: &[u8], geometry: StaticGeometry) -> Option<Self> {
        TransparentCore::<25>::read_rows(bytes, geometry.table()).map(|rows| Self(Arc::new(rows)))
    }
}
impl BitsWire for TransparentCommitment {
    fn send_commitment(&self, send: impl FnOnce(&[u8], &[F128])) {
        send(&self.0, &[]);
    }

    fn write(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.0);
    }
    fn read(bytes: &[u8], geometry: BitsGeometry) -> Option<Self> {
        TransparentCore::<20>::read_commitment(bytes, geometry)
    }
}
impl BitsWire for TransparentOpening {
    fn write(&self, out: &mut Vec<u8>) {
        self.write_canonical(out);
    }
    fn read(bytes: &[u8], geometry: BitsGeometry) -> Option<Self> {
        TransparentCore::<20>::read_opening(bytes, geometry)
    }
}
impl TransparentOpening {
    /// Reads just the disclosed trace rows. Static rows are already in the key.
    pub fn read_stream(
        stream: &mut Stream<'_>,
        geometry: BitsGeometry,
    ) -> Result<Self, BinaryJoltVerifierError> {
        let count = TransparentCore::<20>::rows(geometry)
            .map_err(|_| stream.error(ProofDecodeError::Dimensions))?;
        let bytes = stream.rows(count, size_of::<BitsRow>())?;
        Self::read(bytes, geometry).ok_or_else(|| stream.error(ProofDecodeError::Scheme))
    }
}

impl BitsCommitmentScheme for TransparentBits {
    const BACKEND_ID: Option<u16> = Some(2);

    fn read_stream_commitment(
        stream: &mut Stream<'_>,
        geometry: BitsGeometry,
        _opening: TraceOpening,
        parameter_set: u8,
    ) -> Result<Self::Commitment, BinaryJoltVerifierError> {
        if parameter_set != 1 {
            return Err(stream.error(ProofDecodeError::Scheme));
        }
        let _rows = TransparentCore::<20>::rows(geometry)
            .map_err(|_| stream.error(ProofDecodeError::Dimensions))?;
        Ok(TransparentCommitment(stream.digest()?))
    }

    fn verify_trace_stream<T: FieldTranscript<F128>>(
        setup: &Self::VerifierSetup,
        state: Self::VerifierState,
        static_state: Option<&Self::StaticState>,
        request: &OpeningRequest<'_>,
        stream: &mut Stream<'_>,
        session: (&mut T, &mut MerkleScratch),
    ) -> Result<(), BinaryJoltVerifierError> {
        let proof = (
            TransparentOpening::read_stream(stream, state.0)?,
            TransparentStaticOpening,
        );
        let input = if request.statics.is_some() {
            OpeningInput::Committed(CommittedInput::Owned(&proof))
        } else {
            OpeningInput::Public(&proof.0)
        };
        Self::verify_trace_opening_in(setup, state, static_state, request, input, session)
    }

    fn trace_backend_bound(
        geometry: BitsGeometry,
        _statics: Option<StaticGeometry>,
        _configuration: Configuration,
        parameter_set: u8,
    ) -> Result<Option<BackendWireBound>, ProofDecodeError> {
        if parameter_set != 1 {
            return Err(ProofDecodeError::Scheme);
        }
        let rows =
            TransparentCore::<20>::rows(geometry).map_err(|_| ProofDecodeError::Dimensions)?;
        let bytes =
            u64::try_from(rows * size_of::<BitsRow>()).map_err(|_| ProofDecodeError::Length)?;
        Ok(Some(BackendWireBound {
            framed_commitment_bytes: 32,
            framed_opening_bytes: bytes,
            opening: OpeningWireBound {
                bytes,
                leaf_bytes: bytes,
                ..Default::default()
            },
        }))
    }

    fn read_opening(
        bytes: &[u8],
        geometry: BitsGeometry,
        _opening: TraceOpening,
        _commitment: &Self::Commitment,
    ) -> Option<Self::OpeningProof> {
        Self::OpeningProof::read(bytes, geometry)
    }

    type StaticKey = TransparentOpening<Arc<Vec<BitsRow>>>;
    type StaticState = TransparentStaticState;
    type StaticOpeningProof = TransparentStaticOpening;
    type CommittedOpeningProof = (TransparentOpening, TransparentStaticOpening);

    fn write_committed_opening(
        proof: &Self::CommittedOpeningProof,
        out: &mut Vec<u8>,
        _geometry: BitsGeometry,
        _static_geometry: StaticGeometry,
        _configuration: Configuration,
        _commitment: &TransparentCommitment,
    ) -> Result<(), TransparentError> {
        BitsWire::write(&proof.0, out);
        StaticOpeningWire::write(&proof.1, out);
        Ok(())
    }

    fn read_committed_opening(
        bytes: &[u8],
        geometry: BitsGeometry,
        static_geometry: StaticGeometry,
        _configuration: Configuration,
        _commitment: &TransparentCommitment,
    ) -> Option<Self::CommittedOpeningProof> {
        Some((
            <TransparentOpening as BitsWire>::read(bytes, geometry)?,
            TransparentStaticOpening::read(&[], static_geometry)?,
        ))
    }

    fn verify_committed_opening<T: FieldTranscript<F128>>(
        setup: &(),
        state: Self::VerifierState,
        static_state: &TransparentStaticState,
        opening: &BitsOpening<'_>,
        statics: &StaticOpening<'_>,
        proof: CommittedInput<'_, Self>,
        transcript: &mut T,
    ) -> Option<Result<(), TransparentError>> {
        let CommittedInput::Owned(proof) = proof else {
            return None;
        };
        Some(
            Self::verify_opening(setup, state, opening, &proof.0, transcript).and_then(|()| {
                Self::verify_static_opening(setup, static_state, statics, &proof.1, transcript)
            }),
        )
    }
    fn verify_static_commit<T: FieldTranscript<F128>>(
        _setup: &(),
        _suite: HashSuite,
        geometry: StaticGeometry,
        key: &Self::StaticKey,
        transcript: &mut T,
    ) -> Result<Self::StaticState, Self::Error> {
        Self::absorb_static_rows(geometry, &key.0, transcript)?;
        Ok(TransparentStaticState {
            geometry,
            bits: Arc::clone(&key.0),
        })
    }

    type VerifierSetup = ();
    type Commitment = TransparentCommitment;
    type VerifierState = (BitsGeometry, TransparentCommitment);
    type OpeningProof = TransparentOpening;
    type Error = TransparentError;
    fn verify_commit<T: FieldTranscript<F128>>(
        setup: &(),
        _suite: HashSuite,
        geometry: BitsGeometry,
        trace_opening: TraceOpening,
        commitment: &Self::Commitment,
        transcript: &mut T,
    ) -> Result<Self::VerifierState, Self::Error> {
        TransparentCore::<20>::verify_commit(setup, geometry, trace_opening, commitment, transcript)
    }
    fn verify_opening<T: FieldTranscript<F128>>(
        setup: &(),
        state: Self::VerifierState,
        opening: &BitsOpening<'_>,
        proof: &Self::OpeningProof,
        transcript: &mut T,
    ) -> Result<(), Self::Error> {
        TransparentCore::<20>::verify_opening(setup, state, opening, proof, transcript)
    }
}
impl BitsCommitmentProver for TransparentBits {
    fn open_dispatched_stream<T: PreparedTranscript>(
        setup: &Self::ProverSetup,
        state: Self::DispatchState,
        opening: &BitsOpening<'_>,
        transcript: &mut T,
        wire: &mut Output,
    ) -> Result<(), PcsDispatchError> {
        let trace = Self::open_dispatched(setup, state, opening, transcript)?;
        wire.hint_words("trace.rows", trace.0.as_ref().as_flattened());
        Ok(())
    }

    fn open_committed_dispatched_stream<T: PreparedTranscript>(
        setup: &Self::ProverSetup,
        state: Self::DispatchState,
        static_state: &Self::StaticProverState,
        opening: &BitsOpening<'_>,
        statics: &StaticOpening<'_>,
        transcript: &mut T,
        wire: &mut Output,
    ) -> Result<(), PcsDispatchError> {
        Self::open_dispatched_stream(setup, state, opening, transcript, wire)?;
        Self::open_static(setup, static_state, statics, transcript)
            .map(|_| ())
            .map_err(|error| PcsDispatchError::Scheme(Box::new(error)))
    }
    fn open_committed_dispatched<T: PreparedTranscript>(
        setup: &(),
        state: TransparentState,
        static_state: &TransparentStaticState,
        opening: &BitsOpening<'_>,
        statics: &StaticOpening<'_>,
        transcript: &mut T,
    ) -> Result<Self::CommittedOpeningProof, PcsDispatchError> {
        let trace = Self::open_dispatched(setup, state, opening, transcript)?;
        let statics = Self::open_static(setup, static_state, statics, transcript)
            .map_err(|error| PcsDispatchError::Scheme(Box::new(error)))?;
        Ok((trace, statics))
    }
    type StaticProverState = TransparentStaticState;
    fn verifier_setup(setup: &()) -> &() {
        setup
    }
    fn commit_static<T: PreparedTranscript>(
        _setup: &(),
        suite: HashSuite,
        geometry: StaticGeometry,
        rows: &Arc<Vec<BitsRow>>,
        transcript: &mut T,
    ) -> Result<(Self::StaticKey, Self::StaticProverState), Self::Error> {
        let key = TransparentOpening(Arc::clone(rows));
        let state = Self::verify_static_commit(&(), suite, geometry, &key, transcript)?;
        Ok((key, state))
    }

    fn open_static<T: PreparedTranscript>(
        _setup: &(),
        state: &Self::StaticProverState,
        opening: &StaticOpening<'_>,
        _transcript: &mut T,
    ) -> Result<Self::StaticOpeningProof, Self::Error> {
        state.verify(opening)?;
        Ok(TransparentStaticOpening)
    }

    type ProverSetup = ();
    type TraceParameters = ();
    type ProverState = TransparentState;
    fn commit<T: PreparedTranscript>(
        setup: &(),
        _suite: HashSuite,
        _parameters: &(),
        geometry: BitsGeometry,
        _trace_opening: TraceOpening,
        bits: &Arc<[BitsRow]>,
        transcript: &mut T,
    ) -> Result<(Self::Commitment, Self::ProverState), Self::Error> {
        TransparentCore::<20>::commit(setup, geometry, bits, transcript)
    }
    fn open<T: PreparedTranscript>(
        setup: &(),
        state: Self::ProverState,
        opening: &BitsOpening<'_>,
        transcript: &mut T,
    ) -> Result<Self::OpeningProof, Self::Error> {
        TransparentCore::<20>::open(setup, state, opening, transcript)
    }
    type DispatchState = TransparentState;
    fn open_dispatched<T: PreparedTranscript>(
        setup: &(),
        state: TransparentState,
        opening: &BitsOpening<'_>,
        transcript: &mut T,
    ) -> Result<Self::OpeningProof, PcsDispatchError> {
        Self::open(setup, state, opening, transcript)
            .map_err(|error| PcsDispatchError::Scheme(Box::new(error)))
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests use fixed valid table dimensions")]
mod tests {
    use super::{TransparentCore, TransparentError, TransparentOpening, TransparentStaticState};
    use binary_jolt_arith::BitsRow;
    use binary_jolt_verifier::commitment::{
        BitsGeometry, BitsOpening, FaceClaim, StaticGeometry, StaticOpening,
    };
    use binary_jolt_verifier::transcript::recorded_fixture;
    use jolt_field::{One, Zero, F128};
    use std::sync::Arc;

    // keep: (d) Packed trace rows end before the next word and do not enter the transcript.
    #[test]
    fn transparent_stream_reads_only_the_committed_rows() {
        use super::{
            BitsCommitmentScheme, HashSuite, MerkleScratch, OpeningRequest, Stream, TraceOpening,
            TransparentBits,
        };
        let geometry = BitsGeometry { log_rows: 1 };
        let rows = [[0; 4]; 2];
        let digest = TransparentCore::<20>::digest(geometry, &rows).unwrap();
        let mut bytes = digest.0.to_vec();
        bytes.extend([0; 64]);
        bytes.extend(17_u64.to_le_bytes());
        let mut input = Stream::new(&bytes, 0);
        let commitment =
            TransparentBits::read_stream_commitment(&mut input, geometry, TraceOpening::Public, 1)
                .unwrap();
        assert_eq!(commitment, digest);
        let mut transcript = recorded_fixture(b"transparent-stream");
        let mut expected = recorded_fixture(b"transparent-stream");
        let state = TransparentBits::verify_commit(
            &(),
            HashSuite::Sha3_256,
            geometry,
            TraceOpening::Public,
            &commitment,
            &mut transcript,
        )
        .unwrap();
        let _state = TransparentCore::<20>::verify_commit(
            &(),
            geometry,
            TraceOpening::Public,
            &digest,
            &mut expected,
        )
        .unwrap();
        let request = OpeningRequest {
            trace: BitsOpening {
                geometry,
                column_point: &[F128::zero(); 8],
                row_point: &[F128::zero()],
                columns: &[F128::zero(); 256],
            },
            statics: None,
        };
        TransparentBits::verify_trace_stream(
            &(),
            state,
            None,
            &request,
            &mut input,
            (&mut transcript, &mut MerkleScratch::default()),
        )
        .unwrap();
        assert_eq!(transcript.events(), expected.events());
        assert_eq!(input.word().unwrap(), 17);
        input.finish().unwrap();
    }

    // keep: (e) trace and static faces reject a false partial hidden by the low column coordinates
    #[test]
    fn transparent_trace_and_static_reject_false_partial_hidden_by_low_column_point() {
        let geometry = BitsGeometry { log_rows: 1 };
        let bits: Arc<[BitsRow]> = Arc::from([[0; 4]; 2]);
        let digest = TransparentCore::<20>::digest(geometry, &bits).unwrap();
        let mut columns = [F128::zero(); 256];
        *columns.get_mut(1).unwrap() = F128::one();
        let opening = BitsOpening {
            geometry,
            column_point: &[F128::zero(); 8],
            row_point: &[F128::zero()],
            columns: &columns,
        };
        assert_eq!(opening.value(), F128::zero());
        let mut transcript = recorded_fixture(b"transparent-partials");
        assert!(matches!(
            TransparentCore::<20>::verify_opening(
                &(),
                (geometry, digest),
                &opening,
                &TransparentOpening(bits),
                &mut transcript,
            ),
            Err(TransparentError::Evaluation)
        ));
        let geometry = StaticGeometry::new(1, 2).unwrap();
        let bits = Arc::new(vec![[0; 4]; 4]);
        let state = TransparentStaticState { geometry, bits };
        let statics = StaticOpening {
            geometry,
            bytecode: FaceClaim {
                row_point: opening.row_point,
                column_point: opening.column_point,
                columns: opening.columns,
            },
            image: None,
        };
        assert!(matches!(
            state.verify(&statics),
            Err(TransparentError::Evaluation)
        ));
    }

    mod sha3_fixtures {
        use super::*;

        #[test]
        fn table_digest_independent_kat() {
            let rows = [
                [
                    0x0123_4567_89ab_cdef,
                    0xfedc_ba98_7654_3210,
                    0x8000_0000_0000_0001,
                    0x0102_0304_0506_0708,
                ],
                [u64::MAX, 0x55aa_55aa_55aa_55aa, 0xdead_beef_cafe_babe, 0x42],
            ];
            let digest =
                TransparentCore::<20>::digest(BitsGeometry { log_rows: 1 }, &rows).unwrap();
            // Frozen from the LE exponent followed by the eight LE row words.
            let hex = "de56466b645215a0983ca16317709be98124b5d68e46436a18ae5f2732a58200";
            let expected: [u8; 32] = std::array::from_fn(|i| {
                u8::from_str_radix(hex.get(2 * i..2 * i + 2).unwrap(), 16).unwrap()
            });
            assert_eq!(digest.0, expected);
        }
    }
}
