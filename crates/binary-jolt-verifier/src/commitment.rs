//! Bit-table commitment contract: the commit phase absorbs every commitment
//! message after the preamble and before front-end challenges. The opening
//! follows absorption of all column values and the draw of the column point.
//! Its verifier authenticates
//! one table of bits whose multilinear extension equals `BitsOpening::value` at
//! the supplied point; packed honest-prover inputs alone do not establish this.
//! Larger-field challenges use consecutive little-endian scalar encodings.

use crate::admission::wire_bound::BackendWireBound;
use crate::hash_suite::HashSuite;
use crate::proof::stream::Stream;
use crate::{
    error::{BinaryJoltVerifierError, KeyError, ProofDecodeError},
    points::eq_table,
    whir::{
        bridge::slice_claims,
        error::{try_vec, WhirError, WhirPart},
        merkle::MerkleScratch,
        params::TraceOpening,
    },
};
use binary_jolt_arith::{Configuration, LOG_ROW_WORDS, LOG_SHEET_COLUMNS, SHEET_COLUMNS};
use jolt_field::{One, Zero, F128};
use jolt_transcript::{FieldTranscript, VerificationError};
use std::error::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
/// A bit table has 256 columns and `2^log_rows` rows; a scheme checks that its supported geometry admits the exponent.
pub struct BitsGeometry {
    /// The committed-table row exponent, admitted by the front end in `1..=32` and possibly bounded further by the scheme.
    pub log_rows: usize,
}

impl BitsGeometry {
    pub(crate) fn validate(&self) -> Result<(), WhirError> {
        if !(1..=32).contains(&self.log_rows) {
            return Err(WhirError::UnsupportedGeometry {
                log_rows: self.log_rows,
            });
        }
        Ok(())
    }
}

/// Dimensions of the two static faces, validated before any proportional allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StaticGeometry {
    log_K_bytecode: usize,
    log_image_words: usize,
}

/// Role of a face in the high static row coordinate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Face {
    Bytecode,
    Image,
}

impl StaticGeometry {
    const MIN_LOG_IMAGE_WORDS: usize = LOG_ROW_WORDS;
    pub(crate) const MAX_LOG_IMAGE_WORDS: usize = 26;
    /// Largest admitted `b_s`. The Johnson static table certifies `b_s <= 29`;
    /// this bound is the single runtime gate.
    pub(crate) const MAX_SCHEDULED_LOG_ROWS: usize = 25;

    /// One-sheet `rv64i` geometry.
    pub fn new(log_K_bytecode: usize, log_image_words: usize) -> Result<Self, KeyError> {
        Self::configured(Configuration::RV64I, log_K_bytecode, log_image_words)
    }
    /// Geometry of a configuration's static table: `b + 1 ≤ 25`, the scheduled
    /// static rows, so `b ≤ 24`.
    pub fn configured(
        configuration: Configuration,
        log_K_bytecode: usize,
        log_image_words: usize,
    ) -> Result<Self, KeyError> {
        if !(1..=configuration.max_log_bytecode()).contains(&log_K_bytecode)
            || log_K_bytecode + 1 > Self::MAX_SCHEDULED_LOG_ROWS
        {
            return Err(KeyError::BytecodeDimension);
        }
        Self::check_image_words(log_image_words).map_err(|_| KeyError::ImageDimension)?;
        Ok(Self {
            log_K_bytecode,
            log_image_words,
        })
    }
    /// Admits an image-word exponent, or returns the bound it violates: the minimum below
    /// the range, the maximum above it.
    pub(crate) fn check_image_words(log_image_words: usize) -> Result<(), usize> {
        if log_image_words < Self::MIN_LOG_IMAGE_WORDS {
            Err(Self::MIN_LOG_IMAGE_WORDS)
        } else if log_image_words > Self::MAX_LOG_IMAGE_WORDS {
            Err(Self::MAX_LOG_IMAGE_WORDS)
        } else {
            Ok(())
        }
    }
    /// Smallest admitted image region containing `words`; zero uses the minimum region.
    pub fn for_image_words(
        configuration: Configuration,
        log_K_bytecode: usize,
        words: u128,
    ) -> Result<Self, KeyError> {
        let log_image_words = words.saturating_sub(1).bit_width() as usize;
        Self::configured(
            configuration,
            log_K_bytecode,
            log_image_words.max(Self::MIN_LOG_IMAGE_WORDS),
        )
    }

    pub fn log_K_bytecode(&self) -> usize {
        self.log_K_bytecode
    }
    pub fn log_image_words(&self) -> usize {
        self.log_image_words
    }

    /// Static row exponent `b_s = 1 + max(b, m - 2)`.
    pub fn log_rows(&self) -> usize {
        1 + self
            .log_K_bytecode
            .max(self.log_image_words - LOG_ROW_WORDS)
    }
    /// Static-table mapping consumed by every bit-table scheme and allocation.
    pub fn table(&self) -> BitsGeometry {
        BitsGeometry {
            log_rows: self.log_rows(),
        }
    }
    /// Rows per face, `H`.
    pub fn rows_per_face(&self) -> usize {
        1usize << (self.log_rows() - 1)
    }
    /// Start of a face in the row buffer, with role as the high coordinate.
    pub fn face_offset(&self, face: Face) -> usize {
        match face {
            Face::Bytecode => 0,
            Face::Image => self.rows_per_face(),
        }
    }
    /// Variables of the packed table, `mu_s = b_s + 1`.
    pub fn packed_variables(&self) -> usize {
        self.log_rows() + 1
    }
    /// Packed face point, with zero padding and the role in the last coordinate.
    pub fn embed(&self, face: Face, claim: &FaceClaim<'_>) -> Result<Vec<F128>, WhirError> {
        let (expected, part, role) = match face {
            Face::Bytecode => (
                self.log_K_bytecode,
                WhirPart::BytecodeRowPoint,
                F128::zero(),
            ),
            Face::Image => (
                self.log_image_words - LOG_ROW_WORDS,
                WhirPart::ImageRowPoint,
                F128::one(),
            ),
        };
        for (part, expected, actual) in [
            (part, expected, claim.row_point.len()),
            (
                WhirPart::ColumnPoint,
                LOG_SHEET_COLUMNS,
                claim.column_point.len(),
            ),
            (WhirPart::Columns, SHEET_COLUMNS, claim.columns.len()),
        ] {
            if expected != actual {
                return Err(WhirError::Shape {
                    part,
                    expected,
                    actual,
                });
            }
        }
        let mut point = try_vec(part, self.packed_variables())?;
        point.extend(claim.column_point.get(LOG_SHEET_COLUMNS - 1).copied());
        point.extend_from_slice(claim.row_point);
        point.resize(self.packed_variables() - 1, F128::zero());
        point.push(role);
        Ok(point)
    }

    /// The packed-symbol partials for a checked static face.
    pub(crate) fn face_slices(
        &self,
        face: Face,
        claim: &FaceClaim<'_>,
    ) -> Result<[F128; 128], WhirError> {
        let point = self.embed(face, claim)?;
        slice_claims(
            &FaceClaim {
                row_point: point.get(1..).unwrap_or_default(),
                column_point: claim.column_point,
                columns: claim.columns,
            },
            self.table(),
        )
    }
}

/// The trace claim and, for a committed program, the role-selected static face claims left by
/// the front-end reductions.
pub struct OpeningRequest<'a> {
    pub trace: BitsOpening<'a>,
    pub statics: Option<StaticOpening<'a>>,
}

/// Proof evidence for the main trace opening.
pub enum OpeningInput<'a, S: BitsCommitmentScheme + ?Sized> {
    Public(&'a S::OpeningProof),
    Committed(CommittedInput<'a, S>),
}

/// Evidence for the joint opening of the trace and the committed program.
pub enum CommittedInput<'a, S: BitsCommitmentScheme + ?Sized> {
    Owned(&'a S::CommittedOpeningProof),
    Compact {
        bytes: &'a [u8],
        configuration: Configuration,
    },
}

/// Destination for the canonical static-key bytes, shared by serialization and hashing.
pub trait ByteSink {
    fn append(&mut self, bytes: &[u8]);
}
impl ByteSink for Vec<u8> {
    fn append(&mut self, bytes: &[u8]) {
        self.extend_from_slice(bytes);
    }
}

/// The full column vector and the least-significant-bit-first opening points.
/// Schemes check lengths 8, `log_rows`, and 256 before evaluating this request.
pub struct BitsOpening<'a> {
    /// Geometry of the table authenticated during the commit phase.
    pub geometry: BitsGeometry,
    /// Eight low-variable-first column coordinates, drawn after the column vector is absorbed.
    pub column_point: &'a [F128],
    /// `log_rows` low-variable-first row coordinates from the final reduction batch.
    pub row_point: &'a [F128],
    /// Exactly 256 column evaluations at `row_point`, in bit-column index order.
    pub columns: &'a [F128],
}
/// One trace claim on the packed bit table. Growth-sheet reductions supply the
/// partials directly; the T branch derives them from `BitsOpening::claim`.
pub struct BitsClaim<'a> {
    pub column_point_high: F128,
    pub row_point: &'a [F128],
    pub partials: &'a [F128; 128],
}

impl BitsClaim<'_> {
    /// Checks the point length before the opening consumes any transcript messages.
    pub fn validate_geometry(&self, geometry: BitsGeometry) -> Result<(), WhirError> {
        geometry.validate()?;
        if self.row_point.len() != geometry.log_rows {
            return Err(WhirError::Shape {
                part: WhirPart::RowPoint,
                expected: geometry.log_rows,
                actual: self.row_point.len(),
            });
        }
        Ok(())
    }
}

impl<'a> BitsOpening<'a> {
    /// Derives the T branch's packed-bit claim in caller-owned partial storage,
    /// checking all opening dimensions before returning it.
    pub fn claim<'b>(&self, partials: &'b mut [F128; 128]) -> Result<BitsClaim<'b>, WhirError>
    where
        'a: 'b,
    {
        *partials = slice_claims(
            &FaceClaim {
                row_point: self.row_point,
                column_point: self.column_point,
                columns: self.columns,
            },
            self.geometry,
        )?;
        let column_point_high = self.column_point.last().copied().ok_or(WhirError::Shape {
            part: WhirPart::ColumnPoint,
            expected: LOG_SHEET_COLUMNS,
            actual: self.column_point.len(),
        })?;
        Ok(BitsClaim {
            column_point_high,
            row_point: self.row_point,
            partials,
        })
    }

    /// Evaluation of the column vector at the column point, after shape checks.
    pub fn value(&self) -> F128 {
        let Ok(weights) = eq_table(self.column_point) else {
            return F128::zero();
        };
        self.columns
            .iter()
            .zip(weights)
            .map(|(value, weight)| weight * *value)
            .sum()
    }
}

/// One face's column evaluations at its own row and column points.
#[derive(Clone, Copy, Debug)]
pub struct FaceClaim<'a> {
    pub row_point: &'a [F128],
    pub column_point: &'a [F128],
    pub columns: &'a [F128],
}

/// Role-selected claims authenticated against the program key's shared static table.
pub struct StaticOpening<'a> {
    pub geometry: StaticGeometry,
    pub bytecode: FaceClaim<'a>,
    pub image: Option<FaceClaim<'a>>,
}

impl<'a> StaticOpening<'a> {
    /// The bytecode face is mandatory in committed mode. The caller checks the
    /// role-selected image presence before constructing this opening.
    pub fn of_faces(
        geometry: Option<StaticGeometry>,
        bytecode: Option<FaceClaim<'a>>,
        image: Option<FaceClaim<'a>>,
    ) -> Result<Option<Self>, ProofDecodeError> {
        match (geometry, bytecode, image) {
            (Some(geometry), Some(bytecode), image) => Ok(Some(Self {
                geometry,
                bytecode,
                image,
            })),
            (None, None, None) => Ok(None),
            _ => Err(ProofDecodeError::ProofShape),
        }
    }
}

/// Canonical encoding of a scheme commitment or opening for the supplied bit-table geometry.
/// The decoder accepts exactly complete strings emitted by the writer and rejects malformed strings without panicking.
pub trait BitsWire: Sized {
    /// Parameter-set identity carried by a commitment before its messages are absorbed.
    /// Objects without selectable parameters use the baseline identity.
    fn transcript_parameter_set(&self) -> u8 {
        1
    }

    /// Send the commitment body and any commit samples. The stream header
    /// already fixes the parameters, so schemes with a marker omit it here.
    fn send_commitment(&self, send: impl FnOnce(&[u8], &[F128])) {
        let mut bytes = Vec::new();
        self.write(&mut bytes);
        send(&bytes, &[]);
    }

    /// Appends this object's complete canonical bytes, without an envelope length prefix.
    fn write(&self, out: &mut Vec<u8>);
    /// Decodes the whole slice for this geometry, returning `None` for unsupported geometry or malformed bytes.
    fn read(bytes: &[u8], geometry: BitsGeometry) -> Option<Self>;
}
/// Canonical static-key encoding; readers check exact lengths before allocating.
pub trait StaticWire: Sized {
    fn write(&self, out: &mut impl ByteSink);
    fn read(bytes: &[u8], geometry: StaticGeometry) -> Option<Self>;
}
/// Canonical static-opening encoding at the key geometry and public trace row exponent.
pub trait StaticOpeningWire: Sized {
    fn write(&self, out: &mut Vec<u8>);
    fn read(bytes: &[u8], geometry: StaticGeometry) -> Option<Self>;
}
/// Authenticates a bit table and its multilinear opening through a transcript-coupled two-phase lifecycle.
/// Commit absorption precedes all front-end challenges; opening consumes retained state after `columns` are absorbed and the column point is drawn.
pub trait BitsCommitmentScheme {
    /// The descriptor backend implemented by this scheme. An unnamed scheme admits no row.
    const BACKEND_ID: Option<u16> = None;

    /// Reads the root and samples selected by the admitted parameter set.
    fn read_stream_commitment(
        stream: &mut Stream<'_>,
        geometry: BitsGeometry,
        opening: TraceOpening,
        parameter_set: u8,
    ) -> Result<Self::Commitment, BinaryJoltVerifierError> {
        let _ = (geometry, opening, parameter_set);
        Err(stream.error(ProofDecodeError::Scheme))
    }

    /// Consume just the opening selected by the request. Subsequent openings
    /// share this stream and have no length prefix.
    fn verify_trace_stream<T: FieldTranscript<F128>>(
        _setup: &Self::VerifierSetup,
        _state: Self::VerifierState,
        _static_state: Option<&Self::StaticState>,
        _request: &OpeningRequest<'_>,
        stream: &mut Stream<'_>,
        _session: (&mut T, &mut MerkleScratch),
    ) -> Result<(), BinaryJoltVerifierError> {
        Err(stream.error(ProofDecodeError::Scheme))
    }

    /// Dimension-derived planned-proof ceilings, also used for in-memory proofs.
    fn planned_backend_bound(
        _geometry: BitsGeometry,
        _statics: Option<StaticGeometry>,
        _configuration: Configuration,
        _commitment: &Self::Commitment,
    ) -> Result<Option<BackendWireBound>, ProofDecodeError> {
        Ok(None)
    }
    /// The same ceilings before the trace is committed, for the parameter set
    /// whose transcript identity is `parameter_set`. A prover uses them to
    /// bound a proof's size before it builds the witness. Schemes without this
    /// hook supply no bound.
    fn trace_backend_bound(
        _geometry: BitsGeometry,
        _statics: Option<StaticGeometry>,
        _configuration: Configuration,
        _parameter_set: u8,
    ) -> Result<Option<BackendWireBound>, ProofDecodeError> {
        Ok(None)
    }
    /// Allocation-free planned-proof backend validation and section ceilings.
    /// Schemes without this hook supply no resource certificate; the production
    /// planner registration must exclude them. Test schemes retain their codec.
    fn preparse_planned_backend(
        _commitment: &[u8],
        _opening: &[u8],
        _geometry: BitsGeometry,
        _trace_opening: TraceOpening,
        _configuration: Configuration,
    ) -> Result<Option<BackendWireBound>, ProofDecodeError> {
        Ok(None)
    }
    /// Geometry-fixed stored portion of the program key.
    type StaticKey: StaticWire;
    /// Immutable static commit state borrowed by every proof's opening checks.
    type StaticState;
    type StaticOpeningProof: StaticOpeningWire;
    /// One opening of the trace and committed program selected by the scheme.
    type CommittedOpeningProof;
    fn write_committed_opening(
        proof: &Self::CommittedOpeningProof,
        out: &mut Vec<u8>,
        geometry: BitsGeometry,
        static_geometry: StaticGeometry,
        configuration: Configuration,
        commitment: &Self::Commitment,
    ) -> Result<(), Self::Error>;
    fn read_committed_opening(
        bytes: &[u8],
        geometry: BitsGeometry,
        static_geometry: StaticGeometry,
        configuration: Configuration,
        commitment: &Self::Commitment,
    ) -> Option<Self::CommittedOpeningProof>;
    /// Returns `None` when the scheme does not support this evidence form.
    fn verify_committed_opening<T: FieldTranscript<F128>>(
        setup: &Self::VerifierSetup,
        state: Self::VerifierState,
        static_state: &Self::StaticState,
        opening: &BitsOpening<'_>,
        statics: &StaticOpening<'_>,
        proof: CommittedInput<'_, Self>,
        transcript: &mut T,
    ) -> Option<Result<(), Self::Error>>;

    /// Verifies the main opening in the program mode fixed by the key and request.
    fn verify_trace_opening<T: FieldTranscript<F128>>(
        setup: &Self::VerifierSetup,
        state: Self::VerifierState,
        static_state: Option<&Self::StaticState>,
        request: &OpeningRequest<'_>,
        proof: OpeningInput<'_, Self>,
        transcript: &mut T,
    ) -> Result<(), BinaryJoltVerifierError> {
        let result = match (static_state, &request.statics, proof) {
            (None, None, OpeningInput::Public(proof)) => {
                Self::verify_opening(setup, state, &request.trace, proof, transcript)
            }
            (Some(static_state), Some(statics), OpeningInput::Committed(proof)) => {
                Self::verify_committed_opening(
                    setup,
                    state,
                    static_state,
                    &request.trace,
                    statics,
                    proof,
                    transcript,
                )
                .ok_or(BinaryJoltVerifierError::ProofShape(
                    ProofDecodeError::Scheme,
                ))?
            }
            _ => {
                return Err(BinaryJoltVerifierError::ProofShape(
                    ProofDecodeError::ProofShape,
                ))
            }
        };
        result.map_err(|error| BinaryJoltVerifierError::Opening(Box::new(error)))
    }

    #[doc(hidden)]
    fn verify_trace_opening_in<T: FieldTranscript<F128>>(
        setup: &Self::VerifierSetup,
        state: Self::VerifierState,
        static_state: Option<&Self::StaticState>,
        request: &OpeningRequest<'_>,
        proof: OpeningInput<'_, Self>,
        (transcript, _scratch): (&mut T, &mut MerkleScratch),
    ) -> Result<(), BinaryJoltVerifierError> {
        Self::verify_trace_opening(setup, state, static_state, request, proof, transcript)
    }

    /// Decodes the trace opening using its already decoded public commitment.
    fn read_opening(
        bytes: &[u8],
        geometry: BitsGeometry,
        opening: TraceOpening,
        commitment: &Self::Commitment,
    ) -> Option<Self::OpeningProof>;
    /// Checks borrowed opening framing without allocating proof-owned buffers.
    /// `None` means the scheme does not implement the borrowed decoder;
    /// `Some(Err(_))` means it supports borrowed decoding and rejected the bytes.
    fn check_borrowed_opening(
        _bytes: &[u8],
        _geometry: BitsGeometry,
        _trace_opening: TraceOpening,
        _configuration: Configuration,
        _commitment: &Self::Commitment,
    ) -> Option<Result<(), ProofDecodeError>> {
        None
    }

    /// Replays the static commit on its own independent transcript.
    /// `suite` is the key's digest hash, which also authenticates its tree.
    fn verify_static_commit<T: FieldTranscript<F128>>(
        setup: &Self::VerifierSetup,
        suite: HashSuite,
        geometry: StaticGeometry,
        key: &Self::StaticKey,
        transcript: &mut T,
    ) -> Result<Self::StaticState, Self::Error>;
    /// Public setup borrowed throughout commitment and opening verification.
    type VerifierSetup;
    /// Canonically encoded commit-phase messages bound to the table geometry.
    type Commitment: BitsWire;
    /// State retained after commit verification and consumed by one opening check.
    type VerifierState;
    /// Canonically encoded evidence that the committed table contains bits and has the requested evaluation.
    type OpeningProof: BitsWire;
    /// Typed errors for unsupported geometry, malformed commit messages or rejected openings.
    type Error: Error + Send + Sync + 'static;
    /// Decodes the commitment of a trace that `opening` opens. Schemes whose
    /// commitment grammar does not depend on the opening keep [`BitsWire::read`].
    fn read_commitment(
        bytes: &[u8],
        geometry: BitsGeometry,
        _opening: TraceOpening,
    ) -> Option<Self::Commitment> {
        Self::Commitment::read(bytes, geometry)
    }
    /// Absorbs all scheme commitment messages after the preamble and returns retained verification state.
    /// Returns a scheme error for unsupported geometry or rejected messages.
    /// The commitment serves `opening`; a public trace opening later opens on
    /// its configured schedule. `suite` is the proof's digest hash, which also
    /// authenticates the committed tree and every tree the opening adds.
    fn verify_commit<T: FieldTranscript<F128>>(
        setup: &Self::VerifierSetup,
        suite: HashSuite,
        geometry: BitsGeometry,
        opening: TraceOpening,
        commitment: &Self::Commitment,
        transcript: &mut T,
    ) -> Result<Self::VerifierState, Self::Error>;
    /// Consumes the retained state and authenticates one bit table whose extension at the supplied points equals `opening.value()`.
    /// Checks opening dimensions and returns a scheme error if the bit-table or evaluation claim fails.
    fn verify_opening<T: FieldTranscript<F128>>(
        setup: &Self::VerifierSetup,
        state: Self::VerifierState,
        opening: &BitsOpening<'_>,
        proof: &Self::OpeningProof,
        transcript: &mut T,
    ) -> Result<(), Self::Error>;
}

/// Draws ceil(length / 16) challenges, keeping the requested prefix of their bytes.
pub fn squeeze_bytes<T: FieldTranscript<F128>>(
    transcript: &mut T,
    out: &mut [u8],
) -> Result<(), VerificationError> {
    let (chunks, tail) = out.as_chunks_mut::<16>();
    for chunk in chunks {
        *chunk = transcript.challenge()?.to_raw().to_le_bytes();
    }
    if !tail.is_empty() {
        let bytes = transcript.challenge()?.to_raw().to_le_bytes();
        for (target, byte) in tail.iter_mut().zip(bytes) {
            *target = byte;
        }
    }
    Ok(())
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "tests inspect admitted literal dimensions"
)]
mod static_geometry_tests {
    use super::{Face, StaticGeometry};
    use crate::error::KeyError;
    // keep: (e) rejects invalid commitment dimensions before sizing
    #[test]
    fn constructor_checks_geometry_before_sizing() {
        for (b, m) in [(0, 2), (25, 2), (usize::MAX, 2)] {
            assert_eq!(StaticGeometry::new(b, m), Err(KeyError::BytecodeDimension));
        }
        for m in [0, 1, 27, usize::MAX] {
            assert_eq!(StaticGeometry::new(1, m), Err(KeyError::ImageDimension));
        }
        let geometry = StaticGeometry::new(1, 5).unwrap();
        assert_eq!(geometry.log_rows(), 4);
        assert_eq!(geometry.packed_variables(), 5);
        assert_eq!(geometry.rows_per_face(), 8);
        assert_eq!(geometry.face_offset(Face::Bytecode), 0);
        assert_eq!(geometry.face_offset(Face::Image), 8);
    }
}
