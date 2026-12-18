//! RAM snapshot identities and certificates for two adjacent chunk requests.
//! Certificates authenticate exports; execution acceptance belongs to the join.

use crate::{
    admission::wire_bound::OpeningWireBound,
    commitment::{BitsGeometry, BitsOpening},
    continuation::CHUNK_LOG_RAM_MAX,
    error::ProofDecodeError,
    points::{equality_table, PointsError},
    proof::stream::Stream,
    transcript::{
        BinaryJoltVerifierTranscript, Digest256, Fields128, Identity, PayloadBuffer, PayloadError,
        Session, SessionTranscript, Word,
    },
    whir::{
        error::WhirError,
        merkle::MerkleScratch,
        params::{ParameterSet, Schedule},
        wire::WhirCommitment,
        WhirBits, WhirVerifierState,
    },
};
use core::ops::RangeInclusive;
use jolt_field::{One, Zero, F128};
use thiserror::Error;

pub(crate) const SNAPSHOT_BITS_MAX: u8 = 31;
pub const SNAPSHOT_WORD_EXPONENTS: RangeInclusive<u8> = 5..=SNAPSHOT_BITS_MAX;

/// The full committed RAM state, zero above the declared word exponent: the
/// exponent `n`, the root and, when the snapshot schedule's level 0 is
/// Johnson, the commit samples `y_1, y_2`. [`Self::new`]
/// is the only constructor, so the samples are present exactly when the
/// schedule of `n` draws them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SnapshotIdentity {
    n: u8,
    root: [u8; 32],
    samples: Option<[F128; 2]>,
}

impl SnapshotIdentity {
    /// Rejects an exponent outside `5..=31` and samples that the snapshot
    /// schedule of `n` does not draw, or missing samples that it does.
    pub fn new(n: u8, root: [u8; 32], samples: Option<[F128; 2]>) -> Result<Self, SnapshotError> {
        Self::checked(n, root, samples.as_ref().map_or(&[], |samples| samples))
    }

    /// The identity of a snapshot commitment with exponent `n`, under the
    /// checks of [`Self::new`].
    pub fn from_commitment(n: u8, commitment: &WhirCommitment) -> Result<Self, SnapshotError> {
        Self::checked(n, commitment.root, &commitment.samples)
    }

    fn checked(n: u8, root: [u8; 32], samples: &[F128]) -> Result<Self, SnapshotError> {
        let geometry = Self::geometry_of(n)?;
        let expected = Schedule::snapshot(geometry.log_rows)?.commit_samples();
        let samples = match *samples {
            [] if expected == 0 => None,
            [y_1, y_2] if expected == 2 => Some([y_1, y_2]),
            _ => {
                return Err(SnapshotError::Samples {
                    expected,
                    actual: samples.len(),
                })
            }
        };
        Ok(Self { n, root, samples })
    }

    pub fn n(&self) -> u8 {
        self.n
    }

    pub fn root(&self) -> [u8; 32] {
        self.root
    }

    pub fn samples(&self) -> Option<[F128; 2]> {
        self.samples
    }

    pub fn geometry(self) -> Result<BitsGeometry, SnapshotError> {
        Self::geometry_of(self.n)
    }

    pub fn geometry_of(n: u8) -> Result<BitsGeometry, SnapshotError> {
        if !SNAPSHOT_WORD_EXPONENTS.contains(&n) {
            return Err(SnapshotError::Exponent(n));
        }
        Ok(BitsGeometry {
            log_rows: usize::from(n) - 2,
        })
    }

    /// The canonical commit session of a snapshot with exponent `n`
    /// (`docs/book/src/06-continuations.md`, "Snapshots"): the fixed session
    /// identifier, then the instance `Word n`. The commitment then absorbs the
    /// root and, at a Johnson level 0, draws `z_1, z_2` and absorbs
    /// `y_1, y_2`. No proof's identity enters, so every chunk that commits the
    /// same table derives the same root, points and samples.
    pub fn commit_session<T: SessionTranscript>(n: u8) -> Result<T, SnapshotError> {
        let _ = Self::geometry_of(n)?;
        let mut instance = PayloadBuffer::new();
        instance.push(&Word::new(u64::from(n), u64::from(SNAPSHOT_BITS_MAX))?);
        Ok(T::from_session(&Session::snapshot_commit(instance)))
    }

    /// Replays the commit session from `(n, root)` and returns the opening
    /// state, whose sample points the replay draws and never reads from a
    /// proof.
    fn verifier_state(self) -> Result<WhirVerifierState, SnapshotError> {
        self.commit::<BinaryJoltVerifierTranscript<'_>>()
            .map(|(_, state)| state)
    }

    pub(crate) fn commit<T: SessionTranscript>(
        self,
    ) -> Result<(T, WhirVerifierState), SnapshotError> {
        let mut transcript: T = Self::commit_session(self.n)?;
        let commitment = WhirCommitment {
            parameters: ParameterSet::UNPREFIXED,
            root: self.root,
            samples: self.samples.map_or_else(Vec::new, Vec::from),
        };
        let state = WhirBits::snapshot_state(self.geometry()?, &commitment, &mut transcript)?;
        Ok((transcript, state))
    }
}

/// Recomputed from a chunk's verified transcript and its column values.
/// A certificate contains none of these fields.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SnapshotRequest {
    pub chunk: u32,
    pub snapshot: SnapshotIdentity,
    pub row_point: Vec<F128>,
    pub column_point: [F128; 8],
    pub columns: Box<[F128; 256]>,
}

impl SnapshotRequest {
    pub fn validate(&self) -> Result<(), SnapshotError> {
        let geometry = self.snapshot.geometry()?;
        if self.row_point.len() != geometry.log_rows {
            return Err(SnapshotError::RowPoint {
                expected: geometry.log_rows,
                actual: self.row_point.len(),
            });
        }
        Ok(())
    }

    pub fn opening(&self) -> Result<BitsOpening<'_>, SnapshotError> {
        self.validate()?;
        Ok(BitsOpening {
            geometry: self.snapshot.geometry()?,
            row_point: &self.row_point,
            column_point: &self.column_point,
            columns: self.columns.as_ref(),
        })
    }

    /// Evaluates this snapshot as RAM in a chunk's possibly larger address
    /// domain. The high-coordinate equality prefactor is never inverted.
    pub fn ram_value(&self, address: &[F128], bit: &[F128]) -> Result<F128, SnapshotError> {
        self.validate()?;
        let n = usize::from(self.snapshot.n());
        if address.len() < n || address.len() > usize::from(CHUNK_LOG_RAM_MAX) || bit.len() != 6 {
            return Err(SnapshotError::Request);
        }
        let (low, high) = address.split_at(n);
        let (word, row) = low.split_at(2);
        if row != self.row_point.as_slice() {
            return Err(SnapshotError::Request);
        }
        let word_weights = equality_table(word)?;
        let bit_weights = equality_table(bit)?;
        let mut value = F128::zero();
        for (columns, word_weight) in self.columns.as_chunks::<64>().0.iter().zip(word_weights) {
            for (column, bit_weight) in columns.iter().zip(&bit_weights) {
                value += *column * word_weight * *bit_weight;
            }
        }
        let extension: F128 = high
            .iter()
            .map(|coordinate| F128::one() + *coordinate)
            .product();
        Ok(extension * value)
    }

    fn bind(&self, instance: &mut PayloadBuffer) -> Result<(), SnapshotError> {
        self.validate()?;
        instance.push(&Fields128::new(&self.row_point, self.row_point.len())?);
        let coordinate = self.column_point.last().ok_or(SnapshotError::Request)?;
        instance.push(&Fields128::new(std::slice::from_ref(coordinate), 1)?);
        instance.push(&Fields128::new(self.columns.as_ref(), 256)?);
        Ok(())
    }
}

/// Execution identity and the index of the successor of this cut.
#[derive(Clone, Copy)]
pub struct SnapshotContext {
    pub identity: Identity,
    pub key_digest: [u8; 32],
    pub cut: u32,
}

impl SnapshotContext {
    /// Binds the snapshot identity with its samples, the two actual verified
    /// requests and the post-terminal seals before the first bridge
    /// challenge. The fixed order is predecessor, successor.
    pub fn transcript<T: SessionTranscript>(
        &self,
        out: &SnapshotRequest,
        input: &SnapshotRequest,
        seals: &[[u8; 32]; 2],
    ) -> Result<T, SnapshotError> {
        if self.cut == 0
            || out.chunk.checked_add(1) != Some(self.cut)
            || input.chunk != self.cut
            || out.snapshot != input.snapshot
        {
            return Err(SnapshotError::Request);
        }
        out.validate()?;
        input.validate()?;
        let mut instance = PayloadBuffer::new();
        instance.push(&Digest256(self.key_digest));
        instance.push(&Word::new(u64::from(self.cut), u64::from(u32::MAX))?);
        instance.push(&Word::new(u64::from(out.snapshot.n()), 31)?);
        instance.push(&Digest256(out.snapshot.root()));
        absorbed_root!(&out.snapshot.root());
        if let Some(samples) = &out.snapshot.samples {
            instance.push(&Fields128::new(samples, 2)?);
        }
        out.bind(&mut instance)?;
        input.bind(&mut instance)?;
        for seal in seals {
            instance.push(&Digest256(*seal));
        }
        Ok(T::from_session(&Session::snapshot_certificate(
            self.identity,
            instance,
        )))
    }
}

/// Only the WHIR messages are sent. Requests and seals come from the chunks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SnapshotCertificate {
    pub opening: Vec<u8>,
}

impl SnapshotCertificate {
    pub fn to_bytes(&self, n: u8) -> Result<Vec<u8>, SnapshotError> {
        let _ = Self::check_owned(n, &self.opening)?;
        Ok(self.opening.clone())
    }

    pub(crate) fn check_bytes(n: u8, bytes: &[u8]) -> Result<u64, SnapshotError> {
        SnapshotCertificateBytes::new(bytes).check_span(n)
    }

    pub(crate) fn check_owned(n: u8, bytes: &[u8]) -> Result<u64, SnapshotError> {
        if bytes.is_empty() || !bytes.len().is_multiple_of(8) {
            return Err(SnapshotError::Encoding);
        }
        Self::check_bytes(n, bytes)
    }

    pub fn from_bytes(n: u8, bytes: &[u8]) -> Result<Self, SnapshotError> {
        let _ = Self::check_owned(n, bytes)?;
        let mut opening = Vec::new();
        opening
            .try_reserve_exact(bytes.len())
            .map_err(|_| SnapshotError::Encoding)?;
        opening.extend_from_slice(bytes);
        Ok(Self { opening })
    }
}

/// A snapshot certificate packet whose grammar is checked against the verified cut.
#[derive(Clone, Copy)]
pub struct SnapshotCertificateBytes<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> SnapshotCertificateBytes<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        Self::at(bytes, 0)
    }

    /// A bounded packet within an outer request, starting at its absolute byte offset.
    pub fn at(bytes: &'a [u8], at: usize) -> Self {
        Self { bytes, at }
    }

    /// Bounds the packet without copying it. Verification consumes the opening.
    pub fn from_bytes(n: u8, bytes: &'a [u8]) -> Result<Self, SnapshotError> {
        let packet = Self::new(bytes);
        let _ = packet.check_span(n)?;
        Ok(packet)
    }

    // Keep partial words for the payload reader or the final trailing-byte check.
    fn check_span(self, n: u8) -> Result<u64, SnapshotError> {
        let geometry = SnapshotIdentity::geometry_of(n)?;
        let schedule = Schedule::snapshot(geometry.log_rows)?;
        let length = || WhirError::Wire {
            at: self.at,
            error: Box::new(ProofDecodeError::Length),
        };
        let bound = OpeningWireBound::for_schedule(&schedule)
            .map_err(|_| length())?
            .bytes;
        if self.at.checked_add(self.bytes.len()).is_none()
            || u64::try_from(self.bytes.len()).map_err(|_| length())? > bound
        {
            return Err(length().into());
        }
        Ok(bound)
    }

    pub(crate) fn stream(self) -> Stream<'a> {
        Stream::new(self.bytes, self.at)
    }
}

/// Verifies the certificate only, with requests and seals reconstructed by the
/// caller. It does not certify the execution or bypass its profile gate.
pub fn verify_certificate(
    context: &SnapshotContext,
    out: &SnapshotRequest,
    input: &SnapshotRequest,
    seals: &[[u8; 32]; 2],
    certificate: &SnapshotCertificate,
) -> Result<(), SnapshotError> {
    verify_snapshot_opening(
        context,
        out,
        input,
        seals,
        SnapshotCertificateBytes::new(&certificate.opening),
        &mut MerkleScratch::default(),
    )
}

pub(crate) fn verify_snapshot_opening(
    context: &SnapshotContext,
    out: &SnapshotRequest,
    input: &SnapshotRequest,
    seals: &[[u8; 32]; 2],
    opening: SnapshotCertificateBytes<'_>,
    scratch: &mut MerkleScratch,
) -> Result<(), SnapshotError> {
    snapshot_opening::<BinaryJoltVerifierTranscript<'_>>(
        context, out, input, seals, opening, scratch,
    )
    .map(drop)
}

pub(crate) fn snapshot_opening<T: SessionTranscript>(
    context: &SnapshotContext,
    out: &SnapshotRequest,
    input: &SnapshotRequest,
    seals: &[[u8; 32]; 2],
    opening: SnapshotCertificateBytes<'_>,
    scratch: &mut MerkleScratch,
) -> Result<T, SnapshotError> {
    let _ = opening.check_span(out.snapshot.n())?;
    let mut transcript: T = context.transcript(out, input, seals)?;
    let state = out.snapshot.verifier_state()?;
    WhirBits::verify_snapshot_pair(
        state,
        [&out.opening()?, &input.opening()?],
        opening,
        &mut transcript,
        scratch,
    )?;
    Ok(transcript)
}

#[derive(Debug, Error)]
pub enum SnapshotError {
    #[error("snapshot word exponent {0} is outside 5..=31")]
    Exponent(u8),
    #[error("snapshot has {actual} commit samples, its schedule draws {expected}")]
    Samples { expected: usize, actual: usize },
    #[error("snapshot request does not match its ordered cut")]
    Request,
    #[error("snapshot row point has {actual} coordinates, expected {expected}")]
    RowPoint { expected: usize, actual: usize },
    #[error("snapshot opening encoding is not canonical")]
    Encoding,
    #[error("snapshot words exceed the admitted domain")]
    Words,
    #[error(transparent)]
    Payload(#[from] PayloadError),
    #[error(transparent)]
    Whir(#[from] WhirError),
    #[error(transparent)]
    Point(#[from] PointsError),
}
