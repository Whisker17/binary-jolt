//! Typed faults shared by commitment verification and proving.

use crate::commitment::{BitsGeometry, StaticGeometry};
use crate::error::{BinaryJoltVerifierError, ProofDecodeError};
use crate::hash_suite::HashSuite;
use crate::points::PointsError;
use jolt_transcript::VerificationError;
use thiserror::Error;

/// The buffer or protocol component measured by a size or shape check.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum WhirPart {
    #[error("rows")]
    Rows,
    #[error("column point")]
    ColumnPoint,
    /// The trace row point.
    #[error("cycle point")]
    CyclePoint,
    #[error("columns")]
    Columns,
    #[error("lane values")]
    LaneValues,
    #[error("levels")]
    Levels,
    #[error("rounds")]
    Rounds,
    #[error("final values")]
    FinalValues,
    #[error("leaves")]
    Leaves,
    #[error("digests")]
    Digests,
    #[error("nonce")]
    Nonce,
    #[error("bytecode row point")]
    BytecodeRowPoint,
    #[error("image row point")]
    ImageRowPoint,
    #[error("row point")]
    RowPoint,
    #[error("overflow")]
    Overflow,
    #[error("commit samples")]
    CommitSamples,
}

/// Protocol challenge protected by a configured nonce.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum WhirPhase {
    #[error("bridge")]
    Bridge,
    #[error("fold")]
    Fold,
    #[error("positions")]
    Positions,
    #[error("batch")]
    Batch,
    #[error("closing")]
    Closing,
}

/// Failures are reported in protocol order: geometry, shapes, then each
/// level's proof of work, counts, authentication and terminal equations.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum WhirError {
    #[error("invalid opening wire at byte {at}: {error}")]
    Wire {
        at: usize,
        error: Box<ProofDecodeError>,
    },
    #[error("transcript failure")]
    Transcript,

    #[error("committed opening format does not match the public schedule")]
    JoinFormatMismatch,
    #[error("malformed generated schedule at level {level}")]
    InvalidSchedule { level: usize },
    #[error("hash suite mismatch: expected {expected:?}, got {actual:?}")]
    HashSuiteMismatch {
        expected: HashSuite,
        actual: HashSuite,
    },
    #[error("trace parameter set mismatch: expected {expected}, got {actual}")]
    ParameterSetMismatch { expected: u8, actual: u8 },
    #[error("unsupported trace parameter set {id}")]
    UnsupportedParameterSet { id: u8 },
    #[error(
        "no generated trace parameters for row exponent {log_rows}, parameter set {parameter_set}"
    )]
    MissingParameters { log_rows: usize, parameter_set: u8 },
    #[error(
        "committed trace source parameter set {parameter_set} does not open the configured commitment"
    )]
    IncompatibleTraceSource { parameter_set: u8 },
    #[error("unsupported row exponent {log_rows}")]
    UnsupportedGeometry { log_rows: usize },
    #[error("geometry mismatch: expected {expected:?}, got {actual:?}")]
    GeometryMismatch {
        expected: BitsGeometry,
        actual: BitsGeometry,
    },
    #[error("{part} shape: expected {expected}, got {actual}")]
    Shape {
        part: WhirPart,
        expected: usize,
        actual: usize,
    },
    #[error("level {level} {part} count: expected {expected}, got {actual}")]
    CountMismatch {
        level: usize,
        part: WhirPart,
        expected: usize,
        actual: usize,
    },
    #[error("{part} length overflow")]
    LengthOverflow { part: WhirPart },
    #[error("{part} allocation failed")]
    Allocation { part: WhirPart },
    #[error("{phase} nonce shape at level {level}, round {round}")]
    NonceShape {
        phase: WhirPhase,
        level: usize,
        round: usize,
    },
    #[error("{phase} proof of work failed at level {level}, round {round}")]
    PhaseProofOfWork {
        phase: WhirPhase,
        level: usize,
        round: usize,
    },
    #[error("level {level} Merkle authentication failed")]
    MerkleAuthentication { level: usize },
    #[error("final code mismatch at position {position}")]
    FinalCodeMismatch { position: usize },
    #[error("closing identity mismatch")]
    ClosingIdentityMismatch,
    #[error("point evaluation failed: {0}")]
    PointEvaluation(#[source] PointsError),
    #[error("static geometry mismatch: expected {expected:?}, got {actual:?}")]
    StaticGeometryMismatch {
        expected: StaticGeometry,
        actual: StaticGeometry,
    },
    #[error("static opening context mismatch: expected {expected:?}, got {actual:?}")]
    StaticOpeningContextMismatch {
        expected: StaticGeometry,
        actual: StaticGeometry,
    },
}

/// Computes a product of lengths without wrapping; the empty product is one.
pub fn checked_product(part: WhirPart, lengths: &[usize]) -> Result<usize, WhirError> {
    lengths.iter().try_fold(1usize, |product, length| {
        product
            .checked_mul(*length)
            .ok_or(WhirError::LengthOverflow { part })
    })
}

/// Returns an empty vector with capacity for `len` elements. The byte length
/// is checked before reservation, and reservation failure is recoverable.
pub fn try_vec<T>(part: WhirPart, len: usize) -> Result<Vec<T>, WhirError> {
    let _bytes = checked_product(part, &[len, std::mem::size_of::<T>()])?;
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| WhirError::Allocation { part })?;
    Ok(out)
}

impl WhirError {
    pub(super) fn wire(error: BinaryJoltVerifierError) -> Self {
        if let BinaryJoltVerifierError::Wire { at, error } = error {
            Self::Wire {
                at,
                error: Box::new(error),
            }
        } else {
            Self::JoinFormatMismatch
        }
    }

    pub(crate) fn into_verifier(self) -> BinaryJoltVerifierError {
        if let Self::Wire { at, error } = self {
            BinaryJoltVerifierError::Wire { at, error: *error }
        } else {
            BinaryJoltVerifierError::Opening(Box::new(self))
        }
    }
}

impl From<VerificationError> for WhirError {
    fn from(_: VerificationError) -> Self {
        Self::Transcript
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests assert successful reservations")]
mod tests {
    use super::{checked_product, try_vec, WhirError, WhirPart};
    use std::error::Error;

    // keep: (e) WHIR size overflow reports the failing proof part
    #[test]
    fn length_overflow_preserves_part() {
        assert_eq!(
            checked_product(WhirPart::Leaves, &[usize::MAX, 2]),
            Err(WhirError::LengthOverflow {
                part: WhirPart::Leaves
            })
        );
        assert_eq!(
            try_vec::<u64>(WhirPart::Rows, usize::MAX),
            Err(WhirError::LengthOverflow {
                part: WhirPart::Rows
            })
        );
    }

    // keep: (e) WHIR allocation failure reports the failing proof part
    #[test]
    fn allocation_failure_preserves_part() {
        assert_eq!(
            try_vec::<u8>(WhirPart::Digests, isize::MAX.unsigned_abs()),
            Err(WhirError::Allocation {
                part: WhirPart::Digests
            })
        );
    }

    // keep: (a) valid sizes reserve capacity and WHIR errors meet standard bounds
    #[test]
    fn size_helpers_contract() {
        assert_eq!(checked_product(WhirPart::Levels, &[]), Ok(1));
        assert_eq!(checked_product(WhirPart::Rows, &[32, 4, 8]), Ok(1024));
        let out = try_vec::<u64>(WhirPart::Rows, 16).unwrap();
        assert_eq!(out, [] as [u64; 0]);
        assert!(out.capacity() >= 16);
        fn error_contract<T: Error + Send + Sync + 'static>() {}
        error_contract::<WhirError>();
        error_contract::<WhirPart>();
    }
}
