use binary_jolt_integer::{LeasePool, ProofPrime, Residue};
use binary_jolt_verifier::bitz::piop::{IntegerLayout, BIGINT_CLASSES};
use jolt_transcript::{FieldTranscript, ProverTranscript};

use super::{prove_packed, BigintRows, Proved, ProverError, Witness};
use crate::bitz::witness::PackedLogical;

/// CPU oracle for the maintained device PIOP benchmark and conformance tests.
/// Rows use the canonical bigint encoder's logical words, indexed by class ordinal.
/// The transcript must already bind q, as for [`super::prove`].
pub fn prove_bigint<'q, T>(
    fq: &ProofPrime<'q>,
    pool: &LeasePool<'q>,
    layout: &IntegerLayout,
    witness: &Witness,
    rows: &[BigintRows; BIGINT_CLASSES],
    transcript: &mut T,
) -> Result<Proved<'q>, ProverError>
where
    T: FieldTranscript<Residue<'q>> + ProverTranscript + Send,
{
    let logical =
        PackedLogical::new_bigint(layout, witness, rows).map_err(|_| ProverError::Shape)?;
    prove_packed(fq, pool, &logical, transcript, None)
}
