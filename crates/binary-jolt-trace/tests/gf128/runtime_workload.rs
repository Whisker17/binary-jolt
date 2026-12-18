//! Canonical verifier service calls, shared by native and RV test execution.

use binary_jolt_arith::ROW_WORDS;
use binary_jolt_integer::Modulus;
use binary_jolt_verifier::public::bytecode::packed_columns;
use binary_jolt_verifier::transcript::{
    BinaryJoltVerifierTranscript, PayloadBuffer, Session, SessionTranscript, Word,
};
use jolt_algebra::F128;
use jolt_transcript::FieldTranscript;

pub fn evaluate() -> Option<[u128; 6]> {
    let mut instance = PayloadBuffer::new();
    instance.push(&Word::new(42, u64::MAX).ok()?);
    let mut transcript =
        BinaryJoltVerifierTranscript::from_session(&Session::snapshot_commit(instance));
    let first: F128 = transcript.challenge().ok()?;
    transcript.public_message(&[0x0123_4567_89ab_cdefu64; 2]);
    let second: F128 = transcript.challenge().ok()?;

    // Zero coordinates select row zero. The other nonzero row must not contribute.
    let mut rows = vec![[0; ROW_WORDS]; 8192];
    rows[0][0] = 1;
    rows[8191][0] = 2;
    let columns = packed_columns::<F128>(&rows, &[F128::from_raw(0); 13]).ok()?;
    let product = Modulus::new((1u128 << 116) + 33)
        .ok()?
        .with_lease(|fq| fq.to_canonical(fq.from_u64(6) * fq.from_u64(7)))
        .ok()?;
    Some([
        first.to_raw(),
        second.to_raw(),
        columns[0].to_raw(),
        u128::from(columns[1..].iter().all(|value| value.to_raw() == 0)),
        rayon::current_num_threads() as u128,
        product,
    ])
}
