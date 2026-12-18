//! The recursive BitZ prover (`docs/book/src/protocol/bitz.md`, "Multi-level BitZ with parity
//! CRT"): it walks the verifier's `bitz::exponent::verify` in the same order and calls its shape,
//! grind, row-base, child-combination and claim functions, so every formula keeps its verifier
//! owner.
//!
//! The caller computes [`BitzWitness`] first, commits its shared auxiliary rows,
//! then runs [`prove`] on the same transcript.

mod batch;
mod wire;
#[cfg(not(target_os = "zkvm"))]
pub(crate) use batch::prove_ticked;
use binary_jolt_transcript::schedule::Output;
pub use wire::Messages;
mod partials;
mod store;

pub use partials::BitzWitness;
pub use store::StoreError;

use binary_jolt_kernels::product_tree::ProductTreeError;
#[cfg(feature = "test-utils")]
use binary_jolt_verifier::bitz::plan::PlanError;
use binary_jolt_verifier::bitz::{
    auxiliary::AuxError,
    exponent::{claims::BitClaim, BitzError, PublicInput},
};
use jolt_field::F128;
use jolt_sumcheck::{ProverRoundChannel, SumcheckError};
use jolt_transcript::{FieldTranscript, PrivateChannel, ProverTranscript, VerificationError};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum BitzProveError {
    #[error(transparent)]
    Bitz(#[from] BitzError),
    #[error(transparent)]
    Aux(#[from] AuxError),
    #[error(transparent)]
    Store(#[from] StoreError),
    #[error("expected at most {expected} words of input bits, got {got}")]
    Bits { expected: usize, got: usize },
    #[error("the witness has no bit table for level {level}")]
    Table { level: usize },
    #[error(transparent)]
    Kernel(#[from] ProductTreeError),
    #[error(transparent)]
    Transcript(#[from] VerificationError),
    #[error(transparent)]
    Sumcheck(#[from] SumcheckError<F128>),
    #[cfg(feature = "test-utils")]
    #[error(transparent)]
    Plan(#[from] PlanError),
}

/// The exponent and parity proofs and the bit claims they reduce to, equal to
/// what `verify` returns on the same transcript.
pub struct BitzProof {
    pub bytes: Vec<u8>,
    pub claims: Vec<BitClaim>,
}

pub fn prove<T: FieldTranscript<F128> + ProverTranscript>(
    input: &PublicInput<'_, '_>,
    witness: &BitzWitness<'_>,
    transcript: &mut T,
) -> Result<BitzProof, BitzProveError> {
    batch::prove(input, witness, transcript, None)
}

pub(super) fn prove_stream<T: FieldTranscript<F128> + ProverTranscript>(
    input: &PublicInput<'_, '_>,
    witness: &BitzWitness<'_>,
    transcript: &mut T,
    output: Option<&mut Output>,
) -> Result<BitzProof, BitzProveError> {
    batch::prove(input, witness, transcript, output)
}

struct ExponentProver<'a, T, G> {
    writer: Messages<'a>,
    transcript: &'a mut T,
    grind: G,
}

impl<T, G> ProverRoundChannel<F128> for ExponentProver<'_, T, G>
where
    T: FieldTranscript<F128> + ProverTranscript,
    G: Fn(usize) -> Result<u32, BitzError>,
{
    type Error = BitzProveError;

    fn bind_input_claim(&mut self, claim: &F128) -> Result<(), BitzProveError> {
        binary_jolt_verifier::transcript::bind_derived_clear_hook(self.transcript, claim);
        Ok(())
    }

    fn send_round(&mut self, _round: usize, wire: &[F128]) -> Result<(), BitzProveError> {
        self.writer.fields("bitz.round", wire);
        self.transcript.append_private(wire);
        Ok(())
    }

    fn round_challenge(&mut self, round: usize, _degree: usize) -> Result<F128, BitzProveError> {
        let bits = (self.grind)(round)?;
        let nonce = self.transcript.public_grind(bits)?;
        self.writer.nonce(bits, nonce)?;
        Ok(self.transcript.challenge()?)
    }
}
