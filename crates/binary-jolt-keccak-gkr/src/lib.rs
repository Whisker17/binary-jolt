// Adapted from leanEthereum/leanVM at 5bd58de3, with changes through dd51f0f5.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! Batched `Keccak-f[1600]` reduction over GF(2^128).
//!
//! The committed boundary states must chain through all 24 rounds, and the supplied
//! 25 output lane values must equal their multilinear evaluations at the instance point.
//! This proves permutation calls, not SHAKE padding, absorption, chaining, or encoding.
//!
//! # Commitment obligations
//!
//! [`Claims`] contains the middle-state and input-state evaluations on the binary
//! table `Q(instance, slot, bit)`, plus an output-state opening on the caller's
//! output bit table. Coordinates are LSB-first; `slot = 32 * segment + lane`.
//! The middle word is converted with `varpi[k] = xi^(2^k)/(1+xi^(2^k))` and
//! `gamma = sum(z<64, xi^z)`. The 64 input slices are bound before sampling six fresh
//! coordinates and batching. Authenticate every returned point and value with your
//! commitment scheme before accepting. Depth 24 has no middle-state obligation.
//!
//! # Transcript and security
//!
//! Bind commitment(s) before sampling the instance point. If the instance point was
//! supplied externally, it must still be uniform and sampled after commitment;
//! bind it to the transcript before calling the prover or [`verify`].
//! Both functions observe a domain label, `log_instances`, depth, and all 25 output
//! lanes before their first challenge. [`verify`] rejects trailing messages itself.
//! The prover policy and verifier [`Challenger`] must agree on injective, domain-separated
//! observation encodings and sample uniformly given all prior observations.
//!
//! For the appendix's depth-12 profile, the interactive reduction error is
//! `(37n+902)/2^128`, where `n = log_instances`; slice batching adds `6/2^128`.
//! Connecting the supplied lane evaluations to the caller's output table at the
//! instance point adds at most `5/2^128` for lane batching. The fixed word-tail
//! conversion is an exact identity and adds no further error.
//! PCS errors and the Fiat–Shamir analysis are separate. Other depths use different
//! layer counts, so this particular bound is only for depth 12.
//! The reduction can target a 128-bit work factor under a specified Fiat–Shamir
//! grinding analysis. That analysis, commitment-error accounting, authentication
//! of every returned claim, and the complete aggregate composition require
//! separate admission. Caller grinding alone does not admit the aggregate; this
//! crate makes no such security claim.
//!
//! Default features provide the serial verifier. The optional `prover` feature enables
//! witness generation, Rayon and tracing. `test-utils` exposes only the
//! deterministic test challenger, which must not be used as a production transcript.
//! Tests enable `prover` through a dev-dependency to retain kernel and golden coverage.
#![deny(missing_docs)]
#![warn(
    clippy::match_same_arms,
    clippy::fn_params_excessive_bools,
    clippy::struct_excessive_bools,
    clippy::unnecessary_wraps
)]

// Scope forced inlining to arithmetic kernels and their index/storage helpers.
// Preserve measured scheduling and specialization; reassess attributes with benchmarks.
#[cfg(feature = "prover")]
mod backend;
#[cfg(feature = "prover")]
#[allow(clippy::inline_always)]
mod basis;
mod claims;
mod error;
#[allow(clippy::inline_always)]
mod keccak;
#[cfg(feature = "prover")]
#[allow(unsafe_code)] // Compile-time selected SIMD kernels.
#[allow(clippy::inline_always)]
mod kernels;
#[cfg(feature = "prover")]
#[allow(clippy::inline_always)]
mod open;
#[cfg(feature = "prover")]
#[allow(unsafe_code)] // Pointer wrapper requires bounded, disjoint writes.
mod parallel;
#[cfg(feature = "prover")]
#[allow(clippy::inline_always)]
mod power;
mod primitives;
#[cfg(feature = "prover")]
mod protocol;
#[cfg(feature = "prover")]
#[allow(unsafe_code)] // SIMD accumulation and disjoint table writes.
#[allow(clippy::inline_always)]
mod prover;
#[cfg(feature = "prover")]
#[allow(clippy::inline_always)]
mod rmfe;
#[cfg(feature = "prover")]
mod round_state;
mod schedule;
mod shape;
#[cfg(all(
    feature = "prover",
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "gfni"
))]
#[expect(
    unsafe_code,
    clippy::inline_always,
    reason = "GFNI arithmetic and fixed-width loads in the Skip kernel"
)]
mod skip_gfni;
mod transcript;
mod verify;
#[cfg(feature = "prover")]
#[allow(unsafe_code)] // SIMD transposes and pointer-backed witness storage.
#[allow(clippy::inline_always)]
mod witness;

#[cfg(feature = "prover")]
pub use backend::{
    prove_with_backend, rmfe_embedding, BackendError, LayerChallenge, ProverBackend, ProvingClaim,
    RoundEvaluations, TranscriptProof,
};
pub use claims::{Claims, Opening};
pub use error::{ProveError, ShapeError, VerifierError};
pub use jolt_field::F128;
#[cfg(feature = "prover")]
pub use prover::CpuBackend;
pub use schedule::{gkr_phases, gkr_phases_with_ticks, Phase};
#[cfg(feature = "prover")]
pub use schedule::{gkr_schedule, gkr_schedule_with_ticks, GkrSchedule, TranscriptPolicy};
pub use shape::Shape;
#[cfg(feature = "test-utils")]
pub use transcript::test_challenger::TestChallenger;
use transcript::PRODUCT_REDRAWS;
pub use transcript::{Challenger, GKR_DOMAIN};
/// Maximum number of draws for one filtered product point.
pub const MAX_PRODUCT_DRAWS: usize = 1 + PRODUCT_REDRAWS;
pub use verify::{verify, verify_head, verify_head_stream, VerificationClaim};
#[cfg(feature = "prover")]
pub use witness::{BoundaryView, Witness};

#[cfg(feature = "prover")]
use jolt_field::{Accumulator, F128Accumulator, Zero};
#[cfg(feature = "prover")]
use jolt_transcript::{FieldTranscript, ProverTranscript};
#[cfg(feature = "prover")]
use keccak::LANE_VARS;
#[cfg(feature = "prover")]
use primitives::multilinear::{dot, eq_table, try_eq_table};
#[cfg(feature = "prover")]
use protocol::{first_claim, Claim};
#[cfg(feature = "prover")]
use rayon::prelude::*;

/// A claim on the permutation's output, from outside the reduction: `lanes[l]` is lane `l` of
/// the output state, as words over the instances, evaluated at `instance` (an instance index's
/// low four variables first). Sample the point after committing, or bind an externally
/// supplied uniform point sampled after commitment before proving. Both prover and verifier
/// bind the output lanes before their first sample.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutputClaim {
    /// LSB-first instance point, sampled after committing the boundary states.
    pub instance: Vec<F128>,
    /// The 25 claimed output lane evaluations in polynomial word basis.
    pub lanes: [F128; keccak::LANES],
}

#[cfg(feature = "prover")]
impl OutputClaim {
    /// The true claim at `instance` on the batch of `inputs`, padded with all-zero inputs, by
    /// running the permutation: what a caller without a claim of its own (a test, a benchmark)
    /// binds and passes.
    ///
    /// # Errors
    /// Returns [`ProveError`] for a wrong dimension, too many inputs or an allocation failure.
    pub fn of_inputs(
        shape: Shape,
        inputs: &[[u64; keccak::LANES]],
        instance: Vec<F128>,
    ) -> Result<Self, ProveError> {
        if instance.len() != shape.n_log() {
            return Err(ProveError::InstanceLength);
        }
        let bits = u32::try_from(shape.n_log()).map_err(|_| ProveError::Memory)?;
        let n = 1_usize.checked_shl(bits).ok_or(ProveError::Memory)?;
        if inputs.len() > n {
            return Err(ProveError::InputLength);
        }
        let permute = |mut state: [u64; keccak::LANES]| {
            binary_jolt_keccak_f::permute_one(&mut state);
            state
        };
        let padding = permute([0; keccak::LANES]);
        let mut outputs = Vec::new();
        outputs
            .try_reserve_exact(n)
            .map_err(|_| ProveError::Memory)?;
        (0..n)
            .into_par_iter()
            .map(|i| inputs.get(i).map_or(padding, |&x| permute(x)))
            .collect_into_vec(&mut outputs);
        let eq = try_eq_table(&instance)?;
        assert_eq!(outputs.len(), eq.len());
        let lanes = std::array::from_fn(|l| {
            outputs
                .iter()
                .zip(&eq)
                .fold(F128Accumulator::default(), |mut acc, (o, &weight)| {
                    acc.fmadd(F128::from_raw(u128::from(o[l])), weight);
                    acc
                })
                .reduce()
        });
        Ok(Self { instance, lanes })
    }
}
/// The first claim, valued at the last segment's part only: the caller's lanes, at the claim's
/// segment and lane weights.
#[cfg(feature = "prover")]
fn first(shape: Shape, output: &OutputClaim, segment: &[F128], r_lane: &[F128]) -> Claim {
    assert_eq!(output.instance.len(), shape.n_log);
    let point = [&output.instance[4..], segment].concat();
    let mut claim = first_claim(shape, F128::zero(), &output.instance[..4], point, r_lane);
    let last = eq_table(segment)[shape.segments() - 1];
    claim.value = last * dot(&eq_table(r_lane)[..keccak::LANES], &output.lanes);
    claim
}

/// Reduce "the committed states follow Keccak-f, to an output satisfying `output`" to openings
/// of the commitment. Returns the proof messages, the matching bit-table claims, and the
/// transcript records containing any public grind nonces.
///
/// Bind commitments and the instance point before calling.
/// The crate binds the domain, shape and output lanes before sampling.
///
/// # Errors
/// Returns [`ProveError`] for a wrong instance dimension, insufficient witness
/// or table storage, or a product challenge whose three redraws also lie in a proper
/// subfield (a completeness failure of probability at most 2^-256 per layer).
#[cfg(feature = "prover")]
pub fn prove<T: FieldTranscript<F128> + ProverTranscript>(
    transcript: &mut T,
    witness: &Witness<impl BoundaryView>,
    output: &OutputClaim,
    policy: TranscriptPolicy,
) -> Result<TranscriptProof, ProveError> {
    let schedule = gkr_schedule(witness.shape, policy).map_err(ProveError::Schedule)?;
    schedule.prove(transcript, witness, output)
}

#[cfg(all(test, feature = "prover"))]
mod golden_tests;
#[cfg(all(test, feature = "prover"))]
mod tests;

#[cfg(test)]
mod field_vectors;
