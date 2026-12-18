//! The integer PIOP verifier: the zerocheck, the bit query, and their transcript
//! schedule.

use crate::{
    bitz::front::FrontError, error::BinaryJoltVerifierError, grinding::GrindBits,
    proof::stream::Stream,
};
use binary_jolt_integer::{ProofPrime, Residue};
use jolt_sumcheck::{round_pow_bits, SingleReduction};
use jolt_transcript::{FieldTranscript, Transcript};

use super::claims::recipe;
use super::layout::IntegerLayout;
use super::query::{batched_claim, block_weights};
use super::rounds::{reduce_stream, Rounds};
use super::weight::coefficient_at;
use super::wire::PiopProof;
use super::{LogicalBitQuery, PiopError};
use crate::transcript::{absorb, Integers128};

/// The degree of the zerocheck's normalized round cofactor: `A * B`.
pub const OUTER_DEGREE: usize = 2;
/// The degree of the bit query's round polynomials: `W * x`.
pub const INNER_DEGREE: usize = 2;

/// Proof-of-work bits that bring a draw with soundness loss `loss` to the
/// security target, priced from the actual q (rule P4).
pub fn draw_bits<'q, T: FieldTranscript<Residue<'q>>>(loss: usize) -> Result<u32, PiopError> {
    if loss == 0 {
        return Ok(0);
    }
    round_pow_bits::<Residue<'q>, T>(loss).map_err(|_| PiopError::Difficulty)
}

/// The zerocheck's challenges after `q`: `tau` over the record variables and
/// the guard coefficients `eta_1..eta_(E-1)`, with `eta_0 = 1` prepended.
pub struct OuterChallenges<'q> {
    pub tau: Vec<Residue<'q>>,
    pub eta: Vec<Residue<'q>>,
}

impl<'q> OuterChallenges<'q> {
    /// Splits the joint draw of `m + E - 1` challenges.
    pub fn new(fq: &ProofPrime<'q>, mut draw: Vec<Residue<'q>>, log_slots: usize) -> Self {
        let mut eta = vec![fq.one()];
        eta.extend(draw.split_off(log_slots.min(draw.len())));
        Self { tau: draw, eta }
    }

    /// Checks the normalized claim against the ordered A, B, C terminals.
    pub fn check_residual(
        &self,
        fq: &ProofPrime<'q>,
        equation_slots: usize,
        claims: &[Residue<'q>],
        output_claim: Residue<'q>,
    ) -> Result<(), PiopError> {
        let (triples, remainder) = claims.as_chunks::<3>();
        if triples.len() != equation_slots
            || self.eta.len() != equation_slots
            || !remainder.is_empty()
        {
            return Err(PiopError::ClaimCount);
        }
        let residual = triples.iter().zip(&self.eta).enumerate().fold(
            fq.zero(),
            |sum, (slot, (&[a, b, c], &eta))| {
                recipe::residual(
                    sum,
                    [a, b, c],
                    (slot != 0).then_some(eta),
                    |x, y| fq.mul(x, y),
                    |x, y| fq.sub(x, y),
                    |x, y| fq.add(x, y),
                )
            },
        );
        if output_claim != residual {
            return Err(PiopError::OuterCheck);
        }
        Ok(())
    }
}

/// Verifies an integer PIOP proof for `layout` and returns the logical-bit query
/// it reduces to.
///
/// The transcript must already bind q (step `spartan.integer-prime`), and the
/// caller must hold the modulus lease `fq` came from: the
/// sumcheck verifier uses the field operators, which read it.
///
/// Schedule: grind at loss [`IntegerLayout::outer_draw_loss`];
/// draw `tau || eta`; the normalized degree-2 zerocheck from claim 0 (see [`super::rounds`]); absorb the `3E`
/// claims; grind at loss 1; draw `3E` lambdas; the
/// degree-2 bit query from `v`; absorb `u`.
pub fn verify<'q, T: FieldTranscript<Residue<'q>>>(
    fq: &ProofPrime<'q>,
    layout: &IntegerLayout,
    proof: &PiopProof,
    transcript: &mut T,
) -> Result<LogicalBitQuery<'q>, PiopError> {
    if layout.zerocheck_rounds().is_none()
        && (!proof.outer.rounds.is_empty() || !proof.outer.pow_nonces.is_empty())
    {
        return Err(PiopError::OuterSumcheck);
    }
    run(fq, layout, Input::Component(proof), transcript).map_err(|error| {
        if let BinaryJoltVerifierError::Integer(FrontError::Piop(error)) = error {
            error
        } else {
            PiopError::Wire
        }
    })
}

pub(crate) fn verify_stream<'q, T: FieldTranscript<Residue<'q>>>(
    fq: &ProofPrime<'q>,
    layout: &IntegerLayout,
    stream: &mut Stream<'_>,
    transcript: &mut T,
) -> Result<LogicalBitQuery<'q>, BinaryJoltVerifierError> {
    run(fq, layout, Input::Body(stream), transcript)
}

impl From<PiopError> for BinaryJoltVerifierError {
    fn from(error: PiopError) -> Self {
        Self::Integer(FrontError::Piop(error))
    }
}

enum Input<'p, 'wire> {
    Component(&'p PiopProof),
    Body(&'p mut Stream<'wire>),
}

pub(super) fn difficulty(bits: u32) -> Result<Option<GrindBits>, PiopError> {
    if bits == 0 {
        Ok(None)
    } else {
        GrindBits::new(bits).map(Some).ok_or(PiopError::Difficulty)
    }
}

impl Input<'_, '_> {
    fn grind<'q, T: FieldTranscript<Residue<'q>>>(
        &mut self,
        transcript: &mut T,
        bits: u32,
        phase: PiopError,
        select: impl FnOnce(&PiopProof) -> Option<u64>,
    ) -> Result<(), BinaryJoltVerifierError> {
        let nonce = match self {
            Self::Component(proof) => select(proof),
            Self::Body(stream) => stream.nonce(difficulty(bits)?)?.map(u64::from),
        };
        transcript
            .check_public_grind(bits, nonce)
            .map_err(|_| phase)?;
        Ok(())
    }

    fn terminal<'q, T: Transcript>(
        &mut self,
        fq: &ProofPrime<'q>,
        transcript: &mut T,
        count: usize,
        select: impl FnOnce(&PiopProof) -> &[u128],
    ) -> Result<Vec<Residue<'q>>, BinaryJoltVerifierError> {
        let (words, values);
        let canonical = match self {
            Self::Component(proof) => {
                let sent = select(proof);
                if sent.len() != count {
                    return Err(PiopError::ClaimCount.into());
                }
                values = sent
                    .iter()
                    .map(|&word| fq.from_canonical(word).map_err(|_| PiopError::Encoding))
                    .collect::<Result<Vec<_>, _>>()?;
                sent
            }
            Self::Body(stream) => {
                values = stream.residues(fq, count)?;
                words = values
                    .iter()
                    .map(|&value| fq.to_canonical(value))
                    .collect::<Vec<_>>();
                &words
            }
        };
        let payload = Integers128::new(canonical, count).map_err(|_| PiopError::ClaimCount)?;
        absorb(transcript, &payload);
        Ok(values)
    }
}

fn run<'q, T: FieldTranscript<Residue<'q>>>(
    fq: &ProofPrime<'q>,
    layout: &IntegerLayout,
    mut input: Input<'_, '_>,
    transcript: &mut T,
) -> Result<LogicalBitQuery<'q>, BinaryJoltVerifierError> {
    let log_slots = layout.log_slots();
    let outer_rounds = layout.zerocheck_rounds();
    let claim_count = 3 * layout.equation_slots();

    input.grind(
        transcript,
        draw_bits::<T>(layout.outer_draw_loss())?,
        PiopError::OuterGrind,
        |p| p.outer_nonce,
    )?;
    let draw = transcript
        .challenge_vector(log_slots + layout.equation_slots() - 1)
        .map_err(|_| PiopError::Transcript)?;
    let challenges = OuterChallenges::new(fq, draw, log_slots);
    let outer = match outer_rounds {
        Some(_) => reduce_stream(
            fq,
            match &mut input {
                Input::Component(proof) => Rounds::Component(&proof.outer),
                Input::Body(stream) => Rounds::Body(stream),
            },
            transcript,
            fq.zero(),
            log_slots,
            Some(&challenges.tau),
        )?,
        None => SingleReduction {
            challenges: Vec::new(),
            output_claim: fq.zero(),
        },
    };
    let rho = outer.challenges;
    let claims = input.terminal(fq, transcript, claim_count, |p| &p.claims)?;
    challenges.check_residual(fq, layout.equation_slots(), &claims, outer.output_claim)?;

    input.grind(transcript, draw_bits::<T>(1)?, PiopError::InnerGrind, |p| {
        p.inner_nonce
    })?;
    let lambdas = transcript
        .challenge_vector(claim_count)
        .map_err(|_| PiopError::Transcript)?;
    let weights = block_weights(fq, layout, &rho);
    let claim = batched_claim(fq, layout, &weights, &lambdas, &claims);
    let inner = reduce_stream(
        fq,
        match &mut input {
            Input::Component(proof) => Rounds::Component(&proof.inner),
            Input::Body(stream) => Rounds::Body(stream),
        },
        transcript,
        claim,
        layout.log_bits(),
        None,
    )?;
    let point = inner.challenges;
    let value = input
        .terminal(fq, transcript, 1, |p| std::slice::from_ref(&p.value))?
        .pop()
        .ok_or(PiopError::ClaimCount)?;
    let weight = coefficient_at(fq, layout, &weights, &rho, &lambdas, &point);
    if inner.output_claim != fq.mul(weight, value) {
        return Err(PiopError::InnerCheck.into());
    }
    Ok(LogicalBitQuery { point, value })
}
