//! The port-mode Keccak early link on the prover: the
//! address share, the five early members for a host batch, and the shard
//! protocol on the record views.

mod kernel;
mod shards;

pub use kernel::link_member_columns;
pub use shards::{
    prove_device_shards, prove_link_shards, prove_link_shards_stream, PortPartition, ShardDraws,
};
pub(crate) use shards::{prove_link_shards_with, CpuClaim, CpuShards, DeviceShards, ShardBackend};

use crate::error::BinaryJoltProverError;
use crate::stages::hosted::{HostedOutcome, HostedProver};
use binary_jolt_arith::{BitLinearMap, WORD_BYTES};
use binary_jolt_transcript::schedule::Output;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::grinding::{VectorChallenges, VectorProver};
use binary_jolt_verifier::points::equality_table;
use binary_jolt_verifier::stages::hosted::HostedEndpoint;
use binary_jolt_verifier::stages::link::keccak_port::link::{
    EarlyLink, KeccakPortLinkDraw, LinkGeometry, STAGE,
};
use binary_jolt_verifier::stages::link::keccak_port::{KeccakPortRecord, KeccakPortShape};
use binary_jolt_verifier::stages::reduce::cycles::family::TensorClaim;
use binary_jolt_verifier::stages::reduce::ports::{LinkSelector, PortFamily, PortLink};
use jolt_field::{Accumulator, F128Accumulator, Zero, F128};
use jolt_transcript::{FieldTranscript, ProverTranscript};
use jolt_verifier::VerifierError;
use kernel::{LinkTables, ResidentLink};
use rayon::prelude::*;

fn failure(reason: impl ToString) -> BinaryJoltProverError {
    BinaryJoltVerifierError::from(VerifierError::StageClaimSumcheckFailed {
        stage: STAGE.to_owned(),
        reason: reason.to_string(),
    })
    .into()
}

fn verifier(error: VerifierError) -> BinaryJoltProverError {
    BinaryJoltVerifierError::from(error).into()
}

/// `z_{addr,P} = Σ_g eq(r_call, g) Σ_t c_t · sel_t(g) · X_{π_t}(g, r_bit)`
/// over `link`'s terms, each byte address `L + 8·A_π(g)` lifted at `r_bit`.
pub fn address_share(
    family: &PortFamily,
    records: &[KeccakPortRecord],
    link: &PortLink,
    r_bit: &[F128],
) -> Result<F128, BinaryJoltProverError> {
    if r_bit.len() != 6 {
        return Err(failure("r_bit must have 6 coordinates"));
    }
    let weights = equality_table(&link.record)?;
    if records.len() > weights.len() {
        return Err(failure("more records than the record cube"));
    }
    let bit_weights: [F128; 64] = equality_table(r_bit)?
        .try_into()
        .map_err(|_| failure("r_bit must have 6 coordinates"))?;
    let lift = BitLinearMap::new(&bit_weights);
    let lowest = family.ram.lowest_address();
    let mut terms = Vec::with_capacity(link.terms.len());
    for term in &link.terms {
        let LinkSelector::Flag(f) = term.selector else {
            return Err(failure("a Keccak record selects by flag"));
        };
        terms.push((f, term.port, term.coefficient));
    }
    let acc = records
        .par_iter()
        .zip(&weights[..records.len()])
        .with_min_len(256)
        .try_fold(F128Accumulator::default, |mut acc, (record, &weight)| {
            if !record.flags[0] && !record.flags[1] {
                return Ok::<_, BinaryJoltProverError>(acc);
            }
            let mut share = F128::zero();
            for &(f, port, coefficient) in &terms {
                if !record.flags.get(f).copied().unwrap_or(false) {
                    continue;
                }
                let base = record.bases.get(port).copied().unwrap_or(0) as u64;
                let address = (base.checked_mul(WORD_BYTES))
                    .and_then(|offset| lowest.checked_add(offset))
                    .ok_or_else(|| failure("a byte address past the word"))?;
                share += coefficient * lift.evaluate(address);
            }
            if !share.is_zero() {
                acc.fmadd(weight, share);
            }
            Ok(acc)
        })
        .try_reduce(F128Accumulator::default, |mut left, right| {
            left.merge(right);
            Ok(left)
        })?;
    Ok(acc.reduce())
}

/// The five early members' provers in host order, after
/// [`KeccakPortShape::open_link`] binds `address`. A host appends them to its
/// batch. GroupFlags sends every early output.
pub fn link_provers<T>(
    shape: &KeccakPortShape,
    records: &[KeccakPortRecord],
    link: &EarlyLink<'_>,
    address: F128,
    (transcript, vectors): (&mut T, &mut impl VectorChallenges<T>),
) -> Result<(KeccakPortLinkDraw, Vec<Box<dyn HostedProver>>), BinaryJoltProverError>
where
    T: FieldTranscript<F128>,
{
    let draw = shape.open_link(address, transcript, vectors)?;
    let provers = drawn_provers(shape, records, link, &draw)?;
    Ok((draw, provers))
}

pub(super) fn open_link_stream<T: FieldTranscript<F128> + ProverTranscript>(
    shape: &KeccakPortShape,
    address: F128,
    transcript: &mut T,
    vectors: &mut VectorProver,
    wire: &mut Output,
) -> Result<KeccakPortLinkDraw, BinaryJoltVerifierError> {
    let draw = shape.open_link(
        address,
        transcript,
        &mut vectors.writing(|word| wire.append("keccak.records", "nonce", &word.to_le_bytes())),
    )?;
    wire.append("keccak.records", "address", &address.to_raw().to_le_bytes());
    Ok(draw)
}

pub(super) fn drawn_provers(
    shape: &KeccakPortShape,
    records: &[KeccakPortRecord],
    link: &EarlyLink<'_>,
    draw: &KeccakPortLinkDraw,
) -> Result<Vec<Box<dyn HostedProver>>, BinaryJoltProverError> {
    let members = shape
        .link_members(draw, link.draw, link.r_3)
        .map_err(verifier)?;
    let reads = shape.link_reads(draw, link.r_3).map_err(verifier)?;
    let tables = LinkTables::new(shape, records, reads, &link.draw.r_link)?;
    let provers = members
        .iter()
        .map(|member| Ok(Box::new(tables.prover(member)?) as Box<dyn HostedProver>))
        .collect::<Result<_, BinaryJoltProverError>>()?;
    tables.release()?;
    Ok(provers)
}

pub(super) fn resident_link_provers(
    shape: &KeccakPortShape,
    link: &EarlyLink<'_>,
    address: F128,
    draw: &KeccakPortLinkDraw,
) -> Result<Vec<Box<dyn HostedProver>>, BinaryJoltProverError> {
    let weights = link
        .weights
        .try_into()
        .map_err(|_| failure("Keccak flag weights"))?;
    let terms = draw.input_terms(weights, link.count, link.z_link, address);
    let members = shape
        .link_members(draw, link.draw, link.r_3)
        .map_err(verifier)?;
    let provers = members
        .into_iter()
        .zip(terms)
        .map(|(member, terms)| {
            Box::new(ResidentLink {
                degrees: member.check().degrees(),
                input: terms.into_iter().flatten().map(|(c, v)| c * v).sum(),
            }) as Box<dyn HostedProver>
        })
        .collect();
    Ok(provers)
}

/// The early outputs and endpoint from the five members' host `outcomes`, in
/// member order.
pub fn finish_link(
    shape: &KeccakPortShape,
    geometry: &LinkGeometry,
    r_3: &[F128],
    draw: &KeccakPortLinkDraw,
    outcomes: &[HostedOutcome],
) -> Result<(Vec<F128>, Vec<TensorClaim>), BinaryJoltProverError> {
    let outputs = (outcomes.last())
        .map(|outcome| outcome.output_claims.clone())
        .ok_or_else(|| failure("Keccak early GroupFlags outcome missing"))?;
    let endpoints: Vec<_> = (outcomes.iter())
        .map(|outcome| HostedEndpoint {
            point: outcome.point.clone(),
            coefficient: outcome.coefficient,
            scale: outcome.scale,
            residual: None,
        })
        .collect();
    let endpoint = shape
        .finish_link(geometry, r_3, draw, &endpoints, &outputs)
        .map_err(verifier)?;
    Ok((outputs, endpoint))
}
