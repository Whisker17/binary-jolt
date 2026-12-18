use super::{memory::Memory, CycleSession, RouterSession};
use crate::commitment::BitsCommitmentScheme;
use crate::error::{BinaryJoltVerifierError, ProofDecodeError};
use crate::stages::{
    link::keccak::framework::KeccakChain,
    reduce::{
        cycles::{
            family::{FamilyClaims, TensorClaim},
            verify::{self as reduce_cycles, FamilyClosure},
        },
        ports::{PortClaims, PortEndpoint},
    },
};
use crate::statement::CheckedInputs;
use crate::transcript::SessionTranscript;
use jolt_field::F128;
use jolt_verifier::VerifierError;

pub(super) fn verify_stream<S: BitsCommitmentScheme, T: SessionTranscript>(
    checked: &CheckedInputs<'_, S>,
    router: &mut RouterSession<'_, '_, T, S::VerifierState>,
    cycles: CycleSession,
    memory: &mut Memory,
    integer_claims: Option<Vec<TensorClaim>>,
) -> Result<(reduce_cycles::Output, Option<FamilyClosure>, Vec<F128>), BinaryJoltVerifierError> {
    let binary = memory.binary.take();
    let mut ports = memory.ports.take();
    let mut ports_ran = false;
    let reduction = reduce_cycles::verify_stream(
        checked,
        &mut router.channel,
        &mut router.phases,
        &router.slots,
        &cycles.output,
        &memory.read,
        &memory.value,
        &memory.bytecode,
        cycles.columns,
        |_| {
            ports_ran = ports.is_some();
            family_claims(
                checked,
                integer_claims,
                router.arithmetic_claims.take(),
                binary,
                router.keccak.take(),
                router.bigint_claims.take(),
                ports.take().map(|p| (p, router.straddles.claims())),
            )
        },
    )
    .map_err(|error| in_batch(error, "reduce.cycles"))?;
    if checked.ports_present() != ports_ran {
        return Err(BinaryJoltVerifierError::ProofShape(
            ProofDecodeError::ProofShape,
        ));
    }
    Ok(reduction)
}

pub(super) fn in_batch(
    error: BinaryJoltVerifierError,
    batch: &'static str,
) -> BinaryJoltVerifierError {
    if matches!(error, BinaryJoltVerifierError::Wire { .. }) {
        error
    } else {
        error.in_batch(batch)
    }
}

fn family_claims<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    integer_claims: Option<Vec<TensorClaim>>,
    arithmetic_claims: Option<Vec<TensorClaim>>,
    binary_claims: Option<Vec<TensorClaim>>,
    keccak_chain: Option<KeccakChain<'_>>,
    bigint: Option<Vec<TensorClaim>>,
    port_endpoints: Option<(Vec<PortEndpoint>, Vec<TensorClaim>)>,
) -> Result<Option<FamilyClaims>, BinaryJoltVerifierError> {
    let mut claims = None::<FamilyClaims>;
    if let Some(integer_claims) = integer_claims.filter(|claims| !claims.is_empty()) {
        claims.get_or_insert_default().extend_integer(
            checked
                .families()
                .integer_placement()
                .ok_or(ProofDecodeError::ProofShape)?,
            integer_claims,
        )?;
    }
    if let Some(extra) = arithmetic_claims.filter(|claims| !claims.is_empty()) {
        claims
            .get_or_insert_default()
            .extend_integer_advice(extra)?;
    }
    if let Some(extra) = binary_claims {
        claims
            .get_or_insert_default()
            .extend_binary(checked.families(), extra)?;
    }
    let keccak = keccak_chain.map(KeccakChain::finish).transpose()?;
    let ports = port_endpoints
        .map(|(endpoints, delta)| {
            PortClaims::new_fused(checked.port_families().families(), endpoints)
                .map(|p| (p, delta))
                .map_err(VerifierError::from)
        })
        .transpose()?;
    let (keccak, bigint) = match ports {
        Some((mut ports, delta)) => {
            claims
                .get_or_insert_default()
                .extend_straddles(ports.take_straddles(delta));
            ports.join(keccak, bigint)?
        }
        None => (keccak, bigint),
    };
    if let Some(extra) = keccak {
        claims.get_or_insert_default().extend_keccak(extra)?;
    }
    if let Some(bigint) = bigint {
        claims.get_or_insert_default().extend_bigint(bigint)?;
    }
    Ok(claims)
}
