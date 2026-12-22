//! Each batch checks its terminal before binding its output cells.
use super::{
    advice, continuation, memory_bytecode, memory_image, memory_read, memory_value, AdvisedRam,
    BytecodeHosts, LateInputs, Memory, TensorClaim, VerifiedRead,
};
use crate::{
    advice::AdvisedExecutionBinding,
    commitment::BitsCommitmentScheme,
    error::{BinaryJoltVerifierError, ProofDecodeError},
    stages::{
        hosted::{HostInput, HostedMember},
        reduce::ports::prepare_ports_stream,
    },
    statement::CheckedInputs,
    transcript::SessionTranscript,
    verifier::{reduce::in_batch, CycleSession, RouterSession},
};

type Read<T> = Result<T, BinaryJoltVerifierError>;

pub(in crate::verifier) fn verify<S: BitsCommitmentScheme, T: SessionTranscript>(
    checked: &CheckedInputs<'_, S>,
    binding: Option<AdvisedExecutionBinding<'_>>,
    router: &mut RouterSession<'_, '_, T, S::VerifierState>,
    cycles: &CycleSession,
) -> Read<(Memory, Option<Vec<TensorClaim>>)> {
    let channel = &mut router.channel;
    let r_bit = router
        .slots
        .x
        .get(..6)
        .ok_or(ProofDecodeError::ProofShape)?;
    let r_3 = cycles.output.r_3();
    let VerifiedRead {
        output: read,
        input_evaluation,
    } = memory_read::verify::verify_stream(
        checked,
        channel,
        &mut router.phases,
        &router.slots,
        &cycles.output,
    )
    .map_err(|error| in_batch(error, "memory.read"))?;
    let image = (checked.static_geometry().is_some() && !checked.role().has_input())
        .then(|| memory_image::verify::verify_stream(checked, channel, &router.slots, &read))
        .transpose()
        .map_err(|error| in_batch(error, "memory.image"))?;
    let address = read.a_ram().map_err(|_| ProofDecodeError::ProofShape)?;
    record!(read_points(&read, address));
    let advice_eval = binding
        .filter(|_| router.genesis.is_some())
        .map(|advice| {
            advice::reduction::verify_stream(&advice.identity.region(), address, r_bit, channel)
        })
        .transpose()?;
    let requests =
        continuation::requests_with(checked, address, r_bit, &mut channel.transcript, |_| {
            channel
                .stream
                .vector(256)?
                .into_boxed_slice()
                .try_into()
                .map_err(|_| ProofDecodeError::ProofShape.into())
        })?;
    record!(stage("memory.value"));
    let value = memory_value::verify::verify_stream(
        checked,
        channel,
        &router.slots,
        &read,
        image.as_ref(),
        &requests.evaluations,
        AdvisedRam {
            genesis: advice_eval.as_ref().map(|(eval, _)| *eval),
        },
        |address, bit| {
            input_evaluation
                .as_ref()
                .and_then(|eval| eval.at(address, bit))
        },
    )
    .map_err(|error| in_batch(error, "memory.value"))?;

    record!(stage("memory.bytecode"));
    let bytecode_error = |error| in_batch(error, "memory.bytecode");
    let prepared = memory_bytecode::verify::from_upstream(
        checked,
        &router.slots,
        &cycles.output,
        &read,
        &value,
        cycles.bigint_values.as_ref().map(|b| b.lane_claims()),
    )
    .map_err(bytecode_error)?;
    let challenges =
        memory_bytecode::verify::draw_host_challenges(checked, &prepared, &mut channel.transcript)
            .map_err(bytecode_error)?;
    let families = checked.families();
    let early_links =
        checked.keccak_port_link((&cycles.output.ports, &cycles.values.ports), (r_bit, r_3))?;
    let early = router
        .keccak
        .as_mut()
        .map(|chain| {
            chain.draw_records(
                &early_links,
                &mut channel.transcript,
                &mut router.phases,
                &mut channel.stream,
            )
        })
        .transpose()
        .map_err(bytecode_error)?;
    let addresses = early
        .as_ref()
        .map_or_else(Vec::new, |e| e.addresses.clone());
    if router.products.len() != cycles.products.len() {
        return Err(ProofDecodeError::ProofShape.into());
    }
    let mut products = Vec::with_capacity(router.products.len());
    for (reg, (weights, count)) in router.products.iter().zip(&cycles.products) {
        products.push(router.phases.with(
            &mut channel.stream,
            &mut channel.transcript,
            |t, v| {
                reg.prepare(
                    families,
                    checked.records()?,
                    (
                        weights,
                        *count,
                        value.claims.registers_val_evaluation.inc_hi,
                    ),
                    (r_bit, r_3, value.r_5()),
                    (t, v),
                )
            },
        )?);
    }
    let late = LateInputs {
        draws: &cycles.output.ports,
        values: &cycles.values.ports,
        r_3,
        keccak_addresses: &addresses,
    };
    let deltas = router
        .prefix
        .as_ref()
        .map_or(&[][..], |p| p.port_exit.deltas.as_slice());
    let prefix = cycles.port_prefix(
        router.bigint.as_ref(),
        router.hash.as_ref(),
        &router.straddles,
        deltas,
        families,
    )?;
    #[cfg(feature = "test-utils")]
    let mut endpoint_start = None;
    let ((bytecode, keccak_endpoints, keccak_values, integer, binary, bigint_claims), ports) =
        prepare_ports_stream(
            checked,
            (&read, &value),
            prefix.as_ref(),
            (r_bit, late, Some(&cycles.output)),
            channel,
            &mut router.phases,
            |channel, ports| {
                let mut hosts = Vec::new();
                if let Some(early) = &early {
                    hosts.extend(early.inputs());
                }
                hosts.extend(
                    cycles
                        .integer
                        .iter()
                        .map(|m| HostInput::derived(m.degrees(), m.input_claim())),
                );
                hosts.extend(
                    products
                        .iter()
                        .map(|g| HostInput::derived(g.record.degrees(), g.record.input_claim())),
                );
                hosts.extend(
                    cycles
                        .bigint
                        .iter()
                        .map(|m| HostInput::derived(m.degrees(), m.input_claim())),
                );
                hosts.extend(ports.iter().copied());
                let reduced = prepared.reduce_stream(checked, &challenges, &hosts, channel)?;
                let stream = &mut channel.stream;
                #[cfg(feature = "test-utils")]
                {
                    endpoint_start = Some(stream.position());
                }
                let (keccak, keccak_values) = router
                    .keccak
                    .as_ref()
                    .zip(early)
                    .map(|(chain, early)| chain.read_records(early, stream))
                    .transpose()?
                    .unwrap_or_default();
                let integer = cycles
                    .integer
                    .iter()
                    .map(|m| -> Read<_> {
                        Ok(m.member(stream.vector(m.certificate().read_count())?)?)
                    })
                    .collect::<Read<Vec<_>>>()?;
                let binary = products
                    .iter()
                    .map(|g| -> Read<_> {
                        Ok(g.record.member(stream.vector(g.record.read_count())?)?)
                    })
                    .collect::<Read<Vec<_>>>()?;
                let bigint = cycles
                    .bigint
                    .iter()
                    .map(|m| -> Read<_> { Ok(m.member(stream.vector(m.read_count())?)?) })
                    .collect::<Read<Vec<_>>>()?;
                Ok((reduced, keccak, keccak_values, integer, binary, bigint))
            },
            |t, (reduced, keccak, keccak_values, integer, binary, bigint), ports| {
                let hosts = BytecodeHosts {
                    keccak,
                    integer: match integer.as_slice() {
                        [] => None,
                        [record] => Some(record),
                        _ => return Err(ProofDecodeError::ProofShape.into()),
                    },
                    binary,
                    bigint,
                    ports,
                };
                let (output, endpoints) =
                    prepared.finish_stream(checked, &challenges, reduced, &hosts.members(), t)?;
                let ends = hosts.split(&endpoints)?;
                let mut bigint_claims = Vec::new();
                for ((record, member), endpoint) in
                    cycles.bigint.iter().zip(&hosts.bigint).zip(ends.bigint)
                {
                    bigint_claims
                        .extend(record.verifier_claims(&endpoint.point, member.output_claims())?);
                }
                let binary = if families.binary().is_empty() {
                    None
                } else {
                    let mut claims = Vec::new();
                    for ((product, member), end) in
                        products.iter().zip(&hosts.binary).zip(ends.binary)
                    {
                        claims.extend(product.finish(&end.point, member.output_claims())?);
                    }
                    Some(claims)
                };
                let mut integer_claims = Vec::new();
                for ((record, member), endpoint) in
                    cycles.integer.iter().zip(hosts.integer).zip(ends.integer)
                {
                    integer_claims
                        .extend(record.verifier_claims(&endpoint.point, member.output_claims())?);
                }
                Ok((
                    output,
                    ends.keccak.to_vec(),
                    keccak_values,
                    integer_claims,
                    binary,
                    bigint_claims,
                ))
            },
        )
        .map_err(bytecode_error)?;
    #[cfg(feature = "test-utils")]
    crate::test_utils::grind_audit::record_memory(endpoint_start, channel.stream.position());
    if !cycles.bigint.is_empty() {
        router
            .bigint_claims
            .get_or_insert_default()
            .extend(bigint_claims);
    }
    if let Some(chain) = &mut router.keccak {
        chain.finish_records(
            r_3,
            &keccak_endpoints,
            keccak_values.iter().map(Vec::as_slice),
        )?;
    }
    Ok((
        Memory {
            read,
            image,
            value,
            bytecode,
            requests,
            binary,
            ports,
            advice_eval,
        },
        router.coverage.as_ref().map(|_| integer),
    ))
}
