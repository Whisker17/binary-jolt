//! Native router folds and the optional word-bit prefix share one reduction.

use super::{
    draw_mix, error, expand, from_upstream, Inputs, Mix, Output, PendingCycleClaim, PrefixExit,
    RouterFoldValues, SourceGather, SpartanOuterBatchOutput, GATHER_DEGREES, STAGE, WORD_BITS,
};
use crate::{
    bitz::bridge::ports::prefix::{ExitShape, PortExit},
    commitment::BitsCommitmentScheme,
    error::{BinaryJoltVerifierError, ProofDecodeError},
    proof::stream::{Channel, Source},
    stages::{append_output_values, memory::read::ports::RamMemoryRead},
    statement::CheckedInputs,
};
use jolt_field::F128;
use jolt_transcript::FieldTranscript;
use jolt_verifier::{stages::relations::ConcreteSumcheck, VerifierError};

/// A single exit shared by M, Bigint and Keccak. Cycle gathers use the residual.
pub struct Prefix {
    pub exit: F128,
    pub port_exit: PortExit,
    pub pending: PendingCycleClaim,
}

/// Gathers are ordered M, Bigint, Keccak. The admitted port plan gives the
/// number of increments, which can differ from the number of gathers.
pub fn verify_stream<'a, B: BitsCommitmentScheme, S: Source<'a>, T: FieldTranscript<F128>>(
    checked: &CheckedInputs<'_, B>,
    channel: &mut Channel<'a, S, T>,
    spartan_outer: &SpartanOuterBatchOutput,
    gathers: &[SourceGather],
    providers: usize,
) -> Result<(Output, Option<Prefix>), BinaryJoltVerifierError> {
    let inputs =
        from_upstream(checked, spartan_outer).map_err(|source| error(source.to_string()))?;
    verify_inputs(
        inputs,
        channel,
        gathers,
        ExitShape {
            memory: providers != 0
                || checked
                    .families()
                    .straddle_records()
                    .iter()
                    .any(Option::is_some),
            increments: providers,
        },
    )
}

fn verify_inputs<'a, S: Source<'a>, T: FieldTranscript<F128>>(
    Inputs {
        batch,
        claims: inputs,
        points: input_points,
    }: Inputs,
    channel: &mut Channel<'a, S, T>,
    gathers: &[SourceGather],
    providers: ExitShape,
) -> Result<(Output, Option<Prefix>), BinaryJoltVerifierError> {
    if gathers.is_empty() && providers.memory {
        return Err(ProofDecodeError::ProofShape.into());
    }
    let challenges = batch.draw_challenges(&mut channel.transcript)?;
    let native = batch.geometry()?;
    let member = &batch.router_short;
    let input = member.input_claim(&inputs.router_short, &challenges.router_short)?;
    record!(scalar("lane_a", challenges.router_short.lane_a));
    record!(scalar("lane_b", challenges.router_short.lane_b));
    record!(scalar("claim.input", input));
    let Mix {
        coefficient,
        alphas,
        claimed,
    } = draw_mix(&mut channel.transcript, input, gathers)?;
    record!(message("round"));
    let (point, value, prefix) = if gathers.is_empty() {
        let native = channel.reduce_rounds(STAGE, native.degree_schedule(), claimed)?;
        (native.point.as_slice().to_vec(), native.value, None)
    } else {
        let degrees = vec![GATHER_DEGREES.as_slice(); gathers.len()];
        let schedule = PrefixExit::new(native.max_num_vars, native.max_degree, &degrees)?;
        let reduced = channel.reduce_prefix(STAGE, &schedule, claimed, providers)?;
        let r_bit = reduced
            .point
            .get(..WORD_BITS)
            .ok_or(ProofDecodeError::ProofShape)?;
        let prefix = Prefix {
            exit: reduced.exit,
            port_exit: reduced.port_exit,
            pending: PendingCycleClaim {
                r_bit: r_bit.to_vec(),
                alphas,
                residual: reduced.residual,
            },
        };
        (reduced.point, reduced.value, Some(prefix))
    };
    record!(reduction(value, &point));
    let points = batch.derive_opening_points(&point, &input_points)?;
    let [variant, shift, memory, compare, branch] = channel.stream.values()?;
    let claims = expand(&RouterFoldValues {
        variant,
        shift,
        memory,
        compare,
        branch,
    });
    batch.validate_output_claims(&claims)?;
    batch.validate_aliases(&claims)?;
    record!(openings(&claims, &points));
    let term = member.expected_output(
        &input_points.router_short,
        &claims.router_short,
        &points.router_short,
        &challenges.router_short,
    )?;
    record!(scalar("claim.output", term));
    record!(scalar("claim.expected", coefficient * term));
    if coefficient * term != value {
        if prefix.is_none() {
            return Err(VerifierError::StageClaimOutputMismatch { stage: 3 }.into());
        }
        return Err(error("the reduced claim disagrees with the native outputs".to_owned()).into());
    }
    append_output_values(&mut channel.transcript, &batch.opening_values(&claims));
    let mut output = Output::new(claims, points).map_err(|source| error(source.to_string()))?;
    if let Some(prefix) = &prefix {
        if output.x.get(..WORD_BITS) != Some(prefix.pending.r_bit.as_slice()) {
            return Err(
                error("the prefix endpoint is not the native word-bit point".to_owned()).into(),
            );
        }
        output.memory = prefix.port_exit.memory.map(|target| RamMemoryRead {
            target,
            ..RamMemoryRead::default()
        });
    }
    Ok((output, prefix))
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "fixed lane shape and honest zero rounds"
)]
mod tests {
    use super::*;
    use crate::{
        bitz::bridge::{claims::SourceId, weights::Omega},
        proof::stream::Stream,
        public::routes::{RouteTensors, SHORT_VARIABLES},
        stages::router::slots::{RouterSlotsBatchInputClaims, RouterSlotsBatchSumchecks},
        transcript::recorded_fixture,
    };
    use binary_jolt_arith::{Configuration, Layout, LANE_ROW_VARIABLES};
    use binary_jolt_transcript::sumcheck::append_scheduled_round;
    use jolt_sumcheck::grind_round;
    use jolt_transcript::Transcript;
    use std::sync::Arc;

    // keep: (d) the shared exit interrupts the rounds once, only with active gathers
    #[test]
    fn router_slots_stream_binds_gathers_and_port_exit_once() {
        let zero = F128::default();
        let layout = Layout::new_with_configuration(4, 5, 1 << 31, Configuration::RV64I).unwrap();
        let routes = Arc::new(RouteTensors::lane(&layout, false).unwrap());
        for (count, providers) in [(0, 0), (1, 0), (2, 2)] {
            let batch = RouterSlotsBatchSumchecks::new(
                vec![zero; LANE_ROW_VARIABLES],
                vec![zero],
                Arc::clone(&routes),
                &layout,
            )
            .unwrap();
            let points = batch.input_points();
            let mut prover = recorded_fixture(b"slots-stream");
            let challenges = batch.draw_challenges(&mut prover).unwrap();
            let mut claims = RouterSlotsBatchInputClaims {
                router_short: Default::default(),
            };
            claims.router_short.cz = batch
                .router_short
                .input_claim(&claims.router_short, &challenges.router_short)
                .unwrap();
            let _coefficient = prover.challenge().unwrap();
            let gathers = [SourceId::RamPre, SourceId::RamPost]
                .into_iter()
                .take(count)
                .map(|source| SourceGather {
                    source,
                    omega: Omega::default(),
                    value: zero,
                })
                .collect::<Vec<_>>();
            let alphas = if count == 0 {
                Vec::new()
            } else {
                vec![prover.challenge().unwrap(); count]
            };
            let mut bytes = Vec::new();
            let mut point = Vec::new();
            let memory = F128::from_raw(13);
            let deltas = [F128::from_raw(23), F128::from_raw(47)];
            for round in 0..SHORT_VARIABLES {
                if round == WORD_BITS && count != 0 {
                    for field in [zero, memory, deltas[0], deltas[1]]
                        .into_iter()
                        .take(if providers == 0 { 1 } else { 4 })
                    {
                        bytes.extend(field.to_raw().to_le_bytes());
                        prover.append(&field);
                    }
                }
                bytes.extend([0; 32]);
                append_scheduled_round(&mut prover, &[zero; 2]);
                let mut nonces = Vec::new();
                grind_round::<F128, _>(2, round, &mut nonces, &mut prover).unwrap();
                for nonce in nonces {
                    bytes.extend(nonce.to_le_bytes());
                }
                point.push(prover.challenge().unwrap());
            }
            for _ in 0..5 {
                bytes.extend([0; 16]);
                prover.append(&zero);
            }
            let mut channel = Channel {
                stream: Stream::new(&bytes, 72),
                transcript: recorded_fixture(b"slots-stream"),
            };
            let (output, prefix) = verify_inputs(
                Inputs {
                    batch,
                    claims,
                    points,
                },
                &mut channel,
                &gathers,
                providers.into(),
            )
            .unwrap();
            channel.stream.finish().unwrap();
            assert_eq!(channel.transcript.events(), prover.events());
            assert_eq!(output.x, point);
            assert_eq!(
                output.memory.map(|m| m.target),
                (providers != 0).then_some(memory)
            );
            assert_eq!(prefix.is_some(), count != 0);
            if let Some(prefix) = prefix {
                assert_eq!(prefix.exit, zero);
                assert_eq!(prefix.pending.alphas, alphas);
                assert_eq!(prefix.pending.residual, zero);
                assert_eq!(prefix.pending.r_bit, point.split_at(WORD_BITS).0);
                assert_eq!(prefix.port_exit.deltas, deltas.split_at(providers).0);
            }
        }
    }
}
