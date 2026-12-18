//! The outer batch draws its coefficients before reading any member endpoints.

use crate::{
    bitz::{
        auxiliary::{reduce::AuxDraw, AuxPending},
        front::{FrontError, IntegerFront},
        prepared::ArithmeticShape,
        sparse::SparsePrologue,
    },
    error::{BinaryJoltVerifierError, ProofDecodeError},
    grinding::{GrindBits, StreamPhases},
    proof::stream::{Channel, Source},
    stages::{
        hosted::{
            self,
            gf::{self, ProductCheck, ProductEndpoint},
            HostInput, HostedMember,
        },
        reduce::cycles::columns::PARTIALS,
        spartan::lane::{
            verify::{self, LaneValues, Output},
            SpartanLaneBatchInputClaims,
        },
    },
};
use binary_jolt_arith::{family::capacity::RecordEntries, FamilyKind};
use jolt_field::F128;
use jolt_transcript::FieldTranscript;
use jolt_verifier::stages::relations::ConcreteSumcheck;

pub fn verify_outer_stream<'a, S: Source<'a>, T: FieldTranscript<F128>>(
    log_T: usize,
    arithmetic: Option<(&mut IntegerFront, &ArithmeticShape)>,
    channel: &mut Channel<'a, S, T>,
    phases: &mut StreamPhases,
) -> Result<(Output, Option<AuxPending>), BinaryJoltVerifierError> {
    let (output, auxiliary, _) = verify_batch(log_T, arithmetic, &[], channel, phases)?;
    Ok((output, auxiliary))
}

type Verified = (Output, Option<AuxPending>, Vec<ProductEndpoint>);

pub(crate) fn verify_outer_with_products<'a, S: Source<'a>, T: FieldTranscript<F128>>(
    log_T: usize,
    arithmetic: Option<(&mut IntegerFront, &ArithmeticShape)>,
    records: &RecordEntries,
    channel: &mut Channel<'a, S, T>,
    phases: &mut StreamPhases,
) -> Result<Verified, BinaryJoltVerifierError> {
    verify_batch(
        log_T,
        arithmetic,
        &gf::rounds(records).collect::<Vec<_>>(),
        channel,
        phases,
    )
}

fn verify_batch<'a, S: Source<'a>, T: FieldTranscript<F128>>(
    log_T: usize,
    arithmetic: Option<(&mut IntegerFront, &ArithmeticShape)>,
    products: &[(FamilyKind, usize)],
    channel: &mut Channel<'a, S, T>,
    phases: &mut StreamPhases,
) -> Result<Verified, BinaryJoltVerifierError> {
    let (mut front, prologue) = if let Some((front, shape)) = arithmetic {
        let bits = shape.sparse.prologue_bits()?;
        let grind = if bits == 0 {
            None
        } else {
            Some(GrindBits::new(bits).ok_or(ProofDecodeError::GrindingDifficulty { bits })?)
        };
        let nonce = channel.stream.nonce(grind)?.map(u64::from);
        let prologue = SparsePrologue::verify(
            &shape.layout,
            &shape.sparse,
            front.decoder.iter(),
            nonce,
            &mut channel.transcript,
        )
        .map_err(FrontError::from)?;
        (Some(front), Some(prologue))
    } else {
        (None, None)
    };
    let auxiliary = match front.as_deref() {
        Some(front) => match &front.auxiliary {
            Some(committed) => Some(
                AuxDraw::new(
                    committed.source(),
                    &front.normalized.auxiliary,
                    &mut channel.transcript,
                )
                .map_err(FrontError::from)?,
            ),
            None if front.normalized.auxiliary.is_empty() => None,
            None => return Err(FrontError::Shape.into()),
        },
        None => None,
    };
    let product_rounds = products.iter().map(|&(_, n)| n).collect::<Vec<_>>();
    let (batch, product_tau) = phases.with(
        &mut channel.stream,
        &mut channel.transcript,
        |transcript, vectors| verify::draw_outer(log_T, &product_rounds, transcript, vectors),
    )?;
    let challenges = batch.draw_challenges(&mut channel.transcript)?;
    let inputs = SpartanLaneBatchInputClaims {
        spartan_outer: Default::default(),
    };
    let input_points = batch.empty_input_points();
    let claim = batch
        .spartan_outer
        .input_claim(&inputs.spartan_outer, &challenges.spartan_outer)?;
    let sparse = prologue.as_ref().map_or(&[][..], SparsePrologue::members);
    let product_degrees = product_rounds
        .into_iter()
        .map(gf::degrees)
        .collect::<Vec<_>>();
    let hosts = sparse
        .iter()
        .map(|member| HostInput::derived(member.degrees(), member.input_claim()))
        .chain(
            auxiliary
                .iter()
                .map(|draw| HostInput::derived(draw.degrees(), draw.input_claim())),
        )
        .chain(
            product_degrees
                .iter()
                .map(|degrees| HostInput::derived(degrees, F128::default())),
        )
        .collect::<Vec<_>>();
    let rounds = hosted::reduce_stream(
        "spartan.outer",
        &batch.geometry()?,
        &[claim],
        &hosts,
        channel,
    )?;
    let points = batch.derive_opening_points(rounds.native_point(), &input_points)?;
    let [az, bz, cz] = channel.stream.values()?;
    let claims = verify::expand(&LaneValues { az, bz, cz });
    batch.validate_aliases(&claims)?;
    record!(openings(&claims, &points));
    let term = batch.spartan_outer.expected_output(
        &input_points.spartan_outer,
        &claims.spartan_outer,
        &points.spartan_outer,
        &challenges.spartan_outer,
    )?;
    record!(scalar("claim.output", term));
    let values = sparse
        .iter()
        .map(|member| {
            let shape = member.endpoint_shape();
            Ok(shape.from_values(&channel.stream.vector(shape.values().len())?)?)
        })
        .collect::<Result<Vec<_>, BinaryJoltVerifierError>>()?;
    let checks = prologue
        .as_ref()
        .map(|prologue| prologue.checks(&values))
        .transpose()
        .map_err(FrontError::from)?
        .unwrap_or_default();
    let mut partials = auxiliary.as_ref().map(|_| [F128::default(); PARTIALS]);
    if let Some(values) = &mut partials {
        channel.stream.values_into(values)?;
    }
    let aux = auxiliary
        .zip(partials.as_ref())
        .map(|(draw, partials)| draw.bind(partials));
    let product = product_tau
        .into_iter()
        .zip(product_degrees)
        .map(|(tau, degrees)| {
            Ok(ProductCheck {
                tau,
                degrees,
                values: channel.stream.values()?,
            })
        })
        .collect::<Result<Vec<_>, BinaryJoltVerifierError>>()?;
    let members = checks
        .iter()
        .map(|check| check as &dyn HostedMember)
        .chain(aux.iter().map(|member| member as &dyn HostedMember))
        .chain(product.iter().map(|member| member as &dyn HostedMember))
        .collect::<Vec<_>>();
    let mut endpoints = rounds
        .check_terminal("spartan.outer", &[term], &members)
        .map_err(|error| error.into_batch_error("spartan.outer"))?;
    hosted::append_outputs(
        &mut channel.transcript,
        &batch.opening_values(&claims),
        &members,
    );
    let start = endpoints
        .len()
        .checked_sub(products.len())
        .ok_or(FrontError::Shape)?;
    let products = products
        .iter()
        .zip(product)
        .zip(endpoints.drain(start..))
        .map(|((&(family, _), check), endpoint)| ProductEndpoint {
            family,
            point: endpoint.point,
            values: check.values,
        })
        .collect();
    let (endpoints, tail) = endpoints
        .split_at_checked(checks.len())
        .ok_or(FrontError::Shape)?;
    if let (Some(front), Some(prologue)) = (front.as_deref_mut(), prologue) {
        let sparse = prologue
            .register(
                endpoints.iter().map(|endpoint| endpoint.point.as_slice()),
                &values,
            )
            .map_err(FrontError::from)?;
        front
            .normalized
            .append_sparse(sparse)
            .map_err(FrontError::from)?;
    }
    let pending = match (
        front.and_then(|front| front.auxiliary.take()),
        partials,
        tail,
    ) {
        (Some(committed), Some(partials), [endpoint]) => Some(
            committed
                .into_pending(&endpoint.point, partials)
                .map_err(FrontError::from)?,
        ),
        (None, None, []) => None,
        _ => return Err(FrontError::Shape.into()),
    };
    Ok((Output { claims, points }, pending, products))
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "fixed seven-round zero relation")]
mod tests {
    use super::*;
    use crate::{
        grinding::{GroupKind, PhaseGroups, PhaseSite, PhaseTable, VectorProver},
        proof::stream::Stream,
        transcript::recorded_fixture,
    };
    use binary_jolt_transcript::sumcheck::append_scheduled_round;
    use jolt_sumcheck::grind_round;
    use jolt_transcript::Transcript;

    // keep: (d) F2, coefficients, round grinds and single-field output absorbs share one cursor
    #[test]
    fn outer_stream_replays_zero_relation() {
        let mut phase = PhaseGroups::new(PhaseSite::F2);
        phase.push(GroupKind::Point { len: 7 }, 0);
        let plan = PhaseTable::for_phases([phase]).unwrap().planned_phases();
        let mut prover = recorded_fixture(b"outer-stream");
        let mut vectors = VectorProver::for_statement(plan.clone());
        let mut bytes = Vec::new();
        let batch = verify::from_log_T(
            1,
            &mut prover,
            &mut vectors.writing(|word| bytes.extend(word.to_le_bytes())),
        )
        .unwrap();
        let _challenges = batch.draw_challenges(&mut prover).unwrap();
        let zero = F128::default();
        let _weight = prover.challenge().unwrap();
        for round in 0..7 {
            bytes.extend([0; 48]);
            append_scheduled_round(&mut prover, &[zero; 3]);
            let mut nonces = Vec::new();
            grind_round::<F128, _>(3, round, &mut nonces, &mut prover).unwrap();
            for nonce in nonces {
                bytes.extend(nonce.to_le_bytes());
            }
            let _challenge = prover.challenge().unwrap();
        }
        bytes.extend([0; 48]);
        for _ in 0..3 {
            prover.append(&zero);
        }
        let read = |bytes: &[u8]| {
            let mut channel = Channel {
                stream: Stream::new(bytes, 48),
                transcript: recorded_fixture(b"outer-stream"),
            };
            let mut phases = StreamPhases::new(plan.clone());
            let (output, aux) = verify_outer_stream(1, None, &mut channel, &mut phases)?;
            phases.finish()?;
            channel.stream.finish()?;
            assert!(aux.is_none());
            assert_eq!(output.claims.spartan_outer.az, zero);
            assert_eq!(channel.transcript.events(), prover.events());
            Ok::<_, BinaryJoltVerifierError>(())
        };
        read(&bytes).unwrap();
        let _ = bytes.pop();
        assert!(matches!(read(&bytes), Err(BinaryJoltVerifierError::Wire {
            at, error: ProofDecodeError::Truncated
        }) if at == bytes.len() + 1));
    }
}
