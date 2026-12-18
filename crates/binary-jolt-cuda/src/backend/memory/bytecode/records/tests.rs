use super::{
    malformed, BinaryJoltProverError, BitsCommitmentScheme, CheckedInputs, HostedProver, Shape,
};

#[cfg(all(not(feature = "cuda"), feature = "test-utils"))]
use std::ops::Range;

#[cfg(not(feature = "cuda"))]
use binary_jolt_prover::plane::DigitWord;
#[cfg(not(feature = "cuda"))]
use binary_jolt_prover::prover::CpuKernels;

#[cfg(not(feature = "cuda"))]
use super::{CudaSession, RecordBytecodeLayout, Sources};

impl Shape {
    pub(crate) fn validate_hosted_bytecode<S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
        members: &[Box<dyn HostedProver>],
    ) -> Result<(), BinaryJoltProverError> {
        self.memory_layouts()
            .record_bytecode
            .as_ref()
            .ok_or_else(malformed)?
            .validate(checked, members)
    }
}

#[cfg(not(feature = "cuda"))]
#[cfg_attr(
    feature = "test-utils",
    expect(
        clippy::unwrap_used,
        reason = "the occupied proof has a contiguous port suffix"
    )
)]
impl RecordBytecodeLayout {
    pub(in crate::backend) fn check_occupied<S: BitsCommitmentScheme, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &CpuKernels<'_, D>,
        sources: Sources<'_>,
        members: Vec<Box<dyn HostedProver>>,
        resident: &CudaSession<'_>,
    ) -> Result<Vec<Box<dyn HostedProver>>, BinaryJoltProverError> {
        use super::{Family, Producer};
        use crate::device::schedule::hosted_records::RecordImage;

        let mut prepared = Vec::new();
        let mut saw_non_bigint_port = false;
        for plan in &self.groups {
            let group = &members[plan.range.clone()];
            if matches!(plan.group.family, Family::Binary { .. } | Family::Keccak(_)) {
                assert!(group.iter().any(|m| m.degrees().is_empty()));
                for member in group {
                    RecordImage::check_occupied(member.as_ref());
                }
                let Producer::Projection(projection) = &plan.producer else {
                    return Err(malformed());
                };
                prepared.push(projection.prepare(sources, group)?);
            } else if matches!(plan.group.family, Family::Port { .. })
                && resident
                    .shape
                    .bigint_ports_for(checked.families())
                    .is_none_or(|bp| {
                        !bp.bytecode_plans
                            .ports()
                            .iter()
                            .any(|p| Family::Port { id: p.family_id() } == plan.group.family)
                    })
            {
                let Producer::Port(port_plan) = &plan.producer else {
                    return Err(malformed());
                };
                assert_eq!(port_plan.group(), &plan.group);
                assert_eq!(port_plan.expected_relations().len(), group.len());
                saw_non_bigint_port = true;
            }
        }
        assert!(saw_non_bigint_port);
        drop(prepared);

        #[cfg(not(feature = "test-utils"))]
        {
            let _ = (kernels, resident);
            Ok(members)
        }
        #[cfg(feature = "test-utils")]
        {
            use std::sync::{Arc, Mutex, PoisonError};

            use binary_jolt_prover::stages::hosted::device::DeviceCompletion;
            use jolt_field::{One, Zero, F128};
            use jolt_poly::UnivariatePoly;
            use jolt_sumcheck::{ProveRounds, RoundGroupKey, SumcheckError};

            use super::{DeviceMemberTerminal, Group, HostedDeviceSpec};
            use crate::device::schedule::hosted_records::ports::HostMirrorSession;

            struct HostMirrorProverState {
                session: HostMirrorSession,
                challenges: Vec<F128>,
            }

            struct CompactPortHostProver {
                inner: Box<dyn HostedProver>,
                member: usize,
                degrees: Vec<usize>,
                input_claim: F128,
                state: Arc<Mutex<HostMirrorProverState>>,
            }

            impl ProveRounds<F128> for CompactPortHostProver {
                fn num_rounds(&self) -> usize {
                    self.degrees.len()
                }

                fn prove_round(
                    &mut self,
                    bind: Option<F128>,
                    round: usize,
                    _previous_claim: F128,
                ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
                    let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
                    if self.member == 0 {
                        if let Some(ch) = bind {
                            state.challenges.push(ch);
                        }
                    }
                    let challenges = state.challenges.clone();
                    let mut wire = state
                        .session
                        .prove_round(self.member, round, &challenges, F128::one())
                        .map_err(SumcheckError::backend)?;
                    if wire.len() > 2 {
                        wire[1..].rotate_right(1);
                    }
                    Ok(UnivariatePoly::new(wire))
                }

                fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
                    if self.member == 0 {
                        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
                        state.challenges.push(bind);
                    }
                    Ok(())
                }
            }

            impl HostedProver for CompactPortHostProver {
                fn absorbs_input(&self) -> bool {
                    self.inner.absorbs_input()
                }

                fn degrees(&self) -> &[usize] {
                    &self.degrees
                }

                fn serial_group(&self) -> Option<&RoundGroupKey> {
                    self.inner.serial_group()
                }

                fn input_claim(&self) -> F128 {
                    self.input_claim
                }

                fn output_claims(&self) -> Result<Vec<F128>, SumcheckError<F128>> {
                    let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
                    let challenges = state.challenges.clone();
                    if self.member == 0 {
                        let wire = state
                            .session
                            .finish_outputs(&challenges)
                            .map_err(SumcheckError::backend)?;
                        self.inner.complete_from_device(
                            &challenges,
                            &wire,
                            DeviceCompletion::Wire,
                        )?;
                        Ok(wire)
                    } else {
                        self.inner.complete_from_device(
                            &challenges,
                            &[],
                            DeviceCompletion::Wire,
                        )?;
                        Ok(Vec::new())
                    }
                }
            }

            let (host_sources, prefix_fields) =
                crate::backend::memory::read::emit_compact_for_audit(
                    checked,
                    kernels,
                    sources.upstream.witness,
                    sources.port_replay,
                )?;
            let bigint_plans = &resident
                .shape
                .bigint_ports_for(checked.families())
                .unwrap()
                .bytecode_plans;

            // Evaluate every symbolic port family through the factored `CompactPortDriver::enqueue`
            // host mirror, comparing round polynomials, final claims, and verifier port wires.
            let rounds = self
                .groups
                .iter()
                .flat_map(|p| p.group.degrees.iter().map(Vec::len))
                .max()
                .unwrap_or(0)
                .max(checked.log_K_bytecode());
            let draws: Vec<F128> = (0..rounds).map(|r| F128::from_raw(7 + r as u128)).collect();
            let coeff = F128::from_raw(13);
            let mut owned_wires: Vec<Vec<F128>> = Vec::new();
            let mut terminals: Vec<DeviceMemberTerminal> = Vec::new();
            let mut live_sessions: Vec<(Range<usize>, Arc<Mutex<HostMirrorProverState>>)> =
                Vec::new();

            for plan in &self.groups {
                let Family::Port { id } = plan.group.family else {
                    continue;
                };
                let group = &members[plan.range.clone()];
                assert!(
                    group.iter().all(|m| matches!(
                        m.device_spec(),
                        Some(HostedDeviceSpec::PortCarrier(spec)) if spec.symbolic.is_some()
                    )),
                    "strict release audit must queue symbolic port carriers for family {id}"
                );
                let (eval_session, live_session, total_vars) = if let Some(bigint_plan) =
                    bigint_plans.ports().iter().find(|p| p.family_id() == id)
                {
                    let vars = bigint_plan.geometry().family.lane_bits()
                        + bigint_plan.geometry().family.records;
                    let prefix = prefix_fields.as_deref();
                    (
                        HostMirrorSession::from_bound(bigint_plan, group, prefix)?,
                        HostMirrorSession::from_bound(bigint_plan, group, prefix)?,
                        vars,
                    )
                } else {
                    let Producer::Port(port_plan) = &plan.producer else {
                        return Err(malformed());
                    };
                    let src = host_sources.get(&id).ok_or_else(malformed)?;
                    let vars = port_plan.geometry().family.lane_bits()
                        + port_plan.geometry().family.records;
                    (
                        HostMirrorSession::from_host_source(port_plan, group, src.clone())?,
                        HostMirrorSession::from_host_source(port_plan, group, src.clone())?,
                        vars,
                    )
                };
                let point = &draws[draws.len() - total_vars..];
                let mut eval_session = eval_session;
                let result = eval_session.eval_all(point)?;
                let mut claims: Vec<F128> = group.iter().map(|m| m.input_claim()).collect();
                for (i, member_wires) in result.rounds.iter().enumerate() {
                    let offset = total_vars - member_wires.len();
                    for (local, wire) in member_wires.iter().enumerate() {
                        let draw = point[offset + local];
                        let mut w = wire.clone();
                        assert_eq!(w[1..].iter().copied().sum::<F128>(), claims[i]);
                        if w.len() > 2 {
                            w[1..].rotate_right(1);
                        }
                        claims[i] = w.iter().rev().fold(F128::zero(), |v, &c| v * draw + c);
                    }
                    terminals.push(DeviceMemberTerminal {
                        coefficient: coeff,
                        final_claim: claims[i],
                        output_claims: if i == 0 {
                            result.outputs.clone()
                        } else {
                            Vec::new()
                        },
                        completion: DeviceCompletion::Wire,
                    });
                }
                owned_wires.push(result.outputs);
                live_sessions.push((
                    plan.range.clone(),
                    Arc::new(Mutex::new(HostMirrorProverState {
                        session: live_session,
                        challenges: Vec::with_capacity(total_vars),
                    })),
                ));
            }

            let wires: Vec<&[F128]> = owned_wires.iter().map(Vec::as_slice).collect();
            let groups = Group::for_statement(checked).map_err(super::device)?;
            let committed = members
                .iter()
                .find_map(|m| match m.device_spec() {
                    Some(HostedDeviceSpec::RecordCheck(spec)) => Some(spec.rows),
                    _ => None,
                })
                .unwrap();
            bigint_plans.check_occupied(
                resident.context(),
                sources.proof,
                &groups,
                &members,
                committed,
                (&wires, &draws, &terminals),
                prefix_fields.as_deref(),
            );
            sources.verify_port_suffix(&wires, &mut |checks| {
                assert_eq!(checks.len(), terminals.len());
                for (check, terminal) in checks.iter().zip(&terminals) {
                    let at = &draws[draws.len() - check.degrees().len()..];
                    assert_eq!(
                        check.expected_final_claim(at).unwrap(),
                        terminal.final_claim
                    );
                }
                Ok(())
            })?;

            let mut wrapped = Vec::with_capacity(members.len());
            for (idx, member) in members.into_iter().enumerate() {
                if let Some((range, state)) =
                    live_sessions.iter().find(|(range, _)| range.contains(&idx))
                {
                    let local_member = idx - range.start;
                    let degrees = member.degrees().to_vec();
                    let input_claim = member.input_claim();
                    wrapped.push(Box::new(CompactPortHostProver {
                        inner: member,
                        member: local_member,
                        degrees,
                        input_claim,
                        state: Arc::clone(state),
                    }) as Box<dyn HostedProver>);
                } else {
                    wrapped.push(member);
                }
            }
            Ok(wrapped)
        }
    }
}
