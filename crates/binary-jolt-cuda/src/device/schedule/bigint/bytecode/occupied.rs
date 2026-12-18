use super::*;
use crate::device::schedule::hosted_records::RecordImage;
use binary_jolt_arith::BitsRow;
use binary_jolt_prover::stages::hosted::device::DeviceMemberTerminal;

#[expect(
    clippy::unwrap_used,
    reason = "the occupied mask-63 fixture has one live Bigint class"
)]
impl BigintBytecodePlans {
    #[expect(
        clippy::too_many_arguments,
        reason = "the audit passes the fold inputs and the port prefix as they are"
    )]
    pub(crate) fn check_occupied(
        &self,
        ctx: &ProofContext,
        proof: ProofScope,
        groups: &[Group],
        mut queued: &[Box<dyn HostedProver>],
        rows: &[BitsRow],
        (wires, draws, mut terminals): (&[&[F128]], &[F128], &[DeviceMemberTerminal]),
        prefix: Option<&[F128]>,
    ) {
        let mut checked = (0, 0);
        let mut senders = wires.iter();
        for group in groups {
            let members = queued.split_off(..group.degrees.len()).unwrap();
            match group.family {
                Family::BigintRecord { class } => {
                    let plan = self.records.iter().find(|p| p.class() == class).unwrap();
                    let Some(HostedDeviceSpec::BigintRecord(spec)) = members[0].device_spec()
                    else {
                        unreachable!("expected the host certificate");
                    };
                    RecordImage::check_occupied(members[0].as_ref());
                    let reduction = spec.reduction.unwrap();
                    assert_eq!(plan.log_records, 0);
                    let _ = plan.checked_expression(reduction).unwrap();
                    let packed: Vec<_> = rows
                        .iter()
                        .flat_map(|&[a, b, c, d]| [pack_u64_pair(a, b), pack_u64_pair(c, d)])
                        .collect();
                    let id = ctx.device().plan.committed_rows().unwrap();
                    let committed = DeviceTable::from_host(ctx, id, &packed).unwrap();
                    let raw = eval_committed_indicators(
                        ctx,
                        &committed,
                        reduction,
                        None,
                        plan.blocks_id,
                        plan.read_weights_id,
                    )
                    .unwrap();
                    let wire = reduction.outputs_from_indicators(&[], &raw).unwrap();
                    assert_eq!(wire, members[0].output_claims().unwrap());
                    let check = reduction.member(wire).unwrap();
                    assert_eq!(
                        check.expected_final_claim(&[]).unwrap(),
                        members[0].input_claim()
                    );
                    checked.0 += 1;
                }
                Family::Port { id } => {
                    let &sender = senders.next().unwrap();
                    let expected = terminals.split_off(..members.len()).unwrap();
                    let Some(plan) = self.ports.iter().find(|p| p.family_id() == id) else {
                        continue;
                    };
                    plan.check_bound_proof(proof).unwrap();
                    assert_eq!(plan.group().fields, sender.len());
                    assert_eq!(plan.expected_relations().len(), members.len());
                    let has_symbolic = members.iter().all(|m| {
                        matches!(
                            m.device_spec(),
                            Some(HostedDeviceSpec::PortCarrier(spec)) if spec.symbolic.is_some()
                        )
                    });
                    #[cfg(feature = "test-utils")]
                    {
                        assert!(
                            has_symbolic,
                            "strict release audit must queue symbolic port carriers"
                        );
                        let total_vars =
                            plan.geometry().family.lane_bits() + plan.geometry().family.records;
                        let point = &draws[draws.len() - total_vars..];
                        let result = plan
                            .eval_host_mirror_for_test(members, point, prefix)
                            .unwrap();
                        let mut claims: Vec<_> = members.iter().map(|m| m.input_claim()).collect();
                        for (i, wires) in result.rounds.iter().enumerate() {
                            let offset = total_vars - wires.len();
                            for (local, wire) in wires.iter().enumerate() {
                                let draw = point[offset + local];
                                let mut w = wire.clone();
                                assert_eq!(w[1..].iter().copied().sum::<F128>(), claims[i]);
                                if w.len() > 2 {
                                    w[1..].rotate_right(1);
                                }
                                claims[i] = w.iter().rev().fold(F128::zero(), |v, &c| v * draw + c);
                            }
                        }
                        for (claim, terminal) in claims.iter().zip(expected) {
                            assert_eq!(*claim, terminal.final_claim);
                        }
                        assert_eq!(result.outputs, sender);
                    }
                    #[cfg(not(feature = "test-utils"))]
                    let _ = (has_symbolic, expected, draws, prefix);
                    checked.1 += 1;
                }
                _ => {}
            }
        }
        assert!(senders.next().is_none());
        assert_eq!(checked, (1, 1));
    }
}
