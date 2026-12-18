use super::*;
use crate::continuation_plan::bridge::arithmetic_endpoints;
use binary_jolt_prover::plane::BinaryWitnessView;
use binary_jolt_prover::stages::router::cycles::PreparedRouterCycles;
use binary_jolt_verifier::bitz::bridge::bigint::registration_phase;
use binary_jolt_verifier::grinding::PhaseTable;

#[expect(
    clippy::panic,
    clippy::unwrap_used,
    reason = "the occupied mask-63 cut admits all cycle links"
)]
impl CyclesLayout {
    #[expect(
        clippy::too_many_arguments,
        reason = "uses upstream rounds and the queued proof members"
    )]
    pub(in crate::backend) fn check_hosted<S: BitsCommitmentScheme, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &CpuKernels<'_, D>,
        members: &[Box<dyn HostedProver>],
        prepared: &PreparedRouterCycles,
        session: &CudaSession<'_>,
        witness: BinaryWitnessView<'_>,
        outer: &Outer,
        slots: &Slots,
    ) {
        use binary_jolt_arith::straddle::Family;

        let links = kernels.session().device_cycle_links().unwrap();
        let ports = checked.port_links();
        let gather = ports.flags.len() + ports.classes.len();
        assert_eq!(members.len(), gather + 1 + Family::ALL.len());
        assert!(matches!(members[gather].device_spec(),
            Some(HostedDeviceSpec::NativeCycles(spec)) if !spec.joined.is_empty()));
        let attached = members
            .iter()
            .filter_map(|member| match member.device_spec() {
                Some(HostedDeviceSpec::AttachedLink(spec)) => Some(spec.group_key),
                _ => None,
            });
        assert!(attached.eq(links.groups().map(|(key, _)| key)));
        assert!(links
            .groups()
            .map(|(_, group)| group.straddle)
            .eq(std::iter::repeat_n(None, gather).chain(Family::ALL.map(Some))));
        // Strict release reserves resident-only slots for X class links and joined M/X,
        // so host-witness X members must be rejected by `hosted_programs`.
        assert!(self
            .hosted_programs(
                members,
                kernels.session().device_cycle_terms(),
                Some(&links),
                checked.log_T(),
                None,
                checked.families(),
                ports,
            )
            .unwrap()
            .is_none());
        for (i, link) in ports.classes.iter().enumerate() {
            let (cap, arena) = &self.hosted[ports.flags.len() + i];
            assert!(cap.is_resident_only());
            assert!(arena.is_none());
            assert_eq!(cap.resident_wire_fields, link.output_slots().len());
        }
        let (gather_cap, gather_arena) = &self.hosted[gather];
        assert!(gather_arena.is_some());
        assert_eq!(
            gather_cap.resident_wire_fields,
            BigintCycleValues::field_count(checked.families()).unwrap()
        );
        let stream = session.stream.as_deref();
        for idx in (0..ports.flags.len()).chain(gather + 1..members.len()) {
            let Some(HostedDeviceSpec::AttachedLink(spec)) = members[idx].device_spec() else {
                panic!("expected AttachedLink at hosted slot {idx}");
            };
            let program = admit_attached_link(
                spec,
                Some(&links),
                checked.log_T(),
                &self.origin.layout,
                self.program.rows(),
                self.hosted.get(idx),
                self.straddle_codes.get().map(Vec::as_slice),
            )
            .unwrap()
            .unwrap();
            let arena = self.hosted[idx].1.as_ref().unwrap();
            let _ = arena
                .prepare_with_weights(session.context(), &program, stream, None)
                .unwrap();
        }
        let native = witness.bits().unwrap();
        let staged = session.rows_for_expansion(native).unwrap();
        let trace = session
            .expand_trace(kernels, witness, native, staged, Some(checked.families()))
            .unwrap()
            .unwrap();
        let proof = kernels.session().proof_scope();
        let crossings = session
            .ensure_crossing_maps(proof, checked, &trace, witness.ram_port_events())
            .unwrap()
            .unwrap();
        let (head, _) = prepared
            .batch
            .begin_batch(
                &prepared.inputs,
                &prepared.challenges,
                &mut ClaimRecorder::default(),
                &mut seed(),
            )
            .unwrap();
        let claims = head
            .members
            .iter()
            .map(|m| m.input_claim)
            .chain(members.iter().map(|m| m.input_claim()))
            .collect::<Vec<_>>();
        let image = self.image(&slots.x).unwrap();
        let unit = self
            .job
            .prepare_with_crossings(
                session.context(),
                &image,
                RouterCyclesInputs {
                    trace: &trace,
                    r_cycle: outer.r_1().unwrap(),
                    claims: &claims,
                    digits: &[],
                    flags: &[],
                },
                Some(crossings),
            )
            .unwrap();
        drop(unit);
        session.release_crossing_maps();
        *session.expanded.lock().unwrap() = Some(trace);
    }

    pub(in crate::backend) fn check_resident<S: BitsCommitmentScheme, D: DigitWord>(
        checked: &CheckedInputs<'_, S>,
        kernels: &CpuKernels<'_, D>,
        prepared: &PreparedRouterCycles,
        session: &CudaSession<'_>,
        members: &[Box<dyn HostedProver>],
    ) {
        let proof = kernels.session().proof_scope();
        let state = session.resident_bigint_session(proof).unwrap();
        let source = state.source().unwrap();
        let families = checked.families();
        let layout = session.shape.bigint_ports_for(families).unwrap();
        let placement = families.bigint_placement().unwrap();
        let mut transcript = seed();
        let (leaves, _) =
            arithmetic_endpoints(families.record_arithmetic(None).unwrap(), &mut transcript)
                .unwrap();
        let phases = PhaseTable::for_phases([registration_phase(placement)]).unwrap();
        let mut vectors = VectorProver::for_statement(phases.planned_phases());
        let mut run = source
            .bridge()
            .register(families, &leaves, &mut transcript, &mut vectors)
            .unwrap();
        let r_bit = kernels.session().device_cycle_terms().unwrap().r_bit;
        let alphas = vec![F128::one(); run.registered().gathers().len()];
        run.finish_prefix(r_bit, &alphas, F128::zero(), Vec::new(), F128::zero())
            .unwrap();
        let member = run.cycle_member(families).unwrap();
        let mut admitted = Vec::new();
        let ports = checked.port_links();
        for (link, draw) in ports.classes.iter().zip(&prepared.port_draws().classes) {
            let target = source
                .bridge()
                .class_link_target(link, draw, r_bit)
                .unwrap();
            assert_eq!(
                target,
                members[ports.flags.len() + admitted.len()].input_claim()
            );
            let output_slots = link.output_slots().len();
            admitted.push((
                ResidentCycleKind::PortLink {
                    family_id: link.family,
                    rounds: checked.log_T(),
                    output_slots,
                },
                output_slots,
            ));
        }
        admitted.push((
            ResidentCycleKind::BigintCycle {
                log_t: checked.log_T(),
                ported_classes: placement.ported().count(),
                sends_scalar_cells: BigintCycleValues::sends_scalar_cells(families),
            },
            BigintCycleValues::field_count(families).unwrap(),
        ));
        state
            .stage_cycles(
                session,
                layout,
                checked,
                &[member],
                prepared,
                r_bit,
                &admitted,
            )
            .unwrap();
        let attachments = session.take_resident_cycles(proof).unwrap();
        assert_eq!(attachments.len(), admitted.len());
        for (attachment, (kind, fields)) in attachments.iter().zip(admitted) {
            assert_eq!(attachment.kind, kind);
            assert_eq!(attachment.producer.wire_fields(), fields);
        }
    }
}
