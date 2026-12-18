use super::*;
use crate::device::ExpandedTrace;

impl CudaSession<'_> {
    pub(crate) fn prove_router_cycles<
        S: BitsCommitmentScheme,
        T: PreparedTranscript,
        D: DigitWord,
    >(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        witness: LinkWitness<'_>,
        transcript: (&mut T, &mut VectorProver, &mut WireOutput),
        outer: &Outer,
        slots: &Slots,
    ) -> Result<(RouterCycleValues, Output), BinaryJoltProverError> {
        let _span = tracing::info_span!("rv64i.router.cycles").entered();
        let layouts = self.shape.router_layouts_for(checked.families());
        if layouts.cycles.is_none()
            && !self
                .shape
                .memory_layouts_for(checked.families())
                .covers_hosted_ports(checked)
        {
            crate::capability::zicclsm_capability(checked.layout().configuration())
                .map_err(crate::backend::device)?;
        }
        let admission = tracing::info_span!("cuda.router_cycles.host_admission").entered();
        let duplex = transcript
            .0
            .device_duplex()
            .map_err(|error| BinaryJoltProverError::Device(Box::new(error)))?;
        let proof = kernels.session().proof_scope();
        let resident_port_links = has_resident_port_links(&witness.records);
        let all_resident_ports = all_port_links_resident(checked.port_links(), &witness.records);
        let refuse_if_resident = |kernels: &mut CpuKernels<'_, D>| -> Result<
            Option<BinaryJoltProverError>,
            BinaryJoltProverError,
        > {
            let members = kernels
                .apply_state(TakeHosted(Host::Cycles))
                .map_err(prover)?;
            let resident = resident_port_links || has_resident_cycle(&members);
            kernels
                .apply_state(&mut RestoreHosted {
                    batch: Host::Cycles,
                    members,
                })
                .map_err(prover)?;
            if resident {
                return Ok(Some(device(ScheduleError::Unsupported {
                    op_index: 0,
                    op: "resident bigint cycle or port link requires device router.cycles",
                })));
            }
            Ok(None)
        };
        let (Some(layout), Some(_)) = (layouts.cycles.as_ref(), duplex) else {
            drop(admission);
            if let Some(error) = refuse_if_resident(kernels)? {
                return Err(error);
            }
            self.allow_host(BATCH)?;
            return CpuBackend
                .router_cycles_stream(checked, kernels, witness, transcript, outer, slots);
        };
        if !self.admits_router_trace(proof, &layout.origin)? {
            drop(admission);
            if let Some(error) = refuse_if_resident(kernels)? {
                return Err(error);
            }
            self.allow_host(BATCH)?;
            return CpuBackend
                .router_cycles_stream(checked, kernels, witness, transcript, outer, slots);
        }
        let upstream = verify::from_upstream(checked, outer, slots)?;
        // Partial router sessions without product reservations retain their host gather.
        if (layout.binary && self.shape.outer_products_for(checked.families()).is_none())
            || upstream.batch.variant.sends_advice() != layout.terminals.advice
            || (!checked.port_links().is_empty() && !all_resident_ports)
        {
            drop(admission);
            if let Some(error) = refuse_if_resident(kernels)? {
                return Err(error);
            }
            self.allow_host(BATCH)?;
            return CpuBackend
                .router_cycles_stream(checked, kernels, witness, transcript, outer, slots);
        }
        let straddle_records = checked.families().straddle_records();
        let has_crossings = straddle_records.iter().any(Option::is_some);
        let crossings = if has_crossings {
            let expected_records =
                [0, 1].map(|i| straddle_records[i].map(|exp| (exp, witness.straddles[i].len())));
            let ensured = self.with_router_trace(proof, |trace| {
                self.ensure_crossing_maps(proof, checked, trace, witness.witness.ram_port_events())
            })?;
            if let Some((maps, invocation)) =
                ensured.filter(|(maps, _)| maps.matches_records(expected_records))
            {
                Some((maps, invocation))
            } else {
                drop(admission);
                if let Some(error) = refuse_if_resident(kernels)? {
                    return Err(error);
                }
                self.allow_host(BATCH)?;
                return CpuBackend
                    .router_cycles_stream(checked, kernels, witness, transcript, outer, slots);
            }
        } else {
            None
        };

        let (transcript, vectors, out) = transcript;
        let view = witness.witness;
        let prepared = prepare_router_cycles_device(
            checked,
            kernels,
            (
                transcript,
                &mut vectors
                    .writing(|word| out.append("router.links", "nonce", &word.to_le_bytes())),
            ),
            outer,
            slots,
            Some(witness),
        )?;
        crate::device::telemetry::phase(Phase::Drawn);
        let members = kernels
            .apply_state(TakeHosted(Host::Cycles))
            .map_err(prover)?;
        let mut projected_weights = self.take_projected_weights(proof);
        if projected_weights.is_none() && layouts.bridge_projection.is_some() {
            if let (Some(terms), Some(proj)) = (
                kernels.session().device_cycle_terms(),
                kernels.session().device_cycle_projection(),
            ) {
                match self.project_resident_gathers_for(
                    proof,
                    checked.families(),
                    proj.gathers,
                    proj.alphas,
                    terms.r_bit,
                    proj.record_cycles,
                    1_usize << checked.log_T(),
                ) {
                    Ok(_) => {
                        projected_weights = self.take_projected_weights(proof);
                    }
                    Err(BridgeError::DeviceUnavailable) => {}
                    Err(error) => return Err(BinaryJoltProverError::Device(Box::new(error))),
                }
            }
        }
        if let Some(ref weights) = projected_weights {
            if weights.cycles != (1_usize << checked.log_T())
                || !self.context().same_context(&weights.unscaled.ctx)
                || !self.context().same_context(&weights.combined.ctx)
            {
                return Err(device(shape_error()));
            }
        }
        let resident_members = has_resident_cycle(&members);
        let hosted = self.measure(CYCLES, || {
            let terms = kernels.session().device_cycle_terms();
            let links = kernels.session().device_cycle_links();
            let programs = layout.hosted_programs(
                &members,
                terms,
                links.as_ref(),
                checked.log_T(),
                projected_weights.as_ref(),
                checked.families(),
                checked.port_links(),
            );
            drop(admission);
            programs
                .map_err(device)?
                .map(|programs| {
                    let resident = if let Some(staged) = self.take_resident_cycles(proof) {
                        Some(staged)
                    } else {
                        let resident_kinds: Vec<(ResidentCycleKind, usize)> = programs
                            .iter()
                            .filter_map(|member| match member {
                                AdmittedCycleMember::Resident(kind, fields)
                                | AdmittedCycleMember::Joined(_, _, kind, fields, _) => {
                                    Some((*kind, *fields))
                                }
                                AdmittedCycleMember::Native(..) => None,
                            })
                            .collect();
                        if !resident_kinds.is_empty() {
                            if let (Some(bigint), Some(port_layout)) = (
                                self.resident_bigint_session(proof),
                                self.shape.bigint_ports_for(checked.families()),
                            ) {
                                let r_bit =
                                    slots.x.get(..6).ok_or_else(|| device(shape_error()))?;
                                bigint
                                    .stage_cycles(
                                        self,
                                        port_layout,
                                        checked,
                                        &members,
                                        &prepared,
                                        r_bit,
                                        &resident_kinds,
                                    )
                                    .map_err(crate::backend::device)?;
                            }
                        }
                        self.take_resident_cycles(proof)
                    };
                    CyclesLayout::prepare_hosted(
                        self,
                        &programs,
                        projected_weights.as_ref(),
                        resident,
                    )
                    .map_err(device)
                })
                .transpose()
        });
        let hosted = match hosted {
            Ok(Some(hosted)) => hosted,
            fallback => {
                kernels
                    .apply_state(&mut RestoreHosted {
                        batch: Host::Cycles,
                        members,
                    })
                    .map_err(prover)?;
                let _ = fallback?;
                if resident_members || resident_port_links {
                    return Err(device(ScheduleError::Unsupported {
                        op_index: 0,
                        op: "resident bigint cycle or port link requires device router.cycles",
                    }));
                }
                self.allow_host(BATCH)?;
                return prepared.prove_host_stream(checked, kernels, transcript, out);
            }
        };
        crate::device::telemetry::phase(Phase::Preparation);
        let output = self.measure(CYCLES, || {
            let attached_links = kernels
                .session()
                .device_cycle_links()
                .filter(|links| !links.has_host_claims());
            if let Some(links) = attached_links {
                self.with_router_trace(proof, |trace| {
                    for (member, producer) in members.iter().zip(&hosted) {
                        if let Some(HostedDeviceSpec::AttachedLink(spec)) = member.device_spec() {
                            let CycleProducer::Hosted(hosted_producer) = producer else {
                                return Err(shape_error());
                            };
                            let claim =
                                hosted_producer.compute_input_claim(self.context(), trace)?;
                            if !links.set_device_claim(spec.group_key, claim) {
                                return Err(shape_error());
                            }
                        }
                    }
                    Ok(())
                })?;
            }
            let setup = tracing::info_span!("cuda.router_cycles.host_setup").entered();
            let image = layout.image(&slots.x).map_err(device)?;
            let (mut head, mut coefficients) = prepared
                .batch
                .begin_batch(
                    &prepared.inputs,
                    &prepared.challenges,
                    &mut ClaimRecorder::default(),
                    &mut seed(),
                )
                .map_err(BinaryJoltVerifierError::from)?;
            let claims = head
                .members
                .iter()
                .map(|member| member.input_claim)
                .chain(members.iter().map(|member| member.input_claim()))
                .collect::<Vec<_>>();
            let schedule = layout.job.schedule();
            let mut values = values(schedule, &claims).map_err(device)?;
            let native_count = layout.terminals.openings().len();
            let mut binding = prepared.layout(checked);
            let mut base = native_count;
            let mut limits = Vec::with_capacity(hosted.len());
            for (i, producer) in hosted.iter().enumerate() {
                let start = base;
                base += producer.wire_fields();
                // Check the GPU's extra Inc against native memory below.
                if producer.is_straddle_load() {
                    binding = binding.skip_outputs(base - 1..base);
                }
                limits.push(HostedCycleMember {
                    index: ROUTERS.len() + i,
                    openings: start..base,
                    producer,
                });
            }
            let claim_slots = cycle_slots(schedule, &binding, &mut values).map_err(device)?;
            let transcript = transcript.integer_prover_transcript();
            let start = EndState::capture(transcript)
                .map_err(|kind| device(ScheduleError::Op { op_index: 0, kind }))?;
            drop(setup);
            let execute = |trace: &ExpandedTrace| {
                let prepare = tracing::info_span!("cuda.router_cycles.prepare").entered();
                let unit = layout.job.prepare_with_crossings(
                    self.context(),
                    &image,
                    RouterCyclesInputs {
                        trace,
                        r_cycle: outer.r_1().map_err(|_| shape_error())?,
                        claims: &claims,
                        digits: &[],
                        flags: &[],
                    },
                    crossings.clone(),
                )?;
                drop(prepare);
                for (member, producer) in limits.iter().zip(&hosted) {
                    let draw = layout
                        .job
                        .plan()
                        .coefficient_draw(member.index)
                        .ok_or_else(shape_error)?;
                    producer
                        .bind_coefficient_draw(draw)
                        .map_err(|kind| ScheduleError::at(0, kind))?;
                }
                let run = if limits.is_empty() {
                    unit.run(&start, &values, TailMode::Graph)?
                } else {
                    unit.run_hosted(&start, &values, TailMode::Graph, &limits)?
                };
                // Check resident device fault latches immediately after the run, before
                // computing terminals, publishing hosted claims, or writing proof bytes.
                for producer in &hosted {
                    producer.check_fault()?;
                }
                let _replay = tracing::info_span!("cuda.router_cycles.host_endpoints").entered();
                let native = run
                    .records
                    .computed
                    .get(..native_count)
                    .ok_or_else(shape_error)?;
                let native_wire = layout.terminals.wire(native)?;
                let mut straddle_load_incs = Vec::new();
                let terminals = limits
                    .iter()
                    .zip(&hosted)
                    .map(|(member, producer)| {
                        let draw = layout
                            .job
                            .plan()
                            .coefficient_draw(member.index)
                            .ok_or_else(shape_error)?;
                        let coefficient = run
                            .records
                            .squeezed
                            .get(draw)
                            .copied()
                            .ok_or_else(shape_error)?;
                        let fields = run
                            .records
                            .computed
                            .get(member.openings.clone())
                            .ok_or_else(shape_error)?;
                        if producer.is_straddle_load() {
                            straddle_load_incs.push(*fields.last().ok_or_else(shape_error)?);
                        }
                        producer.terminal(coefficient, fields, Some(&native_wire))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                Ok::<_, ScheduleError>((run, terminals, straddle_load_incs))
            };
            let (run, terminals, straddle_load_incs) =
                self.with_read_preparation(checked, kernels, view, || {
                    self.with_router_trace(proof, execute)
                })?;
            let _replay = tracing::info_span!("cuda.router_cycles.host_replay").entered();
            let reduced =
                finish_and_replay(schedule, transcript, &mut values, &run, out, |_, slot| {
                    claim_slots[slot as usize] == ClaimBinding::Send
                })
                .map_err(device)?;
            let native = run
                .records
                .computed
                .get(..native_count)
                .ok_or_else(|| device(shape_error()))?;
            let wire = layout.terminals.wire(native).map_err(device)?;
            if straddle_load_incs.iter().any(|&inc| wire.inc != Some(inc)) {
                return Err(device(shape_error()));
            }
            let output = verify::expand(&wire);
            let points = prepared
                .batch
                .derive_opening_points(&reduced.point, &prepared.points)
                .map_err(BinaryJoltVerifierError::from)?;
            for (router, index) in ROUTERS.into_iter().zip(layout.native_members) {
                let draw = layout
                    .job
                    .plan()
                    .coefficient_draw(index)
                    .ok_or_else(|| device(shape_error()))?;
                let value = run
                    .records
                    .squeezed
                    .get(draw)
                    .copied()
                    .ok_or_else(|| device(shape_error()))?;
                head.members
                    .get_mut(index)
                    .ok_or_else(|| device(shape_error()))?
                    .coefficient = value;
                match router {
                    Router::Variant => coefficients.variant = value,
                    Router::Shift => coefficients.shift = value,
                    Router::Memory => coefficients.memory = value,
                    Router::Compare => coefficients.compare = value,
                    Router::Branch => coefficients.branch = value,
                }
            }
            let native = prepared
                .batch
                .expected_final_claim(
                    &head,
                    &reduced.point,
                    &coefficients,
                    &prepared.points,
                    &output,
                    &points,
                    &prepared.challenges,
                )
                .map_err(BinaryJoltVerifierError::from)?;
            let attached = terminals
                .iter()
                .map(|terminal| terminal.coefficient * terminal.final_claim)
                .sum::<F128>();
            if reduced.value != native + attached {
                return Err(device(shape_error()));
            }
            crate::device::telemetry::phase(Phase::Publication);
            let published =
                PublishHosted::from_device(Host::Cycles, members, &reduced.point, terminals, None)
                    .map_err(prover)?;
            kernels.apply_state(published).map_err(prover)?;
            drop(projected_weights);
            prepared.finish_stream(checked, kernels, output, points)
        })?;
        self.record(CYCLES);
        Ok(output)
    }
}
