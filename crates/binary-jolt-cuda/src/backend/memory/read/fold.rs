use super::*;

pub(super) struct ReadRegisters {
    banks: Banks<DeviceTable<F128>, 2, 4>,
    constants: DeviceTable<F128>,
    eq: DeviceTable<F128>,
    checkpoints: DeviceTable<F128>,
    scratch: DeviceTable<F128>,
}

impl ReadRegisters {
    pub(super) fn bind<'a>(
        &'a self,
        plan: &'a MemberPlan,
        source: &'a SourceTables,
    ) -> Result<BoundMember<'a>, BinaryJoltProverError> {
        let Self {
            banks,
            constants,
            eq,
            checkpoints,
            scratch,
        } = self;
        Ok(match (banks, &source.pair) {
            (Banks::Single(a, b), None) => RegistersRead::new(
                plan,
                ReadTables {
                    operands: &source.operands,
                    inc: &source.inc,
                    constants,
                    eq,
                    checkpoints,
                    scratch,
                    a: a.each_ref(),
                    b: b.each_ref(),
                },
            )
            .map_err(device_error)?
            .into(),
            (Banks::Paired(a, b), Some(pair)) => PairedRegistersRead::from_upload(
                plan,
                PairedReadTables {
                    operands: &source.operands,
                    inc: &source.inc,
                    constants,
                    directory: &pair.directory,
                    inc_hi: &pair.inc_hi,
                    inc_map: &pair.inc_map,
                    eq,
                    checkpoints,
                    scratch,
                    a: a.each_ref(),
                    b: b.each_ref(),
                },
                &pair.packed,
                pair.live,
            )
            .map_err(device_error)?
            .into(),
            _ => return Err(device_error(shape_error())),
        })
    }
}

impl ReadLayout {
    pub(super) fn prepare_registers<S: BitsCommitmentProver>(
        &self,
        ctx: &ProofContext,
        checked: &CheckedInputs<'_, S>,
        prepared: &PreparedMemoryRead,
    ) -> Result<ReadRegisters, BinaryJoltProverError> {
        let reg = &prepared.batch.registers_read_checking;
        let word_lift = WordLift::new(reg.r_bit())?;
        let mut registers = vec![F128::zero(); 1 << self.registers.bits()];
        if let Some(initial) = checked
            .continuation()
            .and_then(|continuation| continuation.r_in())
        {
            for (dst, &word) in registers.iter_mut().zip(initial) {
                *dst = word_lift.evaluate(word);
            }
        }
        let coeff = &prepared.challenges.registers_read_checking;
        let constants = match (coeff.rs1_hi, coeff.rs2_hi, coeff.rd_hi) {
            (Some(rs1), Some(rs2), Some(rd)) if self.has_pair_reads() => paired_read_constants(
                [coeff.rs1, coeff.rs2, coeff.rd, rs1, rs2, rd],
                &registers,
                reg.r_3(),
            ),
            (None, None, None) if !self.has_pair_reads() => {
                read_constants([coeff.rs1, coeff.rs2, coeff.rd], &registers, reg.r_3())
            }
            _ => return Err(device_error(shape_error())),
        };
        let constants = upload(ctx, self.constants, &constants).map_err(device_error)?;
        let eq = upload(ctx, self.eq, &read_equality(reg.r_3())).map_err(device_error)?;
        let checkpoints = ctx
            .reserve(self.checkpoints, self.checkpoint_fields)
            .map_err(device_error)?;
        let scratch = ctx
            .reserve(self.scratch, self.scratch_fields)
            .map_err(device_error)?;
        let banks = self.banks.reserve(ctx).map_err(device_error)?;
        Ok(ReadRegisters {
            banks,
            constants,
            eq,
            checkpoints,
            scratch,
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the admitted device batch and its inputs"
    )]
    pub(super) fn fold<S: BitsCommitmentProver, D: DigitWord>(
        &self,
        session: &CudaSession<'_>,
        checked: &CheckedInputs<'_, S>,
        kernels: &CpuKernels<'_, D>,
        witness: BinaryWitnessView<'_>,
        prepared: PreparedMemoryRead,
        built: Option<Built>,
        mut device: ReadSchedule,
        (transcript, out): (&mut BinaryJoltTranscript, &mut WireOutput),
        expanded: Option<&ExpandedTrace>,
    ) -> Result<Output, BinaryJoltProverError> {
        let ctx = session.context();
        let batch = &prepared.batch;
        let reg = &batch.registers_read_checking;
        let ram = &batch.ram_read_checking;
        let ram_bits = self.ram_bits;
        let upload_span = tracing::info_span!("cuda.memory.read.upload").entered();
        let initial = tracing::info_span!("cuda.memory.read.upload.initial")
            .in_scope(|| self.prepare_initial(session, checked, witness.initial_ram()))?;
        let registers = self.prepare_registers(ctx, checked, &prepared)?;
        let lift = match &built {
            Some(b) => b.lift().clone(),
            None => upload(ctx, self.lift, &eq_table(reg.r_bit(), None)).map_err(device_error)?,
        };
        let q = built
            .as_ref()
            .zip(self.ports.as_ref())
            .map(|(b, p)| b.prepare(ctx, p, ram.ports()))
            .transpose()
            .map_err(device_error)?
            .flatten();
        let projected = built.as_ref().map(Built::projected);
        let (ranges, gamma) = ram.protection().unwrap_or((&[], F128::zero()));
        let ranges = RamRanges::upload(ctx, self.ranges, ranges, ram_bits).map_err(device_error)?;
        let gamma = upload(ctx, self.gamma, &[gamma]).map_err(device_error)?;
        let cycle = self.cycle_tables.prepare(ctx, ram.r_3(), ram_bits)?;
        let source = tracing::info_span!("cuda.memory.read.upload.source").in_scope(|| {
            self.source
                .prepare(session, kernels, witness, reg.r_bit(), expanded)
        })?;
        let address = self
            .address
            .prepare(
                ctx,
                ram.r_3(),
                AddressTables {
                    expanded,
                    ports: built.as_ref().map(|b| b.address(q.as_ref())),
                    trace: &source.trace,
                    initial: &initial,
                    ranges: &ranges,
                    gamma: &gamma,
                    lift: &lift,
                    inc: &source.inc,
                    compact_weights: Some(&cycle.a[0]),
                },
            )
            .map_err(device_error)?;
        let chunks = ctx
            .reserve(
                self.chunks,
                chunk_fields(self.log_t).ok_or_else(|| device_error(shape_error()))?,
            )
            .map_err(device_error)?;
        let ram_cycle = FoldedCycle::new(
            &self.cycle,
            CycleTables {
                a: cycle.a.each_ref(),
                b: cycle.b.each_ref(),
                r_cycle: &cycle.point,
                eq: &cycle.eq,
                scratch: &cycle.scratch,
                trace: &source.trace,
                inc: &source.inc,
                initial: &initial,
                lift: &lift,
                ranges: &ranges,
                gamma: &gamma,
                table: &cycle.weights,
                chunks: &chunks,
            },
            cycle.windows,
        )
        .map_err(device_error)?;
        let output = batch
            .ram_output_check
            .as_ref()
            .map(|output| {
                tracing::info_span!("cuda.memory.read.upload.output").in_scope(|| {
                    self.prepare_output(
                        ctx,
                        witness,
                        output,
                        (&source.trace, &initial),
                        expanded,
                        built.as_ref(),
                    )
                })
            })
            .transpose()?;
        let ram_output = output
            .as_ref()
            .map(|out| {
                let tables = &out.tables;
                FoldedOutput::new(
                    &self.output,
                    OutputTables {
                        a: tables.a.each_ref(),
                        b: tables.b.each_ref(),
                        tau: &tables.point,
                        eq: &tables.eq,
                        scratch: &tables.scratch,
                        words: &out.words,
                        io: &out.io,
                        lift: &lift,
                        table: &tables.weights,
                        window: out.window.clone(),
                    },
                    tables.windows.clone(),
                )
            })
            .transpose()
            .map_err(device_error)?;
        drop(upload_span);
        let draws = (1..=ram_bits).collect::<Vec<_>>();
        let claim = prepared.claims.ram_read_checking.ram_read_value;
        let members = device
            .routes
            .iter()
            .map(|route| {
                Ok(match route {
                    ReadMember::Registers => registers.bind(&self.registers, &source)?,
                    ReadMember::Ram => BoundMember {
                        inputs: address
                            .inputs()
                            .chain(projected.iter().flat_map(|p| p.inputs()))
                            .chain(ram_cycle.batch_inputs().iter().copied())
                            .collect(),
                        emit: Box::new(|projection, step| {
                            let local = match step {
                                LocalStep::Round(round) if round < ram_bits => {
                                    return address.enqueue(projection, round, &draws, claim);
                                }
                                LocalStep::Round(round) => RamStep::Round {
                                    round: round - ram_bits,
                                    bind: (round > ram_bits).then_some(round),
                                },
                                LocalStep::Outputs { first, len } => RamStep::Terminal {
                                    first,
                                    len,
                                    slot: 0,
                                    bind: ram_bits + self.log_t,
                                },
                            };
                            if let Some((ports, b)) = projected.as_ref().zip(built.as_ref()) {
                                ram_cycle.emit_ports(projection, local, ports, b, q.as_ref())
                            } else {
                                ram_cycle.emit_batch(projection, local)
                            }
                        }),
                    },
                    ReadMember::Output => {
                        let output = ram_output
                            .as_ref()
                            .ok_or_else(|| device_error(shape_error()))?;
                        BoundMember {
                            inputs: output.batch_inputs().to_vec(),
                            emit: Box::new(|projection, step| {
                                output.emit_batch(
                                    projection,
                                    match step {
                                        LocalStep::Round(round) => RamStep::Round {
                                            round,
                                            bind: (round != 0).then_some(round),
                                        },
                                        LocalStep::Outputs { first, len } => RamStep::Terminal {
                                            first,
                                            len,
                                            slot: 0,
                                            bind: ram_bits,
                                        },
                                    },
                                )
                            }),
                        }
                    }
                })
            })
            .collect::<Result<Vec<_>, BinaryJoltProverError>>()?;
        let mut verifier = blank_transcript();
        verifier.duplex_sponge_state = transcript.duplex_sponge_state.clone();
        let (rounds, _, computed) = run_batch(
            &self.batches[usize::from(ram_output.is_some())],
            ctx,
            (transcript, out, 0..0),
            &mut device.values,
            &members,
            tracing::info_span!("cuda.memory.read.run"),
            tracing::info_span!("cuda.memory.read.replay"),
        )?;
        drop(members);
        let _finish = tracing::info_span!("cuda.memory.read.finish").entered();
        let mut values = wire_values(&device.routes, self.registers.member(), &computed)
            .ok_or_else(|| device_error(shape_error()))?;
        if let Some(ports) = &projected {
            let plan = ram.ports().plan();
            let fields = ports.outputs().map_err(device_error)?;
            let (ra, wa) = fields.split_at(plan.families().len());
            values.ports.ra = plan
                .families()
                .iter()
                .zip(ra)
                .filter_map(|(f, &v)| f.reads_virtually().then_some(v))
                .collect();
            values.ports.wa = plan
                .families()
                .iter()
                .zip(wa)
                .filter_map(|(f, &v)| f.writes.then_some(v))
                .collect();
        }
        let claims = MemoryReadBatchOutputClaims::from_wire(&values);
        if claims.native_values() != computed {
            return Err(device_error(shape_error()));
        }
        let (points, _) = batch.verify_hosted(
            &prepared.claims,
            &prepared.points,
            &prepared.challenges,
            &claims,
            &rounds,
            &[],
            &mut verifier,
            &claims.native_values(),
        )?;
        out.fields("memory.read.ra", &values.ports.ra);
        out.fields("memory.read.wa", &values.ports.wa);
        for tape in [&mut *transcript, &mut verifier] {
            append_output_values(tape, &values.ports.ra);
            append_output_values(tape, &values.ports.wa);
        }
        let end = |transcript: &BinaryJoltTranscript| {
            EndState::capture(transcript).map_err(|_| device_error(shape_error()))
        };
        if end(transcript)? != end(&verifier)? {
            return Err(device_error(shape_error()));
        }
        let output = prepared.protection.output(ram, claims, points)?;
        if let Some((layout, built)) = self.ports.as_ref().zip(built.as_ref()) {
            layout
                .publish(kernels.session().proof_scope(), built, output.a_ram()?)
                .map_err(device_error)?;
        }
        Ok(output)
    }
}
