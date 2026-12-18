use super::*;

impl PendingWitness {
    /// Writes the trace columns and final RAM, then checks the columns into the witness's view.
    #[inline(never)]
    pub(crate) fn replay(
        self,
        facts: Option<&[CycleFacts]>,
    ) -> Result<BinaryJoltWitness, BinaryJoltProverError> {
        self.replay_captured(facts, None)
    }

    pub(crate) fn replay_captured(
        self,
        facts: Option<&[CycleFacts]>,
        gf_pairs: Option<&[GfPairWords]>,
    ) -> Result<BinaryJoltWitness, BinaryJoltProverError> {
        let Self {
            layout,
            trace_layout,
            bytecode,
            mut bits,
            columns,
            ram_ports,
            initial_ram,
            initial_registers,
            mut final_ram,
            final_pc,
        } = self;
        let cycles = bits.len() >> layout.log_sheets();
        ram_ports.validate_shape(cycles, final_ram.len())?;
        let mut final_registers = initial_registers.clone();
        let mut replay = ReplayInputs {
            layout: &layout,
            trace_layout,
            bytecode: &bytecode,
            bits: &mut bits,
            ram_ports: &ram_ports,
            final_ram: &mut final_ram,
            final_registers: &mut final_registers,
            facts,
            gf_pairs,
            final_pc,
        };
        let (variant_cycles, trace) = match columns {
            HostColumns::Narrow(columns) => {
                let (counts, witness) = replay.finish(columns)?;
                (counts, WitnessTrace::Narrow(witness))
            }
            HostColumns::Wide(columns) => {
                let (counts, witness) = replay.finish(columns)?;
                (counts, WitnessTrace::Wide(witness))
            }
        };
        Ok(BinaryJoltWitness {
            port_calls: Arc::default(),
            precompile_records: Some(Arc::default()),
            layout,
            bytecode,
            bits: if facts.is_some() {
                CommittedBits::Canonical(bits)
            } else {
                CommittedBits::Supplied(bits)
            },
            trace,
            variant_cycles,
            ram_ports,
            initial_ram: Arc::new(initial_ram),
            initial_registers,
            final_registers,
            final_ram: Arc::new(final_ram),
            final_pc,
            id: WitnessId::default(),
        })
    }
}

struct ReplayInputs<'a> {
    layout: &'a Layout,
    trace_layout: Arc<TraceLayout>,
    bytecode: &'a StaticBytecode,
    bits: &'a mut Arc<[BitsRow]>,
    ram_ports: &'a RamPortEvents,
    final_ram: &'a mut [u64],
    final_registers: &'a mut [u64],
    facts: Option<&'a [CycleFacts]>,
    gf_pairs: Option<&'a [GfPairWords]>,
    final_pc: u64,
}
impl ReplayInputs<'_> {
    fn finish<D: DigitWord>(
        &mut self,
        mut columns: HostTraceColumns<D>,
    ) -> Result<([u64; Variant::SELECTOR_ROWS], Witness<D>), BinaryJoltProverError> {
        let fields = self
            .trace_layout
            .fields()
            .packed::<D>()
            .map_err(BinaryJoltKernelError::from)?;
        let context = ReplayContext::new(
            self.layout,
            self.bytecode.bytecode(),
            fields,
            self.ram_ports,
            self.gf_pairs,
        );
        let produced = context.replay(
            self.bits,
            columns.columns_mut().map_err(BinaryJoltKernelError::from)?,
            self.final_ram,
            self.final_registers,
            self.facts,
            self.final_pc,
        )?;
        let tail = constant_tail(&columns, produced.stall_start);
        let mut witness = Witness::new(Arc::clone(&self.trace_layout), columns, self.bytecode)?;
        witness.replay_constant_tail = Some(tail);
        witness.integer_records = produced.integer_records;
        witness.precompile_cycles = Some(produced.precompile_cycles);
        Ok((produced.counts, witness))
    }
}

// The constant suffix may start before the validated whole stall chunks.
fn constant_tail<D: DigitWord>(columns: &HostTraceColumns<D>, stall_start: Option<usize>) -> usize {
    const CHUNK: usize = 1 << 15;
    let last = stall_start.unwrap_or(columns.digits.len() - 1);
    if last > 0 && columns.digits[last - 1] != columns.digits[last] {
        return last;
    }
    columns.digits[..last]
        .par_chunks(CHUNK)
        .enumerate()
        .find_map_last(|(chunk, digits)| {
            let base = chunk * CHUNK;
            let end = base + digits.len();
            let mut start = base
                + digits
                    .iter()
                    .rposition(|&d| d != columns.digits[last])
                    .map_or(0, |i| i + 1);
            for column in &columns.words {
                if let Some(i) = column[start..end]
                    .iter()
                    .rposition(|&word| word != column[last])
                {
                    start += i + 1;
                }
            }
            (start > base).then_some(start)
        })
        .unwrap_or(0)
}

impl<D: DigitWord> ReplayContext<'_, D> {
    #[expect(
        clippy::expect_used,
        reason = "prepare_with_ram checked nonzero power-of-two witness geometry"
    )]
    pub(super) fn replay(
        &self,
        bits: &mut Arc<[BitsRow]>,
        output: TraceColumnsMut<'_, D>,
        final_ram: &mut [u64],
        final_registers: &mut [u64],
        facts: Option<&[CycleFacts]>,
        final_pc: u64,
    ) -> Result<ReplayOutput, BinaryJoltProverError> {
        let configuration = self.layout.configuration();
        let mut advice = (configuration.m() && facts.is_some()).then(Advice::default);
        let count = output.cycles();
        let chunk_len = CycleChunks::new(count.ilog2() as usize, 0)
            .expect("checked witness geometry")
            .chunk_len();
        if let Some(pairs) = self.gf_pairs {
            if let Some(pair) = pairs.last().filter(|pair| pair.cycle >= count as u64) {
                return Err(Self::gf_row_error(pair.cycle as usize));
            }
            if let Some(window) = pairs
                .windows(2)
                .find(|window| window[0].cycle >= window[1].cycle)
            {
                return Err(Self::gf_row_error(window[1].cycle as usize));
            }
        }
        let fact_table = facts
            .is_some()
            .then(|| FactTable::new(self.layout, self.bytecode, self.fields))
            .transpose()?;
        if rayon::current_num_threads() == 1
            || chunk_len == count
            || (self.gf_pairs.is_none()
                && configuration.xgf128()
                && self.bytecode_rows.iter().any(|row| row.pair))
        {
            let mut output = output;
            let mut state = ReplayState::new(final_pc, 0);
            state
                .registers
                .as_mut_slice()
                .copy_from_slice(final_registers);
            state.ram_zero = final_ram[0];
            let result = if let (Some(facts), Some(table)) = (facts, fact_table.as_ref()) {
                if let Some(advice) = &mut advice {
                    for fact in facts {
                        if let Some(Some(entry)) = table.entries().get(fact.bytecode_index as usize)
                        {
                            if let FactOp::M(op) = entry.op {
                                state.integer_advice[op as usize].count += 1;
                            }
                        }
                    }
                    advice.partition(std::slice::from_mut(&mut state));
                }
                let bits = Arc::get_mut(bits).ok_or(BinaryJoltProverError::SharedBuffer)?;
                if count == bits.len() {
                    self.run_facts_with_table::<1, _>(
                        table,
                        0,
                        facts,
                        &mut GeneratedColumns {
                            columns: &mut output,
                            bits: [bits],
                        },
                        &mut state,
                        &mut *final_ram,
                    )
                } else {
                    self.run_facts(
                        table,
                        facts,
                        bits.chunks_mut(count).collect(),
                        &mut output,
                        &mut state,
                        &mut *final_ram,
                    )
                }
            } else {
                self.run_bits(
                    state.start,
                    BitRows {
                        bits,
                        cycles: count,
                        start: 0,
                    },
                    &mut output,
                    &mut state,
                    &mut *final_ram,
                )
            };
            result?;
            final_registers.copy_from_slice(state.registers.as_mut_slice());
            return Ok(ReplayOutput {
                stall_start: None,
                counts: state.counts,
                precompile_cycles: Arc::new(state.precompile_cycles),
                integer_records: advice.map(Advice::finish),
            });
        }
        let mut chunks: Vec<_> = if let (Some(facts), Some(table)) = (facts, fact_table.as_ref()) {
            (0..count / chunk_len)
                .into_par_iter()
                .map(|chunk| {
                    self.summarize_facts(
                        table,
                        facts,
                        chunk * chunk_len,
                        chunk_len,
                        final_pc,
                        final_ram.len(),
                    )
                })
                .collect()
        } else {
            let bit_rows = BitRows {
                bits,
                cycles: count,
                start: 0,
            };
            (0..count / chunk_len)
                .into_par_iter()
                .map(|chunk| {
                    self.summarize_bits(
                        bit_rows,
                        chunk * chunk_len,
                        chunk_len,
                        final_pc,
                        final_ram.len(),
                    )
                })
                .collect()
        };
        let mut registers = ReplayRegisters::default();
        registers.as_mut_slice().copy_from_slice(final_registers);
        for chunk in 0..chunks.len() {
            let next_pc = chunks
                .get(chunk + 1)
                .and_then(|next| next.first_pc)
                .unwrap_or(final_pc);
            let state = &mut chunks[chunk];
            state.next_pc = next_pc;
            for (entry, running) in state.registers.iter_mut().zip(registers.iter_mut()) {
                let delta = *entry;
                *entry = *running;
                *running ^= delta;
            }
            let delta = state.ram_zero;
            state.ram_zero = final_ram[0];
            final_ram[0] ^= delta;
            for (&index, entry) in &mut state.ram {
                let delta = *entry;
                let word = usize::try_from(index)
                    .ok()
                    .and_then(|index| final_ram.get_mut(index))
                    .ok_or(BinaryJoltProverError::InitialRam { index })?;
                *entry = *word;
                *word ^= delta;
            }
        }
        final_registers.copy_from_slice(registers.as_mut_slice());
        if let Some(advice) = &mut advice {
            advice.partition(&mut chunks);
        }
        let outputs = output.into_chunks(chunk_len);
        let error = if let (Some(facts), Some(table)) = (facts, fact_table.as_ref()) {
            let bits = Arc::get_mut(bits).ok_or(BinaryJoltProverError::SharedBuffer)?;
            if count == bits.len() {
                bits.par_chunks_mut(chunk_len)
                    .zip(facts.par_chunks(chunk_len))
                    .zip(outputs)
                    .zip(chunks.par_iter_mut())
                    .enumerate()
                    .map(|(chunk, (((bits, facts), mut output), state))| {
                        let result = self.run_facts_with_table::<1, _>(
                            table,
                            state.start,
                            facts,
                            &mut GeneratedColumns {
                                columns: &mut output,
                                bits: [bits],
                            },
                            state,
                            ChunkMemory,
                        );
                        state.ram = HashMap::default();
                        result.err().map(|error| (chunk * chunk_len, error))
                    })
                    .reduce(|| None, first_replay_fault)
            } else {
                let mut sheets: Vec<Vec<&mut [BitsRow]>> =
                    (0..count / chunk_len).map(|_| Vec::new()).collect();
                for sheet in bits.chunks_mut(count) {
                    for (output, chunk) in sheets.iter_mut().zip(sheet.chunks_mut(chunk_len)) {
                        output.push(chunk);
                    }
                }
                sheets
                    .into_par_iter()
                    .zip(facts.par_chunks(chunk_len))
                    .zip(outputs)
                    .zip(chunks.par_iter_mut())
                    .enumerate()
                    .map(|(chunk, (((bits, facts), mut output), state))| {
                        let result =
                            self.run_facts(table, facts, bits, &mut output, state, ChunkMemory);
                        state.ram = HashMap::default();
                        result.err().map(|error| (chunk * chunk_len, error))
                    })
                    .reduce(|| None, first_replay_fault)
            }
        } else {
            (0..count / chunk_len)
                .into_par_iter()
                .map(|chunk| BitRows {
                    bits,
                    cycles: count,
                    start: chunk * chunk_len,
                })
                .zip(outputs)
                .zip(chunks.par_iter_mut())
                .enumerate()
                .map(|(chunk, ((bits, mut output), state))| {
                    let result = self.run_bits(state.start, bits, &mut output, state, ChunkMemory);
                    state.ram = HashMap::default();
                    result.err().map(|error| (chunk * chunk_len, error))
                })
                .reduce(|| None, first_replay_fault)
        };
        if let Some((_, error)) = error {
            return Err(error);
        }
        let mut counts = [0; Variant::SELECTOR_ROWS];
        let mut precompile_cycles = PrecompileCycles::with_capacity_for(
            chunks.iter().map(|state| &state.precompile_cycles),
        );
        for state in &mut chunks {
            for (total, count) in counts.iter_mut().zip(state.counts) {
                *total += count;
            }
            precompile_cycles.append(std::mem::take(&mut state.precompile_cycles));
        }
        // Consecutive terminal stall chunks have the same PC and no state changes.
        let stall_start = chunks
            .iter()
            .rev()
            .take_while(|chunk| chunk.all_stalls && chunk.first_pc == Some(chunk.next_pc))
            .last()
            .map(|chunk| chunk.start);
        drop(chunks);
        Ok(ReplayOutput {
            stall_start,
            counts,
            precompile_cycles: Arc::new(precompile_cycles),
            integer_records: advice.map(Advice::finish),
        })
    }
}

type ReplayFault = (usize, BinaryJoltProverError);

// Local scans return their first fault, so ordering chunks orders faulting cycles.
fn first_replay_fault(
    left: Option<ReplayFault>,
    right: Option<ReplayFault>,
) -> Option<ReplayFault> {
    match (left, right) {
        (Some(left), Some(right)) => Some(if left.0 <= right.0 { left } else { right }),
        (left, right) => left.or(right),
    }
}
