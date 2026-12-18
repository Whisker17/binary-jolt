use std::collections::{HashMap, HashSet, VecDeque};

use binary_jolt_arith::{records::ExecutionRecords, straddle::StraddleCycle, CycleFacts, Variant};
use binary_jolt_isa::{GfPairWords, PortCycle};
use binary_jolt_verifier::{error::BinaryJoltVerifierError, public::bytecode::HaltSuccessor};
use rayon::prelude::{IndexedParallelIterator, ParallelIterator, ParallelSlice};

use super::{
    cut::PortRam,
    port_events::{port_range, PortEvent},
    ChunkBuilder, ChunkProver, ChunkingError, SuppliedRecords,
};
use crate::{commitment::BitsCommitmentProver, prover::ProvingBackend};

const BLOCK_ROWS: usize = 1 << 12;
const WINDOW_ROWS: usize = 256 * BLOCK_ROWS;

#[derive(Default)]
struct WordBoundary {
    first_read: Option<(usize, u64)>,
    last_write: Option<u64>,
}

impl WordBoundary {
    fn read(&mut self, cycle: usize, value: u64) -> Result<(), ChunkingError> {
        let expected = self.last_write.or(self.first_read.map(|(_, old)| old));
        match expected {
            Some(expected) if expected != value => Err(ChunkingError::PortEvent { cycle }),
            Some(_) => Ok(()),
            None => {
                self.first_read = Some((cycle, value));
                Ok(())
            }
        }
    }
}

impl<S: BitsCommitmentProver> ChunkBuilder<'_, S> {
    /// Attaches the entire execution's records in trace order before ingesting
    /// facts. Port calls and straddles are queued separately.
    pub fn with_supplied_records(mut self, records: ExecutionRecords) -> Self {
        self.assembly.supplied_records = Some(records.into());
        self
    }

    /// Attaches tracer records and their captured Xgf128 register words before ingesting facts.
    pub fn with_captured_records(
        mut self,
        records: ExecutionRecords,
        pairs: Vec<GfPairWords>,
    ) -> Self {
        self.assembly.supplied_records = Some(SuppliedRecords::from(records).with_pairs(pairs));
        self
    }

    /// Validates the PC chain and queued port events of a supplied execution
    /// with Zicclsm or memory calls. Witness construction checks scalar facts.
    pub fn with_validated_trace(self, facts: &[CycleFacts]) -> Result<Self, ChunkingError> {
        self.validate_supplied(facts, self.cut.queued_ports())?;
        Ok(self)
    }

    /// Validates sidecars supplied separately. Queue them before pushing facts.
    pub fn with_validated_trace_and_ports(
        self,
        facts: &[CycleFacts],
        calls: &[PortCycle],
        straddles: &[StraddleCycle],
    ) -> Result<Self, ChunkingError> {
        let ports = PortEvent::merge(calls, straddles).collect();
        self.validate_supplied(facts, &ports)?;
        Ok(self)
    }

    fn validate_supplied(
        &self,
        facts: &[CycleFacts],
        ports: &VecDeque<PortEvent>,
    ) -> Result<(), ChunkingError> {
        let bytecode = self.assembly.preprocessing.bytecode();
        let configuration = bytecode.configuration();
        if !(configuration.zicclsm() || configuration.port_calls()) {
            return Ok(());
        }
        if !self.cut.is_fresh()
            || ports
                .back()
                .is_some_and(|port| port.adapted_cycle() >= facts.len())
            || ports
                .iter()
                .zip(ports.iter().skip(1))
                .any(|(left, right)| left.adapted_cycle() >= right.adapted_cycle())
        {
            return Err(ChunkingError::Dimension);
        }
        let entry_pc = self.assembly.entry_pc;
        let io = &self.assembly.statement.device.memory_layout;
        // PortRam::at reports malformed ranges in row order.
        let port_read_words: HashSet<_> = ports
            .iter()
            .flat_map(PortEvent::words)
            .filter_map(|words| port_range(io, words).ok())
            .flat_map(|(start, end)| start..end)
            .map(|word| word as u64)
            .collect();
        let check_block = |start: usize, rows: &[CycleFacts]| {
            let first = ports.partition_point(|port| port.adapted_cycle() < start);
            let mut events = ports.range(first..).peekable();
            let mut ram = HashMap::<u64, WordBoundary>::new();
            let mut pc = start
                .checked_sub(1)
                .and_then(|prev| facts.get(prev))
                .map_or(entry_pc, |fact| fact.next_pc);
            for (offset, fact) in rows.iter().enumerate() {
                let cycle = start + offset;
                if bytecode.index_of_pc(pc) != Some(fact.bytecode_index as usize) {
                    return Err(ChunkingError::Dimension);
                }
                pc = fact.next_pc;
                let event = events.next_if(|port| port.adapted_cycle() == cycle);
                let access = PortRam::at(event, cycle, fact, io, bytecode)?;
                if event.is_some() {
                    for (word, old, _) in access.lanes() {
                        ram.entry(word).or_default().read(cycle, old)?;
                    }
                    for (word, old, delta) in access.lanes() {
                        if let Some(delta) = delta {
                            ram.entry(word).or_default().last_write = Some(old ^ delta);
                        }
                    }
                } else if configuration.port_calls()
                    && bytecode
                        .rows()
                        .get(fact.bytecode_index as usize)
                        .is_some_and(|row| row.call.is_some())
                {
                    return Err(ChunkingError::MissingPort { cycle });
                } else if port_read_words.contains(&fact.ram_word_index)
                    && bytecode
                        .rows()
                        .get(fact.bytecode_index as usize)
                        .and_then(|row| row.variant)
                        .is_some_and(Variant::is_store)
                {
                    ram.entry(fact.ram_word_index).or_default().last_write =
                        Some(fact.ram_post_value);
                }
            }
            Ok(ram)
        };
        // Merge block summaries in trace order, retaining writes across windows.
        let mut writes = HashMap::new();
        let initial = &self.assembly.initial_ram;
        for (window, rows) in facts.chunks(WINDOW_ROWS).enumerate() {
            let start = window * WINDOW_ROWS;
            let blocks: Vec<_> = rows
                .par_chunks(BLOCK_ROWS)
                .enumerate()
                .map(|(block, rows)| check_block(start + block * BLOCK_ROWS, rows))
                .collect();
            for block in blocks {
                let mut invalid = None::<usize>;
                for (word, boundary) in block? {
                    if let Some((cycle, old)) = boundary.first_read {
                        let expected = writes.get(&word).copied().unwrap_or_else(|| {
                            initial
                                .binary_search_by_key(&word, |&(index, _)| index)
                                .ok()
                                .and_then(|index| initial.get(index))
                                .map_or(0, |&(_, value)| value)
                        });
                        if old != expected {
                            invalid = Some(invalid.map_or(cycle, |prior| prior.min(cycle)));
                        }
                    }
                    if let Some(new) = boundary.last_write {
                        let _ = writes.insert(word, new);
                    }
                }
                if let Some(cycle) = invalid {
                    return Err(ChunkingError::PortEvent { cycle });
                }
            }
        }
        let final_pc = facts.last().map_or(entry_pc, |fact| fact.next_pc);
        // The terminal proof binds the halt kind to the public panic bit.
        if !(HaltSuccessor::ends_at(bytecode, final_pc, false)
            || HaltSuccessor::ends_at(bytecode, final_pc, true))
        {
            return Err(BinaryJoltVerifierError::FinalPcNotHalt { final_pc }.into());
        }
        Ok(())
    }
}

impl<S: BitsCommitmentProver, B: ProvingBackend> ChunkProver<'_, S, B> {
    /// Validates a supplied execution with Zicclsm or memory calls.
    pub fn with_validated_trace(mut self, facts: &[CycleFacts]) -> Result<Self, ChunkingError> {
        self.builder = self.builder.with_validated_trace(facts)?;
        Ok(self)
    }

    /// Validates sidecars supplied separately. Queue them before pushing facts.
    pub fn with_validated_trace_and_ports(
        mut self,
        facts: &[CycleFacts],
        calls: &[PortCycle],
        straddles: &[StraddleCycle],
    ) -> Result<Self, ChunkingError> {
        self.builder = self
            .builder
            .with_validated_trace_and_ports(facts, calls, straddles)?;
        Ok(self)
    }
}
