use super::BinaryJoltWitness;
use crate::continuation::{port_events, port_families, ChunkingError};
use crate::error::BinaryJoltProverError;
use crate::key::StaticBytecode;
use binary_jolt_arith::records::ExecutionRecords;
use binary_jolt_arith::{
    straddle::{StraddleCycle, WORDS},
    CycleFacts, Layout,
};
use binary_jolt_isa::{GfPairWords, PortCycle};
use binary_jolt_kernels::memory::ports::RamPortError;
use binary_jolt_kernels::memory::RamPortEvents;
use common::jolt_device::MemoryLayout;
use rayon::prelude::*;

impl BinaryJoltWitness {
    /// [`Self::from_facts`] with the port calls of `ports` and the fused
    /// Zicclsm `straddles`, each at its trace cycle in order: replay applies
    /// their RAM reads and writes, and proving builds the port family records
    /// from `ports`. `io` remaps their byte addresses to RAM words.
    pub fn from_facts_with_ports(
        layout: Layout,
        bytecode: StaticBytecode,
        facts: &[CycleFacts],
        initial_ram: Vec<(u64, u64)>,
        io: &MemoryLayout,
        ports: &[PortCycle],
        straddles: &[StraddleCycle],
    ) -> Result<Self, BinaryJoltProverError> {
        Self::from_facts_with_port_records(
            layout,
            bytecode,
            facts,
            initial_ram,
            io,
            ports,
            straddles,
            None,
        )
    }

    /// Replays a trace with its port facts and the records emitted by execution.
    #[expect(
        clippy::too_many_arguments,
        reason = "witness geometry, RAM, and source port streams"
    )]
    pub fn from_facts_with_port_records(
        layout: Layout,
        bytecode: StaticBytecode,
        facts: &[CycleFacts],
        initial_ram: Vec<(u64, u64)>,
        io: &MemoryLayout,
        ports: &[PortCycle],
        straddles: &[StraddleCycle],
        records: Option<ExecutionRecords>,
    ) -> Result<Self, BinaryJoltProverError> {
        Self::from_captured_facts(
            layout,
            bytecode,
            facts,
            initial_ram,
            io,
            ports,
            straddles,
            records,
            None,
        )
    }

    /// Replays source facts with the high register words captured alongside the port calls.
    #[expect(
        clippy::too_many_arguments,
        reason = "witness geometry, RAM, and source call streams"
    )]
    pub fn from_captured_facts(
        layout: Layout,
        bytecode: StaticBytecode,
        facts: &[CycleFacts],
        initial_ram: Vec<(u64, u64)>,
        io: &MemoryLayout,
        ports: &[PortCycle],
        straddles: &[StraddleCycle],
        records: Option<ExecutionRecords>,
        gf_pairs: Option<&[GfPairWords]>,
    ) -> Result<Self, BinaryJoltProverError> {
        let words = Self::ram_words(&layout)?;
        if let Some(straddle) = straddles.iter().find(|straddle| {
            straddle.words.pre_words.len() != WORDS
                || straddle.words.xor_deltas.is_some() != straddle.pair.kind.is_store()
        }) {
            return Err(RamPortError::Straddle {
                cycle: straddle.cycle,
            }
            .into());
        }
        let (_, events) =
            port_events(io, 0, port_families(ports, straddles)).map_err(|error| match error {
                ChunkingError::Prover(error) => error,
                _ => RamPortError::Shape.into(),
            })?;
        let events = if ports.is_empty() {
            RamPortEvents::new_straddles(facts.len(), words, events)?
        } else {
            RamPortEvents::new(facts.len(), words, events)?
        };
        let mut witness = Self::replay_facts_captured(
            layout,
            bytecode,
            facts,
            initial_ram,
            None,
            events,
            gf_pairs,
        )?;
        witness.port_calls = if ports.len() >= 4096 {
            // Each port owns its word vectors. Clone them in cycle order.
            ports.par_iter().cloned().collect::<Vec<_>>().into()
        } else {
            ports.into()
        };
        match records {
            Some(records) => Ok(witness.with_records(records)),
            None => witness.rebuild_records(),
        }
    }

    /// Port calls in trace order, with cycle indices local to this witness.
    pub fn port_calls(&self) -> &[PortCycle] {
        &self.port_calls
    }
}
