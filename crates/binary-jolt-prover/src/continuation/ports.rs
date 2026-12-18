use binary_jolt_arith::TraceExponent;
use binary_jolt_isa::Stride;
use std::{borrow::Cow, mem, sync::Arc};

use binary_jolt_arith::{CycleFacts, Layout, PortBytecode};
use binary_jolt_isa::PortCycle;
use binary_jolt_kernels::memory::RamPortEvents;
use binary_jolt_pcs::snapshot::Snapshot;
use binary_jolt_verifier::{
    continuation::{fixture_image_end, Continuation},
    snapshot::SnapshotIdentity,
    statement::Statement,
};
use common::constants::RAM_START_ADDRESS;

use super::budget::{exclusive_extent, ram_minimum, select_ram};
use super::{commit_host, replay_chunk, AdmittedCut, ChunkAssembler, ChunkEnd, ChunkingError};
use crate::{
    commitment::transparent::TransparentBits, error::BinaryJoltProverError, key::StaticBytecode,
    plane::BinaryJoltWitness,
};
use {
    crate::{
        plane::{DigitWord, TraceRef},
        state::BinaryProofState,
    },
    jolt_field::F128,
    jolt_kernels::KernelError,
};

#[cfg(not(target_os = "zkvm"))]
mod straddle;
pub use straddle::StraddlePort;

/// Proof state for the batches of one port fixture chunk that read no router
/// shape. The fixture's private configuration has no lane routes, so the state
/// holds none.
pub fn port_fixture_state<D: DigitWord>(
    trace: TraceRef<'_, D>,
) -> Result<BinaryProofState<D>, KernelError<F128>> {
    BinaryProofState::with_router_shapes(trace, Vec::new().into(), None)
}

/// Replays a checked, ordered port trace with its sparse public input and image.
/// `straddles` are the fused straddles of `facts` in cycle order.
#[expect(
    clippy::too_many_arguments,
    reason = "a fixture trace's four parallel inputs"
)]
pub fn assemble_port_fixture(
    bytecode: &PortBytecode,
    statement: &Statement,
    log_T: TraceExponent,
    entry_pc: u64,
    initial_ram: &[(u64, u64)],
    mut facts: &[CycleFacts],
    mut ports: &[PortCycle],
    mut straddles: &[StraddlePort],
    chunk_rows: &[usize],
    ram_exponents: Option<&[u8]>,
) -> Result<Vec<(AdmittedCut, BinaryJoltWitness, Option<Snapshot>)>, ChunkingError> {
    type Assembly = ChunkAssembler<'static, TransparentBits>;
    let code = StaticBytecode::new(Arc::new(bytecode.bytecode().clone()))
        .map_err(|_| ChunkingError::Dimension)?;
    let bytecode = code.bytecode();
    let (configuration, log_K) = (bytecode.configuration(), bytecode.log_K());
    let io = &statement.device.memory_layout;
    let lowest = io.get_lowest_address();
    if log_T.get() == 0 {
        return Err(ChunkingError::Dimension);
    }
    let cycles = log_T.cycles();
    if statement.continuation.is_some()
        || chunk_rows.is_empty()
        || ram_exponents.is_some_and(|sizes| sizes.len() != chunk_rows.len())
        || lowest != bytecode.lowest_address()
    {
        return Err(ChunkingError::UnsupportedExecution);
    }
    if chunk_rows.len() > 1 {
        let pad = bytecode.pad_index().is_some();
        Continuation::check_admission(configuration, pad, log_T.get(), 5)?;
    }
    let io_end = io
        .remapped_word_address(io.io_end)
        .map_err(BinaryJoltProverError::from)?;
    let image_base = io
        .remapped_word_address(RAM_START_ADDRESS)
        .map_err(BinaryJoltProverError::from)?;
    let image = &initial_ram[initial_ram.partition_point(|&(word, _)| word < image_base)..];
    let image_end =
        fixture_image_end(bytecode, image, image_base).ok_or(ChunkingError::Dimension)?;
    let public_words = io_end.max(image_end);
    let mut ram = initial_ram.to_vec();
    let mut registers = vec![0; configuration.register_count()];
    let (mut entry, mut snapshot, mut start) = (entry_pc, None, 0_usize);
    let mut chunks = Vec::new();
    for (index, &len) in chunk_rows.iter().enumerate() {
        let terminal = index + 1 == chunk_rows.len();
        let (real, rest) = facts
            .split_at_checked(len)
            .filter(|_| len <= cycles && (terminal || len != 0))
            .ok_or(ChunkingError::Dimension)?;
        let end = start + len;
        let (calls, remaining) = ports.split_at(ports.partition_point(|call| call.cycle < end));
        let (fused, later) = straddles.split_at(straddles.partition_point(|s| s.cycle < end));
        let pc_out = real.last().map_or(entry, |fact| fact.next_pc);
        if !terminal && (!Stride::FULL.is_text_pc(pc_out) || !Stride::FULL.is_text_pc(entry)) {
            return Err(ChunkingError::UnsupportedExecution);
        }
        let (mut cut, events) = AdmittedCut::port_fixture(real, io, start, calls)?;
        let (events, fused) = straddle::merge(events, fused, io, start)?;
        cut.include_ram_words(fused);
        let high = exclusive_extent(ram.last().map(|word| word.0));
        let extents = [public_words, high, cut.accessed_ram_words()];
        let minimum = ram_minimum(
            configuration,
            extents,
            snapshot.iter().map(SnapshotIdentity::n),
        )?;
        let pinned = ram_exponents.map(|sizes| sizes[index]);
        let log_K_ram = select_ram(index, pinned, minimum, terminal)?;
        let layout = Layout::new_with_configuration(log_K, log_K_ram.into(), lowest, configuration)
            .map_err(BinaryJoltProverError::from)?;
        let events = RamPortEvents::new(cycles, 1 << log_K_ram, events)
            .map_err(BinaryJoltProverError::from)?;
        let ending = if terminal {
            ChunkEnd::Terminal(None)
        } else {
            ChunkEnd::Cut
        };
        let padding = (len < cycles)
            .then(|| super::padding_fact(bytecode, ending, pc_out))
            .transpose()?;
        let witness = replay_chunk(
            layout,
            code.clone(),
            &mut Cow::Borrowed(real),
            (cycles, padding),
            mem::take(&mut ram),
            registers,
            events,
            None,
        )?;
        let outgoing = if terminal {
            None
        } else {
            ram = Assembly::sparse_image(&witness);
            let (identity, output) = commit_host(&witness, &ram)?;
            snapshot = Some(identity);
            Some(output)
        };
        registers = witness.final_registers().to_vec();
        (entry, start, facts, ports, straddles) = (pc_out, end, rest, remaining, later);
        chunks.push((cut, witness, outgoing));
    }
    if !facts.is_empty() || !ports.is_empty() || !straddles.is_empty() {
        return Err(ChunkingError::Dimension);
    }
    Ok(chunks)
}
