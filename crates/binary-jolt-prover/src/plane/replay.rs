//! Chunk transition summaries, boundary prefix and authoritative local replay.

use super::{
    BinaryJoltWitness, CommittedBits, CycleWords, DigitWord, HostColumns, PendingWitness,
    PrecompileCycles, Witness, WitnessId, WitnessTrace,
};
use crate::error::{BinaryJoltProverError, FactField, PrecompileReplayError, PrecompileStream};
use crate::key::StaticBytecode;
use binary_jolt_arith::decode::SourceParts;
use binary_jolt_arith::{
    BitsBuilder, BitsRow, Bytecode, BytecodeRow, Configuration, CycleFacts, Layout, Mode, Variant,
};
use binary_jolt_isa::GfPairWords;
use binary_jolt_kernels::memory::ports::{RamPortEvents, RamPortWord};
use binary_jolt_kernels::par::CycleChunks;
use binary_jolt_kernels::source::layout::{PackedFields, TraceLayout};
use binary_jolt_kernels::source::trace::{HostTraceColumns, TraceColumnsMut};
use binary_jolt_kernels::BinaryJoltKernelError;
use rayon::prelude::{
    IndexedParallelIterator, IntoParallelIterator, IntoParallelRefMutIterator, ParallelIterator,
    ParallelSlice, ParallelSliceMut,
};
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::Arc;

mod advice;
pub(super) use advice::RetainedIntegerRecords;
use advice::{Advice, AdviceBuckets, ReplayOutput};
mod incremental;
mod orchestration;
mod table;
pub use incremental::{IncrementalReplay, IncrementalReplayError};
use table::{
    eval_gf_pair, fact_operand_mismatch, EncodedFact, FactEntry, FactOp, FactTable,
    FLAG_HAS_ACCESS, FLAG_HAS_GF_MODE, FLAG_HAS_PRECOMPILE_POS, FLAG_IS_STORE, FLAG_OP_RD,
    FLAG_OP_RS1, FLAG_OP_RS2, FLAG_ROW_PAIR,
};

#[derive(Default)]
struct RamHasher(u64);
impl Hasher for RamHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = (self.0 ^ u64::from(byte)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
    }
    fn write_u64(&mut self, value: u64) {
        self.0 = value.wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(32);
    }
}

type ReplayRegisters = [u64; Configuration::RV64I.register_count()];

struct ReplayState<'b> {
    registers: ReplayRegisters,
    ram_zero: u64,
    ram: HashMap<u64, u64, BuildHasherDefault<RamHasher>>,
    counts: [u64; Variant::SELECTOR_ROWS],
    start: usize,
    first_pc: Option<u64>,
    all_stalls: bool,
    next_pc: u64,
    integer_advice: AdviceBuckets<'b>,
    precompile_cycles: PrecompileCycles,
}
impl ReplayState<'_> {
    fn new(next_pc: u64, start: usize) -> Self {
        Self {
            registers: ReplayRegisters::default(),
            ram_zero: 0,
            ram: HashMap::default(),
            counts: [0; Variant::SELECTOR_ROWS],
            start,
            first_pc: None,
            all_stalls: false,
            next_pc,
            integer_advice: Default::default(),
            precompile_cycles: PrecompileCycles::default(),
        }
    }
}

#[derive(Clone, Copy)]
struct BitRows<'a> {
    bits: &'a [BitsRow],
    cycles: usize,
    start: usize,
}

struct DecodedCycle {
    index: u64,
    parts: SourceParts,
}

impl BitRows<'_> {
    #[inline]
    fn decode(
        &self,
        offset: usize,
        layout: &Layout,
    ) -> Result<DecodedCycle, BinaryJoltProverError> {
        let (index, parts) = SourceParts::from_checked_bits(layout, |sheet| {
            &self.bits[sheet * self.cycles + self.start + offset]
        })
        .map_err(|error| BinaryJoltProverError::MultipleIndicators {
            cycle: offset,
            start: error.start,
        })?;
        Ok(DecodedCycle { index, parts })
    }
}

enum NativeTarget {
    Register(u8),
    Ram(u64),
}

struct ReplayCycle;

impl ReplayCycle {
    #[inline(always)]
    fn ram_index(has_access: bool, ram_word_index: u64) -> u64 {
        if has_access {
            ram_word_index
        } else {
            0
        }
    }
}

impl NativeTarget {
    #[inline(always)]
    fn for_row(row: &BytecodeRow, variant: Variant, ram_index: u64) -> Self {
        if variant.is_store() {
            Self::Ram(ram_index)
        } else {
            Self::Register(row.rd)
        }
    }
}

struct ReplayEffects<'a> {
    native: NativeTarget,
    inc: u64,
    ports: &'a [RamPortWord],
}
impl ReplayEffects<'_> {
    #[inline]
    fn validate(
        &self,
        cycle: usize,
        memory: &impl ReplayMemory,
        state: &ReplayState,
    ) -> Result<(), BinaryJoltProverError> {
        if !self.ports.is_empty() && matches!(self.native, NativeTarget::Ram(_)) && self.inc != 0 {
            return Err(BinaryJoltProverError::RamPortNativeStore {
                cycle,
                increment: self.inc,
            });
        }
        for port in self.ports {
            let expected = memory.read(state, port.address as u64)?;
            if let Some(found) = port.access.old() {
                if found != expected {
                    return Err(BinaryJoltProverError::RamPortPreValue {
                        cycle,
                        id: port.id,
                        expected,
                        found,
                    });
                }
            }
        }
        Ok(())
    }

    #[inline(always)]
    fn apply<M: ReplayMemory>(
        self,
        registers: &mut ReplayRegisters,
        memory: &mut M,
        state: &mut ReplayState,
        pair: Option<&GfPairWords>,
    ) -> Result<(), BinaryJoltProverError> {
        match self.native {
            NativeTarget::Ram(index) => *memory.cell(state, index)? ^= self.inc,
            NativeTarget::Register(rd) => {
                let mut write = |register: u8, delta| {
                    let word = registers
                        .get_mut(usize::from(register))
                        .ok_or(BinaryJoltProverError::Register { register })?;
                    *word ^= delta;
                    Ok::<_, BinaryJoltProverError>(())
                };
                write(rd, self.inc)?;
                if let Some(pair) = pair {
                    write(rd ^ 1, pair.high_increment())?;
                }
            }
        }
        for port in self.ports {
            if let Some(delta) = port.access.delta() {
                *memory.cell(state, port.address as u64)? ^= delta;
            }
        }
        Ok(())
    }

    #[inline]
    fn summarize(
        self,
        ram_index: u64,
        registers: &mut ReplayRegisters,
        state: &mut ReplayState,
        pair: Option<&GfPairWords>,
    ) -> Result<(), BinaryJoltProverError> {
        // Read-only addresses need their initial value in the chunk prefix too.
        if matches!(self.native, NativeTarget::Register(_)) && ram_index != 0 {
            let _ = state.ram.entry(ram_index).or_insert(0);
        }
        for port in self.ports {
            if port.access.delta().is_none() && port.address != 0 {
                let _ = state.ram.entry(port.address as u64).or_insert(0);
            }
        }
        self.apply(registers, &mut SummaryMemory, state, pair)
    }
}

trait ReplayMemory {
    const CHUNKED: bool;
    fn read(&self, state: &ReplayState, index: u64) -> Result<u64, BinaryJoltProverError>;
    fn cell<'s>(
        &'s mut self,
        state: &'s mut ReplayState,
        index: u64,
    ) -> Result<&'s mut u64, BinaryJoltProverError>;
}
impl ReplayMemory for &mut [u64] {
    const CHUNKED: bool = false;
    #[inline]
    fn read(&self, _state: &ReplayState, index: u64) -> Result<u64, BinaryJoltProverError> {
        usize::try_from(index)
            .ok()
            .and_then(|index| self.get(index))
            .copied()
            .ok_or(BinaryJoltProverError::InitialRam { index })
    }
    #[inline]
    fn cell<'s>(
        &'s mut self,
        _state: &'s mut ReplayState,
        index: u64,
    ) -> Result<&'s mut u64, BinaryJoltProverError> {
        usize::try_from(index)
            .ok()
            .and_then(|index| self.get_mut(index))
            .ok_or(BinaryJoltProverError::InitialRam { index })
    }
}
struct ChunkMemory;
impl ReplayMemory for ChunkMemory {
    const CHUNKED: bool = true;
    #[inline]
    fn read(&self, state: &ReplayState, index: u64) -> Result<u64, BinaryJoltProverError> {
        if index == 0 {
            Ok(state.ram_zero)
        } else {
            state
                .ram
                .get(&index)
                .copied()
                .ok_or(BinaryJoltProverError::InitialRam { index })
        }
    }
    #[inline]
    fn cell<'s>(
        &'s mut self,
        state: &'s mut ReplayState,
        index: u64,
    ) -> Result<&'s mut u64, BinaryJoltProverError> {
        if index == 0 {
            Ok(&mut state.ram_zero)
        } else {
            state
                .ram
                .get_mut(&index)
                .ok_or(BinaryJoltProverError::InitialRam { index })
        }
    }
}
struct SummaryMemory;
impl ReplayMemory for SummaryMemory {
    const CHUNKED: bool = true;
    #[inline]
    fn read(&self, state: &ReplayState, index: u64) -> Result<u64, BinaryJoltProverError> {
        ChunkMemory.read(state, index)
    }
    #[inline]
    fn cell<'s>(
        &'s mut self,
        state: &'s mut ReplayState,
        index: u64,
    ) -> Result<&'s mut u64, BinaryJoltProverError> {
        if index == 0 {
            Ok(&mut state.ram_zero)
        } else {
            Ok(state.ram.entry(index).or_insert(0))
        }
    }
}
struct GeneratedColumns<'a, 'c, D: DigitWord, const SHEETS: usize> {
    columns: &'a mut TraceColumnsMut<'c, D>,
    bits: [&'a mut [BitsRow]; SHEETS],
}

impl<D: DigitWord, const SHEETS: usize> ReplayDestination<D, [BitsRow; SHEETS]>
    for GeneratedColumns<'_, '_, D, SHEETS>
{
    fn cycles(&self) -> usize {
        self.columns.cycles()
    }

    #[inline]
    fn emit(
        &mut self,
        offset: usize,
        row: ReplayRow<D, [BitsRow; SHEETS]>,
    ) -> Result<(), BinaryJoltProverError> {
        self.columns.write(offset, row.words, row.digits);
        for (sheet, bits) in self.bits.iter_mut().zip(row.bits) {
            sheet[offset] = bits;
        }
        Ok(())
    }
}

struct ReplayContext<'a, D: DigitWord> {
    layout: &'a Layout,
    bytecode: &'a Bytecode,
    bytecode_rows: &'a [BytecodeRow],
    has_pad_index: bool,
    fields: PackedFields<'a, D>,
    ram_ports: &'a RamPortEvents,
    gf_pairs: Option<&'a [GfPairWords]>,
}

impl<'a, D: DigitWord> ReplayContext<'a, D> {
    pub(super) fn new(
        layout: &'a Layout,
        bytecode: &'a Bytecode,
        fields: PackedFields<'a, D>,
        ram_ports: &'a RamPortEvents,
        gf_pairs: Option<&'a [GfPairWords]>,
    ) -> Self {
        Self {
            layout,
            bytecode,
            bytecode_rows: bytecode.rows(),
            has_pad_index: bytecode.pad_index().is_some(),
            fields,
            ram_ports,
            gf_pairs,
        }
    }
}

#[derive(Clone, Copy)]
struct ReplayRow<D: DigitWord, C> {
    words: [u64; TraceLayout::TRACE_WORDS],
    digits: D,
    bits: C,
    semantic_next: bool,
}

/// `run` emits each offset once, in order, after its successor PC is known.
/// Generated Bits travel with their replay words and digits; retained Bits are never rewritten.
/// Emitted rows are owned values: a destination never needs to permit a patch.
/// A destination error ends replay; partially updated replay state is discarded.
trait ReplayDestination<D: DigitWord, C> {
    fn cycles(&self) -> usize;

    fn emit(&mut self, offset: usize, row: ReplayRow<D, C>) -> Result<(), BinaryJoltProverError>;
}

impl<D: DigitWord> ReplayDestination<D, ()> for TraceColumnsMut<'_, D> {
    fn cycles(&self) -> usize {
        self.cycles()
    }

    #[inline]
    fn emit(&mut self, offset: usize, row: ReplayRow<D, ()>) -> Result<(), BinaryJoltProverError> {
        self.write(offset, row.words, row.digits);
        Ok(())
    }
}

impl<'a, D: DigitWord> ReplayContext<'a, D> {
    #[inline(always)]
    fn fetched(
        &self,
        index: u64,
        cycle: usize,
    ) -> Result<(&BytecodeRow, Variant), BinaryJoltProverError> {
        let row = usize::try_from(index)
            .ok()
            .and_then(|index| self.bytecode_rows.get(index))
            .ok_or(BinaryJoltProverError::InvalidBytecode { cycle, index })?;
        let variant = row
            .variant
            .ok_or(BinaryJoltProverError::InvalidBytecode { cycle, index })?;
        Ok((row, variant))
    }

    fn gf_row_error(cycle: usize) -> BinaryJoltProverError {
        PrecompileReplayError::Row {
            stream: PrecompileStream::Gf,
            cycle,
        }
        .into()
    }

    fn pair_cursor(
        &self,
        start: usize,
    ) -> impl FnMut(usize, bool) -> Result<Option<&'a GfPairWords>, BinaryJoltProverError> {
        let mut pairs = self.gf_pairs.map(|pairs| {
            pairs[pairs.partition_point(|pair| pair.cycle < start as u64)..]
                .iter()
                .peekable()
        });
        move |cycle, paired| {
            let Some(pairs) = &mut pairs else {
                return Ok(None);
            };
            let pair = pairs.next_if(|pair| pair.cycle == cycle as u64);
            if pair.is_some() != paired {
                return Err(Self::gf_row_error(cycle));
            }
            Ok(pair)
        }
    }

    fn summarize_bits<'b>(
        &self,
        bits: BitRows<'_>,
        start: usize,
        len: usize,
        final_pc: u64,
        ram_words: usize,
    ) -> ReplayState<'b> {
        let mut state = ReplayState::new(final_pc, start);
        let mut registers = state.registers;
        let mut port_cursor = self.ram_ports.cursor(start);
        let mut pair_cursor = self.pair_cursor(start);
        // Truncated or unchecked XOR summaries may corrupt later entry values;
        // those chunks cannot outrank the earlier fault returned by run.
        for cycle in start..start + len {
            let Ok(DecodedCycle { index, parts }) = bits.decode(cycle, self.layout) else {
                break;
            };
            let Ok((row, variant)) = self.fetched(index, cycle) else {
                break;
            };
            if cycle == start {
                state.first_pc = Some(row.pc);
            }
            let ram_index = parts.ram_index;
            if !usize::try_from(ram_index).is_ok_and(|index| index < ram_words) {
                break;
            }
            let Ok(pair) = pair_cursor(cycle, row.pair) else {
                break;
            };
            let effects = ReplayEffects {
                native: NativeTarget::for_row(row, variant, ram_index),
                inc: parts.inc,
                ports: port_cursor(cycle),
            };
            if effects
                .summarize(ram_index, &mut registers, &mut state, pair)
                .is_err()
            {
                break;
            }
        }
        state.registers = registers;
        state
    }

    fn summarize_facts<'b>(
        &self,
        table: &FactTable<D>,
        facts: &[CycleFacts],
        start: usize,
        len: usize,
        final_pc: u64,
        ram_words: usize,
    ) -> ReplayState<'b> {
        let entries = table.entries();
        let mut state = ReplayState::new(final_pc, start);
        let facts = &facts[start..start + len];
        // Only canonical terminal padding with no external effects has an
        // identity transition. Check the whole chunk before reusing one row.
        if facts[0].next_pc == final_pc
            && CycleFacts::stall(self.bytecode, final_pc) == Some(facts[0])
        {
            let mut ports = self.ram_ports.cursor(start);
            let no_pairs = self.gf_pairs.is_none_or(|pairs| {
                let first = pairs.partition_point(|pair| pair.cycle < start as u64);
                pairs
                    .get(first)
                    .is_none_or(|pair| pair.cycle >= (start + len) as u64)
            });
            if no_pairs
                && entries
                    .get(facts[0].bytecode_index as usize)
                    .and_then(Option::as_ref)
                    .is_some_and(|e| e.flags == 0 && matches!(e.op, FactOp::Plain))
                && facts
                    .iter()
                    .enumerate()
                    .all(|(i, fact)| *fact == facts[0] && ports(start + i).is_empty())
            {
                state.first_pc = Some(final_pc);
                state.all_stalls = true;
                return state;
            }
        }
        let mut registers = state.registers;
        let mut port_cursor = self.ram_ports.cursor(start);
        let mut pair_cursor = self.pair_cursor(start);
        let native_only = self.ram_ports.is_empty() && self.gf_pairs.is_none_or(<[_]>::is_empty);
        for (offset, fact) in facts.iter().enumerate() {
            let cycle = start + offset;
            let Some(entry) = entries
                .get(fact.bytecode_index as usize)
                .and_then(Option::as_ref)
            else {
                break;
            };
            if cycle == start {
                state.first_pc = Some(entry.pc);
            }
            if let FactOp::M(op) = entry.op {
                state.integer_advice[op as usize].count += 1;
            }
            let flags = entry.flags;
            if native_only && flags & (FLAG_HAS_ACCESS | FLAG_IS_STORE | FLAG_ROW_PAIR) == 0 {
                let Some(rd) = registers.get_mut(usize::from(entry.rd)) else {
                    break;
                };
                *rd ^= fact.rd_pre_value ^ fact.rd_post_value;
                continue;
            }
            let ram_index =
                ReplayCycle::ram_index(flags & FLAG_HAS_ACCESS != 0, fact.ram_word_index);
            if !usize::try_from(ram_index).is_ok_and(|index| index < ram_words) {
                break;
            }
            let is_store = flags & FLAG_IS_STORE != 0;
            let inc = if is_store {
                fact.ram_pre_value ^ fact.ram_post_value
            } else {
                fact.rd_pre_value ^ fact.rd_post_value
            };
            let Ok(pair) = pair_cursor(cycle, flags & FLAG_ROW_PAIR != 0) else {
                break;
            };
            let effects = ReplayEffects {
                native: if is_store {
                    NativeTarget::Ram(ram_index)
                } else {
                    NativeTarget::Register(entry.rd)
                },
                inc,
                ports: port_cursor(cycle),
            };
            if effects
                .summarize(ram_index, &mut registers, &mut state, pair)
                .is_err()
            {
                break;
            }
        }
        state.registers = registers;
        state
    }

    #[inline(never)]
    fn run_facts<M: ReplayMemory>(
        &self,
        table: &FactTable<D>,
        facts: &[CycleFacts],
        mut bits: Vec<&mut [BitsRow]>,
        output: &mut TraceColumnsMut<'_, D>,
        state: &mut ReplayState,
        memory: M,
    ) -> Result<(), BinaryJoltProverError> {
        let log_sheets = bits.len().max(1).ilog2() as usize;
        if bits.len() != 1 << self.layout.log_sheets() {
            return Err(BinaryJoltProverError::UnsupportedTraceWidth { log_sheets });
        }
        match bits.as_mut_slice() {
            [first] => self.run_facts_with_table::<1, M>(
                table,
                state.start,
                facts,
                &mut GeneratedColumns {
                    columns: output,
                    bits: [first],
                },
                state,
                memory,
            ),
            [first, second] => self.run_facts_with_table::<2, M>(
                table,
                state.start,
                facts,
                &mut GeneratedColumns {
                    columns: output,
                    bits: [first, second],
                },
                state,
                memory,
            ),
            _ => Err(BinaryJoltProverError::UnsupportedTraceWidth { log_sheets }),
        }
    }

    #[inline(never)]
    #[tracing::instrument(skip_all, name = "trace.replay_record_discovery", fields(rows = output.cycles()))]
    pub(super) fn run_facts_with_table<const SHEETS: usize, M: ReplayMemory>(
        &self,
        table: &FactTable<D>,
        start: usize,
        facts: &[CycleFacts],
        output: &mut impl ReplayDestination<D, [BitsRow; SHEETS]>,
        state: &mut ReplayState,
        mut memory: M,
    ) -> Result<(), BinaryJoltProverError> {
        let entries = table.entries();
        let mut registers = state.registers;
        let mut port_cursor = self.ram_ports.cursor(start);
        let mut pair_cursor = self.pair_cursor(start);
        let repeat = state.all_stalls && state.first_pc == Some(state.next_pc);
        let count = if repeat { 1 } else { output.cycles() };
        let mut fetch = |offset: usize| {
            let cycle = if M::CHUNKED { start + offset } else { offset };
            let index = facts[offset].bytecode_index as usize;
            let entry = entries.get(index).and_then(Option::as_ref).ok_or(
                BinaryJoltProverError::InvalidBytecode {
                    cycle,
                    index: index as u64,
                },
            )?;
            let captured = pair_cursor(cycle, entry.flags & FLAG_ROW_PAIR != 0)?;
            Ok::<_, BinaryJoltProverError>((cycle, index, entry, captured))
        };
        if count == 0 {
            return Ok(());
        }
        let mut fetched = fetch(0)?;
        for (offset, fact) in facts[..count].iter().enumerate() {
            let (cycle, index, entry, captured) = fetched;
            let mut row = Self::build_fact_row::<SHEETS, M>(
                table,
                self.bytecode_rows,
                self.has_pad_index,
                (index, entry),
                fact,
                (cycle, port_cursor(cycle), captured),
                &mut registers,
                state,
                &mut memory,
            )?;
            if offset + 1 < count {
                fetched = fetch(offset + 1)?;
                if !row.semantic_next {
                    row.words[TraceLayout::next_pc()] = fetched.2.pc;
                }
            }
            output.emit(offset, row)?;
            if repeat {
                state.counts[usize::from(entry.selector)] += (output.cycles() - 1) as u64;
                for i in 1..output.cycles() {
                    output.emit(i, row)?;
                }
            }
        }
        if !state.integer_advice.iter().all(|bucket| bucket.is_empty()) {
            return Err(BinaryJoltProverError::OutputLayoutMismatch);
        }
        state.registers = registers;
        Ok(())
    }

    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "precomputed bytecode entry and cycle metadata avoid redundant table lookups"
    )]
    pub(super) fn build_fact_row<const SHEETS: usize, M: ReplayMemory>(
        table: &FactTable<D>,
        bytecode_rows: &[BytecodeRow],
        has_pad_index: bool,
        (index, entry): (usize, &FactEntry<D>),
        fact: &CycleFacts,
        (cycle, ports, captured): (usize, &[RamPortWord], Option<&GfPairWords>),
        registers: &mut ReplayRegisters,
        state: &mut ReplayState,
        memory: &mut M,
    ) -> Result<ReplayRow<D, [BitsRow; SHEETS]>, BinaryJoltProverError> {
        let read = |register: u8| {
            registers
                .get(usize::from(register))
                .copied()
                .ok_or(BinaryJoltProverError::Register { register })
        };
        let rs1_value = read(entry.rs1)?;
        let rs2_value = read(entry.rs2)?;
        let rd_pre_value = read(entry.rd)?;
        let flags = entry.flags;
        let mismatches = (u8::from(rs1_value != fact.rs1_value) * FLAG_OP_RS1)
            | (u8::from(rs2_value != fact.rs2_value) * FLAG_OP_RS2)
            | (u8::from(rd_pre_value != fact.rd_pre_value) * FLAG_OP_RD);
        if flags & mismatches != 0 {
            return Err(fact_operand_mismatch(
                cycle,
                flags,
                rs1_value,
                rs2_value,
                rd_pre_value,
                fact,
            ));
        }
        let has_access = flags & FLAG_HAS_ACCESS != 0;
        let ram_index = ReplayCycle::ram_index(has_access, fact.ram_word_index);
        let ram_read_value = memory.read(state, ram_index)?;
        if has_access && ram_read_value != fact.ram_pre_value {
            return Err(BinaryJoltProverError::FactMismatch {
                cycle,
                field: FactField::RamPreValue,
                expected: ram_read_value,
                found: fact.ram_pre_value,
            });
        }
        let EncodedFact {
            inc,
            digits,
            bits,
            integer_advice,
        } = table.encode_fact::<SHEETS>(cycle, index, entry, fact)?;
        let word = CycleWords {
            rs1_value,
            rs2_value,
            rd_pre_value,
            ram_read_value,
            next_pc: if has_pad_index {
                fact.next_pc
            } else {
                state.next_pc
            },
        };
        let output = ReplayRow {
            semantic_next: has_pad_index,
            words: word.columns(inc),
            digits,
            bits,
        };
        let effects = ReplayEffects {
            native: if flags & FLAG_IS_STORE != 0 {
                NativeTarget::Ram(ram_index)
            } else {
                NativeTarget::Register(entry.rd)
            },
            inc,
            ports,
        };
        if !ports.is_empty() {
            effects.validate(cycle, memory, state)?;
        }
        let gf = if flags & FLAG_HAS_GF_MODE != 0 {
            eval_gf_pair(
                &bytecode_rows[index],
                cycle,
                &word,
                registers,
                captured.copied(),
            )?
        } else {
            None
        };
        effects.apply(registers, memory, state, gf.as_ref())?;
        if let Some(words) = gf {
            state.precompile_cycles.record_gf_words(words);
        }
        if let Some((opcode, advice)) = integer_advice {
            state.integer_advice[opcode as usize].push(cycle, advice)?;
        }
        state.counts[usize::from(entry.selector)] += 1;
        if flags & FLAG_HAS_PRECOMPILE_POS != 0 {
            state.precompile_cycles.record(cycle, &bytecode_rows[index]);
        }
        Ok(output)
    }

    // Inlining this loop into representation dispatch increases serial construction cost.
    #[inline(never)]
    #[tracing::instrument(skip_all, name = "trace.replay_record_discovery", fields(rows = output.cycles()))]
    fn run_bits<M: ReplayMemory>(
        &self,
        start: usize,
        input: BitRows<'_>,
        output: &mut impl ReplayDestination<D, ()>,
        state: &mut ReplayState,
        mut memory: M,
    ) -> Result<(), BinaryJoltProverError> {
        let _ = BitsBuilder::new(self.layout, self.bytecode)?;
        let mut registers = state.registers;
        let mut port_cursor = self.ram_ports.cursor(start);
        let mut pending: Option<(usize, ReplayRow<D, ()>)> = None;
        let mut pair_cursor = self.pair_cursor(start);
        for offset in 0..output.cycles() {
            let cycle = if M::CHUNKED { start + offset } else { offset };
            let DecodedCycle { index, parts } =
                input
                    .decode(offset, self.layout)
                    .map_err(|error| match error {
                        BinaryJoltProverError::MultipleIndicators { start, .. } => {
                            BinaryJoltProverError::MultipleIndicators { cycle, start }
                        }
                        error => error,
                    })?;
            let (row, variant) = self.fetched(index, cycle)?;
            let captured = pair_cursor(cycle, row.pair)?;
            if let Some((previous, mut ready)) = pending.take() {
                if !ready.semantic_next {
                    ready.words[TraceLayout::next_pc()] = row.pc;
                }
                output.emit(previous, ready)?;
            }
            pending = Some((
                offset,
                self.build_row(
                    parts,
                    (index, row, variant),
                    (cycle, port_cursor(cycle), captured),
                    &mut registers,
                    state,
                    &mut memory,
                )?,
            ));
        }
        if let Some((offset, row)) = pending {
            output.emit(offset, row)?;
        }
        state.registers = registers;
        Ok(())
    }

    fn build_row<M: ReplayMemory>(
        &self,
        parts: SourceParts,
        (index, row, variant): (u64, &BytecodeRow, Variant),
        (cycle, ports, captured): (usize, &[RamPortWord], Option<&GfPairWords>),
        registers: &mut ReplayRegisters,
        state: &mut ReplayState,
        memory: &mut M,
    ) -> Result<ReplayRow<D, ()>, BinaryJoltProverError> {
        let read = |register: u8| {
            registers
                .get(usize::from(register))
                .copied()
                .ok_or(BinaryJoltProverError::Register { register })
        };
        let mut word = CycleWords {
            rs1_value: read(row.rs1)?,
            rs2_value: read(row.rs2)?,
            rd_pre_value: read(row.rd)?,
            ram_read_value: 0,
            next_pc: state.next_pc,
        };
        let ram_index = parts.ram_index;
        word.ram_read_value = memory.read(state, ram_index)?;
        let output = ReplayRow {
            semantic_next: false,
            words: word.columns(parts.inc),
            digits: self
                .fields
                .packer()
                .pack(index, variant, &parts)
                .ok_or(BinaryJoltProverError::InvalidBytecode { cycle, index })?,
            bits: (),
        };
        let selector = self
            .layout
            .configuration()
            .selector(variant)
            .ok_or(BinaryJoltProverError::InvalidBytecode { cycle, index })?;
        let effects = ReplayEffects {
            native: NativeTarget::for_row(row, variant, ram_index),
            inc: parts.inc,
            ports,
        };
        if !ports.is_empty() {
            effects.validate(cycle, memory, state)?;
        }
        let gf = if matches!(row.mode, Some(Mode::Gf(_))) {
            eval_gf_pair(row, cycle, &word, registers, captured.copied())?
        } else {
            None
        };
        effects.apply(registers, memory, state, gf.as_ref())?;
        if let Some(words) = gf {
            state.precompile_cycles.record_gf_words(words);
        }
        state.counts[selector] += 1;
        state.precompile_cycles.record(cycle, row);
        Ok(output)
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "malformed fixtures fail their tests"
)]
mod tests;

#[cfg(test)]
#[path = "../replay_tests.rs"]
mod replay_tests;
