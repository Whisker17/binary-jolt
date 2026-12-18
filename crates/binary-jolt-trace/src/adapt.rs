use binary_jolt_arith::records::ExecutionRecords;
use binary_jolt_arith::{
    padded_len as padded_rows, Addon, BaseWords, BitsBuilder, Bytecode, BytecodeRow, Configuration,
    CycleFacts, LaneWitness, Layout, MemoryCall, Variant, LOG_T_MAX, WORD_BYTES,
};
#[cfg(feature = "emulator")]
use binary_jolt_isa::PortCounts;
use binary_jolt_isa::{
    GfPairWords, PortCycle, SecondWord, SourceExecutionError, SourceTraceError, SourceTraceRow,
};
#[cfg(not(target_os = "zkvm"))]
use binary_jolt_verifier::continuation::fixture_image_end;
use common::{constants::RAM_START_ADDRESS, jolt_device::MemoryLayout};
#[cfg(feature = "emulator")]
use jolt_program::execution::ExecutionDimensions;
#[cfg(not(target_os = "zkvm"))]
use jolt_program::execution::TraceError;
use jolt_riscv::RamAccess;
use rayon::iter::{
    plumbing::{Consumer, Folder, Reducer, UnindexedConsumer},
    IntoParallelIterator, ParallelExtend, ParallelIterator,
};
use std::error::Error as StdError;
use std::fmt::{Display, Formatter, Result as FmtResult};

#[cfg(feature = "emulator")]
use binary_jolt_tracer::{SourceChunk, SourceChunkSink};

use crate::{AdapterError, StallCause};

const CHUNK_ROWS: usize = 1 << 14;

/// Configurations converted one fact per source row.
pub(crate) const ORDINARY: [Configuration; 8] = [
    Configuration::RV64I,
    Configuration::RV64I.with(Addon::M),
    Configuration::RV64I.with(Addon::Zbc),
    Configuration::RV64I.with(Addon::M).with(Addon::Zbc),
    Configuration::RV64I.with(Addon::Xgf128),
    Configuration::RV64I.with(Addon::M).with(Addon::Xgf128),
    Configuration::RV64I.with(Addon::Zbc).with(Addon::Xgf128),
    Configuration::RV64I
        .with(Addon::M)
        .with(Addon::Zbc)
        .with(Addon::Xgf128),
];

/// Admits the ordinary configurations and their Zicclsm expansions to incremental tracing.
pub(crate) fn admit_incremental(configuration: Configuration) -> Result<(), AdapterError> {
    if ORDINARY.iter().any(|ordinary| {
        *ordinary == configuration || ordinary.with(Addon::Zicclsm) == configuration
    }) {
        Ok(())
    } else {
        Err(AdapterError::Configuration { configuration })
    }
}

#[cfg(feature = "emulator")]
mod ports;
mod slow;
pub use binary_jolt_arith::straddle::StraddleCycle;
#[cfg(feature = "emulator")]
pub(crate) use ports::trace_fused;
#[cfg(feature = "emulator")]
pub use ports::{adapt_with_keccak_records, IncrementalMemoryCallAdapter, MemoryCallBatch};
pub use slow::adapt_with_second_words;
pub(crate) use slow::SlowAdapter;

/// Admitted power-of-two cycle facts and the candidate RAM exponent.
#[derive(Debug)]
pub struct Execution {
    pub facts: Vec<CycleFacts>,
    /// Adapted rows before terminal padding.
    pub source_rows: usize,
    pub log_K_ram: u8,
    /// Misaligned source accesses, excluding handler accesses.
    pub unaligned_accesses: u64,
    /// Always zero in fused traces. Retained for trace consumers.
    pub slow_path_cycles: u64,
    /// Records emitted when the facts come from a recording tracer.
    pub precompile_records: Option<ExecutionRecords>,
    /// One port fact per Keccak or Xbigint call, at adapted cycle ordinals.
    pub ports: Vec<PortCycle>,
    /// High register words at Xgf128 calls, in cycle order.
    pub gf_pairs: Vec<GfPairWords>,
    /// One event per fused Zicclsm straddle, in cycle order.
    pub straddles: Vec<StraddleCycle>,
}

impl Execution {
    pub fn log_T(&self) -> u8 {
        self.facts.len().ilog2() as u8
    }

    pub fn final_pc(&self) -> u64 {
        self.facts.last().map_or(0, |fact| fact.next_pc)
    }
}

/// Converts each row with one indexed normalized-row load and no replay. The first
/// cycle must match the entry. Source indices name valid instructions in PC
/// order, as emitted for an ELF accepted by `preprocess`; indices must select
/// the same PC through `Bytecode::pc_at_index`. Rank construction stores the dense offsets and normalized ports of `decoded_rows`; the per-cycle pass reads no bytecode row.
/// With `zicclsm`, delegates to [`adapt_with_second_words`]. Access words must be at or above RAM and eight-byte aligned. Each
/// ordinary chunk of 2^14 rows returns the maximum accessed index and earliest error, with checks
/// ordered as entry, identity, RAM base and alignment within each cycle.
///
/// The candidate RAM exponent covers I/O, image and accesses and is at least
/// the selected configuration's register-domain exponent. The rows are the
/// run's real rows, which end before its halt; an empty trace is a halt at the
/// entry PC. A trace whose row count is not a power of two of at least two is
/// padded with [`CycleFacts::stall`] at the final PC, the successor of the last
/// row (the entry PC when there is none), checked once by the row system before
/// padding. Checks the unexpanded trace size before allocating ranks. Fact
/// sizing and allocation precede per-cycle checks, which in turn precede the
/// stall, layout and fixed-point checks. The facts vector is reserved at its
/// final size and each fact is written once, including padding.
pub fn adapt(
    bytecode: &Bytecode,
    image: &[(u64, u64)],
    memory_layout: &MemoryLayout,
    entry_pc: u64,
    rows: &[SourceTraceRow],
    second_words: &[SecondWord],
) -> Result<Execution, AdapterError> {
    let _ = TraceSizing::Single.padded_len(rows.len())?;
    if bytecode.configuration().zicclsm() || !second_words.is_empty() {
        return adapt_with_second_words(
            bytecode,
            image,
            memory_layout,
            entry_pc,
            rows,
            second_words,
        );
    }
    if bytecode.configuration().port_calls() {
        reject_unrecorded_calls(bytecode, rows, 0)?;
    }
    let mut adapter = Adapter::new(bytecode, image, memory_layout.clone(), entry_pc)?;
    adapter.convert(rows)?;
    adapter.into_execution()
}

/// Incremental `adapt` over consecutive row slices, which owns every rule of
/// `adapt`. Fact capacity grows to the padded length of the rows seen so far.
/// After the first per-cycle error, later rows are counted but not converted,
/// facts are dropped, and the earliest error is returned by `into_execution`.
pub(crate) struct Adapter<'a> {
    pass: Pass<'a>,
    image: &'a [(u64, u64)],
    memory_layout: MemoryLayout,
    rows: usize,
    max_index: u64,
    error: Option<(usize, AdapterError)>,
    facts: Vec<CycleFacts>,
    gf_pairs: Vec<GfPairWords>,
    sizing: TraceSizing,
    precompile_records: Option<ExecutionRecords>,
}

impl<'a> Adapter<'a> {
    pub(crate) fn new(
        bytecode: &'a Bytecode,
        image: &'a [(u64, u64)],
        memory_layout: MemoryLayout,
        entry_pc: u64,
    ) -> Result<Self, AdapterError> {
        Ok(Self {
            pass: Pass::new(bytecode, entry_pc)?,
            image,
            memory_layout,
            rows: 0,
            max_index: 0,
            error: None,
            facts: Vec::new(),
            gf_pairs: Vec::new(),
            sizing: TraceSizing::Single,
            precompile_records: None,
        })
    }

    /// Converts rows `self.rows..self.rows + rows.len()`. Only resource
    /// failures are returned here.
    pub(crate) fn convert(&mut self, rows: &[SourceTraceRow]) -> Result<(), AdapterError> {
        if rows.is_empty() {
            return Ok(());
        }
        let start = self.rows;
        self.rows = start
            .checked_add(rows.len())
            .ok_or(AdapterError::TraceTooLarge { rows: usize::MAX })?;
        if self.error.is_some() {
            return Ok(());
        }
        let count = self.sizing.padded_len(self.rows)?;
        if self.facts.capacity() < self.rows {
            self.facts
                .try_reserve_exact(count - self.facts.len())
                .map_err(|_| AdapterError::Allocation { facts: count })?;
        }
        let mut reduction = Reduction::default();
        self.facts.par_extend(FactPass {
            pass: &self.pass,
            rows,
            start,
            reduction: &mut reduction,
        });
        self.max_index = self.max_index.max(reduction.max_index);
        if reduction.error.is_some() {
            self.error = reduction.error;
            self.facts = Vec::new();
        }
        Ok(())
    }

    pub(crate) fn into_execution(self) -> Result<Execution, AdapterError> {
        if let Some((_, error)) = self.error {
            return Err(error);
        }
        let Self {
            pass,
            image,
            memory_layout,
            rows,
            max_index,
            mut facts,
            sizing,
            ..
        } = self;
        let last = facts.last().copied();
        let (summary, stall) = seal(&pass, image, &memory_layout, rows, max_index, last, sizing)?;
        if let Some(stall) = stall {
            let padding = summary.padded_rows - facts.len();
            if padding < CHUNK_ROWS {
                facts.resize(summary.padded_rows, stall);
            } else {
                facts.par_extend((0..padding).into_par_iter().map(|_| stall));
            }
        }
        Ok(Execution {
            facts,
            source_rows: summary.source_rows,
            log_K_ram: summary.log_K_ram,
            unaligned_accesses: 0,
            slow_path_cycles: 0,
            precompile_records: self.precompile_records,
            ports: Vec::new(),
            gf_pairs: self.gf_pairs,
            straddles: Vec::new(),
        })
    }
}

#[cfg(feature = "emulator")]
impl SourceChunkSink for Adapter<'_> {
    type Output = Execution;
    type Error = AdapterError;

    const RECORD_PRECOMPILES: bool = true;

    fn push_with_records(
        &mut self,
        chunk: SourceChunk,
        _: Option<(Vec<PortCycle>, PortCounts)>,
        records: ExecutionRecords,
    ) -> Result<(), AdapterError> {
        self.precompile_records
            .get_or_insert_with(ExecutionRecords::default)
            .append(records);
        self.push(chunk)
    }

    fn push(&mut self, chunk: SourceChunk) -> Result<(), AdapterError> {
        self.convert(&chunk.rows)?;
        self.gf_pairs.extend(chunk.gf_pairs);
        Ok(())
    }

    /// The row count is the adapter's own; `trace_into` pushes every row
    /// before `finish`, so it equals `dimensions.trace_length`.
    fn finish(self, _dimensions: ExecutionDimensions) -> Result<Execution, AdapterError> {
        self.into_execution()
    }
}

fn stall(bytecode: &Bytecode, rows: usize, final_pc: u64) -> Result<CycleFacts, AdapterError> {
    CycleFacts::stall(bytecode, final_pc).ok_or(AdapterError::NoStall {
        cycle: rows,
        pc: final_pc,
    })
}

fn seal(
    pass: &Pass<'_>,
    image: &[(u64, u64)],
    memory_layout: &MemoryLayout,
    rows: usize,
    max_index: u64,
    last: Option<CycleFacts>,
    sizing: TraceSizing,
) -> Result<(ExecutionSummary, Option<CycleFacts>), AdapterError> {
    let count = sizing.padded_len(rows)?;
    let bytecode = pass.bytecode;
    let final_pc = last.map_or(pass.entry_pc, |fact| fact.next_pc);
    let stall = (rows != count)
        .then(|| stall(bytecode, rows, final_pc))
        .transpose()?;
    let mask_end = memory_layout.remapped_word_address(RAM_START_ADDRESS)?;
    let configuration = bytecode.configuration();
    let image_end = image.last().map_or(0, |(index, _)| index.saturating_add(1));
    #[cfg(not(target_os = "zkvm"))]
    let image_end = if Configuration::from_mask(configuration.mask()).is_none() {
        fixture_image_end(bytecode, image, mask_end).ok_or(SourceExecutionError::Trace(
            TraceError::Backend("invalid fixture image region"),
        ))?
    } else {
        image_end
    };
    let code_end =
        binary_jolt_verifier::statement::code_ram_end(bytecode.lowest_address(), bytecode.grid())
            .unwrap_or(0);
    let log_K_ram = configuration
        .ram_exponent([mask_end, image_end, max_index.saturating_add(1), code_end])
        .unwrap_or(u64::BITS as u8);
    let layout = Layout::new_with_configuration(
        bytecode.log_K(),
        usize::from(log_K_ram),
        bytecode.lowest_address(),
        bytecode.configuration(),
    )?;
    if let Some(stall) = &stall {
        let row = &bytecode.rows()[stall.bytecode_index as usize];
        let checked = (|| {
            let bits = BitsBuilder::new(&layout, bytecode)?.bits_row(stall)?;
            let witness = LaneWitness::compute(&layout, row, &BaseWords::from_facts(stall), &bits);
            layout.check_one_hot(&bits)?;
            witness.lane_values().check()?;
            Ok::<_, StallCause>(())
        })();
        checked.map_err(|cause| AdapterError::StallNotFixedPoint {
            cycle: rows,
            pc: final_pc,
            cause,
        })?;
    }
    Ok((
        ExecutionSummary {
            source_rows: rows,
            padded_rows: count,
            log_K_ram,
            final_pc,
        },
        stall,
    ))
}

/// Checked final geometry of the canonical ordered fact emission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExecutionSummary {
    /// Emitted facts before padding, including Zicclsm expansion rows.
    pub source_rows: usize,
    pub padded_rows: usize,
    pub log_K_ram: u8,
    pub final_pc: u64,
}

/// Consumer semantic failures defer until trace completion; destination and resource
/// failures stop delivery immediately. The consumer owns this classification.
#[derive(Debug)]
pub enum FactEmissionError<E> {
    Semantic(E),
    Destination(E),
}

#[derive(Debug)]
pub enum IncrementalError<E> {
    Adapter(AdapterError),
    Consumer(E),
}

impl<E> From<AdapterError> for IncrementalError<E> {
    fn from(error: AdapterError) -> Self {
        Self::Adapter(error)
    }
}

impl<E: Display> Display for IncrementalError<E> {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            Self::Adapter(error) => error.fmt(f),
            Self::Consumer(error) => error.fmt(f),
        }
    }
}

impl<E: StdError + 'static> StdError for IncrementalError<E> {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        match self {
            Self::Adapter(error) => Some(error),
            Self::Consumer(error) => Some(error),
        }
    }
}

/// Ordered source-chunk sink retaining at most one expanded source chunk.
///
/// Compose with `SourceTracerBackend::with_streaming_rows` and `trace_into` to
/// bound source-row staging while the callback proves each completed chunk.
/// The total can span several proofs. By default the callback also receives
/// canonical whole-execution terminal padding.
/// Output is provisional until tracing and this sink's finalization succeed.
pub struct IncrementalAdapter<'a, F, E> {
    pass: Pass<'a>,
    image: &'a [(u64, u64)],
    memory_layout: MemoryLayout,
    rows: usize,
    max_index: u64,
    last: Option<CycleFacts>,
    slow: Option<SlowAdapter<'a>>,
    error: Option<IncrementalError<E>>,
    emit: F,
    sizing: TraceSizing,
    emit_padding: bool,
}

impl<'a, F, E> IncrementalAdapter<'a, F, E>
where
    F: FnMut(CycleFacts) -> Result<(), FactEmissionError<E>>,
{
    pub fn new(
        bytecode: &'a Bytecode,
        image: &'a [(u64, u64)],
        memory_layout: MemoryLayout,
        entry_pc: u64,
        emit: F,
    ) -> Result<Self, AdapterError> {
        Self::with_sizing(
            bytecode,
            image,
            memory_layout,
            entry_pc,
            emit,
            TraceSizing::Streaming,
        )
    }

    pub(super) fn with_sizing(
        bytecode: &'a Bytecode,
        image: &'a [(u64, u64)],
        memory_layout: MemoryLayout,
        entry_pc: u64,
        emit: F,
        sizing: TraceSizing,
    ) -> Result<Self, AdapterError> {
        admit_incremental(bytecode.configuration())?;
        let slow = bytecode
            .configuration()
            .zicclsm()
            .then(|| SlowAdapter::new(bytecode, image, memory_layout.clone(), entry_pc, sizing))
            .transpose()?;
        Ok(Self {
            pass: Pass::new(bytecode, entry_pc)?,
            image,
            memory_layout,
            rows: 0,
            max_index: 0,
            last: None,
            slow,
            error: None,
            emit,
            sizing,
            emit_padding: true,
        })
    }

    /// Leaves terminal padding to a consumer that chunks the real facts.
    pub fn without_padding(mut self) -> Self {
        self.emit_padding = false;
        self
    }

    fn deliver(&mut self, fact: CycleFacts) -> Result<(), IncrementalError<E>> {
        match (self.emit)(fact) {
            Ok(()) => Ok(()),
            Err(FactEmissionError::Semantic(error)) => {
                self.error = Some(IncrementalError::Consumer(error));
                Ok(())
            }
            Err(FactEmissionError::Destination(error)) => Err(IncrementalError::Consumer(error)),
        }
    }

    pub(crate) fn convert(&mut self, rows: &[SourceTraceRow]) -> Result<(), IncrementalError<E>> {
        self.convert_with_second_words(rows, &[])
    }

    fn convert_with_second_words(
        &mut self,
        rows: &[SourceTraceRow],
        second_words: &[SecondWord],
    ) -> Result<(), IncrementalError<E>> {
        if let Some(slow) = &mut self.slow {
            if self.error.is_some() {
                return Ok(());
            }
            slow.convert(rows, second_words)?;
            self.rows = slow.adapter.rows;
            self.max_index = slow.adapter.max_index;
            if let Some((_, error)) = slow.adapter.error.take() {
                self.error = Some(IncrementalError::Adapter(error));
                return Ok(());
            }
            let mut facts = std::mem::take(&mut slow.adapter.facts);
            for &fact in &facts {
                self.last = Some(fact);
                self.deliver(fact)?;
                if self.error.is_some() {
                    break;
                }
            }
            if self.error.is_none() {
                facts.clear();
                if let Some(slow) = &mut self.slow {
                    slow.adapter.facts = facts;
                }
            }
            return Ok(());
        }
        let start = self.rows;
        self.rows = self
            .rows
            .checked_add(rows.len())
            .ok_or(AdapterError::TraceTooLarge { rows: usize::MAX })?;
        let _ = self.sizing.padded_len(self.rows)?;
        slow::validate_second_words(start..self.rows, second_words)?;
        if let Some(word) = second_words.first() {
            self.error = Some(IncrementalError::Adapter(AdapterError::SecondWord {
                cycle: word.row as usize,
            }));
        }
        for (offset, row) in rows.iter().enumerate() {
            if self.error.is_some() {
                break;
            }
            match self.pass.fact(start + offset, row) {
                Ok(fact) => {
                    self.max_index = self.max_index.max(fact.ram_word_index);
                    self.last = Some(fact);
                    self.deliver(fact)?;
                }
                Err(error) => self.error = Some(IncrementalError::Adapter(error)),
            }
        }
        Ok(())
    }

    pub(crate) fn finish(mut self) -> Result<ExecutionSummary, IncrementalError<E>> {
        if let Some(error) = self.error.take() {
            return Err(error);
        }
        let (summary, stall) = seal(
            &self.pass,
            self.image,
            &self.memory_layout,
            self.rows,
            self.max_index,
            self.last,
            self.sizing,
        )?;
        if let Some(stall) = stall.filter(|_| self.emit_padding) {
            for _ in self.rows..summary.padded_rows {
                self.deliver(stall)?;
                if let Some(error) = self.error.take() {
                    return Err(error);
                }
            }
        }
        Ok(summary)
    }
}

#[cfg(feature = "emulator")]
impl<F, E> SourceChunkSink for IncrementalAdapter<'_, F, E>
where
    F: FnMut(CycleFacts) -> Result<(), FactEmissionError<E>>,
    E: StdError + Send + Sync + 'static,
{
    type Output = ExecutionSummary;
    type Error = IncrementalError<E>;
    fn push(&mut self, chunk: SourceChunk) -> Result<(), Self::Error> {
        self.convert_with_second_words(&chunk.rows, &chunk.second_words)
    }
    fn finish(self, _dimensions: ExecutionDimensions) -> Result<Self::Output, Self::Error> {
        self.finish()
    }
}

/// Adapts borrowed source rows without materializing cycle facts. Delivery is ordered,
/// and padding is emitted only after the terminal stall has passed the canonical check.
/// The expanded and padded execution must fit one proof (at most `2^31` cycles).
/// To split a longer run into continuation proofs, pass an [`IncrementalAdapter::new`]
/// sink to the emulator's `trace_source_into` streaming API.
pub fn adapt_into<E>(
    bytecode: &Bytecode,
    image: &[(u64, u64)],
    memory_layout: &MemoryLayout,
    entry_pc: u64,
    rows: &[SourceTraceRow],
    emit: impl FnMut(CycleFacts) -> Result<(), FactEmissionError<E>>,
) -> Result<ExecutionSummary, IncrementalError<E>> {
    let _ = TraceSizing::Single.padded_len(rows.len())?;
    let mut adapter = IncrementalAdapter::with_sizing(
        bytecode,
        image,
        memory_layout.clone(),
        entry_pc,
        emit,
        TraceSizing::Single,
    )?;
    adapter.convert(rows)?;
    adapter.finish()
}

#[derive(Clone, Copy)]
pub(super) enum TraceSizing {
    Single,
    /// A cumulative execution length that a chunk builder can split across proofs.
    Streaming,
}

impl TraceSizing {
    pub(super) fn padded_len(self, rows: usize) -> Result<usize, AdapterError> {
        if matches!(self, Self::Single) && rows > 1 << LOG_T_MAX {
            return Err(AdapterError::TraceExponentTooLarge {
                log_t: (rows - 1).bit_width(),
            });
        }
        padded_rows(rows).ok_or(AdapterError::TraceTooLarge { rows })
    }
}

#[derive(Default)]
struct Reduction {
    max_index: u64,
    error: Option<(usize, AdapterError)>,
}

impl Reduction {
    fn combine(self, other: Self) -> Self {
        let error = match (self.error, other.error) {
            (Some(left), Some(right)) => Some(if left.0 <= right.0 { left } else { right }),
            (left, right) => left.or(right),
        };
        Self {
            max_index: self.max_index.max(other.max_index),
            error,
        }
    }
}

#[derive(Clone, Copy)]
struct NormalizedRow {
    pc: Option<u64>,
    index: u32,
    rs1: u8,
    rs2: u8,
    rd: u8,
    store: bool,
    halt: bool,
    call: bool,
    fall_through_pc: u64,
    access: Option<SourceAccess>,
}

#[derive(Clone, Copy)]
struct SourceAccess {
    width: u8,
    immediate: u64,
}

struct Pass<'a> {
    bytecode: &'a Bytecode,
    entry_pc: u64,
    lowest_address: u64,
    zicclsm: bool,
    ranks: Vec<NormalizedRow>,
}

impl<'a> Pass<'a> {
    fn new(bytecode: &'a Bytecode, entry_pc: u64) -> Result<Self, AdapterError> {
        let valid_rows = bytecode
            .decoded_rows()
            .iter()
            .enumerate()
            .filter(|(_, row)| row.variant.is_some() && bytecode.grid().is_text_pc(row.pc));
        let valid_count = valid_rows.clone().count();
        let mut ranks = Vec::new();
        ranks
            .try_reserve_exact(valid_count)
            .map_err(|_| AdapterError::InstructionIndexAllocation { rows: valid_count })?;
        let lowest_address = bytecode.lowest_address();
        let zicclsm = bytecode.configuration().zicclsm();
        for (dense_index, row) in valid_rows {
            // Layout bounds dense indices by 2^24 in Bytecode::preprocess.
            let variant = row.variant;
            ranks.push(NormalizedRow {
                pc: (bytecode.index_of_pc(row.pc) == Some(dense_index)).then_some(row.pc),
                index: dense_index as u32,
                rs1: row.rs1,
                rs2: row.rs2,
                rd: row.rd,
                store: variant.is_some_and(Variant::is_store),
                call: is_call_row(row),
                fall_through_pc: row.fall_through_pc,
                halt: matches!(variant, Some(Variant::SUCCESS | Variant::EBREAK)),
                access: variant
                    .and_then(Variant::access)
                    .map(|access| SourceAccess {
                        width: access.width,
                        immediate: row.source_imm(lowest_address),
                    }),
            });
        }
        Ok(Self {
            bytecode,
            entry_pc,
            lowest_address,
            zicclsm,
            ranks,
        })
    }

    #[inline]
    fn fact(&self, cycle: usize, row: &SourceTraceRow) -> Result<CycleFacts, AdapterError> {
        self.fact_with_row(cycle, row).map(|(fact, _)| fact)
    }

    #[inline(always)]
    fn fact_with_row(
        &self,
        cycle: usize,
        row: &SourceTraceRow,
    ) -> Result<(CycleFacts, &NormalizedRow), AdapterError> {
        let pc = row.pc();
        if cycle == 0 && pc != self.entry_pc {
            return Err(AdapterError::EntryPc {
                cycle,
                pc,
                entry_pc: self.entry_pc,
            });
        }
        let source_index = row.instruction_index();
        let identity_error = || AdapterError::InstructionIndex {
            cycle,
            pc,
            index: source_index,
        };
        let normalized = self
            .ranks
            .get(source_index as usize)
            .ok_or_else(identity_error)?;
        if normalized.pc != Some(pc) {
            return Err(identity_error());
        }
        let index = normalized.index;
        if normalized.halt {
            return Err(AdapterError::HaltRow { cycle, pc });
        }
        let ram_word_index = if matches!(row.ram_access(), RamAccess::NoOp) {
            0
        } else {
            let address = row.ram_address();
            let lowest = self.lowest_address;
            if address < lowest {
                return Err(AdapterError::AddressBelowRam { cycle, address });
            }
            if !address.is_multiple_of(WORD_BYTES) {
                return Err(AdapterError::UnalignedWordAddress { cycle, address });
            }
            (address - lowest) / WORD_BYTES
        };
        let read = |register| {
            row.register_value(register)
                .ok_or(AdapterError::MissingRegister { cycle, register })
        };
        let rd_pre_value = read(normalized.rd)?;
        let fact = CycleFacts {
            bytecode_index: index,
            rs1_value: read(normalized.rs1)?,
            rs2_value: read(normalized.rs2)?,
            rd_pre_value,
            rd_post_value: if normalized.store {
                rd_pre_value
            } else {
                row.rd_post_value()
            },
            ram_word_index,
            ram_pre_value: row.ram_pre_value(),
            ram_post_value: row.ram_post_value(),
            next_pc: row.next_pc(),
            prev_address: 0,
            prev_ft2: 0,
        };
        if !self.zicclsm {
            if let Some(access) = normalized.access {
                let address = fact.rs2_value.wrapping_add(access.immediate);
                if !address.is_multiple_of(u64::from(access.width)) {
                    let error = SourceTraceError::MisalignedAccess {
                        pc,
                        address,
                        width: access.width,
                    };
                    return Err(SourceExecutionError::from(error).into());
                }
            }
        }
        Ok((fact, normalized))
    }

    fn drive<C: Consumer<CycleFacts>>(
        &self,
        rows: &[SourceTraceRow],
        start: usize,
        consumer: C,
    ) -> (C::Result, Reduction) {
        if consumer.full() {
            return (consumer.into_folder().complete(), Reduction::default());
        }
        let chunks = rows.len().div_ceil(CHUNK_ROWS);
        if chunks > 1 {
            let middle = (chunks / 2) * CHUNK_ROWS;
            let (left, right) = rows.split_at(middle);
            let (left_consumer, right_consumer, reducer) = consumer.split_at(middle);
            let ((left_result, left_reduction), (right_result, right_reduction)) = rayon::join(
                || self.drive(left, start, left_consumer),
                || self.drive(right, start + middle, right_consumer),
            );
            return (
                reducer.reduce(left_result, right_result),
                left_reduction.combine(right_reduction),
            );
        }
        let mut folder = consumer.into_folder();
        let mut reduction = Reduction::default();
        for (offset, row) in rows.iter().enumerate() {
            if folder.full() {
                break;
            }
            let cycle = start + offset;
            let fact = match self.fact(cycle, row) {
                Ok(fact) => {
                    reduction.max_index = reduction.max_index.max(fact.ram_word_index);
                    fact
                }
                Err(error) => {
                    if reduction.error.is_none() {
                        reduction.error = Some((cycle, error));
                    }
                    CycleFacts::default()
                }
            };
            folder = folder.consume(fact);
        }
        (folder.complete(), reduction)
    }
}

// Rayon uses opt_len to write directly into the reserved vector. drive splits
// its consumer at the same exact chunk boundaries as the source slice, so the
// collector receives every element once, in order, without intermediate buffers.
// Full consumers stop the pass; its side reduction covers only consumed rows.
struct FactPass<'a, 'b> {
    pass: &'a Pass<'a>,
    rows: &'a [SourceTraceRow],
    start: usize,
    reduction: &'b mut Reduction,
}

impl ParallelIterator for FactPass<'_, '_> {
    type Item = CycleFacts;

    fn drive_unindexed<C: UnindexedConsumer<Self::Item>>(self, consumer: C) -> C::Result {
        let (result, reduction) = self.pass.drive(self.rows, self.start, consumer);
        *self.reduction = reduction;
        result
    }

    fn opt_len(&self) -> Option<usize> {
        Some(self.rows.len())
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "fixture failures fail the enclosing test"
)]
mod tests;

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "fixture failures fail the enclosing test"
)]
mod stall_tests {
    use super::adapt;
    use crate::{preprocess, AdapterError};
    use binary_jolt_isa::DecodeMode;
    use common::jolt_device::{MemoryConfig, MemoryLayout};
    use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

    #[test]
    fn empty_batch_at_self_jump_entry_is_refused() {
        let elf = build_elf64(&[0x0000_006f], &[], StrtabOrder::GnuLd);
        let program = preprocess(&elf, MemoryConfig::default(), DecodeMode::Strict).unwrap();
        let layout = MemoryLayout::try_new(&program.memory_config).unwrap();
        assert!(matches!(
            adapt(
                &program.bytecode,
                &program.image,
                &layout,
                program.entry_pc,
                &[],
                &[],
            ),
            Err(AdapterError::NoStall { cycle: 0, pc }) if pc == program.entry_pc
        ));
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "fixture failures and outcome mismatches fail the enclosing test"
)]
mod incremental_zicclsm;

fn reject_unrecorded_calls(
    bytecode: &Bytecode,
    rows: &[SourceTraceRow],
    start: usize,
) -> Result<(), AdapterError> {
    let bytecode_rows = bytecode.rows();
    if !bytecode_rows.iter().any(is_call_row) {
        return Ok(());
    }
    for (offset, row) in rows.iter().enumerate() {
        if let Some(call) = bytecode
            .index_of_pc(row.pc())
            .map(|index| &bytecode_rows[index])
            .filter(|row| is_call_row(row))
        {
            return Err(call_row_error(call, start + offset));
        }
    }
    Ok(())
}

fn call_row_error(row: &BytecodeRow, cycle: usize) -> AdapterError {
    if matches!(row.call, Some(MemoryCall::Bigint(_))) {
        AdapterError::BigintCall { cycle }
    } else {
        AdapterError::KeccakCall { cycle }
    }
}

fn is_call_row(row: &BytecodeRow) -> bool {
    row.call.is_some()
}
