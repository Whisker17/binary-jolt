//! Replayed witness data: XOR increments start from zero registers and canonical
//! initial RAM. `from_bits` and `from_facts` establish the pre-state reads and
//! fetched-row successors.

mod bits;
pub(crate) use bits::{NativePrefix, OwnedWitnessBits, WitnessBits};

use crate::error::BinaryJoltProverError;
use crate::key::StaticBytecode;
#[cfg(feature = "allocative")]
use allocative::Allocative;
use binary_jolt_arith::decode::SourceParts;
use binary_jolt_arith::records::ExecutionRecords;
use binary_jolt_arith::{
    BaseWords, BitsBuilder, BitsRow, Bytecode, BytecodeRow, CycleFacts, Layout, Variant,
};
use binary_jolt_arith::{TraceExponent, TraceExponentError};
use binary_jolt_isa::{GfPairWords, PortCycle};
use binary_jolt_kernels::memory::RamPortEvents;
use binary_jolt_kernels::source::layout::TraceLayout;
pub use binary_jolt_kernels::source::trace::DigitWord;
#[cfg(all(test, feature = "test-utils"))]
use binary_jolt_kernels::source::trace::TraceBuildError;
use binary_jolt_kernels::source::trace::{HostTraceColumns, TraceSlice, TraceView};
use binary_jolt_kernels::BinaryJoltKernelError;
use binary_jolt_pcs::par_collect_arc;
use binary_jolt_verifier::{
    commitment::BitsCommitmentScheme,
    error::BinaryJoltVerifierError,
    statement::{CheckedInputs, LOG_T_MAX},
};
use jolt_field::JoltField;
use jolt_kernels::WitnessPlane;
use rayon::prelude::{
    IndexedParallelIterator, IntoParallelIterator, ParallelIterator, ParallelSlice,
    ParallelSliceMut,
};
#[cfg(all(test, feature = "test-utils"))]
use std::convert::Infallible;
use std::sync::Arc;

mod replay;
use replay::RetainedIntegerRecords;
pub use replay::{IncrementalReplay, IncrementalReplayError};
mod prebuild;
pub use prebuild::{NarrowTraceKey, NarrowTraceSource};
mod precompile;
mod precompile_records;
pub(crate) use precompile::PrecompileCycles;
mod committed_bits;
pub(crate) use committed_bits::CommittedBits;
mod device_sources;
mod fetch;
mod identity;
mod lane;
#[cfg(not(target_os = "zkvm"))]
mod ports;
mod trace_words;
pub use trace_words::TraceWords;
#[cfg(feature = "test-utils")]
mod synthetic;
mod trace_ref;
pub use trace_ref::CompactIngressInputs;
mod view;
pub use view::{BinaryWitnessView, InitialRam};
pub(crate) use {
    device_sources::ReplayInput,
    identity::WitnessId,
    trace_ref::{clear_spare_columns, RelayoutTrace},
};

#[cfg(feature = "test-utils")]
pub use trace_ref::TraceRef;
#[cfg(not(feature = "test-utils"))]
pub(crate) use trace_ref::TraceRef;

const PARALLEL_WITNESS_ROWS: usize = 1 << 16;

/// Replayed pre-state reads and successor PC for one committed cycle.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "allocative", derive(Allocative))]
pub struct CycleWords {
    /// Value selected by the fetched row's first register selector.
    pub rs1_value: u64,
    /// Value selected by the fetched row's second register selector.
    pub rs2_value: u64,
    /// Destination value before its XOR update.
    pub rd_pre_value: u64,
    /// Word at the committed RAM index, including index zero without an access.
    pub ram_read_value: u64,
    /// Next fetched PC, or the supplied final PC on the last cycle.
    pub next_pc: u64,
}
impl CycleWords {
    /// Forms the destination post-value from the replay's pre-value and increment.
    pub fn base_words(&self, store: bool, inc: u64) -> BaseWords {
        BaseWords {
            rs1_value: self.rs1_value,
            rs2_value: self.rs2_value,
            rd_write_value: self.rd_pre_value ^ if store { 0 } else { inc },
            rd_pre_value: self.rd_pre_value,
            ram_read_value: self.ram_read_value,
            next_pc: self.next_pc,
            prev_address: 0,
            prev_ft2: 0,
        }
    }

    /// One cycle's trace-word columns, in `TraceLayout` numbering.
    #[inline]
    pub(crate) fn columns(self, inc: u64) -> [u64; TraceLayout::TRACE_WORDS] {
        let mut words = [0; TraceLayout::TRACE_WORDS];
        words[TraceLayout::rs1_value()] = self.rs1_value;
        words[TraceLayout::rs2_value()] = self.rs2_value;
        words[TraceLayout::rd_pre_value()] = self.rd_pre_value;
        words[TraceLayout::ram_read_value()] = self.ram_read_value;
        words[TraceLayout::next_pc()] = self.next_pc;
        words[TraceLayout::inc_word()] = inc;
        words
    }

    /// The words `columns` wrote at `cycle`, or `None` past the trace.
    #[inline]
    fn read<D: DigitWord>(trace: &TraceSlice<'_, D>, cycle: usize) -> Option<Self> {
        Some(Self {
            rs1_value: trace.word(TraceLayout::rs1_value(), cycle)?,
            rs2_value: trace.word(TraceLayout::rs2_value(), cycle)?,
            rd_pre_value: trace.word(TraceLayout::rd_pre_value(), cycle)?,
            ram_read_value: trace.word(TraceLayout::ram_read_value(), cycle)?,
            next_pc: trace.word(TraceLayout::next_pc(), cycle)?,
        })
    }
}

/// Shared committed rows and replayed words, with retained dense final RAM.
/// The fields are crate-private, so outside this crate a witness comes only from `from_bits`,
/// `from_facts` or `synthetic`. Each establishes a nonzero power-of-two cycle count, sheet-major
/// committed rows matching layout and bytecode, canonical initial RAM and the replay contract;
/// execution constraints and a real fixed-point stall suffix remain obligations of the host and
/// protocol relations.
#[derive(Clone, Debug)]
pub struct BinaryJoltWitness {
    pub(crate) layout: Layout,
    /// Public fetched table and its column view, shared with preprocessing.
    pub(crate) bytecode: StaticBytecode,
    /// Sheet-major committed rows, shared without copying by proving and commitment.
    pub(crate) bits: CommittedBits,
    pub(crate) trace: WitnessTrace,
    pub(crate) ram_ports: RamPortEvents,
    /// The port calls `ram_ports` replays, in cycle order.
    pub(crate) port_calls: Arc<[PortCycle]>,
    pub(crate) precompile_records: Option<Arc<ExecutionRecords>>,
    /// Number of fetched cycles of each variant; unused variant indices stay zero.
    pub(crate) variant_cycles: [u64; Variant::SELECTOR_ROWS],
    /// Increasing nonzero initial RAM words; all omitted words start at zero.
    pub(crate) initial_ram: SharedWords,
    pub(crate) initial_registers: Vec<u64>,
    pub(crate) final_registers: Vec<u64>,
    /// Dense RAM after the final XOR update, with exactly `2^log_K_ram` words.
    pub(crate) final_ram: Arc<Vec<u64>>,
    /// Successor after the final cycle; it must name a valid bytecode row.
    pub(crate) final_pc: u64,
    /// Renewed by every constructor and transformation; a stored admission checks it.
    pub(crate) id: WitnessId,
}
/// One witness's checked replay columns: six trace words and one packed digit word per cycle.
#[derive(Clone, Debug)]
pub(crate) struct Witness<D: DigitWord> {
    pub(crate) trace: Arc<TraceView<D>>,
    pub(crate) integer_records: RetainedIntegerRecords,
    pub(crate) precompile_cycles: Option<Arc<PrecompileCycles>>,
    /// Equality of replay columns does not establish the executed row count.
    replay_constant_tail: Option<usize>,
}

impl<D: DigitWord> Witness<D> {
    /// Checks replayed columns against `layout` and the static bytecode view.
    pub(crate) fn new(
        layout: Arc<TraceLayout>,
        columns: HostTraceColumns<D>,
        bytecode: &StaticBytecode,
    ) -> Result<Self, BinaryJoltProverError> {
        let view = bytecode
            .view()
            .ok_or(BinaryJoltProverError::OutputLayoutMismatch)?;
        let trace = TraceView::try_from_host(&(), layout, columns, Arc::clone(view))
            .map_err(BinaryJoltKernelError::from)?;
        Ok(Self::without_integer_records(trace))
    }
}

#[cfg(all(test, feature = "test-utils"))]
impl<D: DigitWord> Witness<D> {
    /// Copies the columns, applies `edit` and checks the result over the same
    /// layout and bytecode view; fixtures use it to tamper with replay output.
    pub(crate) fn edited(
        &self,
        edit: impl FnOnce(&mut HostTraceColumns<D>),
    ) -> Result<Self, TraceBuildError<Infallible>> {
        self.rebuilt(Arc::clone(self.trace.layout()), edit)
    }

    fn rebuilt(
        &self,
        layout: Arc<TraceLayout>,
        edit: impl FnOnce(&mut HostTraceColumns<D>),
    ) -> Result<Self, TraceBuildError<Infallible>> {
        let slice = self.trace.as_slice();
        let cycles = slice.cycles();
        let mut columns = HostTraceColumns {
            words: std::array::from_fn(|word| {
                (0..cycles)
                    .map(|cycle| slice.word(word, cycle).unwrap_or(0))
                    .collect()
            }),
            digits: slice.digits().to_vec(),
        };
        edit(&mut columns);
        let trace =
            TraceView::try_from_host(&(), layout, columns, Arc::clone(self.trace.bytecode()))?;
        Ok(Self {
            trace: Arc::new(trace),
            integer_records: self.integer_records.clone(),
            precompile_cycles: self.precompile_cycles.clone(),
            replay_constant_tail: None,
        })
    }
}

/// The witness's one digit-width tag, selected by `prepare_with_ram` from the layout.
#[derive(Clone, Debug)]
pub(crate) enum WitnessTrace {
    Narrow(Witness<u64>),
    Wide(Witness<u128>),
}
impl WitnessTrace {
    pub(crate) fn set_constant_tail(&mut self, start: usize) -> Result<(), BinaryJoltProverError> {
        let set =
            match self {
                Self::Narrow(witness) => Arc::get_mut(&mut witness.trace)
                    .map(|trace| trace.set_constant_tail(Some(start))),
                Self::Wide(witness) => Arc::get_mut(&mut witness.trace)
                    .map(|trace| trace.set_constant_tail(Some(start))),
            };
        set.ok_or(BinaryJoltProverError::SharedBuffer)
    }

    fn cycle_count(&self) -> usize {
        match self {
            Self::Narrow(witness) => witness.trace.cycles(),
            Self::Wide(witness) => witness.trace.cycles(),
        }
    }

    fn cycle_words(&self, cycle: usize) -> Option<CycleWords> {
        match self {
            Self::Narrow(witness) => CycleWords::read(&witness.trace.as_slice(), cycle),
            Self::Wide(witness) => CycleWords::read(&witness.trace.as_slice(), cycle),
        }
    }

    /// Edits the width-independent word columns; see [`Witness::edited`].
    #[cfg(all(test, feature = "test-utils"))]
    pub(crate) fn edit_words(
        &mut self,
        edit: impl FnOnce(&mut [Vec<u64>; TraceLayout::TRACE_WORDS]),
    ) -> Result<(), TraceBuildError<Infallible>> {
        *self = match self {
            Self::Narrow(witness) => {
                Self::Narrow(witness.edited(|columns| edit(&mut columns.words))?)
            }
            Self::Wide(witness) => Self::Wide(witness.edited(|columns| edit(&mut columns.words))?),
        };
        Ok(())
    }
}

/// The witness's replay records at their digit width, for test and bench dispatch.
#[cfg(feature = "test-utils")]
#[derive(Clone, Copy)]
pub enum WitnessTraceRef<'a> {
    Narrow(TraceRef<'a, u64>),
    Wide(TraceRef<'a, u128>),
}

/// A walk of the witness's host replay records at their digit width.
pub enum WitnessReader<'a> {
    Narrow(CycleReader<'a, u64>),
    Wide(CycleReader<'a, u128>),
}

/// Sparse `(index, word)` pairs that a witness lends to its proof states.
pub(crate) type SharedWords = Arc<Vec<(u64, u64)>>;

/// A cycle walk whose digit width is fixed outside its consuming pass.
pub struct CycleReader<'a, D: DigitWord> {
    common: BinaryWitnessView<'a>,
    trace: TraceSlice<'a, D>,
}

/// Fetched instruction and decoded inputs, without reading a committed row.
pub struct CycleParts<'w> {
    pub fetched: &'w BytecodeRow,
    pub variant: Variant,
    pub base: BaseWords,
    pub sources: SourceParts,
}

/// Decoded fetch and RAM-address metadata for one RAM port cycle.
pub struct PortCycleFetch<'w> {
    pub fetched: &'w BytecodeRow,
    pub variant: Variant,
    pub ram_index: u64,
    pub pos: u8,
}

impl<'a, D: DigitWord> CycleReader<'a, D> {
    pub(crate) fn new(common: BinaryWitnessView<'a>, trace: &'a TraceView<D>) -> Self {
        Self {
            common,
            trace: trace.as_slice(),
        }
    }

    /// First cycle from which the replay words and packed digits repeat.
    /// Reads of earlier cycles can still vary at the start of this suffix. It
    /// may include executed cycles.
    pub fn constant_tail(&self) -> Option<usize> {
        self.common.replay_constant_tail
    }

    /// The width-independent view the reader decodes against.
    pub fn common(&self) -> BinaryWitnessView<'a> {
        self.common
    }

    /// Number of replayed cycles.
    pub(crate) fn cycles(&self) -> usize {
        self.trace.cycles()
    }

    /// The replayed pre-state words of `cycle`, or `None` past the trace.
    pub(crate) fn words(&self, cycle: usize) -> Option<CycleWords> {
        CycleWords::read(&self.trace, cycle)
    }

    /// `(inc, rs1_value, rs2_value, rd_pre_value)` for cycle link columns at `cycle`.
    pub fn link_words(&self, cycle: usize) -> Option<(u64, u64, u64, u64)> {
        let words = self.words(cycle)?;
        let inc = self.trace.word(TraceLayout::inc_word(), cycle)?;
        Some((inc, words.rs1_value, words.rs2_value, words.rd_pre_value))
    }

    /// The packed bytecode index of `cycle`, or `None` past the trace.
    #[inline]
    pub fn bytecode_index(&self, cycle: usize) -> Option<u64> {
        let digits = *self.trace.digits().get(cycle)?;
        let packed = self.trace.fields();
        Some(packed.read(packed.fields().bytecode_index(), digits))
    }

    /// The fetched bytecode index and `ShouldBranch` of `cycle`, without decoding
    /// its other inputs, or `None` past the trace.
    #[inline]
    pub(crate) fn branch_fetch(&self, cycle: usize) -> Option<(u64, bool)> {
        let digits = *self.trace.digits().get(cycle)?;
        let packed = self.trace.fields();
        let fields = packed.fields();
        Some((
            packed.read(fields.bytecode_index(), digits),
            packed.read(fields.should_branch(), digits) != 0,
        ))
    }

    /// Decodes only the fetched bytecode row, variant, RAM index, and byte position
    /// for `cycle`, avoiding the six word-column lookups that RAM-port encoding ignores.
    #[inline]
    pub fn port_fetch(&self, cycle: usize) -> Result<PortCycleFetch<'a>, BinaryJoltProverError> {
        let common = self.common;
        if cycle >= common.cycle_count {
            return Err(BinaryJoltProverError::CycleIndex {
                cycle,
                rows: common.cycle_count,
            });
        }
        let Some(&digits) = self.trace.digits().get(cycle) else {
            return Err(BinaryJoltProverError::CycleIndex {
                cycle,
                rows: self.trace.cycles(),
            });
        };
        let packed = self.trace.fields();
        let fields = packed.fields();
        let index = packed.read(fields.bytecode_index(), digits);
        let fetched = usize::try_from(index)
            .ok()
            .and_then(|i| common.bytecode.rows().get(i))
            .ok_or(BinaryJoltProverError::InvalidBytecode { cycle, index })?;
        let variant = fetched
            .variant
            .ok_or(BinaryJoltProverError::InvalidBytecode { cycle, index })?;
        Ok(PortCycleFetch {
            fetched,
            variant,
            ram_index: packed.read(fields.ram_index(), digits),
            pos: packed.read(fields.position(), digits) as u8,
        })
    }

    /// Reads only the fields needed to index a straddle RAM port event at `cycle`:
    /// `(variant, pos, ram_index, rd_pre_value, inc)`, skipping unrelated trace columns
    /// and lookback fetches.
    #[cfg(not(target_os = "zkvm"))]
    #[inline]
    pub(crate) fn straddle_cycle(
        &self,
        cycle: usize,
    ) -> Result<(Variant, u8, u64, u64, u64), BinaryJoltProverError> {
        let common = self.common;
        let absent = || BinaryJoltProverError::CycleIndex {
            cycle,
            rows: self.trace.cycles(),
        };
        if cycle >= common.cycle_count {
            return Err(BinaryJoltProverError::CycleIndex {
                cycle,
                rows: common.cycle_count,
            });
        }
        let Some(&digits) = self.trace.digits().get(cycle) else {
            return Err(absent());
        };
        let packed = self.trace.fields();
        let fields = packed.fields();
        let index = packed.read(fields.bytecode_index(), digits);
        let fetched = usize::try_from(index)
            .ok()
            .and_then(|i| common.bytecode.rows().get(i))
            .ok_or(BinaryJoltProverError::InvalidBytecode { cycle, index })?;
        let variant = fetched
            .variant
            .ok_or(BinaryJoltProverError::InvalidBytecode { cycle, index })?;
        let (Some(rd_pre_value), Some(inc)) = (
            self.trace.word(TraceLayout::rd_pre_value(), cycle),
            self.trace.word(TraceLayout::inc_word(), cycle),
        ) else {
            return Err(absent());
        };
        let pos = packed.read(fields.position(), digits) as u8;
        let ram_index = packed.read(fields.ram_index(), digits);
        Ok((variant, pos, ram_index, rd_pre_value, inc))
    }

    /// Rejects an absent cycle or invalid fetch before decoding its inputs.
    // Inline into the outlined lane evaluator, which otherwise pays a call per cycle.
    #[inline(always)]
    pub fn parts(&self, cycle: usize) -> Result<CycleParts<'a>, BinaryJoltProverError> {
        let common = self.common;
        let absent = || BinaryJoltProverError::CycleIndex {
            cycle,
            rows: self.trace.cycles(),
        };
        if cycle >= common.cycle_count {
            return Err(BinaryJoltProverError::CycleIndex {
                cycle,
                rows: common.cycle_count,
            });
        }
        let Some(&digits) = self.trace.digits().get(cycle) else {
            return Err(absent());
        };
        let packed = self.trace.fields();
        let fields = packed.fields();
        let index = packed.read(fields.bytecode_index(), digits);
        let fetched = usize::try_from(index)
            .ok()
            .and_then(|i| common.bytecode.rows().get(i))
            .ok_or(BinaryJoltProverError::InvalidBytecode { cycle, index })?;
        let variant = fetched
            .variant
            .ok_or(BinaryJoltProverError::InvalidBytecode { cycle, index })?;
        let (Some(words), Some(inc)) = (
            self.words(cycle),
            self.trace.word(TraceLayout::inc_word(), cycle),
        ) else {
            return Err(absent());
        };
        let sources = SourceParts {
            inc,
            ram_index: packed.read(fields.ram_index(), digits),
            pos: packed.read(fields.position(), digits) as u8,
            keys_differ: packed.read(fields.keys_differ(), digits) != 0,
            should_branch: packed.read(fields.should_branch(), digits) != 0,
            jalr_low_bit: packed.read(fields.jalr_low_bit(), digits) != 0,
        };
        let mut base = words.base_words(variant.is_store(), sources.inc);
        if common.layout.configuration().zicclsm() {
            if let Some(previous) = cycle
                .checked_sub(1)
                .and_then(|i| self.trace.digits().get(i))
            {
                base.prev_address = packed.ram_address(*previous);
            }
            if let Some(previous) = cycle
                .checked_sub(2)
                .and_then(|i| self.trace.digits().get(i))
            {
                let index = packed.read(fields.bytecode_index(), *previous);
                base.prev_ft2 = common
                    .bytecode
                    .rows()
                    .get(index as usize)
                    .ok_or(BinaryJoltProverError::InvalidBytecode {
                        cycle: cycle - 2,
                        index,
                    })?
                    .fall_through_pc;
            }
        }
        Ok(CycleParts {
            fetched,
            variant,
            base,
            sources,
        })
    }
}

/// The trace columns replay writes, at the digit width selected from the layout.
enum HostColumns {
    Narrow(HostTraceColumns<u64>),
    Wide(HostTraceColumns<u128>),
}

/// A witness's checked geometry, committed rows, initial RAM and zeroed trace
/// columns, before replay writes the columns and the final RAM.
struct PendingWitness {
    layout: Layout,
    trace_layout: Arc<TraceLayout>,
    bytecode: StaticBytecode,
    bits: Arc<[BitsRow]>,
    columns: HostColumns,
    ram_ports: RamPortEvents,
    initial_ram: Vec<(u64, u64)>,
    initial_registers: Vec<u64>,
    final_ram: Vec<u64>,
    final_pc: u64,
}

enum ReplayBits {
    Retained(Arc<[BitsRow]>),
    Blank(usize),
}
impl ReplayBits {
    fn cycle_count(&self, log_sheets: usize) -> Result<usize, BinaryJoltProverError> {
        match self {
            Self::Retained(bits) => {
                if !bits.len().is_power_of_two() || bits.len() < 1 << log_sheets {
                    return Err(BinaryJoltProverError::RowCount {
                        expected: bits
                            .len()
                            .checked_next_power_of_two()
                            .ok_or(BinaryJoltProverError::TraceDimension {
                                log_T: usize::BITS as usize,
                            })?
                            .max(1 << log_sheets),
                        bits: bits.len(),
                        words: 0,
                    });
                }
                Ok(bits.len() >> log_sheets)
            }
            Self::Blank(count) => Ok(*count),
        }
    }

    fn materialize(self, log_sheets: usize) -> Arc<[BitsRow]> {
        match self {
            Self::Retained(bits) => bits,
            Self::Blank(count) => par_collect_arc(count << log_sheets, |_| [0; 4]),
        }
    }
}

impl BinaryJoltWitness {
    /// Number of execution cycles, independent of the committed table height.
    pub fn cycle_count(&self) -> usize {
        self.trace.cycle_count()
    }

    pub fn trace_exponent(&self) -> Result<TraceExponent, BinaryJoltVerifierError> {
        let log_t = self
            .cycle_count()
            .checked_ilog2()
            .ok_or(BinaryJoltVerifierError::TraceExponentZero)?;
        Ok(TraceExponent::try_from(u64::from(log_t))?)
    }

    /// Committed-column and address geometry.
    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    /// Public fetched table shared with preprocessing.
    pub fn bytecode(&self) -> &Arc<Bytecode> {
        self.bytecode.bytecode()
    }

    /// Sheet-major committed rows, shared without copying by proving and commitment.
    pub fn bits(&self) -> &Arc<[BitsRow]> {
        &self.bits
    }

    /// Pre-state reads and successor PC of one cycle; `CycleIndex` names an absent cycle.
    pub fn cycle_words(&self, cycle: usize) -> Result<CycleWords, BinaryJoltProverError> {
        self.trace
            .cycle_words(cycle)
            .ok_or(BinaryJoltProverError::CycleIndex {
                cycle,
                rows: self.cycle_count(),
            })
    }

    /// Number of fetched cycles of each variant; unused variant indices stay zero.
    pub fn variant_cycles(&self) -> &[u64; Variant::SELECTOR_ROWS] {
        &self.variant_cycles
    }

    /// Increasing nonzero initial RAM words; all omitted words start at zero.
    pub fn initial_ram(&self) -> &[(u64, u64)] {
        &self.initial_ram
    }

    /// Dense RAM after the final XOR update, with exactly `2^log_K_ram` words.
    pub fn final_ram(&self) -> &[u64] {
        &self.final_ram
    }

    /// Complete physical register file before the first cycle.
    pub fn initial_registers(&self) -> &[u64] {
        &self.initial_registers
    }

    /// Complete physical register file after the last cycle.
    pub fn final_registers(&self) -> &[u64] {
        &self.final_registers
    }

    /// Successor after the final cycle; it names a valid bytecode row.
    pub fn final_pc(&self) -> u64 {
        self.final_pc
    }

    /// Walks the cycles before a proof state exists, as a device planner sizing its inputs does.
    pub fn reader(&self) -> WitnessReader<'_> {
        let common = self.view();
        match &self.trace {
            WitnessTrace::Narrow(witness) => {
                WitnessReader::Narrow(CycleReader::new(common, &witness.trace))
            }
            WitnessTrace::Wide(witness) => {
                WitnessReader::Wide(CycleReader::new(common, &witness.trace))
            }
        }
    }

    /// The replay records at their digit width, for test and bench dispatch.
    #[cfg(feature = "test-utils")]
    pub fn trace(&self) -> WitnessTraceRef<'_> {
        let common = self.view();
        match &self.trace {
            WitnessTrace::Narrow(witness) => {
                WitnessTraceRef::Narrow(TraceRef::new(common, witness))
            }
            WitnessTrace::Wide(witness) => WitnessTraceRef::Wide(TraceRef::new(common, witness)),
        }
    }

    /// Replays shared committed rows from zero registers and canonical initial RAM without copying them.
    /// Rejects invalid geometry, fetches, chunk indicators, initial words or RAM allocation; it does
    /// not authenticate instruction transitions or check public outputs.
    pub fn from_bits(
        layout: Layout,
        bytecode: StaticBytecode,
        bits: Arc<[BitsRow]>,
        initial_ram: Vec<(u64, u64)>,
        final_pc: u64,
    ) -> Result<Self, BinaryJoltProverError> {
        Self::prepare(layout, bytecode, bits, initial_ram, final_pc)?
            .replay(None)?
            .rebuild_records()
    }

    /// Replays committed rows from explicit register state; statement admission
    /// separately checks that this state agrees with the bound endpoint.
    pub fn from_bits_with_registers(
        layout: Layout,
        bytecode: StaticBytecode,
        bits: Arc<[BitsRow]>,
        initial_ram: Vec<(u64, u64)>,
        final_pc: u64,
        initial_registers: Vec<u64>,
    ) -> Result<Self, BinaryJoltProverError> {
        if initial_registers.len() != layout.configuration().register_count()
            || initial_registers.first() != Some(&0)
        {
            return Err(BinaryJoltProverError::InitialRegisters);
        }
        let mut pending = Self::prepare(layout, bytecode, bits, initial_ram, final_pc)?;
        pending.initial_registers = initial_registers;
        pending.replay(None)?.rebuild_records()
    }

    /// Generates committed and decoded rows and checks present operands in parallel chunks,
    /// using chunk-entry states from a prefix of XOR summaries. Normalized `NOOP`
    /// selector reads include index zero because original operand presence is erased, and RAM facts
    /// are read only on accesses. Returns the first difference or a geometry,
    /// fetch, row-generation or allocation error; outputs and instruction transitions remain unchecked.
    pub fn from_facts(
        layout: Layout,
        bytecode: StaticBytecode,
        facts: &[CycleFacts],
        initial_ram: Vec<(u64, u64)>,
    ) -> Result<Self, BinaryJoltProverError> {
        Self::replay_facts(
            layout,
            bytecode,
            facts,
            initial_ram,
            None,
            RamPortEvents::EMPTY,
        )?
        .rebuild_records()
    }

    /// Replays a continuation from its complete initial register and RAM state.
    pub fn from_facts_with_registers(
        layout: Layout,
        bytecode: StaticBytecode,
        facts: &[CycleFacts],
        initial_ram: Vec<(u64, u64)>,
        initial_registers: Vec<u64>,
    ) -> Result<Self, BinaryJoltProverError> {
        Self::from_facts_with_ram_ports(
            layout,
            bytecode,
            facts,
            initial_ram,
            initial_registers,
            RamPortEvents::EMPTY,
        )?
        .rebuild_records()
    }

    #[cfg(feature = "test-utils")]
    pub fn replay_ram_ports(
        layout: Layout,
        bytecode: StaticBytecode,
        facts: &[CycleFacts],
        initial_ram: Vec<(u64, u64)>,
        ram_ports: RamPortEvents,
    ) -> Result<Self, BinaryJoltProverError> {
        Self::replay_facts(layout, bytecode, facts, initial_ram, None, ram_ports)?.rebuild_records()
    }
    pub(crate) fn from_facts_with_ram_ports(
        layout: Layout,
        bytecode: StaticBytecode,
        facts: &[CycleFacts],
        initial_ram: Vec<(u64, u64)>,
        initial_registers: Vec<u64>,
        ram_ports: RamPortEvents,
    ) -> Result<Self, BinaryJoltProverError> {
        Self::replay_facts(
            layout,
            bytecode,
            facts,
            initial_ram,
            Some(initial_registers),
            ram_ports,
        )
    }

    fn replay_facts(
        layout: Layout,
        bytecode: StaticBytecode,
        facts: &[CycleFacts],
        initial_ram: Vec<(u64, u64)>,
        initial_registers: Option<Vec<u64>>,
        ram_ports: RamPortEvents,
    ) -> Result<Self, BinaryJoltProverError> {
        Self::replay_facts_captured(
            layout,
            bytecode,
            facts,
            initial_ram,
            initial_registers,
            ram_ports,
            None,
        )
    }

    pub(crate) fn replay_facts_captured(
        layout: Layout,
        bytecode: StaticBytecode,
        facts: &[CycleFacts],
        initial_ram: Vec<(u64, u64)>,
        initial_registers: Option<Vec<u64>>,
        ram_ports: RamPortEvents,
        gf_pairs: Option<&[GfPairWords]>,
    ) -> Result<Self, BinaryJoltProverError> {
        Self::check_trace_rows(facts.len(), 0)?;
        let initial_registers =
            initial_registers.unwrap_or_else(|| vec![0; layout.configuration().register_count()]);
        if initial_registers.len() != layout.configuration().register_count()
            || initial_registers.first() != Some(&0)
        {
            return Err(BinaryJoltProverError::InitialRegisters);
        }
        let final_pc = facts
            .last()
            .ok_or(BinaryJoltProverError::RowCount {
                expected: 1,
                bits: 0,
                words: 0,
            })?
            .next_pc;
        let final_ram = Self::initial_state(&layout, &initial_ram)?;
        let mut pending = Self::prepare_with_ram(
            layout,
            bytecode,
            ReplayBits::Blank(facts.len()),
            initial_ram,
            final_ram,
            final_pc,
        )?;
        pending.initial_registers = initial_registers;
        pending.ram_ports = ram_ports;
        pending.replay_captured(Some(facts), gf_pairs)
    }

    /// Validates sparse words in slice order and allocates their dense initial RAM image.
    /// Returns the first malformed word or a typed allocation error.
    pub fn initial_state(
        layout: &Layout,
        initial_ram: &[(u64, u64)],
    ) -> Result<Vec<u64>, BinaryJoltProverError> {
        const CHUNK_WORDS: usize = 4096;
        let count = Self::ram_words(layout)?;
        if initial_ram.len() < 2 * CHUNK_WORDS || rayon::current_num_threads() == 1 {
            return Self::serial_initial_state(layout, initial_ram, count);
        }
        let invalid = initial_ram
            .par_chunks(CHUNK_WORDS)
            .enumerate()
            .map(|(chunk, words)| {
                let previous = (chunk * CHUNK_WORDS)
                    .checked_sub(1)
                    .and_then(|index| initial_ram.get(index))
                    .map(|&(index, _)| index);
                Self::initial_ram_fault(words, previous, count)
            })
            .find_first(Option::is_some)
            .flatten();
        if let Some(index) = invalid {
            return Err(BinaryJoltProverError::InitialRam { index });
        }
        let mut ram = Self::reserve_initial_ram(layout, count)?;
        if count >= PARALLEL_WITNESS_ROWS {
            (0..count)
                .into_par_iter()
                .map(|_| 0_u64)
                .collect_into_vec(&mut ram);
            ram.par_chunks_mut(CHUNK_WORDS)
                .enumerate()
                .try_for_each(|(chunk, words)| {
                    let start = (chunk * CHUNK_WORDS) as u64;
                    let end = start + words.len() as u64;
                    let first = initial_ram.partition_point(|&(index, _)| index < start);
                    let last = initial_ram.partition_point(|&(index, _)| index < end);
                    for &(index, value) in &initial_ram[first..last] {
                        *words
                            .get_mut((index - start) as usize)
                            .ok_or(BinaryJoltProverError::InitialRam { index })? = value;
                    }
                    Ok::<_, BinaryJoltProverError>(())
                })?;
        } else {
            ram.resize(count, 0);
            for &(index, value) in initial_ram {
                *ram.get_mut(index as usize)
                    .ok_or(BinaryJoltProverError::InitialRam { index })? = value;
            }
        }
        Ok(ram)
    }

    #[inline(never)]
    fn serial_initial_state(
        layout: &Layout,
        initial_ram: &[(u64, u64)],
        count: usize,
    ) -> Result<Vec<u64>, BinaryJoltProverError> {
        if let Some(index) = Self::initial_ram_fault(initial_ram, None, count) {
            return Err(BinaryJoltProverError::InitialRam { index });
        }
        let mut ram = Self::reserve_initial_ram(layout, count)?;
        ram.resize(count, 0);
        for &(index, value) in initial_ram {
            *ram.get_mut(index as usize)
                .ok_or(BinaryJoltProverError::InitialRam { index })? = value;
        }
        Ok(ram)
    }

    #[inline]
    fn initial_ram_fault(
        words: &[(u64, u64)],
        mut previous: Option<u64>,
        count: usize,
    ) -> Option<u64> {
        for &(index, value) in words {
            if value == 0 || index >= count as u64 || previous.is_some_and(|p| p >= index) {
                return Some(index);
            }
            previous = Some(index);
        }
        None
    }

    #[inline]
    fn reserve_initial_ram(
        layout: &Layout,
        count: usize,
    ) -> Result<Vec<u64>, BinaryJoltProverError> {
        let mut ram = Vec::new();
        ram.try_reserve_exact(count)
            .map_err(|source| BinaryJoltProverError::RamAllocation {
                log_K_ram: layout.log_K_ram(),
                source,
            })?;
        Ok(ram)
    }

    fn prepare(
        layout: Layout,
        bytecode: StaticBytecode,
        bits: Arc<[BitsRow]>,
        initial_ram: Vec<(u64, u64)>,
        final_pc: u64,
    ) -> Result<PendingWitness, BinaryJoltProverError> {
        Self::check_trace_rows(bits.len(), layout.log_sheets())?;
        let final_ram = Self::initial_state(&layout, &initial_ram)?;
        Self::prepare_with_ram(
            layout,
            bytecode,
            ReplayBits::Retained(bits),
            initial_ram,
            final_ram,
            final_pc,
        )
    }

    fn prepare_with_ram(
        layout: Layout,
        bytecode: StaticBytecode,
        bits: ReplayBits,
        initial_ram: Vec<(u64, u64)>,
        final_ram: Vec<u64>,
        final_pc: u64,
    ) -> Result<PendingWitness, BinaryJoltProverError> {
        let count = bits.cycle_count(layout.log_sheets())?;
        if !count.is_power_of_two() {
            let expected =
                count
                    .checked_next_power_of_two()
                    .ok_or(BinaryJoltProverError::TraceDimension {
                        log_T: usize::BITS as usize,
                    })?;
            return Err(BinaryJoltProverError::RowCount {
                expected,
                bits: count,
                words: 0,
            });
        }
        let _ = BitsBuilder::new(&layout, bytecode.bytecode())?;
        let _ = bytecode.bytecode().final_pc_index(final_pc)?;
        let parallel = count >= PARALLEL_WITNESS_ROWS && rayon::current_num_threads() > 1;
        let trace_layout = Arc::new(TraceLayout::new(&layout));
        let narrow = trace_layout.fields().packed::<u64>().is_ok();
        let columns = || {
            if narrow {
                HostTraceColumns::allocate(count).map(HostColumns::Narrow)
            } else {
                HostTraceColumns::allocate(count).map(HostColumns::Wide)
            }
        };
        let (bits, columns) = if parallel {
            rayon::join(|| bits.materialize(layout.log_sheets()), columns)
        } else {
            (bits.materialize(layout.log_sheets()), columns())
        };
        let initial_registers = vec![0; layout.configuration().register_count()];
        Ok(PendingWitness {
            initial_registers,
            layout,
            trace_layout,
            bytecode,
            bits,
            columns: columns.map_err(BinaryJoltKernelError::from)?,
            ram_ports: RamPortEvents::EMPTY,
            initial_ram,
            final_ram,
            final_pc,
        })
    }

    pub(crate) fn ram_words(layout: &Layout) -> Result<usize, BinaryJoltProverError> {
        1_usize
            .checked_shl(layout.log_K_ram() as u32)
            .ok_or(BinaryJoltProverError::RamDimension {
                log_K_ram: layout.log_K_ram(),
            })
    }

    /// Rejects rows whose cycle count, rounded up to whole sheet groups, exceeds `2^LOG_T_MAX`.
    fn check_trace_rows(rows: usize, log_sheets: usize) -> Result<(), BinaryJoltProverError> {
        let cycles = rows.div_ceil(1 << log_sheets);
        if cycles > 1 << LOG_T_MAX {
            let log_t = u64::from((cycles - 1).bit_width());
            return Err(BinaryJoltVerifierError::from(TraceExponentError { log_t }).into());
        }
        Ok(())
    }

    /// Checks the retained final RAM against every public I/O-mask word in ascending order.
    /// Returns a layout or RAM-length error first, otherwise the first differing word; omitted
    /// public segments contribute zero.
    pub fn check_outputs<S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
    ) -> Result<(), BinaryJoltProverError> {
        Self::check_output_state(&self.layout, &self.final_ram, checked)
    }

    pub(crate) fn check_output_state<S: BitsCommitmentScheme>(
        witness_layout: &Layout,
        final_ram: &[u64],
        checked: &CheckedInputs<'_, S>,
    ) -> Result<(), BinaryJoltProverError> {
        let layout = checked.layout();
        if witness_layout.log_K_bytecode() != layout.log_K_bytecode()
            || witness_layout.log_K_ram() != layout.log_K_ram()
            || witness_layout.lowest_address() != layout.lowest_address()
        {
            return Err(BinaryJoltProverError::OutputLayoutMismatch);
        }
        let expected = Self::ram_words(layout)?;
        if final_ram.len() != expected {
            return Err(BinaryJoltProverError::FinalRamLength {
                expected,
                found: final_ram.len(),
            });
        }
        let io = checked.io();
        for index in io.io_mask_start..io.io_mask_end {
            let expected = io
                .segments
                .iter()
                .find_map(|segment| {
                    index
                        .checked_sub(segment.start_index)
                        .and_then(|offset| usize::try_from(offset).ok())
                        .and_then(|offset| segment.words.get(offset))
                        .copied()
                })
                .unwrap_or(0);
            let found = final_ram[index as usize];
            if expected != found {
                return Err(BinaryJoltProverError::OutputMismatch {
                    index: index as u64,
                    expected,
                    found,
                });
            }
        }
        Ok(())
    }
}
/// Borrowed witness plane used by the RV64I stage kernels without cloning trace storage.
pub struct BinaryJoltPlane;
impl<F: JoltField> WitnessPlane<F> for BinaryJoltPlane {
    type Witness<'w>
        = BinaryWitnessView<'w>
    where
        F: 'w;
    type Ref<'w>
        = BinaryWitnessView<'w>
    where
        F: 'w;

    fn view<'w, 'a: 'w>(witness: &'w Self::Witness<'a>) -> Self::Ref<'w> {
        *witness
    }
}
