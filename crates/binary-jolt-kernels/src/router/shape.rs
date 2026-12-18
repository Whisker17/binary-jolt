//! Checked router source lists and low-first variable maps shared by every router phase.

use super::cycle::WeightedMiss;
use crate::packed::pool::PoolError;
use crate::packed::scatter::ScatterError;
use crate::par::{CycleChunks, ParError};
use crate::round::RoundError;
use crate::source::{CycleSource, RowDigitError, RowDigits, SourceDimensions, ValidatedTrace};
#[cfg(feature = "allocative")]
use allocative::Allocative;
pub use binary_jolt_arith::RouteEntry;
use jolt_kernel_algorithms::lazy_ra::LazyRaError;
use rayon::prelude::*;
#[cfg(feature = "test-utils")]
use std::ops::Range;
use std::sync::Mutex;
use thiserror::Error;

pub(crate) const BIT_VARIABLES: usize = 6;

/// One source bit; absent digits contribute zero to both digit entry kinds.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "allocative", derive(Allocative))]
pub enum BitEntry {
    Indicator { column: usize, value: usize },
    DigitBit { column: usize, bit: usize },
    One,
    Zero,
}

/// A 64-bit source word; unspecified entries of `Bits` are zero.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "allocative", derive(Allocative))]
pub enum WordSource {
    Trace(usize),
    Bytecode(usize),
    Bits(Vec<BitEntry>),
    Zero,
}

/// A one-hot digit factor, with its low-first index bits in the stated slots.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "allocative", derive(Allocative))]
pub struct SelectorFactor {
    pub column: usize,
    pub slots: Vec<usize>,
}

/// The variable at one occupied slot. Selector bits are low-first within a factor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "allocative", derive(Allocative))]
pub enum SlotVariable {
    Bit(usize),
    Word(usize),
    Selector { factor: usize, bit: usize },
}

/// A router shape's selector read from bytecode rows through [`RowDigits`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct RowSelector {
    factors: [(RowDigits, usize); 3],
    len: usize,
}

impl RowSelector {
    /// Factors are read in order and the first out-of-range digit is the error.
    #[inline]
    pub(crate) fn read<S: CycleSource + ?Sized>(
        &self,
        source: &S,
        row: usize,
    ) -> Result<Option<usize>, RowDigitError> {
        let mut selector = 0;
        for &(reader, shift) in &self.factors[..self.len] {
            let Some(digit) = reader.read(source, row)? else {
                return Ok(None);
            };
            selector |= digit << shift;
        }
        Ok(Some(selector))
    }
}

/// Invalid router geometry, source references or pass storage.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum RouterError {
    #[error("at least one router shape is required")]
    EmptyShapes,
    #[error("shape has {actual} slots, expected the common slot count {expected}")]
    SlotCount { expected: usize, actual: usize },
    #[error("router final values were read before completion")]
    Unfinished,
    #[error("router group columns {actual:?} differ from expected {expected:?}")]
    GroupColumns {
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    #[error("router group column {column} has width {actual}, expected {expected} factor slots")]
    GroupWidth {
        column: usize,
        expected: usize,
        actual: usize,
    },
    #[error("trace word {word} has no retained lift")]
    MissingRetainedWord { word: usize },
    #[error(transparent)]
    Round(#[from] RoundError),
    /// No public rejecting input reaches this variant: construction validates
    /// the compact source dimensions and index bounds before the lazy family.
    #[error(transparent)]
    LazyRa(#[from] LazyRaError),
    /// No public rejecting input reaches this variant: claims_pass allocates
    /// both scatter buffers at the checked plan dimensions.
    #[error(transparent)]
    Scatter(#[from] ScatterError),
    /// No public rejecting input reaches this variant: router passes validate
    /// point dimensions and use the validated nonzero power-of-two cycle count
    /// before constructing cycle geometry.
    #[error(transparent)]
    Geometry(#[from] ParError),
    #[error("source list length {len} is not a nonzero power of two")]
    SourceListLength { len: usize },
    #[error("source word {slot} has {entries} bit entries, exceeding 64")]
    BitsEntries { slot: usize, entries: usize },
    #[error("factor count {count} is outside 1..=3")]
    Factors { count: usize },
    #[error("source list needs {expected} word variables, got {actual}")]
    WordVariables { expected: usize, actual: usize },
    #[error("slot {slot} is repeated")]
    SlotRepeated { slot: usize },
    #[error("slot {slot} is outside {slots} slots")]
    SlotRange { slot: usize, slots: usize },
    #[error("route {triple:?} has {axis} index outside {bound}")]
    Route {
        triple: (usize, usize, usize),
        axis: &'static str,
        bound: usize,
    },
    #[error("{bank} word {index} is outside {words} words")]
    WordIndex {
        bank: &'static str,
        index: usize,
        words: usize,
    },
    #[error("column {column} is outside {columns} columns")]
    Column { column: usize, columns: usize },
    #[error("factor column {column} needs {expected} slots, got {actual}")]
    FactorWidth {
        column: usize,
        expected: usize,
        actual: usize,
    },
    #[error("{kind} entry {value} is outside bound {bound} on column {column}")]
    Entry {
        column: usize,
        kind: &'static str,
        value: usize,
        bound: usize,
    },
    #[error("point has {actual} coordinates, expected {expected}")]
    PointLength { expected: usize, actual: usize },
    #[error("{table} table has {actual} elements, expected {expected}")]
    TableLength {
        table: &'static str,
        expected: usize,
        actual: usize,
    },
    #[error("dimension {variables} cannot represent a field table")]
    Dimension { variables: usize },
    #[error("layout selector {selector} is repeated or outside {bound} values for shape {shape}")]
    Layout {
        shape: usize,
        selector: usize,
        bound: usize,
    },
    /// Fold scratch for the checked histogram entry counts could not be reserved.
    #[error(transparent)]
    Pool(#[from] PoolError),
    #[error("router cycle group selects no members")]
    EmptyGroup,
    #[error("router cycle group slot {slot} is outside {slots} shapes")]
    GroupSlot { slot: usize, slots: usize },
    #[error("router cycle group slot {slot} is selected twice")]
    DuplicateGroupSlot { slot: usize },
    #[error("router cycle group slot {slot} is not selected")]
    UnselectedGroupSlot { slot: usize },
    #[error("router cycle group is already configured")]
    GroupAlreadyConfigured,
    #[error("router cycle group is not configured")]
    GroupNotConfigured,
    #[error("router cycle group round {round} received an invalid previous challenge or acknowledgement")]
    GroupTransition { round: usize },
    #[error("router cycle group received an invalid final challenge or acknowledgement")]
    GroupFinalTransition,
    #[error("router cycle members are computed only by their registered group")]
    GroupExecutionRequired,
    #[error("router cycle members do not form the weighted recipe: {miss:?}")]
    Unweighted { miss: WeightedMiss },
    /// A device evaluator folds the additive column into the branch term, so
    /// the column must be the branch shape's, active exactly with it.
    #[error(
        "the additive column of shape {shape} does not fold into the branch term of shape {branch}"
    )]
    AdditiveFold { shape: usize, branch: usize },
    /// A resident additive column lives with the evaluator that produced it;
    /// only an evaluator of host flags reads a column on the host.
    #[error("the additive column is resident on its evaluator and has no host flags")]
    ResidentAdditive,
    #[error(transparent)]
    RowDigit(#[from] RowDigitError),
}

/// The source list, variable geometry and routing support checked by `RouterShape::new`.
/// Word and factor slots list their index bits low first; bit variables occupy
/// slots 0 through 5 by definition. Source references are checked by each pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RouterShapeRequest {
    pub slots: usize,
    pub sources: Vec<WordSource>,
    pub factors: Vec<SelectorFactor>,
    pub word_slots: Vec<usize>,
    pub log_outputs: usize,
    pub route: Vec<RouteEntry>,
}

/// Immutable source list, factors and routing tensor geometry.
/// `new` checks source-independent bounds; the passes check source references.
/// Association with the intended public relation is required of the caller,
/// not checked here, and detected by the verifier.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "allocative", derive(Allocative))]
pub struct RouterShape {
    slots: usize,
    sources: Vec<WordSource>,
    factors: Vec<SelectorFactor>,
    factor_indices: [(usize, usize); 3],
    word_slots: Vec<usize>,
    slot_map: Vec<(usize, SlotVariable)>,
    idle: Vec<usize>,
    log_outputs: usize,
    route: Vec<RouteEntry>,
}

pub(crate) fn table_len(variables: usize) -> Result<usize, RouterError> {
    if variables >= usize::BITS as usize - 5 {
        return Err(RouterError::Dimension { variables });
    }
    Ok(1 << variables)
}

impl RouterShape {
    /// Validates the complete source list, distinct slots, bit slots 0–5, and every
    /// route entry. Factor slots and word slots list their index bits low first.
    /// `route` is a set: repeated entries are removed.
    pub fn new(request: RouterShapeRequest) -> Result<Self, RouterError> {
        let RouterShapeRequest {
            slots,
            sources,
            factors,
            word_slots,
            log_outputs,
            mut route,
        } = request;
        if !sources.len().is_power_of_two() {
            return Err(RouterError::SourceListLength { len: sources.len() });
        }
        for (slot, word) in sources.iter().enumerate() {
            if let WordSource::Bits(entries) = word {
                if entries.len() > 64 {
                    return Err(RouterError::BitsEntries {
                        slot,
                        entries: entries.len(),
                    });
                }
            }
        }
        if !(1..=3).contains(&factors.len()) {
            return Err(RouterError::Factors {
                count: factors.len(),
            });
        }
        let expected = sources.len().ilog2() as usize;
        if word_slots.len() != expected {
            return Err(RouterError::WordVariables {
                expected,
                actual: word_slots.len(),
            });
        }
        let _ = table_len(slots)?;
        let _ = table_len(log_outputs)?;
        let mut slot_map = Vec::new();
        for bit in 0..BIT_VARIABLES {
            slot_map.push((bit, SlotVariable::Bit(bit)));
        }
        slot_map.extend(
            word_slots
                .iter()
                .enumerate()
                .map(|(bit, &slot)| (slot, SlotVariable::Word(bit))),
        );
        for (factor, value) in factors.iter().enumerate() {
            slot_map.extend(
                value
                    .slots
                    .iter()
                    .enumerate()
                    .map(|(bit, &slot)| (slot, SlotVariable::Selector { factor, bit })),
            );
        }
        slot_map.sort_unstable_by_key(|&(slot, _)| slot);
        for (index, &(slot, _)) in slot_map.iter().enumerate() {
            if slot >= slots {
                return Err(RouterError::SlotRange { slot, slots });
            }
            if index != 0 && slot == slot_map[index - 1].0 {
                return Err(RouterError::SlotRepeated { slot });
            }
        }
        let selectors = table_len(factors.iter().map(|f| f.slots.len()).sum())?;
        let source_bits = table_len(BIT_VARIABLES + expected)?;
        for &entry in &route {
            for (axis, value, bound) in [
                ("output", entry.column, 1 << log_outputs),
                ("source", entry.source, source_bits),
                ("selector", entry.selector, selectors),
            ] {
                if value >= bound {
                    return Err(RouterError::Route {
                        triple: (entry.column, entry.source, entry.selector),
                        axis,
                        bound,
                    });
                }
            }
        }
        route.sort_unstable();
        route.dedup();
        let idle = (0..slots)
            .filter(|slot| !slot_map.iter().any(|&(used, _)| used == *slot))
            .collect();
        let mut factor_indices = [(0, 0); 3];
        let mut shift = 0;
        for (index, factor) in factors.iter().enumerate() {
            factor_indices[index] = (factor.column, shift);
            shift += factor.slots.len();
        }
        Ok(Self {
            slots,
            sources,
            factors,
            factor_indices,
            word_slots,
            slot_map,
            idle,
            log_outputs,
            route,
        })
    }

    /// Number of shared short-sumcheck slots, including idle slots.
    pub fn slots(&self) -> usize {
        self.slots
    }
    /// Source words in source-list order.
    pub fn sources(&self) -> &[WordSource] {
        &self.sources
    }
    /// Factors in mixed-radix order, low factor first.
    pub fn factors(&self) -> &[SelectorFactor] {
        &self.factors
    }
    /// Word index bits, low first.
    pub fn word_slots(&self) -> &[usize] {
        &self.word_slots
    }
    /// Occupied slots in increasing order, the Fold table's variable order.
    pub fn slot_map(&self) -> &[(usize, SlotVariable)] {
        &self.slot_map
    }
    /// Unoccupied short-sumcheck slots in increasing order.
    pub fn idle_slots(&self) -> &[usize] {
        &self.idle
    }
    /// Base-two logarithm of the output domain.
    pub fn log_outputs(&self) -> usize {
        self.log_outputs
    }
    /// The checked, sorted routing support; fold construction never reads it.
    pub fn route(&self) -> &[RouteEntry] {
        &self.route
    }
    /// Number of mixed-radix selector values, including unreachable values.
    pub fn selectors(&self) -> usize {
        1 << self.factors.iter().map(|f| f.slots.len()).sum::<usize>()
    }
    /// Complete Fold table length in increasing slot order.
    pub fn fold_len(&self) -> usize {
        1 << self.slot_map.len()
    }

    /// Packs the source and selector of a fold entry in slot order.
    pub fn fold_index(&self, source: usize, selector: usize) -> usize {
        self.slot_map
            .iter()
            .enumerate()
            .fold(0, |index, (position, &(_, variable))| {
                let value = match variable {
                    SlotVariable::Bit(bit) => (source >> bit) & 1,
                    SlotVariable::Word(bit) => (source >> (BIT_VARIABLES + bit)) & 1,
                    SlotVariable::Selector { factor, bit } => {
                        (selector >> (self.factor_indices[factor].1 + bit)) & 1
                    }
                };
                index | (value << position)
            })
    }

    pub(crate) fn check_source<S: CycleSource>(&self, source: &S) -> Result<(), RouterError> {
        self.check_dimensions(&SourceDimensions::from_source(source))
    }
    pub(crate) fn check_dimensions(&self, source: &SourceDimensions) -> Result<(), RouterError> {
        let check_column = |column| {
            if column >= source.digit_columns() {
                Err(RouterError::Column {
                    column,
                    columns: source.digit_columns(),
                })
            } else {
                Ok(())
            }
        };
        for f in &self.factors {
            check_column(f.column)?;
            if f.slots.len() != source.bits(f.column) {
                return Err(RouterError::FactorWidth {
                    column: f.column,
                    expected: source.bits(f.column),
                    actual: f.slots.len(),
                });
            }
        }
        for word in &self.sources {
            match word {
                WordSource::Trace(index) | WordSource::Bytecode(index) => {
                    let (bank, words) = if matches!(word, WordSource::Trace(_)) {
                        ("trace", source.trace_words())
                    } else {
                        ("bytecode", source.bytecode_words())
                    };
                    if *index >= words {
                        return Err(RouterError::WordIndex {
                            bank,
                            index: *index,
                            words,
                        });
                    }
                }
                WordSource::Bits(entries) => {
                    for entry in entries {
                        match *entry {
                            BitEntry::Indicator { column, value } => {
                                check_column(column)?;
                                let bound = 1 << source.bits(column);
                                if value >= bound {
                                    return Err(RouterError::Entry {
                                        column,
                                        kind: "indicator",
                                        value,
                                        bound,
                                    });
                                }
                            }
                            BitEntry::DigitBit { column, bit } => {
                                check_column(column)?;
                                let bound = source.bits(column);
                                if bit >= bound {
                                    return Err(RouterError::Entry {
                                        column,
                                        kind: "digit bit",
                                        value: bit,
                                        bound,
                                    });
                                }
                            }
                            BitEntry::One | BitEntry::Zero => {}
                        }
                    }
                }
                WordSource::Zero => {}
            }
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn selector_with(&self, value: impl Fn(usize) -> Option<usize>) -> Option<usize> {
        let digit = |factor: usize| {
            let (column, shift) = self.factor_indices[factor];
            Some(value(column)? << shift)
        };
        let first = digit(0)?;
        match self.factors.len() {
            1 => Some(first),
            2 => Some(first | digit(1)?),
            _ => Some(first | digit(1)? | digit(2)?),
        }
    }

    /// Checked readers for this shape's factor digits on bytecode rows. The
    /// shape must be checked against `source`.
    pub(crate) fn row_selector<S: CycleSource + ?Sized>(&self, source: &S) -> RowSelector {
        RowSelector {
            factors: self
                .factor_indices
                .map(|(column, shift)| (RowDigits::new(source, column), shift)),
            len: self.factors.len(),
        }
    }
}

/// Counts cycles that spell each selector; absent factors do not contribute.
/// The source is validated, and all shape source references are checked here.
/// Select frequent values by descending count, breaking ties by increasing value.
pub fn selector_counts<S: CycleSource>(
    source: &ValidatedTrace<S>,
    shape: &RouterShape,
) -> Result<Vec<usize>, RouterError> {
    let source = source.source();
    shape.check_source(source.as_ref())?;
    let geometry = CycleChunks::new(source.cycles().ilog2() as usize, 0).map_err(|_| {
        RouterError::Dimension {
            variables: source.cycles().ilog2() as usize,
        }
    })?;
    let workers: Vec<_> = (0..rayon::current_num_threads())
        .map(|_| Mutex::new(vec![0; shape.selectors()]))
        .collect();
    (0..geometry.len() / geometry.chunk_len())
        .into_par_iter()
        .for_each(|chunk| {
            let worker = rayon::current_thread_index().unwrap_or(0);
            let mut counts = workers[worker]
                .lock()
                .unwrap_or_else(|err| err.into_inner());
            let start = chunk * geometry.chunk_len();
            for cycle in start..start + geometry.chunk_len() {
                if let Some(h) = shape.selector_with(|column| source.digit(column, cycle)) {
                    counts[h] += 1;
                }
            }
        });
    let mut counts = vec![0; shape.selectors()];
    for worker in workers {
        let partial = worker.into_inner().unwrap_or_else(|err| err.into_inner());
        for (count, partial) in counts.iter_mut().zip(partial) {
            *count += partial;
        }
    }
    Ok(counts)
}

/// The five protocol source lists and slot maps over `SyntheticTrace` columns, in
/// Variant, Shift, Memory, Compare, Branch order. Routing supports start empty;
/// callers construct their public tensors separately. No relation type is used.
#[cfg(feature = "test-utils")]
pub fn synthetic_router_shapes() -> Result<Vec<RouterShape>, RouterError> {
    use binary_jolt_arith::Variant;
    // The verifier's `routes::SHORT_VARIABLES`, which this crate cannot name.
    const SLOTS: usize = 17;
    let mut entries = Vec::new();
    for column in 5..12 {
        for value in 1..if column < 10 { 16 } else { 8 } {
            entries.push(BitEntry::Indicator { column, value });
        }
    }
    for column in 18..21 {
        entries.push(BitEntry::Indicator { column, value: 0 });
    }
    entries.push(BitEntry::One);
    let mut variant = vec![
        WordSource::Trace(0),
        WordSource::Trace(1),
        WordSource::Trace(2),
        WordSource::Bytecode(0),
        WordSource::Bytecode(1),
        WordSource::Bytecode(2),
        WordSource::Bytecode(3),
        WordSource::Trace(4),
        WordSource::Trace(5),
    ];
    variant.extend(
        entries
            .chunks(64)
            .map(|entries| WordSource::Bits(entries.to_vec())),
    );
    variant.resize(16, WordSource::Zero);
    let factor = |column, slots: Range<usize>| SelectorFactor {
        column,
        slots: slots.collect(),
    };
    Ok(vec![
        RouterShape::new(RouterShapeRequest {
            slots: SLOTS,
            sources: variant,
            factors: vec![factor(12, 10..10 + Variant::SELECTOR_BITS)],
            word_slots: vec![6, 7, 8, 9],
            log_outputs: 10,
            route: vec![],
        })?,
        RouterShape::new(RouterShapeRequest {
            slots: SLOTS,
            sources: vec![WordSource::Trace(0)],
            factors: vec![factor(10, 6..9), factor(11, 9..12), factor(13, 12..15)],
            word_slots: vec![],
            log_outputs: 10,
            route: vec![],
        })?,
        RouterShape::new(RouterShapeRequest {
            slots: SLOTS,
            sources: vec![WordSource::Trace(3), WordSource::Trace(1)],
            factors: vec![factor(10, 6..9), factor(14, 11..15)],
            word_slots: vec![9],
            log_outputs: 10,
            route: vec![],
        })?,
        RouterShape::new(RouterShapeRequest {
            slots: SLOTS,
            sources: vec![
                WordSource::Trace(0),
                WordSource::Trace(1),
                WordSource::Bytecode(0),
                WordSource::Bits(vec![BitEntry::One]),
            ],
            factors: vec![factor(10, 6..9), factor(11, 9..12), factor(15, 14..SLOTS)],
            word_slots: vec![12, 13],
            log_outputs: 10,
            route: vec![],
        })?,
        RouterShape::new(RouterShapeRequest {
            slots: SLOTS,
            sources: vec![WordSource::Bytecode(1), WordSource::Bytecode(2)],
            factors: vec![factor(16, 7..7), factor(19, 7..7)],
            word_slots: vec![6],
            log_outputs: 10,
            route: vec![],
        })?,
    ])
}
