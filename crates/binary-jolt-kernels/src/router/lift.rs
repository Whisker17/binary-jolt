//! Source lifting sums out bit and word variables and retains shared trace-word lifts.

mod cycles;
mod deferred;
mod extras;
mod sparse;
mod tables;
mod tail;
pub(crate) use deferred::CycleLiftScratch;
pub use deferred::{source_lift_deferred, source_lift_deferred_with, DeferredCycleLift};
pub(crate) use extras::DeferredExtras;
pub(crate) use sparse::SparseTileCursors;
pub(crate) use tables::{BoundLifts, ScaledTable};

use crate::round::bind_pair;
use cycles::bind_f128_4;

use binary_jolt_arith::{fill_subset_sums, subset_sum_table, BitLinearMap};
use jolt_field::{Accumulator, F128Accumulator, F128};
use rayon::prelude::*;
use std::sync::OnceLock;

use super::shape::{table_len, BitEntry, RouterError, RouterShape, WordSource, BIT_VARIABLES};
use crate::round::eq::eq_table;
use crate::source::{CycleSource, SourceDimensions, ValidatedTrace};

const ZERO: F128 = F128::from_raw(0);
const ONE: F128 = F128::from_raw(1);
pub(crate) const TILE: usize = 32;
const SHAPES_PER_TILE: usize = 8;

/// The lifted source words of one tile of consecutive cycles, in the word order
/// an extra-source setup callback receives.
#[derive(Clone, Copy)]
pub struct WordTile<'a> {
    words: TileWords<'a>,
    count: usize,
}

#[derive(Clone, Copy)]
enum TileWords<'a> {
    Ready(&'a [[F128; TILE]]),
    Lazy {
        slots: &'a [OnceLock<[F128; TILE]>],
        source: &'a dyn CycleSource,
        trace: &'a [WordPlan],
        lifts: &'a BoundLifts,
        start: usize,
    },
}

impl<'a> WordTile<'a> {
    fn ready(words: &'a [[F128; TILE]], count: usize) -> Self {
        Self {
            words: TileWords::Ready(words),
            count,
        }
    }

    /// The lifts of the word in `slot` at this tile's cycles.
    pub fn word(&self, slot: usize) -> &'a [F128] {
        let values = match self.words {
            TileWords::Ready(words) => &words[slot],
            TileWords::Lazy {
                slots,
                source,
                trace,
                lifts,
                start,
            } => slots[slot].get_or_init(|| {
                let mut raw = [0; TILE];
                source.trace_word_block(trace[slot].word, start, &mut raw[..self.count]);
                let mut values = [ZERO; TILE];
                cycles::lift_words(lifts, &raw[..self.count], &mut values);
                values
            }),
        };
        &values[..self.count]
    }
}

/// Trace-word lifts at the common bit point. Retained tables are in
/// `word_indices()` order. Tile-only words can be lifted again in the claims pass.
/// Agreement with the source subsequently passed to `claims_pass` is required
/// of the caller, not checked. Detection rests on the verifier's final evaluation
/// check against the committed source, with the sum-check's soundness error.
pub struct RetainedWordLifts {
    pub(crate) lift: BitLinearMap<F128>,
    pub(crate) words: Vec<usize>,
    pub(crate) tables: Vec<Vec<F128>>,
    pub(crate) tile_only: Vec<usize>,
}

impl RetainedWordLifts {
    /// Uses the common bit-point map without materializing another word column.
    pub fn lift_word(&self, word: u64) -> F128 {
        self.lift.evaluate(word)
    }

    /// Transfers a retained primitive table to the native cycle source bank.
    pub fn take_word(&mut self, word: usize) -> Option<Vec<F128>> {
        let index = self.words.binary_search(&word).ok()?;
        let _ = self.words.remove(index);
        Some(self.tables.remove(index))
    }

    /// Borrows a retained primitive without relifting or copying its cycle table.
    pub fn word(&self, word: usize) -> Option<&[F128]> {
        let index = self.words.binary_search(&word).ok()?;
        self.tables.get(index).map(Vec::as_slice)
    }

    /// Retained source word indices, sorted increasingly without repetitions.
    pub fn word_indices(&self) -> &[usize] {
        &self.words
    }

    /// The complete lifted cycle tables, in `word_indices()` order.
    pub fn tables(&self) -> &[Vec<F128>] {
        &self.tables
    }

    /// Lifts each of `columns`, one trace word per cycle, once at the six-coordinate
    /// low-variable-first bit point `bit_point`, with the byte tables the router's
    /// source lift builds. The tables are in column order and `word_indices()` is
    /// `0..columns.len()`. Each word is one table walk of eight byte lookups.
    pub fn lift_columns(bit_point: &[F128], columns: &[&[u64]]) -> Result<Self, RouterError> {
        if bit_point.len() != BIT_VARIABLES {
            return Err(RouterError::PointLength {
                expected: BIT_VARIABLES,
                actual: bit_point.len(),
            });
        }
        let bit_weights = eq_table(bit_point, None);
        let lift = BitLinearMap::new(&std::array::from_fn(|bit| bit_weights[bit]));
        let tables = columns
            .iter()
            .map(|column| {
                column
                    .par_iter()
                    .with_min_len(1 << 12)
                    .map(|&word| lift.evaluate(word))
                    .collect()
            })
            .collect();
        Ok(Self {
            lift,
            words: (0..columns.len()).collect(),
            tables,
            tile_only: Vec::new(),
        })
    }

    /// Moves one complete lifted cycle table without copying its allocation.
    /// All other tables are dropped; an unretained source word returns `None`.
    pub fn into_word(self, word: usize) -> Option<Vec<F128>> {
        let index = self.words.binary_search(&word).ok()?;
        self.tables.into_iter().nth(index)
    }
}

/// Source tables in shape order and retained trace-word tables for claims.
/// Kept under `test-utils` only while held `tests/routers/cycle.rs` still calls [`source_lift`].
#[cfg(feature = "test-utils")]
pub struct SourceLiftOutput {
    pub source_tables: Vec<Vec<F128>>,
    pub lifts: RetainedWordLifts,
}

#[derive(Clone, Copy)]
struct Term {
    shape: usize,
    coefficient: F128,
}
struct WordPlan {
    word: usize,
    terms: Vec<Term>,
}
struct DigitPlan {
    column: usize,
    table: Vec<F128>,
    /// Coefficients of the digit's bits while the shape compiles, empty when the shape reads
    /// no bit of the digit. Their subset sums are added to `table`, and the vector is
    /// released, once the shape's entries are read.
    bit_weights: Vec<F128>,
}
struct FlagEntry {
    column: usize,
    coefficient: F128,
}
struct Flags<const N: usize, const SIZE: usize> {
    columns: [usize; N],
    table: [F128; SIZE],
}
impl<const N: usize, const SIZE: usize> Flags<N, SIZE> {
    fn new(entries: &[FlagEntry; N]) -> Self {
        const { assert!(SIZE == 1 << N) };
        Self {
            columns: std::array::from_fn(|index| entries[index].column),
            table: subset_sum_table(&entries.each_ref().map(|entry| entry.coefficient)),
        }
    }
    /// Each flag's column and coefficient, the table entry of its own bit.
    fn entries(&self) -> impl Iterator<Item = (usize, F128)> + '_ {
        self.columns
            .iter()
            .enumerate()
            .map(|(bit, &column)| (column, self.table[1 << bit]))
    }
    #[inline(always)]
    fn eval(&self, row: &[u16]) -> F128 {
        let mut index = 0;
        for (bit, &column) in self.columns.iter().enumerate() {
            index |= usize::from(row[column] != 0) << bit;
        }
        self.table[index & (SIZE - 1)]
    }
}
struct ShapePlan {
    constant: F128,
    trace_terms: usize,
    bytecode_terms: usize,
    row_table: Option<usize>,
    direct_trace: bool,
    digits: Vec<DigitPlan>,
    flags_one: Vec<Flags<1, 2>>,
    flags_two: Vec<Flags<2, 4>>,
    flags_three: Vec<Flags<3, 8>>,
}
struct TileSums {
    indices: [Option<usize>; SHAPES_PER_TILE],
    count: usize,
}

impl TileSums {
    fn new(shapes: &[ShapePlan], active: impl Fn(&ShapePlan) -> bool) -> Self {
        let mut indices = [None; SHAPES_PER_TILE];
        let mut count = 0;
        for (index, shape) in shapes.iter().enumerate() {
            if active(shape) {
                indices[index] = Some(count);
                count += 1;
            }
        }
        Self { indices, count }
    }

    #[expect(
        clippy::expect_used,
        reason = "the plan marks every weighted term-bearing shape as active"
    )]
    fn index(&self, shape: usize) -> usize {
        self.indices[shape].expect("weighted term has an accumulator")
    }

    #[inline]
    fn with(&self, body: impl FnOnce(&mut [[F128Accumulator; TILE]])) {
        const { assert!(SHAPES_PER_TILE == 8) };
        debug_assert!(self.count <= SHAPES_PER_TILE);
        match self.count {
            0 => body(&mut []),
            1 => body(&mut [[F128Accumulator::default(); TILE]; 1]),
            2 => body(&mut [[F128Accumulator::default(); TILE]; 2]),
            3 => body(&mut [[F128Accumulator::default(); TILE]; 3]),
            4 => body(&mut [[F128Accumulator::default(); TILE]; 4]),
            5 => body(&mut [[F128Accumulator::default(); TILE]; 5]),
            6 => body(&mut [[F128Accumulator::default(); TILE]; 6]),
            7 => body(&mut [[F128Accumulator::default(); TILE]; 7]),
            _ => body(&mut [[F128Accumulator::default(); TILE]; SHAPES_PER_TILE]),
        }
    }
}

struct Plan {
    shapes: Vec<ShapePlan>,
    trace: Vec<WordPlan>,
    bytecode: Vec<WordPlan>,
}

/// One shape's terms in a [`LiftPlan`].
pub struct ShapeLift {
    pub constant: F128,
    /// One coefficient per [`LiftPlan::trace_words`] entry.
    pub trace: Vec<F128>,
    /// One coefficient per [`LiftPlan::bytecode_words`] entry.
    pub bytecode: Vec<F128>,
    /// One table per [`LiftPlan::columns`] entry, indexed by the encoded digit:
    /// zero for absence and `d + 1` for digit `d`, so `2^bits + 1` entries.
    pub digits: Vec<Vec<F128>>,
}

/// The compiled lift at `x` in numeric form, for a consumer that evaluates it
/// elsewhere. With `L` the [`Self::lift`] map and `r` the cycle's bytecode row,
/// shape `s`'s source at cycle `j` is
/// `constant + Σ_w trace[w]·L(trace_word(w, j)) + Σ_v bytecode[v]·L(bytecode_word(v, r))
///  + Σ_k digits[k][encoded digit of column k at j]`,
/// and the retained lift of trace word `w` is `L(trace_word(w, j))`. This is the
/// sum [`source_lift_deferred`] computes, with the same compiled coefficients.
pub struct LiftPlan {
    lift: BitLinearMap<F128>,
    trace_words: Vec<usize>,
    bytecode_words: Vec<usize>,
    columns: Vec<usize>,
    shapes: Vec<ShapeLift>,
}

impl LiftPlan {
    #[expect(
        clippy::expect_used,
        reason = "the column list is collected from the same shapes it indexes"
    )]
    fn new(
        source: &SourceDimensions,
        shapes: &[RouterShape],
        lift: BitLinearMap<F128>,
        plan: &Plan,
    ) -> Result<Self, RouterError> {
        let columns = lift_columns(shapes);
        let entries = columns
            .iter()
            .map(|&column| Ok(table_len(source.bits(column))? + 1))
            .collect::<Result<Vec<_>, RouterError>>()?;
        let coefficients = |words: &[WordPlan], shape: usize| -> Vec<F128> {
            words
                .iter()
                .map(|word| {
                    word.terms
                        .iter()
                        .find(|term| term.shape == shape)
                        .map_or(ZERO, |term| term.coefficient)
                })
                .collect()
        };
        let shapes = plan
            .shapes
            .iter()
            .enumerate()
            .map(|(index, shape)| {
                let mut digits: Vec<_> = entries.iter().map(|&len| vec![ZERO; len]).collect();
                // A digit table has `table_len(bits) + 1` entries, as above.
                let slot = |column: usize| {
                    columns
                        .binary_search(&column)
                        .expect("columns holds every digit and flag column")
                };
                for digit in &shape.digits {
                    digits[slot(digit.column)].clone_from(&digit.table);
                }
                let flags = shape
                    .flags_one
                    .iter()
                    .flat_map(Flags::entries)
                    .chain(shape.flags_two.iter().flat_map(Flags::entries))
                    .chain(shape.flags_three.iter().flat_map(Flags::entries));
                for (column, coefficient) in flags {
                    // A flag column has no bits: its present digit encodes as one.
                    digits[slot(column)][1] += coefficient;
                }
                ShapeLift {
                    constant: shape.constant,
                    trace: coefficients(&plan.trace, index),
                    bytecode: coefficients(&plan.bytecode, index),
                    digits,
                }
            })
            .collect();
        Ok(Self {
            lift,
            trace_words: plan.trace.iter().map(|word| word.word).collect(),
            bytecode_words: plan.bytecode.iter().map(|word| word.word).collect(),
            columns,
            shapes,
        })
    }

    /// The bit lift at `x[0..6]`.
    pub fn lift(&self) -> &BitLinearMap<F128> {
        &self.lift
    }

    /// Retained trace words, sorted without repetitions, including words whose
    /// coefficients are all zero.
    pub fn trace_words(&self) -> &[usize] {
        &self.trace_words
    }

    /// Bytecode words with a nonzero coefficient in some shape, sorted.
    pub fn bytecode_words(&self) -> &[usize] {
        &self.bytecode_words
    }

    /// Digit columns some shape reads, sorted without repetitions.
    pub fn columns(&self) -> &[usize] {
        &self.columns
    }

    /// One entry per shape, in shape order.
    pub fn shapes(&self) -> &[ShapeLift] {
        &self.shapes
    }
}

impl Plan {
    fn add_word(words: &mut Vec<WordPlan>, word: usize, shape: usize, coefficient: F128) {
        if coefficient == ZERO {
            return;
        }
        if let Some(plan) = words.iter_mut().find(|plan| plan.word == word) {
            if let Some(term) = plan.terms.iter_mut().find(|term| term.shape == shape) {
                term.coefficient += coefficient;
            } else {
                plan.terms.push(Term { shape, coefficient });
            }
        } else {
            words.push(WordPlan {
                word,
                terms: vec![Term { shape, coefficient }],
            });
        }
    }

    fn compile(
        source: &SourceDimensions,
        shapes: &[RouterShape],
        point: &[F128],
        bits: &[F128],
    ) -> Result<Self, RouterError> {
        let mut plan = Self {
            shapes: Vec::with_capacity(shapes.len()),
            trace: Vec::new(),
            bytecode: Vec::new(),
        };
        let mut row_count = 0;
        for (shape_index, shape) in shapes.iter().enumerate() {
            shape.check_dimensions(source)?;
            if point.len() != shape.slots() {
                return Err(RouterError::PointLength {
                    expected: shape.slots(),
                    actual: point.len(),
                });
            }
            let word_point: Vec<_> = shape.word_slots().iter().map(|&slot| point[slot]).collect();
            let weights = eq_table(&word_point, None);
            let mut request = ShapePlan {
                constant: ZERO,
                trace_terms: 0,
                bytecode_terms: 0,
                row_table: None,
                direct_trace: false,
                digits: Vec::new(),
                flags_one: Vec::new(),
                flags_two: Vec::new(),
                flags_three: Vec::new(),
            };
            let mut flags: Vec<FlagEntry> = Vec::new();
            for (word, &weight) in shape.sources().iter().zip(&weights) {
                match word {
                    WordSource::Trace(word) => {
                        Self::add_word(&mut plan.trace, *word, shape_index, weight);
                    }
                    WordSource::Bytecode(word) => {
                        if request.row_table.is_none() {
                            request.row_table = Some(row_count);
                            row_count += 1;
                        }
                        Self::add_word(&mut plan.bytecode, *word, shape_index, weight);
                    }
                    WordSource::Bits(entries) => {
                        for (entry, &bit_weight) in entries.iter().zip(bits) {
                            let coefficient = weight * bit_weight;
                            match *entry {
                                BitEntry::One => request.constant += coefficient,
                                BitEntry::Zero => {}
                                BitEntry::Indicator { column, value }
                                    if source.bits(column) == 0 =>
                                {
                                    if let Some(flag) =
                                        flags.iter_mut().find(|flag| flag.column == column)
                                    {
                                        flag.coefficient += coefficient;
                                    } else {
                                        flags.push(FlagEntry {
                                            column,
                                            coefficient,
                                        });
                                    }
                                    debug_assert_eq!(value, 0);
                                }
                                BitEntry::Indicator { column, value } => {
                                    let digit = Self::digit(&mut request, source, column)?;
                                    digit.table[value + 1] += coefficient;
                                }
                                BitEntry::DigitBit { column, bit } => {
                                    // `check_source` bounds `bit` by the column's width.
                                    let bits = source.bits(column);
                                    let digit = Self::digit(&mut request, source, column)?;
                                    digit.bit_weights.resize(bits, ZERO);
                                    digit.bit_weights[bit] += coefficient;
                                }
                            }
                        }
                    }
                    WordSource::Zero => {}
                }
            }
            for digit in &mut request.digits {
                let bit_weights = std::mem::take(&mut digit.bit_weights);
                if bit_weights.is_empty() {
                    continue;
                }
                let mut sums = vec![ZERO; digit.table.len() - 1];
                fill_subset_sums(&mut sums, &bit_weights);
                for (entry, sum) in digit.table[1..].iter_mut().zip(sums) {
                    *entry += sum;
                }
            }
            for flags in flags.chunks(3) {
                match flags {
                    [a] => request.flags_one.push(Flags::new(&[FlagEntry {
                        column: a.column,
                        coefficient: a.coefficient,
                    }])),
                    [a, b] => request.flags_two.push(Flags::new(&[
                        FlagEntry {
                            column: a.column,
                            coefficient: a.coefficient,
                        },
                        FlagEntry {
                            column: b.column,
                            coefficient: b.coefficient,
                        },
                    ])),
                    [a, b, c] => request.flags_three.push(Flags::new(&[
                        FlagEntry {
                            column: a.column,
                            coefficient: a.coefficient,
                        },
                        FlagEntry {
                            column: b.column,
                            coefficient: b.coefficient,
                        },
                        FlagEntry {
                            column: c.column,
                            coefficient: c.coefficient,
                        },
                    ])),
                    _ => {}
                }
            }
            plan.shapes.push(request);
        }
        // Words with a zero weight still need their lift retained for claims.
        for shape in shapes {
            for word in shape.sources() {
                if let WordSource::Trace(word) = word {
                    if !plan.trace.iter().any(|plan| plan.word == *word) {
                        plan.trace.push(WordPlan {
                            word: *word,
                            terms: Vec::new(),
                        });
                    }
                }
            }
        }
        plan.trace.sort_unstable_by_key(|word| word.word);
        plan.bytecode.sort_unstable_by_key(|word| word.word);
        for word in &mut plan.trace {
            word.terms.retain(|term| term.coefficient != ZERO);
            for term in &word.terms {
                plan.shapes[term.shape].trace_terms += 1;
            }
        }
        for word in &mut plan.bytecode {
            word.terms.retain(|term| term.coefficient != ZERO);
            for term in &word.terms {
                plan.shapes[term.shape].bytecode_terms += 1;
            }
        }
        for (index, shape) in plan.shapes.iter_mut().enumerate() {
            shape.direct_trace = shape.trace_terms == 1
                && plan.trace.iter().any(|word| {
                    word.terms
                        .iter()
                        .any(|term| term.shape == index && term.coefficient == ONE)
                });
        }
        Ok(plan)
    }

    fn digit<'a>(
        shape: &'a mut ShapePlan,
        source: &SourceDimensions,
        column: usize,
    ) -> Result<&'a mut DigitPlan, RouterError> {
        if let Some(index) = shape.digits.iter().position(|digit| digit.column == column) {
            return Ok(&mut shape.digits[index]);
        }
        let bits = source.bits(column);
        let len = table_len(bits)?;
        shape.digits.push(DigitPlan {
            column,
            // Zero is absence; a present digit d reads entry d + 1.
            table: vec![ZERO; len + 1],
            bit_weights: Vec::new(),
        });
        let index = shape.digits.len() - 1;
        Ok(&mut shape.digits[index])
    }

    fn rows<S: CycleSource>(
        &self,
        source: &S,
        lift: &BitLinearMap<F128>,
        rows: &mut [Vec<F128>],
        chunk: usize,
    ) {
        let scaled = ScaledTable::from_lift(lift);
        let row_count = rows.len();
        let mut targets = chunk_views(rows, chunk);
        let tiles: Vec<_> = self
            .shapes
            .chunks(SHAPES_PER_TILE)
            .map(|shapes| TileSums::new(shapes, |shape| shape.bytecode_terms != 0))
            .collect();
        let row_shapes: Vec<_> = self
            .shapes
            .iter()
            .enumerate()
            .filter_map(|(index, shape)| shape.row_table.map(|row| (index, row)))
            .collect();
        targets
            .par_chunks_mut(row_count)
            .enumerate()
            .for_each(|(index, outputs)| {
                let start = index * chunk;
                let len = outputs[0].len();
                for offset in (0..len).step_by(TILE) {
                    let count = TILE.min(len - offset);
                    for (tile_index, tile) in tiles.iter().enumerate() {
                        let base = tile_index * SHAPES_PER_TILE;
                        let end = base + SHAPES_PER_TILE;
                        tile.with(|sums| {
                            for word in &self.bytecode {
                                let mut values = [ZERO; TILE];
                                for (row, value) in values[..count].iter_mut().enumerate() {
                                    let raw = source.bytecode_word(word.word, start + offset + row);
                                    if raw != 0 {
                                        *value = scaled.eval(raw);
                                    }
                                }
                                for term in word
                                    .terms
                                    .iter()
                                    .filter(|term| term.shape >= base && term.shape < end)
                                {
                                    let sums = &mut sums[tile.index(term.shape - base)];
                                    for (sum, &value) in sums[..count].iter_mut().zip(&values) {
                                        if value != ZERO {
                                            sum.fmadd(value, term.coefficient);
                                        }
                                    }
                                }
                            }
                            for &(shape_index, row) in row_shapes
                                .iter()
                                .filter(|&&(shape, _)| shape >= base && shape < end)
                            {
                                let shape = &self.shapes[shape_index];
                                let output = &mut outputs[row][offset..offset + count];
                                if let Some(index) = tile.indices[shape_index - base] {
                                    for (output, sum) in
                                        output.iter_mut().zip(sums[index].iter().copied())
                                    {
                                        *output = shape.constant + sum.reduce();
                                    }
                                } else {
                                    output.fill(shape.constant);
                                }
                            }
                        });
                    }
                }
            });
    }
}

/// Splits equally sized tables into chunk-major views: view `c * tables.len() + t`
/// is chunk `c` of table `t`. One allocation and one parallel pass per table.
fn chunk_views(tables: &mut [Vec<F128>], chunk: usize) -> Vec<&mut [F128]> {
    let count = tables.len();
    let chunks = tables
        .first()
        .map_or(0, |table| table.len().div_ceil(chunk));
    let mut views: Vec<&mut [F128]> = (0..chunks * count)
        .into_par_iter()
        .map(|_| <&mut [F128]>::default())
        .collect();
    for (index, table) in tables.iter_mut().enumerate() {
        views
            .par_iter_mut()
            .skip(index)
            .step_by(count)
            .zip(table.par_chunks_mut(chunk))
            .for_each(|(view, part)| *view = part);
    }
    views
}

/// Test-only shim over [`source_lift_deferred`] kept while held `tests/routers/cycle.rs`
/// still references it.
#[cfg(feature = "test-utils")]
pub fn source_lift<S: CycleSource>(
    trace: &ValidatedTrace<S>,
    shapes: &[RouterShape],
    x: &[F128],
) -> Result<SourceLiftOutput, RouterError> {
    let (deferred, lifts) = source_lift_deferred(trace, shapes, x, |_| true)?;
    let source_tables = deferred.materialize_tables();
    Ok(SourceLiftOutput {
        source_tables,
        lifts,
    })
}

/// The coefficients [`source_lift_deferred`] combines, in numeric form, with the same
/// checks of shape source references, point lengths and dimensions.
pub fn lift_plan<S: CycleSource>(
    trace: &ValidatedTrace<S>,
    shapes: &[RouterShape],
    x: &[F128],
) -> Result<LiftPlan, RouterError> {
    lift_plan_dimensions(
        &SourceDimensions::from_source(trace.source().as_ref()),
        shapes,
        x,
    )
}

/// Compiles the same recipe from checked dimensions; no witness values are read.
pub fn lift_plan_dimensions(
    source: &SourceDimensions,
    shapes: &[RouterShape],
    x: &[F128],
) -> Result<LiftPlan, RouterError> {
    let (lift, plan) = setup(source, shapes, x)?;
    LiftPlan::new(source, shapes, lift, &plan)
}

/// The digit and flag columns `shapes`' bit words read, sorted without
/// repetitions: the columns of their [`LiftPlan`] at any point.
pub fn lift_columns(shapes: &[RouterShape]) -> Vec<usize> {
    let mut columns: Vec<usize> = shapes
        .iter()
        .flat_map(RouterShape::sources)
        .flat_map(|word| match word {
            WordSource::Bits(entries) => entries.as_slice(),
            WordSource::Trace(_) | WordSource::Bytecode(_) | WordSource::Zero => &[],
        })
        .filter_map(|entry| match *entry {
            BitEntry::Indicator { column, .. } | BitEntry::DigitBit { column, .. } => Some(column),
            BitEntry::One | BitEntry::Zero => None,
        })
        .collect();
    columns.sort_unstable();
    columns.dedup();
    columns
}

/// The bit lift at `x[0..6]` and the compiled plan, with every check both
/// consumers share.
fn setup(
    source: &SourceDimensions,
    shapes: &[RouterShape],
    x: &[F128],
) -> Result<(BitLinearMap<F128>, Plan), RouterError> {
    let bit_point = x.get(..BIT_VARIABLES).ok_or(RouterError::PointLength {
        expected: shapes.first().map_or(BIT_VARIABLES, RouterShape::slots),
        actual: x.len(),
    })?;
    let bit_weights = eq_table(bit_point, None);
    let weights = std::array::from_fn(|bit| bit_weights[bit]);
    let lift = BitLinearMap::new(&weights);
    let plan = Plan::compile(source, shapes, x, &bit_weights)?;
    let _ = table_len(source.cycles().ilog2() as usize)?;
    let _ = table_len(source.bytecode_rows().ilog2() as usize)?;
    Ok((lift, plan))
}

fn empty_extra(
    _extra: usize,
    _start: usize,
    _lift: &BitLinearMap<F128>,
    _words: WordTile<'_>,
    _output: &mut [F128],
) {
}

#[inline]
fn eq_prefix_4(bound: &[F128]) -> Option<[F128; 4]> {
    match *bound {
        [] => Some([ONE, ZERO, ZERO, ZERO]),
        [r0] => Some([ONE + r0, r0, ZERO, ZERO]),
        [r0, r1] => {
            let r01 = r0 * r1;
            let o1 = ONE + r1;
            Some([(ONE + r0) * o1, r0 * o1, (ONE + r0) * r1, r01])
        }
        _ => None,
    }
}

#[inline]
fn bind_into(source: &[F128], target: &mut [F128], bound: &[F128]) {
    match *bound {
        [] => target.copy_from_slice(source),
        [r0] => {
            for (dst, pair) in target.iter_mut().zip(source.as_chunks::<2>().0) {
                let v0 = pair[0];
                let v1 = pair[1];
                *dst = if v0 == v1 { v0 } else { bind_pair(v0, v1, r0) };
            }
        }
        [r0, r1] => {
            let r01 = r0 * r1;
            for (dst, quad) in target.iter_mut().zip(source.as_chunks::<4>().0) {
                *dst = bind_f128_4(quad[0], quad[1], quad[2], quad[3], r0, r1, r01);
            }
        }
        _ => {
            let block = 1 << bound.len();
            for (dst, cycles) in target.iter_mut().zip(source.chunks_exact(block)) {
                *dst = bind_block(cycles, bound);
            }
        }
    }
}

#[inline]
fn bind_in_place(values: &mut [F128], len: usize, bound: &[F128]) {
    match *bound {
        [] => {}
        [r0] => F128::fold_adjacent_assign(values, r0),
        [r0, r1] => {
            let r01 = r0 * r1;
            for row in 0..len {
                let b = 4 * row;
                values[row] = bind_f128_4(
                    values[b],
                    values[b + 1],
                    values[b + 2],
                    values[b + 3],
                    r0,
                    r1,
                    r01,
                );
            }
        }
        _ => {
            let block = 1 << bound.len();
            for row in 0..len {
                values[row] = bind_block(&values[row * block..(row + 1) * block], bound);
            }
        }
    }
}

#[inline]
fn bind_block(cycles: &[F128], bound: &[F128]) -> F128 {
    match *bound {
        [] => cycles[0],
        [challenge] => bind_pair(cycles[0], cycles[1], challenge),
        [ref inner @ .., challenge] => {
            let (low, high) = cycles.split_at(cycles.len() / 2);
            bind_pair(bind_block(low, inner), bind_block(high, inner), challenge)
        }
    }
}
