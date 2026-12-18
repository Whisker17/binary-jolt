//! The host tables the device fold reads: each bytecode row's four words, its
//! row-determined digits and its `exit` flag; the readers of the `Bits`
//! source words; and each shape's fold index, split into a source-word part and
//! a selector part whose sum is `RouterShape::fold_index`.

use std::ffi::c_void;

use binary_jolt_arith::bytecode::BytecodeRow;
use binary_jolt_arith::KindSelector;
use binary_jolt_kernels::router::shape::{BitEntry, RouterShape, WordSource};
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_kernels::source::trace::exit_code;
use binary_jolt_kernels::source::CycleSource;
use binary_jolt_verifier::ids::Router;
use binary_jolt_verifier::public::routes::VARIANT_COUNT_SOURCES;
use jolt_field::F128;
use thiserror::Error;

use super::super::outer::equality;
use super::SHAPES;
use crate::device::expand::{bytecode_words, TraceOrigin};

/// Committed digit columns one fold can decode per cycle.
pub const MAX_COLUMNS: usize = 32;
/// Source words of one shape.
pub const MAX_SOURCES: usize = 16;
/// The five shapes, then the `Exit` share of the Branch selector.
pub(crate) const PASSES: usize = SHAPES + 1;
pub(crate) const MAX_TRACE_WORDS: usize = 8;
const ROW_STRIDE: usize = 6;
pub(super) const ROW_DIGITS: usize = 8;
const BYTECODE_WORDS: usize = 4;
const SOURCE_BITS: usize = 6;
const FACTORS: usize = 3;
/// Columns of one committed sheet, `kSheetColumns` in the CUDA file.
const SHEET_COLUMNS: usize = 256;
/// Threads per fold block and the fold grid's cap, as in the CUDA file.
const FOLD_THREADS: usize = 256;
const FOLD_BLOCKS: usize = 2048;
const MAX_SHARDS: usize = 16;

// Column rules and source kinds in the top byte; the CUDA file has the same.
const ROW_DIGIT: u32 = 0;
const CHUNK: u32 = 1;
const FLAG: u32 = 2;
const TRACE: u32 = 0;
const BYTECODE: u32 = 1;
const BITS: u32 = 2;
const ZERO: u32 = 3;
pub(super) const COMMITTED_BITS: u32 = 4;
pub(super) const NEXT_PC: u32 = 5;

const fn rule(kind: u32, payload: usize) -> u32 {
    kind << 24 | payload as u32
}

/// A layout or source the device fold does not read, so the CPU fold stays.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
#[error("the device router fold does not support {0}")]
pub struct Unsupported(pub &'static str);

/// One shape's pass over a cycle, `RouterPass` in the CUDA file. A source
/// packs its kind and payload; a factor packs its column index and shift.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Pass {
    pub(crate) sources: [u32; MAX_SOURCES],
    pub(crate) factors: [u32; FACTORS],
    pub(crate) source_count: u32,
    pub(crate) factor_count: u32,
    /// Nonzero for the `Exit` pass: its selector is `exit_selector` on rows
    /// with `exit` set and absent elsewhere.
    pub(crate) exit: u32,
    pub(crate) exit_selector: u32,
    pub(crate) src_offset: u32,
    pub(crate) sel_offset: u32,
    pub(crate) selectors: u32,
    pub(crate) static_sources: u32,
    pub(crate) dynamic_sources: u32,
}

/// `RouterFoldArgs` in the CUDA file. The program holds the row table at
/// word 0, the bit tables at word `luts` and the `u32` fold indices at word
/// `indices`.
#[repr(C)]
pub(crate) struct FoldArgs {
    pub(crate) words: [*const c_void; MAX_TRACE_WORDS],
    pub(crate) index: *const c_void,
    pub(crate) rows: *const c_void,
    pub(crate) program: *const c_void,
    pub(crate) eq: *const c_void,
    pub(crate) fold: *const c_void,
    pub(crate) partials: *const c_void,
    pub(crate) counter: *const c_void,
    pub(crate) cycles: u64,
    pub(crate) bytecode_rows: u64,
    pub(crate) fold_fields: u64,
    pub(crate) luts: u64,
    pub(crate) indices: u64,
    pub(crate) lo_bits: u32,
    pub(crate) blocks: u32,
    pub(crate) column_count: u32,
    pub(crate) pass_count: u32,
    pub(crate) shards: u32,
    pub(crate) columns: [u32; MAX_COLUMNS],
    pub(crate) passes: [Pass; PASSES],
    pub(crate) warp_only: u32,
    pub(crate) crossings_bound: u32,
    pub(crate) crossing_src: [u32; 2],
    pub(crate) crossing_pad: u32,
    pub(crate) crossings: [*const c_void; 2],
    pub(crate) history_fault: *const c_void,
}

const _: () = assert!(size_of::<Pass>() == 28 * 4);
const _: () = assert!(
    size_of::<FoldArgs>()
        == 15 * 8 + 5 * 8 + 6 * 4 + MAX_COLUMNS * 4 + PASSES * 112 + 4 * 4 + 3 * 8
);

/// The device addresses of one fold.
pub(crate) struct Addresses {
    pub(crate) words: [*const c_void; MAX_TRACE_WORDS],
    pub(crate) index: *const c_void,
    pub(crate) rows: *const c_void,
    pub(crate) program: *const c_void,
    pub(crate) eq: *const c_void,
    pub(crate) fold: *const c_void,
    pub(crate) partials: *const c_void,
    pub(crate) counter: *const c_void,
    pub(crate) cycles: usize,
    pub(crate) constant_suffix: Option<usize>,
    pub(crate) crossings_bound: bool,
    pub(crate) crossings: [*const c_void; 2],
    pub(crate) history_fault: *const c_void,
}

// Constant blocks skip aggregation but still reserve its registers and shared
// memory. At T26, scaling the ~33 ms gain on SHA-2 to 1/128 of the trace gives
// ~0.26 ms, below the ~0.54 ms slowdown on a padded trace. Keep the one-block
// minimum and cap the prefix at one grid stride.
pub(super) fn warp_only(cycles: usize, constant_suffix: Option<usize>) -> bool {
    let prefix_limit = (cycles / 128).clamp(FOLD_THREADS, FOLD_THREADS * FOLD_BLOCKS);
    constant_suffix.is_some_and(|start| start <= prefix_limit)
}

/// The value-independent fold description of one program and layout, bound to
/// the ordered shapes that generated its passes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FoldProgram {
    shapes: Vec<RouterShape>,
    origin: TraceOrigin,
    fields: Vec<F128>,
    luts: usize,
    indices: usize,
    rows: usize,
    columns: Vec<u32>,
    passes: Vec<Pass>,
    fold_fields: usize,
    trace_words: usize,
    /// The committed sheets the decoded columns read.
    sheets: usize,
    /// Variant fold offsets for `VARIANT_COUNT_SOURCES` (load and store).
    crossing_src: [u32; 2],
}

impl FoldProgram {
    /// Describes the folds of `shapes` (in `ROUTERS` order) over a trace of
    /// `layout` whose bytecode table is `bytecode`; `source` serves the
    /// bytecode words and row digits. A column the committed rows or the
    /// bytecode rows cannot give, a factor whose slot count differs from its
    /// column's width, and a packed index outside its fold are [`Unsupported`].
    pub fn new<S: CycleSource>(
        shapes: &[RouterShape],
        layout: &TraceLayout,
        source: &S,
        bytecode: &[BytecodeRow],
    ) -> Result<Self, Unsupported> {
        if bytecode.len() != source.bytecode_rows() || source.bytecode_words() != BYTECODE_WORDS {
            return Err(Unsupported("a bytecode table the source does not serve"));
        }
        Self::build(shapes, bytecode, Builder::new(layout, Some(source)))
    }

    /// Describes the folds of the canonical bytecode and trace layout before
    /// the prover has expanded a trace.
    pub fn from_bytecode(
        shapes: &[RouterShape],
        layout: &TraceLayout,
        bytecode: &[BytecodeRow],
    ) -> Result<Self, Unsupported> {
        Self::build(shapes, bytecode, Builder::new(layout, None))
    }

    fn build(
        shapes: &[RouterShape],
        bytecode: &[BytecodeRow],
        mut builder: Builder<'_>,
    ) -> Result<Self, Unsupported> {
        if shapes.len() != SHAPES {
            return Err(Unsupported("a shape count other than five"));
        }
        let layout = builder.layout;
        let mut passes = Vec::with_capacity(PASSES);
        let mut offset = 0;
        for shape in shapes {
            passes.push(builder.pass(shape, offset)?);
            offset += shape.fold_len();
        }
        let exit = layout.layout().configuration().ap();
        if exit {
            let branch = Router::Branch.index();
            passes.push(exit_pass(&shapes[branch], passes[branch])?);
        }
        for pass in &mut passes {
            builder.partition_sources(pass);
        }
        if u32::try_from(offset).is_err() {
            return Err(Unsupported("folds past 2^32 fields"));
        }
        check_indices(shapes, &passes, &builder.indices)?;
        let mut words = Vec::with_capacity(bytecode.len() * ROW_STRIDE);
        for (index, row) in bytecode.iter().enumerate() {
            let row_words = bytecode_words(row);
            let foreign = builder.source.is_some_and(|source| {
                row_words
                    .iter()
                    .enumerate()
                    .any(|(word, &value)| source.bytecode_word(word, index) != value)
            });
            if foreign {
                return Err(Unsupported("a bytecode word that differs from the source"));
            }
            let digits = builder.row_digits(row, index)?;
            words.extend(row_words);
            words.extend([digits, u64::from(exit_code(row))]);
        }
        let luts = words.len();
        words.extend(&builder.luts);
        let indices = words.len();
        words.extend(builder.indices.chunks(2).map(|pair| {
            let high = pair.get(1).copied().unwrap_or(0);
            u64::from(pair[0]) | u64::from(high) << 32
        }));
        let fields = words
            .chunks(2)
            .map(|pair| {
                let high = pair.get(1).copied().unwrap_or(0);
                F128::from_raw(u128::from(pair[0]) | u128::from(high) << 64)
            })
            .collect();
        let variant = &shapes[Router::Variant.index()];
        let mut crossing_src = [0u32; 2];
        for (slot, source) in crossing_src.iter_mut().zip(VARIANT_COUNT_SOURCES) {
            let word = source >> SOURCE_BITS;
            if source & 0x3f != 0 || word >= variant.sources().len() {
                return Err(Unsupported(
                    "a Variant crossing count source outside the fold",
                ));
            }
            let at = variant.fold_index(source, 0);
            if at >= variant.fold_len() || at & 32 != 0 {
                return Err(Unsupported(
                    "a Variant crossing count index outside the fold",
                ));
            }
            *slot = u32::try_from(at).map_err(|_| Unsupported("folds past 2^32 fields"))?;
        }
        let sheets = builder.sheets();
        Ok(Self {
            shapes: shapes.to_vec(),
            origin: TraceOrigin::new(layout.layout(), bytecode),
            fields,
            luts,
            indices,
            rows: bytecode.len(),
            columns: builder.columns.iter().map(|&(_, rule)| rule).collect(),
            passes,
            fold_fields: offset,
            trace_words: builder.trace_words,
            sheets,
            crossing_src,
        })
    }

    /// The shapes the passes were built from, in `ROUTERS` order.
    pub fn shapes(&self) -> &[RouterShape] {
        &self.shapes
    }

    pub(super) fn origin(&self) -> &TraceOrigin {
        &self.origin
    }

    /// The rows of the bytecode table the program holds.
    pub fn bytecode_rows(&self) -> usize {
        self.rows
    }

    /// The committed sheets the fold reads: it reads rows `0..sheets * T`.
    pub fn sheets(&self) -> usize {
        self.sheets
    }

    /// The program table's contents: its words, two to a field, low first.
    pub fn fields(&self) -> Vec<F128> {
        self.fields.clone()
    }

    pub(super) fn packed_fields(&self) -> &[F128] {
        &self.fields
    }

    /// The length of [`Self::fields`].
    pub fn fields_len(&self) -> usize {
        self.fields.len()
    }

    /// The fields of all five folds.
    pub fn fold_fields(&self) -> usize {
        self.fold_fields
    }

    /// The trace words the sources read.
    pub fn trace_words(&self) -> usize {
        self.trace_words
    }

    /// The fold's split equality table of `r_1`: `eq` of its low half of
    /// coordinates, then of its high half, so cycle `j` weighs
    /// `lo[j mod 2^lo] hi[j >> lo]`.
    pub fn equality(r_1: &[F128]) -> Vec<F128> {
        let (lo, hi) = r_1.split_at(r_1.len() / 2);
        let mut table = equality(lo);
        table.extend(equality(hi));
        table
    }

    /// The length of [`Self::equality`] at `cycles` cycles.
    pub fn equality_len(cycles: usize) -> usize {
        let bits = cycles.max(1).ilog2();
        (1 << (bits / 2)) + (1 << (bits - bits / 2))
    }

    /// The program starts with three fields per bytecode row. The extra
    /// bucket represents all indices outside that table.
    pub(super) fn max_rows(program_fields: usize) -> usize {
        program_fields / (ROW_STRIDE / 2)
    }

    pub(super) fn partial_fields(cycles: usize, fold: usize, rows: usize) -> Option<usize> {
        fold.checked_add(rows)?
            .checked_add(1)?
            .checked_mul(shards(cycles))
    }

    /// The fold's arguments, or `None` for a cycle count that is not a power
    /// of two or does not fit the kernel.
    pub(crate) fn args(&self, at: Addresses) -> Option<FoldArgs> {
        if !at.cycles.is_power_of_two()
            || u32::try_from(at.cycles).is_err()
            || u32::try_from(self.rows).is_err()
        {
            return None;
        }
        let mut columns = [0; MAX_COLUMNS];
        columns
            .get_mut(..self.columns.len())?
            .copy_from_slice(&self.columns);
        let mut passes = [Pass::default(); PASSES];
        passes
            .get_mut(..self.passes.len())?
            .copy_from_slice(&self.passes);
        let word = |offset: usize| offset as u64;
        Some(FoldArgs {
            words: at.words,
            index: at.index,
            rows: at.rows,
            program: at.program,
            eq: at.eq,
            fold: at.fold,
            partials: at.partials,
            counter: at.counter,
            cycles: at.cycles as u64,
            bytecode_rows: self.rows as u64,
            fold_fields: self.fold_fields as u64,
            luts: word(self.luts),
            indices: word(self.indices),
            lo_bits: at.cycles.ilog2() / 2,
            blocks: at.cycles.div_ceil(FOLD_THREADS).min(FOLD_BLOCKS) as u32,
            column_count: self.columns.len() as u32,
            pass_count: self.passes.len() as u32,
            shards: shards(at.cycles) as u32,
            columns,
            passes,
            warp_only: u32::from(!at.crossings_bound && warp_only(at.cycles, at.constant_suffix)),
            crossings_bound: u32::from(at.crossings_bound),
            crossing_src: self.crossing_src,
            crossing_pad: 0,
            crossings: at.crossings,
            history_fault: at.history_fault,
        })
    }
}

pub(super) fn shards(cycles: usize) -> usize {
    (cycles / FOLD_THREADS).clamp(1, MAX_SHARDS)
}

/// The encoded digit columns read by a resident router stage.
#[derive(Clone, Debug)]
pub(crate) struct SelectorProgram {
    pub(crate) columns: Vec<u32>,
    pub(crate) row_digits: Vec<u64>,
    pub(crate) sheets: usize,
    pub(crate) origin: TraceOrigin,
}

impl SelectorProgram {
    pub(crate) fn new(
        layout: &TraceLayout,
        bytecode: &[BytecodeRow],
        columns: &[usize],
    ) -> Result<Self, Unsupported> {
        let mut builder = Builder::new(layout, None);
        let columns = columns
            .iter()
            .map(|&column| {
                let index = builder.column(column)? as usize;
                Ok(builder.column_rule(index))
            })
            .collect::<Result<_, Unsupported>>()?;
        let row_digits = bytecode
            .iter()
            .enumerate()
            .map(|(index, row)| builder.row_digits(row, index))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            columns,
            row_digits,
            sheets: builder.sheets(),
            origin: TraceOrigin::new(layout.layout(), bytecode),
        })
    }
}

/// Each shape's route weights, scattered over its fold entries as
/// `RouterShortCore::with_output_weights` scatters them, in shape order.
/// Returns `None` unless `output_weights` holds exactly `2^log_outputs`
/// weights for every shape, as `RouterShortCore` requires.
pub fn route_weights(shapes: &[RouterShape], output_weights: &[F128]) -> Option<Vec<F128>> {
    let mut weights = RouteWeights::default();
    weights.fill(shapes, output_weights)?;
    Some(weights.fields)
}

#[derive(Debug, Default)]
pub(super) struct RouteWeights {
    pub(super) fields: Vec<F128>,
    offsets: Vec<usize>,
}

impl RouteWeights {
    pub(super) fn new(shapes: &[RouterShape], fields: usize) -> Self {
        let scratch = shapes
            .iter()
            .map(|shape| shape.sources().len() + shape.selectors())
            .max()
            .unwrap_or_default();
        Self {
            fields: vec![F128::default(); fields],
            offsets: Vec::with_capacity(scratch),
        }
    }

    pub(super) fn fill(&mut self, shapes: &[RouterShape], output_weights: &[F128]) -> Option<()> {
        let mut fields = 0usize;
        for shape in shapes {
            if 1_usize.checked_shl(shape.log_outputs() as u32) != Some(output_weights.len()) {
                return None;
            }
            fields = fields.checked_add(shape.fold_len())?;
        }
        // Scatter adds to the destination, so only the allocation can survive a new draw.
        self.fields.clear();
        self.fields.resize(fields, F128::default());
        let mut remaining = self.fields.as_mut_slice();
        let offsets = &mut self.offsets;
        for shape in shapes {
            let table = remaining.split_off_mut(..shape.fold_len())?;
            // The first six slots are always the source bit. The other two
            // disjoint parts are the same offsets the device fold uses.
            offsets.clear();
            offsets.extend(word_offsets(shape));
            offsets.extend(selector_offsets(shape));
            let (words, selectors) = offsets.split_at(shape.sources().len());
            for entry in shape.route() {
                let at = words[entry.source >> SOURCE_BITS]
                    | selectors[entry.selector]
                    | (entry.source & 0x3f);
                table[at] += output_weights[entry.column];
            }
        }
        Some(())
    }
}

fn word_offsets(shape: &RouterShape) -> impl Iterator<Item = usize> + '_ {
    (0..shape.sources().len()).map(|word| shape.fold_index(word << SOURCE_BITS, 0))
}

fn selector_offsets(shape: &RouterShape) -> impl Iterator<Item = usize> + '_ {
    (0..shape.selectors()).map(|selector| shape.fold_index(0, selector))
}

/// The `Exit` pass: the Branch pass over its one routed selector, which the
/// CPU's `add_exit_fold` requires, with only its two PC words as sources.
fn exit_pass(shape: &RouterShape, branch: Pass) -> Result<Pass, Unsupported> {
    let selector = match shape.route() {
        [first, rest @ ..] if rest.iter().all(|entry| entry.selector == first.selector) => {
            first.selector
        }
        _ => return Err(Unsupported("a Branch route with more than one selector")),
    };
    if selector >= shape.selectors() {
        return Err(Unsupported("an Exit selector past the Branch selectors"));
    }
    let pcs = [TraceLayout::fall_through_pc(), TraceLayout::pc_plus_imm()];
    let reads_pcs = shape
        .sources()
        .iter()
        .all(|word| matches!(word, WordSource::Bytecode(k) if pcs.contains(k)));
    if !reads_pcs {
        return Err(Unsupported(
            "a Branch bank with a word other than its two PCs",
        ));
    }
    Ok(Pass {
        factors: [0; FACTORS],
        factor_count: 0,
        exit: 1,
        exit_selector: selector as u32,
        ..branch
    })
}

/// The committed column a decoded-column rule reads, if any.
fn committed_column(rule: u32) -> Option<usize> {
    let payload = (rule & 0x00ff_ffff) as usize;
    match rule >> 24 {
        FLAG => Some(payload),
        CHUNK => Some(payload & 0xffff),
        _ => None,
    }
}

/// Checks that each pass's packed index ranges lie in the index table and that
/// its source and selector parts stay inside its shape's fold. Those parts
/// and the low six bit slots set disjoint bits, so their sum stays in bounds.
fn check_indices(
    shapes: &[RouterShape],
    passes: &[Pass],
    indices: &[u32],
) -> Result<(), Unsupported> {
    let outside = Unsupported("a packed fold index outside its fold");
    let mut offset = 0;
    let bounds = shapes.iter().map(|shape| {
        let start = offset;
        offset += shape.fold_len();
        (start, shape.fold_len())
    });
    let bounds: Vec<_> = bounds.collect();
    let branch = Router::Branch.index();
    for (p, pass) in passes.iter().enumerate() {
        let (start, len) = bounds[if p < SHAPES { p } else { branch }];
        let range = |at: u32, count: usize| {
            let at = at as usize;
            at.checked_add(count)
                .and_then(|end| indices.get(at..end))
                .ok_or(outside)
        };
        let sources = range(pass.src_offset, pass.source_count as usize)?;
        let selectors = range(pass.sel_offset, pass.selectors as usize)?;
        let inside = sources.iter().all(|&at| {
            (start..=start + len - 64).contains(&(at as usize)) && at.is_multiple_of(64)
        }) && selectors
            .iter()
            .all(|&at| (at as usize) < len && at.is_multiple_of(64))
            && (pass.exit == 0 || pass.exit_selector < pass.selectors);
        if !inside {
            return Err(outside);
        }
    }
    Ok(())
}

struct Builder<'a> {
    layout: &'a TraceLayout,
    source: Option<&'a dyn CycleSource>,
    /// Each digit decoded from committed rows, with its rule.
    columns: Vec<(usize, u32)>,
    /// The row-determined columns, in row-digit slot order.
    row_columns: Vec<usize>,
    luts: Vec<u64>,
    indices: Vec<u32>,
    trace_words: usize,
    direct_sheets: usize,
}

impl<'a> Builder<'a> {
    fn new(layout: &'a TraceLayout, source: Option<&'a dyn CycleSource>) -> Self {
        Self {
            layout,
            source,
            columns: Vec::new(),
            row_columns: Vec::new(),
            luts: Vec::new(),
            indices: Vec::new(),
            trace_words: 0,
            direct_sheets: 0,
        }
    }

    fn pass(&mut self, shape: &RouterShape, offset: usize) -> Result<Pass, Unsupported> {
        let mut pass = Pass::default();
        if shape.sources().len() > MAX_SOURCES || shape.factors().len() > FACTORS {
            return Err(Unsupported("a shape past the pass limits"));
        }
        // A factor's digit is below `2^width`, so matching its slots to the
        // width bounds every selector the kernel forms by `shape.selectors()`.
        let mut shift = 0;
        for (slot, factor) in pass.factors.iter_mut().zip(shape.factors()) {
            let column = factor.column;
            if self.layout.bits(column) != Some(factor.slots.len()) {
                return Err(Unsupported(
                    "a factor whose slots differ from its column width",
                ));
            }
            *slot = self.column(column)? | (shift << 8);
            shift += factor.slots.len() as u32;
        }
        if u32::try_from(shape.selectors()).is_err() {
            return Err(Unsupported("a shape past 2^32 selectors"));
        }
        for (slot, word) in pass.sources.iter_mut().zip(shape.sources()) {
            *slot = match word {
                WordSource::Trace(w) if *w < MAX_TRACE_WORDS => {
                    self.trace_words = self.trace_words.max(w + 1);
                    rule(TRACE, *w)
                }
                WordSource::Bytecode(k) if *k < BYTECODE_WORDS => rule(BYTECODE, *k),
                WordSource::Bits(entries) => match self.committed_bits(entries) {
                    Some(offset) => rule(COMMITTED_BITS, offset),
                    None => rule(BITS, self.bits(entries)?),
                },
                WordSource::Zero => rule(ZERO, 0),
                WordSource::Trace(_) | WordSource::Bytecode(_) => {
                    return Err(Unsupported("a word past the expanded trace or bytecode"));
                }
            };
        }
        pass.source_count = shape.sources().len() as u32;
        pass.factor_count = shape.factors().len() as u32;
        pass.selectors = shape.selectors() as u32;
        pass.src_offset = self.indices.len() as u32;
        self.indices
            .extend(word_offsets(shape).map(|at| (offset + at) as u32));
        pass.sel_offset = self.indices.len() as u32;
        self.indices
            .extend(selector_offsets(shape).map(|at| at as u32));
        Ok(pass)
    }

    /// The cycle pass folds a NextPC residual when the row pass can fold the
    /// predicted fall-through PC under the same selector.
    fn partition_sources(&self, pass: &mut Pass) {
        let by_row = |column: u32| ((column & 0xff) as usize) < ROW_DIGITS;
        let row_selector = pass.factors[..pass.factor_count as usize]
            .iter()
            .copied()
            .all(by_row);
        for (s, source) in pass.sources[..pass.source_count as usize]
            .iter_mut()
            .enumerate()
        {
            let payload = (*source & 0xff_ffff) as usize;
            let kind = *source >> 24;
            let predicted = row_selector && kind == TRACE && payload == TraceLayout::next_pc();
            let is_static = row_selector
                && match kind {
                    BYTECODE => true,
                    BITS => {
                        let tables = self.luts[payload + 1] as usize;
                        self.luts[payload + 2..][..tables]
                            .iter()
                            .all(|&table| by_row(table as u32))
                    }
                    _ => false,
                };
            if is_static || predicted {
                pass.static_sources |= 1 << s;
            }
            if !is_static && kind != ZERO {
                pass.dynamic_sources |= 1 << s;
            }
            if predicted {
                *source = rule(NEXT_PC, payload | (TraceLayout::fall_through_pc() << 8));
            }
        }
    }

    /// The decoded-column index of digit column `column`, adding its rule.
    fn column(&mut self, column: usize) -> Result<u32, Unsupported> {
        if let Some(at) = self.row_columns.iter().position(|&c| c == column) {
            return Ok(at as u32);
        }
        if let Some(at) = self.columns.iter().position(|&(c, _)| c == column) {
            return Ok((ROW_DIGITS + at) as u32);
        }
        let committed = |value| {
            (0..self.layout.layout().columns())
                .find(|&y| self.layout.committed(y) == Some((column, value)))
        };
        let width = self.width(column)?;
        if self.source.is_some_and(|source| {
            column >= source.digit_columns()
                || width != source.bits(column)
                || self.layout.by_row(column) != source.by_row(column)
        }) {
            return Err(Unsupported(
                "a digit column that differs from the trace layout",
            ));
        }
        if self.layout.by_row(column) || self.kind(column).is_some() {
            if self.row_columns.len() == ROW_DIGITS {
                return Err(Unsupported("more row-determined columns than a row holds"));
            }
            let at = self.row_columns.len();
            self.row_columns.push(column);
            return Ok(at as u32);
        }
        let rule = if let Some(y) = committed(0).filter(|_| width == 0) {
            rule(FLAG, y)
        } else if let Some(y) = committed(1).filter(|&y| y < 1 << 16 && (1..=6).contains(&width)) {
            rule(CHUNK, y | width << 16)
        } else {
            return Err(Unsupported("a digit column the committed rows do not hold"));
        };
        if self.columns.len() == MAX_COLUMNS {
            return Err(Unsupported("more digit columns than a fold decodes"));
        }
        self.columns.push((column, rule));
        Ok((ROW_DIGITS + self.columns.len() - 1) as u32)
    }

    fn column_rule(&self, index: usize) -> u32 {
        if index < ROW_DIGITS {
            rule(ROW_DIGIT, index)
        } else {
            self.columns[index - ROW_DIGITS].1
        }
    }

    fn width(&self, column: usize) -> Result<usize, Unsupported> {
        self.layout
            .bits(column)
            .ok_or(Unsupported("a digit column absent from the trace layout"))
    }

    fn sheets(&self) -> usize {
        self.columns
            .iter()
            .filter_map(|&(_, rule)| committed_column(rule))
            .map(|y| y / SHEET_COLUMNS + 1)
            .max()
            .unwrap_or(0)
            .max(self.direct_sheets)
    }

    /// Lowers indicators aligned with one committed word to a masked read.
    /// General indicators, reordered bits and digit bits keep the LUT reader.
    fn committed_bits(&mut self, entries: &[BitEntry]) -> Option<usize> {
        let layout = self.layout;
        let mut word = None;
        let mut mask = 0;
        let mut constant = 0;
        for (bit, entry) in entries.iter().enumerate() {
            let (column, value) = match *entry {
                BitEntry::Zero => continue,
                BitEntry::One => {
                    constant |= 1 << bit;
                    continue;
                }
                BitEntry::Indicator { column, value } => (column, value),
                BitEntry::DigitBit { .. } => return None,
            };
            let width = layout.bits(column)?;
            if width > 6 || layout.by_row(column) || self.kind(column).is_some() {
                return None;
            }
            if self.source.is_some_and(|source| {
                column >= source.digit_columns()
                    || width != source.bits(column)
                    || source.by_row(column)
            }) {
                return None;
            }
            let y = (bit..layout.layout().columns())
                .step_by(64)
                .find(|&y| layout.committed(y) == Some((column, value)))?;
            if word.is_some_and(|word| word != y / 64) {
                return None;
            }
            word = Some(y / 64);
            mask |= 1 << bit;
        }
        let word = word?;
        self.direct_sheets = self.direct_sheets.max(word / (SHEET_COLUMNS / 64) + 1);
        let offset = self.luts.len();
        self.luts.extend([word as u64, mask, constant]);
        Some(offset)
    }

    /// The bit tables of one `Bits` word at word `luts.len()`: its constant
    /// bits, its table count, each table's column and offset, then the tables,
    /// indexed by encoded digit (zero for absence).
    fn bits(&mut self, entries: &[BitEntry]) -> Result<usize, Unsupported> {
        let mut constant = 0;
        let mut tables: Vec<(u32, Vec<u64>)> = Vec::new();
        for (bit, entry) in entries.iter().enumerate() {
            let column = match *entry {
                BitEntry::One => {
                    constant |= 1 << bit;
                    continue;
                }
                BitEntry::Zero => continue,
                BitEntry::Indicator { column, .. } | BitEntry::DigitBit { column, .. } => column,
            };
            let index = self.column(column)?;
            let width = self.width(column)?;
            let domain = 1 << width;
            let digits: Vec<usize> = match *entry {
                BitEntry::Indicator { value, .. } if value < domain => vec![value],
                BitEntry::DigitBit { bit, .. } if bit < width => {
                    (0..domain).filter(|d| d >> bit & 1 == 1).collect()
                }
                _ => return Err(Unsupported("a bit entry past its column width")),
            };
            let len = domain + 1;
            let at = tables.iter().position(|(c, _)| *c == index);
            let at = at.unwrap_or_else(|| {
                tables.push((index, vec![0; len]));
                tables.len() - 1
            });
            for digit in digits {
                *tables[at]
                    .1
                    .get_mut(digit + 1)
                    .ok_or(Unsupported("a bit entry past its column width"))? |= 1 << bit;
            }
        }
        let start = self.luts.len();
        self.luts.extend([constant, tables.len() as u64]);
        let mut table_at = start + 2 + tables.len();
        for (index, table) in &tables {
            self.luts
                .push(u64::from(*index) | ((table_at - start) as u64) << 8);
            table_at += table.len();
        }
        for (_, table) in tables {
            self.luts.extend(table);
        }
        Ok(start)
    }

    /// The kind a kind column reads, which the row's variant determines.
    fn kind(&self, column: usize) -> Option<KindSelector> {
        let layout = self.layout;
        let kinds = [
            (layout.shift_kind(), KindSelector::Shift),
            (layout.access_kind(), KindSelector::Access),
            (layout.key_kind(), KindSelector::Key),
            (layout.branch(), KindSelector::Branch),
            (layout.store(), KindSelector::Store),
        ];
        kinds
            .iter()
            .find(|(c, _)| *c == column)
            .map(|&(_, kind)| kind)
    }

    /// The digit of row-determined column `column` on bytecode row `row`: the
    /// variant selector and register digits as the source reads them, and the
    /// kind digits of the row's variant.
    fn row_digit(
        &self,
        row: &BytecodeRow,
        index: usize,
        column: usize,
    ) -> Result<Option<usize>, Unsupported> {
        let layout = self.layout;
        let configuration = layout.layout().configuration();
        if let Some(kind) = self.kind(column) {
            return Ok(row.variant.and_then(|v| configuration.kind_digit(v, kind)));
        }
        let digit = if column == layout.variant() {
            row.variant.and_then(|v| configuration.selector(v))
        } else {
            [
                (layout.rs1(), row.rs1),
                (layout.rs2(), row.rs2),
                (layout.rd(), row.rd),
            ]
            .into_iter()
            .find(|&(c, _)| c == column)
            .map(|(_, register)| Some(usize::from(register)))
            .ok_or(Unsupported("a row-determined column without a row rule"))?
        };
        if self
            .source
            .is_some_and(|source| source.row_digit(column, index) != digit)
        {
            return Err(Unsupported("a bytecode digit that differs from the source"));
        }
        Ok(digit)
    }

    fn row_digits(&self, row: &BytecodeRow, index: usize) -> Result<u64, Unsupported> {
        let mut digits = 0;
        for (slot, &column) in self.row_columns.iter().enumerate() {
            let digit = self.row_digit(row, index, column)?;
            let width = self.width(column)?;
            if digit.is_some_and(|d| d >> width != 0 || d >= 0xff) {
                return Err(Unsupported("a row digit past its column width"));
            }
            digits |= digit.map_or(0, |d| d as u64 + 1) << (8 * slot);
        }
        Ok(digits)
    }
}
