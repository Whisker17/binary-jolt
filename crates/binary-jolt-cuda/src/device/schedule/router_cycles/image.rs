//! Router image metadata and lift tables. Resident jobs send a small recipe for
//! each shape. The device derives the shape and endpoint fields from static rows.

use std::array;
use std::fmt::{Debug, Formatter, Result as FmtResult};
use std::mem::size_of;
use std::sync::{Arc, OnceLock};

use binary_jolt_arith::straddle::Family;
use binary_jolt_arith::{BytecodeRow, Variant};
use binary_jolt_kernels::router::cycle::RouterRoundPlan;
use binary_jolt_kernels::router::lift::LiftPlan;
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_kernels::source::CycleSource;
use binary_jolt_transcript::schedule::Failure;
use binary_jolt_verifier::public::routes::{Factor, SourceWord};
use jolt_field::F128;
use rayon::prelude::*;
use thiserror::Error;

use super::{RouterCyclesOpening, ENDPOINT_WORDS, ROUTER_CYCLES, SCANNED_FIELDS};
use crate::device::expand::{bytecode_words, TraceOrigin};
use crate::device::schedule::router_slots::SelectorProgram;
use crate::device::schedule::ScheduleError;
use crate::device::{Shape, StaticInput, TableId};

/// Native shapes of the weighted pass.
pub const SHAPES: usize = 5;
/// Selector factors of the weighted pass.
pub const FACTORS: usize = 8;
/// Trace words a cycle may carry: Zicclsm's eight.
pub const MAX_WORDS: usize = 8;
/// Per-cycle digit columns the image may read.
pub const MAX_DIGITS: usize = 32;
/// Entries of the eight byte tables at the front of the image.
const BYTE_ENTRIES: usize = 8 * 256;
/// Marks a factor that no role coefficient scales.
pub(crate) const UNSCALED: u32 = 255;

/// Four lifted words and one field holding selectors and flags for each row.
pub(super) const ENDPOINT_FIELDS: usize = TraceLayout::BYTECODE_WORDS + 1;
/// Bytecode rows one host thread takes at least.
const ROWS: usize = 1 << 10;

const ZERO: F128 = F128::from_raw(0);

/// Why a lift or round plan has no device image.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum ImageError {
    #[error("the bit lift maps zero to a nonzero value")]
    Affine,
    #[error("the trace has {count} words; the device reads at most {MAX_WORDS}")]
    Words { count: usize },
    #[error("the lift reads trace word {word} of {count}")]
    TraceWord { word: usize, count: usize },
    #[error("the lift reads bytecode word {word} past the resident bytecode width")]
    BytecodeWord { word: usize },
    #[error("the image reads {count} digit columns; the device reads at most {MAX_DIGITS}")]
    Digits { count: usize },
    #[error("the round plan's factor tables are scaled; compile from unit coefficients")]
    Scaled,
    #[error("the plan has {shapes} shapes and {factors} factors, not five and eight")]
    Geometry { shapes: usize, factors: usize },
    #[error("the trace has no bytecode rows")]
    Rows,
    #[error("a selector cannot be read from resident expansion: {0}")]
    Selector(&'static str),
    #[error("the image does not fit 64-bit field offsets")]
    Overflow,
}

/// `RcImage` in `cuda/device/router_cycles.cu`: field offsets into the image.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ImageArgs {
    pub bytes: u64,
    pub coefficients: u64,
    pub rows: u64,
    pub row_count: u64,
    /// The row endpoint table: four lifted words, then digits and flags in one field.
    pub endpoints: u64,
    /// Optional `[λ_L, λ_S]` placed straddle count weights, or zero when inactive.
    pub count_weights: u64,
    /// Shape `s`, encoded digit `e` at `digit_tables[k] + s * digit_lens[k] + e`.
    pub digit_tables: [u64; MAX_DIGITS],
    /// Encoded digit `e` at `factor_tables[f] + e`; entry zero is zero.
    pub factor_tables: [u64; FACTORS],
    /// Zero for a column that adds no lift term.
    pub digit_lens: [u32; MAX_DIGITS],
    pub factor_lens: [u32; FACTORS],
    pub factor_digit: [u32; FACTORS],
    /// The shape of each role: variant, low triple, high triple, memory, branch.
    pub sources: [u32; SHAPES],
    /// The factor of each role position, as `WeightedRoles::columns`.
    pub columns: [u32; FACTORS],
    /// Each word uses two bits per shape: zero, unit, or general coefficient.
    pub word_terms: [u32; MAX_WORDS],
    /// Shapes with a nonzero table for each digit.
    pub digit_shapes: [u32; MAX_DIGITS],
    pub words: u32,
    pub digits: u32,
    pub additive: u32,
    pub selectors: [u32; MAX_DIGITS],
    pub inc_word: u32,
    pub pad: u32,
}

const _: () = assert!(
    size_of::<ImageArgs>()
        == (6 + MAX_DIGITS + FACTORS) * 8
            + (5 + SHAPES + 3 * FACTORS + MAX_WORDS + 3 * MAX_DIGITS) * 4
);

/// What the core checks against its tables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageShape {
    pub words: u32,
    pub digits: u32,
    pub has_additive: bool,
}

/// What resident images read from the program and no challenge changes, so one
/// declaration serves every proof.
pub(crate) struct ResidentProgram {
    rows: Arc<[BytecodeRow]>,
    pub(super) selectors: SelectorProgram,
    pub(super) input: Option<TableId<F128>>,
    packed: OnceLock<Vec<F128>>,
    digit_columns: Vec<usize>,
}

impl Debug for ResidentProgram {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("ResidentProgram")
            .field("rows", &self.rows.len())
            .finish_non_exhaustive()
    }
}

impl ResidentProgram {
    /// `lift` and `plan` name the digit columns the images will read.
    pub(crate) fn new(
        lift: &LiftPlan,
        plan: &RouterRoundPlan,
        layout: &TraceLayout,
        rows: &[BytecodeRow],
    ) -> Result<Self, ImageError> {
        let digit_columns = digit_columns(lift, plan)?;
        let selectors = SelectorProgram::new(layout, rows, &digit_columns)
            .map_err(|error| ImageError::Selector(error.0))?;
        Ok(Self {
            rows: rows.into(),
            input: None,
            packed: OnceLock::new(),
            selectors,
            digit_columns,
        })
    }

    pub(crate) fn declare(
        shape: &mut Shape,
        lift: &LiftPlan,
        plan: &RouterRoundPlan,
        layout: &TraceLayout,
        rows: &[BytecodeRow],
    ) -> Result<Arc<Self>, ScheduleError> {
        let refuse = || ScheduleError::at(0, Failure::TableShape);
        let columns = digit_columns(lift, plan).map_err(|_| refuse())?;
        if let Some(prior) = shape.router_programs().find(|prior| {
            &prior.origin().layout == layout.layout()
                && prior.digit_columns == columns
                && prior.rows() == rows
        }) {
            return Ok(Arc::clone(prior));
        }
        let mut program = Self::new(lift, plan, layout, rows).map_err(|_| refuse())?;
        let slot = shape.router_programs().count();
        program.input = Some(shape.static_input(
            StaticInput::RouterWords(slot),
            rows.len().checked_mul(3).ok_or_else(refuse)?,
            ROUTER_CYCLES..=ROUTER_CYCLES,
        )?);
        Ok(Arc::new(program))
    }

    pub(super) fn packed(&self) -> &[F128] {
        self.packed.get_or_init(|| {
            let _span = tracing::info_span!("cuda.router_cycles.pack_rows").entered();
            self.rows
                .par_iter()
                .zip(&self.selectors.row_digits)
                .map(|(row, &digits)| {
                    let [a, b, c, d] = bytecode_words(row);
                    let flags = u64::from(row.exit)
                        | (u64::from(row.variant == Some(Variant::ADVICE)) << 1);
                    let pack =
                        |lo: u64, hi: u64| F128::from_raw(u128::from(lo) | (u128::from(hi) << 64));
                    [pack(a, b), pack(c, d), pack(digits, flags)]
                })
                .collect::<Vec<_>>()
                .into_flattened()
        })
    }

    pub(crate) fn shared_rows(&self) -> Arc<[BytecodeRow]> {
        Arc::clone(&self.rows)
    }

    pub(crate) fn rows(&self) -> &[BytecodeRow] {
        &self.rows
    }

    pub(crate) fn origin(&self) -> &TraceOrigin {
        &self.selectors.origin
    }
}

/// The compiled image and its offsets.
#[derive(Clone, Debug)]
pub struct RouterCyclesImage {
    values: Vec<F128>,
    args: ImageArgs,
    kinds: [u32; FACTORS],
    digit_columns: Vec<usize>,
    opening_factors: Vec<(Factor, usize)>,
    pub(super) resident: Option<Arc<ResidentProgram>>,
}

impl RouterCyclesImage {
    /// Compiles `lift` and the unit-coefficient `plan` over `source`'s
    /// bytecode. `additive` adds the branch role's Boolean column.
    pub fn compile<S: CycleSource>(
        source: &S,
        lift: &LiftPlan,
        plan: &RouterRoundPlan,
        additive: bool,
    ) -> Result<Self, ImageError> {
        Self::build(
            lift,
            plan,
            additive,
            source.trace_words(),
            source.bytecode_rows(),
            Some(|word, row| source.bytecode_word(word, row)),
        )
    }

    /// Compiles only the static bytecode and layout metadata. The run reads
    /// dynamic selector digits, flags and word openings from the leased trace.
    #[cfg(test)]
    pub(crate) fn compile_resident(
        lift: &LiftPlan,
        plan: &RouterRoundPlan,
        additive: bool,
        layout: &TraceLayout,
        program: &Arc<ResidentProgram>,
    ) -> Result<Self, ImageError> {
        Self::compile_resident_with_counts(lift, plan, additive, layout, program, None)
    }

    /// Compiles static bytecode, layout metadata, and optional placed straddle
    /// count weights `[λ_L, λ_S]` from `variant_count_weights(x)`.
    pub(crate) fn compile_resident_with_counts(
        lift: &LiftPlan,
        plan: &RouterRoundPlan,
        additive: bool,
        layout: &TraceLayout,
        program: &Arc<ResidentProgram>,
        count_weights: Option<[F128; 2]>,
    ) -> Result<Self, ImageError> {
        if let Some(&word) = lift
            .bytecode_words()
            .iter()
            .find(|&&word| word >= TraceLayout::BYTECODE_WORDS)
        {
            return Err(ImageError::BytecodeWord { word });
        }
        let ResidentProgram {
            rows: bytecode,
            selectors,
            ..
        } = program.as_ref();
        let mut image = Self::build(
            lift,
            plan,
            additive,
            layout.trace_words(),
            bytecode.len(),
            program
                .input
                .is_none()
                .then_some(|word: usize, row: usize| bytecode_words(&bytecode[row])[word]),
        )?;
        if image.digit_columns != program.digit_columns {
            return Err(ImageError::Selector(
                "a digit column the program did not declare",
            ));
        }
        image.args.selectors[..selectors.columns.len()].copy_from_slice(&selectors.columns);
        image.args.inc_word = TraceLayout::inc_word() as u32;
        if let Some(weights) = count_weights {
            // Placed before the recipes/endpoints so `rows - SHAPES * ENDPOINT_FIELDS` stays intact.
            image.args.count_weights = image.values.len() as u64;
            image.values.extend(weights);
        }
        if program.input.is_some() {
            // The device fills the two K-row sections and the variant terminal recipe.
            for shape in lift.shapes() {
                image.values.push(shape.constant);
                let mut coefficients = [ZERO; TraceLayout::BYTECODE_WORDS];
                for (&word, &value) in lift.bytecode_words().iter().zip(&shape.bytecode) {
                    coefficients[word] += value;
                }
                image.values.extend(coefficients);
            }
            image.args.rows = image.values.len() as u64;
            image.args.endpoints = image.args.rows + (SHAPES * bytecode.len()) as u64;
        } else {
            image.args.endpoints = image.values.len() as u64;
            image
                .values
                .push(lift.shapes()[image.args.sources[0] as usize].constant);
            extend_rows::<ENDPOINT_FIELDS>(&mut image.values, bytecode.len(), |at| {
                let row = &bytecode[at];
                let [a, b, c, d] = bytecode_words(row).map(|word| lift.lift().evaluate(word));
                let digits = u128::from(selectors.row_digits[at]);
                let flags =
                    u128::from(row.exit) | (u128::from(row.variant == Some(Variant::ADVICE)) << 1);
                [a, b, c, d, F128::from_raw(digits | (flags << 64))]
            });
            let mut coefficients = [ZERO; TraceLayout::BYTECODE_WORDS];
            let variant = &lift.shapes()[image.args.sources[0] as usize];
            for (&word, &value) in lift.bytecode_words().iter().zip(&variant.bytecode) {
                if let Some(coefficient) = coefficients.get_mut(word) {
                    *coefficient = value;
                }
            }
            image.values.extend(coefficients);
        }
        image.opening_factors = [
            (Factor::Variant, layout.variant()),
            (Factor::ShiftKind, layout.shift_kind()),
            (Factor::AccessKind, layout.access_kind()),
            (Factor::KeyKind, layout.key_kind()),
            (Factor::Branch, layout.branch()),
            (Factor::ShouldBranch, layout.should_branch()),
        ]
        .into_iter()
        .chain(
            (0..layout.pos_digits())
                .filter_map(|i| Some((Factor::Pos(u8::try_from(i).ok()?), layout.pos(i)?))),
        )
        .filter_map(|(factor, column)| {
            let mut matching = plan
                .columns()
                .iter()
                .enumerate()
                .filter_map(|(index, &other)| (column == other).then_some(index));
            let index = matching.next()?;
            matching.next().is_none().then_some((factor, index))
        })
        .collect();
        image.resident = Some(Arc::clone(program));
        Ok(image)
    }

    fn build(
        lift: &LiftPlan,
        plan: &RouterRoundPlan,
        additive: bool,
        words: usize,
        rows: usize,
        bytecode_word: Option<impl Fn(usize, usize) -> u64 + Sync>,
    ) -> Result<Self, ImageError> {
        let map = lift.lift();
        if map.evaluate(0) != ZERO {
            return Err(ImageError::Affine);
        }
        let shapes = lift.shapes();
        if shapes.len() != SHAPES || plan.tables().len() != FACTORS {
            return Err(ImageError::Geometry {
                shapes: shapes.len(),
                factors: plan.tables().len(),
            });
        }
        if plan
            .inverses()
            .iter()
            .any(|&inverse| inverse != F128::from_raw(1))
        {
            return Err(ImageError::Scaled);
        }
        if words > MAX_WORDS {
            return Err(ImageError::Words { count: words });
        }
        if let Some(&word) = lift.trace_words().iter().find(|&&w| w >= words) {
            return Err(ImageError::TraceWord { word, count: words });
        }
        if rows == 0 {
            return Err(ImageError::Rows);
        }
        let digit_columns = digit_columns(lift, plan)?;

        // The second addend holds the byte tables and, usually, the small ones.
        let host_rows = if bytecode_word.is_some() { rows } else { 0 };
        let mut values =
            Vec::with_capacity(host_rows * (SHAPES + ENDPOINT_FIELDS) + 2 * BYTE_ENTRIES);
        for byte in 0..8 {
            values.extend((0..256_u64).map(|v| map.evaluate(v << (8 * byte))));
        }
        let mut args = ImageArgs {
            coefficients: values.len() as u64,
            ..ImageArgs::default()
        };
        for (s, shape) in shapes.iter().enumerate() {
            let mut row = vec![ZERO; words];
            for (&word, &coefficient) in lift.trace_words().iter().zip(&shape.trace) {
                row[word] = coefficient;
                let term = if coefficient == ZERO {
                    0
                } else if coefficient == F128::from_raw(1) {
                    1
                } else {
                    2
                };
                args.word_terms[word] |= term << (2 * s);
            }
            values.extend(row);
        }
        args.rows = values.len() as u64;
        args.row_count = rows as u64;
        if let Some(bytecode_word) = bytecode_word {
            let constants: [F128; SHAPES] = array::from_fn(|s| shapes[s].constant);
            let terms: Vec<(usize, [F128; SHAPES])> = lift
                .bytecode_words()
                .iter()
                .enumerate()
                .map(|(at, &word)| (word, array::from_fn(|s| shapes[s].bytecode[at])))
                .collect();
            extend_rows::<SHAPES>(&mut values, rows, |row| {
                let mut out = constants;
                for (word, coefficients) in &terms {
                    let lifted = map.evaluate(bytecode_word(*word, row));
                    for (out, &coefficient) in out.iter_mut().zip(coefficients) {
                        if coefficient != ZERO {
                            *out += coefficient * lifted;
                        }
                    }
                }
                out
            });
        }
        for (slot, column) in digit_columns.iter().enumerate() {
            let Ok(position) = lift.columns().binary_search(column) else {
                continue;
            };
            let len = shapes[0].digits[position].len();
            args.digit_tables[slot] = values.len() as u64;
            args.digit_lens[slot] = u32::try_from(len).map_err(|_| ImageError::Overflow)?;
            for (s, shape) in shapes.iter().enumerate() {
                let table = &shape.digits[position];
                args.digit_shapes[slot] |= u32::from(table.iter().any(|&value| value != ZERO)) << s;
                values.extend(table);
            }
        }
        for (factor, (table, column)) in plan.tables().iter().zip(plan.columns()).enumerate() {
            args.factor_tables[factor] = values.len() as u64;
            args.factor_lens[factor] =
                u32::try_from(table.len() + 1).map_err(|_| ImageError::Overflow)?;
            args.factor_digit[factor] = digit_columns
                .binary_search(column)
                .map_err(|_| ImageError::Overflow)? as u32;
            values.push(ZERO);
            values.extend(table);
        }
        let roles = plan.roles();
        args.sources = roles.sources().map(|s| s as u32);
        args.columns = roles.columns().map(|c| c as u32);
        args.words = words as u32;
        args.digits = digit_columns.len() as u32;
        args.additive = u32::from(additive);
        let columns = roles.columns();
        let mut kinds = [UNSCALED; FACTORS];
        for (role, position) in [0, 3, 4, 5, 6].into_iter().enumerate() {
            kinds[columns[position]] = role as u32;
        }
        Ok(Self {
            values,
            args,
            kinds,
            digit_columns,
            opening_factors: Vec::new(),
            resident: None,
        })
    }

    pub(super) fn opening_code(&self, opening: RouterCyclesOpening) -> Option<u32> {
        let code = match opening {
            RouterCyclesOpening::Word(word) => match word {
                SourceWord::Rs1Value => TraceLayout::rs1_value(),
                SourceWord::Rs2Value => TraceLayout::rs2_value(),
                SourceWord::RdPreValue => TraceLayout::rd_pre_value(),
                SourceWord::RamReadValue => TraceLayout::ram_read_value(),
                SourceWord::NextPC => TraceLayout::next_pc(),
                SourceWord::Inc => TraceLayout::inc_word(),
                SourceWord::Imm => MAX_WORDS + TraceLayout::imm(),
                SourceWord::FallThroughPC => MAX_WORDS + TraceLayout::fall_through_pc(),
                SourceWord::PCPlusImm => MAX_WORDS + TraceLayout::pc_plus_imm(),
                SourceWord::PC => MAX_WORDS + TraceLayout::pc(),
                SourceWord::PrevAddress => TraceLayout::prev_address(),
                SourceWord::PrevFT2 => TraceLayout::prev_ft2(),
                SourceWord::One => return None,
            },
            RouterCyclesOpening::Advice => ENDPOINT_WORDS,
            RouterCyclesOpening::StraddleCount(Family::StraddleLoad) => ENDPOINT_WORDS + 1,
            RouterCyclesOpening::StraddleCount(Family::StraddleStore) => ENDPOINT_WORDS + 2,
            RouterCyclesOpening::VariantBits => SCANNED_FIELDS,
            RouterCyclesOpening::Factor(factor) => {
                let &(_, index) = self
                    .opening_factors
                    .iter()
                    .find(|(name, _)| *name == factor)?;
                SCANNED_FIELDS + 1 + index
            }
            RouterCyclesOpening::Exit => SCANNED_FIELDS + 1 + FACTORS,
            RouterCyclesOpening::Hosted => return Some(u32::MAX),
        };
        (code >= MAX_WORDS || code < self.args.words as usize).then_some(code as u32)
    }

    pub(crate) fn device_fields(&self) -> usize {
        if self
            .resident
            .as_ref()
            .is_some_and(|program| program.input.is_some())
        {
            self.values.len()
                + self.args.row_count as usize * (SHAPES + ENDPOINT_FIELDS)
                + ENDPOINT_FIELDS
        } else {
            self.values.len()
        }
    }

    /// The host prefix of the image, uploaded once per program and `x`.
    pub fn values(&self) -> &[F128] {
        &self.values
    }

    /// The digit columns of [`digit_words`], in order.
    pub fn digit_columns(&self) -> &[usize] {
        &self.digit_columns
    }

    pub fn layout(&self) -> ImageShape {
        ImageShape {
            words: self.args.words,
            digits: self.args.digits,
            has_additive: self.args.additive != 0,
        }
    }

    pub(crate) fn args(&self) -> ImageArgs {
        self.args
    }

    /// For each factor, the role whose coefficient scales it, or [`UNSCALED`].
    pub(crate) fn kinds(&self) -> [u32; FACTORS] {
        self.kinds
    }
}

/// Each cycle's encoded digits of `image`'s columns, cycle-major and four
/// `u16` per word: zero for absence and `d + 1` (saturating) for digit `d`.
pub fn digit_words<S: CycleSource>(source: &S, image: &RouterCyclesImage) -> Vec<u64> {
    let columns = image.digit_columns();
    let entries = source.cycles() * columns.len();
    let mut words = vec![0_u64; entries.div_ceil(4).max(1)];
    for cycle in 0..source.cycles() {
        for (slot, &column) in columns.iter().enumerate() {
            let encoded = source.digit(column, cycle).map_or(0, |d| {
                u16::try_from(d.saturating_add(1)).unwrap_or(u16::MAX)
            });
            let at = cycle * columns.len() + slot;
            words[at / 4] |= u64::from(encoded) << (16 * (at % 4));
        }
    }
    words
}

/// The trace's digit columns that the lift and the selectors read, in order.
fn digit_columns(lift: &LiftPlan, plan: &RouterRoundPlan) -> Result<Vec<usize>, ImageError> {
    let mut columns: Vec<usize> = lift
        .columns()
        .iter()
        .chain(plan.columns())
        .copied()
        .collect();
    columns.sort_unstable();
    columns.dedup();
    if columns.len() > MAX_DIGITS {
        return Err(ImageError::Digits {
            count: columns.len(),
        });
    }
    Ok(columns)
}

/// Appends `row(0)`, `row(1)`, up to `row(rows - 1)`, computed on the host's threads.
fn extend_rows<const N: usize>(
    values: &mut Vec<F128>,
    rows: usize,
    row: impl Fn(usize) -> [F128; N] + Sync,
) {
    let len = rows * N;
    values.reserve(len);
    values.spare_capacity_mut()[..len]
        .par_chunks_exact_mut(N)
        .with_min_len(ROWS)
        .enumerate()
        .for_each(|(at, out)| {
            for (slot, value) in out.iter_mut().zip(row(at)) {
                let _ = slot.write(value);
            }
        });
    // SAFETY: the loop wrote each of the `len` slots past the old length.
    unsafe { values.set_len(values.len() + len) };
}
