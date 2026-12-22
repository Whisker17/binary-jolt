//! The prover's view of an M instance: per present class's block, each
//! slot's view values, the left and right forms compiled to exact `i128`
//! evaluators and the output forms to residue terms; and each rectangle's
//! logical bits packed by byte.

use binary_jolt_arith::integer::bigint::BigintClass;
use binary_jolt_arith::integer::{IntegerClass, LinearForm, MOpcode, Record, SliceRead, Width};
use binary_jolt_integer::{ProofPrime, Residue, ResidueSum};
use binary_jolt_isa::BigintFlavour;
use binary_jolt_verifier::bitz::piop::{
    slot_form, Block, ClassKind, InField, IntegerLayout, RecordCounts, Side, BIGINT_CLASSES,
};
use binary_jolt_verifier::bitz::plan::IntegerClass as CatalogClass;

use rayon::prelude::*;
use std::borrow::Cow;
use std::slice::ChunksExact;

use super::ProverError;
use crate::bitz::witness::PackedLogical;

/// The most views a class has (signed DIV has six).
pub(crate) const MAX_VIEWS: usize = 6;
/// Words that hold every class's logical bits (REM has 320).
pub(crate) const RECORD_WORDS: usize = 8;

/// One bigint class's logical records in call order. Each row packs the
/// class's views at their bit offsets into the words that cover its logical
/// bits: 21 for MULMOD and 16 for INVMOD.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BigintRows {
    flavour: BigintFlavour,
    bits: u32,
    words: Vec<u64>,
}

impl BigintRows {
    pub fn new(class: &BigintClass) -> Self {
        Self {
            flavour: class.flavour(),
            bits: class.logical_bits(),
            words: Vec::new(),
        }
    }

    /// Empty rows for each fixture class, by ordinal.
    #[expect(
        clippy::expect_used,
        reason = "the fixture catalogue has a class for every ordinal below its count"
    )]
    pub fn fixture_classes() -> [Self; BIGINT_CLASSES] {
        std::array::from_fn(|ordinal| {
            Self::new(CatalogClass::bigint_arithmetic(ordinal).expect("fixture bigint class"))
        })
    }

    pub fn flavour(&self) -> BigintFlavour {
        self.flavour
    }

    /// Words per row.
    pub fn stride(&self) -> usize {
        self.bits.div_ceil(u64::BITS) as usize
    }

    /// Reserves backing storage for `rows` additional logical rows.
    pub fn reserve_rows(&mut self, rows: usize) {
        self.words.reserve_exact(rows.saturating_mul(self.stride()));
    }

    /// Builds rows from pre-validated row words in call order.
    pub(crate) fn from_checked_words(
        class: &BigintClass,
        count: usize,
        words: Vec<u64>,
    ) -> Result<Self, ProverError> {
        let mut rows = Self::new(class);
        let stride = rows.stride();
        if words.len() != count.checked_mul(stride).ok_or(ProverError::Shape)? {
            return Err(ProverError::Shape);
        }
        rows.words = words;
        Ok(rows)
    }

    /// Appends one row of the class's stride. Rejects a nonzero bit above the
    /// last view, so a row packs only the class's logical bits.
    pub fn push(&mut self, row: &[u64]) -> Result<(), ProverError> {
        let excess = self.bits % u64::BITS;
        if row.len() != self.stride()
            || (excess != 0 && row.last().is_some_and(|&last| last >> excess != 0))
        {
            return Err(ProverError::Shape);
        }
        self.words.extend_from_slice(row);
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.words.len() / self.stride()
    }

    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }

    pub fn get(&self, index: usize) -> Option<&[u64]> {
        self.iter().nth(index)
    }

    pub fn iter(&self) -> ChunksExact<'_, u64> {
        self.words.chunks_exact(self.stride())
    }

    /// Every row's words, back to back.
    pub fn words(&self) -> &[u64] {
        &self.words
    }
}

impl<'a> IntoIterator for &'a BigintRows {
    type Item = &'a [u64];
    type IntoIter = ChunksExact<'a, u64>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// The records of an M instance, per class in [`MOpcode::ALL`] order. Any
/// field values are accepted: a record that violates its class yields a
/// proof the verifier rejects.
#[derive(Clone, Debug, Default)]
pub struct Witness {
    pub records: [Vec<Record>; MOpcode::ALL.len()],
}

impl Witness {
    pub fn counts(&self) -> RecordCounts {
        self.records.each_ref().map(|records| records.len() as u64)
    }
}

#[inline]
fn read(slice: SliceRead, views: &[u64]) -> u64 {
    slice.read(views[slice.view])
}

/// A form's catalog lowering in exact `i128`.
#[derive(Clone, Debug)]
struct IntegerForm {
    terms: Vec<(i128, SliceRead)>,
    constant: i128,
}

impl IntegerForm {
    fn compile(form: &LinearForm) -> Option<Self> {
        let lowered = form.lower_bounded()?;
        Some(Self {
            terms: lowered.slices,
            constant: lowered.constant,
        })
    }

    #[inline]
    fn eval(&self, views: &[u64]) -> i128 {
        self.terms
            .iter()
            .fold(self.constant, |sum, &(coefficient, slice)| {
                sum + coefficient * i128::from(read(slice, views))
            })
    }
}

/// A form's catalog lowering in F_q.
#[derive(Clone, Debug)]
struct ResidueForm<'q> {
    terms: Vec<(Residue<'q>, SliceRead)>,
    constant: Residue<'q>,
}

impl<'q> ResidueForm<'q> {
    fn compile(fq: &ProofPrime<'q>, form: &LinearForm) -> Self {
        let lowered = form.lower(&InField(fq));
        Self {
            terms: lowered.slices,
            constant: lowered.constant,
        }
    }

    fn times(&self, fq: &ProofPrime<'q>, weight: Residue<'q>) -> Self {
        Self {
            terms: self
                .terms
                .iter()
                .map(|&(coefficient, slice)| (fq.mul(coefficient, weight), slice))
                .collect(),
            constant: fq.mul(self.constant, weight),
        }
    }

    #[inline]
    fn accumulate(&self, sum: &mut ResidueSum<'q>, views: &[u64]) {
        sum.add(self.constant);
        for &(coefficient, slice) in &self.terms {
            sum.fmadd_u64(coefficient, read(slice, views));
        }
    }
}

/// One block's output forms, per class equation, scaled by one weight.
pub(super) struct OutputForms<'q>(Vec<ResidueForm<'q>>);

impl<'q> OutputForms<'q> {
    /// Adds the scaled `C_e` on one view row to `sum`.
    #[inline]
    pub fn add_output(&self, sum: &mut ResidueSum<'q>, views: &[u64], equation: usize) {
        self.0[equation].accumulate(sum, views);
    }
}

/// One class equation `A B - C`.
#[derive(Clone, Debug)]
struct EquationForms<'q> {
    left: IntegerForm,
    right: IntegerForm,
    output: ResidueForm<'q>,
}

#[derive(Clone, Copy)]
struct BlockGeometry {
    records: u64,
    log_capacity: usize,
    offset: u64,
}

impl BlockGeometry {
    fn of(block: Block) -> Self {
        Self {
            records: block.records,
            log_capacity: block.log_capacity,
            offset: block.offset,
        }
    }

    fn into_block(self, opcode: MOpcode) -> Block {
        Block {
            kind: ClassKind::M(opcode),
            records: self.records,
            log_capacity: self.log_capacity,
            offset: self.offset,
        }
    }
}

/// One present class's block: per slot its class's view values, and the
/// class's own equations compiled. A slot outside every block, and an
/// equation slot past a class's equations, has no entry anywhere.
#[derive(Clone)]
pub(super) struct BlockForms<'q> {
    opcode: MOpcode,
    geometry: BlockGeometry,
    span: usize,
    stride: usize,
    dummy: [u64; MAX_VIEWS],
    equations: Vec<EquationForms<'q>>,
}

impl<'q> BlockForms<'q> {
    pub fn compile(
        fq: &ProofPrime<'q>,
        logical: &PackedLogical,
        block: Block,
    ) -> Result<Self, ProverError> {
        let opcode = block.opcode().ok_or(ProverError::Shape)?;
        let class = opcode.class();
        if class.views().len() > MAX_VIEWS {
            return Err(ProverError::TooManyViews(opcode));
        }
        let equations = (0..class.equations().len())
            .map(|equation| equation_forms(fq, class, equation, opcode))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            opcode,
            geometry: BlockGeometry::of(block),
            span: logical
                .span_index(opcode, block.offset)
                .ok_or(ProverError::Shape)?,
            stride: class.views().len(),
            dummy: view_values(class, &opcode.dummy()),
            equations,
        })
    }

    fn with_tile(&self, tile: Block) -> Result<Self, ProverError> {
        if tile.opcode() != Some(self.opcode) {
            return Err(ProverError::Shape);
        }
        let mut forms = self.clone();
        forms.geometry = BlockGeometry::of(tile);
        Ok(forms)
    }
}

pub(super) struct BlockWitness<'q, 'x> {
    logical: &'x PackedLogical,
    forms: Cow<'x, BlockForms<'q>>,
    row_start: usize,
}

impl<'q, 'x> BlockWitness<'q, 'x> {
    /// Every M block of `layout`, in placement order.
    pub fn all(
        fq: &ProofPrime<'q>,
        layout: &IntegerLayout,
        logical: &'x PackedLogical,
    ) -> Result<Vec<Self>, ProverError> {
        let mut witnesses = Vec::new();
        for &block in layout
            .blocks()
            .iter()
            .filter(|block| block.opcode().is_some())
        {
            let forms = BlockForms::compile(fq, logical, block)?;
            if layout.shared_width().is_some() {
                for (_, tile) in layout
                    .shared_record_ranges()
                    .filter(|(_, tile)| tile.opcode() == Some(forms.opcode))
                {
                    witnesses.push(Self {
                        logical,
                        forms: Cow::Owned(forms.with_tile(tile)?),
                        row_start: tile.offset as usize,
                    });
                }
            } else {
                witnesses.push(Self {
                    logical,
                    forms: Cow::Owned(forms),
                    row_start: 0,
                });
            }
        }
        Ok(witnesses)
    }

    #[cfg(feature = "test-utils")]
    pub fn borrowed(logical: &'x PackedLogical, forms: &'x BlockForms<'q>) -> Self {
        Self {
            logical,
            forms: Cow::Borrowed(forms),
            row_start: 0,
        }
    }

    pub fn block(&self) -> Block {
        self.forms.geometry.into_block(self.forms.opcode)
    }

    pub fn computed_slots(&self) -> usize {
        self.forms.geometry.records as usize
    }

    /// A whole 256-bit direct product stores the four word views in order.
    /// Split rectangles, wider shared rows and MULW use the view reader.
    pub(super) fn product_rows(&self) -> Option<&[[u64; 4]]> {
        let op = self.forms.opcode;
        if !op.direct() || op.width() != Width::DOUBLEWORD {
            return None;
        }
        let layout = self.logical.layout();
        let start = match layout.shared_width() {
            Some(8) => self.row_start * 4,
            Some(_) => return None,
            None => {
                let block = self.block();
                let rect = layout.rectangles().iter().find(|rect| {
                    rect.first_bit == 0
                        && rect.log_width == 8
                        && rect.offset.is_multiple_of(64)
                        && layout.blocks()[rect.block] == block
                })?;
                rect.offset as usize / 64
            }
        };
        let words = self
            .logical
            .words()
            .get(start..start + 4 * self.computed_slots())?;
        Some(words.as_chunks::<4>().0)
    }

    /// MUL and MULHU put opposite halves of the same unsigned product in
    /// rd. Compare both supplied limbs as well as the operands before sharing
    /// the three zerocheck columns, even for a malformed witness.
    pub(super) fn same_product_columns(&self, other: &Self) -> bool {
        if self.forms.geometry.log_capacity != other.forms.geometry.log_capacity
            || self.computed_slots() != other.computed_slots()
            || !matches!(
                (self.forms.opcode, other.forms.opcode),
                (MOpcode::MUL, MOpcode::MULHU) | (MOpcode::MULHU, MOpcode::MUL)
            )
        {
            return false;
        }
        let (Some(left), Some(right)) = (self.product_rows(), other.product_rows()) else {
            return false;
        };
        let equal = |(a, b): (&[u64; 4], &[u64; 4])| *a == [b[0], b[1], b[3], b[2]];
        if left.len() < 1024 {
            left.iter().zip(right).all(equal)
        } else {
            left.par_iter().zip(right).with_min_len(1024).all(equal)
        }
    }

    /// Only direct products qualify. Supplied records can
    /// have false outputs, so check both product halves with the encoder.
    pub(super) fn constant_operand(&self) -> Option<usize> {
        let op = self.forms.opcode;
        let count = self.computed_slots();
        if !op.direct() || count < 2 {
            return None;
        }
        let first = self.first_views();
        let last = self.views(count - 1);
        let fixed = [1, 0].into_iter().find(|&i| first[i] == last[i])?;
        let valid = |views: &[u64]| {
            let encoded = op.encode(views[0], views[1]);
            views[fixed] == first[fixed]
                && views[2] == op.width().truncate(encoded.rd)
                && views[3] == encoded.advice
        };
        let constant = if let Some(rows) = self.product_rows() {
            rows.par_iter().with_min_len(1024).all(|row| valid(row))
        } else {
            (0..count)
                .into_par_iter()
                .with_min_len(1024)
                .all(|row| valid(&self.views(row)))
        };
        constant.then_some(fixed)
    }

    /// The class's equations.
    pub fn equations(&self) -> usize {
        self.forms.equations.len()
    }

    /// `(A_e, B_e)` on one row of the block's views.
    #[inline]
    pub fn left_right(&self, views: &[u64], equation: usize) -> (i128, i128) {
        let forms = &self.forms.equations[equation];
        (forms.left.eval(views), forms.right.eval(views))
    }

    /// The output forms times `weight`, for [`OutputForms::add_output`].
    pub fn outputs_times(&self, fq: &ProofPrime<'q>, weight: Residue<'q>) -> OutputForms<'q> {
        OutputForms(
            self.forms
                .equations
                .iter()
                .map(|forms| forms.output.times(fq, weight))
                .collect(),
        )
    }

    pub fn output_value(&self, fq: &ProofPrime<'q>, views: &[u64], equation: usize) -> Residue<'q> {
        let mut sum = ResidueSum::default();
        self.forms.equations[equation]
            .output
            .accumulate(&mut sum, views);
        sum.reduce(fq)
    }

    /// Bounded decoded neighbouring rows. Every consumer shares one pair across equations.
    pub fn view_pairs(
        &self,
    ) -> impl IndexedParallelIterator<Item = ([u64; MAX_VIEWS], [u64; MAX_VIEWS])> + '_ {
        let logical = self.logical;
        let opcode = self.forms.opcode;
        let start = self.row_start;
        let span = self.forms.span;
        let pairs = self.computed_slots() / 2;
        (0..pairs).into_par_iter().map(move |pair| {
            (
                logical.views_at(opcode, span, start + 2 * pair),
                logical.views_at(opcode, span, start + 2 * pair + 1),
            )
        })
    }

    pub fn boundary_pair(&self) -> Option<([u64; MAX_VIEWS], [u64; MAX_VIEWS])> {
        (self.computed_slots() % 2 == 1)
            .then(|| (self.views(self.computed_slots() - 1), self.forms.dummy))
    }

    pub fn views(&self, slot: usize) -> [u64; MAX_VIEWS] {
        self.logical
            .views_at(self.forms.opcode, self.forms.span, self.row_start + slot)
    }
    pub fn dummy_array(&self) -> [u64; MAX_VIEWS] {
        self.forms.dummy
    }

    pub fn first_views(&self) -> [u64; MAX_VIEWS] {
        self.views(0)
    }

    pub fn dummy_views(&self) -> &[u64] {
        &self.forms.dummy[..self.forms.stride]
    }
}

fn equation_forms<'q>(
    fq: &ProofPrime<'q>,
    class: &IntegerClass,
    equation: usize,
    opcode: MOpcode,
) -> Result<EquationForms<'q>, ProverError> {
    let wide = || ProverError::WideForm(opcode);
    let form = |side| slot_form(class, equation, side).ok_or(ProverError::Shape);
    Ok(EquationForms {
        left: IntegerForm::compile(form(Side::Left)?).ok_or_else(wide)?,
        right: IntegerForm::compile(form(Side::Right)?).ok_or_else(wide)?,
        output: ResidueForm::compile(fq, form(Side::Output)?),
    })
}

/// Each view's value, cut to the view's width: the logical bits the forms
/// read are exactly the bits the packed logical reader exposes.
fn view_values(class: &IntegerClass, record: &Record) -> [u64; MAX_VIEWS] {
    let mut values = [0; MAX_VIEWS];
    for (value, view) in values.iter_mut().zip(class.views()) {
        let width = view.kind.width(class.width());
        *value = view.kind.value(class.width(), record) & (u64::MAX >> (u64::BITS - width));
    }
    values
}

/// A slot's logical bits as little-endian words.
pub fn logical_words(class: &IntegerClass, record: &Record) -> [u64; RECORD_WORDS] {
    let mut words = [0u64; RECORD_WORDS];
    for (view, value) in class.views().iter().zip(view_values(class, record)) {
        let (word, shift) = ((view.offset / 64) as usize, view.offset % 64);
        words[word] |= value << shift;
        if shift > 0 && word + 1 < RECORD_WORDS {
            words[word + 1] |= value >> (64 - shift);
        }
    }
    words
}
