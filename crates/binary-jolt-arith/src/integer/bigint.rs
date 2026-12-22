//! Fixed-modulus integer rows for the bigint BitZ record catalog.

use crate::family::capacity::RecordTable;
use binary_jolt_isa::{BigintFlavour, BigintOperation};
use num_bigint::{BigInt, BigUint};
use std::sync::OnceLock;
use thiserror::Error;

use super::class::residual_bound;
use super::placement::{dyadic_columns, ColumnShape};
use super::{Equation, LinearForm, MOpcode, SliceRead};
use wide::{mul_div_rem, mul_rem, WORDS};

mod wide;

/// Every RAM port's width in bits.
const WIDTH: u32 = u64::BITS * WORDS as u32;

/// Views in logical order, with the virtual RAM ports before the committed
/// advice. Inversion omits A. Each RAM view is little-endian by word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WideViewKind {
    A,
    B,
    C,
    Slack,
    Quotient,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WideView {
    pub kind: WideViewKind,
    pub offset: u32,
    pub width: u32,
}

#[derive(Debug)]
pub enum BigintInput<'a, T = BigUint> {
    MulMod { a: &'a T, b: &'a T },
    InvMod { b: &'a T },
}

impl<T> Copy for BigintInput<'_, T> {}

impl<T> Clone for BigintInput<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

/// The honest outputs of one call in little-endian words: the result `C`,
/// the slack `S = p - 1 - C` and the quotient `Q` of `AB = Qp + C` for
/// multiplication or `CB - 1 = Qp` for inversion.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BigintOutputs {
    result: [u64; WORDS],
    slack: [u64; WORDS],
    quotient: [u64; WORDS + 1],
}

/// Operands that fit their ports, in little-endian words.
#[derive(Clone, Copy)]
enum Operands {
    MulMod { a: [u64; WORDS], b: [u64; WORDS] },
    InvMod { b: [u64; WORDS] },
}

impl BigintOutputs {
    /// The outputs of `flavour` modulo its catalogue prime. Fails when the
    /// input's operation is not the flavour's, when an operand does not fit
    /// its port, or when inversion's operand has no inverse.
    pub fn new(flavour: BigintFlavour, input: BigintInput<'_>) -> Result<Self, BigintError> {
        Self::of_operands(flavour, Operands::new(flavour.operation(), input)?, None)
    }

    /// Computes the same outputs directly from little-endian port words.
    pub fn from_words(
        flavour: BigintFlavour,
        input: BigintInput<'_, [u64; WORDS]>,
    ) -> Result<Self, BigintError> {
        let operands = Operands::from_words(flavour.operation(), input)?;
        Self::of_operands(flavour, operands, None)
    }

    /// Computes the quotient and slack from replay operands and the recorded result.
    pub fn from_words_with_result(
        flavour: BigintFlavour,
        input: BigintInput<'_, [u64; WORDS]>,
        result: [u64; WORDS],
    ) -> Result<Self, BigintError> {
        let operands = Operands::from_words(flavour.operation(), input)?;
        Self::of_operands(flavour, operands, Some(result))
    }

    /// Computes only the result word array for execution without recording.
    pub fn result_from_words(
        flavour: BigintFlavour,
        input: BigintInput<'_, [u64; WORDS]>,
    ) -> Result<[u64; WORDS], BigintError> {
        match Operands::from_words(flavour.operation(), input)? {
            Operands::MulMod { a, b } => Ok(mul_rem(&a, &b, &flavour.modulus())),
            Operands::InvMod { b } => {
                wide::inv_mod(b, flavour.modulus()).ok_or(BigintError::NonInvertible)
            }
        }
    }

    fn of_operands(
        flavour: BigintFlavour,
        operands: Operands,
        recorded: Option<[u64; WORDS]>,
    ) -> Result<Self, BigintError> {
        let modulus = flavour.modulus();
        let (quotient, result) = match operands {
            Operands::MulMod { a, b } => mul_div_rem(&a, &b, &modulus),
            Operands::InvMod { b } => {
                let result = match recorded {
                    Some(result) => result,
                    None => invert(flavour, &b)?,
                };
                // `CB = Qp + 1`, so the remainder is one.
                (mul_div_rem(&result, &b, &modulus).0, result)
            }
        };
        let result = recorded.unwrap_or(result);
        Ok(Self {
            result,
            slack: wide::sub(&modulus, &result, true),
            quotient,
        })
    }

    pub fn result(&self) -> &[u64; WORDS] {
        &self.result
    }

    pub fn slack(&self) -> &[u64; WORDS] {
        &self.slack
    }

    pub fn quotient(&self) -> &[u64; WORDS + 1] {
        &self.quotient
    }
}

fn invert(flavour: BigintFlavour, b: &[u64; WORDS]) -> Result<[u64; WORDS], BigintError> {
    let inverse = integer_from_words(b)
        .modinv(catalogue_modulus(flavour))
        .ok_or(BigintError::NonInvertible)?;
    fit_words(&inverse.to_u64_digits())
}

impl Operands {
    /// Checks the operation before the operand widths.
    fn new(operation: BigintOperation, input: BigintInput<'_>) -> Result<Self, BigintError> {
        Self::fit(operation, input, |value| fit_words(&value.to_u64_digits()))
    }

    fn from_words(
        operation: BigintOperation,
        input: BigintInput<'_, [u64; WORDS]>,
    ) -> Result<Self, BigintError> {
        Self::fit(operation, input, |words| Ok(*words))
    }

    fn fit<T>(
        operation: BigintOperation,
        input: BigintInput<'_, T>,
        fit: impl Fn(&T) -> Result<[u64; WORDS], BigintError>,
    ) -> Result<Self, BigintError> {
        match (operation, input) {
            (BigintOperation::MulMod, BigintInput::MulMod { a, b }) => Ok(Self::MulMod {
                a: fit(a)?,
                b: fit(b)?,
            }),
            (BigintOperation::InvMod, BigintInput::InvMod { b }) => Ok(Self::InvMod { b: fit(b)? }),
            _ => Err(BigintError::Operation),
        }
    }
}

/// `words` zero-extended to a port, or `InputWidth` when a higher word is set.
fn fit_words(words: &[u64]) -> Result<[u64; WORDS], BigintError> {
    let mut fitted = [0; WORDS];
    for (index, &word) in words.iter().enumerate() {
        match fitted.get_mut(index) {
            Some(slot) => *slot = word,
            None if word != 0 => return Err(BigintError::InputWidth(WIDTH)),
            None => {}
        }
    }
    Ok(fitted)
}

/// The flavour's prime from the `binary-jolt-xbigint` catalogue.
/// `checker_matches_all_256_bit_classes` pins every entry to the checker's
/// prime, so no reduction divides by zero.
#[expect(
    clippy::indexing_slicing,
    reason = "each assigned prime slot has exactly two flavours"
)]
fn catalogue_modulus(flavour: BigintFlavour) -> &'static BigUint {
    const SLOTS: usize = BigintFlavour::COUNT / 2;
    static MODULI: [OnceLock<BigUint>; SLOTS] = [const { OnceLock::new() }; SLOTS];
    MODULI[flavour.prime_slot()].get_or_init(|| {
        BigUint::from_bytes_le(flavour.modulus().map(u64::to_le_bytes).as_flattened())
    })
}

fn digits(words: [u64; WORDS]) -> impl Iterator<Item = u32> {
    words
        .into_iter()
        .flat_map(|word| [word as u32, (word >> 32) as u32])
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum BigintError {
    #[error("input operation does not match the bigint class")]
    Operation,
    #[error("an input does not fit the class's {0}-bit RAM port")]
    InputWidth(u32),
    #[error("the input is not invertible modulo the class modulus")]
    NonInvertible,
}

/// A logical record packed in little-endian words. The high padding bits
/// of the last word are zero.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BigintRecord {
    words: Vec<u64>,
    advice_start: usize,
}

impl BigintRecord {
    pub fn logical_words(&self) -> &[u64] {
        &self.words
    }

    /// The concatenated slack and quotient, in that order.
    pub fn advice_words(&self) -> &[u64] {
        self.words.split_at(self.advice_start).1
    }
}

/// Arithmetic for one assigned (prime slot, operation) pair.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BigintClass {
    flavour: BigintFlavour,
    width: u32,
    views: Vec<WideView>,
    equations: [Equation; 2],
}

impl BigintClass {
    /// Catalog and class-count order: MULMOD then INVMOD for each assigned slot.
    pub fn all() -> impl Iterator<Item = Self> {
        BigintFlavour::all().map(Self::new)
    }

    // MULMOD splits 2W + 1 advice bits between slack and quotient, even
    // for narrower moduli. INVMOD omits A and uses two W-bit advice views.
    pub(crate) const fn logical_bits_for(flavour: BigintFlavour) -> u32 {
        match flavour.operation() {
            BigintOperation::MulMod => 5 * WIDTH + 1,
            BigintOperation::InvMod => 4 * WIDTH,
        }
    }

    #[expect(
        clippy::expect_used,
        reason = "each operation defines every view it reads"
    )]
    pub fn new(flavour: BigintFlavour) -> Self {
        let op = flavour.operation();
        let width = WIDTH;
        let modulus = flavour.modulus();
        let last_residue = wide::sub(&modulus, &[0; WORDS], true);
        let slack = match op {
            BigintOperation::MulMod => last_residue
                .iter()
                .enumerate()
                .rev()
                .find(|&(_, &word)| word != 0)
                .map_or(0, |(i, word)| i as u32 * u64::BITS + word.bit_width()),
            BigintOperation::InvMod => width,
        };
        let ports: &[WideViewKind] = match op {
            BigintOperation::MulMod => &[WideViewKind::A, WideViewKind::B, WideViewKind::C],
            BigintOperation::InvMod => &[WideViewKind::B, WideViewKind::C],
        };
        let quotient = Self::logical_bits_for(flavour) - ports.len() as u32 * width - slack;
        let views: Vec<_> = ports
            .iter()
            .map(|&kind| (kind, width))
            .chain([
                (WideViewKind::Slack, slack),
                (WideViewKind::Quotient, quotient),
            ])
            .scan(0, |offset, (kind, width)| {
                let view = WideView {
                    kind,
                    offset: *offset,
                    width,
                };
                *offset += width;
                Some(view)
            })
            .collect();
        let form = |kind| {
            let (index, view) = views
                .iter()
                .enumerate()
                .find(|(_, view)| view.kind == kind)
                .expect("the operation defines this view");
            (0..view.width)
                .step_by(u64::BITS as usize)
                .map(|lo| LinearForm::slice(index, lo, (view.width - lo).min(u64::BITS)).shl(lo))
                .fold(LinearForm::default(), |form, limb| form + limb)
        };
        let one = LinearForm::constant(1, 0);
        let max_result = one.scale_unit_terms(digits(last_residue));
        let quotient = form(WideViewKind::Quotient).scale_unit_terms(digits(modulus));
        let b = form(WideViewKind::B);
        let c = form(WideViewKind::C);
        let main = match op {
            BigintOperation::MulMod => {
                Equation::rank_one(form(WideViewKind::A), b, quotient + c.clone())
            }
            BigintOperation::InvMod => Equation::rank_one(c.clone(), b, quotient + one.clone()),
        };
        let guard = Equation::rank_one(
            LinearForm::default(),
            one,
            c + form(WideViewKind::Slack) - max_result,
        );
        Self {
            flavour,
            width,
            views,
            equations: [main, guard],
        }
    }

    pub fn flavour(&self) -> BigintFlavour {
        self.flavour
    }

    pub fn ordinal(&self) -> usize {
        usize::from(self.flavour.index())
    }

    /// The global integer class identifier, including in a profile without M.
    pub fn class_id(&self) -> usize {
        MOpcode::ALL.len() + self.ordinal()
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn modulus(&self) -> &BigUint {
        catalogue_modulus(self.flavour)
    }

    pub fn views(&self) -> &[WideView] {
        &self.views
    }

    pub fn logical_bits(&self) -> u32 {
        Self::logical_bits_for(self.flavour)
    }

    pub fn hint_bits(&self) -> u32 {
        self.logical_bits() - self.ram_bits()
    }

    fn ram_bits(&self) -> u32 {
        self.views
            .iter()
            .take_while(|view| view.kind != WideViewKind::Slack)
            .map(|view| view.width)
            .sum()
    }

    /// Original-root advice rectangles, relative to the start of S.
    pub fn advice_blocks(&self) -> impl Iterator<Item = ColumnShape> {
        dyadic_columns(self.hint_bits())
    }

    /// (Advice block, first rank, log height) in original-root allocation order.
    pub fn advice_pieces(
        &self,
        table: RecordTable,
    ) -> impl Iterator<Item = (ColumnShape, u64, u32)> {
        self.advice_blocks().flat_map(move |block| {
            table
                .rank_spans()
                .map(move |(first, log)| (block, first, log))
        })
    }

    /// The aligned word and scalar reads needed to cover the advice blocks.
    pub fn advice_chunks(&self) -> impl Iterator<Item = ColumnShape> {
        self.advice_blocks().flat_map(ColumnShape::word_chunks)
    }

    /// Main equation followed by the one-product canonicality guard.
    pub fn equations(&self) -> &[Equation; 2] {
        &self.equations
    }

    /// Maximum absolute residual over both rows and all Boolean assignments.
    #[expect(
        clippy::expect_used,
        reason = "the catalog forms read only declared views"
    )]
    pub fn residual_bound(&self) -> BigInt {
        let offsets: Vec<_> = self.views.iter().map(|view| view.offset).collect();
        let [main, guard] = self
            .equations
            .each_ref()
            .map(|row| residual_bound(row, &offsets).expect("valid logical bits"));
        main.max(guard)
    }

    pub fn residual_bits(&self) -> u64 {
        self.residual_bound().bits()
    }

    /// Reads a lowered slice from packed logical words. A view may extend
    /// across many words, and a slice may straddle a word boundary.
    pub fn read_slice(&self, words: &[u64], slice: SliceRead) -> Option<u64> {
        let view = self.views.get(slice.view)?;
        let len = slice.mask.count_ones();
        if len == 0
            || slice.mask != u64::MAX >> (u64::BITS - len)
            || slice.lo.checked_add(len)? > view.width
        {
            return None;
        }
        let bit = view.offset + slice.lo;
        let word = (bit / u64::BITS) as usize;
        let shift = bit % u64::BITS;
        let mut value = *words.get(word)? >> shift;
        if shift + len > u64::BITS {
            value |= words.get(word + 1)? << (u64::BITS - shift);
        }
        Some(value & slice.mask)
    }

    /// Encodes multiplication operands read from little-endian RAM words.
    pub fn encode_mulmod_words(&self, a: &[u64], b: &[u64]) -> Result<BigintRecord, BigintError> {
        self.expect_operation(BigintOperation::MulMod)?;
        self.encode_operands(Operands::MulMod {
            a: fit_words(a)?,
            b: fit_words(b)?,
        })
    }

    /// Encodes an inversion operand read from little-endian RAM words.
    pub fn encode_invmod_words(&self, b: &[u64]) -> Result<BigintRecord, BigintError> {
        self.expect_operation(BigintOperation::InvMod)?;
        self.encode_operands(Operands::InvMod { b: fit_words(b)? })
    }

    /// Encodes an honest record from unsigned RAM operands. Operands need
    /// only fit their ports. Inversion fails for every multiple of the modulus.
    pub fn encode(&self, input: BigintInput<'_>) -> Result<BigintRecord, BigintError> {
        self.encode_operands(Operands::new(self.flavour.operation(), input)?)
    }

    fn expect_operation(&self, operation: BigintOperation) -> Result<(), BigintError> {
        if self.flavour.operation() == operation {
            Ok(())
        } else {
            Err(BigintError::Operation)
        }
    }

    fn encode_operands(&self, operands: Operands) -> Result<BigintRecord, BigintError> {
        let outputs = BigintOutputs::of_operands(self.flavour, operands, None)?;
        Ok(self.pack_outputs(operands, &outputs))
    }

    /// Packs the outputs already computed for this class and its operands.
    pub fn encode_outputs(
        &self,
        input: BigintInput<'_, [u64; WORDS]>,
        outputs: &BigintOutputs,
    ) -> Result<BigintRecord, BigintError> {
        let operands = Operands::from_words(self.flavour.operation(), input)?;
        Ok(self.pack_outputs(operands, outputs))
    }

    fn pack_outputs(&self, operands: Operands, outputs: &BigintOutputs) -> BigintRecord {
        let (a, b) = match operands {
            Operands::MulMod { a, b } => (a, b),
            Operands::InvMod { b } => ([0; WORDS], b),
        };
        let mut words = vec![0; self.logical_bits().div_ceil(u64::BITS) as usize];
        for view in &self.views {
            let value: &[u64] = match view.kind {
                WideViewKind::A => &a,
                WideViewKind::B => &b,
                WideViewKind::C => &outputs.result,
                WideViewKind::Slack => &outputs.slack,
                WideViewKind::Quotient => &outputs.quotient,
            };
            place(&mut words, view.offset, value);
        }
        BigintRecord {
            words,
            advice_start: (self.ram_bits() / u64::BITS) as usize,
        }
    }

    /// The public satisfying record for an unused slot: the honest record of
    /// `0 * 0` or of the inverse of 1.
    pub fn dummy(&self) -> BigintRecord {
        let zero = [0; WORDS];
        let mut one = zero;
        one[0] = 1;
        let (operands, result) = match self.flavour.operation() {
            BigintOperation::MulMod => (Operands::MulMod { a: zero, b: zero }, zero),
            BigintOperation::InvMod => (Operands::InvMod { b: one }, one),
        };
        // Both identities are exact over the integers, hence Q = 0.
        self.pack_outputs(
            operands,
            &BigintOutputs {
                result,
                slack: wide::sub(&self.flavour.modulus(), &result, true),
                quotient: [0; WORDS + 1],
            },
        )
    }
}

/// ORs `value` into `words` from bit `offset`. Honest values fit their views,
/// so no view's bits reach another's.
fn place(words: &mut [u64], offset: u32, value: &[u64]) {
    for (index, &word) in value.iter().enumerate() {
        let bit = offset as usize + index * u64::BITS as usize;
        let (at, shift) = (bit / u64::BITS as usize, bit as u32 % u64::BITS);
        if let Some(slot) = words.get_mut(at) {
            *slot |= word << shift;
        }
        if shift != 0 {
            if let Some(slot) = words.get_mut(at + 1) {
                *slot |= word >> (u64::BITS - shift);
            }
        }
    }
}

fn integer_from_words(words: &[u64]) -> BigUint {
    let bytes = words
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect::<Vec<_>>();
    BigUint::from_bytes_le(&bytes)
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::panic,
    clippy::indexing_slicing,
    reason = "test assertions panic on failure"
)]
mod tests;
