//! Checked A1 ingress. Every device descriptor is an explicitly encoded word stream.

use crate::prime_word::PrimeWord;
use binary_jolt_arith::integer::{IntegerClass, LinearForm, MOpcode, SliceRead};
use binary_jolt_integer::{ProofPrime, Residue};
use binary_jolt_verifier::bitz::piop::{slot_form, ClassKind, InField, IntegerLayout, Side};
use std::ops::Range;
use thiserror::Error;

use super::layout::CompactLayout;

mod folded;
pub(crate) use folded::{FoldedRecordLayout, FoldedRecords, RecordError};

#[path = "bigint.rs"]
mod bigint;
pub(crate) use bigint::BigintPayloadLayout;
#[cfg(all(test, feature = "test-utils"))]
pub use bigint::PackedBigintClassInput;

pub(crate) const CLASS_WORDS: usize = 10;
pub(crate) const EQUATION_WORDS: usize = 15;
pub(crate) const TERM_WORDS: usize = 4;
pub(crate) const DUMMY_WORDS: usize = 5;

mod metadata;
use metadata::{Coefficients, Recipes, Symbolic};
pub(crate) use metadata::{RecordMetadata, RecordTables};

/// The only borrowed descriptor constructor. Upload the canonical layout, fill
/// its field words once on the proof stream, then publish read-only handles.
mod binding;
pub(crate) use binding::{PayloadWriter, ScatterReceipt};

#[cfg(all(test, feature = "cuda", feature = "test-utils"))]
pub(crate) use binding::FixtureLayout;

pub(super) const fn bank_used(rounds: usize, bank: usize) -> bool {
    rounds >= 2 - bank
}

#[derive(Debug, Error)]
pub enum CompactError {
    #[error("compact records have inconsistent counts, offsets, or packed bytes")]
    Shape,
    #[error("the trace domain must be a power of two addressable by u32 cycle pointers")]
    TraceDomain,
    #[error("cycle pointer {pointer} is outside trace domain {trace_rows}")]
    Pointer { pointer: u32, trace_rows: u64 },
    #[error("a compact allocation size exceeds the supported address space")]
    Overflow,
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "constructed by host fixture packers in tests")
    )]
    #[error("the compact ingress host allocation failed")]
    HostAllocation,
    #[error("a catalogue left or right form can reach 2^126")]
    IntegerBound,
    #[error("the compact record epoch or native source identity differs")]
    Identity,
    #[error("the compact record layout or modulus differs")]
    Binding,
    #[error("this stage does not support compact bigint records")]
    Bigint,
}

/// Live rows in little-endian logical-bit order, with one cycle pointer per row.
#[cfg(all(test, feature = "test-utils"))]
#[derive(Clone, Copy)]
pub struct CompactClassInput<'a> {
    pub opcode: MOpcode,
    pub logical: &'a [u8],
    pub cycles: &'a [u32],
}

/// The caller's native-source binding for one proof execution. The host adapter
/// derives `trace_rows` from its retained reader; the token names that source,
/// while the record owner separately checks the device context and layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompactSource {
    pub epoch: u64,
    pub source_id: u64,
    pub trace_rows: u64,
}

#[derive(Debug)]
pub(crate) struct ClassRows {
    pub(crate) opcode: MOpcode,
    pub(crate) records: usize,
    pub(crate) logical: Range<usize>,
    pub(crate) pointers: Range<usize>,
    pub(crate) stride: usize,
}

/// Byte offsets shared by the compact payload and the field descriptors.
#[derive(Debug)]
pub(crate) struct PayloadLayout {
    pub(crate) classes: Vec<ClassRows>,
    pub(crate) bytes: usize,
}

impl PayloadLayout {
    fn new(layout: &IntegerLayout) -> Result<Self, CompactError> {
        if layout.is_bigint() {
            return Err(CompactError::Bigint);
        }
        Self::from_counts(layout.m_blocks().map(|(opcode, b)| (opcode, b.records)))
    }

    pub(crate) fn from_counts(
        counts: impl Iterator<Item = (MOpcode, u64)>,
    ) -> Result<Self, CompactError> {
        let mut end = 0;
        let mut classes = Vec::with_capacity(counts.size_hint().0);
        for (opcode, count) in counts {
            let records = usize::try_from(count).map_err(|_| CompactError::Overflow)?;
            let stride = opcode.class().logical_bits().div_ceil(8) as usize;
            let logical = Self::append(&mut end, records, stride, 16)?;
            let pointers = Self::append(&mut end, records, size_of::<u32>(), 4)?;
            classes.push(ClassRows {
                opcode,
                records,
                logical,
                pointers,
                stride,
            });
        }
        let bytes = Self::append(&mut end, 0, 0, 16)?.end;
        Ok(Self { classes, bytes })
    }

    fn append(
        end: &mut usize,
        count: usize,
        stride: usize,
        alignment: usize,
    ) -> Result<Range<usize>, CompactError> {
        let offset = end
            .checked_add(alignment - 1)
            .map(|n| n & !(alignment - 1))
            .ok_or(CompactError::Overflow)?;
        *end = count
            .checked_mul(stride)
            .and_then(|length| offset.checked_add(length))
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or(CompactError::Overflow)?;
        Ok(offset..*end)
    }

    #[cfg(all(test, feature = "test-utils"))]
    pub(crate) fn pack(
        &self,
        trace_rows: u64,
        inputs: &[CompactClassInput<'_>],
    ) -> Result<Vec<u8>, CompactError> {
        check_trace_domain(trace_rows)?;
        if inputs.len() != self.classes.len() {
            return Err(CompactError::Shape);
        }
        let mut classes = [None; MOpcode::ALL.len()];
        for input in inputs {
            if classes[input.opcode as usize].replace(input).is_some() {
                return Err(CompactError::Shape);
            }
        }
        for span in &self.classes {
            let input = classes[span.opcode as usize].ok_or(CompactError::Shape)?;
            if input.cycles.len() != span.records || input.logical.len() != span.logical.len() {
                return Err(CompactError::Shape);
            }
        }
        let mut payload = Vec::new();
        payload
            .try_reserve_exact(self.bytes)
            .map_err(|_| CompactError::HostAllocation)?;
        payload.resize(self.bytes, 0);
        for span in &self.classes {
            let input = classes[span.opcode as usize].ok_or(CompactError::Shape)?;
            let used = span.opcode.class().logical_bits() % 8;
            if used != 0
                && input
                    .logical
                    .chunks_exact(span.stride)
                    .any(|row| row.last().is_some_and(|byte| byte >> used != 0))
            {
                return Err(CompactError::Shape);
            }
            payload[span.logical.clone()].copy_from_slice(input.logical);
            for (&pointer, output) in input
                .cycles
                .iter()
                .zip(payload[span.pointers.clone()].as_chunks_mut::<4>().0)
            {
                if u64::from(pointer) >= trace_rows {
                    return Err(CompactError::Pointer {
                        pointer,
                        trace_rows,
                    });
                }
                output.copy_from_slice(&pointer.to_le_bytes());
            }
        }
        Ok(payload)
    }
}

fn check_trace_domain(trace_rows: u64) -> Result<(), CompactError> {
    if !trace_rows.is_power_of_two() || trace_rows > u64::from(u32::MAX) + 1 {
        return Err(CompactError::TraceDomain);
    }
    Ok(())
}

struct Prepared<P> {
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "only the packed host fixture carries a non-unit payload"
        )
    )]
    payload: P,
    layout: CompactLayout,
    classes: Vec<u64>,
    equations: Vec<u64>,
    terms: Vec<u64>,
    rectangles: Vec<u64>,
    equation_count: usize,
    bank_words: [usize; 2],
    initial_words: usize,
}

#[cfg(test)]
impl Prepared<Vec<u8>> {
    fn new(
        fq: &ProofPrime<'_>,
        trace_rows: u64,
        layout: &IntegerLayout,
        inputs: &[CompactClassInput<'_>],
    ) -> Result<Self, CompactError> {
        let rows = PayloadLayout::new(layout)?;
        let payload = rows.pack(trace_rows, inputs)?;
        Self::with_payload(fq, layout, &rows, payload)
    }
}

impl<P> Prepared<P> {
    fn with_payload(
        fq: &ProofPrime<'_>,
        layout: &IntegerLayout,
        rows: &PayloadLayout,
        payload: P,
    ) -> Result<Self, CompactError> {
        Self::prepare(Coefficients::Host(fq), layout, rows, payload, None)
    }

    fn prepare(
        mut coefficients: Coefficients<'_, '_>,
        layout: &IntegerLayout,
        rows: &PayloadLayout,
        payload: P,
        wide: Option<&BigintPayloadLayout>,
    ) -> Result<Self, CompactError> {
        let compact_layout = CompactLayout::new(layout)?;
        let mut out = Self {
            payload,
            classes: vec![0; compact_layout.classes.len() * (CLASS_WORDS + DUMMY_WORDS)],
            layout: compact_layout,
            equations: Vec::new(),
            terms: Vec::new(),
            rectangles: Vec::new(),
            equation_count: 0,
            bank_words: [0; 2],
            initial_words: 0,
        };
        for index in 0..out.layout.classes.len() {
            match out.layout.classes[index].block.kind {
                ClassKind::M(_) => {
                    out.append_class(&mut coefficients, index, rows, layout.log_slots())?;
                }
                ClassKind::Bigint(_) => {
                    out.append_bigint(&mut coefficients, index, wide, layout.log_slots())?;
                }
            }
        }
        for rectangle in &out.layout.rectangles {
            out.rectangles.extend([
                rectangle.block as u64,
                u64::from(rectangle.first_bit),
                rectangle.log_width as u64,
                rectangle.log_size as u64,
                rectangle.offset,
            ]);
        }
        if out
            .bank_words
            .iter()
            .chain(&[out.initial_words])
            .any(|words| {
                words
                    .checked_mul(16)
                    .is_none_or(|bytes| bytes > isize::MAX as usize)
            })
        {
            return Err(CompactError::Overflow);
        }
        Ok(out)
    }

    fn append_class(
        &mut self,
        coefficients: &mut Coefficients<'_, '_>,
        index: usize,
        rows: &PayloadLayout,
        rounds: usize,
    ) -> Result<(), CompactError> {
        let slice = *self.layout.classes.get(index).ok_or(CompactError::Shape)?;
        let block = slice.block;
        let first_record = slice.first;
        let opcode = block.opcode().ok_or(CompactError::Shape)?;
        let span = rows
            .classes
            .iter()
            .find(|span| span.opcode == opcode)
            .ok_or(CompactError::Shape)?;
        if first_record
            .checked_add(block.records)
            .is_none_or(|end| end > span.records as u64)
        {
            return Err(CompactError::Shape);
        }
        let class = opcode.class();
        let dummy_offset = (self.layout.classes.len() * CLASS_WORDS + index * DUMMY_WORDS) * 8;
        let dummy = opcode.dummy();
        for view in class.views() {
            let width = view.kind.width(class.width());
            let value = view.kind.value(class.width(), &dummy);
            for bit in 0..width {
                if value >> bit & 1 != 0 {
                    let position = (view.offset + bit) as usize;
                    self.classes[dummy_offset / 8 + position / 64] |= 1 << (position % 64);
                }
            }
        }
        let first = self.equation_count;
        let live = usize::try_from(block.records).map_err(|_| CompactError::Overflow)?;
        for equation in 0..class.equations().len() {
            self.append_equation(coefficients, class, equation, live, rounds)?;
        }
        let capacity = 1u64
            .checked_shl(block.log_capacity as u32)
            .ok_or(CompactError::Overflow)?;
        self.classes[index * CLASS_WORDS..(index + 1) * CLASS_WORDS].copy_from_slice(&[
            span.logical.start as u64 + first_record * span.stride as u64,
            span.pointers.start as u64 + first_record * size_of::<u32>() as u64,
            block.records,
            capacity,
            u64::from(class.logical_bits()),
            span.stride as u64,
            dummy_offset as u64,
            first as u64,
            class.equations().len() as u64,
            block.offset,
        ]);
        Ok(())
    }

    fn append_equation(
        &mut self,
        coefficients: &mut Coefficients<'_, '_>,
        class: &IntegerClass,
        equation: usize,
        live: usize,
        rounds: usize,
    ) -> Result<(), CompactError> {
        self.start_equation(0);
        for side in Side::ALL {
            let form = slot_form(class, equation, side).ok_or(CompactError::Shape)?;
            let start = self.terms.len() / TERM_WORDS;
            let constant = if side == Side::Output {
                match coefficients {
                    Coefficients::Host(fq) => self.residue_form(fq, class, form)?,
                    Coefficients::Device(recipes) => {
                        self.recipe_form(recipes, form, false, |slice| Self::slice(class, slice))?
                    }
                }
            } else {
                self.integer_form(class, form)?
            };
            self.end_form(constant, start);
        }
        self.finish_equation(live, rounds)
    }

    fn recipe_form(
        &mut self,
        recipes: &mut Recipes,
        form: &LinearForm,
        wide: bool,
        span: impl Fn(SliceRead) -> Result<[u64; 2], CompactError>,
    ) -> Result<PrimeWord, CompactError> {
        let lowered = if wide {
            form.lower_wide(&Symbolic)
        } else {
            form.lower(&Symbolic)
        };
        recipes.append(
            self.equations.len(),
            true,
            wide && !lowered.slices.is_empty(),
            &lowered.constant,
        );
        for (digits, slice) in lowered.slices {
            let [offset, width] = span(slice)?;
            recipes.append(self.terms.len() + 2, false, wide, &digits);
            self.terms.extend([offset, width, 0, 0]);
        }
        Ok(PrimeWord::default())
    }

    fn start_equation(&mut self, initial_offset: usize) {
        self.equations.extend([
            initial_offset as u64,
            self.bank_words[0] as u64,
            self.bank_words[1] as u64,
        ]);
    }

    fn end_form(&mut self, constant: PrimeWord, start: usize) {
        self.equations.extend([
            constant.lo,
            constant.hi,
            start as u64,
            (self.terms.len() / TERM_WORDS - start) as u64,
        ]);
    }

    fn finish_equation(&mut self, live: usize, rounds: usize) -> Result<(), CompactError> {
        self.equation_count += 1;
        for (bank, words) in self.bank_words.iter_mut().enumerate() {
            // Each bank is sized for its first write, which has the largest live prefix.
            if !bank_used(rounds, bank) {
                continue;
            }
            let rows = live
                .div_ceil(1 << (2 - bank))
                .checked_add(1)
                .and_then(|rows| rows.checked_mul(3))
                .ok_or(CompactError::Overflow)?;
            *words = words.checked_add(rows).ok_or(CompactError::Overflow)?;
        }
        Ok(())
    }

    fn slice(class: &IntegerClass, slice: SliceRead) -> Result<[u64; 2], CompactError> {
        let span = InField::slice_span(class, slice).ok_or(CompactError::Shape)?;
        Ok([u64::from(span.start), u64::from(span.end - span.start)])
    }

    fn integer_form(
        &mut self,
        class: &IntegerClass,
        form: &LinearForm,
    ) -> Result<PrimeWord, CompactError> {
        let lowered = form.lower_bounded().ok_or(CompactError::IntegerBound)?;
        let constant = lowered.constant;
        for (coefficient, slice) in lowered.slices {
            let [offset, width] = Self::slice(class, slice)?;
            let word = PrimeWord::new(coefficient as u128);
            self.terms.extend([offset, width, word.lo, word.hi]);
        }
        Ok(PrimeWord::new(constant as u128))
    }

    fn residue_form(
        &mut self,
        fq: &ProofPrime<'_>,
        class: &IntegerClass,
        form: &LinearForm,
    ) -> Result<PrimeWord, CompactError> {
        let lowered = form.lower(&InField(fq));
        for (coefficient, slice) in lowered.slices {
            let [offset, width] = Self::slice(class, slice)?;
            let word = Self::montgomery(fq, coefficient);
            self.terms.extend([offset, width, word.lo, word.hi]);
        }
        Ok(Self::montgomery(fq, lowered.constant))
    }

    fn montgomery<'q>(fq: &ProofPrime<'q>, value: Residue<'q>) -> PrimeWord {
        PrimeWord::new(fq.to_canonical(fq.mul(value, fq.radix())))
    }
}

#[cfg(test)]
#[path = "records_tests.rs"]
mod tests;

#[cfg(test)]
pub(crate) fn payload_bytes(
    counts: impl IntoIterator<Item = (MOpcode, u64)>,
) -> Result<usize, CompactError> {
    Ok(PayloadLayout::from_counts(counts.into_iter())?.bytes)
}
