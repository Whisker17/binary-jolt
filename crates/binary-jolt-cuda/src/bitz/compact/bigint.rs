use binary_jolt_verifier::bitz::piop::IntegerLayout;
use binary_jolt_verifier::bitz::piop::{
    equation_form, BigintCounts, InField, Side, BIGINT_CLASSES,
};
use binary_jolt_verifier::bitz::plan::IntegerClass;

use super::{Coefficients, CompactError, PayloadLayout, Prepared, CLASS_WORDS, TERM_WORDS};

pub(crate) struct BigintPayloadLayout {
    spans: [Option<BigintSpan>; BIGINT_CLASSES],
    bytes: usize,
    #[cfg(test)]
    live: usize,
}

struct BigintSpan {
    words: usize,
    logical: usize,
    pointers: usize,
    live: usize,
    #[cfg(test)]
    start: usize,
}

impl BigintPayloadLayout {
    pub(super) fn for_layout(layout: &IntegerLayout) -> Result<Self, CompactError> {
        Self::new(&bigint_counts(layout)?)
    }

    pub(crate) fn new(counts: &BigintCounts) -> Result<Self, CompactError> {
        let mut end = 0;
        let mut start = 0;
        let mut spans = std::array::from_fn(|_| None);
        for (ordinal, (&count, dst)) in counts.iter().zip(&mut spans).enumerate() {
            if count == 0 {
                continue;
            }
            let class = IntegerClass::bigint_arithmetic(ordinal).ok_or(CompactError::Shape)?;
            let live = usize::try_from(count).map_err(|_| CompactError::Overflow)?;
            let words = class.logical_bits().div_ceil(u64::BITS) as usize;
            let logical = PayloadLayout::append(&mut end, live, words * 8, 8)?.start;
            let pointers = PayloadLayout::append(&mut end, live, 4, 4)?.start;
            *dst = Some(BigintSpan {
                words,
                logical,
                pointers,
                live,
                #[cfg(test)]
                start,
            });
            start += live;
        }
        let bytes = PayloadLayout::append(&mut end, 0, 0, 8)?.end;
        // Replay ranks and cycles are u32, including in the native prefix scan.
        if start > u32::MAX as usize {
            return Err(CompactError::Overflow);
        }
        Ok(Self {
            spans,
            bytes,
            #[cfg(test)]
            live: start,
        })
    }

    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }

    /// `(logical_offset, pointer_offset, word_width, live_count)` for an occupied class.
    pub(crate) fn span_info(&self, ordinal: usize) -> Option<(usize, usize, usize, usize)> {
        let span = self.span(ordinal)?;
        Some((span.logical, span.pointers, span.words, span.live))
    }

    fn span(&self, ordinal: usize) -> Option<&BigintSpan> {
        self.spans.get(ordinal)?.as_ref()
    }

    #[cfg(all(test, feature = "test-utils"))]
    pub(crate) fn append_class(
        &self,
        ordinal: usize,
        columns: &[Vec<u64>],
        pointers: &[u32],
        slab: &mut Vec<u8>,
    ) -> Result<(usize, usize), CompactError> {
        let span = self.span(ordinal).ok_or(CompactError::Shape)?;
        if slab.len() != span.logical
            || columns.len() != span.words
            || columns.iter().any(|column| column.len() != span.live)
            || pointers.len() != span.live
        {
            return Err(CompactError::Shape);
        }
        slab.extend(columns.iter().flatten().flat_map(|word| word.to_le_bytes()));
        slab.extend(pointers.iter().flat_map(|word| word.to_le_bytes()));
        slab.resize(slab.len().next_multiple_of(8), 0);
        Ok((span.logical, span.pointers))
    }
}
fn bigint_counts(layout: &IntegerLayout) -> Result<BigintCounts, CompactError> {
    if !layout.is_bigint() {
        return Err(CompactError::Shape);
    }
    let mut counts = BigintCounts::default();
    for (class, block) in layout.bigint_blocks() {
        let count = counts.get_mut(class.ordinal()).ok_or(CompactError::Shape)?;
        if *count != 0 || block.records == 0 {
            return Err(CompactError::Shape);
        }
        *count = block.records;
    }
    Ok(counts)
}

impl<P> Prepared<P> {
    pub(super) fn append_bigint(
        &mut self,
        coefficients: &mut Coefficients<'_, '_>,
        index: usize,
        wide: Option<&BigintPayloadLayout>,
        rounds: usize,
    ) -> Result<(), CompactError> {
        let block = self.layout.block(index).ok_or(CompactError::Shape)?;
        let class = block.bigint().ok_or(CompactError::Shape)?;
        let span = wide
            .and_then(|wide| wide.span(class.ordinal()))
            .ok_or(CompactError::Shape)?;
        let first_rank = self.layout.classes[index].first;
        let live = usize::try_from(block.records).map_err(|_| CompactError::Overflow)?;
        let stride = span.live as u64;
        if first_rank
            .checked_add(block.records)
            .is_none_or(|end| end > stride)
        {
            return Err(CompactError::Shape);
        }
        // Low 32 bits hold the M byte stride (zero for bigint). Wide columns
        // also include the live rows in the other spans of this class.
        let other_rows = stride - block.records;
        let dummy_offset = self.classes.len() * 8;
        let dummy = class.dummy();
        self.classes.extend_from_slice(dummy.logical_words());
        let first = self.equation_count;
        for equation in class.equations() {
            self.start_equation(self.initial_words);
            for side in Side::ALL {
                let form = equation_form(equation, side).ok_or(CompactError::Shape)?;
                let start = self.terms.len() / TERM_WORDS;
                let fq = match coefficients {
                    Coefficients::Host(fq) => *fq,
                    Coefficients::Device(recipes) => {
                        let constant = self.recipe_form(recipes, form, true, |slice| {
                            let bits = InField::bigint_slice_span(class, slice)
                                .ok_or(CompactError::Shape)?;
                            Ok([u64::from(bits.start), u64::from(bits.end - bits.start)])
                        })?;
                        self.end_form(constant, start);
                        continue;
                    }
                };
                let lowered = form.lower_wide(&InField(fq));
                for (coefficient, slice) in lowered.slices {
                    let bits =
                        InField::bigint_slice_span(class, slice).ok_or(CompactError::Shape)?;
                    let word = Self::montgomery(fq, fq.mul(coefficient, fq.radix()));
                    self.terms.extend([
                        u64::from(bits.start),
                        u64::from(bits.end - bits.start),
                        word.lo,
                        word.hi,
                    ]);
                }
                let constant = if start == self.terms.len() / TERM_WORDS {
                    lowered.constant
                } else {
                    fq.mul(lowered.constant, fq.radix())
                };
                self.end_form(Self::montgomery(fq, constant), start);
            }
            self.finish_equation(live, rounds)?;
            self.initial_words = live
                .checked_add(1)
                .and_then(|rows| rows.checked_mul(3))
                .and_then(|words| words.checked_add(self.initial_words))
                .ok_or(CompactError::Overflow)?;
        }
        let capacity = 1u64
            .checked_shl(block.log_capacity as u32)
            .ok_or(CompactError::Overflow)?;
        self.classes[index * CLASS_WORDS..(index + 1) * CLASS_WORDS].copy_from_slice(&[
            span.logical as u64 + first_rank * size_of::<u64>() as u64,
            span.pointers as u64 + first_rank * size_of::<u32>() as u64,
            block.records,
            capacity,
            u64::from(class.logical_bits()),
            other_rows << 32,
            dummy_offset as u64,
            first as u64,
            class.equations().len() as u64,
            block.offset,
        ]);
        Ok(())
    }
}

#[cfg(all(test, feature = "test-utils"))]
#[path = "bigint_fixture.rs"]
mod fixture;
#[cfg(all(test, feature = "test-utils"))]
pub use fixture::PackedBigintClassInput;
