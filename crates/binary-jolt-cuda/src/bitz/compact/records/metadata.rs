use binary_jolt_arith::integer::Lowering;
use binary_jolt_integer::ProofPrime;
use binary_jolt_verifier::bitz::piop::IntegerLayout;
use jolt_field::F128;

use super::{
    bank_used, BigintPayloadLayout, CompactError, CompactLayout, FoldedRecords, PayloadLayout,
    Prepared, CLASS_WORDS, EQUATION_WORDS, TERM_WORDS,
};
use crate::device::{DeviceTable, ProofContext};

#[cfg(all(test, feature = "test-utils"))]
mod tests;

// Keep the catalogue's slice merging and term ordering. A doubling adds a shift
// to each digit. Addition of distinct coefficients concatenates their digits.
pub(super) struct Symbolic;

impl Lowering for Symbolic {
    type Value = Vec<(i64, u32)>;

    fn lift(&self, value: u64) -> Self::Value {
        if value == 0 {
            Vec::new()
        } else {
            vec![(value as i64, 0)]
        }
    }

    fn add(&self, mut left: Self::Value, right: Self::Value) -> Self::Value {
        if left == right {
            for (_, shift) in &mut left {
                *shift += 1;
            }
        } else {
            left.extend(right);
        }
        left
    }

    fn neg(&self, mut value: Self::Value) -> Self::Value {
        for (scale, _) in &mut value {
            *scale = scale.wrapping_neg();
        }
        value
    }
}

#[derive(Default)]
pub(super) struct Recipes {
    jobs: Vec<u64>,
    digits: Vec<u64>,
}

impl Recipes {
    // The device writes two u64s per job. Bound every read and prove that
    // consecutive writers within each descriptor table cannot overlap.
    fn check_targets(&self, equations: usize, terms: usize) -> Result<(), CompactError> {
        let mut next = [0; 2];
        let limits = [terms as u64, equations as u64];
        let (jobs, tail) = self.jobs.as_chunks::<4>();
        if jobs.is_empty() || !tail.is_empty() {
            return Err(CompactError::Shape);
        }
        for &[index, flags, start, count] in jobs {
            let table = (flags & 1) as usize;
            let end = index.checked_add(2).ok_or(CompactError::Overflow)?;
            let digits = count
                .checked_mul(2)
                .and_then(|n| start.checked_add(n))
                .ok_or(CompactError::Overflow)?;
            if index < next[table] || end > limits[table] || digits > self.digits.len() as u64 {
                return Err(CompactError::Shape);
            }
            next[table] = end;
        }
        Ok(())
    }

    // Each job writes a disjoint two-word field. Constants in the odd-stride
    // equation table need word stores rather than an aligned field store.
    pub(super) fn append(
        &mut self,
        index: usize,
        constant: bool,
        squared: bool,
        digits: &[(i64, u32)],
    ) {
        if digits.is_empty() {
            return;
        }
        self.jobs.extend([
            index as u64,
            u64::from(constant) + 2 * u64::from(squared),
            self.digits.len() as u64,
            digits.len() as u64,
        ]);
        for &(scale, shift) in digits {
            self.digits.extend([scale as u64, u64::from(shift)]);
        }
    }
}

pub(super) enum Coefficients<'a, 'q> {
    Host(&'a ProofPrime<'q>),
    Device(&'a mut Recipes),
}

/// The descriptor recipe also sizes the two banks and the wide first-round triples.
pub(crate) struct RecordMetadata {
    layout: IntegerLayout,
    compact: CompactLayout,
    equation_count: usize,
    bank_words: [usize; 2],
    initial_words: usize,
    classes: Vec<u64>,
    equations: Vec<u64>,
    terms: Vec<u64>,
    rectangles: Vec<u64>,
    recipes: Vec<u64>,
    jobs: usize,
    modulus: u128,
    rows: PayloadLayout,
    wide: Option<BigintPayloadLayout>,
}

impl RecordMetadata {
    pub(crate) fn new(fq: &ProofPrime<'_>, layout: &IntegerLayout) -> Result<Self, CompactError> {
        let rows = PayloadLayout::from_counts(layout.m_blocks().map(|(op, b)| (op, b.records)))?;
        let wide = layout
            .is_bigint()
            .then(|| BigintPayloadLayout::for_layout(layout))
            .transpose()?;
        let mut recipes = Recipes::default();
        let prepared = Prepared::prepare(
            Coefficients::Device(&mut recipes),
            layout,
            &rows,
            (),
            wide.as_ref(),
        )?;
        recipes.check_targets(prepared.equations.len(), prepared.terms.len())?;
        let jobs = recipes.jobs.len() / 4;
        recipes.jobs.extend(recipes.digits);
        let metadata = Self {
            layout: layout.clone(),
            recipes: recipes.jobs,
            jobs,
            compact: prepared.layout,
            equation_count: prepared.equation_count,
            bank_words: prepared.bank_words,
            initial_words: prepared.initial_words,
            classes: prepared.classes,
            equations: prepared.equations,
            terms: prepared.terms,
            rectangles: prepared.rectangles,
            modulus: fq.modulus().value(),
            rows,
            wide,
        };
        metadata.check_ranges()?;
        Ok(metadata)
    }

    // The kernels use raw word offsets. Check the final encoded ranges once,
    // including the extra row read for every class dummy.
    fn check_ranges(&self) -> Result<(), CompactError> {
        fn fits(offset: u64, length: u64, limit: usize) -> Result<(), CompactError> {
            let end = offset.checked_add(length).ok_or(CompactError::Overflow)?;
            if end > limit as u64 {
                return Err(CompactError::Shape);
            }
            Ok(())
        }

        let (equations, tail) = self.equations.as_chunks::<EQUATION_WORDS>();
        if !tail.is_empty() || equations.len() != self.equation_count {
            return Err(CompactError::Shape);
        }
        let (terms, tail) = self.terms.as_chunks::<TERM_WORDS>();
        if !tail.is_empty() {
            return Err(CompactError::Shape);
        }
        let mut classes = self.classes.as_chunks::<CLASS_WORDS>().0.iter();
        for block in self.compact.blocks() {
            let &[base, pointers, live, _, bits, stride, dummy, first, count, _] =
                classes.next().ok_or(CompactError::Shape)?;
            if live != block.records
                || bits != u64::from(block.kind.logical_bits())
                || (stride as u32 == 0) != block.kind.is_bigint()
                || count != block.kind.equations().len() as u64
            {
                return Err(CompactError::Shape);
            }
            let (bytes, row_bytes, extent) = if block.kind.is_bigint() {
                let wide = self.wide.as_ref().ok_or(CompactError::Shape)?;
                let columns = bits.div_ceil(64);
                let pitch = live
                    .checked_add(stride >> 32)
                    .ok_or(CompactError::Overflow)?;
                let extent = columns
                    .checked_sub(1)
                    .and_then(|n| n.checked_mul(pitch))
                    .and_then(|n| n.checked_add(live))
                    .and_then(|n| n.checked_mul(8))
                    .ok_or(CompactError::Overflow)?;
                (wide.bytes(), columns * 8, extent)
            } else {
                if stride != bits.div_ceil(8) {
                    return Err(CompactError::Shape);
                }
                (
                    self.rows.bytes,
                    stride,
                    stride.checked_mul(live).ok_or(CompactError::Overflow)?,
                )
            };
            fits(base, extent, bytes)?;
            fits(
                pointers,
                live.checked_mul(4).ok_or(CompactError::Overflow)?,
                bytes,
            )?;
            fits(dummy, row_bytes, size_of_val(self.classes.as_slice()))?;
            fits(first, count, equations.len())?;
            for equation in &equations[first as usize..(first + count) as usize] {
                if block.kind.is_bigint() {
                    fits(equation[0], 3 * (live + 1), self.initial_words)?;
                }
                for (bank, &words) in self.bank_words.iter().enumerate() {
                    if bank_used(self.layout.log_slots(), bank) {
                        let rows = live.div_ceil(1 << (2 - bank)) + 1;
                        fits(equation[bank + 1], 3 * rows, words)?;
                    }
                }
                for &[_, _, start, len] in equation[3..].as_chunks::<4>().0 {
                    fits(start, len, terms.len())?;
                    for &[bit, width, _, _] in &terms[start as usize..(start + len) as usize] {
                        if !(1..=64).contains(&width) {
                            return Err(CompactError::Shape);
                        }
                        fits(bit, width, bits as usize)?;
                    }
                }
            }
        }
        Ok(())
    }

    pub(crate) fn layout(&self) -> &IntegerLayout {
        &self.layout
    }

    pub(crate) fn compact(&self) -> &CompactLayout {
        &self.compact
    }

    pub(crate) fn equation_count(&self) -> usize {
        self.equation_count
    }

    pub(crate) fn bank_words(&self) -> [usize; 2] {
        self.bank_words
    }

    pub(crate) fn initial_words(&self) -> usize {
        self.initial_words
    }

    pub(crate) fn descriptors(&self) -> [&[u64]; 4] {
        [
            &self.classes,
            &self.equations,
            &self.terms,
            &self.rectangles,
        ]
    }

    pub(crate) fn recipe(&self) -> (&[u64], usize) {
        (&self.recipes, self.jobs)
    }

    #[cfg(all(test, feature = "test-utils"))]
    pub(super) fn modulus(&self) -> u128 {
        self.modulus
    }

    pub(super) fn payload_lengths(&self) -> (usize, Option<usize>) {
        let wide = self.wide.as_ref().map(BigintPayloadLayout::bytes);
        if self.rows.bytes == 0 {
            (wide.unwrap_or_default(), None)
        } else {
            (self.rows.bytes, wide)
        }
    }
}

/// X is primary when M is absent. Only a mixed proof has a secondary slab.
#[derive(Clone, Copy)]
pub(crate) struct RecordTables<'a> {
    payload: &'a DeviceTable<F128>,
    wide_payload: Option<&'a DeviceTable<F128>>,
    classes: &'a DeviceTable<F128>,
    equations: &'a DeviceTable<F128>,
    terms: &'a DeviceTable<F128>,
    rectangles: &'a DeviceTable<F128>,
    metadata: Option<&'a RecordMetadata>,
}

impl<'a> From<&'a FoldedRecords> for RecordTables<'a> {
    fn from(records: &'a FoldedRecords) -> Self {
        Self::borrow(
            None,
            &records.payload,
            None,
            [
                &records.classes,
                &records.equations,
                &records.terms,
                &records.rectangles,
            ],
        )
    }
}

impl<'a> RecordTables<'a> {
    pub(super) fn borrow(
        metadata: Option<&'a RecordMetadata>,
        payload: &'a DeviceTable<F128>,
        wide_payload: Option<&'a DeviceTable<F128>>,
        [classes, equations, terms, rectangles]: [&'a DeviceTable<F128>; 4],
    ) -> Self {
        Self {
            payload,
            wide_payload,
            classes,
            equations,
            terms,
            rectangles,
            metadata,
        }
    }

    pub(crate) fn primary(&self) -> [&'a DeviceTable<F128>; 5] {
        [
            self.payload,
            self.classes,
            self.equations,
            self.terms,
            self.rectangles,
        ]
    }

    pub(crate) fn secondary(&self) -> Option<&'a DeviceTable<F128>> {
        self.wide_payload
    }

    pub(crate) fn validate(
        &self,
        metadata: &RecordMetadata,
        fq: &ProofPrime<'_>,
        ctx: &ProofContext,
    ) -> Result<(), CompactError> {
        let tables = self.primary();
        for (i, table) in tables.iter().enumerate() {
            if tables[..i]
                .iter()
                .chain(self.wide_payload.iter())
                .any(|other| table.device() == other.device())
            {
                return Err(CompactError::Shape);
            }
        }
        let actual = self.metadata.ok_or(CompactError::Binding)?;
        if actual.layout != metadata.layout
            || actual.modulus != metadata.modulus
            || actual.modulus != fq.modulus().value()
        {
            return Err(CompactError::Binding);
        }
        let check = |table: &DeviceTable<F128>, bytes: usize| {
            if !ctx.same_context(&table.ctx) {
                return Err(CompactError::Identity);
            }
            if table.len() < bytes.div_ceil(size_of::<F128>()) {
                return Err(CompactError::Shape);
            }
            Ok(())
        };
        let (primary, secondary) = metadata.payload_lengths();
        check(self.payload, primary)?;
        match (self.wide_payload, secondary) {
            (Some(table), Some(bytes)) => check(table, bytes)?,
            (None, None) => {}
            _ => return Err(CompactError::Shape),
        }
        for (table, words) in [self.classes, self.equations, self.terms, self.rectangles]
            .into_iter()
            .zip(metadata.descriptors())
        {
            check(table, size_of_val(words))?;
        }
        Ok(())
    }
}
