use binary_jolt_arith::BitsRow;
use binary_jolt_kernels::source::layout::{PackedFields, TraceLayout};

use super::{CycleReader, DigitWord};

/// The trace words of one cycle in `TraceLayout` numbering, delayed words included.
pub type TraceWords = [u64; TraceLayout::TRACE_WORDS + TraceLayout::DELAYED_WORDS];

impl<D: DigitWord> CycleReader<'_, D> {
    /// The packed digits and increment column that agree with the native committed rows.
    /// Supplied rows may require a separate parity decode of those indicators.
    pub fn canonical_trace_inputs(
        &self,
        rows: &[BitsRow],
    ) -> Option<(&[D], PackedFields<'_, D>, &[u64])> {
        let canonical = self.common.canonical_rows && std::ptr::eq(self.common.bits().ok()?, rows);
        canonical.then(|| {
            (
                self.trace.digits(),
                self.trace.fields(),
                self.trace.word_column(TraceLayout::inc_word()),
            )
        })
    }

    /// Borrows the six base trace columns for a range whose cycles have valid
    /// bytecode fetches. Returns the first cycle that `parts` would reject on
    /// account of a missing base word, digit or fetch.
    pub fn trace_base_columns(
        &self,
        first: usize,
        len: usize,
    ) -> Result<[&[u64]; TraceLayout::TRACE_WORDS], usize> {
        let columns: [&[u64]; TraceLayout::TRACE_WORDS] =
            std::array::from_fn(|word| self.trace.word_column(word));
        let digits = self.trace.digits();
        let present = columns
            .iter()
            .fold(self.common.cycle_count.min(digits.len()), |end, column| {
                end.min(column.len())
            });
        let end = first.saturating_add(len);
        let range = first..end.min(present);
        if !self.common.canonical_rows {
            let packed = self.trace.fields();
            let index = packed.fields().bytecode_index();
            let rows = self.common.bytecode.rows();
            for (cycle, &digit) in (first..).zip(digits.get(range.clone()).unwrap_or_default()) {
                let row = usize::try_from(packed.read(index, digit))
                    .ok()
                    .and_then(|row| rows.get(row));
                if row.is_none_or(|row| row.variant.is_none()) {
                    return Err(cycle);
                }
            }
        }
        if range.end < end {
            return Err(range.end.max(first));
        }
        Ok(columns.map(|column| column.get(range.clone()).unwrap_or_default()))
    }

    /// Writes the trace words of cycles `first..first + out.len()` as
    /// [`Self::parts`] decodes them: the replayed words and `Inc`, then the
    /// Zicclsm delayed RAM address and fall-through PC, which are zero in
    /// other configurations. Fails with the first cycle in the range that
    /// `parts` rejects.
    pub fn trace_words_into(&self, first: usize, out: &mut [TraceWords]) -> Result<(), usize> {
        if !self.common.layout.configuration().zicclsm() {
            let [rs1, rs2, rd, ram, pc, inc] = self.trace_base_columns(first, out.len())?;
            for (at, words) in out.iter_mut().enumerate() {
                *words = [rs1[at], rs2[at], rd[at], ram[at], pc[at], inc[at], 0, 0];
            }
            return Ok(());
        }
        let common = self.common;
        let digits = self.trace.digits();
        let columns: [&[u64]; TraceLayout::TRACE_WORDS] =
            std::array::from_fn(|word| self.trace.word_column(word));
        let present = columns
            .iter()
            .fold(common.cycle_count.min(digits.len()), |end, column| {
                end.min(column.len())
            });
        let end = first.saturating_add(out.len());
        let readable = first..end.min(present);
        let packed = self.trace.fields();
        let index = packed.fields().bytecode_index();
        let rows = common.bytecode.rows();
        let fall_through = |cycle: usize| {
            let row = usize::try_from(packed.read(index, *digits.get(cycle)?)).ok()?;
            rows.get(row).map(|row| row.fall_through_pc)
        };
        let address = |cycle: usize| digits.get(cycle).map(|&d| packed.ram_address(d));
        // The delayed words of `first`, then carried forward one cycle at a time.
        let back = |by: usize| first.checked_sub(by);
        let mut previous_address = back(1).and_then(address).unwrap_or(0);
        let mut previous_ft1 = back(1).map(fall_through);
        let mut previous_ft2 = back(2).map(fall_through);
        let [rs1, rs2, rd, ram, pc, inc] = columns;
        for (cycle, words) in readable.clone().zip(out.iter_mut()) {
            let digit = *digits.get(cycle).ok_or(cycle)?;
            let fetched = usize::try_from(packed.read(index, digit))
                .ok()
                .and_then(|row| rows.get(row))
                .filter(|row| row.variant.is_some());
            let (Some(fetched), Some(ft2)) = (fetched, previous_ft2.unwrap_or(Some(0))) else {
                // Base words cover the entire readable range even on a failed fetch.
                for (at, row) in (cycle..readable.end).zip(out.iter_mut().skip(cycle - first)) {
                    for (slot, column) in row.iter_mut().zip(columns) {
                        *slot = column[at];
                    }
                }
                return Err(cycle);
            };
            *words = [
                rs1[cycle],
                rs2[cycle],
                rd[cycle],
                ram[cycle],
                pc[cycle],
                inc[cycle],
                previous_address,
                ft2,
            ];
            previous_address = packed.ram_address(digit);
            previous_ft2 = previous_ft1;
            previous_ft1 = Some(Some(fetched.fall_through_pc));
        }
        if readable.end < end {
            return Err(readable.end.max(first));
        }
        Ok(())
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "fixture failures fail the test")]
mod tests {
    use std::sync::Arc;

    use binary_jolt_arith::{Bytecode, Configuration};
    use binary_jolt_verifier::program::ProgramMode;
    use binary_jolt_verifier::whir::WhirBits;

    use crate::plane::WitnessTraceRef;
    use crate::test_programs::{program_words_fixture_with_facts, Program};

    // keep: (c) the bulk words equal the decoded cycle parts from any start, the delayed words included, and stop at the trace's end
    #[test]
    fn bulk_words_equal_the_decoded_parts() {
        for configuration in [Configuration::RV64I, Configuration::from_mask(63).unwrap()] {
            let program = Program::ByteCopy;
            let (_, _, witness, _) = program_words_fixture_with_facts::<WhirBits>(
                program,
                9,
                program.words(),
                3,
                ProgramMode::Committed,
                configuration,
            );
            let WitnessTraceRef::Narrow(trace) = witness.trace() else {
                unreachable!("every fixture layout fits 64-bit digits");
            };
            let reader = trace.reader();
            let expected = |cycle| {
                let parts = reader.parts(cycle).unwrap();
                let base = parts.base;
                [
                    base.rs1_value,
                    base.rs2_value,
                    base.rd_pre_value,
                    base.ram_read_value,
                    base.next_pc,
                    parts.sources.inc,
                    base.prev_address,
                    base.prev_ft2,
                ]
            };
            for (first, end) in [(0, 512), (1, 6), (2, 3), (17, 40), (511, 512)] {
                let mut words = vec![[u64::MAX; 8]; end - first];
                reader.trace_words_into(first, &mut words).unwrap();
                let parts: Vec<_> = (first..end).map(expected).collect();
                assert_eq!(words, parts, "{configuration:?} from {first}");
            }
            let mut words = [[0; 8]; 4];
            assert_eq!(reader.trace_words_into(510, &mut words), Err(512));
            assert_eq!(reader.trace_words_into(600, &mut words), Err(600));

            if configuration.zicclsm() {
                let holes = Arc::new(Bytecode::with_rows_for_test(Vec::new(), witness.layout()));
                let mut invalid = trace.reader();
                invalid.common.bytecode = &holes;
                invalid.common.cycle_count = 3;
                let mut actual = [[u64::MAX; 8]; 3];
                assert_eq!(invalid.trace_words_into(1, &mut actual), Err(1));
                let mut wanted = [[u64::MAX; 8]; 3];
                for (cycle, row) in (1..3).zip(&mut wanted) {
                    row[..6].copy_from_slice(&expected(cycle)[..6]);
                }
                assert_eq!(actual, wanted);
            }
        }
    }

    // keep: (c) only the original canonical rows can use the packed replay inputs.
    #[test]
    fn packed_inputs_require_canonical_committed_rows() {
        let program = Program::ByteCopy;
        let (_, _, mut witness, _) = program_words_fixture_with_facts::<WhirBits>(
            program,
            9,
            program.words(),
            3,
            ProgramMode::Committed,
            Configuration::from_mask(63).unwrap(),
        );
        let WitnessTraceRef::Narrow(trace) = witness.trace() else {
            unreachable!("the fixture layout fits 64-bit digits");
        };
        let reader = trace.reader();
        let rows = witness.bits();
        let (digits, packed, incs) = reader.canonical_trace_inputs(rows).unwrap();
        let fields = packed.fields();
        let layout = witness.layout();
        for ((&digit, &inc), row) in digits.iter().zip(incs).zip(rows.iter()) {
            assert_eq!(
                packed.read(fields.bytecode_index(), digit),
                layout.bytecode_index(row)
            );
            assert_eq!(
                packed.read(fields.ram_index(), digit),
                layout.ram_index(row)
            );
            assert_eq!(
                packed.read(fields.position(), digit),
                u64::from(layout.pos(row))
            );
            assert_eq!(inc, layout.inc(row));
        }
        let mut unrelated = rows.to_vec();
        unrelated[0][0] ^= 1;
        assert!(reader.canonical_trace_inputs(&unrelated).is_none());

        Arc::make_mut(&mut witness.bits)[0][0] ^= 1;
        let WitnessTraceRef::Narrow(trace) = witness.trace() else {
            unreachable!("the fixture layout fits 64-bit digits");
        };
        assert!(trace
            .reader()
            .canonical_trace_inputs(witness.bits())
            .is_none());
    }
}
