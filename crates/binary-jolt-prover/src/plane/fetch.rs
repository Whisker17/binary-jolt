//! The bytecode rows that cycles fetch, read from the packed trace digits.

use super::{BinaryJoltWitness, DigitWord, WitnessTrace};
use binary_jolt_arith::BytecodeRow;
use binary_jolt_kernels::source::trace::TraceView;
#[cfg(test)]
use std::sync::atomic::Ordering;

impl WitnessTrace {
    fn fetched_indices(&self, start: usize, count: usize, each: impl FnMut(u64)) -> Option<()> {
        fn read<D: DigitWord>(
            trace: &TraceView<D>,
            start: usize,
            count: usize,
            mut each: impl FnMut(u64),
        ) -> Option<()> {
            let trace = trace.as_slice();
            let packed = trace.fields();
            let field = packed.fields().bytecode_index();
            let digits = trace.digits().get(start..start.checked_add(count)?)?;
            for &digits in digits {
                each(packed.read(field, digits));
            }
            Some(())
        }
        match self {
            Self::Narrow(witness) => read(&witness.trace, start, count, each),
            Self::Wide(witness) => read(&witness.trace, start, count, each),
        }
    }
}

impl BinaryJoltWitness {
    /// Visits the bytecode row each of `count` cycles from `start` fetches, read from the
    /// packed digits. Replay packs each cycle's index as decoded from its committed bits,
    /// after its fetch check (`plane/replay.rs`). A row without a variant is `None`;
    /// `None` past the trace, before any visit.
    pub(crate) fn fetched_rows<'a>(
        &'a self,
        start: usize,
        count: usize,
        mut each: impl FnMut(Option<&'a BytecodeRow>),
    ) -> Option<()> {
        #[cfg(test)]
        let _ = self
            .id
            .fetch_counts()
            .rows
            .fetch_add(count, Ordering::Relaxed);
        let rows = self.bytecode.bytecode().rows();
        self.trace.fetched_indices(start, count, |index| {
            each(
                usize::try_from(index)
                    .ok()
                    .and_then(|index| rows.get(index))
                    .filter(|row| row.variant.is_some()),
            );
        })
    }
}
