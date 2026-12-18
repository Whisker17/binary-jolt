use std::sync::{Arc, Weak};

use binary_jolt_arith::{Bytecode, Layout};
use binary_jolt_kernels::residency::CpuResidency;
use binary_jolt_kernels::source::layout::{PackedFields, TraceLayout};
use binary_jolt_kernels::source::trace::{TraceBuffers, TraceView};

use super::{BinaryJoltWitness, CommittedBits, TraceWords, WitnessTrace};

/// Non-owning identity of a [`NarrowTraceSource`] for matching after admission
/// without retaining the underlying trace columns.
#[derive(Clone, Debug)]
pub struct NarrowTraceKey {
    columns: Weak<TraceBuffers<u64, CpuResidency>>,
    layout: Layout,
    bytecode: Weak<Bytecode>,
    native_rows: usize,
    replay_constant_tail: Option<usize>,
}

impl NarrowTraceKey {
    /// Returns whether `witness` still owns the exact canonical narrow columns,
    /// layout, bytecode, native row height, and constant tail bound by `self`.
    pub fn matches(&self, witness: &BinaryJoltWitness) -> bool {
        let Some(other) = witness.narrow_trace_source() else {
            return false;
        };
        self.columns.ptr_eq(&other.trace.column_identity())
            && self.layout == other.layout
            && self.bytecode.ptr_eq(&Arc::downgrade(&other.bytecode))
            && self.native_rows == other.native_rows
            && self.replay_constant_tail == other.replay_constant_tail
    }
}

/// Lightweight, `BitsRow`-free handle to a canonical narrow witness's immutable
/// replay columns so background expansion prebuild can start before admission
/// mutates the unique `BitsRow` slab in place.
#[derive(Clone, Debug)]
pub struct NarrowTraceSource {
    layout: Layout,
    bytecode: Arc<Bytecode>,
    trace: Arc<TraceView<u64>>,
    native_rows: usize,
    replay_constant_tail: Option<usize>,
}

impl NarrowTraceSource {
    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    pub fn bytecode(&self) -> &Bytecode {
        &self.bytecode
    }

    pub fn cycle_count(&self) -> usize {
        self.trace.cycles()
    }

    pub fn native_rows(&self) -> usize {
        self.native_rows
    }

    pub fn constant_tail(&self) -> Option<usize> {
        self.replay_constant_tail
    }

    pub fn key(&self) -> NarrowTraceKey {
        NarrowTraceKey {
            columns: self.trace.column_identity(),
            layout: self.layout.clone(),
            bytecode: Arc::downgrade(&self.bytecode),
            native_rows: self.native_rows,
            replay_constant_tail: self.replay_constant_tail,
        }
    }

    #[inline]
    pub fn bytecode_index(&self, cycle: usize) -> Option<u64> {
        let slice = self.trace.as_slice();
        let digits = *slice.digits().get(cycle)?;
        let packed = slice.fields();
        Some(packed.read(packed.fields().bytecode_index(), digits))
    }

    pub fn replay_inputs(&self) -> (&[u64], PackedFields<'_, u64>, &[u64]) {
        let slice = self.trace.as_slice();
        (
            slice.digits(),
            slice.fields(),
            slice.word_column(TraceLayout::inc_word()),
        )
    }

    pub fn trace_base_columns(
        &self,
        first: usize,
        len: usize,
    ) -> Result<[&[u64]; TraceLayout::TRACE_WORDS], usize> {
        let slice = self.trace.as_slice();
        let columns: [&[u64]; TraceLayout::TRACE_WORDS] =
            std::array::from_fn(|word| slice.word_column(word));
        let digits = slice.digits();
        let present = columns
            .iter()
            .fold(self.trace.cycles().min(digits.len()), |end, column| {
                end.min(column.len())
            });
        let end = first.saturating_add(len);
        let range = first..end.min(present);
        if range.end < end {
            return Err(range.end.max(first));
        }
        Ok(columns.map(|column| column.get(range.clone()).unwrap_or_default()))
    }

    pub fn trace_words_into(&self, first: usize, out: &mut [TraceWords]) -> Result<(), usize> {
        if !self.layout.configuration().zicclsm() {
            let [rs1, rs2, rd, ram, pc, inc] = self.trace_base_columns(first, out.len())?;
            for (at, words) in out.iter_mut().enumerate() {
                *words = [rs1[at], rs2[at], rd[at], ram[at], pc[at], inc[at], 0, 0];
            }
            return Ok(());
        }
        let slice = self.trace.as_slice();
        let digits = slice.digits();
        let columns: [&[u64]; TraceLayout::TRACE_WORDS] =
            std::array::from_fn(|word| slice.word_column(word));
        let present = columns
            .iter()
            .fold(self.trace.cycles().min(digits.len()), |end, column| {
                end.min(column.len())
            });
        let end = first.saturating_add(out.len());
        let readable = first..end.min(present);
        let packed = slice.fields();
        let index = packed.fields().bytecode_index();
        let rows = self.bytecode.rows();
        let fall_through = |cycle: usize| {
            let row = usize::try_from(packed.read(index, *digits.get(cycle)?)).ok()?;
            rows.get(row).map(|row| row.fall_through_pc)
        };
        let address = |cycle: usize| digits.get(cycle).map(|&d| packed.ram_address(d));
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

impl BinaryJoltWitness {
    /// Returns a `BitsRow`-free handle to a canonical narrow witness's immutable
    /// replay columns without taking any strong or weak reference to `bits()`.
    pub fn narrow_trace_source(&self) -> Option<NarrowTraceSource> {
        let WitnessTrace::Narrow(packed) = &self.trace else {
            return None;
        };
        let cycles = packed.trace.cycles();
        let native_rows = cycles.checked_shl(self.layout.log_sheets() as u32)?;
        match &self.bits {
            CommittedBits::Canonical(rows) if rows.len() == native_rows => {}
            CommittedBits::FamilyFromCanonical(rows) if rows.len() >= native_rows => {}
            CommittedBits::Canonical(_)
            | CommittedBits::FamilyFromCanonical(_)
            | CommittedBits::Supplied(_) => return None,
        }
        Some(NarrowTraceSource {
            layout: self.layout.clone(),
            bytecode: Arc::clone(self.bytecode.bytecode()),
            trace: Arc::clone(&packed.trace),
            native_rows,
            replay_constant_tail: packed.replay_constant_tail,
        })
    }
}
