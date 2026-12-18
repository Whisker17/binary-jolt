use binary_jolt_arith::integer::placement::RecordPlacement;
use binary_jolt_transcript::schedule::Failure;
use jolt_field::F128;

use super::{Shape, BITZ_FRONT, REDUCE_CYCLES};
use crate::backend::{ImageLayout, MemoryLayouts};
use crate::device::plan::{PlanError, TableId};
use crate::device::schedule::ScheduleError;

impl Shape {
    pub(crate) fn has_static_rows(&self) -> bool {
        self.whir
            .as_ref()
            .is_some_and(|trace| trace.statics.is_some())
    }

    /// Declares batch `memory.image` for an image of `2^log_image_words`
    /// words: its tables at MEMORY_VALUE and its round schedule's commands.
    /// A committed program with that image proves the batch on the device;
    /// any other program keeps the CPU batch. Declares once, as
    /// [`Self::outer`] does, returning [`ScheduleError::Declared`] on a
    /// second call.
    pub fn memory_image(&mut self, log_image_words: usize) -> Result<(), ScheduleError> {
        self.declare_memory(
            "memory.image",
            |layouts| &mut layouts.image,
            |shape| ImageLayout::declare(shape, log_image_words),
        )
    }

    /// Declares one memory batch's layout into `slot` once. A failed
    /// declaration withdraws every table it declared.
    pub(crate) fn declare_memory<L>(
        &mut self,
        batch: &'static str,
        slot: fn(&mut MemoryLayouts) -> &mut Option<L>,
        declare: impl FnOnce(&mut Self) -> Result<L, ScheduleError>,
    ) -> Result<(), ScheduleError> {
        if slot(&mut self.memory).is_some() {
            return Err(ScheduleError::Declared(batch));
        }
        let layout = self.declaring(declare)?;
        *slot(&mut self.memory) = Some(layout);
        Ok(())
    }

    pub(crate) fn memory_layouts(&self) -> &MemoryLayouts {
        &self.memory
    }

    pub(crate) fn memory_trace(&self) -> Option<TableId<F128>> {
        self.memory_trace
    }

    pub(crate) fn declare_memory_trace(&mut self) -> Result<TableId<F128>, PlanError> {
        if let Some(id) = self.memory_trace {
            return Ok(id);
        }
        let cycles = 1_usize.checked_shl(self.log_t).ok_or(PlanError::Overflow)?;
        // Expansion holds the RAM trace through the front. A strict stream
        // declares this shared table before it declares any cut's BitZ layout.
        let id = self.table(cycles / 2, BITZ_FRONT..=REDUCE_CYCLES)?;
        self.memory_trace = Some(id);
        Ok(id)
    }

    /// The bytes of the declared `memory.image` tables, all live at
    /// MEMORY_VALUE, or `None` when the shape has not declared the batch.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn memory_image_bytes(&self) -> Option<u64> {
        self.memory.image.as_ref().map(ImageLayout::bytes)
    }

    /// Declares the M record check in the native bytecode batch, including singletons.
    pub fn records(&mut self, placement: &RecordPlacement) -> Result<(), ScheduleError> {
        if self.memory.declared_records() {
            return Err(ScheduleError::Declared("M record check"));
        }
        if placement.log_t() != self.log_t {
            return Err(ScheduleError::Op {
                op_index: 0,
                kind: Failure::TableShape,
            });
        }
        if placement.log_records().is_some() {
            self.declare_record_bytecode(placement)?;
        }
        Ok(())
    }

    pub(crate) fn holds_record_rows(&self) -> bool {
        self.memory.declared_records()
            || self
                .continuation_cuts
                .iter()
                .any(|cut| cut.memory.declared_records())
    }

    /// Estimates a separate M record array until a typed record layout is declared.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn estimate_integer_records(&mut self, log_records: Option<u32>) {
        self.integer_record_estimate = log_records;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::fits;
    use std::error::Error;

    // keep: (b) a strict stream declares its RAM trace before the cut's BitZ scratch
    #[test]
    fn memory_trace_cannot_alias_later_declared_front_scratch() -> Result<(), Box<dyn Error>> {
        let mut shape = Shape::new(8, 1, vec![]);
        let trace = shape.declare_memory_trace()?;
        let scratch = shape.table::<F128>(128, BITZ_FRONT..=BITZ_FRONT)?;
        let plan = fits(&shape)?;
        assert!(!plan.tables[trace.index].shares.contains(&scratch.index));
        Ok(())
    }

    // keep: (b) a failed declaration must not leave a cached id for a withdrawn trace
    #[test]
    fn failed_declaration_restores_trace_and_plan() -> Result<(), Box<dyn Error>> {
        let mut shape = Shape::new(12, 1, vec![]);
        let before = fits(&shape)?;
        let failed = shape.declare_memory(
            "memory.image",
            |slots| &mut slots.image,
            |shape| {
                let _ = shape.declare_memory_trace()?;
                Err(ScheduleError::Declared("injected"))
            },
        );
        assert!(matches!(failed, Err(ScheduleError::Declared("injected"))));
        assert!(shape.memory_trace().is_none());
        assert_eq!(fits(&shape)?, before);
        let _ = shape.declare_memory_trace()?;
        assert!(shape.memory_trace().is_some());
        let _ = fits(&shape)?;
        Ok(())
    }
}
