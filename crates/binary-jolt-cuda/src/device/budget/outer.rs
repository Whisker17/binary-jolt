use std::sync::Arc;

use binary_jolt_verifier::bitz::sparse::SparseGeometry;
use binary_jolt_verifier::statement::FamilyDescriptor;

use super::Shape;
use crate::backend::bitz::BitzError;
use crate::backend::{JointBatch, OuterLayout};
use crate::device::plan::PlanError;
use crate::device::schedule::ScheduleError;

impl Shape {
    pub(crate) fn declare_outer_products(
        &mut self,
        families: &FamilyDescriptor,
        sparse: Option<&SparseGeometry>,
        placed: bool,
    ) -> Result<(), BitzError> {
        if self.outer_products.is_some() {
            return Err(BitzError::Declared);
        }
        if !families.binary().is_empty() {
            let records = families.records().map_err(|_| BitzError::Shape)?;
            let batch =
                self.declaring(|shape| JointBatch::new(shape, sparse, Some(&records), placed))?;
            self.outer_products = Some(Arc::new(batch));
        }
        Ok(())
    }

    /// Declares the folded `spartan.outer` tables at OUTER, with room for
    /// `patches` irregular cycles, and the outer schedule's commands. The plan
    /// then places those tables in place of the estimated `spartan.outer`
    /// region. Resident launches store block counts and offsets in the unused
    /// third lane word. Excess patches decline the batch before any round.
    ///
    /// A shape declares the batch once: a second call returns
    /// [`ScheduleError::OuterDeclared`]. A failed declaration withdraws every
    /// table it declared, so the shape plans as if it never ran.
    pub fn outer(&mut self, patches: usize) -> Result<(), ScheduleError> {
        if self.outer.is_some() {
            return Err(ScheduleError::OuterDeclared);
        }
        let log_t = usize::try_from(self.log_t).map_err(|_| PlanError::Overflow)?;
        let layout = self.declaring(|shape| OuterLayout::declare(shape, log_t, patches))?;
        self.outer = Some(layout);
        Ok(())
    }

    pub(crate) fn outer_layout(&self) -> Option<&OuterLayout> {
        self.outer.as_ref()
    }

    /// The bytes of the native outer lane, excluding per-cut hosted tables,
    /// or `None` when the shape has not declared the batch.
    /// [`fits`](super::fits) places them as tables, so the plan's `spartan.outer`
    /// reservation is then zero.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn outer_bytes(&self) -> Option<u64> {
        self.outer.as_ref().map(OuterLayout::bytes)
    }
}
