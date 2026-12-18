use thiserror::Error;

use super::Shape;
use crate::device::expand::{ExpandCapacity, ExpandLayout};
use crate::device::plan::PlanError;

/// Why a shape refuses an expansion declaration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum ExpandRefusal {
    #[error("the shape already declares trace expansion")]
    Declared,
    #[error(transparent)]
    Plan(#[from] PlanError),
}

impl Shape {
    /// Declares device trace expansion with `capacity`: its compact inputs at
    /// OUTER, and its trace words and bytecode index from OUTER
    /// through REDUCE_CYCLES. The plan then places those tables in place of the
    /// estimated `trace.expand` region. A proof whose inputs exceed the
    /// capacity keeps the CPU's words.
    ///
    /// A shape declares expansion once: a second call returns
    /// [`ExpandRefusal::Declared`]. A failed declaration withdraws every table
    /// it declared.
    pub fn expand(&mut self, capacity: ExpandCapacity) -> Result<(), ExpandRefusal> {
        if self.expand.is_some() {
            return Err(ExpandRefusal::Declared);
        }
        let (checkpoint, log_t) = (self.tables.len(), self.log_t);
        match ExpandLayout::declare(self, log_t, capacity) {
            Ok(layout) => {
                self.expand = Some(layout);
                Ok(())
            }
            Err(error) => {
                self.tables.truncate(checkpoint);
                Err(error.into())
            }
        }
    }

    pub(crate) fn expand_layout(&self) -> Option<&ExpandLayout> {
        self.expand.as_ref()
    }

    /// The bytes of the declared expansion tables, or `None` when the shape
    /// has not declared expansion.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn expand_bytes(&self) -> Option<u64> {
        self.expand.as_ref().map(ExpandLayout::bytes)
    }
}
