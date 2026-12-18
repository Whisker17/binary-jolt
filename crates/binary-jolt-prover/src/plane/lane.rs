//! The one-lane witness view of a cycle.

use super::{CycleReader, DigitWord};
use crate::error::BinaryJoltProverError;
use binary_jolt_arith::LaneWitness;

impl<D: DigitWord> CycleReader<'_, D> {
    /// The packed Pos field of a trace cycle, without decoding its instruction or words.
    #[inline]
    pub(crate) fn position(&self, cycle: usize) -> Option<u8> {
        let digits = *self.trace.digits().get(cycle)?;
        let packed = self.trace.fields();
        Some(packed.read(packed.fields().position(), digits) as u8)
    }

    /// The one-lane witness of `cycle`, from the decoded
    /// inputs and the committed row through `LaneWitness::compute`.
    #[inline]
    pub fn lane(&self, cycle: usize) -> Result<LaneWitness, BinaryJoltProverError> {
        let parts = self.parts(cycle)?;
        let bits = self
            .common
            .bits
            .get(cycle)
            .ok_or(BinaryJoltProverError::CycleIndex {
                cycle,
                rows: self.common.bits.len(),
            })?;
        Ok(LaneWitness::compute(
            self.common.layout,
            parts.fetched,
            &parts.base,
            bits,
        ))
    }
}
