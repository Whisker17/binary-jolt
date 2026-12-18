use super::{BitsCommitmentProver, ChunkBuilder, ChunkCutter, ChunkingError};
use crate::continuation::PlannedCut;

#[derive(Clone, Copy)]
pub(in crate::continuation) enum RamPlan<'a> {
    Automatic,
    Pinned(u8),
    Fixed(&'a [PlannedCut]),
    Legacy(&'a [u8]),
}

impl RamPlan<'_> {
    pub(in crate::continuation) fn pin(self, index: usize) -> Option<u8> {
        match self {
            Self::Automatic => None,
            Self::Pinned(ram) => Some(ram),
            Self::Fixed(cuts) => cuts.get(index).map(|cut| cut.log_K_ram),
            Self::Legacy(sizes) => sizes.get(index).copied(),
        }
    }

    pub(super) fn length(self) -> Option<usize> {
        match self {
            Self::Automatic | Self::Pinned(_) => None,
            Self::Fixed(cuts) => Some(cuts.len()),
            Self::Legacy(sizes) => Some(sizes.len()),
        }
    }

    pub(in crate::continuation) fn refusal(
        self,
        chunk: usize,
        source: ChunkingError,
    ) -> ChunkingError {
        if matches!(self, Self::Fixed(_)) && !matches!(source, ChunkingError::FixedBoundary { .. })
        {
            ChunkingError::FixedBoundary {
                chunk,
                source: Box::new(source),
            }
        } else {
            source
        }
    }
}

impl<'a, S: BitsCommitmentProver> ChunkBuilder<'a, S> {
    /// Pin one RAM exponent without fixing the number of chunks.
    pub fn with_ram_exponent(self, exponent: u8) -> Result<Self, ChunkingError> {
        self.set_ram_plan(RamPlan::Pinned(exponent))
    }

    /// Replay exactly these absolute ends and RAM exponents, including the terminal chunk.
    pub fn with_fixed_cuts(self, cuts: &'a [PlannedCut]) -> Result<Self, ChunkingError> {
        let plan = RamPlan::Fixed(cuts);
        if cuts.is_empty() {
            return Err(plan.refusal(0, ChunkingError::Dimension));
        }
        let mut start = 0;
        for (index, cut) in cuts.iter().enumerate() {
            let rows = cut.end.checked_sub(start);
            if cut.role.has_input() != (index != 0)
                || cut.role.has_output() != (index + 1 < cuts.len())
                || rows.is_none_or(|n| n > self.cut.cycles as u64 || (n == 0 && cuts.len() != 1))
            {
                return Err(plan.refusal(index, ChunkingError::Dimension));
            }
            if cut.role.has_output()
                && rows != Some(self.cut.cycles as u64)
                && self
                    .assembly
                    .preprocessing
                    .program()
                    .metadata()
                    .pad_index
                    .is_none()
            {
                return Err(plan.refusal(index, ChunkingError::UnsupportedExecution));
            }
            start = cut.end;
        }
        self.set_ram_plan(plan)
    }

    fn set_ram_plan(mut self, plan: RamPlan<'a>) -> Result<Self, ChunkingError> {
        if !self.cut.is_fresh()
            || self.cut.has_run_profile()
            || !matches!(self.cut.ram, RamPlan::Automatic)
        {
            return Err(ChunkingError::Dimension);
        }
        self.cut.ram = plan;
        self.assembly.ram = plan;
        if let Some(joint) = &mut self.cut.joint {
            joint.pin_first(plan.pin(0).ok_or(ChunkingError::Dimension)?);
        }
        Ok(self)
    }
}

impl<S: BitsCommitmentProver> ChunkCutter<'_, S> {
    pub(in crate::continuation) fn row_limit(&self) -> usize {
        self.fixed_rows().unwrap_or(self.cycles)
    }

    pub(super) fn fixed_rows(&self) -> Option<usize> {
        let RamPlan::Fixed(cuts) = self.ram else {
            return None;
        };
        let start = self.index.checked_sub(1).map_or(0, |prev| cuts[prev].end);
        Some((cuts.get(self.index)?.end - start) as usize)
    }

    pub(super) fn check_endpoint(&self, rows: usize, terminal: bool) -> Result<(), ChunkingError> {
        if let RamPlan::Fixed(cuts) = self.ram {
            if let Some(expected) = self.fixed_rows().filter(|&n| n != rows) {
                return Err(self.ram.refusal(
                    self.index,
                    ChunkingError::FixedLength {
                        expected,
                        actual: rows,
                    },
                ));
            }
            if cuts
                .get(self.index)
                .is_none_or(|cut| cut.role.has_output() == terminal)
            {
                return Err(self.ram.refusal(self.index, ChunkingError::Dimension));
            }
        }
        Ok(())
    }
}
