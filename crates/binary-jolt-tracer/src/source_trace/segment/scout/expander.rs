use std::sync::{Arc, Weak};

use binary_jolt_arith::records::ExecutionRecords;
use rayon::prelude::{IndexedParallelIterator, IntoParallelRefIterator, ParallelIterator};

use super::super::super::SourceProgram;
use super::super::replay::{
    BoundaryRow, ExpandEvent, ExpandStep, FragmentReplay, OutputReplay, ReplayInst, ReplayState,
};
use super::super::{Fragment, SegmentError};

/// Weak identity token for the compiled source program backing a `FragmentExpander`.
#[derive(Clone)]
pub struct ExpanderIdentity(Weak<SourceProgram>);

impl ExpanderIdentity {
    pub fn matches(&self, expander: &FragmentExpander) -> bool {
        self.0
            .upgrade()
            .is_some_and(|program| Arc::ptr_eq(&program, &expander.program))
    }
}

#[derive(Clone)]
pub struct FragmentExpander {
    pub(super) program: Arc<SourceProgram>,
    pub(super) replay: Arc<[ReplayInst]>,
    pub(super) word_zero_address: u64,
    pub(super) longest_unaligned_run: usize,
}

impl FragmentExpander {
    pub fn identity(&self) -> ExpanderIdentity {
        ExpanderIdentity(Arc::downgrade(&self.program))
    }

    pub fn replay_state(&self) -> ReplayState {
        ReplayState::new()
    }

    /// `(pc, rs1, rs2, rd)` for each decoded instruction index in the source table.
    pub fn instruction_operands(
        &self,
    ) -> impl ExactSizeIterator<Item = (u64, Option<u8>, Option<u8>, Option<u8>)> + '_ {
        self.program.instructions.iter().map(|decoded| {
            let o = decoded.operands;
            (decoded.instruction.address(), o.rs1, o.rs2, o.rd)
        })
    }

    /// Parallel `(pc, rs1, rs2, rd)` iterator for each decoded instruction index.
    pub fn par_instruction_operands(
        &self,
    ) -> impl IndexedParallelIterator<Item = (u64, Option<u8>, Option<u8>, Option<u8>)> + '_ {
        self.program.instructions.par_iter().map(|decoded| {
            let o = decoded.operands;
            (decoded.instruction.address(), o.rs1, o.rs2, o.rd)
        })
    }

    pub(super) fn begin<'a, 's, const IO: bool>(
        &self,
        state: &'s mut ReplayState,
        fragment: Fragment<'a>,
        output: Option<OutputReplay<'a>>,
    ) -> Result<FragmentReplay<'a, 's, IO>, SegmentError> {
        FragmentReplay::new(
            state,
            fragment,
            self.word_zero_address,
            self.longest_unaligned_run,
            output,
        )
    }

    /// Replays one fragment using a reusable worker state and yields lightweight
    /// step outputs directly for column expansion.
    pub fn visit_expand<E>(
        &self,
        state: &mut ReplayState,
        fragment: Fragment<'_>,
        mut records: Option<&mut ExecutionRecords>,
        mut write: impl FnMut(ExpandStep, Option<ExpandEvent>) -> Result<(), E>,
    ) -> Result<(), E>
    where
        E: From<SegmentError>,
    {
        let mut replay = self.begin::<false>(state, fragment, None)?;
        while replay.rows_left() != 0 {
            let step = replay
                .step_expand(&self.program, &self.replay, records.as_deref_mut())?
                .ok_or(SegmentError::Geometry)?;
            let event = if step.has_event {
                replay.take_event()
            } else {
                None
            };
            write(step, event)?;
        }
        replay.finish()?;
        Ok(())
    }

    /// Replays one fragment, passing each row and the pre-step RAM word zero
    /// to the destination, optionally appending precompile records in execution order.
    pub fn visit<E>(
        &self,
        fragment: Fragment<'_>,
        mut records: Option<&mut ExecutionRecords>,
        mut write: impl FnMut(BoundaryRow, u64) -> Result<(), E>,
    ) -> Result<(), E>
    where
        E: From<SegmentError>,
    {
        let mut state = ReplayState::new();
        let mut replay = self.begin::<false>(&mut state, fragment, None)?;
        while replay.rows_left() != 0 {
            let word_zero = replay.word_zero();
            let row = replay
                .step(&self.program, &self.replay, records.as_deref_mut())?
                .ok_or(SegmentError::Geometry)?;
            write(row, word_zero)?;
        }
        replay.finish()?;
        Ok(())
    }
}
