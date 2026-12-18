//! Terminal reduction root, members and completion.
//!
//! The batch `reduce.cycles` members that read the committed packed Bits on
//! the device: the Bits member, and the `ChunkMirror` member over the
//! retained original Bits beside it.

use super::BinaryProofState;
use crate::error::BinaryJoltProverError;
use crate::plane::DigitWord;
use jolt_kernels::ApplyState;

/// Begins batch `reduce.cycles`: takes its root, whose completion the stage's result then
/// decides; see `BinaryProofState::take_tail`.
pub struct TakeTail;

impl<D: DigitWord> ApplyState<TakeTail> for BinaryProofState<D> {
    type Output = Result<(), BinaryJoltProverError>;
    fn apply_state(&mut self, _: TakeTail) -> Self::Output {
        Ok(())
    }
}

/// Ends `batch`, whose result is `stage`, for batch `reduce.cycles`'s root; see
/// `BinaryProofState::complete_tail`. Without one it returns `stage`.
pub struct CompleteTail<T> {
    pub batch: &'static str,
    pub stage: Result<T, BinaryJoltProverError>,
}

impl<D: DigitWord, T> ApplyState<CompleteTail<T>> for BinaryProofState<D> {
    type Output = Result<T, BinaryJoltProverError>;
    fn apply_state(&mut self, request: CompleteTail<T>) -> Self::Output {
        request.stage
    }
}
