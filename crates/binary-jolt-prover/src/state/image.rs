//! Image table preparation and device root completion.

use super::BinaryProofState;
use crate::error::BinaryJoltProverError;
use crate::plane::DigitWord;
use crate::stages::memory::image::ImageTables;
#[cfg(feature = "allocative")]
use allocative::Allocative;
use binary_jolt_verifier::stages::memory::image::ImageInitEval;
use jolt_field::F128;
use jolt_kernels::{ApplyState, KernelError, LifecycleViolation};
use jolt_prover::ProverError;

#[cfg_attr(feature = "allocative", derive(Allocative))]
pub(super) enum ImageTablesState {
    Unwritten,
    Held(ImageTables),
    Taken,
}

impl<D: DigitWord> BinaryProofState<D> {
    /// Hands the batch `memory.image` tables to their one consumer. A miss leaves the state
    /// unwritten, so the miss is never reported later as a consumption.
    pub(crate) fn take_image_tables(&mut self) -> Result<ImageTables, KernelError<F128>> {
        match std::mem::replace(&mut self.image_tables, ImageTablesState::Taken) {
            ImageTablesState::Held(tables) => Ok(tables),
            ImageTablesState::Taken => Err(KernelError::Lifecycle {
                resource: "image tables",
                violation: LifecycleViolation::AlreadyTaken,
            }),
            ImageTablesState::Unwritten => {
                self.image_tables = ImageTablesState::Unwritten;
                Err(KernelError::Lifecycle {
                    resource: "image tables",
                    violation: LifecycleViolation::Unwritten,
                })
            }
        }
    }

    /// The one producer of the batch `memory.image` tables, served for `PrepareImageTables`;
    /// this build is canonical and has no fallback.
    fn prepare_image_tables(
        &mut self,
        request: PrepareImageTables<'_>,
    ) -> Result<F128, BinaryJoltProverError> {
        match self.image_tables {
            ImageTablesState::Unwritten => {}
            ImageTablesState::Held(_) => {
                return Err(ProverError::from(KernelError::<F128>::InvariantViolation {
                    reason: "image tables are already prepared",
                })
                .into())
            }
            ImageTablesState::Taken => {
                return Err(ProverError::from(KernelError::<F128>::Lifecycle {
                    resource: "image tables",
                    violation: LifecycleViolation::AlreadyTaken,
                })
                .into())
            }
        }
        let image = self
            .static_rows::<F128>()
            .map_err(ProverError::from)?
            .image(request.image_offset, request.image_rows)?;
        let (ram_initial_image, tables) = ImageTables::build(image, request.relation)?;
        self.image_tables = ImageTablesState::Held(tables);
        Ok(ram_initial_image)
    }
}

/// Captures the selected image root before input conversion or preparation can fail.
pub struct TakeImage;

impl<D: DigitWord> ApplyState<TakeImage> for BinaryProofState<D> {
    type Output = Result<(), BinaryJoltProverError>;
    fn apply_state(&mut self, _: TakeImage) -> Self::Output {
        Ok(())
    }
}

/// Completes the entire image stage, including its initial evaluation and host checks.
pub struct CompleteImage<T> {
    pub stage: Result<T, BinaryJoltProverError>,
}

impl<D: DigitWord, T> ApplyState<CompleteImage<T>> for BinaryProofState<D> {
    type Output = Result<T, BinaryJoltProverError>;
    fn apply_state(&mut self, request: CompleteImage<T>) -> Self::Output {
        request.stage
    }
}

/// Batch `memory.image`'s front: builds the image tables once from the shared static rows,
/// retains them for the image slot and returns the public image evaluation.
pub struct PrepareImageTables<'a> {
    pub image_offset: usize,
    pub image_rows: usize,
    pub relation: &'a ImageInitEval<F128>,
}

impl<D: DigitWord> ApplyState<PrepareImageTables<'_>> for BinaryProofState<D> {
    type Output = Result<F128, BinaryJoltProverError>;
    fn apply_state(&mut self, request: PrepareImageTables<'_>) -> Self::Output {
        self.prepare_image_tables(request)
    }
}
