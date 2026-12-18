//! One error type for every production kernel in this crate.
//!
//! Each core keeps its own error enum; [`BinaryJoltKernelError`] collects them
//! so a failure crosses the generic sum-check and kernel traits as a typed
//! [`SumcheckError::Backend`], [`KernelError::Backend`] or
//! [`SumcheckKernelError::Backend`] source, never as text.

use crate::chunk_mirror::ChunkMirrorError;
use crate::chunk_product::ChunkProductError;
use crate::column_pass::ColumnPassError;
use crate::memory::MemoryError;
use crate::outer::f2::OuterError;
use crate::packed::scatter::ScatterError;
use crate::pair_sum::PairSumError;
use crate::par::ParError;
use crate::ram::RamError;
use crate::ram_output::RamOutputError;
use crate::reduction::ReductionError;
use crate::registers::RegistersError;
use crate::round::RoundError;
use crate::router::shape::RouterError;
use crate::source::trace::TraceBuildError;
use crate::source::SourceError;
use crate::val_evaluation::ValEvaluationError;
use jolt_field::Field;
use jolt_kernels::{KernelError, SumcheckKernelError};
use jolt_sumcheck::SumcheckError;
use std::convert::Infallible;
use thiserror::Error;

/// A failure of one of this crate's kernels, by the kernel that raised it.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum BinaryJoltKernelError {
    #[error("registers kernel failed: {0}")]
    Registers(#[from] RegistersError),
    #[error("outer kernel failed: {0}")]
    Outer(#[from] OuterError),
    #[error("RAM kernel failed: {0}")]
    Ram(#[from] RamError),
    #[error("RAM output kernel failed: {0}")]
    RamOutput(#[from] RamOutputError),
    #[error("value evaluation kernel failed: {0}")]
    ValEvaluation(#[from] ValEvaluationError),
    #[error("router kernel failed: {0}")]
    Router(#[from] RouterError),
    #[error("chunk product kernel failed: {0}")]
    ChunkProduct(#[from] ChunkProductError),
    #[error("chunk mirror kernel failed: {0}")]
    ChunkMirror(#[from] ChunkMirrorError),
    #[error("pair sum kernel failed: {0}")]
    PairSum(#[from] PairSumError),
    #[error("reduction kernel failed: {0}")]
    Reduction(#[from] ReductionError),
    #[error("column pass failed: {0}")]
    ColumnPass(#[from] ColumnPassError),
    #[error("memory pass failed: {0}")]
    Memory(#[from] MemoryError),
    #[error("source preparation failed: {0}")]
    Source(#[from] SourceError),
    #[error("trace construction failed: {0}")]
    Trace(#[from] TraceBuildError<Infallible>),
    #[error("parallel pass failed: {0}")]
    Parallel(#[from] ParError),
    #[error("round interpolation failed: {0}")]
    Round(#[from] RoundError),
    #[error("scatter pass failed: {0}")]
    Scatter(#[from] ScatterError),
}

impl<F: Field> From<BinaryJoltKernelError> for KernelError<F> {
    fn from(source: BinaryJoltKernelError) -> Self {
        Self::backend(source)
    }
}

impl<F: Field> From<BinaryJoltKernelError> for SumcheckError<F> {
    fn from(source: BinaryJoltKernelError) -> Self {
        Self::backend(source)
    }
}

impl<F: Field> From<BinaryJoltKernelError> for SumcheckKernelError<F> {
    fn from(source: BinaryJoltKernelError) -> Self {
        Self::backend(source)
    }
}
