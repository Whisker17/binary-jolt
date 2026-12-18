pub(crate) mod launch;
mod workspace;

use crate::device::launch::{blocks_for, MAX_BLOCKS};
use crate::error::CudaError;
use binary_jolt_kernels::product_tree::{pattern_rounds, TABLE_LOG};
use binary_jolt_verifier::bitz::plan::Layer;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum BitzTreeError {
    #[error("product layer does not match the resident bits, bases, point, or planner geometry")]
    Geometry,
    #[error("product layer has no round left, or is not fully bound")]
    Bound,
    #[error(transparent)]
    Device(#[from] CudaError),
}

#[cfg_attr(
    not(feature = "cuda"),
    expect(dead_code, reason = "host planning uses the table declarations")
)]
pub(crate) mod folded;
