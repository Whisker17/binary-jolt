//! Bit-packed position passes for regular cycles of the Spartan lane.

mod bucket;
mod cpu;
mod geometry;
mod monomial;
mod window;
use crate::packed::lift::LiftError;
use crate::par::ParError;
use crate::round::outer::{Banks, OuterDense, Permitted};
use crate::round::{merge, RoundCall, RoundError};
use crate::source::LaneBlockError;
pub(crate) use cpu::{CpuLanes, Geometry};
use jolt_field::F128;
use std::error::Error as StdError;
use thiserror::Error;
const ZERO: F128 = F128::from_raw(0);
const ONE: F128 = F128::from_raw(1);
type Sums = [F128; 2];
#[derive(Debug, Error)]
pub enum OuterError {
    /// The cycle domain is not a representable nonempty power of two.
    #[error("cycle count {cycles} is not a supported power of two")]
    Cycles { cycles: usize },
    /// The point must have six row coordinates and one per cycle variable.
    #[error("point length {actual} differs from {expected}")]
    PointLength { expected: usize, actual: usize },
    /// A shared round helper rejected its geometry.
    #[error(transparent)]
    Round(#[from] RoundError),
    /// A shared cycle geometry helper rejected its dimensions.
    #[error(transparent)]
    Geometry(#[from] ParError),
    /// A compact lift rejected its table layout.
    #[error(transparent)]
    Lift(#[from] LiftError),
    /// The lane source rejected a block read.
    #[error(transparent)]
    LaneBlock(#[from] LaneBlockError),
    /// A backend's own failure, wrapped after the backend settled its work.
    #[error(transparent)]
    Backend(Box<dyn StdError + Send + Sync>),
    /// A constructor or round error whose cleanup then failed: `original` is
    /// the error raised, `cleanup` why its settlement did not complete.
    #[error("{original}; cleanup failed: {cleanup}")]
    Cleanup {
        original: Box<OuterError>,
        cleanup: Box<dyn StdError + Send + Sync>,
    },
}
impl Permitted<RoundCall> for PositionRecipe<'_> {}
pub type DenseReady<B> = (Banks<B>, <B as OuterDense>::CycleState, [F128; 3]);

/// Bound row challenges and the equality weights of the unbound positions.
pub struct PositionRecipe<'a> {
    pub(crate) k: usize,
    pub(crate) point: &'a [F128],
    pub(crate) rho: &'a [F128],
    pub(crate) at_one: bool,
}
