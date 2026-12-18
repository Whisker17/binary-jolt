//! The quadratic frontend over the M instance and the one logical-bit query it
//! reduces to (`docs/book/src/protocol/bitz.md`, "The integer query").
//!
//! [`IntegerLayout`] places records and logical bits (rule P1). The zerocheck
//! proves `0 = sum_i eq(tau, i) sum_e eta_e (A_e(i) B_e(i) - C_e(i))` over the
//! record slots; its `3E` terminal claims are linear forms in the logical
//! bits, which the bit query batches into `v = sum_s W(s) x(s)` and reduces to
//! [`LogicalBitQuery`], the input of recursive BitZ.

mod claims;
mod codec;
mod layout;
mod query;
mod rounds;
mod verify;
mod weight;
#[cfg(feature = "fixture-generation")]
pub use weight::weight_plans;
mod wire;

pub use crate::bitz::plan::BIGINT_CLASSES;
pub(crate) use claims::constant_forms;
pub use claims::{
    claim_index, eq_at_index, eq_points, equation_form, rectangle_coefficients, slot_form, InField,
    Side,
};
pub(crate) use layout::catalog_counts;
#[cfg(feature = "test-utils")]
pub(in crate::bitz) use layout::columns_for_width;
#[cfg(test)]
pub(crate) use layout::tests::{last_live_fixture, last_live_reference};
pub use layout::{
    BigintCounts, Block, ClassKind, IntegerLayout, LayoutError, RecordCounts, Rectangle,
    MAX_LOG_BITS,
};
pub use query::{batched_claim, block_weight, block_weights};
pub(crate) use verify::verify_stream;
pub use verify::{draw_bits, verify, OuterChallenges, INNER_DEGREE, OUTER_DEGREE};
pub use weight::coefficient_at;
pub(crate) use weight::RectanglePlan;
pub use wire::{PiopProof, SumcheckWire};

use binary_jolt_integer::Residue;
use thiserror::Error;

/// The claim `value = sum_s eq(point, s) x_s` on the logical bit vector `x`
/// of [`IntegerLayout::log_bits`] variables, coordinate 0 lowest. Recursive BitZ
/// proves it; `[1 - point_i, point_i]` are its tensor factors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LogicalBitQuery<'q> {
    pub point: Vec<Residue<'q>>,
    pub value: Residue<'q>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum PiopError {
    #[error("a proof residue is not below the modulus")]
    Encoding,
    #[error("the proof has the wrong number of terminal claims")]
    ClaimCount,
    #[error("no proof-of-work difficulty reaches the security target at this modulus")]
    Difficulty,
    #[error("the transcript could not draw a challenge")]
    Transcript,
    #[error("the zerocheck draw's proof of work was rejected")]
    OuterGrind,
    #[error("the zerocheck rounds were rejected")]
    OuterSumcheck,
    #[error("the zerocheck's terminal claims do not match its final round")]
    OuterCheck,
    #[error("the bit query draw's proof of work was rejected")]
    InnerGrind,
    #[error("the bit query rounds were rejected")]
    InnerSumcheck,
    #[error("the bit query's final round does not equal W(r) u")]
    InnerCheck,
    #[error("the proof bytes do not have the layout's shape")]
    Wire,
}
