//! The bridge's native-batch session under the staged integer entry point.

mod codec;
pub(crate) use codec::CoverageShape;

use jolt_field::F128;

/// Staged wire fields of the integer composition. Counts are public statement
/// data bound before the original commitment; every other count is derived.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoverageProof {
    pub counts: [u64; 13],
    pub exit: F128,
    pub weights: Vec<F128>,
    pub reads: Vec<F128>,
    pub coverage: Vec<F128>,
    pub outputs: Vec<Vec<F128>>,
}
