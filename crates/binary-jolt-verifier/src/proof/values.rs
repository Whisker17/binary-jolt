use super::*;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReadCheckingValues {
    pub rs1_ra: F128,
    pub rs2_ra: F128,
    pub rd_wa: F128,
    pub registers_val: F128,
    pub ram_ra: F128,
    pub ram_val: F128,
    pub ram_final: Option<F128>,
    pub pair: Option<[F128; 4]>,
    /// Written after the batch's hosted outputs.
    pub ports: ReadPortValues,
}
impl ValEvaluationValues {
    pub(super) const ELEMENTS: usize = 4;
}
impl ReadCheckingValues {
    pub(super) const ELEMENTS: usize = 7;
}
/// Snapshot columns have role-determined presence and no wire presence flags.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SnapshotValues {
    pub c_in: Option<Box<[F128; 256]>>,
    pub c_out: Option<Box<[F128; 256]>>,
}
/// Static face lane evaluations, in column order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StaticColumns(pub Vec<F128>);

/// Image initialization's supplied claim followed by its reduction batch.
#[derive(Clone, Debug)]
pub struct ImageBatchProof {
    /// Claimed image contribution at the RAM-address and bit points.
    pub ram_initial_image: F128,
    /// The reduction's rounds and image column evaluations.
    pub batch: BatchProof<StaticColumns>,
}

/// Bytecode address evaluation and, for a committed program, the static bytecode columns.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BytecodeAddressValues {
    /// The trace-to-bytecode address claim forwarded to batch `reduce.cycles`.
    pub address_claim: F128,
    /// Exactly `SHEET_COLUMNS` static bytecode lane evaluations; a public program's
    /// verifier evaluates them itself.
    pub columns: Option<StaticColumns>,
}
impl BytecodeAddressValues {
    pub(crate) fn elements(committed: bool) -> usize {
        1 + if committed {
            StaticColumns::ELEMENTS
        } else {
            0
        }
    }
}
impl StaticColumns {
    pub(super) const ELEMENTS: usize = SHEET_COLUMNS;
}
#[derive(Clone, Debug, PartialEq, Eq)]
/// Evaluations of all layout columns at the final cycle point, transmitted in column-index order.
pub struct BitsColumns(
    /// Exactly `Layout::columns()` binary-field evaluations.
    pub Vec<F128>,
);
