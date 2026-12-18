use super::{Projection, FIELD_WORDS};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u64)]
pub(crate) enum AuxOp {
    #[default]
    Project,
    Assemble,
    BindRound,
    Expand,
    Round,
    Reduce,
    Partials,
    CompactWeights,
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub(crate) struct AuxArgs {
    pub p: [u64; 7],
    pub(super) projection: Projection,
    pub count: u64,
    pub terms: u64,
    pub tiles: u64,
    pub depth: u64,
    pub row_weight_base: u64,
    pub bound_weights: u64,
    pub challenge: [u64; FIELD_WORDS],
    pub operation: AuxOp,
    pub challenge_device: u64,
}

const _: () = assert!(size_of::<AuxArgs>() == 184);
