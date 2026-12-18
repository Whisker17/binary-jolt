use crate::prime_word::{PrimeConstants, PrimeWord};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum QueryOp {
    Weights,
    Columns,
    Initialize,
    PrepareBind,
    Bind,
    Round,
    Reduce,
    Terminal,
}

/// The pointer slots and operation discriminants are the ABI of cuda/bitz/query.cuh.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(crate) struct QueryArgs {
    pub constants: PrimeConstants,
    pub p: [u64; 12],
    pub classes: u64,
    pub rectangles: u64,
    pub log_slots: u64,
    pub log_bits: u64,
    pub tiles: u64,
    pub columns: u64,
    pub max_width: u64,
    pub challenge: PrimeWord,
    pub bound: u64,
    pub operation: QueryOp,
    pub reserved: u32,
    pub challenge_slot: u64,
}

const _: () = assert!(size_of::<QueryArgs>() == 248);
