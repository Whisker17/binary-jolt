use crate::prime_word::{PrimeConstants, PrimeWord};

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CompactOp {
    Equality,
    FirstRound,
    Bind,
    Round,
    Reduce = 5,
    Terminal,
    WideForms,
}

/// Private kernel-call ABI. The payload and catalogue tables use explicit LE words.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct CompactArgs {
    pub constants: PrimeConstants,
    pub p: [u64; 12],
    pub n: [u64; 8],
    pub challenge: PrimeWord,
    pub operation: CompactOp,
    /// The host selects endpoint one when its tau coordinate has no inverse.
    pub endpoint_one: u32,
    /// Optional Montgomery slot for the bind challenge.
    pub challenge_slot: u64,
}
const _: () = assert!(size_of::<CompactArgs>() == 248);
