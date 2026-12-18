//! Traded grinding classes. Forced sites derive their difficulty from their error bound.

use super::MAX_GRINDING_BITS;

/// WHIR in every opening: minimize expected proof bytes, then difficulty bits.
pub const DEFAULT_MAX_BITS: u32 = 20;

/// BitZ projection and Fq: P3 minimizes expected grinding, and P5 ranks by bytes,
/// verifier work and expected grinding.
pub const BITZ_PRIME_MAX_BITS: u32 = 22;

/// The policy class for a site whose difficulty is traded for other work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GrindingClass {
    Default,
    BitzPrime,
}

impl GrindingClass {
    pub const fn maximum(self) -> u32 {
        match self {
            Self::Default => DEFAULT_MAX_BITS,
            Self::BitzPrime => BITZ_PRIME_MAX_BITS,
        }
    }
}

const _: () = assert!(DEFAULT_MAX_BITS <= MAX_GRINDING_BITS);
const _: () = assert!(BITZ_PRIME_MAX_BITS <= MAX_GRINDING_BITS);
