//! Joint BitZ and Keccak tick driver, resident ABI, pruned plan cache, and
//! single-drain assembly of the proof stream.

pub(crate) mod abi;
#[cfg(test)]
pub(crate) mod bitz;
pub(crate) mod device;
pub(crate) mod drain;
#[cfg(test)]
pub(crate) mod driver;
#[cfg(all(test, any(feature = "cuda", feature = "test-utils")))]
pub(crate) mod keccak;
pub(crate) mod plan;
