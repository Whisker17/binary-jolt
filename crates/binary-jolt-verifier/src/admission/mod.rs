//! Registration admission: the registration descriptor and its domain and policy checks,
//! and the runtime resource and wire bounds that gate proof decoding.

pub mod bounds;
pub mod descriptor;
pub mod wire_bound;

pub use descriptor::admission::Admission;
use descriptor::DomainError;
pub use descriptor::{AdmittedDescriptor, CataloguePolicy, ContinuationPolicy, DescriptorPolicy};

use thiserror::Error;

use wire_bound::WireBoundError;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dimensions {
    pub trace_bits: u8,
    pub bytecode_bits: u8,
    pub ram_bits: u8,
}

#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum AdmissionError {
    #[error(transparent)]
    Descriptor(#[from] DomainError),
    #[error(transparent)]
    WireBound(#[from] WireBoundError),
    #[error("descriptor bytes are invalid: {0}")]
    DescriptorBytes(DomainError),
    #[error("advised descriptor has no certified continuation profile")]
    ContinuationNotCertified,
    #[error("continuation chunk cap {cap} exceeds {limit}")]
    ChunkCapExceeded { cap: u32, limit: u32 },
    #[error("descriptor names no defined route")]
    RouteUndefined,
}

#[cfg(all(test, feature = "test-utils"))]
pub(crate) mod continuation_tests;
