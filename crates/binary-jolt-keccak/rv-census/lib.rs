//! Request and proof framing used by the census guest and host drivers.

pub use binary_jolt_census_layout as memory;

#[cfg(any(not(target_os = "zkvm"), feature = "node"))]
pub mod aggregator;
pub mod continuation;
pub mod envelope;
pub mod outer;
#[cfg(any(feature = "profiling", feature = "host"))]
pub mod outer_profile;
#[cfg(any(not(target_os = "zkvm"), feature = "node"))]
pub mod recursion_union;

#[cfg(feature = "node")]
use binary_jolt_verifier::admission::descriptor::DescriptorDigest;
#[cfg(feature = "node")]
include!(concat!(env!("OUT_DIR"), "/node-registration.rs"));
