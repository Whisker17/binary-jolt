//! Batch `reduce.ports`: the late parameters, one
//! standalone batch over every occupied family's members and the tensor
//! claims its sent endpoint fields leave for `reduce.cycles`.

mod carrier;
mod claims;
mod deferred;
mod draws;
mod geometry;
mod late;
mod links;
mod members;
mod pipeline;

#[cfg(any(test, feature = "test-utils"))]
pub use carrier::verify_linked_batch;
pub use carrier::{FamilyInput, PortEndpoint};
pub use claims::{tensor_claims, PortClaims};
pub(in crate::stages::reduce) use deferred::evaluate_deferred_ports;
pub(crate) use deferred::DeferredPortFamily;
pub use draws::{draw_parameters, parameter_groups, FamilyDraws};
#[cfg(feature = "test-utils")]
pub use geometry::PortContribution;
pub(crate) use geometry::PortPlanCache;
pub use geometry::{segment_variables, PortFamilies, PortGeometry, PortSchedule};
pub use late::{late_links, LateInputs, LateLink};
pub use links::{FamilyLink, FamilyLinks, LinkSelector, LinkTerm, PortLink};
pub use members::{family_members, member_targets, FamilyBound, VirtualView};
pub use pipeline::prepare_ports;
pub(crate) use pipeline::prepare_ports_stream;
pub use pipeline::PortBatchInputs;

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "test fixtures use checked valid geometry"
)]
mod tests;
