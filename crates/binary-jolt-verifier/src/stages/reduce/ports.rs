//! The late port members and endpoint of each occupied RAM port family.

mod batch;
mod builder;
mod check;
mod direction;
mod endpoint;
mod family;
mod linear;
mod members;
mod reads;
mod straddle;
pub use straddle::*;

pub use batch::prepare_ports;
pub(in crate::stages::reduce) use batch::evaluate_deferred_ports;
pub(crate) use batch::{prepare_ports_stream, DeferredPortFamily, PortPlanCache};
#[cfg(any(test, feature = "test-utils"))]
pub use batch::verify_linked_batch;
#[cfg(feature = "test-utils")]
pub use batch::PortContribution;
pub use batch::{
    draw_parameters, family_members, late_links, member_targets, parameter_groups,
    segment_variables, tensor_claims, FamilyBound, FamilyDraws, FamilyInput, FamilyLink,
    FamilyLinks, LateInputs, LateLink, LinkSelector, LinkTerm, PortBatchInputs, PortClaims,
    PortEndpoint, PortFamilies, PortGeometry, PortLink, PortSchedule, VirtualView,
};
pub use check::{PortCheck, PushedWeight};
pub use direction::{
    Direction, FamilyLowering, FlavourLowering, Increment, OldWord, PortLowering, View, WordForm,
    WordSource,
};
pub use endpoint::{EndpointField, SegmentRead, SegmentWeights};
pub use family::{
    CarryKind, ClassId, CyclePoint, Functional, Pointer, PointerSegment, PointerSegments,
    PortError, PortFamily, PortPoints, PortSegments, Selector, TileTable, WordSegment,
};
pub use members::{PortColumn, PortMember, PortParameters};
pub use reads::PortReads;

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "test fixtures use checked valid geometry"
)]
pub(crate) mod tests;
