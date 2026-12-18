//! The five router folds that batch `router.slots` produces.
use crate::ids::Router;
use jolt_protocol_traits::claims::OutputClaims;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Eq, OutputClaims, Serialize, Deserialize)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
#[protocol(ids = crate::ids)]
#[claims(crate = "jolt_protocol_traits::claims")]
#[relation(RouterShort)]
pub struct RouterShortOutputClaims<C> {
    #[opening(RouterFold(Router::Variant))]
    pub variant: C,
    #[opening(RouterFold(Router::Shift))]
    pub shift: C,
    #[opening(RouterFold(Router::Memory))]
    pub memory: C,
    #[opening(RouterFold(Router::Compare))]
    pub compare: C,
    #[opening(RouterFold(Router::Branch))]
    pub branch: C,
}
