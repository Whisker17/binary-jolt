//! Identifiers scoped to `RouterShort`.
use super::{ChallengeId, Router};
use serde::{Deserialize, Serialize};

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
/// The short-router route weight, with tag 0 and one of the five `Router` payloads, and
/// the lane's constant control term, with tag 1 and no payload.
pub enum RouterShortDerived {
    /// Tag 0; the wrapped enum supplies the payload domain.
    RouteWeight(Router),
    /// Tag 1: `θ⁴·eq(ρ_1, 1)`, the weight of the constant the routes add to column 1.
    ControlOne,
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
/// The coefficients `c.LaneA`, `c.LaneB` of the outer claims `az`, `bz`, with tags 0 and 1
/// and no payload.
pub enum RouterShortChallenge {
    /// Tag 0, with zero payload in external composites.
    LaneA,
    /// Tag 1, with zero payload in external composites.
    LaneB,
}

impl RouterShortDerived {
    pub(super) fn parts(self) -> (u64, u64) {
        match self {
            Self::RouteWeight(payload) => (0, payload.parts().0),
            Self::ControlOne => (1, 0),
        }
    }
    pub(super) fn decode(tag: u64, payload: u64) -> Option<Self> {
        match (tag, payload) {
            (0, payload) if payload < 5 => Some(Self::RouteWeight(Router::decode(payload, 0)?)),
            (1, 0) => Some(Self::ControlOne),
            _ => None,
        }
    }
}

impl RouterShortChallenge {
    pub(super) fn parts(self) -> (u64, u64) {
        match self {
            Self::LaneA => (0, 0),
            Self::LaneB => (1, 0),
        }
    }
    pub(super) fn decode(tag: u64, payload: u64) -> Option<Self> {
        match (tag, payload) {
            (0, 0) => Some(Self::LaneA),
            (1, 0) => Some(Self::LaneB),
            _ => None,
        }
    }
}

impl From<RouterShortChallenge> for ChallengeId {
    fn from(id: RouterShortChallenge) -> Self {
        Self::RouterShort(id)
    }
}
