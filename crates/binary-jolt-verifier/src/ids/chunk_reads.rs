//! Derived identifiers of the `reduce.cycles` members that read trace chunks at the
//! cycle point: `BytecodeReadCycle`, `RamRaProduct` and `ChunkMirror`.
use super::CycleWeight;
use serde::{Deserialize, Serialize};

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
/// Folded bytecode and cycle-weight terms, with tags 0 and 1 and a `CycleWeight`
/// payload, then the capture consumer's terms with tags 2 through 5 and no payload.
pub enum BytecodeCycleDerived {
    /// Tag 0; the wrapped enum supplies the payload domain.
    BytecodeFold(CycleWeight),
    /// Tag 1; the wrapped enum supplies the payload domain.
    Weight(CycleWeight),
    /// Tag 2: `c.Cap w_F FT(a_bc)`.
    CaptureFold,
    /// Tag 3: the cycle weight `E_prev,2` of the fall-through capture.
    CaptureWeight,
    /// Tag 4: `eq(0, a_bc) c.Cap w_A`.
    AddressFold,
    /// Tag 5: the cycle weight `E_prev,1` of the address capture.
    AddressWeight,
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
/// Read and value cycle equality weights, with tags 0 and 1 and no payload.
pub enum RamRaProductDerived {
    /// Tag 0, with zero payload in external composites.
    EqRead,
    /// Tag 1, with zero payload in external composites.
    EqVal,
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
/// `ChunkMirror` terms: tags 0 and 1 without payload, tag 2 with a chunk payload in `0..26`.
pub enum ChunkMirrorDerived {
    /// Tag 0: `Σ_c μ_c Π_h a_{c,h}(1 + a_{c,h})`.
    MirrorInput,
    /// Tag 1: `eq(r_3, r_6)`.
    EqCycle,
    /// Tag 2: the coefficient `μ_c` of chunk `c`.
    MirrorWeight(usize),
}

impl BytecodeCycleDerived {
    pub(super) fn parts(self) -> (u64, u64) {
        match self {
            Self::BytecodeFold(payload) => (0, payload.parts().0),
            Self::Weight(payload) => (1, payload.parts().0),
            Self::CaptureFold => (2, 0),
            Self::CaptureWeight => (3, 0),
            Self::AddressFold => (4, 0),
            Self::AddressWeight => (5, 0),
        }
    }
    pub(super) fn decode(tag: u64, payload: u64) -> Option<Self> {
        match (tag, payload) {
            (0, payload) if payload < 5 => {
                Some(Self::BytecodeFold(CycleWeight::decode(payload, 0)?))
            }
            (1, payload) if payload < 5 => Some(Self::Weight(CycleWeight::decode(payload, 0)?)),
            (2, 0) => Some(Self::CaptureFold),
            (3, 0) => Some(Self::CaptureWeight),
            (4, 0) => Some(Self::AddressFold),
            (5, 0) => Some(Self::AddressWeight),
            _ => None,
        }
    }
}

impl RamRaProductDerived {
    pub(super) fn parts(self) -> (u64, u64) {
        match self {
            Self::EqRead => (0, 0),
            Self::EqVal => (1, 0),
        }
    }
    pub(super) fn decode(tag: u64, payload: u64) -> Option<Self> {
        match (tag, payload) {
            (0, 0) => Some(Self::EqRead),
            (1, 0) => Some(Self::EqVal),
            _ => None,
        }
    }
}

impl ChunkMirrorDerived {
    pub(super) fn parts(self) -> (u64, u64) {
        match self {
            Self::MirrorInput => (0, 0),
            Self::EqCycle => (1, 0),
            Self::MirrorWeight(payload) => (2, payload as u64),
        }
    }
    pub(super) fn decode(tag: u64, payload: u64) -> Option<Self> {
        match (tag, payload) {
            (0, 0) => Some(Self::MirrorInput),
            (1, 0) => Some(Self::EqCycle),
            (2, payload) if payload < 26 => {
                Some(Self::MirrorWeight(usize::try_from(payload).ok()?))
            }
            _ => None,
        }
    }
}
