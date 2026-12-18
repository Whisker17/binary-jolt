use serde::{Deserialize, Serialize};

pub(super) const RETIRED_LINK_CYCLE_CL: u64 = 24;

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
/// The five router payloads, encoded by [`Router::index`] as 0 through 4.
pub enum Router {
    /// Payload index 0 in composites that select this enum.
    Variant,
    /// Payload index 1 in composites that select this enum.
    Shift,
    /// Payload index 2 in composites that select this enum.
    Memory,
    /// Payload index 3 in composites that select this enum.
    Compare,
    /// Payload index 4 in composites that select this enum.
    Branch,
}

impl Router {
    /// The stable ordinal Variant=0 through Branch=4, shared by the wire payload and
    /// every per-router collection; the declaration-order discriminant is never an ordinal.
    pub fn index(self) -> usize {
        match self {
            Self::Variant => 0,
            Self::Shift => 1,
            Self::Memory => 2,
            Self::Compare => 3,
            Self::Branch => 4,
        }
    }
    pub(super) fn parts(self) -> (u64, u64) {
        (self.index() as u64, 0)
    }
    pub(super) fn decode(tag: u64, payload: u64) -> Option<Self> {
        match (tag, payload) {
            (0, 0) => Some(Self::Variant),
            (1, 0) => Some(Self::Shift),
            (2, 0) => Some(Self::Memory),
            (3, 0) => Some(Self::Compare),
            (4, 0) => Some(Self::Branch),
            _ => None,
        }
    }
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
/// Cycle-weight payloads 0 through 4: router, read, value, entry and successor weights.
pub enum CycleWeight {
    /// Payload index 0 in composites that select this enum.
    Router,
    /// Payload index 1 in composites that select this enum.
    Read,
    /// Payload index 2 in composites that select this enum.
    Val,
    /// Payload index 3 in composites that select this enum.
    Entry,
    /// Payload index 4 in composites that select this enum.
    Next,
}

impl CycleWeight {
    pub(super) fn parts(self) -> (u64, u64) {
        match self {
            Self::Router => (0, 0),
            Self::Read => (1, 0),
            Self::Val => (2, 0),
            Self::Entry => (3, 0),
            Self::Next => (4, 0),
        }
    }
    pub(super) fn decode(tag: u64, payload: u64) -> Option<Self> {
        match (tag, payload) {
            (0, 0) => Some(Self::Router),
            (1, 0) => Some(Self::Read),
            (2, 0) => Some(Self::Val),
            (3, 0) => Some(Self::Entry),
            (4, 0) => Some(Self::Next),
            _ => None,
        }
    }
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
/// Stable relation indices 0 and 3 through 29 in declaration order; 1 and 2 are retired
/// and 19 and 20 are unassigned. Composites reject every other relation index.
pub enum RelationId {
    /// Relation index 0 in external composites: the one-lane outer zero-check.
    SpartanOuter,
    /// Relation index 3 in external composites.
    RouterShort,
    /// Relation index 4 in external composites.
    RouterCycleVariant,
    /// Relation index 5 in external composites.
    RouterCycleShift,
    /// Relation index 6 in external composites.
    RouterCycleMemory,
    /// Relation index 7 in external composites.
    RouterCycleCompare,
    /// Relation index 8 in external composites.
    RouterCycleBranch,
    /// Relation index 9 in external composites.
    RegistersReadChecking,
    /// Relation index 10 in external composites.
    RamReadChecking,
    /// Relation index 11 in external composites.
    RamOutputCheck,
    /// Relation index 12 in external composites.
    RegistersValEvaluation,
    /// Relation index 13 in external composites.
    RamValEvaluation,
    /// Relation index 14 in external composites.
    BytecodeReadAddress,
    /// Relation index 15 in external composites.
    BytecodeReadCycle,
    /// Relation index 16 in external composites.
    RamRaProduct,
    /// Relation index 17 in external composites.
    BitsReduction,
    /// Relation index 18 in external composites.
    ImageInitEval,
    /// Relation index 21: the shared `Inc(r_bit, r_3)` of the present links,
    /// reduced by `BitsReduction`. Index 22 is retired.
    LinkCycleInc,
    LinkCycleGf,
    /// Tag 24 is reserved for the retired Zbc link. Legacy identifiers still round-trip.
    LinkCycleCl,
    LinkCycleKeccak,
    /// Relation index 26: the mirror one-hot test of the trace chunks.
    ChunkMirror,
    /// Relation index 27: the BitZ bridge's reads at the native cycle point.
    BitzBridge,
    RegistersReadReflected,
    RegistersValReflected,
}

impl RelationId {
    pub(super) fn parts(self) -> (u64, u64) {
        match self {
            Self::SpartanOuter => (0, 0),
            Self::RouterShort => (3, 0),
            Self::RouterCycleVariant => (4, 0),
            Self::RouterCycleShift => (5, 0),
            Self::RouterCycleMemory => (6, 0),
            Self::RouterCycleCompare => (7, 0),
            Self::RouterCycleBranch => (8, 0),
            Self::RegistersReadChecking => (9, 0),
            Self::RamReadChecking => (10, 0),
            Self::RamOutputCheck => (11, 0),
            Self::RegistersValEvaluation => (12, 0),
            Self::RamValEvaluation => (13, 0),
            Self::BytecodeReadAddress => (14, 0),
            Self::BytecodeReadCycle => (15, 0),
            Self::RamRaProduct => (16, 0),
            Self::BitsReduction => (17, 0),
            Self::ImageInitEval => (18, 0),
            Self::LinkCycleInc => (21, 0),
            Self::LinkCycleGf => (23, 0),
            Self::LinkCycleCl => (RETIRED_LINK_CYCLE_CL, 0),
            Self::LinkCycleKeccak => (25, 0),
            Self::ChunkMirror => (26, 0),
            Self::BitzBridge => (27, 0),
            Self::RegistersReadReflected => (28, 0),
            Self::RegistersValReflected => (29, 0),
        }
    }
    pub(super) fn decode(tag: u64, payload: u64) -> Option<Self> {
        match (tag, payload) {
            (0, 0) => Some(Self::SpartanOuter),
            (3, 0) => Some(Self::RouterShort),
            (4, 0) => Some(Self::RouterCycleVariant),
            (5, 0) => Some(Self::RouterCycleShift),
            (6, 0) => Some(Self::RouterCycleMemory),
            (7, 0) => Some(Self::RouterCycleCompare),
            (8, 0) => Some(Self::RouterCycleBranch),
            (9, 0) => Some(Self::RegistersReadChecking),
            (10, 0) => Some(Self::RamReadChecking),
            (11, 0) => Some(Self::RamOutputCheck),
            (12, 0) => Some(Self::RegistersValEvaluation),
            (13, 0) => Some(Self::RamValEvaluation),
            (14, 0) => Some(Self::BytecodeReadAddress),
            (15, 0) => Some(Self::BytecodeReadCycle),
            (16, 0) => Some(Self::RamRaProduct),
            (17, 0) => Some(Self::BitsReduction),
            (18, 0) => Some(Self::ImageInitEval),
            (21, 0) => Some(Self::LinkCycleInc),
            (23, 0) => Some(Self::LinkCycleGf),
            (RETIRED_LINK_CYCLE_CL, 0) => Some(Self::LinkCycleCl),
            (25, 0) => Some(Self::LinkCycleKeccak),
            (26, 0) => Some(Self::ChunkMirror),
            (27, 0) => Some(Self::BitzBridge),
            (28, 0) => Some(Self::RegistersReadReflected),
            (29, 0) => Some(Self::RegistersValReflected),
            _ => None,
        }
    }
}
