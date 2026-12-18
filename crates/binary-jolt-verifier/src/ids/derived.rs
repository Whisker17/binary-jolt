use super::{
    BytecodeAddressDerived, BytecodeCycleDerived, ChunkMirrorDerived, RamRaProductDerived, Router,
    RouterShortDerived,
};
use serde::{Deserialize, Serialize};

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
/// Public derived terms scoped to a relation; composite decoding enforces their syntactic domains.
pub enum DerivedId {
    /// Terms scoped to the `SpartanOuter` relation instance; wrapped enums define their accepted tags and payloads.
    SpartanOuter(OuterDerived),
    /// Terms scoped to the `RouterShort` relation instance; wrapped enums define their accepted tags and payloads.
    RouterShort(RouterShortDerived),
    /// Terms scoped to the `RouterCycle` relation instance; wrapped enums define their accepted tags and payloads.
    RouterCycle(Router, RouterCycleDerived),
    /// Terms scoped to the `RegistersReadChecking` relation instance; wrapped enums define their accepted tags and payloads.
    RegistersReadChecking(ReadCheckingDerived),
    /// Terms scoped to the `RamReadChecking` relation instance; wrapped enums define their accepted tags and payloads.
    RamReadChecking(ReadCheckingDerived),
    /// Terms scoped to the `RamOutputCheck` relation instance; wrapped enums define their accepted tags and payloads.
    RamOutputCheck(OutputCheckDerived),
    /// Terms scoped to the `RegistersValEvaluation` relation instance; wrapped enums define their accepted tags and payloads.
    RegistersValEvaluation(ValEvaluationDerived),
    /// Terms scoped to the `RamValEvaluation` relation instance; wrapped enums define their accepted tags and payloads.
    RamValEvaluation(RamValEvaluationDerived),
    /// Terms scoped to the `BytecodeReadAddress` relation instance; wrapped enums define their accepted tags and payloads.
    BytecodeReadAddress(BytecodeAddressDerived),
    /// Terms scoped to the `BytecodeReadCycle` relation instance; wrapped enums define their accepted tags and payloads.
    BytecodeReadCycle(BytecodeCycleDerived),
    /// Terms scoped to the `RamRaProduct` relation instance; wrapped enums define their accepted tags and payloads.
    RamRaProduct(RamRaProductDerived),
    /// Terms scoped to the `BitsReduction` relation instance; wrapped enums define their accepted tags and payloads.
    BitsReduction(BitsReductionDerived),
    /// Image carry and word weights scoped to relation 18.
    ImageInitEval(ImageInitDerived),
    /// Mirror input, cycle equality and chunk weights scoped to relation 26.
    ChunkMirror(ChunkMirrorDerived),
    /// The pair family's advice-code constants, scoped to relation 23.
    LinkCycleGf(LinkDerived),
    /// The carry-less family's advice-code constants, scoped to relation 24.
    LinkCycleCl(LinkDerived),
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
/// A binary family's public link factors, with tag 0.
pub enum LinkDerived {
    /// Tag 0: `ĉ_f(r_bit)`, the bit polynomial of flavour `f`'s advice code at
    /// the link's word-bit point, payload `f < 3`.
    Code(u8),
}

impl LinkDerived {
    pub(super) fn parts(self) -> (u64, u64) {
        match self {
            Self::Code(f) => (0, u64::from(f)),
        }
    }
    pub(super) fn decode(tag: u64, payload: u64) -> Option<Self> {
        match (tag, payload) {
            (0, payload) if payload < 3 => Some(Self::Code(u8::try_from(payload).ok()?)),
            _ => None,
        }
    }
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
/// The outer equality weight, with tag 0 and no payload.
pub enum OuterDerived {
    /// Tag 0, with zero payload in external composites.
    EqTau,
}

impl OuterDerived {
    pub(super) fn parts(self) -> (u64, u64) {
        match self {
            Self::EqTau => (0, 0),
        }
    }
    pub(super) fn decode(tag: u64, payload: u64) -> Option<Self> {
        match (tag, payload) {
            (0, 0) => Some(Self::EqTau),
            _ => None,
        }
    }
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
/// Cycle equality, source-word weights and scalar source weights.
pub enum RouterCycleDerived {
    /// Tag 0, with zero payload in external composites.
    EqCycle,
    /// Weight of source word `n`, payload in `0..8`.
    WordWeight(usize),
    /// Tag 2, with zero payload in external composites.
    OneWeight,
    /// Tag 3, the Variant source weight for straddle family 0 or 1.
    CountWeight(usize),
}

impl RouterCycleDerived {
    pub(super) fn parts(self) -> (u64, u64) {
        match self {
            Self::EqCycle => (0, 0),
            Self::WordWeight(payload) => (1, payload as u64),
            Self::OneWeight => (2, 0),
            Self::CountWeight(family) => (3, family as u64),
        }
    }
    pub(super) fn decode(router: Router, tag: u64, payload: u64) -> Option<Self> {
        match (tag, payload) {
            (0, 0) => Some(Self::EqCycle),
            (1, payload) if payload < 8 => Some(Self::WordWeight(usize::try_from(payload).ok()?)),
            (2, 0) => Some(Self::OneWeight),
            (3, family) if router == Router::Variant && family < 2 => {
                Some(Self::CountWeight(family as usize))
            }
            _ => None,
        }
    }
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
/// Cycle equality and first-source domain terms, with tags 0 and 1 and no payload.
/// Tags 2 and 3 carry the port terms of batch
/// `memory.read`; relation 10 alone admits them.
pub enum ReadCheckingDerived {
    /// Tag 0, with zero payload in external composites.
    EqCycle,
    /// Zero extension of the architectural first-source selector.
    Rs1Domain,
    /// Tag 2: `z_port = Σ_c γ_c z_c`, the folded virtual RAM reads.
    PortTargets,
    /// Tag 3: `γ eq(q,k) C(k)`, the protected port-write weight.
    PortProtect,
}

impl ReadCheckingDerived {
    pub(super) fn parts(self) -> (u64, u64) {
        match self {
            Self::EqCycle => (0, 0),
            Self::Rs1Domain => (1, 0),
            Self::PortTargets => (2, 0),
            Self::PortProtect => (3, 0),
        }
    }
    pub(super) fn decode(tag: u64, payload: u64) -> Option<Self> {
        match (tag, payload) {
            (0, 0) => Some(Self::EqCycle),
            (1, 0) => Some(Self::Rs1Domain),
            (2, 0) => Some(Self::PortTargets),
            (3, 0) => Some(Self::PortProtect),
            _ => None,
        }
    }
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
/// Output equality, I/O mask and public-value terms, with tags 0 through 2 and no payload.
pub enum OutputCheckDerived {
    /// Tag 0, with zero payload in external composites.
    EqTau,
    /// Tag 1, with zero payload in external composites.
    IoMask,
    /// Tag 2, with zero payload in external composites.
    ValIo,
}

impl OutputCheckDerived {
    pub(super) fn parts(self) -> (u64, u64) {
        match self {
            Self::EqTau => (0, 0),
            Self::IoMask => (1, 0),
            Self::ValIo => (2, 0),
        }
    }
    pub(super) fn decode(tag: u64, payload: u64) -> Option<Self> {
        match (tag, payload) {
            (0, 0) => Some(Self::EqTau),
            (1, 0) => Some(Self::IoMask),
            (2, 0) => Some(Self::ValIo),
            _ => None,
        }
    }
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
/// The order weight and the public register endpoints, with tags 0 through 2
/// and no payload.
pub enum ValEvaluationDerived {
    /// Tag 0, with zero payload in external composites.
    Lt,
    /// Tag 1: the registers before the first cycle, `Initial` in both
    /// identities; zero in Single mode.
    RegistersInitial,
    /// Tag 2: the registers after the last cycle, `Final` in the final
    /// identity; zero in Single mode.
    RegistersFinal,
}

impl ValEvaluationDerived {
    pub(super) fn parts(self) -> (u64, u64) {
        match self {
            Self::Lt => (0, 0),
            Self::RegistersInitial => (1, 0),
            Self::RegistersFinal => (2, 0),
        }
    }
    pub(super) fn decode(tag: u64, payload: u64) -> Option<Self> {
        match (tag, payload) {
            (0, 0) => Some(Self::Lt),
            (1, 0) => Some(Self::RegistersInitial),
            (2, 0) => Some(Self::RegistersFinal),
            _ => None,
        }
    }
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
/// Image carry equality and per-column word weights.
pub enum ImageInitDerived {
    /// Tag 0, with zero payload.
    ShiftEq,
    /// Tag 1, with column payload below 256.
    WordWeight(usize),
}

impl ImageInitDerived {
    pub(super) fn parts(self) -> (u64, u64) {
        match self {
            Self::ShiftEq => (0, 0),
            Self::WordWeight(column) => (1, column as u64),
        }
    }
    pub(super) fn decode(tag: u64, payload: u64) -> Option<Self> {
        match (tag, payload) {
            (0, 0) => Some(Self::ShiftEq),
            (1, 0..256) => Some(Self::WordWeight(usize::try_from(payload).ok()?)),
            _ => None,
        }
    }
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
/// Position-zero and bit-column reduction terms.
pub enum BitsReductionDerived {
    /// Position digit payload in `0..2`.
    PosZero(usize),
    /// Bit-table column payload in `0..512`.
    ColumnWeight(usize),
    StraddleColumns,
}

impl BitsReductionDerived {
    pub(super) fn parts(self) -> (u64, u64) {
        match self {
            Self::PosZero(payload) => (0, payload as u64),
            Self::ColumnWeight(payload) => (1, payload as u64),
            Self::StraddleColumns => (2, 0),
        }
    }
    pub(super) fn decode(tag: u64, payload: u64) -> Option<Self> {
        match (tag, payload) {
            (0, payload) if payload < 2 => Some(Self::PosZero(usize::try_from(payload).ok()?)),
            (1, payload) if payload < 512 => {
                Some(Self::ColumnWeight(usize::try_from(payload).ok()?))
            }
            (2, 0) => Some(Self::StraddleColumns),
            _ => None,
        }
    }
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
/// The RAM order weight, the public RAM endpoints and the protection terms.
pub enum RamValEvaluationDerived {
    /// Tag 0, with zero payload.
    Lt,
    /// Tag 1: the input-word part of the initial RAM; `RamInitialImage` is
    /// the rest.
    RamInitialInput,
    /// Tag 2: the initial RAM of a chunk with an incoming continuation, the
    /// incoming snapshot after zero extension.
    RamInitialSnapshot,
    /// Tag 3: the final RAM of a chunk with an outgoing continuation, the
    /// outgoing snapshot after zero extension.
    RamFinalSnapshot,
    /// Tag 4, the protection coefficient times the public mask at the RAM point.
    ProtectionWeight,
    /// Tag 5, equality with the read-check cycle point.
    EqReadCycle,
}
