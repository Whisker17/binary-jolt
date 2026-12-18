use super::RouterShortChallenge;
use serde::{Deserialize, Serialize};

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
/// Relation-scoped scalar challenges; composites admit only each listed challenge tag and a zero payload.
pub enum ChallengeId {
    /// The lane coefficients of `RouterShort` over the one-lane relation.
    RouterShort(RouterShortChallenge),
    /// Scalar challenges scoped to `RegistersReadChecking`; the wrapped enum defines the accepted zero-payload tags.
    RegistersReadChecking(RegistersReadChallenge),
    /// Scalar challenges scoped to `RamValEvaluation`; the wrapped enum defines the accepted zero-payload tags.
    RamValEvaluation(RamValChallenge),
    /// Scalar challenges scoped to `BytecodeReadAddress`; the wrapped enum defines the accepted zero-payload tags.
    BytecodeReadAddress(BytecodeChallenge),
    /// Scalar challenges scoped to `RamRaProduct`; the wrapped enum defines the accepted zero-payload tags.
    RamRaProduct(RamRaChallenge),
    /// Scalar challenges scoped to `BitsReduction`; the wrapped enum defines the accepted zero-payload tags.
    BitsReduction(BitsReductionChallenge),
    /// Register boundary coefficients, present only for outgoing continuations.
    RegistersValEvaluation(RegistersValChallenge),
    LinkCycleGf(LinkChallenge),
    LinkCycleCl(LinkChallenge),
    LinkCycleKeccak(u8),
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
/// The five link coefficients shared by binary families, then the three Xgf128 high-half weights.
pub enum LinkChallenge {
    /// Tag 0: `α_1`, the weight of `Rs1Value`.
    Rs1,
    /// Tag 1: `α_2`, the weight of `Rs2Value`.
    Rs2,
    /// Tag 2: `α_3`, the weight of `RdPreValue + Inc`.
    Out,
    /// Tag 3: `α_lane`, the weight of the `Advice` lane.
    Lane,
    /// Tag 4: `α_code`, the weight of the advice-code check `Imm + ĉ_f·Advice`.
    Code,
    A1,
    B1,
    E,
}

impl LinkChallenge {
    pub(super) fn parts(self) -> (u64, u64) {
        match self {
            Self::Rs1 => (0, 0),
            Self::Rs2 => (1, 0),
            Self::Out => (2, 0),
            Self::Lane => (3, 0),
            Self::Code => (4, 0),
            Self::A1 => (5, 0),
            Self::B1 => (6, 0),
            Self::E => (7, 0),
        }
    }
    pub(super) fn decode(tag: u64, payload: u64) -> Option<Self> {
        match (tag, payload) {
            (0, 0) => Some(Self::Rs1),
            (1, 0) => Some(Self::Rs2),
            (2, 0) => Some(Self::Out),
            (3, 0) => Some(Self::Lane),
            (4, 0) => Some(Self::Code),
            (5, 0) => Some(Self::A1),
            (6, 0) => Some(Self::B1),
            (7, 0) => Some(Self::E),
            _ => None,
        }
    }
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
/// Register-operand fold coefficients, with tags 0 through 5 and no payload.
pub enum RegistersReadChallenge {
    /// Tag 0, with zero payload in external composites.
    Rs1,
    /// Tag 1, with zero payload in external composites.
    Rs2,
    /// Tag 2, with zero payload in external composites.
    Rd,
    Rs1Hi,
    Rs2Hi,
    RdHi,
}

impl RegistersReadChallenge {
    pub(super) fn parts(self) -> (u64, u64) {
        match self {
            Self::Rs1 => (0, 0),
            Self::Rs2 => (1, 0),
            Self::Rd => (2, 0),
            Self::Rs1Hi => (3, 0),
            Self::Rs2Hi => (4, 0),
            Self::RdHi => (5, 0),
        }
    }
    pub(super) fn decode(tag: u64, payload: u64) -> Option<Self> {
        match (tag, payload) {
            (0, 0) => Some(Self::Rs1),
            (1, 0) => Some(Self::Rs2),
            (2, 0) => Some(Self::Rd),
            (3, 0) => Some(Self::Rs1Hi),
            (4, 0) => Some(Self::Rs2Hi),
            (5, 0) => Some(Self::RdHi),
            _ => None,
        }
    }
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
/// Current and final RAM value fold coefficients, with tags 0 and 1 and no payload.
pub enum RamValChallenge {
    /// Tag 0, with zero payload in external composites.
    Val,
    /// Tag 1, with zero payload in external composites.
    Final,
}

impl RamValChallenge {
    pub(super) fn parts(self) -> (u64, u64) {
        match self {
            Self::Val => (0, 0),
            Self::Final => (1, 0),
        }
    }
    pub(super) fn decode(tag: u64, payload: u64) -> Option<Self> {
        match (tag, payload) {
            (0, 0) => Some(Self::Val),
            (1, 0) => Some(Self::Final),
            _ => None,
        }
    }
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
/// Register pre-state and final-state batching coefficients.
pub enum RegistersValChallenge {
    Val,
    Final,
}

impl RegistersValChallenge {
    pub(super) fn parts(self) -> (u64, u64) {
        match self {
            Self::Val => (0, 0),
            Self::Final => (1, 0),
        }
    }
    pub(super) fn decode(tag: u64, payload: u64) -> Option<Self> {
        match (tag, payload) {
            (0, 0) => Some(Self::Val),
            (1, 0) => Some(Self::Final),
            _ => None,
        }
    }
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
/// Bytecode-check fold coefficients, with tags 0 through 16 and no payload, then
/// the configuration's consumer coefficients from tag 17 and the capture
/// coefficient.
pub enum BytecodeChallenge {
    /// Tag 0, with zero payload in external composites.
    Imm,
    /// Tag 1, with zero payload in external composites.
    FallThroughPC,
    /// Tag 2, with zero payload in external composites.
    PCPlusImm,
    /// Tag 3, with zero payload in external composites.
    PC,
    /// Tag 4, with zero payload in external composites.
    Variant,
    /// Tag 5, with zero payload in external composites.
    ShiftKind,
    /// Tag 6, with zero payload in external composites.
    AccessKind,
    /// Tag 7, with zero payload in external composites.
    KeyKind,
    /// Tag 8, with zero payload in external composites.
    Branch,
    /// Tag 9, with zero payload in external composites.
    Rs1Ra,
    /// Tag 10, with zero payload in external composites.
    Rs2Ra,
    /// Tag 11, with zero payload in external composites.
    RdWaRead,
    /// Tag 12, with zero payload in external composites.
    RdWaWrite,
    /// Tag 13, with zero payload in external composites.
    Store,
    /// Tag 14, with zero payload in external composites.
    Entry,
    /// Tag 15, with zero payload in external composites.
    Next,
    /// Tag 16, with zero payload in external composites.
    Kappa,
    /// The consumer claim with this tag, 17 plus its position among the
    /// configuration's consumers, with zero payload.
    Consumer(u8),
    /// Tag 64, above every consumer tag, with zero payload: the
    /// misaligned-access capture consumer, which has no static lane.
    Capture,
}

impl BytecodeChallenge {
    pub(super) fn parts(self) -> (u64, u64) {
        match self {
            Self::Imm => (0, 0),
            Self::FallThroughPC => (1, 0),
            Self::PCPlusImm => (2, 0),
            Self::PC => (3, 0),
            Self::Variant => (4, 0),
            Self::ShiftKind => (5, 0),
            Self::AccessKind => (6, 0),
            Self::KeyKind => (7, 0),
            Self::Branch => (8, 0),
            Self::Rs1Ra => (9, 0),
            Self::Rs2Ra => (10, 0),
            Self::RdWaRead => (11, 0),
            Self::RdWaWrite => (12, 0),
            Self::Store => (13, 0),
            Self::Entry => (14, 0),
            Self::Next => (15, 0),
            Self::Kappa => (16, 0),
            Self::Consumer(tag) => (u64::from(tag), 0),
            Self::Capture => (64, 0),
        }
    }
    pub(super) fn decode(tag: u64, payload: u64) -> Option<Self> {
        match (tag, payload) {
            (0, 0) => Some(Self::Imm),
            (1, 0) => Some(Self::FallThroughPC),
            (2, 0) => Some(Self::PCPlusImm),
            (3, 0) => Some(Self::PC),
            (4, 0) => Some(Self::Variant),
            (5, 0) => Some(Self::ShiftKind),
            (6, 0) => Some(Self::AccessKind),
            (7, 0) => Some(Self::KeyKind),
            (8, 0) => Some(Self::Branch),
            (9, 0) => Some(Self::Rs1Ra),
            (10, 0) => Some(Self::Rs2Ra),
            (11, 0) => Some(Self::RdWaRead),
            (12, 0) => Some(Self::RdWaWrite),
            (13, 0) => Some(Self::Store),
            (14, 0) => Some(Self::Entry),
            (15, 0) => Some(Self::Next),
            (16, 0) => Some(Self::Kappa),
            (17..=63, 0) => u8::try_from(tag).ok().map(Self::Consumer),
            (64, 0) => Some(Self::Capture),
            _ => None,
        }
    }
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
/// RAM-selector read and value fold coefficients, with tags 0 and 1 and no payload.
pub enum RamRaChallenge {
    /// Tag 0, with zero payload in external composites.
    Read,
    /// Tag 1, with zero payload in external composites.
    Val,
}

impl RamRaChallenge {
    pub(super) fn parts(self) -> (u64, u64) {
        match self {
            Self::Read => (0, 0),
            Self::Val => (1, 0),
        }
    }
    pub(super) fn decode(tag: u64, payload: u64) -> Option<Self> {
        match (tag, payload) {
            (0, 0) => Some(Self::Read),
            (1, 0) => Some(Self::Val),
            _ => None,
        }
    }
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
/// The committed-functional fold coefficients, with tags 1 through 7 and no payload; tag 0 is retired.
pub enum BitsReductionChallenge {
    /// Tag 1, with zero payload in external composites.
    VariantBits,
    /// Tag 2, with zero payload in external composites.
    PosRa0,
    /// Tag 3, with zero payload in external composites.
    PosRa1,
    /// Tag 4, with zero payload in external composites.
    ShouldBranch,
    /// Tag 5, with zero payload in external composites.
    Inc,
    /// Tag 6: `c.IncLink`, present when a family owns `inc_link`.
    IncLink,
    /// Tag 7: `c.Bridge`, present when a BitZ bridge reads bit-table columns.
    Bridge,
}

impl BitsReductionChallenge {
    pub(super) fn parts(self) -> (u64, u64) {
        match self {
            Self::VariantBits => (1, 0),
            Self::PosRa0 => (2, 0),
            Self::PosRa1 => (3, 0),
            Self::ShouldBranch => (4, 0),
            Self::Inc => (5, 0),
            Self::IncLink => (6, 0),
            Self::Bridge => (7, 0),
        }
    }
    pub(super) fn decode(tag: u64, payload: u64) -> Option<Self> {
        match (tag, payload) {
            (1, 0) => Some(Self::VariantBits),
            (2, 0) => Some(Self::PosRa0),
            (3, 0) => Some(Self::PosRa1),
            (4, 0) => Some(Self::ShouldBranch),
            (5, 0) => Some(Self::Inc),
            (6, 0) => Some(Self::IncLink),
            (7, 0) => Some(Self::Bridge),
            _ => None,
        }
    }
}
