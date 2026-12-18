use super::{RelationId, Router};
use serde::{Deserialize, Serialize};

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
/// Functionals of the committed bit table, with tags 1 through 7; tag 0 is retired and only
/// `Column` has an integer payload.
pub enum CommittedPolynomial {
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
    /// Bit-table column payload in `0..512`; composite decoding rejects larger indices.
    Column(usize),
    /// Tag 7: the BitZ bridge's combination of bit-table columns at `r_3`,
    /// whose sparse support its coefficients fix.
    BridgeColumns,
}

impl CommittedPolynomial {
    pub(super) fn parts(self) -> (u64, u64) {
        match self {
            Self::VariantBits => (1, 0),
            Self::PosRa0 => (2, 0),
            Self::PosRa1 => (3, 0),
            Self::ShouldBranch => (4, 0),
            Self::Inc => (5, 0),
            Self::Column(payload) => (6, payload as u64),
            Self::BridgeColumns => (7, 0),
        }
    }
    pub(super) fn decode(tag: u64, payload: u64) -> Option<Self> {
        match (tag, payload) {
            (1, 0) => Some(Self::VariantBits),
            (2, 0) => Some(Self::PosRa0),
            (3, 0) => Some(Self::PosRa1),
            (4, 0) => Some(Self::ShouldBranch),
            (5, 0) => Some(Self::Inc),
            (6, payload) if payload < 512 => Some(Self::Column(usize::try_from(payload).ok()?)),
            (7, 0) => Some(Self::BridgeColumns),
            _ => None,
        }
    }
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
/// Replay, routing, image, lane and link functionals, tags 0 through 48; tags 3, 38 and 42 are retired.
pub enum VirtualPolynomial {
    /// Tag 0, with zero payload in external composites.
    Az,
    /// Tag 1, with zero payload in external composites.
    Bz,
    /// Tag 2, with zero payload in external composites.
    Cz,
    /// Fold payload selecting one of the five router tables.
    RouterFold(Router),
    /// Tag 5, with zero payload in external composites.
    Rs1Value,
    /// Tag 6, with zero payload in external composites.
    Rs2Value,
    /// Tag 7, with zero payload in external composites.
    RdPreValue,
    /// Tag 8, with zero payload in external composites.
    RamReadValue,
    /// Tag 9, with zero payload in external composites.
    NextPC,
    /// Tag 10, with zero payload in external composites.
    PC,
    /// Tag 11, with zero payload in external composites.
    Imm,
    /// Tag 12, with zero payload in external composites.
    FallThroughPC,
    /// Tag 13, with zero payload in external composites.
    PCPlusImm,
    /// Tag 14, with zero payload in external composites.
    Variant,
    /// Tag 15, with zero payload in external composites.
    ShiftKind,
    /// Tag 16, with zero payload in external composites.
    AccessKind,
    /// Tag 17, with zero payload in external composites.
    KeyKind,
    /// Tag 18, with zero payload in external composites.
    Branch,
    /// Tag 19, with zero payload in external composites.
    Store,
    /// Tag 20, with zero payload in external composites.
    Rs1Ra,
    /// Tag 21, with zero payload in external composites.
    Rs2Ra,
    /// Tag 22, with zero payload in external composites.
    RdWa,
    /// Tag 23, with zero payload in external composites.
    RegistersVal,
    /// Tag 24, with zero payload in external composites.
    RamVal,
    /// Tag 25: the RAM after the last cycle, `Final` in RAM's final identity.
    RamFinal,
    /// Tag 26, with zero payload in external composites.
    RamRa,
    /// Tag 27, with zero payload in external composites.
    BytecodeAddressClaim,
    /// Bytecode digit chunk payload in `0..12`, independent of the chosen layout.
    BytecodeRaChunk(usize),
    /// RAM digit chunk payload in `0..16`, independent of the chosen layout.
    RamRaChunk(usize),
    /// Tag 30: the program-image part of the initial RAM; `RamInitialInput`
    /// is the rest.
    RamInitialImage,
    /// Static exit indicator, present in configurations with an Exit lane.
    Exit,
    /// Combined delayed capture-source lift, present with zicclsm.
    Capture,
    /// Tag 33: the normalized RAM address lifted at the bit point, projected
    /// from the RAM chunk and position indicators, present with zicclsm.
    RamAddress,
    /// Tag 34: the `ADVICE` selector lane, present with an advice family.
    Advice,
    /// Tag 35: a family's link weight `W_b` in its basis, payload `b < 4`.
    LinkWeight(usize),
    /// Tag 36: a family's record count `Count_P`.
    LinkCount,
    /// Tag 37: a family's link value `z_link_P`, the record table's form.
    LinkTable,
    Tag,
    /// Tag 40: `Chunk_c(a_c, r_6)`, chunk payload in `0..26`.
    MirrorChunk(usize),
    /// Tag 41: `Chunk_c(1 + a_c, r_6)`, chunk payload in `0..26`.
    MirrorFlip(usize),
    /// Tag 43: `RA_P(a_ram,r_4)` of the reading port family at this
    /// payload's position in the RAM port plan's reading list.
    RamPortRa(usize),
    /// Tag 44: `WA_P(a_ram,b,r)` of the writing port family at this payload's
    /// position in the RAM port plan's writing list.
    RamPortWa(usize),
    /// Tag 45: a straddle family count, load then store.
    StraddleCount(usize),
    Rs1HiValue,
    Rs2HiValue,
    RdHiPreValue,
}

impl VirtualPolynomial {
    pub(super) fn parts(self) -> (u64, u64) {
        match self {
            Self::Az => (0, 0),
            Self::Bz => (1, 0),
            Self::Cz => (2, 0),
            Self::RouterFold(payload) => (4, payload.parts().0),
            Self::Rs1Value => (5, 0),
            Self::Rs2Value => (6, 0),
            Self::RdPreValue => (7, 0),
            Self::RamReadValue => (8, 0),
            Self::NextPC => (9, 0),
            Self::PC => (10, 0),
            Self::Imm => (11, 0),
            Self::FallThroughPC => (12, 0),
            Self::PCPlusImm => (13, 0),
            Self::Variant => (14, 0),
            Self::ShiftKind => (15, 0),
            Self::AccessKind => (16, 0),
            Self::KeyKind => (17, 0),
            Self::Branch => (18, 0),
            Self::Store => (19, 0),
            Self::Rs1Ra => (20, 0),
            Self::Rs2Ra => (21, 0),
            Self::RdWa => (22, 0),
            Self::RegistersVal => (23, 0),
            Self::RamVal => (24, 0),
            Self::RamFinal => (25, 0),
            Self::RamRa => (26, 0),
            Self::BytecodeAddressClaim => (27, 0),
            Self::BytecodeRaChunk(payload) => (28, payload as u64),
            Self::RamRaChunk(payload) => (29, payload as u64),
            Self::RamInitialImage => (30, 0),
            Self::Exit => (31, 0),
            Self::Capture => (32, 0),
            Self::RamAddress => (33, 0),
            Self::Advice => (34, 0),
            Self::LinkWeight(payload) => (35, payload as u64),
            Self::LinkCount => (36, 0),
            Self::LinkTable => (37, 0),
            Self::Tag => (39, 0),
            Self::MirrorChunk(payload) => (40, payload as u64),
            Self::MirrorFlip(payload) => (41, payload as u64),
            Self::RamPortRa(payload) => (43, payload as u64),
            Self::RamPortWa(payload) => (44, payload as u64),
            Self::StraddleCount(family) => (45, family as u64),
            Self::Rs1HiValue => (46, 0),
            Self::Rs2HiValue => (47, 0),
            Self::RdHiPreValue => (48, 0),
        }
    }
    pub(super) fn decode(tag: u64, payload: u64) -> Option<Self> {
        match (tag, payload) {
            (0, 0) => Some(Self::Az),
            (1, 0) => Some(Self::Bz),
            (2, 0) => Some(Self::Cz),
            (4, payload) if payload < 5 => Some(Self::RouterFold(Router::decode(payload, 0)?)),
            (5, 0) => Some(Self::Rs1Value),
            (6, 0) => Some(Self::Rs2Value),
            (7, 0) => Some(Self::RdPreValue),
            (8, 0) => Some(Self::RamReadValue),
            (9, 0) => Some(Self::NextPC),
            (10, 0) => Some(Self::PC),
            (11, 0) => Some(Self::Imm),
            (12, 0) => Some(Self::FallThroughPC),
            (13, 0) => Some(Self::PCPlusImm),
            (14, 0) => Some(Self::Variant),
            (15, 0) => Some(Self::ShiftKind),
            (16, 0) => Some(Self::AccessKind),
            (17, 0) => Some(Self::KeyKind),
            (18, 0) => Some(Self::Branch),
            (19, 0) => Some(Self::Store),
            (20, 0) => Some(Self::Rs1Ra),
            (21, 0) => Some(Self::Rs2Ra),
            (22, 0) => Some(Self::RdWa),
            (23, 0) => Some(Self::RegistersVal),
            (24, 0) => Some(Self::RamVal),
            (25, 0) => Some(Self::RamFinal),
            (26, 0) => Some(Self::RamRa),
            (27, 0) => Some(Self::BytecodeAddressClaim),
            (28, payload) if payload < 12 => {
                Some(Self::BytecodeRaChunk(usize::try_from(payload).ok()?))
            }
            (29, payload) if payload < 16 => Some(Self::RamRaChunk(usize::try_from(payload).ok()?)),
            (30, 0) => Some(Self::RamInitialImage),
            (31, 0) => Some(Self::Exit),
            (32, 0) => Some(Self::Capture),
            (33, 0) => Some(Self::RamAddress),
            (34, 0) => Some(Self::Advice),
            (35, payload) if payload < 4 => Some(Self::LinkWeight(usize::try_from(payload).ok()?)),
            (36, 0) => Some(Self::LinkCount),
            (37, 0) => Some(Self::LinkTable),
            // Tags 38 and 42 are retired lane-row selectors, reserved and never decoded.
            (39, 0) => Some(Self::Tag),
            (40, payload) if payload < 26 => {
                Some(Self::MirrorChunk(usize::try_from(payload).ok()?))
            }
            (41, payload) if payload < 26 => Some(Self::MirrorFlip(usize::try_from(payload).ok()?)),
            (43, payload) => Some(Self::RamPortRa(usize::from(u16::try_from(payload).ok()?))),
            (44, payload) => Some(Self::RamPortWa(usize::from(u16::try_from(payload).ok()?))),
            (45, family) if family < 2 => Some(Self::StraddleCount(family as usize)),
            (46, 0) => Some(Self::Rs1HiValue),
            (47, 0) => Some(Self::Rs2HiValue),
            (48, 0) => Some(Self::RdHiPreValue),
            _ => None,
        }
    }
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
/// Column evaluations on the two faces of the static table.
pub enum StaticPolynomial {
    /// Tag 0; column payload below 256.
    BytecodeColumn(usize),
    /// Tag 1; column payload below 256.
    ImageColumn(usize),
}

impl StaticPolynomial {
    pub(super) fn parts(self) -> (u64, u64) {
        match self {
            Self::BytecodeColumn(column) => (0, column as u64),
            Self::ImageColumn(column) => (1, column as u64),
        }
    }
    pub(super) fn decode(tag: u64, payload: u64) -> Option<Self> {
        let column = usize::try_from(payload).ok()?;
        match (tag, payload) {
            (0, 0..256) => Some(Self::BytecodeColumn(column)),
            (1, 0..256) => Some(Self::ImageColumn(column)),
            _ => None,
        }
    }
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
/// Separates virtual, trace-committed and static opening tags with a two-bit kind.
pub enum PolynomialId {
    /// Committed opening kind 1; its tag and payload come from `CommittedPolynomial`.
    Committed(CommittedPolynomial),
    /// Virtual opening kind 0; its tag and payload come from `VirtualPolynomial`.
    Virtual(VirtualPolynomial),
    /// Static opening kind 2.
    Static(StaticPolynomial),
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
/// A polynomial opening scoped to its consumer relation; construction does not validate payloads.
/// Composite decoding checks syntactic domains, while a consumer reports identifiers without a declared cell.
pub struct OpeningId {
    /// The committed or virtual functional whose evaluation is requested.
    pub polynomial: PolynomialId,
    /// The relation that owns the opening cell.
    pub relation: RelationId,
}

impl OpeningId {
    /// Constructs a committed opening without checking whether the relation declares the cell.
    /// `Column` payloads must be below 512 to survive composite decoding.
    pub fn committed(polynomial: CommittedPolynomial, relation: RelationId) -> Self {
        Self {
            polynomial: PolynomialId::Committed(polynomial),
            relation,
        }
    }
    /// Constructs a static opening; composite decoding admits relations 14 and 18.
    pub fn static_polynomial(polynomial: StaticPolynomial, relation: RelationId) -> Self {
        Self {
            polynomial: PolynomialId::Static(polynomial),
            relation,
        }
    }
    /// Constructs a virtual opening without checking whether the relation declares the cell.
    /// Composite decoding bounds router payloads below 5, bytecode chunks below 6 and RAM chunks below 16.
    pub fn virtual_polynomial(polynomial: VirtualPolynomial, relation: RelationId) -> Self {
        Self {
            polynomial: PolynomialId::Virtual(polynomial),
            relation,
        }
    }
}
