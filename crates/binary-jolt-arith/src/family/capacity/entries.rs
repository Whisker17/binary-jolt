use super::{check_capacity, CapacityError};
use crate::family::dyadic_tiles::DyadicTiledTable;
use crate::integer::MOpcode;
use crate::keccak::KeccakPartition;
use crate::straddle::{Family, Pair};
use crate::{AccessKind, FamilyKind, Mode};
use binary_jolt_isa::BigintFlavour;
use std::slice::Iter;

/// Global wire order is independent of the configured families.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordType {
    GfMultiply(u8),
    Keccak(KeccakPartition),
    CarrylessMultiply(u8),
    StraddleLoad(u8),
    StraddleStore(u8),
    M(MOpcode),
    Bigint(BigintFlavour),
}

const _: () = {
    assert!(MOpcode::ALL.len() == 13);
    assert!(BigintFlavour::COUNT == 10);
};

#[expect(
    clippy::indexing_slicing,
    reason = "the compiler checks every catalogue index during constant evaluation"
)]
const STRADDLE_ORDINALS: [[Option<u8>; 8]; AccessKind::ALL.len()] = {
    let mut table = [[None; 8]; AccessKind::ALL.len()];
    let mut ordinal = 0;
    let mut families = Family::ALL.as_slice();
    while let [family, rest @ ..] = families {
        let mut pairs = family.pairs();
        while let [pair, tail @ ..] = pairs {
            let slot = &mut table[pair.kind.index()][pair.offset as usize];
            assert!(slot.is_none());
            *slot = Some(ordinal);
            ordinal += 1;
            pairs = tail;
        }
        families = rest;
    }
    assert!(ordinal as usize == RecordType::STRADDLE_CLASSES);
    table
};

impl RecordType {
    pub const COUNT: usize = 68;
    pub const BINARY_CLASSES: usize = 3;
    pub const LOAD_CLASSES: usize = Family::StraddleLoad.pairs().len();
    pub const STRADDLE_CLASSES: usize = Self::LOAD_CLASSES + Family::StraddleStore.pairs().len();

    pub fn binary(mode: Mode) -> Option<Self> {
        match mode {
            Mode::Gf(i) if usize::from(i) < Self::BINARY_CLASSES => Some(Self::GfMultiply(i)),
            Mode::Cl(i) if usize::from(i) < Self::BINARY_CLASSES => {
                Some(Self::CarrylessMultiply(i))
            }
            Mode::Gf(_) | Mode::Cl(_) | Mode::Mul(_) => None,
        }
    }

    /// Load pairs precede store pairs in the scout and replay counter arrays.
    pub fn straddle_ordinal(pair: Pair) -> Option<usize> {
        let row = STRADDLE_ORDINALS.get(pair.kind.index())?;
        row.get(usize::from(pair.offset))?.map(usize::from)
    }

    pub fn straddle(pair: Pair) -> Option<Self> {
        Self::straddle_ordinal(pair).and_then(Self::from_straddle_index)
    }

    pub fn from_straddle_index(index: usize) -> Option<Self> {
        if index < Self::LOAD_CLASSES {
            Some(Self::StraddleLoad(index as u8))
        } else if index < Self::STRADDLE_CLASSES {
            Some(Self::StraddleStore((index - Self::LOAD_CLASSES) as u8))
        } else {
            None
        }
    }

    pub fn straddle_index(self) -> Option<usize> {
        match self {
            Self::StraddleLoad(i) if usize::from(i) < Self::LOAD_CLASSES => Some(usize::from(i)),
            Self::StraddleStore(i) if usize::from(i) < Family::StraddleStore.pairs().len() => {
                Some(Self::LOAD_CLASSES + usize::from(i))
            }
            Self::GfMultiply(_)
            | Self::Keccak(_)
            | Self::CarrylessMultiply(_)
            | Self::StraddleLoad(_)
            | Self::StraddleStore(_)
            | Self::M(_)
            | Self::Bigint(_) => None,
        }
    }

    /// Only Keccak uses committed operation bits.
    pub const fn has_count(self) -> bool {
        !matches!(self, Self::Keccak(_))
    }

    pub const fn id(self) -> u8 {
        match self {
            Self::GfMultiply(0) => 0,
            Self::Keccak(KeccakPartition::Short) => 1,
            Self::Keccak(KeccakPartition::Sponge) => 2,
            Self::CarrylessMultiply(0) => 3,
            Self::StraddleLoad(0) => 4,
            Self::StraddleStore(0) => 5,
            Self::GfMultiply(i @ 1..=2) => 28 + i,
            Self::CarrylessMultiply(i @ 1..=2) => 30 + i,
            Self::StraddleLoad(i @ 1..=25) => 32 + i,
            Self::StraddleStore(i @ 1..=10) => 57 + i,
            Self::M(op) => 6 + op as u8,
            Self::Bigint(flavour) => 19 + flavour.index(),
            Self::GfMultiply(_)
            | Self::CarrylessMultiply(_)
            | Self::StraddleLoad(_)
            | Self::StraddleStore(_) => u8::MAX,
        }
    }

    pub fn from_id(id: u8) -> Option<Self> {
        Some(match id {
            0 => Self::GfMultiply(0),
            1 => Self::Keccak(KeccakPartition::Short),
            2 => Self::Keccak(KeccakPartition::Sponge),
            3 => Self::CarrylessMultiply(0),
            4 => Self::StraddleLoad(0),
            5 => Self::StraddleStore(0),
            29..=30 => Self::GfMultiply(id - 28),
            31..=32 => Self::CarrylessMultiply(id - 30),
            33..=57 => Self::StraddleLoad(id - 32),
            58..=67 => Self::StraddleStore(id - 57),
            6..=18 => Self::M(*MOpcode::ALL.get(usize::from(id - 6))?),
            19..=28 => Self::Bigint(BigintFlavour::from_index(id - 19)?),
            _ => return None,
        })
    }

    pub const fn family(self) -> FamilyKind {
        match self {
            Self::GfMultiply(_) => FamilyKind::GfMultiply,
            Self::Keccak(_) => FamilyKind::Keccak,
            Self::CarrylessMultiply(_) => FamilyKind::CarrylessMultiply,
            Self::StraddleLoad(_) => FamilyKind::StraddleLoad,
            Self::StraddleStore(_) => FamilyKind::StraddleStore,
            Self::M(_) => FamilyKind::IntegerM,
            Self::Bigint(_) => FamilyKind::Bigint,
        }
    }

    pub const fn is_integer(self) -> bool {
        matches!(self, Self::M(_) | Self::Bigint(_))
    }
}

/// A present type. A zero live count still binds the class capacity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecordEntry {
    ty: RecordType,
    capacity: u32,
    count: Option<u32>,
}

impl RecordEntry {
    pub fn new(ty: RecordType, capacity: u32, count: Option<u32>) -> Result<Self, CapacityError> {
        if ty.id() == u8::MAX {
            return Err(CapacityError::InvalidGeometry);
        }
        if ty.has_count() != count.is_some() {
            return Err(CapacityError::CountKind);
        }
        check_capacity(capacity, count.unwrap_or(0))?;
        Ok(Self {
            ty,
            capacity,
            count,
        })
    }

    pub fn ty(self) -> RecordType {
        self.ty
    }
    pub fn capacity(self) -> u32 {
        self.capacity
    }
    pub fn count(self) -> Option<u32> {
        self.count
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RecordEntries(Vec<RecordEntry>);

impl<'a> IntoIterator for &'a RecordEntries {
    type Item = &'a RecordEntry;
    type IntoIter = Iter<'a, RecordEntry>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl RecordEntries {
    pub fn new(entries: impl IntoIterator<Item = RecordEntry>) -> Result<Self, CapacityError> {
        let mut checked = Self::default();
        for entry in entries {
            if checked
                .0
                .last()
                .is_some_and(|prev| prev.ty.id() >= entry.ty.id())
            {
                return Err(CapacityError::Order);
            }
            checked.0.push(entry);
        }
        Ok(checked)
    }

    pub fn iter(&self) -> Iter<'_, RecordEntry> {
        self.0.iter()
    }

    pub fn get(&self, ty: RecordType) -> Option<&RecordEntry> {
        self.0
            .binary_search_by_key(&ty.id(), |e| e.ty.id())
            .ok()
            .and_then(|i| self.0.get(i))
    }

    /// Capacities of public classes add to the family's reservation.
    pub fn family_capacity(&self, family: FamilyKind) -> u64 {
        self.iter()
            .filter(|entry| entry.ty.family() == family)
            .map(|entry| u64::from(entry.capacity))
            .sum()
    }

    /// Omitted classes contribute no tiles. Wire order within each family
    /// is the catalogue order, including the first class at its original ID.
    pub fn class_tiles(
        &self,
        family: FamilyKind,
    ) -> Result<DyadicTiledTable<RecordType>, CapacityError> {
        if !matches!(
            family,
            FamilyKind::GfMultiply
                | FamilyKind::CarrylessMultiply
                | FamilyKind::StraddleLoad
                | FamilyKind::StraddleStore
                | FamilyKind::IntegerM
        ) {
            return Err(CapacityError::CountKind);
        }
        let (order, counts): (Vec<_>, Vec<_>) = self
            .iter()
            .filter(|entry| entry.ty.family() == family)
            .filter_map(|entry| Some((entry.ty, entry.count?)))
            .unzip();
        DyadicTiledTable::from_counts(&order, &counts).map_err(|_| CapacityError::InvalidGeometry)
    }

    pub fn statement_words(&self) -> StatementWords<'_> {
        StatementWords {
            entries: self.iter(),
            pending: Some(self.0.len() as u64),
        }
    }
}

/// Transcript words in absorption order, serialized little endian by the caller.
pub struct StatementWords<'a> {
    entries: Iter<'a, RecordEntry>,
    pending: Option<u64>,
}

impl Iterator for StatementWords<'_> {
    type Item = u64;

    fn next(&mut self) -> Option<u64> {
        if let Some(word) = self.pending.take() {
            return Some(word);
        }
        let entry = self.entries.next()?;
        self.pending = entry.count.map(u64::from);
        Some(u64::from(entry.ty.id()) | (u64::from(entry.capacity) << 8))
    }
}

// keep: (c) every access, including a load to x0, uses the scout's catalogue ordinal
#[test]
fn straddle_ordinals_match_the_catalogue() {
    use crate::straddle::straddles;

    for (index, &pair) in Family::ALL.into_iter().flat_map(Family::pairs).enumerate() {
        assert_eq!(RecordType::straddle_ordinal(pair), Some(index));
        assert_eq!(
            RecordType::straddle(pair),
            RecordType::from_straddle_index(index)
        );
    }
    for kind in AccessKind::ALL {
        for offset in 0..=u8::MAX {
            let pair = Pair { kind, offset };
            assert_eq!(
                RecordType::straddle(pair).is_some(),
                straddles(kind, offset)
            );
        }
    }
}
