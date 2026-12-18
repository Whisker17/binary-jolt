//! P1 logical layout.

use serde::{Deserialize, Serialize};

use binary_jolt_arith::family::capacity::{
    BitPiece, RecordEntries, RecordEntry, RecordType, SlotSpans,
};

use super::catalog::{ClassDescriptor, IntegerClass};
use super::{present_classes, PlanError};

#[cfg(test)]
#[path = "layout_tests/mod.rs"]
mod tests;

/// Which part of a class's records a rectangle holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Part {
    /// All `b_c` logical bits, padded to `2^ceil(log2 b_c)` columns.
    Whole,
    /// The `2^j` columns of set bit j of `b_c` (a split class).
    Bit(u8),
}

/// One rectangle of `size = rows * columns` logical bits at `offset`, a multiple of `size`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Rectangle {
    pub class: IntegerClass,
    pub part: Part,
    pub size: u64,
    pub offset: u64,
}

impl Rectangle {
    /// Whether this piece covers a complete dyadic rank span.
    pub fn is_full_height(&self, log_width: usize, log_capacity: usize) -> bool {
        self.size.is_power_of_two()
            && log_width.checked_add(log_capacity) == Some(self.size.trailing_zeros() as usize)
    }
}

/// The P1 bit cube with `N = 2^log_N`. The per-class layout orders rectangles by decreasing
/// size, then catalogue order. The shared layout has no rectangles.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Layout {
    pub log_N: u8,
    pub rectangles: Vec<Rectangle>,
}

/// A positive declared capacity. Counts can change without replanning.
#[derive(Clone, Copy, Debug)]
pub(super) struct Present {
    pub class: IntegerClass,
    pub cap: u64,
    pub descriptor: ClassDescriptor,
}

impl Present {
    pub(super) fn all(counts: &[u64; IntegerClass::COUNT]) -> Result<Vec<Self>, PlanError> {
        present_classes(IntegerClass::ALL, counts)
            .map(|(class, cap)| Self::new(class, cap))
            .collect()
    }

    fn new(class: IntegerClass, cap: u64) -> Result<Self, PlanError> {
        let _ = cap.checked_next_power_of_two().ok_or(PlanError::Overflow)?;
        Ok(Self {
            class,
            cap,
            descriptor: class.descriptor(),
        })
    }

    pub(super) fn bigint(class: IntegerClass, cap: u64) -> Result<Self, PlanError> {
        Ok(Self {
            class,
            cap,
            descriptor: class.bigint_descriptor().ok_or(PlanError::Catalog(class))?,
        })
    }
}

impl Layout {
    pub(in crate::bitz) fn of_bigint(live: u64) -> Result<Self, PlanError> {
        Self::new(&[Present::bigint(IntegerClass::Secp256k1MulMod, live)?])
    }

    /// P1 for the declared capacities `counts`, indexed in [`IntegerClass::ALL`] order; `None`
    /// when no class is present. The integer PIOP lays out its logical vector with this.
    pub(in crate::bitz) fn of_counts(
        counts: &[u64; IntegerClass::COUNT],
    ) -> Result<Option<Self>, PlanError> {
        let present = Present::all(counts)?;
        if present.is_empty() {
            return Ok(None);
        }
        Self::new(&present).map(Some)
    }

    #[cfg(feature = "fixture-generation")]
    pub fn exhaustive(counts: &[u64; IntegerClass::COUNT]) -> Result<Self, PlanError> {
        Self::new(&Present::all(counts)?)
    }

    pub(super) fn new(present: &[Present]) -> Result<Self, PlanError> {
        let spans = Self::place(present.iter().map(|p| (p.class, p.cap)))?;
        let rectangles = spans
            .pieces()
            .iter()
            .map(Rectangle::from_piece)
            .collect::<Result<_, _>>()?;
        Ok(Self {
            log_N: spans.log_bits().unwrap_or(0) as u8,
            rectangles,
        })
    }

    pub(in crate::bitz) fn record_type(class: IntegerClass) -> Result<RecordType, PlanError> {
        Ok(match class.opcode() {
            Some(op) => RecordType::M(op),
            None => RecordType::Bigint(class.bigint().ok_or(PlanError::Catalog(class))?.flavour()),
        })
    }

    pub(in crate::bitz) fn record_entries(
        classes: impl Iterator<Item = (IntegerClass, u64)>,
    ) -> Result<RecordEntries, PlanError> {
        let mut entries = Vec::with_capacity(classes.size_hint().0);
        for (class, cap) in classes {
            let ty = Self::record_type(class)?;
            let capacity = u32::try_from(cap).map_err(|_| PlanError::Overflow)?;
            entries.push(
                RecordEntry::new(ty, capacity, Some(capacity)).map_err(|_| PlanError::Overflow)?,
            );
        }
        RecordEntries::new(entries).map_err(|_| PlanError::Overflow)
    }

    pub(in crate::bitz) fn place(
        classes: impl Iterator<Item = (IntegerClass, u64)>,
    ) -> Result<SlotSpans, PlanError> {
        Ok(SlotSpans::new(&Self::record_entries(classes)?))
    }
}

impl Rectangle {
    pub(in crate::bitz) fn from_piece(piece: &BitPiece) -> Result<Self, PlanError> {
        let class = match piece.span.class {
            RecordType::M(opcode) => IntegerClass::of_opcode(opcode),
            RecordType::Bigint(flavour) => *IntegerClass::BIGINT
                .get(usize::from(flavour.index()))
                .ok_or(PlanError::BigintRecordShape)?,
            RecordType::CarrylessMultiply(_)
            | RecordType::GfMultiply(_)
            | RecordType::Keccak(_)
            | RecordType::StraddleLoad(_)
            | RecordType::StraddleStore(_) => return Err(PlanError::BigintRecordShape),
        };
        let whole_log = class
            .descriptor()
            .logical_bits
            .next_power_of_two()
            .trailing_zeros();
        let part = if piece.log_width() == whole_log {
            Part::Whole
        } else {
            Part::Bit(piece.log_width() as u8)
        };
        Ok(Self {
            class,
            part,
            size: piece.area(),
            offset: piece.offset,
        })
    }
}
