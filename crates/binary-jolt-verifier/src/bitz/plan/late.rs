//! P8: the sparse comparison and packed-REM decoder checks run in one late batch
//! after every exponent forest. P5 prices that batch for every candidate schedule.

use serde::{Deserialize, Serialize};

use super::catalog::ClassDescriptor;
use super::layout::Present;

/// Rounds over the native position `k in [0, 64)`, two three-bit digits.
const POSITION_ROUNDS: u8 = 6;
/// Rounds over a comparison key's bits: every key is zero-extended to 64 bits.
const COMPARISON_BIT_ROUNDS: u8 = 6;

/// The dimensions of one kind of sparse check: the largest record exponent of its present
/// classes and the bit rounds of its coordinate inventory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct SparseDims {
    pub log_records: u8,
    pub bit_rounds: u8,
}

impl SparseDims {
    /// The dimensions of the present classes `select` picks, or `None` when it picks none.
    fn of(
        present: &[Present],
        select: fn(&ClassDescriptor) -> bool,
        bit_rounds: fn(&ClassDescriptor) -> u8,
    ) -> Option<Self> {
        present
            .iter()
            .map(|p| (p, p.descriptor))
            .filter(|(_, d)| select(d))
            .map(|(p, d)| Self {
                log_records: (p.cap - 1).bit_width() as u8,
                bit_rounds: bit_rounds(&d),
            })
            .reduce(Self::union)
    }

    fn union(self, other: Self) -> Self {
        Self {
            log_records: self.log_records.max(other.log_records),
            bit_rounds: self.bit_rounds.max(other.bit_rounds),
        }
    }
}

/// P8: where the sparse checks run. Both placements are one batch after the exponent forests.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Placement {
    /// The packed-REM decoder, joined by the comparisons when a comparison class is present.
    /// Without one (REM and REMW alone) the batch is the decoder by itself.
    JointLate {
        comparison: Option<SparseDims>,
        decoder: SparseDims,
    },
    /// The comparisons alone, when no decoder class is present.
    ComparisonOnly { comparison: SparseDims },
}

impl Placement {
    /// The late batch of the present classes, or `None` when none has a sparse check. A
    /// decoder reads the `w` source bits of its packed word, so its bit rounds are
    /// `log2 w`; a comparison reads 64-bit keys.
    pub(super) fn of(present: &[Present]) -> Option<Self> {
        Self::new(
            SparseDims::of(present, |d| d.comparison, |_| COMPARISON_BIT_ROUNDS),
            SparseDims::of(present, |d| d.decoder, |d| d.word_bits.ilog2() as u8),
        )
    }

    /// The late batch of the given comparison and decoder dimensions.
    pub(super) fn new(comparison: Option<SparseDims>, decoder: Option<SparseDims>) -> Option<Self> {
        match (comparison, decoder) {
            (comparison, Some(decoder)) => Some(Self::JointLate {
                comparison,
                decoder,
            }),
            (Some(comparison), None) => Some(Self::ComparisonOnly { comparison }),
            (None, None) => None,
        }
    }

    /// Sumcheck rounds: the larger bit inventory, the position rounds, then the larger record
    /// exponent.
    pub fn rounds(self) -> u64 {
        let (bits, records) = match self {
            Self::JointLate {
                comparison,
                decoder,
            } => comparison.map_or((decoder.bit_rounds, decoder.log_records), |c| {
                (
                    c.bit_rounds.max(decoder.bit_rounds),
                    c.log_records.max(decoder.log_records),
                )
            }),
            Self::ComparisonOnly { comparison } => (comparison.bit_rounds, comparison.log_records),
        };
        u64::from(bits) + u64::from(POSITION_ROUNDS) + u64::from(records)
    }

    /// H elements. Every late batch uses ordinary compressed rounds, which send
    /// their degree in coefficients. Bit rounds send three values with comparisons and two
    /// without; position rounds send two. Comparison record rounds include `eq(τ, i)` in
    /// their degree-five polynomial and send five; decoder record rounds alone have degree
    /// four and send four. At 64 bits this is `30 + 5 m_C`
    /// comparison-only, `24 + 4 m_D` decoder-only and `30 + 5 m_C + 4 max(0, m_D - m_C)` joint.
    pub fn elements(self) -> u64 {
        let positions = 2 * u64::from(POSITION_ROUNDS);
        match self {
            Self::JointLate {
                comparison: None,
                decoder,
            } => 2 * u64::from(decoder.bit_rounds) + positions + 4 * u64::from(decoder.log_records),
            Self::JointLate {
                comparison: Some(comparison),
                decoder,
            } => {
                let bits = comparison.bit_rounds.max(decoder.bit_rounds);
                let decoder_alone = decoder.log_records.saturating_sub(comparison.log_records);
                3 * u64::from(bits)
                    + positions
                    + 5 * u64::from(comparison.log_records)
                    + 4 * u64::from(decoder_alone)
            }
            Self::ComparisonOnly { comparison } => {
                3 * u64::from(comparison.bit_rounds)
                    + positions
                    + 5 * u64::from(comparison.log_records)
            }
        }
    }
}
