//! Compact linear maps from packed bits to field elements through one-bit,
//! two-bit, nibble or byte lookup tables in caller-provided arenas.
//!
//! A caller folds any scalar multiplying the map into the supplied weights
//! before construction. Lifting uses lookups and field addition only.

use binary_jolt_arith::{fill_subset_sums, subset_sum_table};
use jolt_field::F128;
use thiserror::Error;

/// Invalid weights, compact table dimensions or arena layouts for a packed-bit lift.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum LiftError {
    /// More than 64 significant-bit weights were supplied.
    #[error("a word has at most 64 significant bits, received {count} weights")]
    WeightCount {
        /// The supplied number of weights.
        count: usize,
    },
    /// A compact lookup width must be one, two, four, or eight bits.
    #[error("unsupported compact lift width {bits}")]
    Width { bits: usize },
    /// A compact table must contain two, four, sixteen or 256 entries.
    #[error("unsupported compact table length {entries}")]
    TableLength { entries: usize },
    /// A lookup table received more weights than its index width.
    #[error("compact table accepts {capacity} weights, received {count}")]
    TableWeightCount { capacity: usize, count: usize },
    /// A static view disagrees with the arena's table layout.
    #[error("compact lift view does not match its arena layout")]
    Layout,
}

/// A checked lookup map for a low-first prefix of at most 64 bit weights.
/// The caller selects one-, two-, four- or eight-bit lookup tables from public
/// geometry. Storage depends on the weight prefix, never on the record count.
pub struct PackedLinearMap {
    entries: Vec<F128>,
    bits: usize,
}

impl PackedLinearMap {
    /// Prepares one subset table per consecutive group of bit weights.
    pub fn new(weights: &[F128], bits: usize) -> Result<Self, LiftError> {
        let mut entries = Vec::new();
        let _ = CompactLift::new(weights, bits, &mut entries)?;
        Ok(Self { entries, bits })
    }

    /// Sums the supplied weights at the word's set bits. Higher bits are ignored.
    #[inline]
    pub fn evaluate(&self, mut word: u64) -> F128 {
        let mask = (1u64 << self.bits) - 1;
        let mut sum = F128::from_raw(0);
        for table in self.entries.chunks(1 << self.bits) {
            sum += table[(word & mask) as usize];
            word >>= self.bits;
        }
        sum
    }
}

#[derive(Clone, Copy)]
/// A range of lookup tables in an arena preserved by the caller. Appending
/// tables preserves existing lifts; replacing entries changes their map.
pub(crate) struct CompactLift {
    start: usize,
    len: usize,
    bits: usize,
}

impl CompactLift {
    pub(crate) fn new(
        weights: &[F128],
        bits: usize,
        arena: &mut Vec<F128>,
    ) -> Result<Self, LiftError> {
        if weights.len() > 64 {
            return Err(LiftError::WeightCount {
                count: weights.len(),
            });
        }
        if !matches!(bits, 1 | 2 | 4 | 8) {
            return Err(LiftError::Width { bits });
        }
        let start = arena.len();
        for weights in weights.chunks(bits) {
            let offset = arena.len();
            arena.resize(offset + (1 << bits), F128::from_raw(0));
            fill_subset_sums(&mut arena[offset..], weights);
        }
        Ok(Self {
            start,
            len: arena.len() - start,
            bits,
        })
    }

    /// Checks width, table count and arena bounds before forming a static view.
    pub(crate) fn view<const N: usize, const TABLES: usize>(
        self,
        arena: &[F128],
    ) -> Result<CompactView<'_, N, TABLES>, LiftError> {
        if N != 1 << self.bits || Some(self.len) != N.checked_mul(TABLES) {
            return Err(LiftError::Layout);
        }
        let values = arena
            .get(self.start..self.start + self.len)
            .ok_or(LiftError::Layout)?;
        let tables = values
            .as_chunks::<N>()
            .0
            .try_into()
            .map_err(|_| LiftError::Layout)?;
        Ok(CompactView { tables })
    }
}

#[derive(Clone, Copy)]
pub(crate) struct CompactView<'a, const N: usize, const TABLES: usize> {
    tables: &'a [[F128; N]; TABLES],
}

impl<const N: usize, const TABLES: usize> CompactView<'_, N, TABLES> {
    #[inline]
    pub(crate) fn lift(self, mut word: u64) -> F128 {
        let mut sum = F128::from_raw(0);
        for table in self.tables {
            sum += table[(word & (N as u64 - 1)) as usize];
            word >>= N.ilog2();
        }
        sum
    }
}

pub(crate) fn compact_table<const N: usize>(weights: &[F128]) -> Result<[F128; N], LiftError> {
    if !matches!(N, 2 | 4 | 16 | 256) {
        return Err(LiftError::TableLength { entries: N });
    }
    if weights.len() > N.ilog2() as usize {
        return Err(LiftError::TableWeightCount {
            capacity: N.ilog2() as usize,
            count: weights.len(),
        });
    }
    Ok(subset_sum_table(weights))
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "fixed valid lookup geometry and independent weighted-bit assertions"
)]
mod tests {
    use super::{LiftError, PackedLinearMap};
    use jolt_field::F128;

    #[test]
    fn packed_linear_maps_equal_weighted_bits_for_every_prefix_and_lookup_width() {
        let weights: Vec<_> = (0..64)
            .map(|bit| F128::from_raw((bit + 3) * 0x9e37_79b9_7f4a_7c15))
            .collect();
        for count in 0..=64 {
            for bits in [1, 2, 4, 8] {
                let map = PackedLinearMap::new(&weights[..count], bits).unwrap();
                for word in [0, 1, u64::MAX, 0x0123_4567_89ab_cdef, 0x8000_0000_0000_0000] {
                    let expected = weights[..count]
                        .iter()
                        .enumerate()
                        .filter(|&(bit, _)| word >> bit & 1 != 0)
                        .map(|(_, &weight)| weight)
                        .sum::<F128>();
                    assert_eq!(map.evaluate(word), expected);
                }
            }
        }
        assert!(matches!(
            PackedLinearMap::new(&weights, 3),
            Err(LiftError::Width { bits: 3 })
        ));
        assert!(matches!(
            PackedLinearMap::new(&[F128::from_raw(0); 65], 4),
            Err(LiftError::WeightCount { count: 65 })
        ));
    }
}
