//! Record geometry of the StraddleLoad and StraddleStore families.

use super::Family;
use crate::family::capacity::RecordTable;
use crate::LOG_T_MAX;

/// RAM capacity of either straddle port, including when its family is empty.
pub const WORDS: usize = 2;

/// One committed segment of a family's record domain, in allocator order.
/// Coordinates run low first; `g[m]` are the record coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Segment {
    /// The 128 XOR increments of a store, at `(z[6], l[1], g[m])`.
    Delta,
    /// One block of `2^log_block` nonzero indicators of a cycle-pointer digit,
    /// at `(h[log_block], g[m])`.
    Pointer { digit: usize, log_block: u8 },
    /// One block of a RAM-base digit, packed as [`Segment::Pointer`].
    Base { digit: usize, log_block: u8 },
}

impl Segment {
    /// (First rank, piece exponent) in allocation order for this segment.
    pub fn pieces(self, table: RecordTable) -> impl Iterator<Item = (u64, u32)> {
        table
            .rank_spans()
            .map(move |(first, log)| (first, self.log_size(log as u8)))
    }

    /// Log2 of the segment's bit count for `2^m` records.
    pub const fn log_size(self, m: u8) -> u32 {
        m as u32
            + match self {
                Self::Delta => 6 + WORDS.ilog2(),
                Self::Pointer { log_block, .. } | Self::Base { log_block, .. } => log_block as u32,
            }
    }
}

/// A digit of width `k` packs its `2^k − 1` nonzero indicators into
/// descending power-of-two blocks `2^{k−1}, …, 1`.
fn blocks(digits: &[u8]) -> impl Iterator<Item = (usize, u8)> + '_ {
    digits
        .iter()
        .enumerate()
        .flat_map(|(digit, &width)| (0..width).rev().map(move |log_block| (digit, log_block)))
}

impl Family {
    /// Store increments, if present, followed by the cycle and base pointer
    /// blocks, digits low first. Public tiles determine the class.
    pub fn segments<'a>(
        self,
        cycle_digits: &'a [u8],
        base_digits: &'a [u8],
    ) -> impl Iterator<Item = Segment> + 'a {
        (self == Self::StraddleStore)
            .then_some(Segment::Delta)
            .into_iter()
            .chain(
                blocks(cycle_digits)
                    .map(|(digit, log_block)| Segment::Pointer { digit, log_block }),
            )
            .chain(blocks(base_digits).map(|(digit, log_block)| Segment::Base { digit, log_block }))
    }
}

/// The family-size byte: 0 for an empty domain and `1 + m` for capacity
/// `2^m`. Rejects `m` above [`LOG_T_MAX`].
pub const fn size_byte(log_capacity: Option<u8>) -> Option<u8> {
    match log_capacity {
        None => Some(0),
        Some(m) if m <= LOG_T_MAX => Some(1 + m),
        Some(_) => None,
    }
}

#[cfg(test)]
mod tests {
    use super::{size_byte, Family, Segment};
    use crate::LOG_T_MAX;

    // keep: (d) StraddleLoad/StraddleStore record format: segment order and sizes,
    // the size byte and the family kinds
    #[test]
    fn straddle_record_geometry_orders_segments_as_specified() {
        let (m, cycle, base) = (3, [3, 2], [2]);
        // (digit, block exponent, expected log size) per descending indicator block.
        let blocks = |triples: &'static [(usize, u8, u32)], is_base| {
            triples.iter().map(move |&(digit, log_block, log)| {
                let segment = if is_base {
                    Segment::Base { digit, log_block }
                } else {
                    Segment::Pointer { digit, log_block }
                };
                (segment, log)
            })
        };
        let digits: Vec<_> = blocks(
            &[(0, 2, 5), (0, 1, 4), (0, 0, 3), (1, 1, 4), (1, 0, 3)],
            false,
        )
        .chain(blocks(&[(0, 1, 4), (0, 0, 3)], true))
        .collect();
        let store: Vec<_> = [(Segment::Delta, 10)]
            .into_iter()
            .chain(digits.iter().copied())
            .collect();
        // A record has ten cycle and three base indicators.
        for (family, expected, bits) in [
            (Family::StraddleLoad, digits, 8 * 13),
            (Family::StraddleStore, store, 8 * (13 + 128)),
        ] {
            let segments: Vec<_> = family
                .segments(&cycle, &base)
                .map(|segment| (segment, segment.log_size(m)))
                .collect();
            assert_eq!(segments, expected);
            assert_eq!(
                segments.iter().map(|&(_, log)| 1_u64 << log).sum::<u64>(),
                bits
            );
        }
        assert_eq!(size_byte(None), Some(0));
        assert_eq!(size_byte(Some(0)), Some(1));
        assert_eq!(size_byte(Some(LOG_T_MAX)), Some(LOG_T_MAX + 1));
        assert_eq!(size_byte(Some(LOG_T_MAX + 1)), None);
        assert_eq!(Family::ALL.map(Family::kind), [9, 10]);
    }
}
