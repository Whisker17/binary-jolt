//! Geometry of a dyadic rectangle as a low-to-high bit query binds it.

use super::recipe::{self, Additive, Constants, QueryIndices};

#[derive(Clone, Copy)]
pub struct QueryRectangle {
    log_width: usize,
    log_size: usize,
    offset: u64,
    records: u64,
}

#[derive(Clone, Copy)]
pub enum QueryPhase {
    Packed,
    Dense {
        bound: usize,
        log_records: usize,
        pairs: usize,
    },
    Point {
        index: u64,
    },
}

impl QueryRectangle {
    pub fn new(log_width: usize, log_size: usize, offset: u64, records: u64) -> Option<Self> {
        let _ = log_size.checked_sub(log_width)?;
        let size = 1u64.checked_shl(u32::try_from(log_size).ok()?)?;
        if records > (size >> log_width) || !offset.is_multiple_of(size) {
            return None;
        }
        Some(Self {
            log_width,
            log_size,
            offset,
            records,
        })
    }

    pub fn phase(self, bound: usize) -> QueryPhase {
        let ops = IndexArithmetic;
        match recipe::query_phase(
            &ops,
            bound as u64,
            self.log_width as u64,
            self.log_size as u64,
        ) {
            0 => QueryPhase::Packed,
            1 => {
                let bound = bound - self.log_width;
                QueryPhase::Dense {
                    bound,
                    log_records: self.log_size - self.log_width,
                    pairs: recipe::query_prefix(&ops, self.records, bound as u64 + 1) as usize,
                }
            }
            _ => QueryPhase::Point {
                index: recipe::query_point(&ops, self.offset, bound as u64),
            },
        }
    }

    pub fn width(self) -> u64 {
        1u64 << self.log_width
    }

    /// Maximum size of the packed arrays or the dense prefix with its scale and tail.
    pub fn bank_words(self) -> Option<u64> {
        // Construction bounds records by 2^63. Only doubling the width can overflow.
        if self.log_width >= u64::BITS as usize - 1 {
            return None;
        }
        Some(recipe::query_bank_words(
            &IndexArithmetic,
            self.width(),
            self.records,
        ))
    }
}

struct IndexArithmetic;

impl Additive for IndexArithmetic {
    type Value = u64;

    fn add(&self, left: u64, right: u64) -> u64 {
        left + right
    }

    fn sub(&self, left: u64, right: u64) -> u64 {
        left - right
    }
}

impl Constants for IndexArithmetic {
    fn one(&self) -> u64 {
        1
    }
}

impl QueryIndices for IndexArithmetic {
    fn shr(&self, value: u64, bits: u64) -> u64 {
        if bits < 64 {
            value >> bits
        } else {
            0
        }
    }

    fn select_less(&self, left: u64, right: u64, yes: u64, no: u64) -> u64 {
        if left < right {
            yes
        } else {
            no
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{QueryPhase, QueryRectangle};

    // keep: (c) a reserved span can have no live pairs in any round.
    #[test]
    fn dense_pairs_cover_only_the_live_prefix() -> Result<(), &'static str> {
        for live in 0..=8 {
            let rect = QueryRectangle::new(2, 5, 32, live).ok_or("valid rectangle rejected")?;
            for bound in 0..3 {
                assert!(
                    matches!(rect.phase(2 + bound), QueryPhase::Dense { pairs, .. }
                    if pairs == (live as usize).div_ceil(2 << bound))
                );
            }
        }
        assert!(QueryRectangle::new(2, 5, 32, 9).is_none());
        Ok(())
    }
}
