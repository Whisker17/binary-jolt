//! Project the retained rows of a periodic word source into a contracted bank.

use super::banks::BankState;
use super::read::{ConstantCube, EqualityWeight};
use super::sources::{eval_phi_word, SourcePattern, WordSource, ZeroInterval};
use binary_jolt_arith::family::segments::Rect;
use binary_jolt_arith::lift::{subset_sum_table, BitLinearMap};
use binary_jolt_arith::BitsRow;
use binary_jolt_verifier::points::equality_table;
use jolt_field::{Zero, F128};
use jolt_sumcheck::SumcheckError;
use rayon::prelude::*;
use tracing::field::Empty;

const PAR_MATERIALIZE_MIN_ROWS: usize = 16_384;

pub(super) fn phi_bit_mask(phi: &[F128; 64]) -> u64 {
    let mut mask = 0_u64;
    for (bit, coefficient) in phi.iter().enumerate() {
        mask |= u64::from(!coefficient.is_zero()) << bit;
    }
    mask
}

enum CompactWordMap {
    Zero,
    SingleBit {
        bit: u32,
        weight: F128,
    },
    Sparse {
        mask: u64,
        phi: Box<[F128; 64]>,
    },
    Nibbles {
        mask: u64,
        active: Vec<(u32, [F128; 16])>,
    },
    Bytes {
        mask: u64,
        active: Vec<(u32, [F128; 256])>,
    },
    Full(Box<BitLinearMap<F128>>),
}

impl CompactWordMap {
    fn new(weights: &[F128; 64], mask: u64, rows_per_map: usize) -> Self {
        if mask == 0 {
            return Self::Zero;
        }
        let active_bits = mask.count_ones();
        if active_bits == 1 {
            let bit = mask.trailing_zeros();
            return Self::SingleBit {
                bit,
                weight: weights[bit as usize],
            };
        }
        if active_bits <= 4 || rows_per_map <= 64 {
            return Self::Sparse {
                mask,
                phi: Box::new(*weights),
            };
        }
        if rows_per_map <= 512 {
            let mut active = Vec::new();
            for nibble in 0..16u32 {
                if (mask >> (4 * nibble)) & 0xf != 0 {
                    let base = 4 * nibble as usize;
                    active.push((nibble * 4, subset_sum_table(&weights[base..base + 4])));
                }
            }
            return Self::Nibbles { mask, active };
        }
        let mut active_bytes = 0u32;
        for byte in 0..8u32 {
            if (mask >> (8 * byte)) & 0xff != 0 {
                active_bytes += 1;
            }
        }
        if active_bytes == 8 {
            return Self::Full(Box::new(BitLinearMap::new(weights)));
        }
        let mut active = Vec::with_capacity(active_bytes as usize);
        for byte in 0..8u32 {
            if (mask >> (8 * byte)) & 0xff != 0 {
                let base = 8 * byte as usize;
                active.push((byte * 8, subset_sum_table(&weights[base..base + 8])));
            }
        }
        Self::Bytes { mask, active }
    }

    #[inline]
    fn evaluate(&self, word: u64) -> F128 {
        match self {
            Self::Zero => F128::zero(),
            Self::SingleBit { bit, weight } => {
                if (word >> *bit) & 1 != 0 {
                    *weight
                } else {
                    F128::zero()
                }
            }
            Self::Sparse { mask, phi } => eval_phi_word(phi, word & *mask),
            Self::Nibbles { mask, active } => {
                let masked = word & *mask;
                if masked == 0 {
                    return F128::zero();
                }
                let mut sum = F128::zero();
                for (shift, table) in active {
                    sum += table[((masked >> *shift) & 0xf) as usize];
                }
                sum
            }
            Self::Bytes { mask, active } => {
                let masked = word & *mask;
                if masked == 0 {
                    return F128::zero();
                }
                let mut sum = F128::zero();
                for (shift, table) in active {
                    sum += table[((masked >> *shift) & 0xff) as usize];
                }
                sum
            }
            Self::Full(map) => {
                if word == 0 {
                    F128::zero()
                } else {
                    map.evaluate(word)
                }
            }
        }
    }
    /// Fills `dst` from `rows[i][word] ^ pat` with the map variant hoisted out of the row loop.
    fn eval_const_pattern_slice(&self, rows: &[BitsRow], word: usize, pat: u64, dst: &mut [F128]) {
        match self {
            Self::Zero => dst.fill(F128::zero()),
            Self::SingleBit { bit, weight } => {
                let bit = *bit;
                let weight = *weight;
                for (out, row) in dst.iter_mut().zip(rows) {
                    *out = if ((row[word] ^ pat) >> bit) & 1 != 0 {
                        weight
                    } else {
                        F128::zero()
                    };
                }
            }
            Self::Sparse { mask, phi } => {
                let mask = *mask;
                for (out, row) in dst.iter_mut().zip(rows) {
                    *out = eval_phi_word(phi, (row[word] ^ pat) & mask);
                }
            }
            Self::Nibbles { mask, active } => {
                let mask = *mask;
                for (out, row) in dst.iter_mut().zip(rows) {
                    let masked = (row[word] ^ pat) & mask;
                    if masked == 0 {
                        *out = F128::zero();
                    } else {
                        let mut sum = F128::zero();
                        for (shift, table) in active {
                            sum += table[((masked >> *shift) & 0xf) as usize];
                        }
                        *out = sum;
                    }
                }
            }
            Self::Bytes { mask, active } => {
                let mask = *mask;
                for (out, row) in dst.iter_mut().zip(rows) {
                    let masked = (row[word] ^ pat) & mask;
                    if masked == 0 {
                        *out = F128::zero();
                    } else {
                        let mut sum = F128::zero();
                        for (shift, table) in active {
                            sum += table[((masked >> *shift) & 0xff) as usize];
                        }
                        *out = sum;
                    }
                }
            }
            Self::Full(map) => {
                for (out, row) in dst.iter_mut().zip(rows) {
                    let w = row[word] ^ pat;
                    *out = if w == 0 {
                        F128::zero()
                    } else {
                        map.evaluate(w)
                    };
                }
            }
        }
    }
}

impl SourcePattern {
    fn residual_interval(
        &self,
        rows: &[BitsRow],
        word: usize,
        maps: &[CompactWordMap],
    ) -> ZeroInterval {
        let width = maps.len();
        let period_mask = self.pattern.len() - 1;
        let residual =
            |offset: usize, row: &BitsRow| row[word] ^ self.pattern[offset & period_mask];
        let values = if let [map] = maps {
            if self.pattern.len() == 1 {
                let pat = self.pattern[0];
                let mut out = vec![F128::zero(); rows.len()];
                if rows.len() < PAR_MATERIALIZE_MIN_ROWS {
                    map.eval_const_pattern_slice(rows, word, pat, &mut out);
                } else {
                    const CHUNK: usize = 4096;
                    out.par_chunks_mut(CHUNK)
                        .zip(rows.par_chunks(CHUNK))
                        .for_each(|(dst, src)| map.eval_const_pattern_slice(src, word, pat, dst));
                }
                out
            } else if rows.len() < PAR_MATERIALIZE_MIN_ROWS {
                rows.iter()
                    .enumerate()
                    .map(|(offset, row)| map.evaluate(residual(offset, row)))
                    .collect()
            } else {
                rows.par_iter()
                    .enumerate()
                    .with_min_len(4096)
                    .map(|(offset, row)| map.evaluate(residual(offset, row)))
                    .collect()
            }
        } else {
            // A dyadic region either begins on a slot boundary or fits in a single slot.
            let maps = &maps[self.start % width..];
            if rows.len() < PAR_MATERIALIZE_MIN_ROWS {
                rows.chunks(width)
                    .enumerate()
                    .map(|(slot, chunk)| {
                        chunk
                            .iter()
                            .zip(maps)
                            .enumerate()
                            .map(|(low, (row, map))| {
                                map.evaluate(residual(slot * width + low, row))
                            })
                            .sum()
                    })
                    .collect()
            } else {
                rows.par_chunks(width)
                    .enumerate()
                    .with_min_len(1024)
                    .map(|(slot, chunk)| {
                        chunk
                            .iter()
                            .zip(maps)
                            .enumerate()
                            .map(|(low, (row, map))| {
                                map.evaluate(residual(slot * width + low, row))
                            })
                            .sum()
                    })
                    .collect()
            }
        };
        ZeroInterval {
            start: self.start / width,
            values,
        }
    }
}

impl BankState {
    pub(super) fn materialized(
        phi: &[F128; 64],
        point: Vec<F128>,
        rect: Rect,
        slot_bits: usize,
        source: &WordSource,
        rows: &[BitsRow],
        bound: &[F128],
    ) -> Result<Self, SumcheckError<F128>> {
        let span = tracing::debug_span!(
            "mext.reduce_cycles.bank.materialize",
            slot_bits,
            sheet = source.sheet_start >> source.log_t,
            logical_rows = 1usize << source.log_t,
            retained_values = Empty,
            boxes = Empty
        );
        let _entered = span.enter();
        let phi_mask = phi_bit_mask(phi);
        if phi_mask == 0 {
            return Ok(Self::Materialized {
                weight: EqualityWeight::new(rect, slot_bits, point, source.log_t),
                intervals: Vec::new(),
                boxes: Vec::new(),
            });
        }
        let prefix = equality_table(bound).map_err(SumcheckError::backend)?;
        let total_retained: usize = source.regions.iter().map(|r| r.retained_rows).sum();
        let maps: Option<Vec<CompactWordMap>> = (total_retained != 0).then(|| {
            let rows_per_map = total_retained.div_ceil(prefix.len().max(1));
            prefix
                .iter()
                .map(|&weight| {
                    if weight.is_zero() {
                        CompactWordMap::Zero
                    } else {
                        let scaled = std::array::from_fn(|column| weight * phi[column]);
                        CompactWordMap::new(&scaled, phi_mask, rows_per_map)
                    }
                })
                .collect()
        });
        let eval_pattern = |slot: usize, word: u64| -> F128 {
            let masked = word & phi_mask;
            if masked == 0 {
                return F128::zero();
            }
            if let Some(maps) = &maps {
                maps[slot].evaluate(masked)
            } else {
                let w = prefix[slot];
                if w.is_zero() {
                    F128::zero()
                } else {
                    w * eval_phi_word(phi, masked)
                }
            }
        };
        let mut intervals = Vec::new();
        let mut boxes = Vec::new();
        let variables = source.log_t - slot_bits;
        let full_mask = (1usize << variables) - 1;
        // Keep off-rectangle components: separately bound weight and Bits MLEs acquire cross terms.
        for region in &source.regions {
            let period_mask = region.pattern.len() - 1;
            if let Some(maps) = &maps {
                if region.retained_rows != 0 {
                    let start = source.sheet_start + region.start;
                    let rows = &rows[start..start + region.retained_rows];
                    intervals.push(region.residual_interval(rows, source.word, maps));
                }
            }
            if region.period_bits >= slot_bits {
                let low_bits = region.period_bits - slot_bits;
                let free = ((1usize << (region.log_rows - region.period_bits)) - 1) << low_bits;
                for (slot, pattern) in region.pattern.chunks_exact(1 << slot_bits).enumerate() {
                    let value = pattern
                        .iter()
                        .enumerate()
                        .map(|(low, &word)| eval_pattern(low, word))
                        .sum::<F128>();
                    if !value.is_zero() {
                        boxes.push(ConstantCube {
                            fixed: full_mask ^ free,
                            vertex: (region.start >> slot_bits) | slot,
                            value,
                        });
                    }
                }
            } else if region.log_rows >= slot_bits {
                let value = (0..prefix.len())
                    .map(|low| eval_pattern(low, region.pattern[low & period_mask]))
                    .sum::<F128>();
                if !value.is_zero() {
                    let free = (1usize << (region.log_rows - slot_bits)) - 1;
                    boxes.push(ConstantCube {
                        fixed: full_mask ^ free,
                        vertex: region.start >> slot_bits,
                        value,
                    });
                }
            } else {
                let value = (region.start..region.start + (1 << region.log_rows))
                    .map(|row| {
                        eval_pattern(
                            row & (prefix.len() - 1),
                            region.pattern[(row - region.start) & period_mask],
                        )
                    })
                    .sum::<F128>();
                if !value.is_zero() {
                    boxes.push(ConstantCube {
                        fixed: full_mask,
                        vertex: region.start >> slot_bits,
                        value,
                    });
                }
            }
        }
        let _ = span.record(
            "retained_values",
            intervals
                .iter()
                .map(|interval| interval.values.len())
                .sum::<usize>(),
        );
        let _ = span.record("boxes", boxes.len());
        Ok(Self::Materialized {
            weight: EqualityWeight::new(rect, slot_bits, point, source.log_t),
            intervals,
            boxes,
        })
    }
}
