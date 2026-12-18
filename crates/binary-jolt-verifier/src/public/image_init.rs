//! Public carry and word-lift weights for the committed image reduction.

use crate::points::{self, PointsError};
use binary_jolt_arith::{LOG_ROW_WORDS, SHEET_COLUMNS};
use jolt_field::JoltField;

/// The multilinear extension of `j -> eq(a_ram, start + j)`.
/// A two-state carry automaton excludes overflowing address sums.
pub fn shift_eq<F: JoltField>(a_ram: &[F], start: u64, u: &[F]) -> Result<F, PointsError> {
    if u.len() > a_ram.len() || a_ram.len() > 64 {
        return Err(PointsError::Dimension {
            expected: a_ram.len().min(64),
            actual: u.len().max(a_ram.len()),
        });
    }
    let mut carry = [F::one(), F::zero()];
    for (bit, address) in a_ram.iter().enumerate() {
        let start_bit = usize::from(((start >> bit) & 1) != 0);
        let mut next = [F::zero(); 2];
        for (incoming, path) in carry.into_iter().enumerate() {
            let choices = match u.get(bit) {
                Some(offset) => [F::one() - *offset, *offset],
                None => [F::one(), F::zero()],
            };
            for (offset_bit, weight) in choices.into_iter().enumerate() {
                let sum = start_bit + offset_bit + incoming;
                let address_weight = if sum & 1 == 0 {
                    F::one() - *address
                } else {
                    *address
                };
                if let Some(destination) = next.get_mut(sum >> 1) {
                    *destination += path * weight * address_weight;
                }
            }
        }
        carry = next;
    }
    let [value, _] = carry;
    Ok(value)
}

/// `ROW_WORDS` word-selector weights times the 64 bit-selector weights, in static lane order.
pub fn word_weights<F: JoltField>(
    u_low: &[F],
    r_bit: &[F],
) -> Result<[F; SHEET_COLUMNS], PointsError> {
    if u_low.len() != LOG_ROW_WORDS {
        return Err(PointsError::Dimension {
            expected: LOG_ROW_WORDS,
            actual: u_low.len(),
        });
    }
    if r_bit.len() != 6 {
        return Err(PointsError::Dimension {
            expected: 6,
            actual: r_bit.len(),
        });
    }
    // The lift of the one-bit word `1 << bit` is the bit's equality weight.
    let words = points::equality_table(u_low)?;
    let bits = points::equality_table(r_bit)?;
    let mut weights = [F::zero(); SHEET_COLUMNS];
    for (lanes, word_weight) in weights.as_chunks_mut::<64>().0.iter_mut().zip(words) {
        for (weight, bit_weight) in lanes.iter_mut().zip(&bits) {
            *weight = word_weight * *bit_weight;
        }
    }
    Ok(weights)
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests evaluate well-formed points")]
mod tests {
    use super::*;
    use jolt_field::F128;

    // keep: (e) word lifts refuse malformed bit-point dimensions
    #[test]
    fn word_weights_are_the_lane_equality_weights() {
        let mut seed = 0x5eed_u128;
        let mut element = || {
            seed = seed.wrapping_mul(0x2545_f491_4f6c_dd1d).wrapping_add(1);
            F128::from_raw(seed ^ (seed >> 61))
        };
        let u_low: Vec<F128> = (0..LOG_ROW_WORDS).map(|_| element()).collect();
        let r_bit: Vec<F128> = (0..6).map(|_| element()).collect();
        let weights = word_weights(&u_low, &r_bit).unwrap();
        for (lane, weight) in weights.iter().enumerate() {
            let expected = points::eq_index(&u_low, lane / 64).unwrap()
                * points::eq_index(&r_bit, lane % 64).unwrap();
            assert_eq!(*weight, expected, "lane {lane}");
        }
        let short: Vec<F128> = r_bit.iter().take(5).copied().collect();
        assert!(word_weights(&u_low, &short).is_err());
    }
}
