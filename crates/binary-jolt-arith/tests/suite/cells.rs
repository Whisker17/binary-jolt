//! Edits single cells of a Bits row.

use binary_jolt_arith::BitsRow;

/// Writes one cell of a Bits row.
#[expect(
    clippy::indexing_slicing,
    reason = "a column outside the row fails the test"
)]
pub fn set_bit(bits: &mut BitsRow, column: usize, value: bool) {
    let mask = 1_u64 << (column % 64);
    bits[column / 64] = (bits[column / 64] & !mask) | (u64::from(value) * mask);
}

/// Inverts one cell of a Bits row.
#[expect(
    clippy::indexing_slicing,
    reason = "a column outside the row fails the test"
)]
pub fn flip_bit(bits: &mut BitsRow, column: usize) {
    bits[column / 64] ^= 1 << (column % 64);
}
