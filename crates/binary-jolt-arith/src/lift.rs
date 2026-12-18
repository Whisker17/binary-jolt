//! Subset-sum lookup tables, and lookup-table evaluation of a linear map from
//! the 64 bits of a packed word.

use jolt_field::{AdditiveGroup, JoltField};

/// Overwrites `entries[index]` with the sum of `weights[bit]` over the set
/// bits of `index`, low bit first. Bits at or above `weights.len()` contribute
/// zero, so fewer weights than index bits repeat the table with period
/// `2^weights.len()`.
pub fn fill_subset_sums<F: AdditiveGroup>(entries: &mut [F], weights: &[F]) {
    fill_subset_sums_with(entries, weights, F::zero(), |left, right| left + right);
}

/// [`fill_subset_sums`] with arithmetic supplied by the field context, for
/// scalars whose zero and addition require a leased modulus.
pub fn fill_subset_sums_with<F: Copy>(
    entries: &mut [F],
    weights: &[F],
    zero: F,
    mut add: impl FnMut(F, F) -> F,
) {
    fill_interleaved_with(
        entries.as_chunks_mut::<1>().0,
        weights.iter().map(|&weight| [weight]),
        zero,
        &mut add,
    );
}

/// [`fill_subset_sums`] for `K` tables interleaved entry by entry: slot `k` of
/// `entries[index]` sums slot `k` of the weights of the set bits of `index`.
/// Doubling the filled prefix costs `K` additions per entry after the first.
pub fn fill_interleaved_subset_sums<F: AdditiveGroup, const K: usize>(
    entries: &mut [[F; K]],
    weights: impl IntoIterator<Item = [F; K]>,
) {
    fill_interleaved_with(entries, weights, F::zero(), &mut |left, right| left + right);
}

fn fill_interleaved_with<F: Copy, const K: usize>(
    entries: &mut [[F; K]],
    weights: impl IntoIterator<Item = [F; K]>,
    zero: F,
    add: &mut impl FnMut(F, F) -> F,
) {
    if K == 0 {
        return;
    }
    if let Some(first) = entries.first_mut() {
        *first = [zero; K];
    }
    let mut weights = weights.into_iter();
    let mut width = 1;
    while width < entries.len() {
        let weight = weights.next().unwrap_or([zero; K]);
        let (low, high) = entries.split_at_mut(width);
        for (dest, src) in high.iter_mut().zip(low.iter()) {
            for ((dest, &src), &weight) in dest.iter_mut().zip(src).zip(&weight) {
                *dest = add(src, weight);
            }
        }
        width *= 2;
    }
}

/// The fixed-size table of [`fill_subset_sums`].
pub fn subset_sum_table<F: AdditiveGroup, const N: usize>(weights: &[F]) -> [F; N] {
    let mut entries = [F::zero(); N];
    fill_subset_sums(&mut entries, weights);
    entries
}

/// The map `word ↦ Σ_i word[i]·weights[i]` with low-bit-first weights.
///
/// Eight 256-entry tables occupy `2048 * size_of::<F>()` bytes. Evaluation
/// reads four low-byte tables and, when any high bit is set, four high-byte
/// tables, without multiplication.
#[derive(Clone, Debug)]
pub struct BitLinearMap<F: JoltField> {
    tables: [[F; 256]; 8],
}

impl<F: JoltField> BitLinearMap<F> {
    /// Additions that [`Self::new`] spends: 255 per byte table.
    pub const ADDITIONS: usize = 8 * 255;

    /// Builds byte tables from exactly 64 weights, using [`Self::ADDITIONS`] additions.
    /// Supply pre-scaled weights when a scalar multiplies the map.
    pub fn new(weights: &[F; 64]) -> Self {
        Self {
            tables: tables(weights),
        }
    }

    /// Returns the sum of the weights of the word's set bits.
    #[inline]
    pub fn evaluate(&self, word: u64) -> F {
        evaluate(&self.tables, word)
    }

    /// The byte tables: entry `v` of table `j` is the sum of the weights of
    /// the set bits of `v` placed at bits `8j..8j + 8`.
    pub fn tables(&self) -> &[[F; 256]; 8] {
        &self.tables
    }
}

/// The same 64-bit linear map prepared for shorter passes with nibble tables.
///
/// Sixteen 16-entry tables occupy `256 * size_of::<F>()` bytes. Evaluation
/// reads eight low-nibble tables and, when any high bit is set, eight high-nibble
/// tables, without multiplication.
#[derive(Clone, Debug)]
pub struct NibbleLinearMap<F: JoltField> {
    tables: [[F; 16]; 16],
}

impl<F: JoltField> NibbleLinearMap<F> {
    /// Additions that [`Self::new`] spends: 15 per nibble table.
    pub const ADDITIONS: usize = 16 * 15;

    /// Builds all nibble tables with [`Self::ADDITIONS`] additions from 64 low-bit-first weights.
    pub fn new(weights: &[F; 64]) -> Self {
        Self {
            tables: tables(weights),
        }
    }

    /// Returns the sum of the weights of the word's set bits.
    #[inline]
    pub fn evaluate(&self, word: u64) -> F {
        evaluate(&self.tables, word)
    }
}

#[expect(
    clippy::indexing_slicing,
    reason = "the only callers partition 64 weights into eight bytes or sixteen nibbles"
)]
fn tables<F: JoltField, const N: usize, const COUNT: usize>(weights: &[F; 64]) -> [[F; N]; COUNT] {
    let bits = N.ilog2() as usize;
    std::array::from_fn(|group| subset_sum_table(&weights[bits * group..bits * group + bits]))
}

#[inline]
#[expect(
    clippy::indexing_slicing,
    reason = "the only callers have eight byte or sixteen nibble tables; masks bound table indices and shifts stay below 64"
)]
fn evaluate<F: JoltField, const N: usize, const COUNT: usize>(
    tables: &[[F; N]; COUNT],
    word: u64,
) -> F {
    let bits = N.ilog2() as usize;
    let mask = N as u64 - 1;
    let mut sum = tables[0][(word & mask) as usize];
    let mut rest = word >> bits;
    for table in &tables[1..COUNT / 2] {
        sum += table[(rest & mask) as usize];
        rest >>= bits;
    }
    if rest != 0 {
        for table in &tables[COUNT / 2..] {
            sum += table[(rest & mask) as usize];
            rest >>= bits;
        }
    }
    sum
}

#[cfg(test)]
#[expect(
    clippy::indexing_slicing,
    reason = "tests use bounded indices for fixed tables and weight prefixes"
)]
mod tests {
    use super::{fill_interleaved_subset_sums, subset_sum_table, BitLinearMap, NibbleLinearMap};
    use jolt_field::F128;

    fn weighted_bits(weights: impl Iterator<Item = F128>, index: usize) -> F128 {
        weights
            .enumerate()
            .filter(|&(bit, _)| index >> bit & 1 == 1)
            .fold(F128::from_raw(0), |sum, (_, weight)| sum + weight)
    }

    fn check_subset_sums<const N: usize>(weights: &[F128]) {
        let table = subset_sum_table::<F128, N>(weights);
        for (index, &entry) in table.iter().enumerate() {
            assert_eq!(entry, weighted_bits(weights.iter().copied(), index));
        }
    }

    // keep: (c) subset sums against a direct weighted-bit evaluation
    #[test]
    fn subset_sum_tables_equal_the_weighted_bit_definition_including_padding() {
        let weights: [F128; 8] =
            std::array::from_fn(|bit| F128::from_raw((bit as u128 + 1) * 0x9e37_79b9_7f4a_7c15));
        for count in 0..=1 {
            check_subset_sums::<2>(&weights[..count]);
        }
        for count in 0..=2 {
            check_subset_sums::<4>(&weights[..count]);
        }
        for count in 0..=4 {
            check_subset_sums::<16>(&weights[..count]);
        }
        for count in 0..=8 {
            check_subset_sums::<256>(&weights[..count]);
        }
    }

    // keep: (c) interleaved subset sums against independent slot evaluations
    #[test]
    fn interleaved_subset_sums_equal_the_weighted_bit_definition_in_every_slot() {
        let weights: [[F128; 3]; 3] = std::array::from_fn(|bit| {
            std::array::from_fn(|slot| F128::from_raw((3 * bit + slot + 1) as u128 * 0x9e37_79b9))
        });
        let mut entries = [[F128::from_raw(1); 3]; 16];
        fill_interleaved_subset_sums(&mut entries, weights);
        for (index, entry) in entries.iter().enumerate() {
            for (slot, &value) in entry.iter().enumerate() {
                assert_eq!(value, weighted_bits(weights.iter().map(|w| w[slot]), index));
            }
        }
    }

    // keep: (c) byte and nibble lifting evaluate arbitrary weights and the polynomial basis exactly
    #[test]
    fn lifting_maps_equal_the_weighted_bit_definition() {
        let basis: [F128; 64] = std::array::from_fn(|bit| F128::from_raw(1_u128 << bit));
        let arbitrary: [F128; 64] =
            std::array::from_fn(|bit| F128::from_raw((bit as u128 + 1) * 0x9e37_79b9_7f4a_7c15));
        let words = (0..8)
            .flat_map(|byte| (0_u64..256).map(move |value| value << (8 * byte)))
            .chain([
                0x0123_4567_89ab_cdef,
                0xfedc_ba98_7654_3210,
                0x8000_0001_8000_0001,
                0x55aa_55aa_55aa_55aa,
                0x8877_6655_4433_2211,
                0x1020_3040_5060_7080,
                u64::MAX,
            ]);
        let maps = [basis, arbitrary].map(|w| (w, BitLinearMap::new(&w), NibbleLinearMap::new(&w)));
        for word in words {
            for (weights, bytes, nibbles) in &maps {
                let expected = weighted_bits(weights.iter().copied(), word as usize);
                assert_eq!(bytes.evaluate(word), expected, "{word:#x}");
                assert_eq!(nibbles.evaluate(word), expected, "{word:#x}");
            }
        }
    }
}
