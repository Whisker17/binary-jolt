//! Forward and backward bit maps for scalar accesses.
use binary_jolt_arith::straddle::Pair;
use binary_jolt_arith::AccessKind;

const BITS: usize = 64;

/// The bit `i` of `B = M_0 ‖ M_1` that bit `z` of `R_h` copies: `B(8o+z)`
/// below the width, the sign bit `B(8o+8w−1)` above it for LH and LW, and
/// nothing otherwise or for a discard kind.
pub fn result_bit(pair: Pair, z: usize) -> Option<usize> {
    let (offset, width) = (
        8 * usize::from(pair.offset),
        8 * usize::from(pair.kind.width()),
    );
    if matches!(
        pair.kind,
        AccessKind::LOAD2_X0 | AccessKind::LOAD4_X0 | AccessKind::LOAD8_X0
    ) {
        return None;
    }
    if z < width {
        return Some(offset + z);
    }
    matches!(pair.kind, AccessKind::LH | AccessKind::LW).then_some(offset + width - 1)
}

/// The source bit `v = 64ℓ + z − 8o` that bit `z` of lane `ℓ` of `D_h` reads,
/// inside the store mask `0 ≤ v < 8w`.
pub fn delta_bit(pair: Pair, lane: usize, z: usize) -> Option<usize> {
    let v = (BITS * lane + z).checked_sub(8 * usize::from(pair.offset))?;
    (v < 8 * usize::from(pair.kind.width())).then_some(v)
}

fn bit(word: u64, index: usize) -> bool {
    word >> index & 1 == 1
}

/// `R_h` of the old words `old`.
pub fn result_word(pair: Pair, old: [u64; 2]) -> u64 {
    (0..BITS)
        .filter(|&z| {
            result_bit(pair, z)
                .is_some_and(|i| old.get(i / BITS).is_some_and(|w| bit(*w, i % BITS)))
        })
        .fold(0, |word, z| word | 1 << z)
}

/// `D_h[ℓ]` of the old words `old` and the source word `source`.
pub fn delta_words(pair: Pair, old: [u64; 2], source: u64) -> [u64; 2] {
    let mut delta = [0; 2];
    for ((lane, word), old) in delta.iter_mut().enumerate().zip(old) {
        for z in 0..BITS {
            if delta_bit(pair, lane, z).is_some_and(|v| bit(old, z) != bit(source, v)) {
                *word |= 1 << z;
            }
        }
    }
    delta
}
