//! The authentication-path fold every scheme here shares (`keccak256::path_fold`, FIPS 205 Algorithms 11 and 17).

/// Folds `node`, at index `x` of its tree, with the `height` siblings `sibling(z)` from the bottom: the node at level
/// `z + 1` is `hash(words, left, right)`, the sibling on the left where bit `z` of `x` is set.
///
/// `words` is the address's last two words, big endian, as one lane: the level, then `x >> (z + 1)`. Both schemes'
/// node addresses take this form, a FORS tree's index base above bit `height` of `x`. The byte-swapped index shifts
/// right a bit per level without unswapping: each byte shifts right, and takes the next byte's low bit.
#[inline(always)]
pub fn fold<V>(
    mut node: V,
    x: u32,
    height: usize,
    mut sibling: impl FnMut(usize) -> V,
    mut hash: impl FnMut(u64, &V, &V) -> V,
) -> V {
    let mut swapped = u64::from(x.swap_bytes());
    let mut rem = x;
    let mut level = 1u64 << 24;
    for z in 0..height {
        swapped = (swapped >> 1) & 0x7F7F_7F7F | (swapped << 15) & 0x8080_8000;
        let words = level | swapped << 32;
        level += 1u64 << 24;
        let other = sibling(z);
        let bit = rem & 1;
        rem >>= 1;
        node = if bit == 0 {
            hash(words, &node, &other)
        } else {
            hash(words, &other, &node)
        };
    }
    node
}
