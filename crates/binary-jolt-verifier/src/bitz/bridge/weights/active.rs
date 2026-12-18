//! Which port word a bigint gather weight lands on in port mode.

/// Gather offset `π·n + ℓ` of a class with `n` port words names lane `ℓ` of
/// port `π`. `None` when the class has no port words.
pub fn port_lane(offset: usize, words: usize) -> Option<(usize, usize)> {
    // Both sponge ports fit here, including their non-power-of-two stride.
    if offset < words {
        return Some((0, offset));
    }
    let second = offset - words;
    if second < words {
        return Some((1, second));
    }
    Some((offset.checked_div(words)?, offset.checked_rem(words)?))
}
