//! The Keccak-f[1600] permutation shared by the transcript duplex, Merkle
//! hashing and grinding. Lanes are little-endian 64-bit words.

#[cfg(any(not(feature = "keccak-precompile"), not(target_arch = "riscv64")))]
use keccak::Keccak;

/// The SHA3-256 rate in lanes (136 bytes). The transcript duplex rate is the 16-lane
/// `binary_jolt_transcript::LANE_RATE_BYTES`.
pub(crate) const RATE: usize = 17;

/// An all-zero state. The opaque zero keeps this as 25 stores; a literal zero
/// state compiles to a `memset` call on RV64I.
#[cfg(not(feature = "keccak-precompile"))]
pub(crate) fn zero_state() -> [u64; 25] {
    [std::hint::black_box(0); 25]
}

/// Keccak-f[1600] in place.
#[cfg(any(not(feature = "keccak-precompile"), not(target_arch = "riscv64")))]
pub(crate) fn permute(state: &mut [u64; 25]) {
    Keccak::new().with_f1600(|f1600| f1600(state));
}

/// Up to eight bytes as a zero-padded little-endian lane.
pub(crate) fn le_lane(bytes: &[u8]) -> u64 {
    bytes
        .iter()
        .rev()
        .fold(0, |lane, &byte| (lane << 8) | u64::from(byte))
}

/// Appends `f` of each group of `N` little-endian lanes of `bytes`, which holds a
/// whole number of groups. Lanes come from aligned word loads, shifted and merged
/// when `bytes` starts off a word boundary.
pub(crate) fn extend_lanes<const N: usize, T>(
    out: &mut Vec<T>,
    bytes: &[u8],
    f: impl Fn([u64; N]) -> T,
) {
    let (head, words, tail) = bytemuck::pod_align_to::<u8, u64>(bytes);
    let (groups, rest) = words.as_chunks::<N>();
    if head.is_empty() {
        out.extend(groups.iter().map(|group| f(group.map(u64::from_le))));
        return;
    }
    let shift = (head.len() << 3) as u32;
    let back = 64 - shift;
    let first = le_lane(head);
    let f = &f;
    // The closure owns its carry, so the merge loop keeps it in a register.
    let mut carry = first;
    out.extend(groups.iter().map(move |group| {
        let mut lanes = [0; N];
        for (lane, &word) in lanes.iter_mut().zip(group) {
            let word = u64::from_le(word);
            *lane = carry | (word << shift);
            carry = word >> back;
        }
        f(lanes)
    }));
    let mut carry = groups
        .last()
        .and_then(|group| group.last())
        .map_or(first, |&word| u64::from_le(word) >> back);
    let mut last = [0; N];
    for (lane, &word) in last.iter_mut().zip(rest) {
        let word = u64::from_le(word);
        *lane = carry | (word << shift);
        carry = word >> back;
    }
    if let Some(lane) = last.last_mut() {
        *lane = carry | (le_lane(tail) << shift);
    }
    out.push(f(last));
}

#[cfg(test)]
#[expect(
    clippy::indexing_slicing,
    clippy::unwrap_used,
    reason = "tests slice a fixed source"
)]
mod tests {
    use super::extend_lanes;

    /// Lanes from every source offset and group width match `u64::from_le_bytes`.
    // keep: (c) little-endian lanes across source alignments and group widths
    #[test]
    fn lanes_match_le_words_at_every_offset() {
        fn check<const N: usize>(source: &[u8]) {
            for offset in 0..8 {
                for groups in 0..6 {
                    let bytes = &source[offset..offset + 8 * N * groups];
                    let mut lanes = Vec::new();
                    extend_lanes(&mut lanes, bytes, |group: [u64; N]| group);
                    let expected: Vec<[u64; N]> = bytes
                        .chunks(8 * N)
                        .map(|group| {
                            std::array::from_fn(|i| {
                                u64::from_le_bytes(group[8 * i..8 * i + 8].try_into().unwrap())
                            })
                        })
                        .collect();
                    assert_eq!(lanes, expected, "N = {N}, offset {offset}, {groups} groups");
                }
            }
        }
        // An 8-aligned source, so `offset` is the misalignment.
        let words: Vec<u64> = (0..64u64)
            .map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15))
            .collect();
        let source: &[u8] = bytemuck::cast_slice(&words);
        check::<1>(source);
        check::<2>(source);
        check::<4>(source);
    }
}
