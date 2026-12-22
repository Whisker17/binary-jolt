//! The recursive verifier's suite digests through memory precompiles.

use crate::hash_suite::HashSuite;
use crate::whir::merkle::hash_aligned_words;
#[cfg(feature = "test-utils")]
use crate::whir::work;
#[cfg(not(target_arch = "riscv64"))]
use binary_jolt_arith::{KeccakCall, KeccakCallExt};
use jolt_platform::keccak::hash;
use jolt_platform::keccak::hash::Calls;
#[cfg(target_arch = "riscv64")]
use jolt_platform::keccak::hash::Intrinsics;

/// Host execution preserves the same suite-digest semantics. Guest execution
/// uses the implicit-register calls instead of these software permutations.
#[cfg(not(target_arch = "riscv64"))]
struct SoftwareCalls;
#[cfg(not(target_arch = "riscv64"))]
impl SoftwareCalls {
    fn node(left: &[u64; 4], right: &[u64; 4], flavour: KeccakCall) -> [u64; 4] {
        let mut state = std::array::from_fn(|slot| flavour.initialization_constant(slot));
        for (slot, &word) in state.iter_mut().zip(left.iter().chain(right)) {
            *slot ^= word;
        }
        crate::sponge::permute(&mut state);
        let [a, b, c, d, ..] = state;
        [a, b, c, d]
    }
}
#[cfg(not(target_arch = "riscv64"))]
impl Calls for SoftwareCalls {
    fn permute(&mut self, state: &mut [u64; 25]) {
        crate::sponge::permute(state);
    }
    fn absorb_rate(&mut self, state: &mut [u64; 25], block: &[u64; 17]) {
        for (lane, &word) in state.iter_mut().zip(block) {
            *lane ^= word;
        }
        crate::sponge::permute(state);
    }
    fn sha3_node(&mut self, left: &[u64; 4], right: &[u64; 4]) -> [u64; 4] {
        Self::node(left, right, KeccakCall::Sha3_256_64)
    }
    fn keccak_node(&mut self, left: &[u64; 4], right: &[u64; 4]) -> [u64; 4] {
        Self::node(left, right, KeccakCall::Keccak256_64)
    }
}

#[cfg(feature = "test-utils")]
struct Counted<C>(C);

#[cfg(feature = "test-utils")]
impl<C: Calls> Calls for Counted<C> {
    fn permute(&mut self, state: &mut [u64; 25]) {
        work::permutations(1);
        self.0.permute(state);
    }

    fn absorb_rate(&mut self, state: &mut [u64; 25], block: &[u64; 17]) {
        work::permutations(1);
        self.0.absorb_rate(state, block);
    }

    fn sha3_node(&mut self, left: &[u64; 4], right: &[u64; 4]) -> [u64; 4] {
        work::node();
        work::permutations(1);
        self.0.sha3_node(left, right)
    }

    fn keccak_node(&mut self, left: &[u64; 4], right: &[u64; 4]) -> [u64; 4] {
        work::node();
        work::permutations(1);
        self.0.keccak_node(left, right)
    }
}

fn digest_calls() -> impl Calls {
    #[cfg(target_arch = "riscv64")]
    let calls = Intrinsics;
    #[cfg(not(target_arch = "riscv64"))]
    let calls = SoftwareCalls;
    #[cfg(feature = "test-utils")]
    let calls = Counted(calls);
    calls
}

#[inline]
pub fn hash_lanes(suite: HashSuite, words: &[u64]) -> [u64; 4] {
    #[cfg(feature = "test-utils")]
    work::leaf(size_of_val(words));
    hash_words(&mut digest_calls(), words, suite)
}

#[inline(always)]
fn hash_words(calls: &mut impl Calls, words: &[u64], suite: HashSuite) -> [u64; 4] {
    let mut state = [std::hint::black_box(0); 25];
    hash_aligned_words(&mut state, words, suite.domain_pad(), |state, block| {
        calls.absorb_rate(state, block);
    })
}
pub fn hash_bytes(suite: HashSuite, bytes: &[u8]) -> [u64; 4] {
    #[cfg(feature = "test-utils")]
    work::leaf(bytes.len());
    let mut calls = digest_calls();
    match suite {
        HashSuite::Sha3_256 => hash::sha3_256(&mut calls, bytes),
        HashSuite::Keccak256 => hash::keccak256(&mut calls, bytes),
    }
}
pub fn hash_node(suite: HashSuite, left: &[u64; 4], right: &[u64; 4]) -> [u64; 4] {
    let mut calls = digest_calls();
    match suite {
        HashSuite::Sha3_256 => hash::sha3_node(&mut calls, left, right),
        HashSuite::Keccak256 => hash::keccak_node(&mut calls, left, right),
    }
}

#[inline(always)]
pub(crate) fn hash_node_into(
    suite: HashSuite,
    left: &[u64; 4],
    right: &[u64; 4],
    output: &mut [u64; 4],
) {
    #[cfg(not(target_arch = "riscv64"))]
    {
        *output = hash_node(suite, left, right);
    }
    #[cfg(target_arch = "riscv64")]
    {
        #[cfg(feature = "test-utils")]
        {
            work::node();
            work::permutations(1);
        }
        match suite {
            HashSuite::Sha3_256 => jolt_platform::keccak::sha3_256_64(left, right, output),
            HashSuite::Keccak256 => jolt_platform::keccak::keccak256_64(left, right, output),
        }
    }
}

#[inline(always)]
pub(crate) fn hash_leaf64_into(
    suite: HashSuite,
    left: &[u64; 4],
    right: &[u64; 4],
    output: &mut [u64; 4],
) {
    #[cfg(not(target_arch = "riscv64"))]
    {
        let words = [
            left[0], left[1], left[2], left[3], right[0], right[1], right[2], right[3],
        ];
        *output = hash_lanes(suite, &words);
    }
    #[cfg(target_arch = "riscv64")]
    {
        #[cfg(feature = "test-utils")]
        {
            work::leaf(64);
            work::permutations(1);
        }
        match suite {
            HashSuite::Sha3_256 => jolt_platform::keccak::sha3_256_64(left, right, output),
            HashSuite::Keccak256 => jolt_platform::keccak::keccak256_64(left, right, output),
        }
    }
}

#[cfg(all(test, not(target_arch = "riscv64")))]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "independent hash references and fixed sponge block inventory"
)]
mod tests {
    use super::*;
    use jolt_platform::keccak::hash::Hasher;
    use sha3::{Digest, Keccak256, Sha3_256};

    #[derive(Default)]
    struct Recorded {
        last: [u64; 17],
        blocks: Vec<[u64; 17]>,
    }
    impl Calls for Recorded {
        fn permute(&mut self, state: &mut [u64; 25]) {
            let block = std::array::from_fn(|i| state[i] ^ self.last[i]);
            self.blocks.push(block);
            SoftwareCalls.permute(state);
            self.last.copy_from_slice(&state[..17]);
        }
        fn absorb_rate(&mut self, state: &mut [u64; 25], block: &[u64; 17]) {
            self.blocks.push(*block);
            SoftwareCalls.absorb_rate(state, block);
            self.last.copy_from_slice(&state[..17]);
        }
        fn sha3_node(&mut self, left: &[u64; 4], right: &[u64; 4]) -> [u64; 4] {
            SoftwareCalls.sha3_node(left, right)
        }
        fn keccak_node(&mut self, left: &[u64; 4], right: &[u64; 4]) -> [u64; 4] {
            SoftwareCalls.keccak_node(left, right)
        }
    }
    fn bytes(lanes: [u64; 4]) -> [u8; 32] {
        let mut out = [0; 32];
        for (slot, lane) in out.as_chunks_mut::<8>().0.iter_mut().zip(lanes) {
            *slot = lane.to_le_bytes();
        }
        out
    }
    // keep: (c) both suites' hashes match independent SHA3 and Keccak implementations
    #[test]
    fn lowered_selected_hashes_match_independent_references() {
        let source = (0..800)
            .map(|index| (index * 167 + 13) as u8)
            .collect::<Vec<_>>();
        for (suite, offset) in HashSuite::ALL
            .into_iter()
            .flat_map(|suite| (0..8).map(move |offset| (suite, offset)))
        {
            for len in [
                0, 1, 7, 8, 63, 64, 104, 128, 135, 136, 137, 271, 272, 273, 512,
            ] {
                let input = &source[offset..offset + len];
                let expected: [u8; 32] = match suite {
                    HashSuite::Sha3_256 => Sha3_256::digest(input).into(),
                    HashSuite::Keccak256 => Keccak256::digest(input).into(),
                };
                assert_eq!(
                    bytes(hash_bytes(suite, input)),
                    expected,
                    "offset {offset}, length {len}"
                );
                if len % 8 == 0 {
                    let words = input
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .map(|word| u64::from_le_bytes(*word))
                        .collect::<Vec<_>>();
                    assert_eq!(bytes(hash_lanes(suite, &words)), expected);
                }
                if len == 64 {
                    let words = input
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .map(|word| u64::from_le_bytes(*word))
                        .collect::<Vec<_>>();
                    assert_eq!(
                        bytes(hash_node(
                            suite,
                            words[..4].try_into().unwrap(),
                            words[4..].try_into().unwrap()
                        )),
                        expected
                    );
                }
            }
        }

        // keep: (c) the aligned-word path matches both independent digests in one build
        let words = std::array::from_fn::<_, 64, _>(|index| index as u64);
        let source = words
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect::<Vec<_>>();
        let sha3: [u8; 32] = Sha3_256::digest(&source).into();
        let keccak: [u8; 32] = Keccak256::digest(&source).into();
        assert_eq!(
            bytes(hash_words(&mut SoftwareCalls, &words, HashSuite::Sha3_256)),
            sha3
        );
        assert_eq!(
            bytes(hash_words(&mut SoftwareCalls, &words, HashSuite::Keccak256)),
            keccak
        );
    }
    // keep: (c) streaming hashes match independent digests across update boundaries
    #[test]
    fn one_streaming_owner_handles_every_tail_and_update_cut_in_both_domains() {
        let input = (0..512)
            .map(|index| (index * 29 + 113) as u8)
            .collect::<Vec<_>>();
        for len in [0, 1, 7, 8, 64, 104, 135, 136, 137, 272, 512] {
            for cut in 0..=len {
                for legacy in [false, true] {
                    let mut calls = Recorded::default();
                    let mut state = if legacy {
                        Hasher::keccak256(&mut calls)
                    } else {
                        Hasher::sha3_256(&mut calls)
                    };
                    state.update(&input[..cut]);
                    state.update(&[]);
                    state.update(&input[cut..len]);
                    let digest = bytes(state.finalize());
                    let expected: [u8; 32] = if legacy {
                        Keccak256::digest(&input[..len]).into()
                    } else {
                        Sha3_256::digest(&input[..len]).into()
                    };
                    assert_eq!(digest, expected, "len {len}, cut {cut}, legacy {legacy}");
                    assert_eq!(calls.blocks.len(), len / 136 + 1);
                    let tail = calls.blocks.last().unwrap();
                    let at = len % 136;
                    let final_byte = (tail[16] >> 56) as u8;
                    assert_ne!(final_byte & 0x80, 0);
                    if at < 135 {
                        assert_eq!(
                            (tail[at / 8] >> (8 * (at % 8))) as u8,
                            if legacy { 1 } else { 6 }
                        );
                    }
                }
            }
        }
    }
}
