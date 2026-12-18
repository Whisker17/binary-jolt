#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "tests assert native state and stock byte-duplex vectors"
)]
use crate::{
    inspect_prover_lane, prepare_public_grind, LaneKeccak, PreparedPow, StockKeccakInspection,
    LANE_RATE_BYTES,
};
use jolt_transcript::{
    search_suffix, Candidates, ProverState, ProverTranscript, SpongePow, Transcript,
};
use rayon::prelude::{IntoParallelIterator, ParallelIterator};
use rayon::ThreadPoolBuilder;

const SESSION: [u8; 32] = [0x73; 32];
const INSTANCE: [u8; 32] = [0xa9; 32];
const WORDS: usize = LANE_RATE_BYTES / 8;

fn stock(words: usize, squeezed: usize) -> StockKeccakInspection {
    let mut stock = StockKeccakInspection::new(&SESSION);
    stock.absorb(&INSTANCE);
    stock.squeeze(&mut [0; 8]);
    stock.absorb(&vec![0xd7; words * 8]);
    if squeezed != 0 {
        stock.squeeze(&mut vec![0; squeezed * 8]);
    }
    stock
}

fn native(words: usize, squeezed: usize) -> ProverState<LaneKeccak> {
    let mut native = ProverState::new(&SESSION.into(), &INSTANCE);
    let _initial: [u8; 8] = native.verifier_message();
    native.public_message_as(&vec![0xd7; words * 8], |bytes| bytes.as_slice());
    if squeezed != 0 {
        let () = native.verifier_message_as(squeezed * 8, |_| ());
    }
    native
}

#[test]
fn prepared_duplex_scalar_arch_pool_vectors() {
    let one = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let twelve = ThreadPoolBuilder::new().num_threads(12).build().unwrap();
    // Share the required pools and reserve their 13 threads in the outer budget.
    let workers = std::thread::available_parallelism()
        .map_or(1, |count| count.get())
        .saturating_sub(13)
        .max(1)
        .min(rayon::current_num_threads());
    let pool = ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()
        .unwrap();
    let states: Vec<_> = (0..=WORDS)
        .flat_map(|words| [0, 1, WORDS].map(move |squeezed| (words, squeezed)))
        .collect();
    pool.install(|| {
        states.into_par_iter().for_each(|(words, squeezed)| {
            let initial = native(words, squeezed);
            let before = inspect_prover_lane(&initial);
            let prepared = prepare_public_grind(&initial).unwrap();
            let mut reference_checks = Vec::new();
            let candidates = [0, 1, 127, 128, u64::from(u32::MAX)];
            let reference_candidates =
                candidates.map(|nonce| grinding_check(stock(words, squeezed), nonce));
            #[cfg(feature = "arch")]
            let starts = [0, 1, 65535, u64::from(u32::MAX) - 15];
            #[cfg(feature = "arch")]
            let reference_batches: [[u64; 16]; 4] = starts.map(|start| {
                std::array::from_fn(|offset| {
                    grinding_check(stock(words, squeezed), start + offset as u64)
                })
            });
            for g in [1, 4, 8, 12, 13] {
                let last = (1u64 << (g + 7)) - 1;
                let mut live = native(words, squeezed);
                // Each digest comes from the stock duplex; strengths reuse its prefix.
                let expected = (0..=last).find(|&candidate| {
                    let index = candidate as usize;
                    if index == reference_checks.len() {
                        reference_checks.push(grinding_check(stock(words, squeezed), candidate));
                    }
                    reference_checks[index].trailing_zeros() >= g
                });
                let nonce = expected.unwrap();
                assert_eq!(
                    (0..=last).find(|&nonce| prepared.check_word(nonce).trailing_zeros() >= g),
                    expected
                );
                assert_eq!(one.install(|| prepared.search(g).unwrap()), expected);
                assert_eq!(twelve.install(|| prepared.search(g).unwrap()), expected);
                assert_eq!(inspect_prover_lane(&live), before);
                assert_eq!(inspect_prover_lane(&initial), before);
                for (candidate, reference) in candidates.into_iter().zip(reference_candidates) {
                    assert_eq!(prepared.check_word(candidate), reference);
                }
                #[cfg(feature = "arch")]
                for (start, reference) in starts.into_iter().zip(reference_batches) {
                    let checks = prepared.check_words::<16>(start);
                    let expected_nonce = checks
                        .iter()
                        .position(|word| word.trailing_zeros() >= g)
                        .map(|i| start + i as u64);
                    assert_eq!(prepared.batch::<16>(start, start + 15, g).0, expected_nonce);
                    for (offset, check) in checks.into_iter().enumerate() {
                        assert_eq!(check, reference[offset]);
                    }
                }
                live.check_public_grind(g, Some(nonce)).unwrap();
                let mut reference = stock(words, squeezed);
                reference.absorb(&nonce.to_le_bytes());
                let mut check = [0; 8];
                reference.squeeze(&mut check);
                assert_eq!(prepared.check_word(nonce), u64::from_le_bytes(check));
                assert_eq!(inspect_prover_lane(&live), reference.inspect());
                let next: [u8; 16] = live.verifier_message();
                let mut expected_next = [0; 16];
                reference.squeeze(&mut expected_next);
                assert_eq!(next, expected_next);
                assert_eq!(inspect_prover_lane(&live), reference.inspect());
            }
        });
    });
}

#[test]
fn prepared_duplex_exhaustion_and_full_rate_prefix() {
    let live = native(WORDS, 0);
    let before = inspect_prover_lane(&live);
    assert_eq!(before.absorb_pos, LANE_RATE_BYTES);
    let prepared = prepare_public_grind(&live).unwrap();
    assert_eq!(prepared.nonce_word_index(), 0);
    assert_eq!(inspect_prover_lane(&live), before);
    let bits = SpongePow::new(25).unwrap();
    assert!((0..16).all(|nonce| grinding_check(stock(WORDS, 0), nonce).trailing_zeros() < 25));
    struct Prefix<'a> {
        prepared: &'a PreparedPow,
        offset: u64,
    }

    impl Candidates for Prefix<'_> {
        fn batch<const N: usize>(&self, start: u64, last: u64, bits: u32) -> (Option<u64>, u64) {
            let (nonce, attempts) =
                self.prepared
                    .batch::<N>(start - self.offset, last - self.offset, bits);
            (nonce.map(|nonce| nonce + self.offset), attempts)
        }
    }

    // Shift a short suffix's coordinates to exercise the same leading nonces.
    for last in [15, 0] {
        let offset = u64::from(u32::MAX) - last;
        let prefix = Prefix {
            prepared: &prepared,
            offset,
        };
        assert_eq!(search_suffix(bits, &prefix, offset).0, None);
    }
    for nonce in 0..16 {
        assert_eq!(
            prepared.check_word(nonce),
            grinding_check(stock(WORDS, 0), nonce)
        );
    }
    assert_eq!(inspect_prover_lane(&live), before);
}

fn grinding_check(mut snapshot: StockKeccakInspection, nonce: u64) -> u64 {
    snapshot.absorb(&nonce.to_le_bytes());
    let mut bytes = [0; 8];
    snapshot.squeeze(&mut bytes);
    u64::from_le_bytes(bytes)
}

#[test]
fn random_prefixes_all_difficulties_workers_and_successor() {
    let pools: Vec<_> = [1, 2, 4, 12]
        .into_iter()
        .map(|n| ThreadPoolBuilder::new().num_threads(n).build().unwrap())
        .collect();
    let mut seed = 0x1234_5678_9abc_def0u64;
    for words in [3, WORDS] {
        let mut prefix = vec![0; words * 8];
        for byte in &mut prefix {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            *byte = seed as u8;
        }
        let mut live = native(0, 0);
        live.public_message_as(&prefix, |bytes| bytes.as_slice());
        let prepared = prepare_public_grind(&live).unwrap();
        let reference = || {
            let mut state = stock(0, 0);
            state.absorb(&prefix);
            state
        };
        let mut checks = Vec::new();
        for bits in 0..=20 {
            let expected = if bits == 0 {
                None
            } else {
                Some(
                    (0u64..1 << (bits + 7))
                        .find(|&nonce| {
                            if checks.len() == nonce as usize {
                                checks.push(grinding_check(reference(), nonce));
                            }
                            checks[nonce as usize].trailing_zeros() >= bits
                        })
                        .unwrap(),
                )
            };
            for pool in &pools {
                assert_eq!(pool.install(|| prepared.search(bits).unwrap()), expected);
                let mut actual = native(0, 0);
                actual.public_message_as(&prefix, |bytes| bytes.as_slice());
                assert_eq!(
                    pool.install(|| ProverTranscript::public_grind(&mut actual, bits).unwrap()),
                    expected
                );
                let mut after = reference();
                if let Some(nonce) = expected {
                    after.absorb(&nonce.to_le_bytes());
                    after.squeeze(&mut [0; 8]);
                }
                assert_eq!(inspect_prover_lane(&actual), after.inspect());
                let next: [u8; 32] = actual.verifier_message();
                let mut reference_next = [0; 32];
                after.squeeze(&mut reference_next);
                assert_eq!(next, reference_next);
            }
        }
    }
}
