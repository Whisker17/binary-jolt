use super::{hash_many, hash_pairs};
use crate::parallel::UninitTreeBuf;
use binary_jolt_verifier::hash_suite::HashSuite;
use binary_jolt_verifier::whir::{
    error::{WhirError, WhirPart},
    merkle::{hash_leaf, Digest},
};

fn run_hash_many(
    suite: HashSuite,
    data: &[u8],
    len: usize,
    count: usize,
) -> Result<Vec<Digest>, WhirError> {
    let mut buf = UninitTreeBuf::new(count)?;
    buf.fill_next(count, |_, out| hash_many(suite, data, len, out))?;
    buf.into_vec()
}

fn run_hash_pairs(
    suite: HashSuite,
    children: &[Digest],
    count: usize,
) -> Result<Vec<Digest>, WhirError> {
    let mut buf = UninitTreeBuf::new(count)?;
    buf.fill_next(count, |_, out| hash_pairs(suite, children, out))?;
    buf.into_vec()
}

// keep: (c) batched hashes against the verifier hash across block boundaries in both suites
#[test]
fn batched_hashes_match_definition_every_count_and_ragged_tail() {
    let mut seed = 0xcafe_0123_4567_89abu64;
    for (suite, count) in HashSuite::ALL.into_iter().flat_map(|suite| {
        (0..=33)
            .chain([63, 64, 65, 1023, 1024, 1025])
            .map(move |count| (suite, count))
    }) {
        for len in [
            0, 1, 3, 16, 63, 64, 65, 135, 136, 137, 192, 271, 272, 273, 384, 512, 513, 1024,
        ] {
            for pattern in 0..4 {
                let mut input = vec![0; count * len + 1];
                for byte in &mut input[1..] {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    *byte = match pattern {
                        0 => 0,
                        1 => 255,
                        2 => 0x80 ^ (seed as u8 & 1),
                        _ => seed as u8,
                    };
                }
                let data = &input[1..];
                let output = run_hash_many(suite, data, len, count).unwrap();
                for (i, digest) in output.iter().enumerate() {
                    assert_eq!(*digest, hash_leaf(suite, &data[i * len..(i + 1) * len]));
                }
                if len == 64 {
                    let children: Vec<Digest> = data.as_chunks::<32>().0.to_vec();
                    let parents = run_hash_pairs(suite, &children, count).unwrap();
                    assert_eq!(parents, output);
                }
            }
        }
    }
}

// keep: (e) batched hashing rejects malformed dimensions and overflow
#[test]
fn batched_boundaries_report_typed_shape_and_overflow() {
    assert_eq!(
        run_hash_many(HashSuite::Sha3_256, &[], 512, 1),
        Err(WhirError::Shape {
            part: WhirPart::Leaves,
            expected: 512,
            actual: 0
        })
    );
    assert_eq!(
        run_hash_many(HashSuite::Sha3_256, &[], usize::MAX, 2),
        Err(WhirError::LengthOverflow {
            part: WhirPart::Leaves
        })
    );
    assert_eq!(
        run_hash_pairs(HashSuite::Sha3_256, &[[0; 32]], 1),
        Err(WhirError::Shape {
            part: WhirPart::Digests,
            expected: 2,
            actual: 1
        })
    );
}

mod published_fixtures {
    use super::*;

    // keep: (d) SIMD hashing against published SHA3-256 and Keccak-256 digest vectors
    #[test]
    fn published_vectors_run_through_full_simd_batches() {
        for (suite, input, hex) in [
            (
                HashSuite::Sha3_256,
                &b""[..],
                "a7ffc6f8bf1ed76651c14756a061d662f580ff4de43b49fa82d80a4b80f8434a",
            ),
            (
                HashSuite::Sha3_256,
                &b"abc"[..],
                "3a985da74fe225b2045c172d6bd390bd855f086e3e9d525b46bfe24511431532",
            ),
            (
                HashSuite::Keccak256,
                &b""[..],
                "c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470",
            ),
            (
                HashSuite::Keccak256,
                &b"abc"[..],
                "4e03657aea45a94fc7d47ba826c8d667c0d1e6e33a64a036ec44f58fa12d6c45",
            ),
        ] {
            let digits: Vec<u8> = hex.chars().map(|c| c.to_digit(16).unwrap() as u8).collect();
            let expected: Digest = std::array::from_fn(|i| digits[2 * i] * 16 + digits[2 * i + 1]);
            let output = run_hash_many(suite, &input.repeat(16), input.len(), 16).unwrap();
            assert_eq!(output, [expected; 16]);
        }
    }
}
