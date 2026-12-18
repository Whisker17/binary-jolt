//! Pins the exact transcript. Prover speedups must not change any message,
//! challenge or returned obligation.
use crate::tests::prove;
use crate::transcript::test_challenger::TestChallenger;
use crate::{primitives::test_rng::Rng, transcript::*, *};
use jolt_field::CanonicalBytes;

// Includes the deterministic output word-to-bit obligation as well as the wire transcript.
const GOLDEN_512: u64 = 4_573_966_149_802_381_046;
const GOLDEN_2048: u64 = 7_997_215_642_660_372_578;
const GOLDEN_SINGLE_SEGMENT: u64 = 15_301_752_034_973_647_701;
const GOLDEN_PADDED_SEGMENTS: u64 = 16_950_765_826_693_237_405;

fn fnv(h: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *h ^= u64::from(b);
        *h = h.wrapping_mul(0x0100_0000_01b3);
    }
}

fn hash_field(h: &mut u64, value: F128) {
    let mut bytes = [0; F128::NUM_BYTES];
    value.to_bytes_le(&mut bytes);
    fnv(h, &bytes);
}

fn transcript_digest(log_n: usize, seed: u64, depth: usize) -> u64 {
    let mut rng = Rng::new(seed);
    let inputs: Vec<[u64; 25]> = (0..1usize << log_n)
        .map(|_| std::array::from_fn(|_| rng.next_u64()))
        .collect();
    let shape = Shape::new(log_n, depth).unwrap();
    let w = Witness::generate(shape, &inputs).unwrap();
    let instance = rng.ext_vec(shape.n_log());
    let output = OutputClaim::of_inputs(shape, &inputs, instance).unwrap();
    let mut pc = TestChallenger::new(b"gkr-golden");
    let (messages, open) = prove(&mut pc, &w, &output).unwrap();
    let mut h = 0xcbf2_9ce4_8422_2325;
    for x in messages.iter().chain(open.lane_point()) {
        hash_field(&mut h, *x);
    }
    for o in open.middle.iter().chain([&open.inputs, &open.output]) {
        for x in o.point.iter().chain([&o.value]) {
            hash_field(&mut h, *x);
        }
    }
    for x in w.committed() {
        fnv(&mut h, &x.to_le_bytes());
    }
    hash_field(&mut h, pc.sample());
    h
}

#[test]
fn golden_transcript_512() {
    assert_eq!(transcript_digest(9, 101, 12), GOLDEN_512);
}

#[test]
fn golden_transcript_2048() {
    assert_eq!(transcript_digest(11, 202, 12), GOLDEN_2048);
}

#[test]
fn golden_transcript_single_segment() {
    assert_eq!(transcript_digest(10, 303, 24), GOLDEN_SINGLE_SEGMENT);
}

#[test]
fn golden_transcript_padded_segments() {
    assert_eq!(transcript_digest(9, 404, 8), GOLDEN_PADDED_SEGMENTS);
}
