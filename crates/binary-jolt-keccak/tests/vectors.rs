#![cfg(feature = "prover")]
#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "published vector dimensions and protocol-coordinate assertions"
)]

#[path = "vectors/fixture.rs"]
mod fixture;

use binary_jolt_keccak::{OutputClaim, Shape, Witness};
use fixture::{HASH64, INTERMEDIATE};
use jolt_field::F128;
use sha2::{Digest, Sha256};
use std::fmt::Write;

fn hex(bytes: impl IntoIterator<Item = u8>) -> String {
    let mut output = String::new();
    for byte in bytes {
        write!(output, "{byte:02x}").unwrap();
    }
    output
}

/// Checks an instance's output lanes against a published state.
fn assert_output(shape: Shape, inputs: &[[u64; 25]], instance: usize, state: [u64; 25]) {
    let point = (0..shape.n_log())
        .map(|bit| F128::from_raw(((instance >> bit) & 1) as u128))
        .collect();
    let output = OutputClaim::of_inputs(shape, inputs, point).unwrap();
    assert_eq!(
        output.lanes,
        state.map(|word| F128::from_raw(u128::from(word))),
        "instance {instance}"
    );
}

#[test]
fn official_keccak_vector_sources_are_frozen() {
    assert_eq!(
        hex(Sha256::digest(INTERMEDIATE.as_bytes())),
        "db0947545a5d91c20b2105aac75fac430deafe0ccaecb660af60044244df30d4"
    );
    assert_eq!(
        hex(Sha256::digest(HASH64.as_bytes())),
        "95c18fb915f2c3c2c9d3d09933da6a7a2822f11db15303631fc26738a7caeab5"
    );
}

#[test]
fn native_witness_matches_every_published_round_and_padded_lane() {
    let states = fixture::published_states();
    assert_eq!(states[0][0], [0; 25]);
    assert_eq!(states[0][24], states[1][0]);
    assert_eq!(states[0][24][0], 0xf125_8f79_40e1_dde7);
    let inputs = states.map(|run| run[0]);
    // Depth one exposes each boundary for inspection of the existing witness
    // generator. Production still exclusively admits DEPTH 12.
    let shape = Shape::new(9, 1).unwrap();
    let witness = Witness::generate(shape, &inputs).unwrap();
    let words = witness.committed().collect::<Vec<_>>();
    for (instance, run) in states.iter().enumerate() {
        for (round, state) in run.iter().take(24).enumerate() {
            for (lane, &expected) in state.iter().enumerate() {
                assert_eq!(
                    words[(32 * round + lane) * 512 + instance],
                    expected,
                    "instance {instance}, S{round}, lane {lane}"
                );
            }
            for lane in 25..32 {
                assert_eq!(words[(32 * round + lane) * 512 + instance], 0);
            }
        }
        assert_output(shape, &inputs, instance, run[24]);
    }
    for round in 24..32 {
        for lane in 0..32 {
            assert_eq!(words[(32 * round + lane) * 512], 0);
        }
    }
}

#[test]
fn native_permutation_matches_both_fixed_hash_domains_and_messages() {
    let mut inputs = Vec::new();
    let mut expected = Vec::new();
    for sha3 in [true, false] {
        for ramp in [false, true] {
            let message = fixture::message(ramp);
            let mut state = [0u64; 25];
            for (lane, bytes) in message.as_chunks::<8>().0.iter().enumerate() {
                state[lane] = u64::from_le_bytes(*bytes);
            }
            state[8] = if sha3 { 6 } else { 1 };
            state[16] = 1 << 63;
            inputs.push(state);
            expected.push(fixture::hash_state(sha3, ramp));
        }
    }
    let digests = [
        "070fa1ab6fcc557ed14d42941f1967693048551eb9042a8d0a057afbd75e81e0",
        "c8ad478f4e1dd9d47dfc3b985708d92db1f8db48fe9cddd459e63c321f490402",
        "ad3228b676f7d3cd4284a5443f17f1962b36e491b30a40b2405849e597ba5fb5",
        "002030bde3d4cf89919649775cd71875c4d0ab1708a380e03fefc3a28aa24831",
    ];
    for (instance, state) in expected.iter().enumerate() {
        assert_output(Shape::new(9, 12).unwrap(), &inputs, instance, *state);
        let digest = hex(state[..4].iter().flat_map(|word| word.to_le_bytes()));
        assert_eq!(digest, digests[instance]);
    }
    assert_ne!(expected[0], expected[2]);
    assert_ne!(expected[1], expected[3]);
}
