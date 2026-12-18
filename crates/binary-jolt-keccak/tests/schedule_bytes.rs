#![cfg(feature = "prover")]
#![expect(
    clippy::unwrap_used,
    reason = "fixture construction and successful proofs"
)]

use binary_jolt_keccak::{prove, OutputClaim, PermutationStatement, Shape, Witness};
use binary_jolt_keccak_gkr::TranscriptPolicy;
use binary_jolt_transcript::LaneKeccak;
use jolt_field::F128;
use jolt_transcript::{prover_transcript, ProverState};
use sha2::{Digest, Sha256};

type Native = ProverState<LaneKeccak>;

fn transcript() -> Native {
    prover_transcript::<LaneKeccak>(&[0x91; 32], &42u64)
}

fn setup(count: usize, depth: usize) -> (Witness, OutputClaim) {
    let log = count.max(512).next_power_of_two().ilog2() as usize;
    let shape = Shape::new(log, depth).unwrap();
    let inputs: Vec<_> = (0..count as u64)
        .map(|i| {
            std::array::from_fn(|lane| (0x9e37_79b9_7f4a_7c15_u64 ^ i).rotate_left(lane as u32))
        })
        .collect();
    let point = (0..log as u128)
        .map(|i| F128::from_raw((0x9876 << 64) | (0x4321 + i)))
        .collect();
    let output = OutputClaim::of_inputs(shape, &inputs, point).unwrap();
    (Witness::generate(shape, &inputs).unwrap(), output)
}

fn digest(fields: impl IntoIterator<Item = F128>, nonces: &[u8]) -> [u8; 32] {
    let mut hash = Sha256::new();
    for field in fields {
        hash.update(field.to_raw().to_le_bytes());
    }
    hash.update(nonces);
    hash.finalize().into()
}

// keep: (d) the depth-12 wrapper and standalone GKR pin their respective wire bytes
#[test]
fn schedule_proof_bytes_match_base() {
    let mut native = Sha256::new();
    let mut standalone = Sha256::new();
    for count in [1, 513] {
        let (witness, output) = setup(count, 12);
        let statement = PermutationStatement::new(witness.shape(), output).unwrap();
        let (proof, _) = prove(&mut transcript(), &statement, &witness).unwrap();
        native.update(digest(proof.messages, &proof.nonces));

        let (witness, output) = setup(count, 1);
        let policy = TranscriptPolicy {
            label_prefix: Some(1),
            field_prefix: Some(2),
            grind_bits: |_| 0,
        };
        let (messages, _, _) =
            binary_jolt_keccak_gkr::prove(&mut transcript(), &witness, &output, policy).unwrap();
        standalone.update(digest(messages, &[]));
    }
    let native: [u8; 32] = native.finalize().into();
    let standalone: [u8; 32] = standalone.finalize().into();
    assert_eq!(
        native,
        [
            0x60, 0xcd, 0xcb, 0xe3, 0xbb, 0x54, 0xc7, 0x77, 0xef, 0xbe, 0x5e, 0xb6, 0x72, 0x7d,
            0x3f, 0x59, 0x1c, 0x96, 0x01, 0x1b, 0x32, 0x07, 0xe9, 0xfa, 0xc4, 0x8d, 0xf7, 0xcc,
            0xf8, 0xc0, 0x21, 0x52,
        ],
        "native wrapper proof bytes"
    );
    assert_eq!(
        standalone,
        [
            0xed, 0x83, 0xb7, 0x13, 0xd6, 0xf2, 0xb6, 0x72, 0x27, 0xaa, 0x3d, 0x05, 0x68, 0xca,
            0x3e, 0x6b, 0x6a, 0x36, 0x1a, 0xb3, 0xca, 0x8a, 0x75, 0x4a, 0xe7, 0xfa, 0x55, 0x88,
            0x4a, 0x43, 0xab, 0x08,
        ],
        "standalone GKR proof bytes"
    );
}
