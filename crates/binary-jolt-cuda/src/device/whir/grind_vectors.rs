#![expect(clippy::unwrap_used, reason = "fixed transcript parameters")]
use binary_jolt_transcript::{LaneKeccak, PreparedPow};
use binary_jolt_verifier::transcript::{BinaryJoltTranscript, Digest256, PreparedTranscript};
use jolt_transcript::{ProverState, Transcript};
use spongefish::SessionId;

pub(super) fn fixture(seed: &[u8; 32]) -> PreparedPow {
    fixture_at(seed, 0)
}
pub(super) fn fixture_at(seed: &[u8; 32], extra_words: usize) -> PreparedPow {
    native_at(seed, extra_words).prepare_pow().unwrap()
}
pub(super) fn native_at(seed: &[u8; 32], extra_words: usize) -> BinaryJoltTranscript {
    // A fixed native session makes the permutation conformance vectors independent
    // of the selected commitment digest; production uses its checked identity.
    let words = [
        742_471_801_862_748_132u64,
        4_215_496_447_109_533_520,
        13_895_106_855_309_323_883,
        10_558_424_367_370_433_167,
    ];
    let session: [u8; 32] = std::array::from_fn(|i| words[i / 8].to_le_bytes()[i % 8]);
    let mut transcript = ProverState::<LaneKeccak>::new(
        &SessionId::from_bytes(session),
        &jolt_transcript::protocol_tag(b"device-pow-v2"),
    );
    transcript.append(&Digest256(*seed));
    for i in 0..extra_words {
        transcript.append(&(i as u64 + 1));
    }
    transcript
}
pub(super) fn g25_seed() -> [u8; 32] {
    let mut seed = [0; 32];
    seed[..8].copy_from_slice(&74_849_733u64.to_le_bytes());
    seed
}

// keep: (d) fixed endpoint preimage for the largest public nonce.
#[test]
fn prepared_endpoint_known_answer() {
    let snapshot = fixture(&g25_seed());
    assert_eq!(snapshot.nonce_word_index(), 12);
    assert_eq!(
        snapshot.check_word(u64::from(u32::MAX)),
        10_406_525_376_627_998_720
    );
}
