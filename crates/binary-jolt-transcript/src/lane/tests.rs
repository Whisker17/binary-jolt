#![expect(
    clippy::indexing_slicing,
    clippy::unwrap_used,
    reason = "independent test vectors"
)]

use super::{LaneKeccak, StockKeccakInspection};
use jolt_transcript::{BytesMsg, Encoding};
use spongefish::{DuplexSpongeInit, DuplexSpongeInterface};

const SESSION: [u8; 32] = [0x5a; 32];
const RATE_BYTES: usize = 128;
const WORDS: usize = 16;

fn pair() -> (LaneKeccak, StockKeccakInspection) {
    (
        LaneKeccak::init(&SESSION),
        StockKeccakInspection::new(&SESSION),
    )
}

fn same(lane: &LaneKeccak, stock: &StockKeccakInspection) {
    assert_eq!(lane.inspect(), stock.inspect());
}

fn absorb(lane: &mut LaneKeccak, stock: &mut StockKeccakInspection, bytes: &[u8]) {
    let _ = lane.absorb(bytes);
    stock.absorb(bytes);
    same(lane, stock);
}

fn squeeze(lane: &mut LaneKeccak, stock: &mut StockKeccakInspection, count: usize) {
    let mut left = vec![0; count];
    let mut right = vec![0; count];
    let _ = lane.squeeze(&mut left);
    stock.squeeze(&mut right);
    assert_eq!(left, right);
    same(lane, stock);
}

#[test]
fn full_state_and_cursors_at_all_word_boundaries() {
    for absorbed in 0..=WORDS {
        for squeezed in 0..=WORDS {
            let (mut lane, mut stock) = pair();
            same(&lane, &stock);
            squeeze(&mut lane, &mut stock, 8);
            absorb(&mut lane, &mut stock, &vec![0xa6; absorbed * 8]);
            absorb(&mut lane, &mut stock, &[]);
            squeeze(&mut lane, &mut stock, squeezed * 8);
            squeeze(&mut lane, &mut stock, 0);
            absorb(&mut lane, &mut stock, &[]);
            squeeze(&mut lane, &mut stock, 280);
            absorb(&mut lane, &mut stock, b"nextword");
            squeeze(&mut lane, &mut stock, 16);
        }
    }
}

/// A full absorbed block overwrites bytes 0..128 and no byte from 128 on. Byte 135, the
/// last byte of a SHA3-256 rate block, keeps its permuted value.
#[test]
fn absorption_writes_only_the_rate_lanes() {
    let bytes =
        |lanes: &[u64]| -> Vec<u8> { lanes.iter().flat_map(|lane| lane.to_le_bytes()).collect() };
    let mut lane = LaneKeccak::init(&SESSION);
    let _ = lane.squeeze(&mut [0; 8]);
    let before = bytes(&lane.inspect().lanes);
    let _ = lane.absorb(&[0xff; RATE_BYTES]);
    let after = lane.inspect();
    assert_eq!(after.absorb_pos, RATE_BYTES);
    let after = bytes(&after.lanes);
    assert_eq!(after[..RATE_BYTES], [0xff; RATE_BYTES]);
    assert_eq!(after[135], before[135]);
    assert_eq!(after[RATE_BYTES..], before[RATE_BYTES..]);
}

#[test]
fn padded_payloads_and_split_absorbs_preserve_stock_full_state() {
    for alignment in 0..=WORDS {
        for len in 0..=300 {
            let (mut lane, mut stock) = pair();
            squeeze(&mut lane, &mut stock, 8);
            absorb(&mut lane, &mut stock, &vec![0x39; alignment * 8]);
            let bytes: Vec<u8> = (0..len).map(|i| (i * 37 + 11) as u8).collect();
            let message = BytesMsg(&bytes);
            let encoded = message.encode();
            let encoded = encoded.as_ref();
            let middle = encoded.len() / 2;
            absorb(&mut lane, &mut stock, &encoded[..middle]);
            absorb(&mut lane, &mut stock, &[]);
            absorb(&mut lane, &mut stock, &encoded[middle..]);
            squeeze(&mut lane, &mut stock, 273);
        }
    }
}

#[test]
fn partial_lane_operations_match_the_byte_reference() {
    let (mut lane, mut stock) = pair();
    let message: Vec<u8> = (0..300).map(|i| (i * 19 + 3) as u8).collect();
    for chunk in message.chunks(3) {
        absorb(&mut lane, &mut stock, chunk);
        squeeze(&mut lane, &mut stock, 5);
        absorb(&mut lane, &mut stock, &message[..7]);
        squeeze(&mut lane, &mut stock, 131);
    }
}

#[cfg(feature = "prover-grinding")]
#[test]
fn prepared_pow_matches_stock_least_nonce_check_and_successor() {
    use super::prepare_public_grind;
    use crate::inspect_prover_lane;
    use jolt_transcript::{ProverState, ProverTranscript};
    use spongefish::SessionId;

    for absorbed in 0..=WORDS {
        for squeezed in [0, 1, WORDS - 1, WORDS] {
            let instance = [0x37u8; 8];
            let mut prover = ProverState::<LaneKeccak>::new(&SessionId::from(SESSION), &instance);
            let () = prover.verifier_message_as(8, |_| ());
            prover.public_message_as(&vec![0x76u8; absorbed * 8], |bytes| bytes.as_slice());
            if squeezed > 0 {
                let () = prover.verifier_message_as(squeezed * 8, |_| ());
            }
            let stock_prefix = || {
                let mut stock = StockKeccakInspection::new(&SESSION);
                stock.absorb(&instance);
                stock.squeeze(&mut [0; 8]);
                stock.absorb(&vec![0x76; absorbed * 8]);
                if squeezed > 0 {
                    stock.squeeze(&mut vec![0; squeezed * 8]);
                }
                stock
            };
            let before = inspect_prover_lane(&prover);
            let prepared = prepare_public_grind(&prover).unwrap();
            assert_eq!(before, inspect_prover_lane(&prover));
            assert!(prepared.nonce_word_index() < WORDS);
            if before.absorb_pos == RATE_BYTES {
                assert_eq!(prepared.nonce_word_index(), 0);
                let mut permuted = before.lanes;
                super::permute(&mut permuted);
                assert_eq!(prepared.lanes(), &permuted);
            }
            assert_eq!(prepared.search(0).unwrap(), None);
            assert!(prepared.search(58).is_err());
            let bits = 4;
            let nonce = prepared.search(bits).unwrap().unwrap();
            // Re-instantiate stock native states for each candidate, independently
            // replaying the public prefix rather than using prepared lane logic.
            let mut expected_nonce = None;
            for candidate in 0..=nonce {
                let mut reference = stock_prefix();
                reference.absorb(&candidate.to_le_bytes());
                let mut check = [0; 8];
                reference.squeeze(&mut check);
                assert_eq!(u64::from_le_bytes(check), prepared.check_word(candidate));
                if u64::from_le_bytes(check).trailing_zeros() >= 4 {
                    expected_nonce = Some(candidate);
                    break;
                }
            }
            assert_eq!(expected_nonce, Some(nonce));
            assert_eq!(prover.public_grind(bits).unwrap(), Some(nonce));
            let mut stock = stock_prefix();
            stock.absorb(&nonce.to_le_bytes());
            let mut check = [0; 8];
            stock.squeeze(&mut check);
            assert_eq!(u64::from_le_bytes(check), prepared.check_word(nonce));
            assert_eq!(inspect_prover_lane(&prover), stock.inspect());
            let next = prover.verifier_message::<[u8; 16]>();
            let mut expected = [0; 16];
            stock.squeeze(&mut expected);
            assert_eq!(next, expected);
            assert_eq!(inspect_prover_lane(&prover), stock.inspect());
        }
    }
}

#[cfg(feature = "prover-grinding")]
#[test]
fn prepared_pow_rejects_unaligned_prefix_without_changing_live_state() {
    use super::prepare_public_grind;
    use crate::inspect_prover_lane;
    use jolt_transcript::ProverState;
    use spongefish::SessionId;

    let mut prover = ProverState::<LaneKeccak>::new(&SessionId::from(SESSION), &[0u8; 8]);
    prover.public_message_as(&[0x13u8; 3], |bytes| bytes);
    let before = inspect_prover_lane(&prover);
    assert!(prepare_public_grind(&prover).is_err());
    assert_eq!(inspect_prover_lane(&prover), before);
}

#[test]
fn failed_pow_matches_stock_state_and_poisons_native_verifier() {
    use crate::inspect_verifier_lane;
    use jolt_transcript::{Transcript, VerifierState};
    use spongefish::SessionId;

    let instance = [0x6bu8; 8];
    let mut verifier = VerifierState::<LaneKeccak>::new(&SessionId::from(SESSION), &instance, &[]);
    let mut stock = StockKeccakInspection::new(&SESSION);
    stock.absorb(&instance);
    let failing_nonce = (0u64..256)
        .find(|nonce| {
            let mut reference = StockKeccakInspection::new(&SESSION);
            reference.absorb(&instance);
            reference.absorb(&nonce.to_le_bytes());
            let mut check = [0; 8];
            reference.squeeze(&mut check);
            u64::from_le_bytes(check) & 1 != 0
        })
        .unwrap();
    assert!(verifier.check_public_grind(1, Some(failing_nonce)).is_err());
    stock.absorb(&failing_nonce.to_le_bytes());
    stock.squeeze(&mut [0; 8]);
    assert_eq!(inspect_verifier_lane(&verifier), stock.inspect());
    assert!(verifier.check_eof().is_err());
}
