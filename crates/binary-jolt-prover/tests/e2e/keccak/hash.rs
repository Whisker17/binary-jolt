use binary_jolt_arith::{records::KeccakRecord, TraceExponent};
use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_verifier::{error::BinaryJoltVerifierError, program::ProgramMode};
use jolt_verifier::VerifierError;

use super::{fixture, stream_roundtrip};

#[path = "../../support/keccak/hash.rs"]
mod hashes;
pub(super) use hashes::CASES;

// keep: (c) twelve compiled hash shapes match the independent SHA3 and Keccak implementations
#[test]
fn compiled_hash_tails_match_independent_sha3_and_keccak_with_real_call_buffers() {
    for case in CASES {
        let prepared = case.prepare(ProgramMode::Public);
        // Public proofs open at the tier K6 admits; no padding stands in for a refusal.
        assert_eq!(
            prepared.witness.trace_exponent().unwrap(),
            TraceExponent::try_from(u64::from(prepared.unpadded_log_t)).unwrap()
        );
        case.assert_execution(&prepared);
    }
}

// keep: (a) compiled node and leaf hashes of both domains prove in both program modes
#[test]
fn compiled_node_and_leaf_hashes_roundtrip() {
    for case in &CASES[..4] {
        for mode in [ProgramMode::Public, ProgramMode::Committed] {
            let prepared = case.prepare(mode);
            case.assert_execution(&prepared);
            let proof = prepared.prove().unwrap();
            let _ = stream_roundtrip(
                &proof,
                prepared.preprocessing.verifier(),
                &prepared.statement,
            );
        }
    }
}

// keep: (e) altered tail padding and an extended port are refused against guest memory
#[test]
fn compiled_leaf_tail_padding_and_padded_lanes_are_authenticated_against_guest_memory() {
    let prepared = CASES[2].prepare(ProgramMode::Committed);
    for (word, mask) in [(13, 0x07), (16, 1 << 63)] {
        let mut calls = prepared.ports.clone();
        calls[3].ports[1].pre_words[word] ^= mask;
        let error = prepared.replay_ports(&calls).err().unwrap();
        assert!(
            matches!(
                &error,
                BinaryJoltProverError::RamPortPreValue { cycle, id, .. }
                    if *cycle == calls[3].cycle && id.port == 1 && id.lane == word
            ),
            "{error:?}"
        );
    }
    let records = prepared.port_records();
    assert_eq!(&KeccakRecord::complete(records[3].s12)[25..], &[0; 7]);
    let mut calls = prepared.ports.clone();
    let state = &mut calls[3].ports[0];
    assert_eq!(state.pre_words.len(), 25);
    let adjacent = state.first_address + 25 * 8;
    let word = ((adjacent - prepared.witness.layout().lowest_address()) / 8) as usize;
    state.pre_words.push(prepared.witness.final_ram()[word]);
    state.xor_deltas.as_mut().unwrap().push(1);
    assert!(matches!(
        prepared.replay_ports(&calls),
        Err(BinaryJoltProverError::Verifier(BinaryJoltVerifierError::Verifier(
            VerifierError::StageClaimSumcheckFailed { ref stage, ref reason }
        ))) if stage == "family" && reason == "port 0's word count differs from the flavour table"
    ));
}
