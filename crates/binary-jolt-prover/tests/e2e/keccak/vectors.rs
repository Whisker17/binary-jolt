use binary_jolt_arith::{keccak::KeccakCallExt, records::KeccakRecord, KeccakCall};
use binary_jolt_isa::{PortAccess, PortCall};
use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_verifier::{error::BinaryJoltVerifierError, program::ProgramMode};
use common::constants::RAM_START_ADDRESS;
use jolt_verifier::VerifierError;

use super::{check_roundtrip, fixture, Prepared, XKECCAK};
use crate::asm;

#[path = "../../../../binary-jolt-keccak/tests/vectors/fixture.rs"]
mod published;
#[path = "../../support/keccak/vectors.rs"]
mod states;
use states::BUFFER_OFFSET;

pub(super) fn prepare(flavour: KeccakCall, mode: ProgramMode) -> Prepared {
    fixture::prepare(&states::guest(flavour), XKECCAK, mode, &[], None)
}

// keep: (d) every flavour proves the published permutation vectors in both program modes
#[test]
fn published_vectors_roundtrip_for_every_flavour() {
    for flavour in KeccakCall::ALL {
        for mode in [ProgramMode::Public, ProgramMode::Committed] {
            semantic_roundtrip(flavour, mode);
        }
    }
}

fn semantic_roundtrip(flavour: KeccakCall, mode: ProgramMode) {
    let prepared = prepare(flavour, mode);
    assert_eq!(prepared.flavours, [flavour, flavour]);
    let cases = states::cases(flavour);
    let records = prepared.port_records();
    for (index, ((record, facts), case)) in
        records.iter().zip(&prepared.ports).zip(&cases).enumerate()
    {
        let input = KeccakRecord::input_from_ports(flavour, &facts.ports);
        let output = KeccakRecord::complete(record.s12);
        assert_eq!(&input[..25], case.input, "input {index}, {flavour:?}");
        assert_eq!(&output[..25], case.output, "output {index}, {flavour:?}");
        let mut message = [0; 17];
        for (abi, port) in facts.call.ports().zip(&facts.ports) {
            if matches!(abi.access, PortAccess::Read(_)) {
                message[abi.record_first_word..abi.record_first_word + abi.words]
                    .copy_from_slice(&port.pre_words);
            }
        }
        assert_eq!(message, case.message);
        if matches!(flavour, KeccakCall::KeccakF | KeccakCall::KeccakFXor) {
            assert_eq!(&record.s12[..25], published::published_states()[index][12]);
        }
        for state in [&input, &record.s12, &output] {
            assert_eq!(&state[25..], &[0; 7]);
        }
        let address = RAM_START_ADDRESS + BUFFER_OFFSET + 1024 * index as u64;
        let (address, count) = if matches!(flavour, KeccakCall::KeccakF | KeccakCall::KeccakFXor) {
            (address, 25)
        } else {
            (address + 512, 4)
        };
        let first = ((address - prepared.witness.layout().lowest_address()) / 8) as usize;
        assert_eq!(
            &prepared.witness.final_ram()[first..first + count],
            &case.output[..count]
        );
    }
    check_roundtrip(&prepared);
}

// keep: (e) an altered message word or a swapped hash domain is refused before proving
#[test]
fn actual_message_and_hash_domain_mutations_fail_the_full_path() {
    for (flavour, swapped) in [
        (KeccakCall::Sha3_256_64, KeccakCall::Keccak256_64),
        (KeccakCall::Keccak256_64, KeccakCall::Sha3_256_64),
    ] {
        let prepared = prepare(flavour, ProgramMode::Committed);
        assert_ne!(
            flavour.initialization_constant(8),
            swapped.initialization_constant(8)
        );
        assert_eq!(flavour.initialization_constant(16), 1 << 63);
        let mut calls = prepared.ports.clone();
        calls[0].ports[0].pre_words[0] ^= 1;
        assert!(matches!(
            prepared.replay_ports(&calls),
            Err(BinaryJoltProverError::RamPortPreValue { cycle, id, .. })
                if cycle == calls[0].cycle && id.port == 0 && id.lane == 0
        ));
        let mut calls = prepared.ports.clone();
        calls[0].call = PortCall::Keccak(swapped);
        let error = prepared.replay_ports(&calls).err().unwrap();
        assert!(
            matches!(&error, BinaryJoltProverError::Verifier(BinaryJoltVerifierError::Verifier(
                VerifierError::StageClaimSumcheckFailed { stage, reason },
            )) if stage == "family" && reason.contains("delta is not pre XOR O")),
            "{flavour:?}: {error:?}"
        );
    }
}
