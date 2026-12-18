//! Bigint calls at and across chunk cuts.
use binary_jolt_arith::{Addon, Configuration, TraceExponent};
use binary_jolt_isa::{BigintFlavour, PortAccess, PortCall};
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    continuation::ChunkWitnesses,
    prover::{prove, wire_log},
    test_programs::asm,
};
use binary_jolt_transcript::schedule::Item;
use binary_jolt_verifier::{
    bitz::bridge::bigint_record::BigintRecordReduction,
    continuation::Continuation,
    error::BinaryJoltVerifierError,
    join::ChunkProof,
    program::ProgramMode,
    verifier::{verify, ByteAdmission, Single, VerifyRequest},
};
use common::constants::RAM_START_ADDRESS;
use jolt_field::F128;
use num_bigint::BigUint;

use crate::bitz::support::{
    chunks::{address, Fixture},
    guest::finish,
};

mod ecrecover;

// keep: (c) chunk expansion records the bigint quotient and slack from port words
#[test]
fn bigint_continuation_moves_the_whole_call_and_verifies_the_public_result() {
    const LOG_T: u8 = 5;
    let configuration = Configuration::RV64I.with(Addon::Xbigint);
    let mulmod = BigintFlavour::from_slot(0, false).unwrap().word();
    let mut words = vec![asm::auipc(20, 0), asm::addi(20, 20, -8)];
    address(&mut words, 10, RAM_START_ADDRESS + 0x2000);
    words.extend([
        asm::addi(11, 10, 32),
        asm::addi(12, 10, 64),
        asm::addi(2, 0, 2),
        asm::addi(3, 0, 7),
        asm::sd(10, 2, 0),
        asm::sd(11, 3, 0),
        mulmod,
    ]);
    words.resize(1 << LOG_T, asm::addi(0, 0, 0));
    words.extend([mulmod, asm::ld(17, 12, 0)]);
    finish(&mut words, 17);
    let fixture = Fixture::new(&words, configuration, ProgramMode::Public, LOG_T);
    assert_eq!(fixture.statement.device.outputs, 14_u64.to_le_bytes());

    let witnesses = fixture.witnesses();
    assert_bigint_expansion(&fixture, &witnesses);
    let [first, last] = &witnesses.chunks[..] else {
        panic!("expected two chunks, got {}", witnesses.chunks.len());
    };
    let [_, second_call] = fixture.ports.as_slice() else {
        panic!("expected two Xbigint port calls");
    };
    assert_eq!(second_call.cycle, 1 << LOG_T);
    assert_eq!(
        first.statement.continuation.as_ref().unwrap().t_c(),
        Some(second_call.cycle as u64)
    );
    assert_eq!(
        first.witness.final_registers(),
        last.witness.initial_registers()
    );
    assert_eq!(last.witness.initial_registers().len(), 32);
    let expected_output = last.statement.device.outputs.clone();

    let (mut run, reductions) = wire_log::capture_bigint(|| fixture.prove_chunks(witnesses));
    let [first_proof, last_proof] = &mut run.chunks[..] else {
        panic!("expected two chunk proofs");
    };
    for chunk in [&*first_proof, &*last_proof] {
        assert_eq!(fixture.header(chunk).counts().unwrap().counts[0], 1);
    }

    let whole = TraceExponent::try_from(u64::from(LOG_T + 1)).unwrap();
    let single = fixture.witnesses_with(whole, &fixture.ports).unwrap();
    let [single] = &single.chunks[..] else {
        panic!("expected one chunk, got {}", single.chunks.len());
    };
    assert!(single.statement.continuation.is_none());
    assert_eq!(single.statement.device.outputs, expected_output);
    let proof = prove(
        &fixture.preprocessing,
        &single.statement,
        &single.witness,
        &BinaryJoltBackend::optimized(),
    )
    .unwrap();
    verify(VerifyRequest::bytes(
        fixture.preprocessing.verifier(),
        &single.statement,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .unwrap();

    assert_unaligned_cut_rejected(&fixture, first_proof);
    assert_eq!(reductions.len(), 2);
    assert_wrong_local_pointer_rejected(
        &fixture,
        last_proof,
        run.logs.last().unwrap(),
        &reductions[1],
    );

    let committed = Fixture::new(&words, configuration, ProgramMode::Committed, LOG_T);
    let witnesses = committed.witnesses();
    assert_bigint_expansion(&committed, &witnesses);
    let run = committed.prove_chunks(witnesses);
    assert_eq!(run.chunks.len(), 2);
    for chunk in &run.chunks {
        assert_eq!(committed.header(chunk).counts().unwrap().counts[0], 1);
    }
}

fn assert_bigint_expansion(fixture: &Fixture, serial: &ChunkWitnesses) {
    fn integer(words: &[u64]) -> BigUint {
        BigUint::from_bytes_le(
            &words
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect::<Vec<_>>(),
        )
    }

    let actual = fixture.assert_expansion(serial);
    for chunk in &actual {
        let witness = &chunk.witness;
        let records = &witness.execution_records_for_test().unwrap().bigint;
        assert_eq!(records.len(), witness.port_calls().len());
        for (record, event) in records.iter().zip(witness.port_calls()) {
            let PortCall::Bigint(flavour) = event.call else {
                panic!("expected a bigint call")
            };
            let mut inputs = event
                .call
                .ports()
                .zip(&event.ports)
                .filter(|(abi, _)| matches!(abi.access, PortAccess::Read(_)))
                .map(|(_, port)| integer(&port.pre_words));
            let first = inputs.next().unwrap();
            let modulus = integer(&record.flavour.modulus());
            let result = integer(record.outputs.result());
            let one = BigUint::from(1_u8);
            let numerator = if flavour.is_inverse() {
                &result * first - &one
            } else {
                first * inputs.next().unwrap()
            };
            assert_eq!(record.cycle, event.cycle);
            assert_eq!(integer(record.outputs.quotient()), numerator / &modulus);
            assert_eq!(integer(record.outputs.slack()), modulus - one - result);
        }
    }
}

fn assert_unaligned_cut_rejected(fixture: &Fixture, first: &ChunkProof) {
    let mut statement = first.statement.clone();
    let Some(Continuation::First { pc_out, .. }) = &mut statement.continuation else {
        panic!("expected First chunk");
    };
    *pc_out |= 1;
    assert!(matches!(
        fixture.verify(&statement, &first.proof),
        Err(BinaryJoltVerifierError::ContinuationStatement { check: 4 })
    ));
}

fn assert_wrong_local_pointer_rejected(
    fixture: &Fixture,
    last: &mut ChunkProof,
    log: &[Item],
    reduction: &BigintRecordReduction,
) {
    let checked = fixture.checked(last);
    let pointer = checked.families().bigint_placement().unwrap().classes()[0]
        .pointer()
        .unwrap()
        .pointer();
    let encode = |cycle| {
        let raw = pointer
            .indicators(cycle)
            .unwrap()
            .into_iter()
            .map(|set| F128::from_raw(u128::from(set)))
            .collect::<Vec<_>>();
        reduction.outputs_from_indicators(&[], &raw).unwrap()
    };
    let local = encode(0);
    let wrong = encode(1);
    assert_ne!(local, wrong);
    let outputs = log
        .iter()
        .filter(|item| item.label == "memory.bytecode" && item.kind == "output")
        .collect::<Vec<_>>();
    let terminal = outputs
        .windows(local.len())
        .find(|window| {
            window
                .iter()
                .zip(&local)
                .all(|(item, value)| last.proof[item.range.clone()] == value.to_raw().to_le_bytes())
        })
        .unwrap();
    for (item, value) in terminal.iter().zip(wrong) {
        last.proof[item.range.clone()].copy_from_slice(&value.to_raw().to_le_bytes());
    }
    let error = fixture.verify(&last.statement, &last.proof).err().unwrap();
    let BinaryJoltVerifierError::Batch { batch, source } = &error else {
        panic!("{error:?}");
    };
    assert_eq!(*batch, "memory.bytecode");
    assert!(matches!(
        source.as_ref(),
        BinaryJoltVerifierError::TerminalMismatch {
            batch: "memory.bytecode"
        }
    ));
}
