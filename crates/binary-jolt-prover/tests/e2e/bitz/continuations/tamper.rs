//! Relabelled, moved, replayed and malformed records in a chunk, and invalid joins.
use std::sync::Arc;

use binary_jolt_arith::{integer::MOpcode, Addon, KeccakCall};
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    continuation::{
        capacity::{CapacityPolicy, CapacityProfile},
        ChunkWitness, ChunkingError,
    },
    error::BinaryJoltProverError,
    integer::IntegerRecords,
    prover::prove,
    test_programs::asm,
};
use binary_jolt_verifier::{
    admission::descriptor::{envelope::REGISTERED_PREFIX_BYTES, rows, DomainError},
    advice::AdvicePolicy,
    bitz::{
        auxiliary::AuxError,
        front::{plan, FrontError},
    },
    continuation::Role,
    error::{BinaryJoltVerifierError, ProofDecodeError},
    format::PREFIX_BYTES,
    join::{compose, ChunkBytes, FlatBytes, FlatDecoded, JoinError, NoObserver},
    program::ProgramMode,
    proof::{
        inspect,
        stream::{ProofReads, ReadSection},
        write_header,
    },
    statement::CheckedInputs,
    whir::error::WhirError,
};
use common::constants::RAM_START_ADDRESS;
use jolt_verifier::VerifierError;

use crate::{
    bitz::{
        fixture::binary_word,
        support::{
            chunks::{address, Fixture},
            guest::{finish, immediate, instruction, operands},
            MODES, RV64IM,
        },
        tamper_matrix::change_original_opening,
    },
    record_block::RecordBlock,
};

fn integer_middle_chunk(mode: ProgramMode) -> (Fixture, ChunkWitness, Vec<u8>) {
    let configuration = RV64IM;
    let mut words = vec![asm::auipc(20, 0), asm::addi(20, 20, -8)];
    words.resize(20, asm::addi(0, 0, 0));
    words.extend([
        binary_word(0x33, 1, 0, 10, 0, 0),
        binary_word(0x33, 1, 0, 11, 0, 0),
        binary_word(0x33, 1, 3, 12, 0, 0),
        asm::add(11, 0, 0),
    ]);
    words.resize(34, asm::addi(0, 0, 0));
    finish(&mut words, 12);
    let fixture = Fixture::new(&words, configuration, mode, 4);
    let mut witnesses = fixture.witnesses();
    assert_eq!(witnesses.chunks.len(), 3);
    let chunk = witnesses.chunks.remove(1);
    assert_eq!(
        chunk.statement.continuation.as_ref().unwrap().role(),
        Role::Middle
    );
    let records = chunk.witness.integer_records().unwrap();
    assert_eq!(records.cycles(MOpcode::MUL), [4, 5]);
    assert_eq!(records.cycles(MOpcode::MULHU), [6]);
    let proof = prove(
        &fixture.preprocessing,
        &chunk.statement,
        &chunk.witness,
        &BinaryJoltBackend::optimized(),
    )
    .unwrap();
    let _ = fixture.verify(&chunk.statement, &proof).unwrap();
    (fixture, chunk, proof)
}

fn assert_advice_coverage_rejection(fixture: &Fixture, chunk: &ChunkWitness) {
    let error = prove(
        &fixture.preprocessing,
        &chunk.statement,
        &chunk.witness,
        &BinaryJoltBackend::optimized(),
    )
    .err()
    .unwrap();
    assert!(
        matches!(&error, BinaryJoltProverError::Verifier(BinaryJoltVerifierError::Verifier(
            VerifierError::StageClaimSumcheckFailed { stage, reason }
        )) if stage == "router.cycles" && reason == "advice coverage disagrees with Advice(r_3)"),
        "unexpected checked chunk rejection: {error:?}"
    );
}

#[test]
fn middle_chunk_rejects_equal_total_admissible_class_relabelling() {
    for mode in MODES {
        let (fixture, mut chunk, mut proof) = integer_middle_chunk(mode);
        let original = chunk.witness.integer_records().unwrap();
        // All operands and results are zero, so both class interpretations satisfy arithmetic.
        let relabelled = IntegerRecords::new(&[
            (4, MOpcode::MULHU, original.advice(MOpcode::MUL)[0]),
            (5, MOpcode::MUL, original.advice(MOpcode::MUL)[1]),
            (6, MOpcode::MULHU, original.advice(MOpcode::MULHU)[0]),
        ])
        .unwrap();
        assert_eq!(relabelled.len(), original.len());
        assert_eq!(relabelled.counts()[MOpcode::MUL as usize], 1);
        assert_eq!(relabelled.counts()[MOpcode::MULHU as usize], 2);
        let counts = relabelled.counts().map(|count| count as u64);
        let header = inspect(&proof, fixture.preprocessing.verifier(), &chunk.statement).unwrap();
        let checked = CheckedInputs::of_header(
            fixture.preprocessing.verifier(),
            &chunk.statement,
            header.log_T(),
            header.log_K_ram(),
            header.exponents(),
            header.final_pc(),
        )
        .unwrap()
        .with_integer_counts(&counts)
        .unwrap();
        assert!(plan(checked.families()).unwrap().is_some());
        let mut revised = *header.counts().unwrap();
        revised.integer_counts = counts;
        let mut changed = Vec::new();
        write_header(&checked, None, &revised, |_, _, bytes| {
            changed.extend_from_slice(bytes);
        })
        .unwrap();
        changed.extend_from_slice(&proof[header.body_offset()..]);
        proof = changed;
        assert!(fixture.verify(&chunk.statement, &proof).is_err());
        chunk
            .witness
            .replace_integer_records_for_test(Arc::new(relabelled));
        let profile = CapacityProfile::new(checked.records().unwrap());
        chunk.witness = chunk
            .witness
            .with_capacity_policy(CapacityPolicy::Profile(profile));
        let relabelled_proof = prove(
            &fixture.preprocessing,
            &chunk.statement,
            &chunk.witness,
            &BinaryJoltBackend::optimized(),
        )
        .unwrap();
        let header = inspect(
            &relabelled_proof,
            fixture.preprocessing.verifier(),
            &chunk.statement,
        )
        .unwrap();
        assert_eq!(header.records(), checked.records().unwrap());
        assert!(fixture.verify(&chunk.statement, &relabelled_proof).is_err());
    }
}

#[test]
fn middle_chunk_rejects_a_record_moved_to_an_in_range_local_cycle() {
    for mode in MODES {
        let (fixture, mut chunk, _) = integer_middle_chunk(mode);
        let original = Arc::clone(chunk.witness.integer_records().unwrap());
        let native_bits = Arc::clone(chunk.witness.bits());
        let moved = IntegerRecords::new(&[
            (4, MOpcode::MUL, original.advice(MOpcode::MUL)[0]),
            (6, MOpcode::MULHU, original.advice(MOpcode::MULHU)[0]),
            (7, MOpcode::MUL, original.advice(MOpcode::MUL)[1]),
        ])
        .unwrap();
        assert_eq!(moved.counts(), original.counts());
        assert_eq!(moved.cycles(MOpcode::MUL), [4, 7]);
        assert_eq!(
            moved.cycles(MOpcode::MULHU),
            original.cycles(MOpcode::MULHU)
        );
        for opcode in MOpcode::ALL {
            assert_eq!(moved.advice(opcode), original.advice(opcode));
        }
        assert!(moved.all_cycles().iter().all(|&cycle| u64::from(cycle)
            < chunk
                .statement
                .continuation
                .as_ref()
                .unwrap()
                .t_c()
                .unwrap()));
        for cycle in [5, 7] {
            let words = chunk.witness.cycle_words(cycle).unwrap();
            assert_eq!(
                (words.rs1_value, words.rs2_value, words.rd_pre_value),
                (0, 0, 0)
            );
        }
        chunk
            .witness
            .replace_integer_records_for_test(Arc::new(moved));
        assert!(Arc::ptr_eq(&native_bits, chunk.witness.bits()));
        assert_advice_coverage_rejection(&fixture, &chunk);
    }
}

fn keccak_cut_words() -> Vec<u32> {
    let mut words = operands(3, 5);
    address(&mut words, 10, RAM_START_ADDRESS + 0x2000);
    words.extend([asm::addi(11, 10, 256), asm::addi(12, 10, 512)]);
    words.resize(63, asm::addi(0, 0, 0));
    words.extend([KeccakCall::KeccakFXor.word(), instruction(MOpcode::MUL, 17)]);
    words.extend(std::iter::repeat_n(asm::addi(0, 0, 0), 70));
    finish(&mut words, 17);
    words
}

// keep: (e) the call at a cut is proved in one chunk and omitted or duplicate port records reject
#[test]
fn keccak_keeps_calls_indivisible_and_rejects_malformed_records() {
    let configuration = RV64IM.with(Addon::Xkeccak);
    for mode in MODES {
        let words = keccak_cut_words();
        let fixture = Fixture::new(&words, configuration, mode, 6);
        assert_eq!(fixture.statement.device.outputs, 15_u64.to_le_bytes());
        let [call] = fixture.ports.as_slice() else {
            panic!("expected one Keccak port call");
        };
        let run = fixture.prove();
        let [first, middle, last] = run.chunks.as_slice() else {
            panic!("expected three chunks");
        };
        assert_eq!(
            first.statement.continuation.as_ref().unwrap().t_c(),
            Some((call.cycle + 1) as u64)
        );
        assert!(fixture.has_keccak(first));
        assert!(!fixture.has_keccak(middle));
        assert!(!fixture.has_keccak(last));

        assert!(matches!(
            fixture.witnesses_with(fixture.log_t, &[call.clone(), call.clone()]),
            Err(ChunkingError::Dimension)
        ));
        assert!(matches!(
            fixture.witnesses_with(fixture.log_t, &[]),
            Err(ChunkingError::MissingPort { cycle }) if cycle == call.cycle
        ));
    }
}

#[test]
fn benchmark_row_joins_three_chunks_and_rejects_invalid_certificates_or_output() {
    let configuration = RV64IM.with(Addon::Zicclsm).with(Addon::Xkeccak);
    let row = rows::benchmark(configuration, 2).unwrap();
    let fixture = Fixture::with_row(&keccak_cut_words(), ProgramMode::Committed, 6, &row);
    let mut run = fixture.prove();
    assert_eq!(run.chunks.len(), 3);
    let mut execution = fixture.execution(3);
    execution.statement.device.outputs = 15_u64.to_le_bytes().to_vec();
    let verifier = fixture.preprocessing.verifier();
    run.join_as(&fixture, &execution).unwrap();
    let mut wires = run
        .chunks
        .iter()
        .map(|chunk| chunk.proof.clone())
        .collect::<Vec<_>>();
    let check_bytes = |wires: &[Vec<u8>]| {
        let chunks = wires
            .iter()
            .zip(&run.chunks)
            .map(|(bytes, chunk)| ChunkBytes {
                statement: &chunk.statement,
                proof: bytes,
            })
            .collect::<Vec<_>>();
        compose(
            FlatBytes {
                preprocessing: verifier,
                execution: &execution,
                chunks: &chunks,
                certificates: &[&[], &[]],
                policy: AdvicePolicy::Forbid,
                expected_advice: None,
                expected_halt_pc: None,
            },
            NoObserver,
        )
    };
    assert!(matches!(
        check_bytes(&wires),
        Err(JoinError::Certificate { cut: 1, .. })
    ));
    let retired =
        hex::decode("163ac3fb10e8db41f8047b374da4671170ade80e03ff568200aa09d792508584").unwrap();
    wires[1][PREFIX_BYTES..REGISTERED_PREFIX_BYTES].copy_from_slice(&retired);
    wires[1].truncate(REGISTERED_PREFIX_BYTES);
    assert!(matches!(
        inspect(&wires[1], verifier, &run.chunks[1].statement),
        Err(BinaryJoltVerifierError::ProofDecode(
            ProofDecodeError::Descriptor(DomainError::Context("header registration"))
        ))
    ));
    assert!(matches!(
        check_bytes(&wires),
        Err(JoinError::Chunk { chunk: 1, source }) if matches!(
            *source,
            BinaryJoltVerifierError::ProofDecode(ProofDecodeError::Descriptor(DomainError::Context("header registration")))
        )
    ));
    assert!(matches!(
        compose(
            FlatDecoded::new(verifier, &execution, &run.chunks, &run.certificates[..1]),
            NoObserver
        ),
        Err(JoinError::Shape)
    ));
    run.certificates.swap(0, 1);
    assert!(matches!(
        run.join_as(&fixture, &execution),
        Err(JoinError::Certificate { cut: 1, .. })
    ));
    run.certificates.swap(0, 1);
    execution.statement.device.outputs = 16_u64.to_le_bytes().to_vec();
    assert!(matches!(
        run.join_as(&fixture, &execution),
        Err(JoinError::SharedStatement { chunk: 0 })
    ));
}

#[test]
fn chunks_reject_wrong_registration_class_ram_role_and_original_source() {
    let configuration = RV64IM;
    for mode in MODES {
        let mut words = operands(-21, 3);
        words.push(instruction(MOpcode::MUL, 10));
        words.resize(20, asm::addi(0, 0, 0));
        finish(&mut words, 10);
        let fixture = Fixture::new(&words, configuration, mode, 4);
        let run = fixture.prove();
        let first = &run.chunks[0];
        let verify_integer = |bytes: &[u8]| fixture.verify(&first.statement, bytes);
        for digest in [0, 0xff] {
            let mut changed = first.proof.clone();
            changed[PREFIX_BYTES..REGISTERED_PREFIX_BYTES].fill(digest);
            assert!(matches!(
                verify_integer(&changed),
                Err(BinaryJoltVerifierError::ProofDecode(
                    ProofDecodeError::Descriptor(DomainError::Context("header registration"))
                ))
            ));
        }
        let mut changed = first.proof.clone();
        let header = inspect(
            &first.proof,
            fixture.preprocessing.verifier(),
            &first.statement,
        )
        .unwrap();
        let block = RecordBlock::read(&first.proof, REGISTERED_PREFIX_BYTES + 2, header.records());
        let id = 6 + MOpcode::MUL as u8;
        let count = block.count(id).unwrap();
        changed[block.capacity(id).unwrap()].copy_from_slice(&(1u32 << 21).to_le_bytes());
        changed[count].copy_from_slice(&(1u32 << 21).to_le_bytes());
        assert!(matches!(
            verify_integer(&changed),
            Err(BinaryJoltVerifierError::InvalidHeader(
                DomainError::Resource("live cycles")
            ))
        ));
        let mut foreign = first.statement.clone();
        foreign.continuation = None;
        assert!(fixture.verify(&foreign, &first.proof).is_err());
        let mut changed = first.proof.clone();
        changed[REGISTERED_PREFIX_BYTES + 1] = 21;
        assert!(matches!(
            verify_integer(&changed),
            Err(BinaryJoltVerifierError::RamTooLarge)
        ));
        let mut changed = first.proof.clone();
        assert!(change_original_opening(
            &mut changed,
            &run.logs[0],
            false,
            &fixture.checked(first)
        ));
        let error = verify_integer(&changed).err().unwrap();
        assert!(
            matches!(error, BinaryJoltVerifierError::Opening(_)),
            "{error:?}"
        );
    }
}

#[test]
fn auxiliary_roots_are_local_and_open_before_receipt_sealing() {
    let configuration = RV64IM;
    let mut words = operands(-21, 3);
    immediate(&mut words, 12, 40_000);
    words.extend([
        instruction(MOpcode::DIV, 10),
        asm::addi(12, 12, -1),
        asm::bne(12, 0, -8),
    ]);
    finish(&mut words, 10);
    for mode in MODES {
        let fixture = Fixture::new(&words, configuration, mode, 16);
        assert_eq!(
            fixture.statement.device.outputs,
            (-7_i64 as u64).to_le_bytes()
        );
        let run = fixture.prove();
        assert_eq!(run.chunks.len(), 2);
        assert_eq!(
            run.chunks
                .iter()
                .map(|chunk| fixture.counts(chunk)[MOpcode::DIV as usize])
                .sum::<u64>(),
            40_000
        );
        let aux = |index: usize| {
            run.logs[index]
                .iter()
                .filter(|item| matches!(item.label, "bitz.auxiliary" | "bitz.auxiliary.samples"))
                .map(|item| item.range.clone())
                .collect::<Vec<_>>()
        };
        let first_aux = aux(0);
        let next_aux = aux(1);
        let first = &run.chunks[0];
        assert_ne!(
            &first.proof[first_aux[0].clone()],
            &run.chunks[1].proof[next_aux[0].clone()]
        );
        let mut changed = first.proof.clone();
        assert_eq!(first_aux.len(), next_aux.len());
        for (target, source) in first_aux.into_iter().zip(next_aux) {
            changed[target].copy_from_slice(&run.chunks[1].proof[source]);
        }
        let error = fixture.verify(&first.statement, &changed).err().unwrap();
        assert!(
            matches!(error, BinaryJoltVerifierError::Integer(_)),
            "{error:?}"
        );

        let reads =
            ProofReads::capture(|| fixture.verify(&first.statement, &first.proof).map(|_| ()))
                .unwrap();
        let start = reads.section_start(ReadSection::AuxiliaryOpening).unwrap();
        let leaf = run.logs[0]
            .iter()
            .find(|item| item.label == "whir.leaves" && item.range.start >= start)
            .unwrap();
        changed = first.proof.clone();
        changed[leaf.range.start] ^= 1;
        let error = fixture.verify(&first.statement, &changed).err().unwrap();
        assert!(
            matches!(
                error,
                BinaryJoltVerifierError::Integer(FrontError::Auxiliary(AuxError::Whir(
                    WhirError::MerkleAuthentication { level: 0 },
                )))
            ),
            "{error:?}"
        );
    }
}
