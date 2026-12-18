use super::super::Fixture;
use super::{asm, chunks::prove_run, trace_program, Traced};
use crate::forged::assert_semantic_batch_rejection;
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    continuation::{ChunkBuilder, ChunkingError},
    error::BinaryJoltProverError,
    prover::{prove, prove_admitted_imported, CpuBackend},
};
use binary_jolt_verifier::join::{compose, FlatBytes, FlatDecoded, NoObserver};
use binary_jolt_verifier::{
    admission::descriptor::{
        rows::{self, RV64IM_ZICCLSM_XKECCAK},
        RegistrationDescriptor,
    },
    advice::AdvicePolicy,
    continuation::Role,
    error::BinaryJoltVerifierError,
    format::PREFIX_BYTES,
    join::{ChunkBytes, ChunkProof, ExecutionStatement, JoinError},
    preprocessing::VerifierPreprocessing,
    proof::{
        inspect,
        stream::{ProofReads, ReadSection},
    },
    snapshot::SnapshotCertificate,
    verifier::{verify, VerifyRequest},
    whir::WhirBits,
};
use common::{
    constants::RAM_START_ADDRESS,
    jolt_device::{MemoryConfig, MemoryLayout},
};

struct Package<'a> {
    preprocessing: &'a VerifierPreprocessing<WhirBits>,
    execution: &'a ExecutionStatement,
    chunks: &'a [ChunkProof],
    certificates: &'a [SnapshotCertificate],
    proofs: &'a [Vec<u8>],
    joins: &'a [Vec<u8>],
}

impl Package<'_> {
    fn check(&self, policy: AdvicePolicy, halt: Option<u64>, accepted: bool) {
        let [typed, wire] = self.verify(policy, halt);
        assert_eq!(typed.is_ok(), accepted, "typed: {typed:?}");
        assert_eq!(wire.is_ok(), accepted, "wire: {wire:?}");
    }

    fn verify(&self, policy: AdvicePolicy, halt: Option<u64>) -> [Result<(), JoinError>; 2] {
        assert_eq!(self.chunks.len(), self.proofs.len());
        assert_eq!(self.certificates.len(), self.joins.len());
        let typed = compose(
            FlatDecoded {
                preprocessing: self.preprocessing,
                execution: self.execution,
                chunks: self.chunks,
                certificates: self.certificates,
                policy,
                expected_halt_pc: halt,
            },
            NoObserver,
        );
        let chunks = self
            .chunks
            .iter()
            .zip(self.proofs)
            .map(|(chunk, proof)| ChunkBytes {
                statement: &chunk.statement,
                proof,
            })
            .collect::<Vec<_>>();
        let certificates = self.joins.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let wire = compose(
            FlatBytes {
                preprocessing: self.preprocessing,
                execution: self.execution,
                chunks: &chunks,
                certificates: &certificates,
                policy,
                expected_advice: None,
                expected_halt_pc: halt,
            },
            NoObserver,
        );
        [typed, wire]
    }
}

fn encoded_chunks(chunks: &[ChunkProof]) -> Vec<Vec<u8>> {
    chunks.iter().map(|chunk| chunk.proof.clone()).collect()
}

/// A program that copies the advice word to the output, runs `padding` no-ops
/// and ends at `jolt.success`, traced to its real rows. Returns the halt's PC.
fn result_then_padding(row: &RegistrationDescriptor, padding: usize) -> (Traced, u64) {
    let config = MemoryConfig {
        max_input_size: 0,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 8,
        stack_size: 256,
        heap_size: 0x1000,
        program_size: Some(0x1000),
    };
    let memory = MemoryLayout::try_new(&config).unwrap();
    let offset =
        |address| i32::try_from(i128::from(address) - i128::from(RAM_START_ADDRESS)).unwrap();
    let mut words = vec![
        asm::auipc(20, 0),
        asm::ld(6, 20, offset(memory.untrusted_advice_start)),
        asm::sd(20, 6, offset(memory.output_start)),
    ];
    words.resize(words.len() + padding, asm::addi(0, 0, 0));
    let halt = RAM_START_ADDRESS + 4 * words.len() as u64;
    words.push(asm::jolt_success());
    let mut traced = trace_program(row, config, &words, &23_u64.to_le_bytes(), 6, true);
    assert_eq!(traced.statement.device.outputs, 23_u64.to_le_bytes());
    assert_eq!(traced.execution.final_pc(), halt);
    let rows = traced
        .execution
        .facts
        .iter()
        .position(|fact| fact.next_pc == halt)
        .unwrap()
        + 1;
    traced.execution.facts.truncate(rows);
    (traced, halt)
}

// keep: (e) a one-chunk join enforces the advice policy and identity
#[test]
fn joined_single_applies_cap_presence_and_identity_before_dispatch() {
    let row = rows::continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK).unwrap();
    let (traced, halt) = result_then_padding(&row, 0);
    let mut run = prove_run(&traced, &23_u64.to_le_bytes(), 1).unwrap();
    assert_eq!(run.chunks.len(), 1);
    assert!(run.chunks[0].statement.continuation.is_none());
    assert_eq!(run.certificates.len(), 0);
    let preprocessing = traced.preprocessing.verifier();
    let mut proofs = encoded_chunks(&run.chunks);
    let mut execution = ExecutionStatement {
        statement: traced.statement.clone(),
        n_max: 1,
    };
    let check = |execution: &ExecutionStatement,
                 chunks: &[ChunkProof],
                 proofs: &[Vec<u8>],
                 certificates: &[SnapshotCertificate],
                 joins: &[Vec<u8>],
                 policy,
                 accepted| {
        Package {
            preprocessing,
            execution,
            chunks,
            certificates,
            proofs,
            joins,
        }
        .check(policy, Some(halt), accepted);
    };
    for policy in [AdvicePolicy::Permit, AdvicePolicy::Require] {
        check(&execution, &run.chunks, &proofs, &[], &[], policy, true);
    }
    check(
        &execution,
        &run.chunks,
        &proofs,
        &[],
        &[],
        AdvicePolicy::Forbid,
        false,
    );
    Package {
        preprocessing,
        execution: &execution,
        chunks: &run.chunks,
        certificates: &[],
        proofs: &proofs,
        joins: &[],
    }
    .check(AdvicePolicy::Require, Some(halt + 4), false);
    execution.n_max = 0;
    check(
        &execution,
        &run.chunks,
        &proofs,
        &[],
        &[],
        AdvicePolicy::Permit,
        false,
    );
    execution.n_max = 2;
    check(
        &execution,
        &run.chunks,
        &proofs,
        &[],
        &[],
        AdvicePolicy::Require,
        false,
    );
    execution.n_max = 1;
    let first = &run.chunks[0];
    let reads = ProofReads::capture(|| {
        verify(VerifyRequest::required_bytes(
            preprocessing,
            &first.statement,
            &first.proof,
        ))
        .map(drop)
    })
    .unwrap();
    let start = reads.section_start(ReadSection::AdviceOpening).unwrap();
    let extra = SnapshotCertificate {
        opening: first.proof[start..].to_vec(),
    };
    check(
        &execution,
        &run.chunks,
        &proofs,
        std::slice::from_ref(&extra),
        &[vec![]],
        AdvicePolicy::Require,
        false,
    );
    run.chunks[0].proof[PREFIX_BYTES + 4] ^= 1;
    proofs[0][PREFIX_BYTES + 9] ^= 1;
    check(
        &execution,
        &run.chunks,
        &proofs,
        &[],
        &[],
        AdvicePolicy::Require,
        false,
    );
    run.chunks[0].proof[PREFIX_BYTES + 4] ^= 1;
    proofs[0][PREFIX_BYTES + 9] ^= 1;
    run.chunks[0].proof[PREFIX_BYTES..PREFIX_BYTES + 4].copy_from_slice(&2u32.to_le_bytes());
    proofs[0][PREFIX_BYTES..PREFIX_BYTES + 4].copy_from_slice(&2_u32.to_le_bytes());
    check(
        &execution,
        &run.chunks,
        &proofs,
        &[],
        &[],
        AdvicePolicy::Require,
        false,
    );
    let fixture = Fixture::new(&[], 8, 7, None, true);
    let proof = prove(
        &fixture.preprocessing,
        &fixture.statement,
        &fixture.witness,
        &BinaryJoltBackend::optimized(),
    )
    .unwrap();
    assert!(inspect(&proof, &fixture.preprocessing, &fixture.statement)
        .unwrap()
        .advice()
        .is_none());
    let chunks = [ChunkProof {
        statement: fixture.statement.clone(),
        proof,
    }];
    let proofs = encoded_chunks(&chunks);
    let mut execution = ExecutionStatement {
        statement: fixture.statement.clone(),
        n_max: 1,
    };
    let extra_joins = [vec![]];
    for policy in [
        AdvicePolicy::Forbid,
        AdvicePolicy::Permit,
        AdvicePolicy::Require,
    ] {
        let accepted = policy != AdvicePolicy::Require;
        let mut package = Package {
            preprocessing: fixture.preprocessing.verifier(),
            execution: &execution,
            chunks: &chunks,
            certificates: &[],
            proofs: &proofs,
            joins: &[],
        };
        package.check(policy, None, accepted);
        package.certificates = std::slice::from_ref(&extra);
        package.joins = &extra_joins;
        package.check(policy, None, false);
    }
    execution.n_max = 0;
    Package {
        preprocessing: fixture.preprocessing.verifier(),
        execution: &execution,
        chunks: &chunks,
        certificates: &[],
        proofs: &proofs,
        joins: &[],
    }
    .check(AdvicePolicy::Permit, None, false);
}

// keep: (a) the final instruction may transition directly to the halt
#[test]
fn terminal_io_accepts_a_last_whose_successor_is_the_halt() {
    let row = rows::continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK).unwrap();
    let (traced, halt) = result_then_padding(&row, 125);
    assert_eq!(traced.execution.facts.len(), 128);
    let successor = traced.execution.facts.last().unwrap().next_pc;
    assert_eq!(successor, RAM_START_ADDRESS + 4 * 128);
    assert_eq!(successor, halt);
    let mut run = prove_run(&traced, &23_u64.to_le_bytes(), 2).unwrap();
    assert_eq!(run.chunks.len(), 2);
    assert_eq!(run.certificates.len(), 1);
    assert_eq!(
        run.chunks[1]
            .statement
            .continuation
            .as_ref()
            .unwrap()
            .role(),
        Role::Last
    );
    assert_eq!(
        inspect(
            &run.chunks[1].proof,
            &traced.preprocessing,
            &run.chunks[1].statement
        )
        .unwrap()
        .final_pc(),
        successor
    );
    let preprocessing = traced.preprocessing.verifier();
    let proofs = encoded_chunks(&run.chunks);
    let n = run.chunks[0]
        .statement
        .continuation
        .as_ref()
        .unwrap()
        .snapshot_out()
        .unwrap()
        .n();
    let joins = vec![run.certificates[0].to_bytes(n).unwrap()];
    let mut execution = ExecutionStatement {
        statement: traced.statement.clone(),
        n_max: 2,
    };
    let check = |execution: &ExecutionStatement, chunks: &[ChunkProof], halt, accepted| {
        Package {
            preprocessing,
            execution,
            chunks,
            certificates: &run.certificates,
            proofs: &proofs,
            joins: &joins,
        }
        .check(AdvicePolicy::Require, halt, accepted);
    };
    check(&execution, &run.chunks, None, true);
    check(&execution, &run.chunks, Some(successor), true);
    for result in (Package {
        preprocessing,
        execution: &execution,
        chunks: &run.chunks,
        certificates: &run.certificates,
        proofs: &proofs,
        joins: &joins,
    })
    .verify(AdvicePolicy::Require, Some(halt - 4))
    {
        assert!(
            matches!(result, Err(JoinError::HaltPc { expected, actual })
            if expected == halt - 4 && actual == halt),
            "{result:?}"
        );
    }
    assert!(!execution.statement.device.panic);
    assert_eq!(execution.statement.device.outputs, 23_u64.to_le_bytes());
    execution.statement.device.outputs[0] ^= 1;
    for chunk in &mut run.chunks {
        chunk.statement.device.outputs[0] ^= 1;
    }
    check(&execution, &run.chunks, None, false);
    execution.statement.device.outputs[0] ^= 1;
    for chunk in &mut run.chunks {
        chunk.statement.device.outputs[0] ^= 1;
        chunk.statement.device.panic = true;
    }
    execution.statement.device.panic = true;
    check(&execution, &run.chunks, None, false);
}

// keep: (e) an optional halt address cannot admit a nonhalting last chunk
#[test]
fn terminal_io_rejects_a_nonhalting_last_with_or_without_an_expected_pc() {
    let row = rows::continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK).unwrap();
    let advice = &23_u64.to_le_bytes();
    let (traced, halt) = result_then_padding(&row, 189);
    assert_eq!(traced.execution.facts.len(), 192);
    let mut valid = prove_run(&traced, advice, 3).unwrap();
    assert_eq!(valid.chunks.len(), 3);

    let params = Default::default();
    let facts = &traced.execution.facts[..128];
    let mut builder = ChunkBuilder::new(
        &traced.preprocessing,
        &traced.statement,
        traced.log_t,
        None,
        &params,
    )
    .unwrap()
    .with_untrusted_advice(advice, 3)
    .unwrap()
    .admitting();
    let mut chunks = vec![valid.chunks.remove(0)];
    for &fact in facts {
        let _ = builder.push(fact).unwrap();
    }
    let last = builder.finish().unwrap();
    assert_eq!(
        last.statement.continuation.as_ref().unwrap().role(),
        Role::Last
    );
    let reference = BinaryJoltBackend::optimized();
    let prove_last = || {
        prove_admitted_imported(
            &traced.preprocessing,
            &last.statement,
            &last.witness,
            last.admission.as_ref(),
            &reference,
            &CpuBackend,
            &params,
            valid.common.clone().into(),
            |_| {},
        )
    };
    assert!(prove_last().is_err());
    let proof = crate::forged::nonhalt_through_bytecode(
        &traced.preprocessing,
        &last.statement,
        &last.witness,
        Some(&valid.common),
    );
    let successor = RAM_START_ADDRESS + 4 * 128;
    assert_eq!(
        inspect(&proof, &traced.preprocessing, &last.statement)
            .unwrap()
            .final_pc(),
        successor
    );
    assert_ne!(successor, halt);
    chunks.push(ChunkProof {
        statement: last.statement,
        proof,
    });
    assert_eq!(chunks.len(), 2);

    let preprocessing = traced.preprocessing.verifier();
    let proofs = encoded_chunks(&chunks);
    let n = chunks[0]
        .statement
        .continuation
        .as_ref()
        .unwrap()
        .snapshot_out()
        .unwrap()
        .n();
    // Supply the original cut's certificate to pass structural admission.
    // Last must fail its native relation before the join checks the seal.
    let certificates = &valid.certificates[..1];
    let joins = [certificates[0].to_bytes(n).unwrap()];
    let execution = ExecutionStatement {
        statement: traced.statement.clone(),
        n_max: 3,
    };
    let package = Package {
        preprocessing,
        execution: &execution,
        chunks: &chunks,
        certificates,
        proofs: &proofs,
        joins: &joins,
    };
    for expected in [None, Some(successor)] {
        for result in package.verify(AdvicePolicy::Require, expected) {
            let err = result.err().unwrap();
            assert!(matches!(err, JoinError::Chunk { chunk: 1, .. }), "{err:?}");
            if let JoinError::Chunk { chunk: 1, source } = err {
                assert_semantic_batch_rejection(&source, "memory.bytecode", "nonhalting last");
            }
        }
    }
}

// keep: (e) a correct output cannot compensate for the wrong panic bit
#[test]
fn last_rejects_a_correct_public_result_under_the_panic_bit() {
    let row = rows::continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK).unwrap();
    let (mut traced, halt) = result_then_padding(&row, 70);
    assert_eq!(traced.execution.facts.len(), 73);
    // First proves under either bit; only the terminal chunk checks the halt.
    traced.statement.device.panic = true;
    let parameters = Default::default();
    let backend = BinaryJoltBackend::optimized();
    let (mut builder, mut sealer) = ChunkBuilder::new(
        &traced.preprocessing,
        &traced.statement,
        traced.log_t,
        None,
        &parameters,
    )
    .unwrap()
    .with_untrusted_advice(&23_u64.to_le_bytes(), 2)
    .unwrap()
    .into_prover(&backend)
    .with_validated_trace(&traced.execution.facts)
    .unwrap()
    .into_parts();
    let mut first = 0;
    for &fact in &traced.execution.facts {
        if let Some(witness) = builder.push(fact).unwrap() {
            assert_eq!(
                witness.statement.continuation.as_ref().unwrap().role(),
                Role::First
            );
            let genesis = sealer.prove(witness).unwrap();
            assert!(genesis.certificate.is_none());
            first += 1;
        }
    }
    assert_eq!(first, 1);
    let last = builder.finish().unwrap();
    assert_eq!(
        last.statement.continuation.as_ref().unwrap().role(),
        Role::Last
    );
    assert_eq!(last.statement.device.outputs, 23_u64.to_le_bytes());
    assert!(last.statement.device.panic);
    assert!(matches!(
        sealer.prove(last),
        Err(ChunkingError::Prover(BinaryJoltProverError::Verifier(
            BinaryJoltVerifierError::FinalPcNotHalt { final_pc }
        ))) if final_pc == halt
    ));
}

// keep: (e) a verified panic cannot satisfy a successful execution request
#[test]
fn a_verified_panic_statement_does_not_satisfy_the_callers_success_condition() {
    let expected = [0x23; 8];
    let fixture = Fixture::with_panic(&expected, 8, 7, None, false, true);
    let mut chunks = [ChunkProof {
        statement: fixture.statement.clone(),
        proof: fixture.proof(&expected),
    }];
    let preprocessing = fixture.preprocessing.verifier();
    let proofs = encoded_chunks(&chunks);
    let mut execution = ExecutionStatement {
        statement: fixture.statement.clone(),
        n_max: 1,
    };
    assert_eq!(
        execution.statement.device.outputs.get(32..40),
        Some(expected.as_slice())
    );
    assert!(execution.statement.device.panic);
    Package {
        preprocessing,
        execution: &execution,
        chunks: &chunks,
        certificates: &[],
        proofs: &proofs,
        joins: &[],
    }
    .check(AdvicePolicy::Require, None, true);
    let successful_result = !execution.statement.device.panic
        && execution.statement.device.outputs.get(32..40) == Some(expected.as_slice());
    assert!(!successful_result);
    execution.statement.device.panic = false;
    chunks[0].statement.device.panic = false;
    Package {
        preprocessing,
        execution: &execution,
        chunks: &chunks,
        certificates: &[],
        proofs: &proofs,
        joins: &[],
    }
    .check(AdvicePolicy::Require, None, false);
}
