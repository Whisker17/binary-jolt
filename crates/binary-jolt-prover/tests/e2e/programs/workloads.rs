//! The benchmark's generated workloads, executed without replay edits.

#[expect(
    dead_code,
    reason = "the benchmark helper also serves the part measurements"
)]
#[path = "../../../benches/support/witness.rs"]
mod witness;

use super::check;
use binary_jolt_arith::{Configuration, CycleFacts, Layout};
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    plane::BinaryJoltWitness,
    prover::{prove, ProverPreprocessing},
};
use binary_jolt_trace::Execution;
use binary_jolt_verifier::{
    program::{MachineConfig, ProgramMode},
    proof::{inspect, stream::ProofReads},
    statement::CheckedInputs,
    whir::WhirBits,
};
use std::sync::Arc;
use witness::{FixtureError, TraceFixture, Workload};

// keep: (a) the benchmark program writes its output and one gap word
#[test]
fn terminating_workload_stores_outputs_and_a_gap_word() {
    for log_t in [6, 8, 10] {
        let fixture = TraceFixture::<WhirBits>::terminating_diagnostic(log_t, 6).unwrap();
        check_output_and_gap_stores(&fixture);
    }
}

// keep: (a) the benchmark loop keeps its documented instruction mix
#[test]
fn looped_workload_reuses_code_with_hash_and_memory_mix() {
    for log_t in [6, 8, 12] {
        check_output_and_gap_stores(&TraceFixture::<WhirBits>::looped(log_t).unwrap());
    }
    let fixture = TraceFixture::<WhirBits>::looped(16).unwrap();
    let mix = &fixture.mix;
    assert_eq!(mix.cycles, 1 << 16);
    assert!(mix.visited_rows <= 4096);
    assert!(mix.cycles / mix.visited_rows >= 10);
    assert!((15..=25).contains(&(100 * mix.loads / mix.cycles)));
    assert!((5..=10).contains(&(100 * mix.stores / mix.cycles)));
    assert!((9..=11).contains(&(100 * mix.branches / mix.cycles)));
    assert!(mix.alu + mix.shift > mix.cycles / 2);
    assert!(mix.taken_branch * 3 > mix.branches);
    assert!(mix.taken_branch * 3 < mix.branches * 2);
    assert!(mix.unique_data_words * 8 <= mix.data_span_bytes);
    assert!(mix.data_span_bytes <= mix.declared_data_bytes);
    assert!(mix.data_span_bytes > mix.declared_data_bytes * 9 / 10);
    assert!(fixture.preprocessing.bytecode().rows().len() <= 4096);
    assert!(fixture.log_k_ram < 20);
}

fn witness_of(
    fixture: &TraceFixture<WhirBits>,
    execution: &Execution,
    checked: &CheckedInputs<'_, WhirBits>,
) -> BinaryJoltWitness {
    BinaryJoltWitness::from_facts(
        checked.layout().clone(),
        fixture.preprocessing.shared_bytecode().clone(),
        &execution.facts,
        fixture.preprocessing.initial_ram(checked),
    )
    .unwrap()
}

fn check_output_and_gap_stores(fixture: &TraceFixture<WhirBits>) {
    assert_eq!(fixture.rows.len() + 1, 1_usize << fixture.log_t.get());
    let execution = fixture.adapt().unwrap();
    let checked = fixture.checked(&execution).unwrap();
    let witness = witness_of(fixture, &execution, &checked);
    witness.check_outputs(&checked).unwrap();
    assert!(!fixture.statement.device.panic);
    assert_eq!(fixture.statement.device.outputs.len(), 8);
    assert!(fixture.mix.loads > 0);
    assert!(fixture.mix.stores >= 2);
    assert_eq!(
        fixture.mix.ram_access,
        fixture.mix.loads + fixture.mix.stores
    );
    let memory = &fixture.statement.device.memory_layout;
    let gap_word = memory.io_end + 8;
    let gap = ((gap_word - checked.layout().lowest_address()) / 8) as usize;
    assert_eq!(witness.final_ram()[gap], 1);
    let output = &fixture.rows[fixture.rows.len() - 3];
    assert_eq!(output.ram_address(), memory.output_start);
    assert_eq!(
        output.ram_post_value().to_le_bytes().as_slice(),
        fixture.statement.device.outputs.as_slice()
    );
    let store = &fixture.rows[fixture.rows.len() - 1];
    assert_eq!(store.ram_address(), gap_word);
    assert_eq!(store.ram_post_value(), 1);
    let last = fixture.rows.last().unwrap();
    assert_eq!(
        execution.facts.last().copied(),
        CycleFacts::stall(fixture.preprocessing.bytecode(), last.next_pc())
    );
}

fn optimized_proof(
    fixture: TraceFixture<WhirBits>,
    mode: ProgramMode,
) -> (
    TraceFixture<WhirBits>,
    ProverPreprocessing<WhirBits>,
    Vec<u8>,
) {
    let execution = fixture.adapt().unwrap();
    let checked = fixture.checked(&execution).unwrap();
    let witness = witness_of(&fixture, &execution, &checked);
    let preprocessing = ProverPreprocessing::<WhirBits>::new(
        Arc::clone(fixture.preprocessing.shared_bytecode().bytecode()),
        fixture.preprocessing.image(),
        MachineConfig {
            program: mode,
            ..MachineConfig::default()
        },
        (),
        fixture.preprocessing.program().metadata().entry_pc,
    )
    .unwrap();
    let proof = prove::<WhirBits>(
        &preprocessing,
        &fixture.statement,
        &witness,
        &BinaryJoltBackend::optimized(),
    )
    .unwrap();
    (fixture, preprocessing, proof)
}

// keep: (e) a flipped byte that still parses rejects
#[test]
fn optimized_whir_proof_rejects_serialized_byte_flip() {
    for mode in [ProgramMode::Public, ProgramMode::Committed] {
        let (fixture, preprocessing, proof) =
            optimized_proof(TraceFixture::<WhirBits>::looped(8).unwrap(), mode);
        let verifier = preprocessing.verifier();
        let verify_bytes = |bytes: &[u8]| check(verifier, &fixture.statement, bytes);
        let reads = ProofReads::capture(|| verify_bytes(&proof)).unwrap();
        let mut bytes = proof;
        let middle = bytes.len() / 2;
        bytes[middle] ^= 1;
        reads
            .replay(&bytes, || {
                Ok(inspect(&bytes, verifier, &fixture.statement)?.body_offset())
            })
            .unwrap();
        assert!(verify_bytes(&bytes).is_err());
    }
}

// keep: (a) the benchmark workloads prove at every small trace size
#[test]
fn counted_workloads_prove_and_verify_at_small_trace_sizes() {
    for (log_t, wide_log_k) in [
        (2, 2),
        (3, 2),
        (4, 2),
        (5, 2),
        (6, 6),
        (7, 6),
        (8, 6),
        (9, 7),
        (10, 8),
    ] {
        for workload in [Workload::Looped, Workload::Wide] {
            let fixture = TraceFixture::<WhirBits>::workload(log_t, workload).unwrap();
            let executed = if log_t < 6 { 1 } else { (1_usize << log_t) - 1 };
            assert_eq!(fixture.rows.len(), executed);
            if workload == Workload::Wide {
                assert_eq!(fixture.preprocessing.bytecode().log_K(), wide_log_k);
            }
            if log_t < 6 {
                assert_eq!(fixture.preprocessing.bytecode().rows().len(), 4);
                assert_eq!(fixture.log_k_ram, 5);
                assert_eq!(fixture.mix.declared_data_bytes, 0);
                assert_eq!(fixture.mix.stores, 0);
                assert_eq!(fixture.mix.loads, 0);
                assert_eq!(fixture.mix.visited_rows, 1);
                assert_eq!(fixture.statement.device.outputs, vec![0; 8]);
                assert!(!fixture.statement.device.panic);
                let execution = fixture.adapt().unwrap();
                let stall =
                    CycleFacts::stall(fixture.preprocessing.bytecode(), fixture.rows[0].next_pc())
                        .unwrap();
                assert_eq!(execution.facts.len(), 1_usize << log_t);
                assert!(execution.facts[1..].iter().all(|&fact| fact == stall));
            }
            let (fixture, preprocessing, proof) = optimized_proof(fixture, ProgramMode::Public);
            check(preprocessing.verifier(), &fixture.statement, &proof).unwrap();
        }
    }
}

// keep: (a) trace sizes outside the admitted range are typed errors
#[test]
fn counted_workloads_reject_unadmitted_trace_sizes_before_replay() {
    for log_t in [0, 1, 33] {
        for workload in [Workload::Looped, Workload::Wide] {
            let error = TraceFixture::<WhirBits>::workload(log_t, workload)
                .err()
                .unwrap();
            assert_eq!(
                error.downcast_ref::<FixtureError>(),
                Some(&FixtureError::TraceLogOutOfRange { log_t })
            );
        }
    }
}

// keep: (a) the diagnostic program accepts exactly the admitted bytecode range
#[test]
fn diagnostic_geometry_uses_the_canonical_bytecode_range() {
    let layout = Layout::new(24, 24, 0).unwrap();
    assert_eq!(layout.log_sheets(), 0);
    assert_eq!(layout.columns(), 256);
    assert_eq!(layout.used_columns(), 244);
    let fixture = TraceFixture::<WhirBits>::terminating_diagnostic(2, 24).unwrap();
    let (fixture, preprocessing, proof) = optimized_proof(fixture, ProgramMode::Public);
    check(preprocessing.verifier(), &fixture.statement, &proof).unwrap();
    for log_k in [5, Configuration::RV64I.max_log_bytecode() as u8 + 1] {
        let error = TraceFixture::<WhirBits>::terminating_diagnostic(2, log_k)
            .err()
            .unwrap();
        assert_eq!(
            error.downcast_ref::<FixtureError>(),
            Some(&FixtureError::BytecodeLogOutOfRange { log_k })
        );
    }
}
