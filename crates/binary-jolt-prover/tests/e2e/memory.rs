//! Memory batches: CPU RAM read completion and grouped-cycle ownership, and the
//! read, value and chunk-mirror relations.

#[path = "../support/optimized/memory.rs"]
mod optimized_memory_support;
#[path = "../support/read_checking.rs"]
mod read_checking_support;

#[path = "memory/mirror.rs"]
mod mirror;
#[path = "memory/read.rs"]
mod read;
#[path = "memory/value.rs"]
mod value;

use crate::{execute::run_in_pool, support};
use optimized_memory_support::Context;
use support::narrow;

use binary_jolt_kernels::memory::{address_column, MemoryTrace, ReadCycles};
use binary_jolt_prover::state::{AddressColumnState, BinaryProofState, MemoryTraceState};
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    commitment::transparent::TransparentBits,
    optimized::{memory::RegistersReadCheckingPrepare, ram::RamReadCheckingPrepare},
    plane::BinaryJoltWitness,
    prover::ProverPreprocessing,
    stages::memory::read as memory_read,
};
use binary_jolt_verifier::{
    grinding::VectorProver,
    stages::memory::read::verify as read_verify,
    statement::{CheckedInputs, Statement},
};
use jolt_field::F128;
use jolt_kernels::{PrepareKernelWithPlane, ProverInputs, SumcheckKernelError};
use jolt_sumcheck::{ProveRounds, SumcheckError};
use jolt_verifier::stages::relations::ConcreteSumcheck;
use std::sync::Arc;
use support::{RecordedTranscript, ReferenceBatches};

fn checked<'a>(
    preprocessing: &'a ProverPreprocessing<TransparentBits>,
    statement: &'a Statement,
    witness: &BinaryJoltWitness,
) -> CheckedInputs<'a, TransparentBits> {
    CheckedInputs::of_statement(
        preprocessing,
        statement,
        witness.trace_exponent().unwrap(),
        witness.layout().log_K_ram() as u8,
        witness.final_pc(),
    )
    .unwrap()
}

/// Batch `memory.read`'s inputs, with the transcript and vectors after them.
fn upstream_inputs(
    checked: &CheckedInputs<'_, TransparentBits>,
    reference: &ReferenceBatches,
) -> (read_verify::Inputs, RecordedTranscript, VectorProver) {
    let mut transcript = reference.memory_read.transcript.fork();
    let mut vectors = reference.memory_read.vectors.clone();
    let inputs = read_verify::from_upstream(
        checked,
        &mut transcript,
        &mut vectors,
        &reference.router_slots.output,
        &reference.router_cycles.output,
    )
    .unwrap();
    (inputs, transcript, vectors)
}

fn held_memory(state: &BinaryProofState) -> &Arc<MemoryTrace> {
    let MemoryTraceState::Held(memory) = state.memory_state() else {
        panic!("the memory trace is not held");
    };
    memory
}

#[test]
fn ram_failed_completion_rejects_outputs_and_publishes_no_address() {
    let (statement, preprocessing, witness) = support::counting_loop();
    let reference = support::reference_batches(&statement, &preprocessing, &witness);
    let checked = checked(&preprocessing, &statement, &witness);
    let (inputs, mut transcript, _) = upstream_inputs(&checked, &reference);
    let challenges = inputs.batch.draw_challenges(&mut transcript).unwrap();
    let ram_inputs = || ProverInputs {
        relation: &inputs.batch.ram_read_checking,
        claims: &inputs.claims.ram_read_checking,
        points: &inputs.points.ram_read_checking,
        challenges: &challenges.ram_read_checking,
    };
    let point = &reference.memory_read.output.points.ram_read_checking.ram_ra;
    for threads in [1, 12] {
        run_in_pool(threads, || {
            let mut session = BinaryProofState::for_witness(narrow(&witness)).unwrap();
            let mut ram = RamReadCheckingPrepare
                .prepare_with_plane(&mut session, narrow(&witness).plane_view(), ram_inputs())
                .unwrap();
            let mut claim = ram_inputs()
                .relation
                .input_claim(ram_inputs().claims, ram_inputs().challenges)
                .unwrap();
            for (round, &challenge) in point.iter().enumerate() {
                let bind = round.checked_sub(1).map(|previous| point[previous]);
                let message = ram.prove_round(bind, round, claim).unwrap();
                claim = message.evaluate(challenge);
            }
            let last = *point.last().unwrap();
            ram.finish_rounds(last).unwrap();
            assert_eq!(
                ram.output_claims(ram_inputs().claims).unwrap(),
                reference.memory_read.output.claims.ram_read_checking,
            );
            assert!(matches!(
                ram.finish_rounds(last),
                Err(SumcheckError::MissingEvaluationSource {
                    kind: "RAM final challenge"
                })
            ));
            assert!(matches!(
                ram.prove_round(Some(last), point.len(), claim),
                Err(SumcheckError::WrongNumberOfRounds { expected, got })
                    if expected == point.len() && got == point.len()
            ));
            assert!(matches!(
                ram.output_claims(ram_inputs().claims),
                Err(SumcheckKernelError::InvariantViolation { .. }),
            ));
            ram.park_residue(&mut session);
            assert!(matches!(
                session.address_state(),
                AddressColumnState::Unwritten
            ));
            assert_eq!(Arc::strong_count(held_memory(&session)), 1);
        });
    }
}

#[test]
fn ram_refused_finish_keeps_the_core_and_a_later_finish_publishes_the_address() {
    let (statement, preprocessing, witness) = support::counting_loop();
    let reference = support::reference_batches(&statement, &preprocessing, &witness);
    let checked = checked(&preprocessing, &statement, &witness);
    let (inputs, mut transcript, _) = upstream_inputs(&checked, &reference);
    let challenges = inputs.batch.draw_challenges(&mut transcript).unwrap();
    let ram_inputs = || ProverInputs {
        relation: &inputs.batch.ram_read_checking,
        claims: &inputs.claims.ram_read_checking,
        points: &inputs.points.ram_read_checking,
        challenges: &challenges.ram_read_checking,
    };
    let point = &reference.memory_read.output.points.ram_read_checking.ram_ra;
    let mut session = BinaryProofState::for_witness(narrow(&witness)).unwrap();
    let mut ram = RamReadCheckingPrepare
        .prepare_with_plane(&mut session, narrow(&witness).plane_view(), ram_inputs())
        .unwrap();
    let last = *point.last().unwrap();
    assert!(matches!(
        ram.finish_rounds(last),
        Err(SumcheckError::WrongNumberOfRounds { expected, got: 0 }) if expected == point.len()
    ));
    assert!(matches!(
        ram.output_claims(ram_inputs().claims),
        Err(SumcheckKernelError::InvariantViolation {
            reason: "RAM read completion failed"
        })
    ));
    let mut claim = ram_inputs()
        .relation
        .input_claim(ram_inputs().claims, ram_inputs().challenges)
        .unwrap();
    for (round, &challenge) in point.iter().enumerate() {
        let bind = round.checked_sub(1).map(|previous| point[previous]);
        claim = ram
            .prove_round(bind, round, claim)
            .unwrap()
            .evaluate(challenge);
    }
    ram.finish_rounds(last).unwrap();
    assert_eq!(
        ram.output_claims(ram_inputs().claims).unwrap(),
        reference.memory_read.output.claims.ram_read_checking,
    );
    assert!(matches!(
        ram.prove_round(Some(last), point.len(), claim),
        Err(SumcheckError::WrongNumberOfRounds { expected, got })
            if expected == point.len() && got == point.len()
    ));
    assert_eq!(
        ram.output_claims(ram_inputs().claims).unwrap(),
        reference.memory_read.output.claims.ram_read_checking,
    );
    ram.park_residue(&mut session);
    let a_ram = &point[..witness.layout().log_K_ram()];
    let AddressColumnState::Held(address) = session.address_state() else {
        panic!("a finished RAM member did not publish its address column");
    };
    assert_eq!(address.a_ram, a_ram);
    assert_eq!(
        address.table,
        address_column(held_memory(&session), a_ram).unwrap()
    );
}

fn advance(
    member: &mut dyn ProveRounds<F128>,
    point: &[F128],
    until: usize,
    claim: &mut F128,
    next_round: &mut usize,
) {
    for round in *next_round..until {
        let bind = round.checked_sub(1).map(|previous| point[previous]);
        let message = member.prove_round(bind, round, *claim).unwrap();
        *claim = message.evaluate(point[round]);
    }
    *next_round = until;
}

// keep: (e) read members prepared apart build and keep their own cycle cells,
// and the batch builds one cell for both
#[test]
fn read_members_prepared_apart_keep_their_own_cycle_rounds() {
    let (statement, preprocessing, witness) = support::counting_loop();
    let reference = support::reference_batches(&statement, &preprocessing, &witness);
    let checked = checked(&preprocessing, &statement, &witness);
    let (mut inputs, mut transcript, mut vectors) = upstream_inputs(&checked, &reference);
    let (challenges, _) = read_verify::finish_read::<true, _>(
        &checked,
        &mut inputs,
        None,
        &mut transcript,
        &mut vectors,
    )
    .unwrap();
    let mut session = BinaryProofState::for_witness(narrow(&witness)).unwrap();
    macro_rules! prepare {
        ($adapter:expr, $name:ident) => {
            $adapter
                .prepare_with_plane(
                    &mut session,
                    narrow(&witness).plane_view(),
                    ProverInputs {
                        relation: &inputs.batch.$name,
                        claims: &inputs.claims.$name,
                        points: &inputs.points.$name,
                        challenges: &challenges.$name,
                    },
                )
                .unwrap()
        };
    }
    let built = ReadCycles::built();
    let mut registers = prepare!(RegistersReadCheckingPrepare, registers_read_checking);
    let mut ram = prepare!(RamReadCheckingPrepare, ram_read_checking);
    assert_eq!(ReadCycles::built(), built + 2);
    let output = &reference.memory_read.output;
    let points = [
        &output.points.registers_read_checking.rs1_ra,
        &output.points.ram_read_checking.ram_ra,
    ];
    let log_t = points[1].len() - witness.layout().log_K_ram();
    assert!(log_t >= 3);
    let cycles = points.map(|point| point.len() - log_t);
    let mut claims = [
        inputs
            .batch
            .registers_read_checking
            .input_claim(
                &inputs.claims.registers_read_checking,
                &challenges.registers_read_checking,
            )
            .unwrap(),
        inputs
            .batch
            .ram_read_checking
            .input_claim(
                &inputs.claims.ram_read_checking,
                &challenges.ram_read_checking,
            )
            .unwrap(),
    ];
    let [registers_claim, ram_claim] = &mut claims;
    let mut rounds = [0, 0];
    let [registers_round, ram_round] = &mut rounds;
    // Registers bind cycle rounds 1 and 2 before RAM asks for cycle round 1.
    advance(&mut *ram, points[1], cycles[1] + 1, ram_claim, ram_round);
    advance(
        &mut *registers,
        points[0],
        cycles[0] + 3,
        registers_claim,
        registers_round,
    );
    advance(&mut *ram, points[1], points[1].len(), ram_claim, ram_round);
    advance(
        &mut *registers,
        points[0],
        points[0].len(),
        registers_claim,
        registers_round,
    );
    registers.finish_rounds(*points[0].last().unwrap()).unwrap();
    ram.finish_rounds(*points[1].last().unwrap()).unwrap();
    assert_eq!(
        registers
            .output_claims(&inputs.claims.registers_read_checking)
            .unwrap(),
        output.claims.registers_read_checking
    );
    assert_eq!(
        ram.output_claims(&inputs.claims.ram_read_checking).unwrap(),
        output.claims.ram_read_checking
    );
    let built = ReadCycles::built();
    let backend = BinaryJoltBackend::optimized();
    let mut context = Context::with_plane(
        &backend,
        Box::new(narrow(&witness).plane_view()),
        BinaryProofState::for_witness(narrow(&witness)).unwrap(),
    );
    let _ = memory_read::prove(
        &checked,
        &mut context,
        &mut reference.memory_read.transcript.fork(),
        &mut reference.memory_read.vectors.clone(),
        &reference.router_slots.output,
        &reference.router_cycles.output,
    )
    .unwrap();
    assert_eq!(ReadCycles::built(), built + 1);
}
