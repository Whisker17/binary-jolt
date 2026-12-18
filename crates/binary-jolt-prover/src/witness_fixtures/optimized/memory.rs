//! Memory checks and hand-overs against kept reference batches.
#![expect(
    clippy::unwrap_used,
    reason = "invalid fixtures fail their enclosing test"
)]
use super::support;
use support::narrow;

use binary_jolt_arith::{Configuration, Layout, MAX_CHUNKS};
use binary_jolt_kernels::{BinaryJoltKernelError, ValEvaluationError};
use binary_jolt_prover::optimized::val::{RamValEvaluationPrepare, RegistersValEvaluationPrepare};
use binary_jolt_prover::state::{
    AddressColumnState, BinaryProofState, MemoryTraceState, ValueGroupState,
};
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    optimized::{
        memory::RegistersReadCheckingPrepare, ram::RamReadCheckingPrepare,
        ram_output::RamOutputCheckPrepare, tail::RamRaProductPrepare,
    },
    stages::memory::read as memory_read,
};
use binary_jolt_verifier::stages::memory::read::{
    ram_read_checking::RamReadChecking, registers_read_checking::RegistersReadChecking,
};
use binary_jolt_verifier::stages::memory::value::{RamValEvaluation, RegistersValEvaluation};
use binary_jolt_verifier::statement::CheckedInputs;
use jolt_field::F128;
use jolt_kernels::{
    KernelError, LifecycleViolation, PrepareKernelWithPlane, ProverInputs, SumcheckKernelError,
};
use jolt_sumcheck::{GroupMemberInput, SumcheckError};
use jolt_verifier::stages::relations::ConcreteSumcheck;
use rayon::ThreadPoolBuilder;
use std::sync::Arc;
#[path = "../../../tests/support/optimized/memory.rs"]
mod optimized_memory_support;
use optimized_memory_support::Context;

#[test]
fn memory_and_inc_reject_taken_points_capability_and_live_core_handles() {
    let (statement, preprocessing, witness) = support::counting_loop();
    let reference = support::reference_batches(&statement, &preprocessing, &witness);
    let batch = &reference.memory_read.inputs.batch;
    let challenges = batch
        .draw_challenges(&mut reference.memory_read.transcript.fork())
        .unwrap();
    let inputs = || ProverInputs {
        relation: &batch.registers_read_checking,
        claims: &reference.memory_read.inputs.claims.registers_read_checking,
        points: &reference.memory_read.inputs.points.registers_read_checking,
        challenges: &challenges.registers_read_checking,
    };
    let tail_inputs = &reference.reduce_cycles.inputs;
    let tail_challenges = tail_inputs
        .batch
        .draw_challenges(&mut reference.reduce_cycles.transcript.fork())
        .unwrap();
    for threads in [1, 12] {
        let pool = ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let mut session = BinaryProofState::for_witness(narrow(&witness)).unwrap();
            let mut first = RegistersReadCheckingPrepare
                .prepare_with_plane(&mut session, narrow(&witness).plane_view(), inputs())
                .unwrap();
            assert!(matches!(
                first.output_claims(&reference.memory_read.inputs.claims.registers_read_checking),
                Err(SumcheckKernelError::NotFullyBound { .. })
            ));
            let second = RegistersReadCheckingPrepare
                .prepare_with_plane(&mut session, narrow(&witness).plane_view(), inputs())
                .unwrap();
            assert!(matches!(
                RamRaProductPrepare.prepare_with_plane(
                    &mut session,
                    narrow(&witness).plane_view(),
                    ProverInputs {
                        relation: &tail_inputs.batch.ram_ra_product,
                        claims: &tail_inputs.claims.ram_ra_product,
                        points: &tail_inputs.points.ram_ra_product,
                        challenges: &tail_challenges.ram_ra_product,
                    }
                ),
                Err(KernelError::Lifecycle {
                    resource: "memory trace",
                    violation: LifecycleViolation::InUse,
                })
            ));
            assert!(matches!(
                session.take_ram_group(),
                Err(KernelError::Lifecycle {
                    resource: "memory trace",
                    violation: LifecycleViolation::InUse,
                })
            ));
            assert!(matches!(session.memory_state(), MemoryTraceState::Held(_)));
            let inc = session
                .inc_lift(batch.registers_read_checking.r_bit())
                .unwrap();
            let again = session
                .inc_lift(batch.registers_read_checking.r_bit())
                .unwrap();
            assert!(Arc::ptr_eq(&inc, &again));
            let mut wrong = batch.registers_read_checking.r_bit().to_vec();
            wrong[0] += F128::from_raw(1);
            assert!(matches!(
                session.inc_lift(&wrong),
                Err(KernelError::Lifecycle {
                    resource: "Inc lift",
                    violation: LifecycleViolation::PointMismatch,
                })
            ));
            let wrong_relation = RegistersReadChecking::new(
                Configuration::RV64I,
                wrong.clone(),
                batch.registers_read_checking.r_3().to_vec(),
            )
            .unwrap();
            assert!(matches!(
                RegistersReadCheckingPrepare.prepare_with_plane(
                    &mut session,
                    narrow(&witness).plane_view(),
                    ProverInputs {
                        relation: &wrong_relation,
                        claims: &reference.memory_read.inputs.claims.registers_read_checking,
                        points: &wrong_relation.input_points(),
                        challenges: &challenges.registers_read_checking,
                    }
                ),
                Err(KernelError::Lifecycle {
                    resource: "Inc lift",
                    violation: LifecycleViolation::PointMismatch,
                })
            ));
            let ram_batch = &batch.ram_read_checking;
            let wrong_ram =
                RamReadChecking::new(&witness.layout, wrong, ram_batch.r_3().to_vec()).unwrap();
            assert!(matches!(
                RamReadCheckingPrepare.prepare_with_plane(
                    &mut session,
                    narrow(&witness).plane_view(),
                    ProverInputs {
                        relation: &wrong_ram,
                        claims: &reference.memory_read.inputs.claims.ram_read_checking,
                        points: &wrong_ram.input_points(),
                        challenges: &challenges.ram_read_checking,
                    }
                ),
                Err(KernelError::Lifecycle {
                    resource: "Inc lift",
                    violation: LifecycleViolation::PointMismatch,
                })
            ));
            let mut ram = RamReadCheckingPrepare
                .prepare_with_plane(
                    &mut session,
                    narrow(&witness).plane_view(),
                    ProverInputs {
                        relation: ram_batch,
                        claims: &reference.memory_read.inputs.claims.ram_read_checking,
                        points: &reference.memory_read.inputs.points.ram_read_checking,
                        challenges: &challenges.ram_read_checking,
                    },
                )
                .unwrap();
            assert!(matches!(
                ram.output_claims(&reference.memory_read.inputs.claims.ram_read_checking),
                Err(SumcheckKernelError::NotFullyBound { .. })
            ));
            drop((first, second));
            assert!(matches!(
                RamRaProductPrepare.prepare_with_plane(
                    &mut session,
                    narrow(&witness).plane_view(),
                    ProverInputs {
                        relation: &tail_inputs.batch.ram_ra_product,
                        claims: &tail_inputs.claims.ram_ra_product,
                        points: &tail_inputs.points.ram_ra_product,
                        challenges: &tail_challenges.ram_ra_product,
                    }
                ),
                Err(KernelError::Lifecycle {
                    resource: "memory trace",
                    violation: LifecycleViolation::InUse,
                })
            ));
            drop(ram);
            let _ = session.take_ram_group().unwrap();
            assert!(matches!(
                session.take_ram_group(),
                Err(KernelError::Lifecycle {
                    resource: "memory trace",
                    violation: LifecycleViolation::AlreadyTaken,
                })
            ));
            assert!(matches!(
                session.memory_trace(),
                Err(KernelError::Lifecycle {
                    resource: "memory trace",
                    violation: LifecycleViolation::AlreadyTaken,
                })
            ));
            assert!(Arc::ptr_eq(
                &session
                    .slots_mut()
                    .inc
                    .take(batch.registers_read_checking.r_bit())
                    .unwrap(),
                &inc,
            ));
            assert!(matches!(
                session.inc_lift(batch.registers_read_checking.r_bit()),
                Err(KernelError::Lifecycle {
                    resource: "Inc lift",
                    violation: LifecycleViolation::AlreadyTaken,
                })
            ));
        });
    }
    let mut session = BinaryProofState::for_witness(narrow(&witness)).unwrap();
    let _ = session.prepare_source().unwrap();
    let layout = Layout::new(24, 32, witness.layout.lowest_address()).unwrap();
    assert!(layout
        .with_read_address_counts(layout.bytecode_ra().len(), MAX_CHUNKS + 1)
        .is_err());
    let _ = session.source_mut().take_ram_group().unwrap();
    let output_inputs = || ProverInputs {
        relation: batch.ram_output_check.as_ref().unwrap(),
        claims: reference
            .memory_read
            .inputs
            .claims
            .ram_output_check
            .as_ref()
            .unwrap(),
        points: reference
            .memory_read
            .inputs
            .points
            .ram_output_check
            .as_ref()
            .unwrap(),
        challenges: challenges.ram_output_check.as_ref().unwrap(),
    };
    let first = RamOutputCheckPrepare
        .prepare_with_plane(&mut session, narrow(&witness).plane_view(), output_inputs())
        .unwrap();
    let second = RamOutputCheckPrepare
        .prepare_with_plane(&mut session, narrow(&witness).plane_view(), output_inputs())
        .unwrap();
    assert_eq!(Arc::strong_count(&witness.final_ram), 3);
    assert!(matches!(
        session.memory_state(),
        MemoryTraceState::Unwritten
    ));
    drop((first, second));
    assert_eq!(Arc::strong_count(&witness.final_ram), 1);
}

fn assert_member_unfinished<T>(result: Result<T, SumcheckKernelError<F128>>) {
    assert!(matches!(
        result,
        Err(SumcheckKernelError::Backend { source })
            if matches!(
                source.downcast_ref::<BinaryJoltKernelError>(),
                Some(BinaryJoltKernelError::ValEvaluation(ValEvaluationError::MemberUnfinished))
            )
    ));
}

#[test]
fn value_adapters_preserve_held_keys_and_reject_consumed_or_unfinished_members() {
    let (statement, preprocessing, witness) = support::separating_fixture();
    let reference = support::reference_batches(&statement, &preprocessing, &witness);
    let inputs = &reference.memory_value.inputs;
    let challenges = inputs
        .batch
        .draw_ordered_challenges(&mut reference.memory_value.transcript.fork())
        .unwrap();
    let reg_relation = &inputs.batch.registers_val_evaluation;
    let ram_relation = &inputs.batch.ram_val_evaluation;
    let registers_inputs = || ProverInputs {
        relation: reg_relation,
        claims: &inputs.claims.registers_val_evaluation,
        points: &inputs.points.registers_val_evaluation,
        challenges: &challenges.registers_val_evaluation,
    };
    macro_rules! prepare_ram {
        ($session:expr, $relation:expr) => {{
            let relation = $relation;
            RamValEvaluationPrepare.prepare_with_plane(
                $session,
                narrow(&witness).plane_view(),
                ProverInputs {
                    relation,
                    claims: &inputs.claims.ram_val_evaluation,
                    points: &relation.input_points(),
                    challenges: &challenges.ram_val_evaluation,
                },
            )
        }};
    }
    macro_rules! prepare_bound_ram {
        ($context:expr, $relation:expr) => {{
            let relation = $relation;
            $context.prepare(ProverInputs {
                relation,
                claims: &inputs.claims.ram_val_evaluation,
                points: &relation.input_points(),
                challenges: &challenges.ram_val_evaluation,
            })
        }};
    }
    for threads in [1, 12] {
        let pool = ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let backend = BinaryJoltBackend::optimized();
            let mut context = Context::with_plane(
                &backend,
                Box::new(narrow(&witness).plane_view()),
                BinaryProofState::for_witness(narrow(&witness)).unwrap(),
            );
            let checked = CheckedInputs::of_statement(
                &preprocessing,
                &statement,
                witness.trace_exponent().unwrap(), witness.layout.log_K_ram() as u8,
                witness.final_pc,
            )
            .unwrap();
            let _ = memory_read::prove(
                &checked,
                &mut context,
                &mut reference.memory_read.transcript.fork(),
                    &mut reference.memory_read.vectors.clone(),
                &reference.router_slots.output,
                &reference.router_cycles.output,
            )
            .unwrap();
            let mut registers = context.prepare(registers_inputs()).unwrap();
            for wrong_point in 0..3 {
                let mut a_ram = ram_relation.a_ram().to_vec();
                let mut r_bit = ram_relation.r_bit().to_vec();
                let mut r_4 = ram_relation.r_4().to_vec();
                match wrong_point {
                    0 => r_4[0] += F128::from_raw(1),
                    1 => r_bit[0] += F128::from_raw(1),
                    _ => a_ram[0] += F128::from_raw(1),
                }
                let wrong = RamValEvaluation::new(a_ram, r_bit, r_4, F128::from_raw(0)).unwrap();
                assert!(matches!(
                    prepare_bound_ram!(context, &wrong),
                    Err(KernelError::Lifecycle {
                        resource,
                        violation: LifecycleViolation::PointMismatch,
                    }) if resource == if wrong_point == 2 { "RAM address column" } else { "value group" }
                ));
                let state = context.session();
                assert!(matches!(state.address_state(), AddressColumnState::Held(_)));
                assert!(matches!(state.value_group_state(), ValueGroupState::Prepared(_)));
            }
            let mut ram = prepare_bound_ram!(context, ram_relation).unwrap();
            assert!(matches!(
                context.session().address_state(),
                AddressColumnState::Taken
            ));
            assert!(matches!(
                context.prepare(registers_inputs()),
                Err(KernelError::Backend { source })
                    if matches!(
                        source.downcast_ref::<BinaryJoltKernelError>(),
                        Some(BinaryJoltKernelError::ValEvaluation(ValEvaluationError::Registration))
                    )
            ));
            assert!(matches!(
                prepare_bound_ram!(context, ram_relation),
                Err(KernelError::Lifecycle {
                    resource: "RAM address column",
                    violation: LifecycleViolation::AlreadyTaken,
                })
            ));
            assert_member_unfinished(
                registers.output_claims(&inputs.claims.registers_val_evaluation),
            );
            let reg_claim = reg_relation
                .input_claim(
                    &inputs.claims.registers_val_evaluation,
                    &challenges.registers_val_evaluation,
                )
                .unwrap();
            let ram_claim = ram_relation
                .input_claim(
                    &inputs.claims.ram_val_evaluation,
                    &challenges.ram_val_evaluation,
                )
                .unwrap();
            assert!(matches!(
                registers.prove_round(None, 0, reg_claim),
                Err(SumcheckError::Backend { source })
                    if matches!(
                        source.downcast_ref::<BinaryJoltKernelError>(),
                        Some(BinaryJoltKernelError::ValEvaluation(
                            ValEvaluationError::GroupExecutionRequired
                        ))
                    )
            ));
            let mut group = context.take_round_group(&mut *registers).unwrap().unwrap();
            assert!(context.take_round_group(&mut *ram).unwrap().is_none());
            assert!(matches!(
                context.session().value_group_state(),
                ValueGroupState::Taken
            ));
            assert!(matches!(
                context.prepare(registers_inputs()),
                Err(KernelError::Lifecycle {
                    resource: "value group",
                    violation: LifecycleViolation::AlreadyTaken,
                })
            ));
            let advertised = [
                registers.round_group().unwrap(),
                ram.round_group().unwrap(),
            ];
            assert!(advertised.iter().all(|member| member.key == *group.key()));
            let one = F128::from_raw(1);
            group
                .configure(&[
                    GroupMemberInput {
                        slot: advertised[0].slot,
                        coefficient: one,
                        input_claim: reg_claim,
                    },
                    GroupMemberInput {
                        slot: advertised[1].slot,
                        coefficient: one,
                        input_claim: ram_claim,
                    },
                ])
                .unwrap();
            let mut claim = reg_claim + ram_claim;
            let point = reference.memory_value.output.r_5();
            for round in 0..point.len() {
                let bind = round.checked_sub(1).map(|previous| point[previous]);
                claim = group
                    .prove_round(bind, round, claim)
                    .unwrap()
                    .evaluate(point[round]);
                registers.accept_group_round(bind, round).unwrap();
                ram.accept_group_round(bind, round).unwrap();
            }
            let last = *point.last().unwrap();
            group.finish_rounds(last).unwrap();
            registers.accept_group_finish(last).unwrap();
            assert_member_unfinished(ram.output_claims(&inputs.claims.ram_val_evaluation));
            ram.accept_group_finish(last).unwrap();
            assert_eq!(
                registers
                    .output_claims(&inputs.claims.registers_val_evaluation)
                    .unwrap(),
                reference.memory_value.output.claims.registers_val_evaluation
            );
            assert_eq!(
                ram.output_claims(&inputs.claims.ram_val_evaluation)
                    .unwrap(),
                reference.memory_value.output.claims.ram_val_evaluation
            );
            context.park_round_group(group);
            context.park_residue(registers);
            context.park_residue(ram);
            assert!(matches!(
                prepare_bound_ram!(context, ram_relation),
                Err(KernelError::Lifecycle {
                    resource: "value group",
                    violation: LifecycleViolation::AlreadyTaken,
                })
            ));
            // A session that never prepared holds no group. Once the group is
            // taken, a late RAM registration finds the slot consumed and leaves
            // the memory trace's RAM group in place.
            let mut late = BinaryProofState::for_witness(narrow(&witness)).unwrap();
            let mut registers = RegistersValEvaluationPrepare
                .prepare_with_plane(&mut late, narrow(&witness).plane_view(), registers_inputs())
                .unwrap();
            assert!(matches!(
                registers.take_round_group(
                    &mut BinaryProofState::for_witness(narrow(&witness)).unwrap(),
                ),
                Err(KernelError::Lifecycle {
                    resource: "value group",
                    violation: LifecycleViolation::Unwritten,
                })
            ));
            let _group = registers.take_round_group(&mut late).unwrap().unwrap();
            assert!(registers.take_round_group(&mut late).unwrap().is_none());
            assert!(matches!(
                prepare_ram!(&mut late, ram_relation),
                Err(KernelError::Lifecycle {
                    resource: "value group",
                    violation: LifecycleViolation::AlreadyTaken,
                })
            ));
            let _ = late
                .take_ram_group()
                .unwrap();
        });
    }
    let wrong = RegistersValEvaluation::new(
        Configuration::RV64I,
        reg_relation.a_reg().to_vec(),
        reg_relation.r_bit().to_vec(),
        vec![],
    )
    .unwrap();
    assert!(matches!(
        RegistersValEvaluationPrepare.prepare_with_plane(
            &mut BinaryProofState::for_witness(narrow(&witness)).unwrap(),
            narrow(&witness).plane_view(),
            ProverInputs {
                relation: &wrong,
                claims: &inputs.claims.registers_val_evaluation,
                points: &wrong.input_points(),
                challenges: &challenges.registers_val_evaluation,
            },
        ),
        Err(KernelError::Backend { source })
            if matches!(
                source.downcast_ref::<BinaryJoltKernelError>(),
                Some(BinaryJoltKernelError::ValEvaluation(ValEvaluationError::PointLength {
                    expected: 6,
                    actual: 0,
                }))
            )
    ));
}

// keep: (c) the read preparers separate equal protected writes and retire them into value evaluation.
#[test]
fn port_read_preparers_match_replayed_words() {
    use crate::key::StaticBytecode;
    use crate::optimized::val::ValueCore;
    use crate::plane::{BinaryJoltWitness, BinaryWitnessView, InitialRam};
    use crate::state::ForeignWitness;
    use binary_jolt_arith::{Bytecode, CycleFacts};
    use binary_jolt_kernels::memory::ports::{
        RamPortAccess, RamPortEvents, RamPortId, RamPortWord,
    };
    use binary_jolt_kernels::ram::RamPortValues;
    use binary_jolt_verifier::stages::memory::read::ports::RamMemoryRead;
    use jolt_kernels::SumcheckKernel;
    use jolt_program::image::decode::decode_instruction;
    use jolt_riscv::RV64I;
    use jolt_sumcheck::ProveRounds;

    let layout = Layout::new(1, 5, 0).unwrap();
    let jal = decode_instruction(0x6f, 0, false, RV64I).unwrap();
    let bytecode =
        StaticBytecode::new(Arc::new(Bytecode::preprocess(&[jal], &layout).unwrap())).unwrap();
    let id = |port, lane| RamPortId {
        family: 3,
        record: 0,
        port,
        lane,
    };
    let write = |lane| RamPortWord {
        id: id(1, lane),
        address: 2 + lane,
        access: RamPortAccess::Write {
            old: None,
            delta: 1,
        },
    };
    let ports = RamPortEvents::new(
        2,
        32,
        [
            (
                0,
                RamPortWord {
                    id: id(0, 0),
                    address: 2,
                    access: RamPortAccess::Read { old: Some(1) },
                },
            ),
            (0, write(0)),
            (0, write(1)),
        ],
    )
    .unwrap();
    let witness = BinaryJoltWitness::from_facts_with_ram_ports(
        layout.clone(),
        bytecode,
        &[CycleFacts::default(); 2],
        vec![(2, 1), (3, 1)],
        vec![0; layout.configuration().register_count()],
        ports,
    )
    .unwrap();
    assert_eq!(&witness.final_ram[..4], &[0; 4]);
    let f = F128::from_raw;
    let mut relation = RamReadChecking::new(&layout, vec![f(0); 6], vec![f(7)])
        .unwrap()
        .with_protection(Arc::from([2..4, 5..6]), f(17));
    relation.ports_mut().memory = Some(RamMemoryRead {
        fold: f(13),
        target: f(1),
        words: vec![((3, 0, 0, 0), f(1))],
    });
    let q = [0, 1, 0, 0, 0].map(f);
    let trace = narrow(&witness);
    let view = trace.plane_view();
    let mut session = BinaryProofState::for_witness(trace).unwrap();
    let foreign_ports = RamPortEvents::new(2, 32, [(0, write(0))]).unwrap();
    for foreign in [
        BinaryWitnessView {
            ram_ports: &foreign_ports,
            ..view
        },
        BinaryWitnessView {
            ram_ports: &RamPortEvents::EMPTY,
            ..view
        },
        BinaryWitnessView {
            initial_ram: InitialRam::Host(&[(2, 2), (3, 1)]),
            ..view
        },
    ] {
        assert!(matches!(
            RamReadCheckingPrepare::cpu_kernel(&mut session, foreign, &relation, Some(&q)),
            Err(KernelError::Backend { source })
                if source.is::<ForeignWitness>()
        ));
        assert!(matches!(
            session.memory_state(),
            MemoryTraceState::Unwritten
        ));
    }
    let mut cpu =
        RamReadCheckingPrepare::cpu_kernel(&mut session, view, &relation, Some(&q)).unwrap();
    let input_claim = (f(1) + f(7)) * f(17) + f(13);
    let mut claim = input_claim;
    let a_ram = [3, 9, 22, 0, 6].map(f);
    let mut bind = None;
    for (round, r) in a_ram.into_iter().chain([f(11)]).enumerate() {
        let message = cpu.prove_round(bind, round, claim).unwrap();
        claim = message.evaluate(r);
        bind = Some(r);
    }
    cpu.finish_rounds(bind.unwrap()).unwrap();
    let both_words = f(9) * (f(1) + f(22)) * (f(1) + f(6));
    let native_selector = (f(1) + f(3)) * (f(1) + f(9)) * (f(1) + f(22)) * (f(1) + f(6));
    let first_cycle = f(1) + f(11);
    let native = [native_selector, both_words * first_cycle];
    let shares = [RamPortValues {
        family: 3,
        ra: f(13) * (f(1) + f(3)) * both_words * first_cycle,
        wa: Some(both_words * first_cycle),
    }];
    let (claims, cpu_shares) = cpu.values().unwrap();
    assert_eq!([claims.ram_ra, claims.ram_val], native);
    assert_eq!(cpu_shares, shares);
    Box::new(cpu).park_residue(&mut session);
    // The value group's RAM member takes both retired columns. The one write
    // lands at cycle 0, so `W(j) = both_words * eq(j, 0)` and `lt(0, r_4) = r_4`.
    let ([r_4], [c_val, c_final], outer, r_5) = ([f(5)], [f(19), f(23)], f(29), f(31));
    let claim = (c_val * r_4 + c_final) * both_words;
    let terminal = (c_val * (f(1) + r_5) * r_4 + c_final) * both_words * (f(1) + r_5);
    let compose = |session: &mut BinaryProofState<u64>| {
        for (address, bit) in [(&[f(1); 5], relation.r_bit()), (&a_ram, &[f(1); 6][..])] {
            assert!(matches!(
                session.take_address_with_port_writes(address, bit),
                Err(KernelError::Lifecycle {
                    violation: LifecycleViolation::PointMismatch,
                    ..
                })
            ));
        }
        let (native_column, writes) = session
            .take_address_with_port_writes(&a_ram, relation.r_bit())
            .unwrap();
        assert!(matches!(
            session.take_address_with_port_writes(&a_ram, relation.r_bit()),
            Err(KernelError::Lifecycle {
                violation: LifecycleViolation::AlreadyTaken,
                ..
            })
        ));
        assert_eq!(native_column, [native_selector; 2]);
        assert_eq!(writes.len(), 1);
        assert_eq!(writes[0].family, 3);
        assert_eq!(writes[0].values, [(0, both_words)]);
        let core = match &mut session.value_group(&[r_4], relation.r_bit()).unwrap().core {
            ValueCore::Cpu(core) => Some(core),
        };
        let mut member = core
            .unwrap()
            .ram(native_column, writes, [c_val, c_final], None)
            .unwrap();
        let mut group = session.take_value_group().unwrap().unwrap();
        group
            .configure(&[GroupMemberInput {
                slot: 1,
                coefficient: outer,
                input_claim: claim,
            }])
            .unwrap();
        let message = group.prove_round(None, 0, outer * claim).unwrap();
        member.accept_group_round(None, 0).unwrap();
        group.finish_rounds(r_5).unwrap();
        member.accept_group_finish(r_5).unwrap();
        assert_eq!(group.final_native_claim(1).unwrap(), terminal);
        let [ra, store, _] = member.final_values().unwrap();
        assert_eq!([ra, store], [native_selector, f(0)]);
        message
    };
    let message = compose(&mut session);
    assert_eq!(message.evaluate(r_5), outer * terminal);
}
