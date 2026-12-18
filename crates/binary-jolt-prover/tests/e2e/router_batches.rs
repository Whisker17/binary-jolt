//! Independent machine and cube oracles for the two router batches.
use super::routes::{bit, fetched, lane_claims, point, selector, source};
use crate::support::{self, narrow};
use binary_jolt_prover::recorder::ClaimRecorder;
use binary_jolt_transcript::ScriptedLaneInspection;

use binary_jolt_arith::Layout;
use binary_jolt_prover::plane::BinaryJoltPlane;
use binary_jolt_prover::plane::BinaryJoltWitness;
use binary_jolt_prover::stages::StageProver;
use binary_jolt_prover::stages::{
    router::cycles::{RouterCyclesBatchKernels, RouterCyclesBatchSumchecks},
    router::slots::{RouterSlotsBatchKernels, RouterSlotsBatchSumchecks},
};
use binary_jolt_prover::state::BinaryProofState;
use binary_jolt_verifier::claims::{
    router_cycle::{
        RouterCycleBranchInputClaims, RouterCycleCompareInputClaims, RouterCycleMemoryInputClaims,
        RouterCycleShiftInputClaims, RouterCycleVariantInputClaims,
    },
    router_short_lane::RouterShortLaneInputClaims,
};
use binary_jolt_verifier::ids::Router;
use binary_jolt_verifier::points::{eq_index, to_high_to_low};
use binary_jolt_verifier::proof::BatchProof;
use binary_jolt_verifier::public::routes::{RouteTensors, ROUTERS};
use binary_jolt_verifier::stages::router::cycles::verify::Inputs as CycleInputs;
use binary_jolt_verifier::stages::router::cycles::verify::{
    expand as expand_cycle, values as cycle_values,
};
use binary_jolt_verifier::stages::router::slots::verify::Inputs as ShortInputs;
use binary_jolt_verifier::stages::spartan::lane::LANE_ROW_VARIABLES;
use binary_jolt_verifier::stages::{
    router::cycles as router_cycles, router::slots as router_slots,
};
use binary_jolt_verifier::stages::{
    router::cycles::RouterCyclesBatchInputClaims,
    router::slots::{RouterSlotsBatchInputClaims, RouterSlotsBatchInputPoints},
};
use jolt_kernels::KernelContext;
use jolt_poly::Polynomial;
use jolt_sumcheck::SequentialRounds;

use binary_jolt_verifier::transcript::recorded_fixture;
use jolt_verifier::stages::relations::ConcreteSumcheck;
use rand::{rngs::StdRng, SeedableRng};
use std::sync::Arc;

use binary_jolt_prover::key::StaticBytecode;
use common::constants::RAM_START_ADDRESS;
use jolt_field::{One, Ring, Zero, F128};

fn scalar(value: bool) -> F128 {
    F128::from_u64(u64::from(value))
}
// These slot lists are the test's literal cube domains of the routers.
fn domains(router: Router) -> (&'static [usize], &'static [usize], &'static [usize]) {
    match router {
        Router::Variant => (
            &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            &[10, 11, 12, 13, 14, 15],
            &[16],
        ),
        Router::Shift => (
            &[0, 1, 2, 3, 4, 5],
            &[6, 7, 8, 9, 10, 11, 12, 13, 14],
            &[15, 16],
        ),
        Router::Memory => (
            &[0, 1, 2, 3, 4, 5, 9],
            &[6, 7, 8, 11, 12, 13, 14],
            &[10, 15, 16],
        ),
        Router::Compare => (
            &[0, 1, 2, 3, 4, 5, 12, 13],
            &[6, 7, 8, 9, 10, 11, 14, 15, 16],
            &[],
        ),
        Router::Branch => (
            &[0, 1, 2, 3, 4, 5, 6],
            &[],
            &[7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
        ),
    }
}
fn source_at(witness: &BinaryJoltWitness, router: Router, x: &[F128], cycle: usize) -> F128 {
    let (slots, _, _) = domains(router);
    let p: Vec<_> = slots.iter().map(|&k| x[k]).collect();
    (0..1 << slots.len())
        .filter(|&s| {
            source(
                router,
                witness.layout(),
                fetched(witness, cycle),
                &witness.bits()[cycle],
                &witness.cycle_words(cycle).unwrap(),
                s,
                (0, 0),
            )
        })
        .map(|s| eq_index(&p, s).unwrap())
        .sum()
}
fn select_at(witness: &BinaryJoltWitness, router: Router, x: &[F128], cycle: usize) -> F128 {
    let (_, slots, _) = domains(router);
    let p: Vec<_> = slots.iter().map(|&k| x[k]).collect();
    let variant = fetched(witness, cycle).variant.unwrap();
    (0..1 << slots.len())
        .filter(|&h| selector(router, witness.layout(), variant, &witness.bits()[cycle], h))
        .map(|h| eq_index(&p, h).unwrap())
        .sum()
}
fn evaluate(values: Vec<F128>, point: &[F128]) -> F128 {
    Polynomial::new(values).evaluate(&to_high_to_low(point))
}
fn word_at(word: u64, p: &[F128]) -> F128 {
    (0..64)
        .filter(|i| (word >> i) & 1 != 0)
        .map(|i| eq_index(p, i).unwrap())
        .sum()
}
fn position_at(witness: &BinaryJoltWitness, cycle: usize, digit: usize, x: &[F128]) -> F128 {
    let full = witness.layout().pos_ra()[digit].full(&witness.bits()[cycle]);
    (0..8)
        .filter(|k| (full >> k) & 1 != 0)
        .map(|k| eq_index(&x[6 + 3 * digit..9 + 3 * digit], k).unwrap())
        .sum()
}
fn kind_at(witness: &BinaryJoltWitness, cycle: usize, router: Router, x: &[F128]) -> F128 {
    let v = fetched(witness, cycle).variant.unwrap();
    let (index, p) = match router {
        Router::Variant => (witness.layout().configuration().selector(v), &x[10..16]),
        Router::Shift => (v.shift().map(|s| s.kind.index()), &x[12..15]),
        Router::Memory => (
            v.access().and_then(|a| a.kind).map(|k| k.index()),
            &x[11..15],
        ),
        Router::Compare => (v.key_kind().map(|k| k.index()), &x[14..17]),
        Router::Branch => return scalar(v.branch().is_some()),
    };
    index.map_or(F128::zero(), |i| eq_index(p, i).unwrap())
}
fn terminal_selector(witness: &BinaryJoltWitness, router: Router, x: &[F128], r3: &[F128]) -> F128 {
    let n = witness.bits().len();
    let kind = evaluate((0..n).map(|j| kind_at(witness, j, router, x)).collect(), r3);
    let low = || evaluate((0..n).map(|j| position_at(witness, j, 0, x)).collect(), r3);
    let high = || evaluate((0..n).map(|j| position_at(witness, j, 1, x)).collect(), r3);
    match router {
        Router::Variant => kind,
        Router::Shift | Router::Compare => kind * low() * high(),
        Router::Memory => kind * low(),
        Router::Branch => {
            kind * evaluate(
                witness
                    .bits()
                    .iter()
                    .map(|bits| scalar(bit(bits, witness.layout().should_branch())))
                    .collect(),
                r3,
            )
        }
    }
}
fn prove_router_batches(witness: &BinaryJoltWitness) {
    let mut rng = StdRng::seed_from_u64(0x033a_033b);
    let rho_1 = point(&mut rng, LANE_ROW_VARIABLES);
    let r1 = point(&mut rng, witness.bits().len().ilog2() as usize);
    let routes = Arc::new(RouteTensors::lane(witness.layout(), false).unwrap());
    let short = RouterSlotsBatchSumchecks::new(
        rho_1.clone(),
        r1.clone(),
        Arc::clone(&routes),
        witness.layout(),
    )
    .unwrap();
    let [az, bz, cz] = lane_claims(witness, &rho_1, &r1);
    let inputs = RouterSlotsBatchInputClaims {
        router_short: RouterShortLaneInputClaims { az, bz, cz },
    };
    let input_points = RouterSlotsBatchInputPoints {
        router_short: short.router_short.input_points(),
    };
    let mut prover = recorded_fixture(b"rv64i-router-batches");
    let mut verifier = recorded_fixture(b"rv64i-router-batches");
    let mut stage_transcript = recorded_fixture(b"rv64i-router-batches");
    let challenges = short.draw_challenges(&mut prover).unwrap();
    let proof = short
        .prove(
            &mut KernelContext::<_, _, BinaryJoltPlane, _>::with_plane(
                &RouterSlotsBatchKernels::default(),
                Box::new(narrow(witness).plane_view()),
                BinaryProofState::for_witness(narrow(witness)).unwrap(),
            ),
            &mut SequentialRounds,
            &inputs,
            &input_points,
            &challenges,
            ClaimRecorder::derived_inputs(),
            &mut prover,
        )
        .unwrap();
    let twin = short.draw_challenges(&mut verifier).unwrap();
    let (outputs, _) = short
        .verify_hosted(
            &inputs,
            &input_points,
            &twin,
            &proof.output_claims,
            &proof.recorded.proof,
            &[],
            &mut verifier,
            &[],
        )
        .unwrap();
    short.append_output_claims(&mut verifier, &proof.output_claims);
    assert_eq!(prover.state(), verifier.state());
    assert_eq!(outputs, proof.output_points);
    let mut x = vec![F128::zero(); 17];
    let p = &proof.output_points.router_short;
    let values = &proof.output_claims.router_short;
    for (router, restricted) in ROUTERS
        .into_iter()
        .zip([&p.variant, &p.shift, &p.memory, &p.compare, &p.branch])
    {
        let (src, sel, _) = domains(router);
        for (&slot, &value) in src.iter().chain(sel).zip(restricted) {
            x[slot] = value;
        }
    }
    // Variant omits slot 16; Compare includes every slot and fixes it here.
    for (&slot, &value) in domains(Router::Compare)
        .0
        .iter()
        .chain(domains(Router::Compare).1)
        .zip(&p.compare)
    {
        x[slot] = value;
    }
    {
        let wire = BatchProof {
            rounds: proof.recorded.proof.clone(),
            values: router_slots::verify::values(&proof.output_claims),
        };
        let output = router_slots::verify::verify_converted(
            &wire,
            &mut stage_transcript,
            ShortInputs {
                batch: RouterSlotsBatchSumchecks::new(
                    rho_1.clone(),
                    r1.clone(),
                    Arc::clone(&routes),
                    witness.layout(),
                )
                .unwrap(),
                claims: inputs.clone(),
                points: input_points.clone(),
            },
        )
        .unwrap();
        assert_eq!(output.x, x);
        assert_eq!(stage_transcript.state(), prover.state());
    }
    for (router, restricted) in ROUTERS
        .into_iter()
        .zip([&p.variant, &p.shift, &p.memory, &p.compare, &p.branch])
    {
        let (src, sel, _) = domains(router);
        let expected: Vec<_> = src.iter().chain(sel).map(|&slot| x[slot]).collect();
        assert_eq!(restricted, &expected, "short {router:?} opening point");
    }
    let folds = [
        values.variant,
        values.shift,
        values.memory,
        values.compare,
        values.branch,
    ];
    if (0..witness.bits().len()).any(|j| fetched(witness, j).variant.unwrap().shift().is_some()) {
        for (router, fold) in ROUTERS.into_iter().zip(folds) {
            assert!(!fold.is_zero(), "nonzero synthetic {router:?} fold");
        }
    }
    for (router, &fold) in ROUTERS.iter().zip(&folds) {
        let direct: F128 = (0..witness.bits().len())
            .map(|j| {
                eq_index(&r1, j).unwrap()
                    * source_at(witness, *router, &x, j)
                    * select_at(witness, *router, &x, j)
            })
            .sum();
        assert_eq!(fold, direct);
    }
    let terminal: F128 = ROUTERS
        .into_iter()
        .zip(folds)
        .map(|(router, fold)| {
            short
                .router_short
                .route_weight(
                    challenges.router_short.lane_a,
                    challenges.router_short.lane_b,
                    router,
                    &x,
                )
                .unwrap()
                * fold
        })
        .sum();
    assert_eq!(
        short
            .router_short
            .expected_output(
                &input_points.router_short,
                values,
                p,
                &challenges.router_short
            )
            .unwrap(),
        terminal
    );

    let short_proof = proof;
    let short_inputs = inputs;
    let short_input_points = input_points;
    let cycle = RouterCyclesBatchSumchecks::new(witness.layout(), r1.clone(), x.clone()).unwrap();
    let inputs = RouterCyclesBatchInputClaims {
        variant: RouterCycleVariantInputClaims { fold: folds[0] },
        shift: RouterCycleShiftInputClaims { fold: folds[1] },
        memory: RouterCycleMemoryInputClaims { fold: folds[2] },
        compare: RouterCycleCompareInputClaims { fold: folds[3] },
        branch: RouterCycleBranchInputClaims { fold: folds[4] },
    };
    let input_points = cycle.input_points().unwrap();
    let challenges = cycle.draw_challenges(&mut prover).unwrap();
    let proof = cycle
        .prove(
            &mut KernelContext::<_, _, BinaryJoltPlane, _>::with_plane(
                &RouterCyclesBatchKernels::default(),
                Box::new(narrow(witness).plane_view()),
                BinaryProofState::for_witness(narrow(witness)).unwrap(),
            ),
            &mut SequentialRounds,
            &inputs,
            &input_points,
            &challenges,
            ClaimRecorder::derived_inputs(),
            &mut prover,
        )
        .unwrap();
    let twin = cycle.draw_challenges(&mut verifier).unwrap();
    let (points, _) = cycle
        .verify_hosted(
            &inputs,
            &input_points,
            &twin,
            &proof.output_claims,
            &proof.recorded.proof,
            &[],
            &mut verifier,
            &[],
        )
        .unwrap();
    cycle.append_output_claims(&mut verifier, &proof.output_claims);
    assert_eq!(prover.state(), verifier.state());
    assert_eq!(points, proof.output_points);
    {
        let wire = BatchProof {
            rounds: proof.recorded.proof.clone(),
            values: router_cycles::verify::values(&proof.output_claims, &inputs),
        };
        let output = router_cycles::verify::verify_converted(
            &wire,
            &mut stage_transcript,
            CycleInputs {
                batch: RouterCyclesBatchSumchecks::new(witness.layout(), r1.clone(), x.clone())
                    .unwrap(),
                claims: inputs.clone(),
                points: input_points.clone(),
            },
        )
        .unwrap();
        assert_eq!(output.points, points);
        assert_eq!(stage_transcript.state(), prover.state());
    }
    let r3 = &points.branch.branch;
    let expected_word: Vec<_> = x[..6].iter().chain(r3).copied().collect();
    for actual in [
        &points.variant.rs1_value,
        &points.variant.rs2_value,
        &points.variant.rd_pre_value,
        &points.variant.imm,
        &points.variant.fall_through_pc,
        &points.variant.pc_plus_imm,
        &points.variant.pc,
        &points.variant.next_pc,
        &points.shift.rs2_value,
        &points.memory.rd_pre_value,
        &points.memory.ram_read_value,
        &points.compare.rs1_value,
        &points.compare.rs2_value,
        &points.compare.imm,
        &points.branch.fall_through_pc,
        &points.branch.pc_plus_imm,
    ] {
        assert_eq!(actual, &expected_word);
    }
    for (actual, prefix) in [
        (&points.variant.variant_bits, &x[..10]),
        (&points.variant.variant, &x[10..16]),
        (&points.shift.shift_kind, &x[12..15]),
        (&points.memory.access_kind, &x[11..15]),
        (&points.compare.key_kind, &x[14..17]),
        (&points.shift.pos_ra_0, &x[6..9]),
        (&points.memory.pos_ra_0, &x[6..9]),
        (&points.compare.pos_ra_0, &x[6..9]),
        (&points.shift.pos_ra_1, &x[9..12]),
        (&points.compare.pos_ra_1, &x[9..12]),
        (&points.branch.branch, &x[..0]),
        (&points.branch.should_branch, &x[..0]),
    ] {
        let expected: Vec<_> = prefix.iter().chain(r3).copied().collect();
        assert_eq!(actual, &expected);
    }
    let eq_cycle = evaluate(
        (0..witness.bits().len())
            .map(|j| eq_index(&r1, j).unwrap())
            .collect(),
        r3,
    );
    macro_rules! check_relation {
        ($member:ident,$router:expr,$fold:expr) => {{
            assert_eq!(
                cycle
                    .$member
                    .input_claim(&inputs.$member, &challenges.$member)
                    .unwrap(),
                $fold
            );
            let src = evaluate(
                (0..witness.bits().len())
                    .map(|j| source_at(witness, $router, &x, j))
                    .collect(),
                r3,
            );
            let expected = eq_cycle * src * terminal_selector(witness, $router, &x, r3);
            assert_eq!(
                cycle
                    .$member
                    .expected_output(
                        &input_points.$member,
                        &proof.output_claims.$member,
                        &points.$member,
                        &challenges.$member
                    )
                    .unwrap(),
                expected
            );
        }};
    }
    check_relation!(variant, Router::Variant, folds[0]);
    check_relation!(shift, Router::Shift, folds[1]);
    check_relation!(memory, Router::Memory, folds[2]);
    check_relation!(compare, Router::Compare, folds[3]);
    check_relation!(branch, Router::Branch, folds[4]);

    let v = &proof.output_claims.variant;
    let s = &proof.output_claims.shift;
    let m = &proof.output_claims.memory;
    let c = &proof.output_claims.compare;
    let b = &proof.output_claims.branch;
    let actual = [
        v.rs1_value,
        v.rs2_value,
        v.rd_pre_value,
        v.imm,
        v.fall_through_pc,
        v.pc_plus_imm,
        v.pc,
        v.next_pc,
        v.variant_bits,
        v.variant,
        s.shift_kind,
        s.pos_ra_0,
        s.pos_ra_1,
        m.ram_read_value,
        m.access_kind,
        c.key_kind,
        b.branch,
        b.should_branch,
    ];
    for (claim, &value) in actual.iter().enumerate() {
        let table = (0..witness.bits().len())
            .map(|j| {
                let row = fetched(witness, j);
                let words = witness.cycle_words(j).unwrap();
                let word = match claim {
                    0 => Some(words.rs1_value),
                    1 => Some(words.rs2_value),
                    2 => Some(words.rd_pre_value),
                    3 => Some(row.imm),
                    4 => Some(row.fall_through_pc),
                    5 => Some(row.pc_plus_imm),
                    6 => Some(row.pc),
                    7 => Some(words.next_pc),
                    13 => Some(words.ram_read_value),
                    _ => None,
                };
                if let Some(word) = word {
                    return word_at(word, &x[..6]);
                }
                match claim {
                    8 => {
                        let columns = witness.layout().variant_columns();
                        let inc = eq_index(&x[6..10], 8).unwrap()
                            * word_at(witness.layout().inc(&witness.bits()[j]), &x[..6]);
                        inc + columns
                            .filter(|&y| bit(&witness.bits()[j], y))
                            .map(|y| eq_index(&x[..10], 512 + y).unwrap())
                            .sum::<F128>()
                    }
                    9 => kind_at(witness, j, Router::Variant, &x),
                    10 => kind_at(witness, j, Router::Shift, &x),
                    11 => position_at(witness, j, 0, &x),
                    12 => position_at(witness, j, 1, &x),
                    14 => kind_at(witness, j, Router::Memory, &x),
                    15 => kind_at(witness, j, Router::Compare, &x),
                    16 => scalar(row.variant.unwrap().branch().is_some()),
                    17 => scalar(bit(&witness.bits()[j], witness.layout().should_branch())),
                    _ => unreachable!(),
                }
            })
            .collect();
        assert_eq!(value, evaluate(table, r3), "wire claim {claim}");
    }
    if (0..witness.bits().len()).any(|j| fetched(witness, j).variant.unwrap().shift().is_some()) {
        for changed in 0..18 {
            let mut transcript = recorded_fixture(b"rv64i-router-batches");
            let short_challenges = short.draw_challenges(&mut transcript).unwrap();
            let _ = short
                .verify_hosted(
                    &short_inputs,
                    &short_input_points,
                    &short_challenges,
                    &short_proof.output_claims,
                    &short_proof.recorded.proof,
                    &[],
                    &mut transcript,
                    &[],
                )
                .unwrap();
            short.append_output_claims(&mut transcript, &short_proof.output_claims);
            let challenges = cycle.draw_challenges(&mut transcript).unwrap();
            let mut wire = cycle_values(&proof.output_claims, &inputs);
            let cells = [
                &mut wire.rs1_value,
                &mut wire.rs2_value,
                &mut wire.rd_pre_value,
                &mut wire.imm,
                &mut wire.fall_through_pc,
                &mut wire.pc_plus_imm,
                &mut wire.pc,
                &mut wire.next_pc,
                &mut wire.variant_bits,
                &mut wire.variant,
                &mut wire.shift_kind,
                &mut wire.pos_ra_0,
                &mut wire.pos_ra_1,
                &mut wire.ram_read_value,
                &mut wire.access_kind,
                &mut wire.key_kind,
                &mut wire.branch,
                &mut wire.should_branch,
            ];
            *cells.into_iter().nth(changed).unwrap() += F128::one();
            let changed_claims = expand_cycle(&wire);
            assert!(
                cycle
                    .verify_hosted(
                        &inputs,
                        &input_points,
                        &challenges,
                        &changed_claims,
                        &proof.recorded.proof,
                        &[],
                        &mut transcript,
                        &[],
                    )
                    .is_err(),
                "changed cycle cell {changed}"
            );
        }
    }
}

// keep: (e) every router cycle value is bound on a program that reaches all five routers
#[test]
fn synthetic_router_batches_bind_all_eighteen_cycle_values() {
    let (statement, _, source) = support::counting_loop();
    let layout = Layout::new(6, 6, source.layout().lowest_address()).unwrap();
    let instructions = [
        support::asm::sll(1, 1, 1),
        support::asm::srl(1, 1, 1),
        support::asm::sra(1, 1, 1),
        support::asm::sllw(1, 1, 1),
        support::asm::srlw(1, 1, 1),
        support::asm::sraw(1, 1, 1),
        support::asm::slt(1, 1, 1),
        support::asm::sltu(1, 1, 1),
        support::asm::slti(1, 1, 1),
        support::asm::sltiu(1, 1, 1),
        support::asm::lb(1, 1, 0),
        support::asm::lh(1, 1, 0),
        support::asm::lw(1, 1, 0),
        support::asm::ld(1, 1, 0),
        support::asm::lbu(1, 1, 0),
        support::asm::lhu(1, 1, 0),
        support::asm::lwu(1, 1, 0),
        support::asm::sb(1, 1, 0),
        support::asm::sh(1, 1, 0),
        support::asm::sw(1, 1, 0),
        support::asm::sd(1, 1, 0),
        support::asm::beq(1, 1, 0),
        support::asm::bne(1, 1, 0),
        support::asm::blt(1, 1, 0),
        support::asm::bge(1, 1, 0),
        support::asm::bltu(1, 1, 0),
        support::asm::bgeu(1, 1, 0),
        support::asm::add(1, 1, 1),
        support::asm::and(1, 1, 1),
        support::asm::jal(1, 0),
        support::asm::jal(0, 0),
    ];
    let program: Vec<_> = instructions
        .into_iter()
        .enumerate()
        .map(|(i, instruction)| (RAM_START_ADDRESS + 4 * i as u64, instruction))
        .collect();
    let bytecode = Arc::new(support::harness::bytecode(&program, &layout));
    let witness = BinaryJoltWitness::synthetic(
        0x726f_7574,
        layout,
        StaticBytecode::new(bytecode).unwrap(),
        &statement.device.memory_layout,
        source.initial_ram().to_vec(),
        5,
    )
    .unwrap();
    for router in [
        Router::Shift,
        Router::Memory,
        Router::Compare,
        Router::Branch,
    ] {
        assert!((0..witness.bits().len()).any(|j| match router {
            Router::Shift => fetched(&witness, j).variant.unwrap().shift().is_some(),
            Router::Memory => fetched(&witness, j)
                .variant
                .unwrap()
                .access()
                .and_then(|a| a.kind)
                .is_some(),
            Router::Compare => fetched(&witness, j).variant.unwrap().key_kind().is_some(),
            Router::Branch => fetched(&witness, j).variant.unwrap().branch().is_some(),
            Router::Variant => false,
        }));
    }
    prove_router_batches(&witness);
}

// keep: (c) both router batches match direct sums over a replayed witness
#[test]
fn router_batches_accept_interpreter_and_replay_counting_loop() {
    let (_, _, source) = support::counting_loop();
    let witness = BinaryJoltWitness::from_facts(
        source.layout().clone(),
        StaticBytecode::new(Arc::clone(source.bytecode())).unwrap(),
        &support::counting_loop_facts(),
        source.initial_ram().to_vec(),
    )
    .unwrap();
    prove_router_batches(&witness);
}
