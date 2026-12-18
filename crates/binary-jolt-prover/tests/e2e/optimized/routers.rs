//! Public router geometry and CPU adapter lifecycle contracts.
use crate::{execute::run_in_pool, support};

use binary_jolt_arith::{Configuration, Layout};
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_kernels::{
    router::shape::{
        selector_counts, BitEntry, RouterError, RouterShape, RouterShapeRequest, SlotVariable,
        WordSource,
    },
    source::ValidatedTrace,
    BinaryJoltKernelError,
};
use binary_jolt_prover::plane::BinaryJoltPlane;
use binary_jolt_prover::state::{BinaryProofState, FoldState, WithState};
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    optimized::routers::{router_shapes, RouterCycleShiftPrepare, RouterCycleVariantPrepare},
    stages::router::slots as router_slots,
};
use binary_jolt_verifier::{
    ids::Router,
    public::routes::{idle_slots, selector_slots, source_slots, RouteTensors, ROUTERS},
    stages::router::cycles::RouterCycleVariant,
    statement::CheckedInputs,
};
use jolt_field::F128;
use jolt_kernels::KernelContext;
use jolt_kernels::{
    KernelError, LifecycleViolation, PrepareKernelWithPlane, ProverInputs, SumcheckKernelError,
};
use jolt_sumcheck::{GroupMemberInput, SumcheckError};
use jolt_verifier::stages::relations::ConcreteSumcheck;
use std::sync::Arc;
use support::{narrow, PROGRAMS};

// keep: (c) the prover's router shapes equal the verifier's public slots and routes
#[test]
fn shapes_match_public_slots_routes_and_committed_bank_extent() {
    for (b, a) in [(4, 5), (10, 14), (20, 20), (3, 32)] {
        let layout = Layout::new(b, a, 0).unwrap();
        let columns = TraceLayout::new(&layout);
        let routes = RouteTensors::lane(&layout, false).unwrap();
        let shapes = router_shapes(&columns, &layout, &routes).unwrap();
        assert_eq!(shapes.len(), ROUTERS.len());
        for (router, shape) in ROUTERS.into_iter().zip(&shapes) {
            let sources: Vec<_> = shape
                .slot_map()
                .iter()
                .filter_map(|&(slot, variable)| match variable {
                    SlotVariable::Bit(_) | SlotVariable::Word(_) => Some(slot),
                    SlotVariable::Selector { .. } => None,
                })
                .collect();
            assert_eq!(sources, source_slots(router), "{router:?} source slots");
            let selectors: Vec<_> = shape
                .factors()
                .iter()
                .flat_map(|factor| factor.slots.iter().copied())
                .collect();
            assert_eq!(
                selectors,
                selector_slots(router),
                "{router:?} selector slots"
            );
            assert_eq!(
                shape.idle_slots(),
                idle_slots(router),
                "{router:?} idle slots"
            );
            let found: Vec<_> = shape
                .route()
                .iter()
                .map(|entry| (entry.column, entry.source, entry.selector))
                .collect();
            let expected: Vec<_> = routes
                .entries(router)
                .unwrap()
                .iter()
                .map(|entry| (entry.column, entry.source, entry.selector))
                .collect();
            assert_eq!(found, expected, "{router:?} route tensor");
            let rebuilt = RouterShape::new(RouterShapeRequest {
                slots: shape.slots(),
                sources: shape.sources().to_vec(),
                factors: shape.factors().to_vec(),
                word_slots: shape.word_slots().to_vec(),
                log_outputs: shape.log_outputs(),
                route: shape.route().to_vec(),
            })
            .unwrap();
            assert_eq!(rebuilt, *shape, "{router:?} checked shape");
            if router == Router::Variant && matches!((b, a), (20, 20) | (3, 32)) {
                let bits: Vec<_> = shape
                    .sources()
                    .iter()
                    .enumerate()
                    .filter_map(|(slot, word)| matches!(word, WordSource::Bits(_)).then_some(slot))
                    .collect();
                let expected = if a == 20 {
                    vec![9, 10, 12]
                } else {
                    vec![9, 10, 11, 12]
                };
                assert_eq!(bits, expected, "Variant Bits slots at ({b}, {a})");
            }
        }
    }
    // The constant is word 12 at every RAM width.
    for configuration in [Configuration::RV64I, Configuration::ALL_ON] {
        let layout = Layout::new_with_configuration(20, 20, 0, configuration).unwrap();
        let columns = TraceLayout::new(&layout);
        let routes = RouteTensors::lane(&layout, false).unwrap();
        let shapes = router_shapes(&columns, &layout, &routes).unwrap();
        let sources = shapes[Router::Variant.index()].sources();
        assert_eq!(sources.len(), 16);
        assert_eq!(sources[8], WordSource::Trace(TraceLayout::inc_word()));
        assert_eq!(sources[11], WordSource::Zero);
        assert_eq!(sources[12], WordSource::Bits(vec![BitEntry::One]));
        assert_eq!(sources[13..15], [WordSource::Zero, WordSource::Zero]);
        assert_eq!(sources[15], WordSource::Zero);
    }
}

// keep: (c) selector counts equal the replayed variant counts
#[test]
fn variant_selector_counts_equal_replay_variant_counts() {
    for program in PROGRAMS {
        let (_, _, witness) = support::program_fixture(program, 6);
        let source = Arc::clone(narrow(&witness).view());
        let routes = RouteTensors::lane(witness.layout(), false).unwrap();
        let shapes = router_shapes(source.layout(), witness.layout(), &routes).unwrap();
        let variant = ROUTERS
            .into_iter()
            .zip(&shapes)
            .find_map(|(router, shape)| (router == Router::Variant).then_some(shape))
            .unwrap();
        let trace = ValidatedTrace::new(source).unwrap();
        let found = selector_counts(&trace, variant).unwrap();
        let expected: Vec<_> = witness
            .variant_cycles()
            .iter()
            .map(|&count| count as usize)
            .collect();
        assert_eq!(found, expected, "{} Variant selectors", program.name());
    }
}

// keep: (a) the cycle adapter's points, round order and single finish are typed errors that keep valid state
#[test]
fn cycle_adapter_rejects_wrong_points_and_finishes_once_after_the_rounds() {
    let (statement, preprocessing, witness) = support::separating_fixture();
    let reference = support::reference_batches(&statement, &preprocessing, &witness);
    let inputs = &reference.router_cycles.inputs;
    let challenges = inputs
        .batch
        .draw_challenges(&mut reference.router_cycles.transcript.fork())
        .unwrap();
    let relation = &inputs.batch.variant;
    let out_of_sequence = |result: Result<(), SumcheckError<F128>>| {
        matches!(
            result,
            Err(SumcheckError::Backend { source })
                if matches!(
                    source.downcast_ref::<BinaryJoltKernelError>(),
                    Some(BinaryJoltKernelError::Router(RouterError::GroupFinalTransition))
                )
        )
    };
    for (threads, prepare_shift) in [(1, false), (1, true), (12, true)] {
        run_in_pool(threads, || {
            let mut session = BinaryProofState::for_witness(narrow(&witness)).unwrap();
            let _shift = prepare_shift.then(|| {
                let shift = RouterCycleShiftPrepare
                    .prepare_with_plane(
                        &mut session,
                        narrow(&witness).plane_view(),
                        ProverInputs {
                            relation: &inputs.batch.shift,
                            claims: &inputs.claims.shift,
                            points: &inputs.points.shift,
                            challenges: &challenges.shift,
                        },
                    )
                    .unwrap();
                for wrong_cycle in [true, false] {
                    let mut r_1 = relation.r_1().to_vec();
                    let mut x = relation.x().to_vec();
                    if wrong_cycle {
                        r_1[0] += F128::from_raw(1);
                    } else {
                        x[0] += F128::from_raw(1);
                    }
                    let wrong = RouterCycleVariant::new(witness.layout(), r_1, x).unwrap();
                    let points = wrong.input_points().unwrap();
                    assert!(matches!(
                        RouterCycleVariantPrepare.prepare_with_plane(
                            &mut session,
                            narrow(&witness).plane_view(),
                            ProverInputs {
                                relation: &wrong,
                                claims: &inputs.claims.variant,
                                points: &points,
                                challenges: &challenges.variant,
                            }
                        ),
                        Err(KernelError::Lifecycle {
                            resource: "router cycle group",
                            violation: LifecycleViolation::PointMismatch,
                        })
                    ));
                }
                shift
            });
            let mut member = RouterCycleVariantPrepare
                .prepare_with_plane(
                    &mut session,
                    narrow(&witness).plane_view(),
                    ProverInputs {
                        relation,
                        claims: &inputs.claims.variant,
                        points: &inputs.points.variant,
                        challenges: &challenges.variant,
                    },
                )
                .unwrap();
            let mut claim = relation
                .input_claim(&inputs.claims.variant, &challenges.variant)
                .unwrap();
            assert!(member.prove_round(None, 0, claim).is_err());
            let mut group = member.take_round_group(&mut session).unwrap().unwrap();
            group
                .configure(&[GroupMemberInput {
                    slot: member.round_group().unwrap().slot,
                    coefficient: F128::from_raw(1),
                    input_claim: claim,
                }])
                .unwrap();
            let point: Vec<_> = (0..member.num_rounds())
                .map(|round| F128::from_raw(0x9e37_79b9_7f4a_7c15 + round as u128))
                .collect();
            // The core refuses a finish before the last round and the extraction
            // stays active for the finish that follows the rounds.
            assert!(out_of_sequence(group.finish_rounds(point[0])));
            for (round, &challenge) in point.iter().enumerate() {
                let bind = round.checked_sub(1).map(|previous| point[previous]);
                let message = group.prove_round(bind, round, claim).unwrap();
                member.accept_group_round(bind, round).unwrap();
                if round == 0 || round + 1 == point.len() {
                    assert!(matches!(
                        member.output_claims(&inputs.claims.variant),
                        Err(SumcheckKernelError::Backend { source })
                            if source.to_string() == "router extraction has not completed"
                    ));
                }
                claim = message.evaluate(challenge);
            }
            let last = point[point.len() - 1];
            assert!(matches!(
                member.accept_group_finish(last),
                Err(SumcheckError::Backend { source })
                    if source.to_string() == "router extraction has not completed"
            ));
            group.finish_rounds(last).unwrap();
            assert!(out_of_sequence(group.finish_rounds(last)));
            member.accept_group_finish(last).unwrap();
            let _ = member.output_claims(&inputs.claims.variant).unwrap();
        });
    }
}

// keep: (a) the short member reads the shared fold table once, at its own point
#[test]
fn short_consumes_shared_folds_and_rejects_wrong_points_or_second_take() {
    let (statement, preprocessing, witness) = support::separating_fixture();
    let reference = support::reference_batches(&statement, &preprocessing, &witness);
    let checked = CheckedInputs::of_statement(
        &preprocessing,
        &statement,
        witness.trace_exponent().unwrap(),
        witness.layout().log_K_ram() as u8,
        witness.final_pc(),
    )
    .unwrap();
    let inputs = &reference.router_slots.inputs;
    let relation = &inputs.batch.router_short;
    let columns = TraceLayout::new(witness.layout());
    let mut histograms = columns.ram_chunks().to_vec();
    histograms.extend([
        columns.pos(0).unwrap(),
        columns.pos(1).unwrap(),
        columns.keys_differ(),
    ]);
    for held in [false, true] {
        let mut session = BinaryProofState::for_witness(narrow(&witness)).unwrap();
        if held {
            session
                .fold_with_readout(
                    narrow(&witness).plane_view(),
                    relation.r_1(),
                    &histograms,
                    |_, _| Ok(()),
                )
                .unwrap();
            // A rebuild would need the released plan, so success shows the held
            // table is shared.
            session.source_mut().release_plan().unwrap();
            session
                .share_fold(narrow(&witness).plane_view(), relation.r_1())
                .unwrap();
            let mut wrong = relation.r_1().to_vec();
            wrong[0] += F128::from_raw(1);
            assert!(matches!(
                session.share_fold(narrow(&witness).plane_view(), &wrong),
                Err(KernelError::Lifecycle {
                    resource: "fold tables",
                    violation: LifecycleViolation::PointMismatch,
                })
            ));
            assert!(matches!(
                session.take_fold(&wrong),
                Err(KernelError::Lifecycle {
                    resource: "fold tables",
                    violation: LifecycleViolation::PointMismatch,
                })
            ));
            assert!(matches!(session.fold_state(), FoldState::Held(_)));
        }
        let backend = BinaryJoltBackend::optimized();
        let mut kernel_context = KernelContext::<_, _, BinaryJoltPlane, _>::with_plane(
            &backend,
            Box::new(narrow(&witness).plane_view()),
            session,
        );
        let mut transcript = reference.router_slots.transcript.fork();
        let _ = router_slots::prove(
            &checked,
            &mut kernel_context,
            &mut transcript,
            &reference.spartan_outer.output,
        )
        .unwrap();
        let challenges = inputs
            .batch
            .draw_challenges(&mut reference.router_slots.transcript.fork())
            .unwrap();
        kernel_context.apply_state(WithState(|state: &mut BinaryProofState| {
            assert!(matches!(state.fold_state(), FoldState::Taken));
            assert!(matches!(
                state.share_fold(narrow(&witness).plane_view(), relation.r_1()),
                Err(KernelError::Lifecycle {
                    resource: "fold tables",
                    violation: LifecycleViolation::AlreadyTaken,
                })
            ));
        }));

        assert!(matches!(
            kernel_context.prepare(ProverInputs {
                relation,
                claims: &inputs.claims.router_short,
                points: &inputs.points.router_short,
                challenges: &challenges.router_short,
            }),
            Err(KernelError::Lifecycle {
                resource: "fold tables",
                violation: LifecycleViolation::AlreadyTaken,
            })
        ));
    }
}
