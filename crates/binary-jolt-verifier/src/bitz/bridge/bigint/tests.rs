#![expect(
    clippy::indexing_slicing,
    clippy::unwrap_used,
    reason = "fixed-size test trace and checked fixture construction"
)]

use super::{
    record_phase, registration_phase, BigintBridgeProof, BigintCycleValues, PortExit,
    RegisteredBigint,
};
use crate::bitz::bigint::pointer::BigintPointer;
use crate::bitz::bigint::{BigintClassPlacement, BigintPlacement, BigintPortTiles};
use crate::bitz::bridge::claims::{PendingCycleClaim, SourceId};
use crate::bitz::bridge::gather::CYCLE_DEGREE;
use crate::bitz::bridge::weights::{Omega, OmegaTensor, WORD_BITS};
use crate::bitz::leaves::BigintNativeEndpoint;
use crate::grinding::{PhaseTable, VectorProver};
use crate::points::eq_index;
use crate::proof::RouterCycleValues;
use crate::stages::hosted::{verify_standalone, HostSchedule, HostedMember};
use crate::statement::FamilyDescriptor;
use crate::transcript::{recorded_fixture, RecordedTranscript};
use binary_jolt_arith::family::capacity::ranges;
use binary_jolt_arith::{family::segments::Placement, Layout};
use jolt_field::{One, Zero, F128};
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{
    prove_batch, BatchMember, BatchPrelude, ClearSumcheckRecorder, CompressedSumcheckProof,
    ProveRounds, SequentialRounds, SumcheckError, SumcheckRecorder,
};
use jolt_transcript::{Encoding, FieldTranscript, Transcript, TranscriptEvent};
use jolt_verifier::VerifierError;

const LOG_T: usize = 4;
const CYCLES: usize = 1 << LOG_T;
const BASE: usize = 1;

const LABEL: &[u8] = b"bigint-bridge-terminal-order";

fn placement() -> (BigintPlacement, FamilyDescriptor) {
    with_capacity(LOG_T, 1)
}

fn with_capacity(log_t: usize, capacity: u64) -> (BigintPlacement, FamilyDescriptor) {
    let geometry = BigintPointer::geometry(log_t as u32).unwrap();
    let extents = BigintPointer::blocks_for(&geometry)
        .flat_map(|(_, width)| ranges(capacity).map(move |(_, height)| width + height))
        .collect::<Vec<_>>();
    let layout = Layout::new(4, 5, 0).unwrap();
    let rects = Placement::new(&layout, log_t, &extents).unwrap();
    let mut counts = [0; 10];
    counts[0] = capacity;
    (
        BigintPlacement {
            counts,
            classes: vec![BigintClassPlacement {
                ordinal: 0,
                live: capacity,
                rects: Vec::new(),
                pointer: Some(
                    BigintPointer::placed_spans(geometry, capacity, rects.rects()).unwrap(),
                ),
                ports: Some(BigintPortTiles {
                    bases: Vec::new(),
                    delta: vec![rects.rects()[0]],
                    writer: 2,
                    words: 4,
                    lane_bits: 2,
                    capacity_log: capacity.next_power_of_two().ilog2(),
                }),
            }],
        },
        FamilyDescriptor::new(&layout, log_t, &[], &[]).unwrap(),
    )
}

fn register(
    placement: &BigintPlacement,
    endpoints: &[BigintNativeEndpoint],
    transcript: &mut RecordedTranscript,
) -> (RegisteredBigint, PendingCycleClaim) {
    for endpoint in endpoints {
        transcript.append(&endpoint.value);
    }
    let phases = PhaseTable::for_phases([registration_phase(placement)]).unwrap();
    let mut vectors = VectorProver::for_statement(phases.planned_phases());
    let bridge =
        RegisteredBigint::register(placement, endpoints, (transcript, &mut vectors)).unwrap();
    // At bit zero the call code (768) vanishes. Both RAM inputs have bit zero set.
    let residual = bridge
        .gathers()
        .iter()
        .map(|gather| {
            if gather.source == SourceId::Imm {
                return F128::zero();
            }
            let prefix = gather
                .port_weights()
                .map(|(_, _, omega)| omega.evaluate(&[], &[F128::zero(); WORD_BITS]).unwrap())
                .sum::<F128>();
            gather.value + prefix
        })
        .sum();
    let pending = PendingCycleClaim {
        r_bit: vec![F128::zero(); WORD_BITS],
        alphas: vec![F128::one(); bridge.gathers().len()],
        residual,
    };
    (bridge, pending)
}

struct Trace {
    pre: [F128; CYCLES],
    advice: [F128; CYCLES],
}

impl Trace {
    fn one_call() -> Self {
        let mut pre = [F128::zero(); CYCLES];
        pre[BASE] = F128::one();
        pre[BASE + 1] = F128::one();
        let mut advice = [F128::zero(); CYCLES];
        advice[BASE] = F128::one();
        Self { pre, advice }
    }

    fn prove_cycles(
        &self,
        bridge: &RegisteredBigint,
        pending: &PendingCycleClaim,
        transcript: &mut RecordedTranscript,
    ) -> (
        CompressedSumcheckProof<F128>,
        BigintCycleValues,
        RouterCycleValues,
    ) {
        let mut pushed = Vec::new();
        let tables = bridge
            .gathers()
            .iter()
            .zip([self.pre, self.pre, self.advice, [F128::zero(); CYCLES]])
            .map(|(gather, source)| {
                let mut weight = vec![F128::zero(); CYCLES];
                for term in &gather.weights {
                    let coefficient = term.omega.evaluate(&[], &pending.r_bit).unwrap();
                    weight[BASE + term.offset] += coefficient;
                    pushed.push((BASE + term.offset, coefficient));
                }
                [weight, source.to_vec()]
            })
            .collect();
        let (rounds, point) = prove_quadratic(tables, pending.residual, transcript);
        let coverage = eq_index(&point, BASE).unwrap();
        let lift = |table: &[F128]| {
            table
                .iter()
                .enumerate()
                .map(|(cycle, &value)| value * eq_index(&point, cycle).unwrap())
                .sum()
        };
        let cycle = BigintCycleValues {
            pushed: pushed
                .into_iter()
                .map(|(cycle, coefficient)| coefficient * eq_index(&point, cycle).unwrap())
                .collect(),
            inc: Some(F128::zero()),
            lane: F128::zero(),
            owned_tag: Some(F128::zero()),
            coverage: vec![coverage],
        };
        let zero = F128::zero();
        let native = RouterCycleValues {
            straddle: None,
            ram_read_value: lift(&self.pre),
            rs1_value: zero,
            rs2_value: zero,
            rd_pre_value: zero,
            imm: zero,
            fall_through_pc: zero,
            pc_plus_imm: zero,
            pc: zero,
            next_pc: zero,
            variant_bits: zero,
            variant: zero,
            advice: Some(lift(&self.advice)),
            shift_kind: zero,
            pos_ra_0: zero,
            pos_ra_1: zero,
            access_kind: zero,
            inc: None,
            key_kind: zero,
            branch: zero,
            should_branch: zero,
            exit: None,
            common_inc_link: None,
            ports: Default::default(),
        };
        (rounds, cycle, native)
    }
}

fn prove_quadratic(
    tables: Vec<[Vec<F128>; 2]>,
    input: F128,
    transcript: &mut RecordedTranscript,
) -> (CompressedSumcheckProof<F128>, Vec<F128>) {
    transcript.append(&input);
    let coefficient = transcript.challenge().unwrap();
    let schedule = HostSchedule::standalone(&[&[CYCLE_DEGREE; LOG_T]])
        .unwrap()
        .into_schedule();
    let prelude = BatchPrelude::try_new_scheduled(
        vec![BatchMember {
            input_claim: input,
            coefficient,
            windows: vec![(0, LOG_T)],
        }],
        schedule,
    )
    .unwrap();
    let mut recorder = ClearSumcheckRecorder::new();
    let outcome = prove_batch(
        &prelude,
        &mut [&mut DenseCycleProducts(tables)],
        &mut SequentialRounds,
        &mut recorder,
        transcript,
    )
    .unwrap();
    let recorded = recorder.finish(&[], transcript).unwrap();
    (recorded.proof, outcome.challenges)
}

struct DenseCycleProducts(Vec<[Vec<F128>; 2]>);

impl ProveRounds<F128> for DenseCycleProducts {
    fn num_rounds(&self) -> usize {
        LOG_T
    }

    fn prove_round(
        &mut self,
        bind: Option<F128>,
        _: usize,
        claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        if let Some(challenge) = bind {
            for table in self.0.iter_mut().flatten() {
                *table = table
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|pair| pair[0] + challenge * (pair[0] + pair[1]))
                    .collect();
            }
        }
        let (constant, quadratic) = self
            .0
            .iter()
            .flat_map(|[weights, sources]| {
                weights
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .zip(sources.as_chunks::<2>().0)
            })
            .fold((F128::zero(), F128::zero()), |(c0, c2), (w, s)| {
                (c0 + w[0] * s[0], c2 + (w[0] + w[1]) * (s[0] + s[1]))
            });
        Ok(UnivariatePoly::new(vec![
            constant,
            claim + quadratic,
            quadratic,
        ]))
    }

    fn finish_rounds(&mut self, _: F128) -> Result<(), SumcheckError<F128>> {
        Ok(())
    }
}

fn ram_pre(offsets: &[usize], value: F128) -> BigintNativeEndpoint {
    let word = OmegaTensor::word_window(0, Vec::new(), &[F128::zero(); WORD_BITS]).unwrap();
    let omega = Omega::tensors(vec![word]).unwrap();
    BigintNativeEndpoint {
        ordinal: 0,
        source: SourceId::RamPre,
        weights: offsets
            .iter()
            .map(|&offset| (offset, omega.clone()))
            .collect(),
        value,
    }
}

// keep: (e) Cycle terminals bind the coverage value of the call
#[test]
fn cycle_terminal_binds_nonconstant_call_coverage() {
    let (placement, families) = placement();
    let trace = Trace::one_call();
    assert_ne!(trace.advice[0], trace.advice[BASE]);
    assert_eq!(trace.advice.iter().filter(|tag| !tag.is_zero()).count(), 1);

    let leaf_endpoints = [ram_pre(&[0], F128::one())];
    let mut prover = recorded_fixture(LABEL);
    let (bridge, pending) = register(&placement, &leaf_endpoints, &mut prover);
    let (rounds, cycle, native) = trace.prove_cycles(&bridge, &pending, &mut prover);

    let mut verifier = recorded_fixture(LABEL);
    let (bridge, pending) = register(&placement, &leaf_endpoints, &mut verifier);
    let member = bridge
        .cycle_member(&families, &pending, &cycle, &native)
        .unwrap();
    let schedule = HostSchedule::standalone(&[member.degrees()])
        .unwrap()
        .into_schedule();
    let endpoints = verify_standalone(
        "router.cycles",
        &[&member],
        &schedule,
        &rounds,
        &mut verifier,
    )
    .unwrap();
    assert_eq!(
        verifier.events().last(),
        Some(&TranscriptEvent::Absorb(
            cycle.coverage[0].encode().as_ref().to_vec()
        ))
    );
    let point = &endpoints[0].point;
    assert!(!cycle.coverage[0].is_zero());
    assert_ne!(cycle.coverage[0], F128::one());
    let phases = PhaseTable::for_phases([record_phase(&placement).unwrap()]).unwrap();
    let mut vectors = VectorProver::for_statement(phases.planned_phases());
    let reduction = bridge
        .prepare(
            &placement,
            &cycle,
            &pending.r_bit,
            point,
            (&mut verifier, &mut vectors),
        )
        .unwrap();
    let indicators = placement.classes()[0]
        .pointer()
        .unwrap()
        .pointer()
        .indicators(BASE as u64)
        .unwrap()
        .into_iter()
        .map(|bit| F128::from_raw(u128::from(bit)))
        .collect::<Vec<_>>();
    let indicators = reduction[0]
        .outputs_from_indicators(&[], &indicators)
        .unwrap();
    let proof = BigintBridgeProof {
        exit: F128::zero(),
        port_exit: PortExit::default(),
        cycle: cycle.clone(),
        indicators: vec![indicators],
    };
    let members = proof.record_members(&reduction).unwrap();
    let scalar = &members[0];
    let empty_degrees: &[usize] = &[];
    assert_eq!(scalar.degrees(), empty_degrees);
    assert_eq!(
        scalar.expected_final_claim(&[]).unwrap(),
        scalar.input_claim()
    );

    let mut malformed = cycle.clone();
    malformed.coverage[0] += F128::one();
    let mut vectors = VectorProver::for_statement(phases.planned_phases());
    let changed = bridge
        .prepare(
            &placement,
            &malformed,
            &pending.r_bit,
            point,
            (&mut verifier, &mut vectors),
        )
        .unwrap();
    let changed_member = proof.record_members(&changed).unwrap();
    assert_ne!(
        changed_member[0].expected_final_claim(&[]).unwrap(),
        changed_member[0].input_claim()
    );

    let mut early = recorded_fixture(LABEL);
    early.append(&cycle.coverage[0]);
    let (bridge, pending) = register(&placement, &leaf_endpoints, &mut early);
    let member = bridge
        .cycle_member(&families, &pending, &cycle, &native)
        .unwrap();
    assert!(
        verify_standalone("router.cycles", &[&member], &schedule, &rounds, &mut early).is_err()
    );
}

// keep: (e) Cycle verification rejects altered parent endpoints
#[test]
fn cycle_rejects_parent_values_with_one_or_two_endpoints_per_triple() {
    let (placement, families) = placement();
    let trace = Trace::one_call();
    for shared in [false, true] {
        let mut endpoints = vec![ram_pre(&[0, 1], F128::zero())];
        if shared {
            endpoints.push(ram_pre(&[0], F128::one()));
        }
        for tampered in [false, true] {
            if tampered {
                // Changing both values by the same amount preserves their unweighted sum.
                for endpoint in &mut endpoints {
                    endpoint.value += F128::one();
                }
            }
            let mut prover = recorded_fixture(LABEL);
            let (bridge, pending) = register(&placement, &endpoints, &mut prover);
            let (rounds, cycle, native) = trace.prove_cycles(&bridge, &pending, &mut prover);

            let mut verifier = recorded_fixture(LABEL);
            let (bridge, pending) = register(&placement, &endpoints, &mut verifier);
            let member = bridge
                .cycle_member(&families, &pending, &cycle, &native)
                .unwrap();
            let schedule = HostSchedule::standalone(&[member.degrees()])
                .unwrap()
                .into_schedule();
            let result = verify_standalone(
                "router.cycles",
                &[&member],
                &schedule,
                &rounds,
                &mut verifier,
            );
            if tampered {
                assert!(matches!(
                    result,
                    Err(VerifierError::StageClaimSumcheckFailed { stage, reason })
                        if stage == "router.cycles"
                            && reason == "the reduced claim disagrees with the native and hosted outputs"
                ));
            } else {
                assert!(result.is_ok());
            }
        }
    }
}

// keep: (e) Eight planned MulMod pre words accept 72 terms under one gamma and reject excess lists.
#[test]
fn ram_registration_checks_the_declared_offsets_before_merging() {
    let (placement, _) = with_capacity(12, 511);
    let phases = PhaseTable::for_phases([registration_phase(&placement)]).unwrap();
    let run = |endpoints: &[BigintNativeEndpoint]| {
        let mut transcript = recorded_fixture(LABEL);
        let mut vectors = VectorProver::for_statement(phases.planned_phases());
        let bridge =
            RegisteredBigint::register(&placement, endpoints, (&mut transcript, &mut vectors));
        (bridge, transcript)
    };
    let mut pre = ram_pre(&[0, 1, 2, 3, 4, 5, 6, 7], F128::one());
    let (_, reference) = run(std::slice::from_ref(&pre));
    let terms = ranges(511)
        .map(|(first, log)| {
            OmegaTensor::packed_word_window(first as usize, vec![F128::zero(); log as usize])
                .unwrap()
        })
        .collect();
    let list = Omega::tensors(terms).unwrap();
    for (_, omega) in &mut pre.weights {
        *omega = list.clone();
    }
    let (bridge, transcript) = run(std::slice::from_ref(&pre));
    let bridge = bridge.unwrap();
    assert_eq!(reference.events(), transcript.events());
    let gather = &bridge.gathers()[0];
    assert_eq!(gather.port_weights().count(), 8);
    for (_, _, weight) in gather.port_weights() {
        assert_eq!(weight.term_count(), 9);
        assert!(weight
            .table_tensors()
            .iter()
            .all(|term| term.coefficient == gather.value));
    }
    assert!(run(&[pre.clone(), ram_pre(&[0], F128::one())]).0.is_err());
    let tail = &mut pre.weights[7].1;
    for _ in 0..7 {
        tail.add_scaled(F128::one(), &list);
    }
    assert!(run(&[pre]).0.is_err());
}
