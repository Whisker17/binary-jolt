//! Standalone tests of the one-lane zero-check `SpartanOuter` (batch
//! `spartan.outer`): honest lanes accept, every mutated lane component
//! rejects, and the packed kernel sends the reference kernel's proof.
#![expect(
    clippy::unwrap_used,
    reason = "invalid test fixtures fail the enclosing test"
)]
#![expect(
    non_snake_case,
    reason = "protocol dimensions follow mathematical notation"
)]

#[expect(
    dead_code,
    reason = "shared machine helpers serve the complete protocol corpus"
)]
#[path = "../support/mod.rs"]
mod support;
use binary_jolt_verifier::grinding::PhaseTable;
use binary_jolt_verifier::hash_suite::HashSuite;
use support::{narrow, NativeTranscriptExt, Program, PROGRAMS};

use binary_jolt_arith::rows::LANE_ROWS;
use binary_jolt_arith::{LaneBlock, LaneWitness};
use binary_jolt_prover::commitment::{transparent::TransparentBits, BitsCommitmentProver};
use binary_jolt_prover::optimized::lane::SpartanOuterLanePrepare;
use binary_jolt_prover::plane::{BinaryJoltPlane, BinaryJoltWitness};
use binary_jolt_prover::recorder::ClaimRecorder;
use binary_jolt_prover::stages::spartan::lane::{self as lane_prover, SpartanLaneBatchKernels};
use binary_jolt_prover::state::BinaryProofState;
use binary_jolt_verifier::claims::spartan_outer::SpartanOuterInputClaims;
use binary_jolt_verifier::commitment::{BitsCommitmentScheme, BitsGeometry};
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::grinding::VectorProver;
use binary_jolt_verifier::ids::{OpeningId, RelationId, VirtualPolynomial};
use binary_jolt_verifier::points::{equality_table, to_high_to_low};
use binary_jolt_verifier::proof::BatchProof;
use binary_jolt_verifier::stages::spartan::lane::spartan_outer::EQ_TAU;
use binary_jolt_verifier::stages::spartan::lane::verify::LaneValues;
use binary_jolt_verifier::stages::spartan::lane::{
    self as spartan_lane, SpartanLaneBatchInputClaims, SpartanOuterOutputClaims,
};
use binary_jolt_verifier::statement::CheckedInputs;
use binary_jolt_verifier::transcript::{preamble, BinaryJoltTranscript};
use binary_jolt_verifier::whir::params::TraceOpening;
use jolt_field::{Zero, F128};
use jolt_kernels::reference::naive::NaiveSumcheckProver;
use jolt_kernels::{KernelContext, ProverInputs};
use jolt_poly::{BindingOrder, Polynomial};
use jolt_sumcheck::{prove_batch, BatchPrelude, ProveRounds, SequentialRounds, SumcheckRecorder};
use std::collections::BTreeMap;

fn evaluate(table: &[F128], point: &[F128]) -> F128 {
    Polynomial::new(table.to_vec()).evaluate(&to_high_to_low(point))
}

/// Runs `body` on a committed fixture: the checked inputs, the witness, the
/// prover transcript after the commitment, and a verifier transcript at the
/// same position.
fn with_program<R>(
    program: Program,
    log_T: u8,
    body: impl FnOnce(
        &CheckedInputs<'_, TransparentBits>,
        &BinaryJoltWitness,
        BinaryJoltTranscript,
        &dyn Fn() -> BinaryJoltTranscript,
    ) -> R,
) -> R {
    let (statement, preprocessing, witness) = support::program_fixture(program, log_T);
    let checked = CheckedInputs::of_statement(
        &preprocessing,
        &statement,
        witness.trace_exponent().unwrap(),
        witness.layout().log_K_ram() as u8,
        witness.final_pc(),
    )
    .unwrap();
    let geometry = BitsGeometry {
        log_rows: usize::from(log_T),
    };
    let mut transcript: BinaryJoltTranscript = preamble(&checked, 1).unwrap();
    let (commitment, _) = TransparentBits::commit(
        &(),
        HashSuite::Sha3_256,
        &Default::default(),
        geometry,
        TraceOpening::Public,
        witness.bits(),
        &mut transcript,
    )
    .unwrap();
    let start = || {
        let mut transcript: BinaryJoltTranscript = preamble(&checked, 1).unwrap();
        let _state = TransparentBits::verify_commit(
            &(),
            HashSuite::Sha3_256,
            geometry,
            TraceOpening::Public,
            &commitment,
            &mut transcript,
        )
        .unwrap();
        transcript
    };
    body(&checked, &witness, transcript, &start)
}

/// The honest lane witness of every cycle.
fn honest_lanes(witness: &BinaryJoltWitness) -> Vec<LaneWitness> {
    let state = BinaryProofState::for_witness(narrow(witness)).unwrap();
    let reader = state.cycle_reader(narrow(witness).plane_view()).unwrap();
    (0..witness.bits().len())
        .map(|cycle| reader.lane(cycle).unwrap())
        .collect()
}

/// `A`, `B′`, `C″` with row `i` of cycle `j` at `64 j + i`.
fn lane_tables(lanes: &[LaneWitness]) -> [Vec<F128>; 3] {
    let mut tables: [Vec<F128>; 3] = Default::default();
    for lane in lanes {
        let values = lane.lane_values();
        for i in 0..LANE_ROWS {
            for (table, value) in tables.iter_mut().zip(values.row(i).unwrap()) {
                table.push(value);
            }
        }
    }
    tables
}

/// The production driver with the given lane kernel.
fn prove_with(
    kernels: SpartanLaneBatchKernels<F128>,
    checked: &CheckedInputs<'_, TransparentBits>,
    witness: &BinaryJoltWitness,
    transcript: &mut BinaryJoltTranscript,
) -> (BatchProof<LaneValues>, spartan_lane::Output) {
    let mut context = KernelContext::<_, _, BinaryJoltPlane, _>::with_plane(
        &kernels,
        Box::new(narrow(witness).plane_view()),
        BinaryProofState::for_witness(narrow(witness)).unwrap(),
    );
    lane_prover::prove(
        checked,
        &mut context,
        transcript,
        &mut VectorProver::for_statement(checked.phase_plan().unwrap()),
    )
    .unwrap()
}

fn verify_lane(
    checked: &CheckedInputs<'_, TransparentBits>,
    proof: &BatchProof<LaneValues>,
    transcript: &mut BinaryJoltTranscript,
) -> Result<spartan_lane::Output, BinaryJoltVerifierError> {
    spartan_lane::verify::verify(
        checked,
        proof,
        transcript,
        &mut VectorProver::for_statement(checked.phase_plan().unwrap()),
    )
}

/// A faithful prover for arbitrary lane tables: it runs the batch's rounds
/// on the true sum `Σ eq(tau, x)·(A·B′ + C″)(x)` and sends the tables'
/// evaluations, so a nonzero sum reaches the verifier as an honest
/// transcript of a false zero-check. Returns the proof and the true sum.
fn prove_tables(
    log_T: usize,
    tables: &[Vec<F128>; 3],
    transcript: &mut BinaryJoltTranscript,
) -> (BatchProof<LaneValues>, F128) {
    let batch = spartan_lane::verify::from_log_T(
        log_T,
        transcript,
        &mut VectorProver::for_statement(PhaseTable::for_outer(log_T).unwrap().planned_phases()),
    )
    .unwrap();
    let inputs = SpartanLaneBatchInputClaims {
        spartan_outer: SpartanOuterInputClaims::default(),
    };
    let input_points = batch.empty_input_points();
    let challenges = batch.draw_challenges(transcript).unwrap();
    let mut recorder = ClaimRecorder::derived_inputs();
    let (prelude, _) = batch
        .begin_batch(&inputs, &challenges, &mut recorder, transcript)
        .unwrap();
    let eq = equality_table(batch.spartan_outer.tau()).unwrap();
    let openings = [
        VirtualPolynomial::Az,
        VirtualPolynomial::Bz,
        VirtualPolynomial::Cz,
    ]
    .into_iter()
    .zip(tables)
    .map(|(p, table)| {
        (
            OpeningId::virtual_polynomial(p, RelationId::SpartanOuter),
            Polynomial::new(table.clone()),
        )
    })
    .collect();
    let derived = BTreeMap::from([(EQ_TAU, Polynomial::new(eq.clone()))]);
    let member = ProverInputs {
        relation: &batch.spartan_outer,
        claims: &inputs.spartan_outer,
        points: &input_points.spartan_outer,
        challenges: &challenges.spartan_outer,
    };
    let mut kernel =
        NaiveSumcheckProver::new(&member, openings, derived, BindingOrder::LowToHigh).unwrap();
    let sum: F128 = (0..eq.len())
        .map(|x| eq[x] * (tables[0][x] * tables[1][x] + tables[2][x]))
        .sum();
    let schedule = prelude.degree_schedule().clone();
    let mut members = prelude.members;
    members[0].input_claim = sum;
    let prelude = BatchPrelude::try_new_scheduled(members, schedule).unwrap();
    let mut kernels: Vec<&mut dyn ProveRounds<F128>> = vec![&mut kernel];
    let proved = prove_batch(
        &prelude,
        &mut kernels,
        &mut SequentialRounds,
        &mut recorder,
        transcript,
    )
    .unwrap();
    let [az, bz, cz] = tables.each_ref().map(|t| evaluate(t, &proved.challenges));
    let recorded = recorder.finish(&[az, bz, cz], transcript).unwrap();
    let proof = BatchProof {
        rounds: recorded.proof,
        values: SpartanOuterOutputClaims { az, bz, cz },
    };
    (proof, sum)
}

// keep: (c) both kernels send the table evaluations at the drawn point, and any other value rejects
#[test]
fn honest_lanes_accept_with_table_evaluations() {
    let cases = PROGRAMS
        .into_iter()
        .map(|program| (program, 6))
        .chain([(Program::CountingLoop, 8)]);
    for (program, log_T) in cases {
        with_program(program, log_T, |checked, witness, mut transcript, start| {
            let lanes = honest_lanes(witness);
            assert_eq!(lanes.len(), 1 << checked.log_T());
            for lane in &lanes {
                assert_eq!(lane.lane_values().check(), Ok(()), "{}", program.name());
                assert_eq!(lane.lane_source_violations(), 0, "{}", program.name());
            }
            let reference = SpartanLaneBatchKernels::default();
            let (proof, proved) = prove_with(reference, checked, witness, &mut transcript);
            let packed = SpartanLaneBatchKernels {
                spartan_outer: Box::<SpartanOuterLanePrepare>::default(),
            };
            let mut packed_transcript = start();
            let (packed, output) = prove_with(packed, checked, witness, &mut packed_transcript);
            assert_eq!(
                format!("{packed:?}"),
                format!("{proof:?}"),
                "{}",
                program.name()
            );
            assert_eq!(
                output.points.spartan_outer.az,
                proved.points.spartan_outer.az
            );
            assert_eq!(packed_transcript.state(), transcript.state());
            let tables = lane_tables(&lanes);
            for proof in [&proof, &packed] {
                let mut verifier = start();
                let verified = verify_lane(checked, proof, &mut verifier).unwrap();
                assert_eq!(verifier.state(), transcript.state(), "{}", program.name());
                let point = &verified.points.spartan_outer.az;
                assert_eq!(point, &proved.points.spartan_outer.az);
                assert_eq!(point, &verified.points.spartan_outer.bz);
                assert_eq!(point, &verified.points.spartan_outer.cz);
                assert_eq!(point.len(), 6 + checked.log_T());
                assert_eq!(verified.rho_1().unwrap(), &point[..6]);
                assert_eq!(verified.r_1().unwrap(), &point[6..]);
                let values = &proof.values;
                assert_eq!(
                    [values.az, values.bz, values.cz],
                    tables.each_ref().map(|table| evaluate(table, point)),
                    "{}",
                    program.name()
                );
            }
            for value in 0..3 {
                let mut tampered = proof.clone();
                let values = &mut tampered.values;
                *[&mut values.az, &mut values.bz, &mut values.cz][value] += F128::from_raw(1);
                assert!(verify_lane(checked, &tampered, &mut start()).is_err());
            }
        });
    }
}

/// One lane component: a witness block and the bits of it to flip.
struct Component {
    name: &'static str,
    block: LaneBlock,
    bits: &'static [u32],
}

const SAMPLED: &[u32] = &[0, 1, 5, 17, 32, 63];

const COMPONENTS: [Component; 9] = [
    Component {
        name: "LaneA",
        block: LaneBlock::LaneA,
        bits: SAMPLED,
    },
    Component {
        name: "LaneB",
        block: LaneBlock::LaneB,
        bits: SAMPLED,
    },
    Component {
        name: "LaneC",
        block: LaneBlock::LaneC,
        bits: SAMPLED,
    },
    Component {
        name: "Rd",
        block: LaneBlock::RdResidual,
        bits: SAMPLED,
    },
    Component {
        name: "Ram",
        block: LaneBlock::RamResidual,
        bits: SAMPLED,
    },
    Component {
        name: "Npc",
        block: LaneBlock::NextPCResidual,
        bits: SAMPLED,
    },
    Component {
        name: "RightKeyBit",
        block: LaneBlock::Small,
        bits: &[12],
    },
    Component {
        name: "LessThan",
        block: LaneBlock::Small,
        bits: &[0],
    },
    Component {
        name: "Ctrl",
        block: LaneBlock::Small,
        bits: &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    },
];

// keep: (e) a faithful proof over one false lane component is rejected
#[test]
fn each_mutated_lane_component_rejects() {
    with_program(Program::CountingLoop, 6, |checked, witness, _, start| {
        let honest = honest_lanes(witness);
        // The faithful prover sends an accepted proof when no lane is mutated.
        let mut transcript = start();
        let (proof, sum) = prove_tables(checked.log_T(), &lane_tables(&honest), &mut transcript);
        assert_eq!(sum, F128::zero());
        let mut verifier = start();
        let verified = verify_lane(checked, &proof, &mut verifier).unwrap();
        assert_eq!(verified.claims.spartan_outer.az, proof.values.az);
        assert_eq!(verifier.state(), transcript.state());
        for component in &COMPONENTS {
            let mut caught = 0;
            for &bit in component.bits {
                // The first cycle at which this flip violates the relation;
                // `LaneA`, `LaneB` and `RightKeyBit` flips are visible only
                // where the other factor is nonzero.
                let Some((cycle, mutated)) = honest.iter().enumerate().find_map(|(cycle, lane)| {
                    let mut mutated = *lane;
                    mutated.0[component.block.index()] ^= 1 << bit;
                    mutated
                        .lane_values()
                        .check()
                        .is_err()
                        .then_some((cycle, mutated))
                }) else {
                    continue;
                };
                let mut lanes = honest.clone();
                lanes[cycle] = mutated;
                let tables = lane_tables(&lanes);
                let (proof, sum) = prove_tables(checked.log_T(), &tables, &mut start());
                assert_ne!(sum, F128::zero(), "{} bit {bit}", component.name);
                assert!(
                    verify_lane(checked, &proof, &mut start()).is_err(),
                    "{} bit {bit} at cycle {cycle} accepted",
                    component.name
                );
                caught += 1;
            }
            assert!(caught > 0, "no violating flip of {}", component.name);
        }
    });
}
