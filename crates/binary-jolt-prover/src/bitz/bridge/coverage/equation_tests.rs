#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "small admitted fixtures isolate the membership and coverage equations"
)]

use super::super::members::BridgeMember;
use super::super::sources::record_weights;
use super::advice_values;
use crate::integer::IntegerRecords;
use crate::stages::hosted::{prove_standalone, HostedProver};
use binary_jolt_arith::integer::placement::RecordPlacement;
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::{Addon, Configuration, Layout, Mode};
use binary_jolt_verifier::bitz::bridge::claims::SourceId;
use binary_jolt_verifier::bitz::bridge::coverage::{
    check_coverage, membership_phase, pointer_phase, RegisteredCoverage,
};
use binary_jolt_verifier::points::equality_table;
use binary_jolt_verifier::stages::hosted::{verify_standalone, HostSchedule, HostedMember};
use binary_jolt_verifier::transcript::recorded_fixture;
use binary_jolt_verifier::{
    error::BinaryJoltVerifierError,
    grinding::{PhaseTable, VectorProver},
};
use jolt_field::{Zero, F128};
use jolt_verifier::VerifierError;

const LOG_T: usize = 6;
const WORD_BITS: usize = 6;

/// The native execution always has three MULs or three signed DIVs at these
/// cycles, independently of every declared record list used below. Each is
/// an advice row whose immediate holds its mode's code.
struct NativeTrace {
    advice: Vec<u64>,
    imm: Vec<u64>,
}

impl NativeTrace {
    fn new(opcode: MOpcode) -> Self {
        let executed = |cycle: usize| [1, 3, 5].contains(&cycle);
        let code = u64::from(Mode::Mul(opcode).code());
        Self {
            advice: (0..1 << LOG_T)
                .map(|cycle| u64::from(executed(cycle)))
                .collect(),
            imm: (0..1 << LOG_T)
                .map(|cycle| if executed(cycle) { code } else { 0 })
                .collect(),
        }
    }

    /// Class gathers read only `Advice` and `Imm`.
    fn column(&self, source: SourceId) -> Option<&[u64]> {
        match source {
            SourceId::Advice => Some(&self.advice),
            SourceId::Imm => Some(&self.imm),
            _ => None,
        }
    }

    fn advice(&self, point: &[F128]) -> F128 {
        let eq = equality_table(point).unwrap();
        self.advice
            .iter()
            .zip(&eq)
            .filter(|(value, _)| **value == 1)
            .map(|(_, &weight)| weight)
            .sum()
    }
}

fn placement(records: &IntegerRecords) -> RecordPlacement {
    let layout =
        Layout::new_with_configuration(4, 5, 0, Configuration::RV64I.with(Addon::M)).unwrap();
    RecordPlacement::new(
        &layout,
        LOG_T as u32,
        &records.counts().map(|count| count as u64),
        &[],
    )
    .unwrap()
}

/// An independent terminal oracle: evaluate the fixed native source and
/// pushed-weight tables, rather than deriving native attributes from records.
struct CycleEquation {
    pairs: Vec<[Vec<F128>; 2]>,
    alphas: Vec<F128>,
    input: F128,
    outputs: Vec<F128>,
    degrees: Vec<usize>,
}

impl HostedMember for CycleEquation {
    fn degrees(&self) -> &[usize] {
        &self.degrees
    }

    fn input_claim(&self) -> F128 {
        self.input
    }

    fn output_claims(&self) -> &[F128] {
        &self.outputs
    }

    fn expected_final_claim(&self, point: &[F128]) -> Result<F128, VerifierError> {
        let eq = equality_table(point).unwrap();
        let evaluate = |table: &[F128]| table.iter().zip(&eq).map(|(&v, &w)| v * w).sum::<F128>();
        Ok(self
            .pairs
            .iter()
            .zip(&self.alphas)
            .map(|([weight, native], &alpha)| alpha * evaluate(weight) * evaluate(native))
            .sum())
    }
}

/// The class check over every word bit and cycle: the weight table holds
/// `ω(i, b)` at record `i`'s cycle and the native table holds bit `b` of the
/// source there, so the sum over both is the gather's registered target.
fn membership(
    native: &NativeTrace,
    declared: &[(u64, MOpcode, u64)],
) -> Result<(), BinaryJoltVerifierError> {
    let records = IntegerRecords::new(declared).unwrap();
    let placement = placement(&records);
    let mut transcript = recorded_fixture(b"g2-fresh-membership");
    let plan = PhaseTable::for_phases(membership_phase(&placement)).unwrap();
    let mut membership = VectorProver::for_statement(plan.planned_phases());
    let registered =
        RegisteredCoverage::register(&placement, &[], (&mut transcript, &mut membership)).unwrap();
    let mut pairs = Vec::new();
    let mut targets = Vec::new();
    let pointers = super::super::committed::unified_pointers(&records, &placement).unwrap();
    if let Some(pointers) = &pointers {
        for gather in registered.gathers() {
            let column = native.column(gather.source).unwrap();
            let mut weights = Vec::with_capacity(1 << (LOG_T + WORD_BITS));
            let mut values = Vec::with_capacity(1 << (LOG_T + WORD_BITS));
            for bit in 0..1 << WORD_BITS {
                let point = (0..WORD_BITS)
                    .map(|coordinate| F128::from_raw(u128::from(bit >> coordinate & 1 == 1)))
                    .collect::<Vec<_>>();
                let record = record_weights(
                    &gather.omega,
                    placement.log_records().unwrap() as usize,
                    &point,
                )
                .unwrap();
                weights.extend(pointers.push(&record));
                values.extend(
                    column
                        .iter()
                        .map(|&word| F128::from_raw(u128::from(word >> bit & 1))),
                );
            }
            pairs.push([weights, values]);
            targets.push(gather.value);
        }
    }
    let alphas = (0..pairs.len())
        .map(|index| F128::from_raw(13 + index as u128))
        .collect::<Vec<_>>();
    let input = targets.iter().zip(&alphas).map(|(&v, &a)| v * a).sum();
    let rounds = LOG_T + WORD_BITS;
    let member = BridgeMember::cycles(pairs.clone(), &alphas, input, rounds).unwrap();
    let schedule = HostSchedule::standalone(&[member.degrees()])
        .unwrap()
        .into_schedule();
    let mut prover = transcript.fork();
    let (recorded, outcomes) =
        prove_standalone(vec![Box::new(member)], schedule.clone(), &mut prover).unwrap();
    let check = CycleEquation {
        pairs,
        alphas,
        input,
        outputs: outcomes[0].output_claims.clone(),
        degrees: vec![2; rounds],
    };
    verify_standalone(
        "router.cycles",
        &[&check],
        &schedule,
        &recorded.proof,
        &mut transcript,
    )
    .map(|_| ())
    .map_err(BinaryJoltVerifierError::from)
}

fn coverage(declared: &[(u64, MOpcode, u64)]) -> Result<(), BinaryJoltVerifierError> {
    let native = NativeTrace::new(MOpcode::MUL);
    let records = IntegerRecords::new(declared).unwrap();
    let placement = placement(&records);
    let mut transcript = recorded_fixture(b"g2-fresh-coverage");
    let plan = PhaseTable::for_phases(membership_phase(&placement)).unwrap();
    let mut membership = VectorProver::for_statement(plan.planned_phases());
    let registered =
        RegisteredCoverage::register(&placement, &[], (&mut transcript, &mut membership)).unwrap();
    let r_bit = vec![F128::zero(); 6];
    let r_3 = (31..31 + LOG_T as u128)
        .map(F128::from_raw)
        .collect::<Vec<_>>();
    let eq = equality_table(&r_3).unwrap();
    let cycles = super::super::committed::unified_pointers(&records, &placement).unwrap();
    let contributions = cycles
        .iter()
        .map(|pointers| {
            pointers
                .cycle_indices()
                .iter()
                .map(|&cycle| eq[cycle])
                .sum()
        })
        .collect::<Vec<F128>>();
    let pushed = registered
        .gathers()
        .iter()
        .map(|gather| {
            let weights = record_weights(
                &gather.omega,
                placement.log_records().unwrap() as usize,
                &r_bit,
            )
            .unwrap();
            cycles
                .as_ref()
                .unwrap()
                .cycle_indices()
                .iter()
                .zip(weights)
                .map(|(&cycle, weight)| eq[cycle] * weight)
                .sum()
        })
        .collect::<Vec<F128>>();
    let bound = check_coverage(
        &placement,
        &contributions,
        (&advice_values(native.advice(&r_3)), None),
        &mut transcript,
    )?;
    registered
        .prepare(
            &pushed,
            bound,
            &r_bit,
            &r_3,
            (
                &mut transcript,
                &mut VectorProver::for_statement(
                    PhaseTable::for_phases(pointer_phase(&placement, registered.gathers().len()))
                        .unwrap()
                        .planned_phases(),
                ),
            ),
        )
        .map(|_| ())
}

// keep: (e) packed membership binds the advice code and each bit of the immediate.
#[test]
fn fresh_wrong_class_record_rejects_in_membership() {
    let mut native = NativeTrace::new(MOpcode::DIV);
    let declared = [
        (1, MOpcode::DIV, 7),
        (3, MOpcode::DIV, 9),
        (5, MOpcode::DIV, 11),
    ];
    let mut changed_class = declared;
    changed_class[2].1 = MOpcode::DIVU;
    assert!(membership(&native, &declared).is_ok());
    let rejects = |result| {
        assert!(
            matches!(result, Err(BinaryJoltVerifierError::Verifier(VerifierError::StageClaimSumcheckFailed { stage, reason }))
            if stage == "router.cycles" && reason == "the reduced claim disagrees with the native and hosted outputs")
        );
    };
    rejects(membership(&native, &changed_class));
    native.imm[5] ^= 1;
    rejects(membership(&native, &declared));
}

#[test]
fn fresh_missing_record_rejects_in_advice_coverage() {
    assert!(coverage(&[
        (1, MOpcode::MUL, 7),
        (3, MOpcode::MUL, 9),
        (5, MOpcode::MUL, 11)
    ])
    .is_ok());
    let result = coverage(&[(1, MOpcode::MUL, 7), (3, MOpcode::MUL, 9)]);
    assert!(
        matches!(result, Err(BinaryJoltVerifierError::Verifier(VerifierError::StageClaimSumcheckFailed { stage, reason }))
        if stage == "router.cycles" && reason == "advice coverage disagrees with Advice(r_3)")
    );
}

#[test]
fn fresh_extra_record_rejects_in_advice_coverage() {
    let result = coverage(&[
        (1, MOpcode::MUL, 7),
        (3, MOpcode::MUL, 9),
        (5, MOpcode::MUL, 11),
        (7, MOpcode::MUL, 13),
    ]);
    assert!(
        matches!(result, Err(BinaryJoltVerifierError::Verifier(VerifierError::StageClaimSumcheckFailed { stage, reason }))
        if stage == "router.cycles" && reason == "advice coverage disagrees with Advice(r_3)")
    );
}
