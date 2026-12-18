use super::{equality_table, quadratic, sumcheck, PointsError};
use crate::error::BinaryJoltProverError;
use binary_jolt_arith::{LOG_SHEET_COLUMNS, SHEET_COLUMNS};
use binary_jolt_transcript::sumcheck::BinaryDegreeSchedule;
use binary_jolt_verifier::stages::reduce::cycles::columns::{
    ColumnMix, ColumnsClaim, COLUMNS_DEGREE, PARTIALS,
};
use binary_jolt_verifier::stages::reduce::cycles::family::FamilyMember;
use jolt_field::{Accumulator, F128Accumulator, One, F128};
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{
    prove_batch, BatchMember, BatchPrelude, DegreeSchedule, MemberDegrees, ProveRounds,
    SequentialRounds, SumcheckError, SumcheckRecorder,
};
use jolt_transcript::{FieldTranscript, ProverTranscript};

struct ColumnRounds {
    psi: Vec<F128>,
    bits: Vec<F128>,
    variables: usize,
}

impl ColumnRounds {
    fn bind(&mut self, challenge: F128) {
        for table in [&mut self.psi, &mut self.bits] {
            *table = table
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| pair[0] + challenge * (pair[0] + pair[1]))
                .collect();
        }
    }
}

impl ProveRounds<F128> for ColumnRounds {
    fn num_rounds(&self) -> usize {
        self.variables
    }

    fn prove_round(
        &mut self,
        bind: Option<F128>,
        _: usize,
        _: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        if let Some(challenge) = bind {
            self.bind(challenge);
        }
        Ok(quadratic(std::iter::once((
            self.psi.as_slice(),
            self.bits.as_slice(),
        ))))
    }

    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        self.bind(bind);
        Ok(())
    }
}

pub(super) fn check_column_inputs(
    member: &FamilyMember,
    point: &[F128],
    columns: &[F128],
) -> Result<(), BinaryJoltProverError> {
    if columns.len() != member.trace_columns() {
        return Err(BinaryJoltProverError::RowCount {
            bits: columns.len(),
            words: columns.len(),
            expected: member.trace_columns(),
        });
    }
    if point.len() != member.log_t() {
        return Err(PointsError::Dimension {
            expected: member.log_t(),
            actual: point.len(),
        }
        .into());
    }
    Ok(())
}

pub(super) fn prove_column_values<
    T: FieldTranscript<F128> + ProverTranscript,
    R: SumcheckRecorder<F128>,
>(
    member: &FamilyMember,
    point: &[F128],
    columns: &[F128],
    values: Vec<F128>,
    coefficient: F128,
    residual: F128,
    (transcript, mut recorder): (&mut T, R),
) -> Result<(R::Proof, ColumnsClaim), BinaryJoltProverError> {
    if values.len() != member.committed_columns() {
        return Err(BinaryJoltProverError::RowCount {
            bits: values.len(),
            words: values.len(),
            expected: member.committed_columns(),
        });
    }
    let bits = values.clone();
    let weights = member.column_weights(point)?;
    let mix = ColumnMix::draw(member, columns, residual, transcript)?;
    let psi: Vec<F128> = weights
        .iter()
        .enumerate()
        .map(|(z, &weight)| {
            mix.coefficient
                * (coefficient * weight + mix.deltas.get(z).copied().unwrap_or_default())
        })
        .collect();
    let variables = LOG_SHEET_COLUMNS + member.log_committed_sheets();
    let degrees = DegreeSchedule::binary_batched::<F128>(
        variables,
        [MemberDegrees {
            degree: COLUMNS_DEGREE,
            windows: vec![(0, vec![COLUMNS_DEGREE; variables])],
        }],
    )
    .map_err(sumcheck)?;
    let batch = BatchPrelude::try_new_scheduled(
        vec![BatchMember {
            input_claim: mix.coefficient * mix.input,
            coefficient: F128::one(),
            windows: vec![(0, variables)],
        }],
        degrees,
    )
    .map_err(sumcheck)?;
    let mut kernel = ColumnRounds {
        psi,
        bits,
        variables,
    };
    let proved = prove_batch(
        &batch,
        &mut [&mut kernel],
        &mut SequentialRounds,
        &mut recorder,
        transcript,
    )
    .map_err(sumcheck)?;
    let q = proved.challenges;
    let (q_column, q_sheet) = q.split_at(LOG_SHEET_COLUMNS);
    let high = q_column.last().copied().unwrap_or_default();
    let sheets = equality_table(q_sheet)?;
    let mut partials = [F128Accumulator::default(); PARTIALS];
    for (sheet, &weight) in values.as_chunks::<SHEET_COLUMNS>().0.iter().zip(&sheets) {
        let (low, upper) = sheet.split_at(PARTIALS);
        for ((partial, &low), &upper) in partials.iter_mut().zip(low).zip(upper) {
            partial.fmadd(weight, low + high * (low + upper));
        }
    }
    let partials = partials.map(Accumulator::reduce);
    let proof = recorder
        .finish(&partials, transcript)
        .map_err(sumcheck)?
        .proof;
    let claim = ColumnsClaim::new(
        q_column.to_vec(),
        point.iter().chain(q_sheet).copied().collect(),
        partials,
    );
    Ok((proof, claim))
}
