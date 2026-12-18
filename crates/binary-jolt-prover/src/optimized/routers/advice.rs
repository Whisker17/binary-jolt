//! `Advice(r_3)`: the router row weights summed over the `ADVICE` bytecode rows.

use super::{CycleCore, Extracted, ExtractedTables};
use crate::plane::{BinaryWitnessView, DigitWord};
use binary_jolt_arith::Variant;
use jolt_field::F128;
use jolt_sumcheck::SumcheckError;

pub(super) fn advice_rows(witness: BinaryWitnessView<'_>) -> Vec<usize> {
    witness
        .bytecode
        .rows()
        .iter()
        .enumerate()
        .filter(|(_, row)| row.variant == Some(Variant::ADVICE))
        .map(|(index, _)| index)
        .collect()
}

impl<D: DigitWord> CycleCore<D> {
    pub(super) fn advice(
        &mut self,
        extracted: &Extracted,
        rows: &[usize],
    ) -> Result<F128, SumcheckError<F128>> {
        if rows.is_empty() {
            return Ok(F128::from_raw(0));
        }
        let sum = |weights: &[F128]| {
            rows.iter()
                .filter_map(|&row| weights.get(row))
                .copied()
                .sum()
        };
        match (&extracted.tables, self) {
            (ExtractedTables::Host { row_weights, .. }, _) => Ok(sum(row_weights)),
        }
    }
}
