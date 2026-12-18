use crate::error::{BinaryJoltVerifierError, ProofDecodeError};
use binary_jolt_arith::{Layout, SHEET_COLUMNS};
use jolt_field::{One, F128};
use jolt_transcript::FieldTranscript;
use std::borrow::Cow;

/// The commitment's 256 column values and low-variable-first cycle-then-sheet point.
/// Construct after the nine reduction batches and tau-vector sites have completed.
pub struct SheetFold<'a> {
    pub columns: Cow<'a, [F128]>,
    pub row_point: Vec<F128>,
}

impl<'a> SheetFold<'a> {
    /// Folds the highest sheet variable first.
    /// Rejects a column count inconsistent with the layout before drawing challenges.
    pub fn new<T: FieldTranscript<F128>>(
        layout: &Layout,
        columns: &'a [F128],
        cycle_point: &[F128],
        transcript: &mut T,
    ) -> Result<Self, BinaryJoltVerifierError> {
        if columns.len() != layout.columns() {
            return Err(ProofDecodeError::ProofShape.into());
        }
        let mut columns = Cow::Borrowed(columns);
        let mut sheets = Vec::with_capacity(layout.log_sheets());
        for _ in 0..layout.log_sheets() {
            let pi = transcript.challenge()?;
            sheets.push(pi);
            let values = columns.to_mut();
            let half = values.len() / 2;
            let (low, high) = values.split_at_mut(half);
            for (low, high) in low.iter_mut().zip(high.iter()) {
                *low = (F128::one() + pi) * *low + pi * *high;
            }
            values.truncate(half);
        }
        // Challenges bind highest first; row coordinates name the lowest variable first.
        let row_point = cycle_point
            .iter()
            .copied()
            .chain(sheets.into_iter().rev())
            .collect();
        debug_assert_eq!(columns.len(), SHEET_COLUMNS);
        Ok(Self { columns, row_point })
    }
}
