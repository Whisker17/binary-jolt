//! FQ records and EX logical bits.

mod packed;
pub(crate) mod source;
pub(crate) mod splits;

#[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
use super::{front::IntegerRun, piop::BigintRows};
#[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
use crate::error::BinaryJoltProverError;
use binary_jolt_verifier::bitz::piop::{BigintCounts, IntegerLayout, LayoutError, RecordCounts};
#[cfg(feature = "test-utils")]
use binary_jolt_verifier::bitz::{bridge::weights::Omega, leaves::PieceClass};
#[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
use binary_jolt_verifier::{
    bitz::{auxiliary::AuxSource, piop::BIGINT_CLASSES, plan::BitzPlan},
    transcript::BinaryJoltTranscript,
};
#[cfg(feature = "test-utils")]
use jolt_field::F128;
pub(crate) use packed::{PackedLogical, PackedRows, ViewFragment};
use thiserror::Error;

use super::piop::Witness;
use crate::integer::{IntegerRecords, IntegerWitnessError};
use crate::plane::{CycleReader, DigitWord};
use source::{NativeRecords, RecordSource};

pub use super::placement::input::{grouped, GroupedBlock};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum WitnessError {
    #[error(transparent)]
    Records(#[from] IntegerWitnessError),
    #[error(transparent)]
    Layout(#[from] LayoutError),
    #[error("the integer layout does not match the grouped record counts")]
    Shape,
    #[error("the packed arithmetic input is missing or has already been consumed")]
    MissingInput,
}

// Public callers can supply schedules directly. Rebuild from reserved capacities
// so rebinding checks both the live prefix and every P1 coordinate.
fn check_record_layout(
    layout: &IntegerLayout,
    counts: &RecordCounts,
) -> Result<IntegerLayout, WitnessError> {
    let mut capacities = RecordCounts::default();
    for (index, block) in layout.blocks().iter().enumerate() {
        let opcode = block.opcode().ok_or(WitnessError::Shape)?;
        capacities[opcode as usize] = layout.capacity(index);
    }
    let mut expected = if let Some(width) = layout.shared_width() {
        let rows = u8::try_from(layout.log_slots()).map_err(|_| WitnessError::Shape)?;
        let width = u8::try_from(width).map_err(|_| WitnessError::Shape)?;
        IntegerLayout::from_shared(&capacities, rows, width)?
    } else {
        IntegerLayout::new(&capacities)?
    };
    if &capacities != counts {
        expected
            .bind_bigint_counts(counts, &BigintCounts::default())
            .map_err(|_| WitnessError::Shape)?;
    }
    if &expected != layout {
        return Err(WitnessError::Shape);
    }
    Ok(expected)
}

pub(super) fn check_prepared_counts(
    layout: &IntegerLayout,
    counts: &RecordCounts,
) -> Result<(), WitnessError> {
    if layout.is_bigint() || !layout.matches_m_counts(counts) {
        return Err(WitnessError::Shape);
    }
    Ok(())
}

/// Packed arithmetic input, owned until the arithmetic front completes.
#[derive(Clone, Debug)]
pub struct BuiltWitness {
    pub(crate) logical: PackedLogical,
    pub(crate) records: BuiltRecords,
}

#[derive(Clone, Debug)]
pub(crate) enum BuiltRecords {
    Native,
    #[cfg(feature = "test-utils")]
    Supplied(Box<Witness>),
}

impl BuiltWitness {
    #[cfg(feature = "test-utils")]
    pub fn supplied(layout: &IntegerLayout, witness: Witness) -> Result<Self, WitnessError> {
        let logical = PackedLogical::new(layout, &witness)?;
        Ok(Self {
            logical,
            records: BuiltRecords::Supplied(Box::new(witness)),
        })
    }
}

pub(crate) struct PackedArithmeticView<'a> {
    pub logical: &'a PackedLogical,
    pub records: &'a dyn RecordSource,
}

impl<'a> PackedArithmeticView<'a> {
    pub fn new(
        logical: &'a PackedLogical,
        records: &'a dyn RecordSource,
    ) -> Result<Self, WitnessError> {
        check_prepared_counts(logical.layout(), &records.counts())?;
        Ok(Self { logical, records })
    }
}

#[tracing::instrument(skip_all, name = "bitz.record_gather", fields(records = records.len()))]
pub fn build<D: DigitWord>(
    records: &IntegerRecords,
    reader: &CycleReader<'_, D>,
    layout: &IntegerLayout,
) -> Result<BuiltWitness, WitnessError> {
    let source = NativeRecords { records, reader };
    Ok(BuiltWitness {
        logical: PackedLogical::new(layout, &source)?,
        records: BuiltRecords::Native,
    })
}

#[tracing::instrument(skip_all, name = "bitz.record_gather", fields(records = records.len()))]
pub(super) fn build_prepared<D: DigitWord>(
    records: &IntegerRecords,
    reader: &CycleReader<'_, D>,
    layout: &IntegerLayout,
) -> Result<PackedLogical, WitnessError> {
    let source = NativeRecords { records, reader };
    check_prepared_counts(layout, &source.counts())?;
    PackedLogical::from_checked(layout.clone(), &source)
}

/// Packs supplied records verbatim, including assignments that violate arithmetic.
#[tracing::instrument(skip_all, name = "bitz.pack_bits", fields(variables = layout.log_bits()))]
pub fn packed_bits(layout: &IntegerLayout, witness: &Witness) -> Result<Vec<u64>, WitnessError> {
    let mut words = PackedLogical::new(layout, witness)?.into_words();
    let full = 1usize
        .checked_shl(layout.log_bits() as u32)
        .ok_or(WitnessError::Shape)?
        .div_ceil(64);
    words.resize(full, 0);
    Ok(words)
}

/// Prove the complete arithmetic front on supplied rows, through the split binding.
#[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
pub fn prove_bigint_fixture(
    layout: &IntegerLayout,
    plan: &BitzPlan,
    rows: &[BigintRows; BIGINT_CLASSES],
    witness: &Witness,
    transcript: &mut BinaryJoltTranscript,
) -> Result<IntegerRun, BinaryJoltProverError> {
    use super::front::error;
    use crate::prover::backend::CpuBackend;

    let logical = PackedLogical::new_bigint(layout, witness, rows).map_err(error)?;
    let source =
        AuxSource::new(&plan.schedule.levels, plan.schedule.aux.as_ref()).map_err(error)?;
    IntegerRun::prove_bigint_logical(
        &logical,
        (plan, source.as_ref()),
        rows,
        witness,
        &CpuBackend,
        (transcript, None),
        None,
    )
}

/// Prepared supplied-record input for the maintained direct split benchmarks.
/// Packing happens at construction; native trace decoding is excluded.
#[cfg(feature = "test-utils")]
pub struct SplitKernels<'a> {
    witness: &'a Witness,
    logical: PackedLogical,
}

#[cfg(feature = "test-utils")]
impl<'a> SplitKernels<'a> {
    pub fn new(witness: &'a Witness) -> Result<Self, WitnessError> {
        let layout = IntegerLayout::new(&witness.counts())?;
        Ok(Self {
            witness,
            logical: PackedLogical::from_checked(layout, witness)?,
        })
    }

    /// Runs production split evaluation, returning one value per ordered weight job.
    pub fn evaluate(
        &self,
        class: PieceClass,
        weights: &[&Omega],
    ) -> Result<Vec<F128>, WitnessError> {
        splits::evaluate(class, weights, self.witness, &self.logical)
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "fixed valid test fixtures"
)]
mod tests {
    use super::{packed_bits, WitnessError};
    use crate::bitz::piop::Witness;
    use binary_jolt_arith::integer::MOpcode;
    use binary_jolt_verifier::bitz::piop::{BigintCounts, IntegerLayout};

    // keep: (b) a reserved singleton stays packed when its class shrinks or empties.
    #[test]
    fn reserved_m_spans_match_explicit_dummies() {
        let opcode = MOpcode::DIVU;
        let mut witness = Witness::default();
        witness.records[opcode as usize] = vec![opcode.encode(7, 3); 3];
        let mut layout = IntegerLayout::new(&witness.counts()).unwrap();
        for live in [2, 0] {
            witness.records[opcode as usize].truncate(live);
            layout
                .bind_bigint_counts(&witness.counts(), &BigintCounts::default())
                .unwrap();
            let packed = packed_bits(&layout, &witness).unwrap();
            witness.records[opcode as usize].resize(3, opcode.dummy());
            layout
                .bind_bigint_counts(&witness.counts(), &BigintCounts::default())
                .unwrap();
            assert_eq!(packed, packed_bits(&layout, &witness).unwrap());
        }
    }

    #[test]
    fn packed_bits_rejects_mismatched_live_counts() {
        let record = MOpcode::MUL.encode(7, 3);
        let mut witness = Witness::default();
        witness.records[MOpcode::MUL as usize] = vec![record; 3];
        let layout = IntegerLayout::new(&witness.counts()).unwrap();
        for count in [1, 2, 4, 5] {
            witness.records[MOpcode::MUL as usize] = vec![record; count];
            assert_eq!(packed_bits(&layout, &witness), Err(WitnessError::Shape));
        }
    }
}
