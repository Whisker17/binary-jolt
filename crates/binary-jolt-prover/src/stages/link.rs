//! Record-check kernel preparation shared by binary and Keccak families.

pub mod binary;
pub(crate) mod cycle;
#[cfg(not(target_os = "zkvm"))]
pub mod cycle_ports;
pub mod keccak;
#[cfg(not(target_os = "zkvm"))]
pub mod ports;
pub(crate) mod words;

use crate::error::BinaryJoltProverError;
use binary_jolt_arith::family::pointer::PointerError;
use binary_jolt_kernels::link::RecordKernelError;
#[cfg(test)]
use binary_jolt_kernels::link::{ColumnTable, ProductTerm, RecordKernel};
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::points::PointsError;
use binary_jolt_verifier::stages::link::pointer::PointerFactor;
#[cfg(test)]
use binary_jolt_verifier::stages::link::record::RecordCheck;
use binary_jolt_verifier::stages::link::record::{
    ColumnScope, PointerPolynomial, ProductTerm as RecordTerm, RecordCheckError,
};
use jolt_field::F128;
use jolt_verifier::VerifierError;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum RecordPrepareError {
    #[error(transparent)]
    Relation(#[from] RecordCheckError),
    #[error(transparent)]
    Kernel(#[from] RecordKernelError),
    #[error(transparent)]
    Verifier(#[from] VerifierError),
    #[error(transparent)]
    Points(#[from] PointsError),
    #[error(transparent)]
    Pointer(#[from] PointerError),
}

impl From<RecordPrepareError> for BinaryJoltProverError {
    fn from(error: RecordPrepareError) -> Self {
        BinaryJoltVerifierError::from(VerifierError::StageClaimSumcheckFailed {
            stage: "memory.bytecode:RecordCheck".to_owned(),
            reason: error.to_string(),
        })
        .into()
    }
}

/// A kernel for `relation` over full-domain tables in relation column order,
/// with the lowest slot coordinate first, followed by low-first call bits.
#[cfg(test)]
pub fn prepare(
    relation: &RecordCheck,
    values: Vec<Vec<F128>>,
) -> Result<RecordKernel, RecordPrepareError> {
    if values.len() != relation.columns().len() {
        return Err(RecordCheckError::Values {
            expected: relation.columns().len(),
            actual: values.len(),
        }
        .into());
    }
    let columns = (values.into_iter().enumerate())
        .map(|(column, values)| ColumnTable {
            values,
            variables: (0..relation.rounds())
                .map(|round| relation.depends(column, round))
                .collect(),
        })
        .collect();
    let terms = (relation.terms().iter())
        .map(|term| ProductTerm {
            coefficient: term.coefficient,
            factors: term.factors.clone(),
        })
        .collect();
    Ok(RecordKernel::new(relation.rounds(), columns, terms)?)
}

/// The descriptor chooses a per-call pair pointer or a one-slot/per-record
/// pointer. Compact carry entries are kept as separate primitive reads.
pub fn pointer_polynomial(pointer: &PointerFactor) -> Result<PointerPolynomial, RecordCheckError> {
    let columns = (0..pointer.reads().len())
        .map(|column| {
            if pointer.is_two_slot() && column >= 2 {
                ColumnScope::Call
            } else {
                ColumnScope::Record
            }
        })
        .collect();
    let terms = pointer
        .products()
        .into_iter()
        .map(|factors| RecordTerm {
            coefficient: F128::from_raw(1),
            factors,
        })
        .collect();
    PointerPolynomial::new(columns, terms)
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod form_tests;
