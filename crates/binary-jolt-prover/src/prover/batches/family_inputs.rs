//! The family witness and its committed table for the proving batches.

use crate::bitz::bridge::bigint_record::PointerRows;
use crate::bitz::bridge::committed::{CommittedRecordRows, CoverageSlot, G2Run};
use crate::bitz::front::shape;
use crate::error::BinaryJoltProverError;
use crate::family::{BigintRecordSource, FamilyWitness, ResidentBigintSource};
use crate::plane::BinaryJoltWitness;
use binary_jolt_arith::layout::BitsRow;
use binary_jolt_transcript::schedule::Output;
use binary_jolt_verifier::grinding::VectorProver;
use binary_jolt_verifier::proof::RouterCycleValues;
use binary_jolt_verifier::stages::router::cycles::ports::PortClasses;
use binary_jolt_verifier::statement::FamilyDescriptor;
use jolt_field::F128;
use jolt_kernels::KernelError;
use jolt_prover::ProverError;
use jolt_transcript::{FieldTranscript, ProverTranscript};
use std::any::Any;
use std::fmt::{Debug, Formatter, Result as FmtResult};
use std::sync::Arc;

/// Opaque, non-cloneable handle to device-resident committed family tables.
pub struct ResidentFamilyHandle {
    payload: Box<dyn Any + Send + Sync>,
}

impl Debug for ResidentFamilyHandle {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("ResidentFamilyHandle")
            .finish_non_exhaustive()
    }
}

impl ResidentFamilyHandle {
    pub fn new<T: Any + Send + Sync + 'static>(payload: T) -> Self {
        Self {
            payload: Box::new(payload),
        }
    }

    pub fn downcast_ref<T: Any + Send + Sync + 'static>(&self) -> Option<&T> {
        self.payload.downcast_ref::<T>()
    }
}

/// The integer class columns read the arithmetic witness, falling back to the Bigint witness.
pub(super) fn integer_bridge_witness<'a>(
    slot: &'a CoverageSlot,
    family: Option<&FamilyInput<'a>>,
) -> Option<&'a BinaryJoltWitness> {
    slot.integer
        .as_ref()
        .and_then(|integer| integer.witness.as_ref())
        .or_else(|| {
            family
                .and_then(|input| input.witness.bigint_records())
                .map(|records| records.witness.as_ref())
        })
}

pub(in crate::prover) struct FamilyInput<'a> {
    pub witness: &'a FamilyWitness,
    tables: FamilyTables<'a>,
    promoted_bigint: Option<ResidentBigintSource>,
}

impl<'a> FamilyInput<'a> {
    pub(in crate::prover) fn prepare(
        witness: Option<&'a FamilyWitness>,
        rows: Option<&'a Arc<[BitsRow]>>,
    ) -> Result<Option<Self>, BinaryJoltProverError> {
        let Some(witness) = witness else {
            return Ok(None);
        };
        let tables = match rows {
            Some(rows) => FamilyTables::Host(rows),
            None if matches!(
                witness.bigint_source(),
                Some(BigintRecordSource::Resident(_))
            ) =>
            {
                FamilyTables::Resident(ResidentFamilyHandle::new(()))
            }
            None => return Err(table_error("host family prover has no committed table")),
        };
        Ok(Some(Self {
            witness,
            tables,
            promoted_bigint: None,
        }))
    }

    #[cfg(feature = "test-utils")]
    pub(in crate::prover) fn witness_only(
        witness: &'a FamilyWitness,
        rows: &'a Arc<[BitsRow]>,
    ) -> Self {
        Self {
            witness,
            tables: FamilyTables::Host(rows),
            promoted_bigint: None,
        }
    }

    pub(in crate::prover) fn tables(&self) -> &FamilyTables<'a> {
        &self.tables
    }

    pub(in crate::prover) fn set_promoted_bigint(&mut self, source: ResidentBigintSource) {
        self.promoted_bigint = Some(source);
    }

    pub(in crate::prover) fn resident_bigint(&self) -> Option<&ResidentBigintSource> {
        if let Some(promoted) = self.promoted_bigint.as_ref() {
            return Some(promoted);
        }
        match self.witness.bigint_source() {
            Some(BigintRecordSource::Resident(resident)) => Some(resident),
            _ => None,
        }
    }

    #[cfg(all(test, feature = "test-utils"))]
    pub(in crate::prover) fn resident_for_test(witness: &'a FamilyWitness) -> Self {
        Self {
            witness,
            tables: FamilyTables::Resident(ResidentFamilyHandle::new(())),
            promoted_bigint: None,
        }
    }
}

pub(in crate::prover) enum FamilyTables<'a> {
    Host(&'a Arc<[BitsRow]>),
    Resident(
        #[expect(
            dead_code,
            reason = "handle payload read when I4 activates resident batch dispatch"
        )]
        ResidentFamilyHandle,
    ),
}

impl FamilyTables<'_> {
    #[cfg(all(test, feature = "test-utils"))]
    pub(in crate::prover) fn host(&self) -> Result<&Arc<[BitsRow]>, BinaryJoltProverError> {
        match self {
            Self::Host(rows) => Ok(rows),
            Self::Resident(_) => Err(table_error(
                "resident family tables cannot be borrowed as host rows",
            )),
        }
    }

    /// The committed rows the bigint pointer certificates read.
    pub(in crate::prover) fn pointer_rows(&self) -> PointerRows<'_> {
        match self {
            Self::Host(rows) => PointerRows::Host(rows),
            Self::Resident(_) => PointerRows::Device,
        }
    }

    fn integer_rows(&self) -> CommittedRecordRows<'_> {
        match self {
            Self::Host(rows) => CommittedRecordRows::Host(rows),
            Self::Resident(_) => CommittedRecordRows::Resident,
        }
    }
}

impl G2Run {
    /// A nonempty M placement reads from the committed family table.
    pub(super) fn prepare_family_records<T: FieldTranscript<F128> + ProverTranscript>(
        &mut self,
        tables: Option<&FamilyTables<'_>>,
        families: &FamilyDescriptor,
        values: (&RouterCycleValues, PortClasses<'_>),
        r_3: &[F128],
        transcript: (&mut T, &mut VectorProver, &mut Output),
    ) -> Result<(), BinaryJoltProverError> {
        let no_records = families
            .integer_placement()
            .is_some_and(|placement| placement.pointer().is_none());
        let empty_rows;
        let rows = match tables {
            Some(tables) => tables.integer_rows(),
            None if no_records => {
                empty_rows = Arc::from([]);
                CommittedRecordRows::Host(&empty_rows)
            }
            None => return Err(shape()),
        };
        self.prepare_records(rows, values, r_3, transcript)
    }
}

fn table_error(reason: &'static str) -> BinaryJoltProverError {
    ProverError::from(KernelError::InvariantViolation { reason }).into()
}
