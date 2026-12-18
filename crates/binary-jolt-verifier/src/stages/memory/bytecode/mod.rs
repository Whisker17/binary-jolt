//! Address-phase batch of public bytecode read checking.
pub mod bytecode_read;
pub mod verify;
pub use verify::Output;

use crate::points::PointsError;
use crate::public::routes::SHORT_VARIABLES;
use crate::statement::LOG_T_MAX;
use binary_jolt_arith::Layout;
use jolt_field::JoltField;
use jolt_verifier::stages::relations::SumcheckBatch;

pub use bytecode_read::{
    BytecodeReadAddress, BytecodeReadAddressChallenges, BytecodeReadAddressInputClaims,
    BytecodeReadAddressOutputClaims, BytecodeReadPoints,
};

/// Generated address batch; its member binds bytecode address variables low first.
#[derive(SumcheckBatch)]
#[sumcheck_batch(round_encoding = "scheduled_width")]
pub struct MemoryBytecodeBatchSumchecks<F: JoltField> {
    pub bytecode_read_address: BytecodeReadAddress<F>,
}

impl<F: JoltField> MemoryBytecodeBatchSumchecks<F> {
    /// Constructs dimension-only members for the generated schedule without statement or witness data.
    /// The layout bounds address dimensions; member constructors reject malformed short-point geometry.
    pub fn for_geometry(log_T: usize, layout: &Layout) -> Result<Self, PointsError> {
        if log_T > usize::from(LOG_T_MAX) {
            return Err(PointsError::Dimension {
                expected: usize::from(LOG_T_MAX),
                actual: log_T,
            });
        }
        let configuration = layout.configuration();
        let points = BytecodeReadPoints::configured(
            configuration,
            &[F::zero(); SHORT_VARIABLES],
            vec![F::zero(); configuration.log_register_count()],
            vec![F::zero(); log_T],
            vec![F::zero(); log_T],
            vec![F::zero(); log_T],
        )?;
        Ok(Self {
            bytecode_read_address: BytecodeReadAddress::for_geometry(
                layout.log_K_bytecode(),
                points,
                configuration,
            )?,
        })
    }
}

use crate::proof::batch_geometry;
memory_bytecode_batch_sumchecks_members!(batch_geometry);
