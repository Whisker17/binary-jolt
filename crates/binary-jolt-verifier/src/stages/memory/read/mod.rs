//! Concrete relations for binary-field RV64I memory_read.
pub mod ports;
pub mod ram_output_check;
pub mod ram_read_checking;
pub mod registers_read_checking;
pub mod verify;

use crate::error::BinaryJoltVerifierError;
use crate::points::PointsError;
use crate::proof::batch_geometry;
use crate::statement::LOG_T_MAX;
use binary_jolt_arith::Layout;
use common::jolt_device::{JoltDevice, MemoryConfig, MemoryLayout};
use jolt_field::{JoltField, Zero, F128};
use jolt_program::preprocess::PublicIoMemory;
use jolt_verifier::stages::relations::{absorbed_opening_values, SumcheckBatch};
pub use ports::{RamPortFields, RamPortPlan};
pub use ram_output_check::RamOutputCheck;
pub use ram_read_checking::RamReadChecking;
use ram_read_checking::RamReadCheckingOutputClaims;
pub use registers_read_checking::RegistersReadChecking;
use std::sync::Arc;
pub use verify::Output;

/// Batch `memory.read` places RAM addresses before cycles and aligns the configured register-address suffix with registers.
#[derive(SumcheckBatch)]
#[sumcheck_batch(round_encoding = "scheduled_width")]
pub struct MemoryReadBatchSumchecks<F: JoltField> {
    pub registers_read_checking: RegistersReadChecking<F>,
    pub ram_read_checking: RamReadChecking<F>,
    pub ram_output_check: Option<RamOutputCheck<F>>,
}

impl<F: JoltField> MemoryReadBatchSumchecks<F> {
    /// Establishes six bit coordinates, bounded cycle coordinates, and the configured minimum RAM address width, all low variable first.
    /// Shares point buffers and checks the separately admitted output-check address challenge.
    pub fn new(
        layout: &Layout,
        r_bit: Vec<F>,
        r_3: Vec<F>,
        io: impl Into<Arc<PublicIoMemory>>,
        tau: Vec<F>,
    ) -> Result<Self, PointsError> {
        Self::new_with_output(layout, r_bit, r_3, io, Some(tau), RamPortPlan::default())
    }

    /// `ports` fixes the RAM port terms of the read relation.
    pub fn new_with_output(
        layout: &Layout,
        r_bit: Vec<F>,
        r_3: Vec<F>,
        io: impl Into<Arc<PublicIoMemory>>,
        tau: Option<Vec<F>>,
        ports: RamPortPlan,
    ) -> Result<Self, PointsError> {
        let r_bit = Arc::new(r_bit);
        let r_3 = Arc::new(r_3);
        let registers_read_checking = RegistersReadChecking::new_shared(
            layout.configuration(),
            Arc::clone(&r_bit),
            Arc::clone(&r_3),
        )?;
        let ram_read_checking =
            RamReadChecking::new_shared(layout, Arc::clone(&r_bit), r_3, ports)?;
        let io = io.into();
        let ram_output_check = tau
            .map(|tau| RamOutputCheck::new_shared(tau, r_bit, io))
            .transpose()?;
        Ok(Self {
            registers_read_checking,
            ram_read_checking,
            ram_output_check,
        })
    }
}

impl<F: JoltField> MemoryReadBatchOutputClaims<F> {
    /// The batch's absorbed output values without the port openings, which
    /// close the RAM member's canonical order and follow the hosted outputs.
    pub fn native_values(&self) -> Vec<F> {
        let ram = &self.ram_read_checking;
        let mut values =
            absorbed_opening_values::<F, RegistersReadChecking<F>>(&self.registers_read_checking);
        values.extend(absorbed_opening_values::<F, RamReadChecking<F>>(
            &RamReadCheckingOutputClaims::native(ram.ram_ra, ram.ram_val),
        ));
        if let Some(output) = &self.ram_output_check {
            values.extend(absorbed_opening_values::<F, RamOutputCheck<F>>(output));
        }
        values
    }
}

impl MemoryReadBatchSumchecks<F128> {
    /// Constructs bounded geometry instances without a witness or statement-sized public data.
    /// Rejects unsupported trace widths before allocation; concrete constructors establish the remaining point bounds.
    pub fn for_geometry(log_T: usize, layout: &Layout) -> Result<Self, BinaryJoltVerifierError> {
        if !(1..=usize::from(LOG_T_MAX)).contains(&log_T) {
            return Err(verify::term_error(PointsError::Dimension {
                expected: usize::from(LOG_T_MAX),
                actual: log_T,
            })
            .into());
        }
        let memory_layout = MemoryLayout::try_new(&MemoryConfig {
            max_input_size: 0,
            max_output_size: 0,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            stack_size: 0,
            heap_size: 0,
            program_size: Some(8),
        })
        .map_err(BinaryJoltVerifierError::MemoryLayout)?;
        let io = PublicIoMemory::new(&JoltDevice {
            memory_layout,
            ..JoltDevice::default()
        })
        .map_err(BinaryJoltVerifierError::PublicIo)?;
        Ok(Self {
            registers_read_checking: RegistersReadChecking::new(
                layout.configuration(),
                vec![F128::zero(); 6],
                vec![F128::zero(); log_T],
            )
            .map_err(verify::term_error)?,
            ram_read_checking: RamReadChecking::new(
                layout,
                vec![F128::zero(); 6],
                vec![F128::zero(); log_T],
            )
            .map_err(verify::term_error)?,
            ram_output_check: Some(
                RamOutputCheck::new(
                    vec![F128::zero(); layout.log_K_ram()],
                    vec![F128::zero(); 6],
                    io,
                )
                .map_err(verify::term_error)?,
            ),
        })
    }
}
memory_read_batch_sumchecks_members!(batch_geometry);
