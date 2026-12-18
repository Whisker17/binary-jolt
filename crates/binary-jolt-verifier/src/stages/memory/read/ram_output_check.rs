//! Final RAM agreement with the checked public I/O interval.
use super::verify::{evaluate_output, term_error};
use crate::claims::ram::output_check::RamOutputCheckSymbolic;
pub use crate::claims::ram::output_check::{
    RamOutputCheckChallenges, RamOutputCheckInputClaims, RamOutputCheckOutputClaims,
};
use crate::ids::{DerivedId, OutputCheckDerived, FAMILY};
use crate::points::{self, PointsError};
use crate::proof::DimensionedRelation;
use crate::public::io::{io_mask, val_io_with_first_segment, validate_output_io};
use binary_jolt_arith::{Layout, MIN_LOG_K_RAM};
use jolt_field::JoltField;
use jolt_program::preprocess::PublicIoMemory;
use jolt_protocol_traits::expr::SymbolicSumcheck;
use jolt_verifier::stages::relations::ConcreteSumcheck;
use jolt_verifier::VerifierError;
use std::sync::{Arc, OnceLock};

#[derive(Clone)]
pub(crate) struct PublicInputEvaluation<F> {
    point: Vec<F>,
    value: F,
}

impl<F: JoltField> PublicInputEvaluation<F> {
    pub(crate) fn at(&self, address: &[F], bit: &[F]) -> Option<F> {
        let (stored_address, stored_bit) = self.point.split_at_checked(address.len())?;
        (stored_address == address && stored_bit == bit).then_some(self.value)
    }
}

/// Final-RAM agreement over low-variable-first addresses, at one fixed six-coordinate bit point.
/// `new` checks the point bounds, public I/O interval and zero public values outside its mask.
#[derive(Clone)]
pub struct RamOutputCheck<F: JoltField> {
    symbolic: RamOutputCheckSymbolic,
    tau: Vec<F>,
    r_bit: Arc<Vec<F>>,
    io: Arc<PublicIoMemory>,
    input_evaluation: Option<Box<OnceLock<PublicInputEvaluation<F>>>>,
}
impl<F: JoltField> RamOutputCheck<F> {
    /// Establishes six low-variable-first bit coordinates from batch `router.slots` and at least `MIN_LOG_K_RAM` address coordinates drawn by batch `memory.read`.
    /// Returns `PointsError` for malformed dimensions, public I/O outside the address cube,
    /// or a nonzero public word outside the mask. Only supplied words outside the mask are scanned.
    pub fn new(
        tau: Vec<F>,
        r_bit: Vec<F>,
        io: impl Into<Arc<PublicIoMemory>>,
    ) -> Result<Self, PointsError> {
        Self::new_shared(tau, Arc::new(r_bit), io)
    }

    /// Enforces `new`'s invariants while sharing coordinates with the other batch `memory.read` members.
    pub(crate) fn new_shared(
        tau: Vec<F>,
        r_bit: Arc<Vec<F>>,
        io: impl Into<Arc<PublicIoMemory>>,
    ) -> Result<Self, PointsError> {
        let io = io.into();
        if r_bit.len() != 6 {
            return Err(PointsError::Dimension {
                expected: 6,
                actual: r_bit.len(),
            });
        }
        if tau.len() < MIN_LOG_K_RAM {
            return Err(PointsError::Dimension {
                expected: MIN_LOG_K_RAM,
                actual: tau.len(),
            });
        }
        validate_output_io(&io, tau.len())?;
        Ok(Self {
            symbolic: Self::symbolic_with(tau.len()),
            tau,
            r_bit,
            io,
            input_evaluation: None,
        })
    }
    /// Low-variable-first output-check address challenge.
    pub fn tau(&self) -> &[F] {
        &self.tau
    }
    /// Six bit coordinates, low variable first, shared by public and final words.
    pub fn r_bit(&self) -> &[F] {
        &self.r_bit
    }
    /// Public I/O words and mask validated by `new`, borrowed from the shared allocation.
    pub fn io(&self) -> &PublicIoMemory {
        &self.io
    }

    pub(super) fn capture_public_input(&mut self, public_input: &[u8]) {
        // PublicIoMemory::new emits an input segment first only for nonempty input.
        self.input_evaluation = (!public_input.is_empty()).then(Box::default);
    }

    pub(super) fn take_public_input_evaluation(&mut self) -> Option<PublicInputEvaluation<F>> {
        (*self.input_evaluation.take()?).into_inner()
    }
}

impl<F: JoltField> ConcreteSumcheck<F> for RamOutputCheck<F> {
    type Symbolic = RamOutputCheckSymbolic;
    const EXTERNAL_ID_FAMILY: Option<&'static str> = Some(FAMILY);
    fn symbolic(&self) -> &Self::Symbolic {
        &self.symbolic
    }

    fn instance_point_offset(&self, batch_num_vars: usize) -> Result<usize, VerifierError> {
        Self::point_offset(self.rounds(), batch_num_vars)
    }
    fn derive_opening_points(
        &self,
        point: &[F],
        _inputs: &RamOutputCheckInputClaims<Vec<F>>,
    ) -> Result<RamOutputCheckOutputClaims<Vec<F>>, VerifierError> {
        if point.len() != self.rounds() {
            return Err(term_error(PointsError::Dimension {
                expected: self.rounds(),
                actual: point.len(),
            }));
        }
        Ok(RamOutputCheckOutputClaims {
            ram_final: point.iter().chain(self.r_bit.iter()).copied().collect(),
        })
    }
    #[expect(
        clippy::wildcard_enum_match_arm,
        reason = "foreign derived ids fail closed as missing claims"
    )]
    fn derive_output_term(
        &self,
        id: &DerivedId,
        _inputs: &RamOutputCheckInputClaims<Vec<F>>,
        outputs: &RamOutputCheckOutputClaims<Vec<F>>,
        _challenges: &RamOutputCheckChallenges<F>,
    ) -> Result<F, VerifierError> {
        let address = outputs.ram_final.get(..self.rounds()).ok_or_else(|| {
            term_error(PointsError::Dimension {
                expected: self.rounds(),
                actual: outputs.ram_final.len(),
            })
        })?;
        match id {
            DerivedId::RamOutputCheck(OutputCheckDerived::EqTau) => {
                points::eq(&self.tau, address).map_err(term_error)
            }
            DerivedId::RamOutputCheck(OutputCheckDerived::IoMask) => {
                io_mask(&self.io, address).map_err(term_error)
            }
            DerivedId::RamOutputCheck(OutputCheckDerived::ValIo) => {
                let (value, first) = val_io_with_first_segment(&self.io, address, &self.r_bit)
                    .map_err(term_error)?;
                if let Some((slot, input)) = self.input_evaluation.as_ref().zip(first) {
                    let _evaluation = slot.get_or_init(|| PublicInputEvaluation {
                        point: address.iter().chain(self.r_bit.iter()).copied().collect(),
                        value: input,
                    });
                }
                Ok(value)
            }
            _ => Err(VerifierError::MissingStageClaimDerived { id: (*id).into() }),
        }
    }
    fn expected_output(
        &self,
        inputs: &RamOutputCheckInputClaims<Vec<F>>,
        values: &RamOutputCheckOutputClaims<F>,
        outputs: &RamOutputCheckOutputClaims<Vec<F>>,
        challenges: &RamOutputCheckChallenges<F>,
    ) -> Result<F, VerifierError> {
        evaluate_output(
            &self.symbolic.output_expression(),
            values,
            challenges,
            |id| self.derive_output_term(id, inputs, outputs, challenges),
        )
    }
}

impl<F: JoltField> DimensionedRelation<F> for RamOutputCheck<F> {
    type Dimensions = usize;

    fn symbolic_with(dimensions: Self::Dimensions) -> Self::Symbolic {
        RamOutputCheckSymbolic::new(dimensions)
    }

    fn dimensions(_log_T: usize, layout: &Layout) -> Self::Dimensions {
        layout.log_K_ram()
    }

    fn point_offset(rounds: usize, batch_num_vars: usize) -> Result<usize, VerifierError> {
        if batch_num_vars < rounds {
            return Err(term_error(PointsError::Dimension {
                expected: rounds,
                actual: batch_num_vars,
            }));
        }
        Ok(0)
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "malformed public I/O fixtures fail by assertions"
)]
mod tests {
    use super::RamOutputCheck;
    use crate::ids::{DerivedId, OutputCheckDerived};
    use crate::points::{self, PointsError};
    use binary_jolt_arith::MIN_LOG_K_RAM;
    use common::jolt_device::{JoltDevice, MemoryConfig};
    use jolt_field::{Zero, F128};
    use jolt_program::preprocess::{PublicIoMemory, PublicMemorySegment};
    use jolt_verifier::stages::relations::ConcreteSumcheck;

    // keep: (e) captured public input cannot be reused at a different opening point
    #[test]
    fn public_input_capture_reuses_only_the_evaluated_point() {
        let mut device = JoltDevice::new(&MemoryConfig {
            max_input_size: 8,
            max_output_size: 8,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            program_size: Some(8),
            ..MemoryConfig::default()
        });
        device.outputs = vec![4];
        for input in [vec![2], Vec::new()] {
            device.inputs = input;
            let io = PublicIoMemory::new(&device).unwrap();
            let address: Vec<_> = (0..io.io_num_vars().max(MIN_LOG_K_RAM))
                .map(|i| F128::from_raw(3 + i as u128))
                .collect();
            let bit = (11..17).map(F128::from_raw).collect::<Vec<_>>();
            let word_bit = |location, bit_index| {
                let index = device
                    .memory_layout
                    .remapped_word_address(location)
                    .unwrap();
                points::eq_index(&address, index as usize).unwrap()
                    * points::eq_index(&bit, bit_index).unwrap()
            };
            let output = word_bit(device.memory_layout.output_start, 2);
            let input =
                (!device.inputs.is_empty()).then(|| word_bit(device.memory_layout.input_start, 1));
            let mut check =
                RamOutputCheck::new(vec![F128::zero(); address.len()], bit.clone(), io).unwrap();
            check.capture_public_input(&device.inputs);
            let inputs = Default::default();
            let opening = check.derive_opening_points(&address, &inputs).unwrap();
            let value = check
                .derive_output_term(
                    &DerivedId::RamOutputCheck(OutputCheckDerived::ValIo),
                    &inputs,
                    &opening,
                    &Default::default(),
                )
                .unwrap();
            assert_eq!(value, input.unwrap_or_else(F128::zero) + output);
            let captured = check.take_public_input_evaluation();
            assert_eq!(
                captured.as_ref().and_then(|eval| eval.at(&address, &bit)),
                input
            );
            if let Some(captured) = captured {
                let mut changed_address = address.clone();
                *changed_address.first_mut().unwrap() += F128::from_raw(1);
                let mut changed_bit = bit.clone();
                *changed_bit.last_mut().unwrap() += F128::from_raw(1);
                assert_eq!(captured.at(&changed_address, &bit), None);
                assert_eq!(captured.at(&address, &changed_bit), None);
            }
        }
    }

    // keep: (e) RAM output checks reject public words outside the mask
    #[test]
    fn ram_output_relation_rejects_nonzero_public_words_outside_mask() {
        let mut io = PublicIoMemory::new(&JoltDevice::new(&MemoryConfig {
            program_size: Some(8),
            ..MemoryConfig::default()
        }))
        .unwrap();
        for (mask_start, mask_end, start_index, words, offending) in [
            (0, 1, 1, vec![1], Some(1)),
            (1, 2, 0, vec![1], Some(0)),
            (1, 2, 0, vec![0, 1, 1 << 63], Some(2)),
            (1, 2, 1, vec![1], None),
            (1, 2, 0, vec![0, 1, 0], None),
            (1, 1, 0, vec![0, 0, 0], None),
            (1, 1, 2, vec![], None),
        ] {
            io.io_mask_start = mask_start;
            io.io_mask_end = mask_end;
            io.segments = vec![PublicMemorySegment { start_index, words }];
            let result =
                RamOutputCheck::new(vec![F128::zero(); 5], vec![F128::zero(); 6], io.clone());
            assert_eq!(
                result.err(),
                offending.map(|index| PointsError::PublicWordOutsideMask {
                    index,
                    mask_start: mask_start as usize,
                    mask_end: mask_end as usize,
                })
            );
        }
    }
}
