//! The Bigint call pointer opens its direct digits and a combined certificate read.

use super::certificate::PointerCertificate;
use super::failure;
use super::records::RecordShape;
use super::weights::{Omega, WORD_BITS};
use crate::bitz::bigint::{pointer::BigintPointer, BigintClassPlacement};
use crate::error::{BinaryJoltVerifierError, ProofDecodeError};
use crate::grinding::{GroupKind, PhaseDraws, PhaseGroups};
use crate::stages::hosted::HostedMember;
use crate::stages::link::pointer::MirrorCoefficients;
use crate::stages::reduce::cycles::family::TensorClaim;
use binary_jolt_arith::family::capacity::check_capacity;
use binary_jolt_arith::family::pointer::Pointer;
use jolt_field::F128;
use jolt_transcript::FieldTranscript;
use jolt_verifier::VerifierError;

/// An affine read of the raw indicator columns in their committed order.
#[cfg(any(test, feature = "test-utils"))]
pub struct BigintPointerRead<'a> {
    constant: F128,
    weights: &'a [F128],
}

#[cfg(any(test, feature = "test-utils"))]
impl BigintPointerRead<'_> {
    pub fn constant(&self) -> F128 {
        self.constant
    }
    pub fn weights(&self) -> &[F128] {
        self.weights
    }
}

pub struct BigintRecordReduction {
    shape: RecordShape,
    pointer: BigintPointer,
    degrees: Vec<usize>,
    certificate: PointerCertificate,
    membership: Omega,
    beta_coverage: F128,
    input: F128,
    r_bit: [F128; WORD_BITS],
}

impl BigintRecordReduction {
    pub fn planned_claim_count(placement: &BigintClassPlacement) -> usize {
        placement
            .pointer()
            .map_or(0, |placed| Self::claim_count_for(placed.pointer()))
    }

    pub fn claim_count_for(pointer: &Pointer) -> usize {
        pointer.widths().len() + 1
    }

    pub(super) fn record_log(capacity: u32, live: u32) -> Result<usize, VerifierError> {
        check_capacity(capacity, live).map_err(|error| failure(error.to_string()))?;
        Ok((capacity - 1).bit_width() as usize)
    }

    pub fn shape_for(
        capacity: u32,
        live: u32,
        pointer: &Pointer,
    ) -> Result<RecordShape, VerifierError> {
        RecordShape::new(
            Self::record_log(capacity, live)?,
            live as usize,
            pointer
                .widths()
                .iter()
                .map(|&width| width as usize)
                .collect(),
            pointer.log_t() as usize,
        )
    }

    /// The device projection uses this name for the folded claim count.
    pub fn planned_read_count(placement: &BigintClassPlacement) -> usize {
        Self::planned_claim_count(placement)
    }

    pub fn planned_degrees(placement: &BigintClassPlacement) -> Result<Vec<usize>, VerifierError> {
        Self::degrees_for(placement.capacity(), Self::placement_pointer(placement)?)
    }

    pub(crate) fn degrees_for(
        capacity: u64,
        pointer: &Pointer,
    ) -> Result<Vec<usize>, VerifierError> {
        let shape = Self::reserved_shape(capacity, pointer)?;
        Ok(vec![shape.relation().masked_degree(); shape.log_records()])
    }

    fn reserved_shape(capacity: u64, pointer: &Pointer) -> Result<RecordShape, VerifierError> {
        Self::shape_for(
            u32::try_from(capacity).map_err(|_| failure("bigint capacity overflow"))?,
            0,
            pointer,
        )
    }

    pub(super) fn push_certificate_groups(
        capacity: u64,
        pointer: &Pointer,
        phase: &mut PhaseGroups,
        relation: usize,
    ) -> Result<(), ProofDecodeError> {
        let shape =
            Self::reserved_shape(capacity, pointer).map_err(|_| ProofDecodeError::ProofShape)?;
        phase.push(
            GroupKind::Point {
                len: shape.log_records(),
            },
            relation,
        );
        phase.push(
            GroupKind::Linear {
                len: MirrorCoefficients::affine_draws(pointer.widths()),
            },
            relation,
        );
        Ok(())
    }

    /// The caller binds the cycle outputs and draws the coefficients of `input` first.
    pub fn prepare<T: FieldTranscript<F128>>(
        placement: &BigintClassPlacement,
        membership: Omega,
        beta_coverage: F128,
        input: F128,
        r_bit: &[F128],
        r_3: &[F128],
        draws: &mut PhaseDraws<'_, T>,
    ) -> Result<Self, BinaryJoltVerifierError> {
        let pointer = placement
            .pointer()
            .ok_or_else(|| failure("missing bigint pointer placement"))?;
        let capacity =
            u32::try_from(placement.capacity()).map_err(|_| failure("bigint capacity overflow"))?;
        let live = u32::try_from(placement.live()).map_err(|_| failure("bigint count overflow"))?;
        let shape = Self::shape_for(capacity, live, pointer.pointer())?;
        let r_bit = r_bit
            .try_into()
            .map_err(|_| failure("invalid bigint word point"))?;
        if !membership.fits(shape.log_records()) || r_3.len() != shape.log_T() {
            return Err(failure("invalid bigint record geometry").into());
        }
        let tau = draws.point_scalars(shape.log_records())?;
        let coefficients =
            draws.linear_scalars(MirrorCoefficients::affine_draws(pointer.pointer().widths()))?;
        let rects = pointer
            .record_rects()
            .ok_or_else(|| failure("missing bigint record rectangles"))?;
        let certificate = PointerCertificate::bigint(
            pointer.pointer(),
            rects.clone(),
            live,
            r_3,
            tau,
            &coefficients,
        )?;
        let degrees = vec![shape.relation().masked_degree(); shape.log_records()];
        Ok(Self {
            shape,
            pointer: pointer.clone(),
            certificate,
            degrees,
            membership,
            beta_coverage,
            input,
            r_bit,
        })
    }

    fn placement_pointer(placement: &BigintClassPlacement) -> Result<&Pointer, VerifierError> {
        placement
            .pointer()
            .map(BigintPointer::pointer)
            .ok_or_else(|| failure("missing bigint pointer placement"))
    }

    pub fn shape(&self) -> &RecordShape {
        &self.shape
    }

    pub fn pointer(&self) -> &BigintPointer {
        &self.pointer
    }

    pub fn offset_weights(&self) -> &[Omega] {
        std::slice::from_ref(&self.membership)
    }

    pub fn coverage_coefficient(&self) -> F128 {
        self.beta_coverage
    }

    pub fn r_bit(&self) -> &[F128] {
        &self.r_bit
    }

    pub fn tau(&self) -> &[F128] {
        self.certificate.tau()
    }

    pub fn input_claim(&self) -> F128 {
        self.input
    }

    pub fn degrees(&self) -> &[usize] {
        &self.degrees
    }

    pub fn read_count(&self) -> usize {
        Self::claim_count_for(self.pointer.pointer())
    }

    /// Direct, mirrored and padding reads for the certificate's internal products.
    #[cfg(any(test, feature = "test-utils"))]
    #[expect(
        clippy::expect_used,
        reason = "affine reads cover every committed indicator"
    )]
    pub fn certificate_reads(&self) -> impl Iterator<Item = BigintPointerRead<'_>> {
        let relation = self.certificate.relation();
        relation.reads().map(move |read| BigintPointerRead {
            constant: read.constant(),
            weights: relation
                .indicator_weights(read)
                .expect("affine pointer layout"),
        })
    }

    pub fn certificate(&self) -> &PointerCertificate {
        &self.certificate
    }

    /// Convert the final direct, mirror and padding table entries to wire order.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn terminal_outputs(
        &self,
        point: &[F128],
        folded: &[F128],
    ) -> Result<Vec<F128>, VerifierError> {
        self.certificate.bigint_outputs(point, folded)
    }

    /// Project a fixture's raw indicator evaluations into the terminal wire order.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn outputs_from_indicators(
        &self,
        point: &[F128],
        raw: &[F128],
    ) -> Result<Vec<F128>, VerifierError> {
        if raw.len() != self.pointer.pointer().committed_bits() {
            return Err(failure("bigint indicator count"));
        }
        let folded = self
            .certificate_reads()
            .map(|read| {
                read.constant()
                    + read
                        .weights()
                        .iter()
                        .zip(raw)
                        .map(|(&w, &v)| w * v)
                        .sum::<F128>()
            })
            .collect::<Vec<_>>();
        self.terminal_outputs(point, &folded)
    }

    pub fn member(&self, values: Vec<F128>) -> Result<BigintRecordCheck<'_>, VerifierError> {
        if values.len() != self.read_count() {
            return Err(failure("bigint record output count"));
        }
        Ok(BigintRecordCheck {
            reduction: self,
            values,
        })
    }

    pub fn claims(
        &self,
        point: &[F128],
        values: &[F128],
    ) -> Result<Vec<TensorClaim>, VerifierError> {
        self.certificate.bigint_claims(point, values)
    }

    pub(crate) fn verifier_claims(
        &self,
        point: &[F128],
        values: &[F128],
    ) -> Result<Vec<TensorClaim>, VerifierError> {
        self.certificate.bigint_claims_with(point, values, true)
    }
}

pub struct BigintRecordCheck<'a> {
    reduction: &'a BigintRecordReduction,
    values: Vec<F128>,
}

impl HostedMember for BigintRecordCheck<'_> {
    fn absorbs_input(&self) -> bool {
        false
    }

    fn degrees(&self) -> &[usize] {
        self.reduction.degrees()
    }

    fn input_claim(&self) -> F128 {
        self.reduction.input_claim()
    }

    fn output_claims(&self) -> &[F128] {
        &self.values
    }

    fn expected_final_claim(&self, point: &[F128]) -> Result<F128, VerifierError> {
        let reduction = self.reduction;
        reduction.certificate.bigint_terminal(
            point,
            &self.values,
            &reduction.membership,
            &reduction.r_bit,
            reduction.beta_coverage,
        )
    }
}

#[cfg(test)]
mod tests {
    #![expect(clippy::unwrap_used, reason = "tests assert successful setup")]

    use super::*;
    use crate::points::eq_index;
    use crate::transcript::recorded_fixture;
    use binary_jolt_arith::{family::segments::Placement, Layout};
    use jolt_field::{One, Zero};

    // keep: (e) A singleton opens every digit and binds the coverage contribution.
    #[test]
    fn zero_round_record_checks_coverage_and_opens_the_combined_terminal() {
        let geometry = BigintPointer::geometry(4).unwrap();
        let extents = BigintPointer::blocks_for(&geometry)
            .map(|(_, width)| width)
            .collect::<Vec<_>>();
        let layout = Layout::new(4, 5, 0).unwrap();
        let rects = Placement::new(&layout, 4, &extents).unwrap();
        let pointer = BigintPointer::placed(geometry, rects.rects()).unwrap();
        let raw = pointer
            .pointer()
            .indicators(1)
            .unwrap()
            .into_iter()
            .map(|bit| F128::from_raw(u128::from(bit)))
            .collect::<Vec<_>>();
        let cells = pointer
            .blocks()
            .iter()
            .flat_map(|block| block.columns().map(|column| block.cell(0, column).unwrap()))
            .collect::<Vec<_>>();
        let placement = BigintClassPlacement {
            ordinal: 0,
            live: 1,
            rects: Vec::new(),
            pointer: Some(pointer),
            ports: None,
        };
        let cycle = (10..14).map(F128::from_raw).collect::<Vec<_>>();
        let coverage_coefficient = F128::from_raw(0x321);
        let input = coverage_coefficient * eq_index(&cycle, 1).unwrap();
        use crate::grinding::{PhaseSite, PhaseTable, VectorChallenges, VectorProver};

        let mut phase = PhaseGroups::new(PhaseSite::BigintRecord);
        BigintRecordReduction::push_certificate_groups(
            placement.live(),
            placement.pointer().unwrap().pointer(),
            &mut phase,
            0,
        )
        .unwrap();
        let plan = PhaseTable::for_phases([phase]).unwrap().planned_phases();
        let prepare = |input| {
            let mut vectors = VectorProver::for_statement(plan.clone());
            vectors
                .phase(
                    &mut recorded_fixture(b"bigint-record-zero-round"),
                    PhaseSite::BigintRecord,
                    |draws| {
                        BigintRecordReduction::prepare(
                            &placement,
                            Omega::default(),
                            coverage_coefficient,
                            input,
                            &[F128::zero(); WORD_BITS],
                            &cycle,
                            draws,
                        )
                    },
                )
                .unwrap()
        };
        let reduction = prepare(input);
        let values = reduction.outputs_from_indicators(&[], &raw).unwrap();
        let member = reduction.member(values.clone()).unwrap();
        assert_eq!(member.degrees(), &[] as &[usize]);
        assert_eq!(
            member.expected_final_claim(&[]).unwrap(),
            member.input_claim()
        );
        let wrong = prepare(input + F128::one());
        let wrong_member = wrong.member(values.clone()).unwrap();
        assert_ne!(
            wrong_member.expected_final_claim(&[]).unwrap(),
            wrong_member.input_claim()
        );
        let claims = reduction.claims(&[], &values).unwrap();
        assert_eq!(
            claims.len(),
            BigintRecordReduction::planned_claim_count(&placement)
        );
        for claim in &claims {
            let opened = cells
                .iter()
                .zip(&raw)
                .map(|(&(column, row), &bit)| bit * claim.lifted_at_cell(column, row))
                .sum::<F128>();
            assert_eq!(claim.value, opened);
        }
        assert!(reduction.member(raw).is_err());
        assert!(reduction
            .member(vec![F128::one(); values.len() + 1])
            .is_err());
    }
}
