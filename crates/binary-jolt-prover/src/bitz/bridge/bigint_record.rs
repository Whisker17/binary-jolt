//! The Bigint call pointer shares the masked P7 relation and opens only its digits and J.

use super::certificate::CertificateTables;
use super::failure;
use super::product::CertificateRounds;
use crate::stages::hosted::device::{
    BigintRecordSource, BigintRecordSpec, BigintRecordTerminal, HostedDeviceSpec,
};
use crate::stages::hosted::HostedProver;
use binary_jolt_arith::BitsRow;
use binary_jolt_verifier::bitz::bridge::bigint_record::BigintRecordReduction;
use jolt_field::F128;
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{ProveRounds, SumcheckError};
use jolt_verifier::VerifierError;
use std::sync::Arc;

/// The committed rows the pointer certificates read.
pub(crate) enum PointerRows<'a> {
    Host(&'a [BitsRow]),
    Device,
}

pub(super) fn member(
    reduction: Arc<BigintRecordReduction>,
    rows: &[BitsRow],
) -> Result<Box<dyn HostedProver>, VerifierError> {
    let [weight] = reduction.offset_weights() else {
        return Err(failure("bigint ports require one call-cycle weight"));
    };
    let certificate = reduction.certificate();
    let tables = CertificateTables::from_pointer(
        certificate,
        weight,
        reduction.r_bit(),
        reduction.coverage_coefficient(),
        rows,
    )?;
    Ok(Box::new(BigintRecordMember {
        rounds: CertificateRounds::new(
            tables,
            reduction.shape().relation(),
            certificate.tau(),
            certificate.live(),
        )?,
        degrees: reduction.degrees().to_vec(),
        input: reduction.input_claim(),
        reduction: Some(reduction),
    }))
}

struct BigintRecordMember {
    rounds: CertificateRounds,
    degrees: Vec<usize>,
    input: F128,
    reduction: Option<Arc<BigintRecordReduction>>,
}

impl ProveRounds<F128> for BigintRecordMember {
    fn num_rounds(&self) -> usize {
        self.rounds.num_rounds()
    }

    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        self.rounds.prove_round(bind, round, previous_claim)
    }

    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        self.rounds.finish_rounds(bind)
    }
}

impl BigintRecordSource for BigintRecordMember {
    fn terminal(&self) -> BigintRecordTerminal<'_> {
        BigintRecordTerminal::Folded(self.rounds.device_spec())
    }
}

impl HostedProver for BigintRecordMember {
    fn absorbs_input(&self) -> bool {
        false
    }

    fn device_spec(&self) -> Option<HostedDeviceSpec<'_>> {
        BigintRecordSpec::folded(self, self.reduction.as_deref())
            .map(HostedDeviceSpec::BigintRecord)
    }

    fn degrees(&self) -> &[usize] {
        &self.degrees
    }

    fn input_claim(&self) -> F128 {
        self.input
    }

    fn output_claims(&self) -> Result<Vec<F128>, SumcheckError<F128>> {
        Ok(self.rounds.bigint_values())
    }
}

#[cfg(test)]
mod tests {
    #![expect(clippy::unwrap_used, reason = "fixed certificate geometry")]

    use super::*;
    use binary_jolt_arith::family::{capacity::RecordTable, pointer::Pointer, segments::Placement};
    use binary_jolt_arith::Layout;
    use binary_jolt_verifier::bitz::bridge::certificate::PointerCertificate;
    use binary_jolt_verifier::bitz::bridge::weights::{Omega, OmegaTensor, WORD_BITS};
    use binary_jolt_verifier::points::eq_index;
    use jolt_field::{One, Zero};

    // keep: (b) The masked membership and D,J must agree with the split committed cells.
    #[test]
    fn bigint_terminal_opens_split_and_partial_cubes() -> Result<(), &'static str> {
        let pointer = Pointer::balanced(6, 2).unwrap();
        let layout = Layout::new(4, 5, 0).unwrap();
        let bits = [F128::zero(); WORD_BITS];
        let fields = |n: usize| {
            (0..n)
                .map(|i| F128::from_raw(i as u128 + 5))
                .collect::<Vec<_>>()
        };
        let coefficients = fields(4); // Two three-bit digits, each with a mirror.
        for (capacity, live) in [(1, 1), (2, 1), (3, 3), (3, 2), (3, 0)] {
            let shape = BigintRecordReduction::shape_for(capacity, live, &pointer).unwrap();
            let sizes = RecordTable::new(capacity)
                .unwrap()
                .exponents(pointer.committed_bits() as u32)
                .collect::<Vec<_>>();
            let geometry = Placement::new(&layout, 6, &sizes).unwrap();
            let rects = pointer
                .pointer_rects(geometry.rects(), capacity.into())
                .unwrap();
            let mut rows = vec![[0; 4]; 1 << geometry.log_rows()];
            let mut cells = Vec::new();
            for rank in 0..u64::from(live) {
                for (digit, value) in pointer.digit_iter(rank + 9).unwrap().enumerate() {
                    if let Some((column, row)) =
                        pointer.packed_cell(&rects, rank, digit, value).unwrap()
                    {
                        rows[row as usize][column / 64] |= 1 << (column % 64);
                        cells.push((column, row));
                    }
                }
            }
            let logs = shape.log_records();
            let certificate = PointerCertificate::bigint(
                &pointer,
                rects,
                live,
                &fields(6),
                fields(logs),
                &coefficients,
            )
            .unwrap();
            let membership = Omega::tensors(vec![OmegaTensor::scalar_window(
                0,
                vec![F128::zero(); logs],
            )
            .unwrap()])
            .unwrap();
            let coverage = F128::from_raw(47);
            let tables =
                CertificateTables::from_pointer(&certificate, &membership, &bits, coverage, &rows)
                    .unwrap();
            let rounds =
                CertificateRounds::new(tables, shape.relation(), certificate.tau(), live as usize)
                    .unwrap();
            let mut claim = (0..live as usize)
                .map(|rank| {
                    let weight = coverage + F128::from_raw(u128::from(rank == 0));
                    weight * eq_index(&fields(6), rank + 9).unwrap()
                })
                .sum::<F128>();
            let mut member = BigintRecordMember {
                rounds,
                input: claim,
                reduction: None,
                degrees: vec![shape.relation().masked_degree(); logs],
            };
            let Some(HostedDeviceSpec::BigintRecord(spec)) = member.device_spec() else {
                return Err("missing Bigint record descriptor");
            };
            let BigintRecordTerminal::Folded(bridge) = spec.terminal() else {
                return Err("expected folded digits and J");
            };
            assert_eq!(bridge.live, live as usize);
            assert_eq!(bridge.tau, certificate.tau());
            assert_eq!(spec.indicator_count, bridge.digits + 1);
            let point = fields(logs);
            for (index, &r) in point.iter().enumerate() {
                let message = member
                    .prove_round(index.checked_sub(1).map(|i| point[i]), index, claim)
                    .unwrap();
                assert_eq!(
                    message.evaluate(F128::zero()) + message.evaluate(F128::one()),
                    claim
                );
                claim = message.evaluate(r);
            }
            if let Some(&r) = point.last() {
                member.finish_rounds(r).unwrap();
            }
            let outputs = member.output_claims().unwrap();
            assert_eq!(
                outputs,
                certificate
                    .bigint_outputs(&point, &member.rounds.read_values())
                    .unwrap()
            );
            assert_eq!(
                claim,
                certificate
                    .bigint_terminal(&point, &outputs, &membership, &bits, coverage)
                    .unwrap()
            );
            for claim in certificate.bigint_claims(&point, &outputs).unwrap() {
                assert_eq!(
                    claim.value,
                    cells
                        .iter()
                        .map(|&(c, r)| claim.lifted_at_cell(c, r))
                        .sum::<F128>()
                );
            }
        }
        Ok(())
    }
}
