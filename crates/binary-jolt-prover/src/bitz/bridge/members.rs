//! Hosted word-bit gathers on [`PairRounds`] and committed record checks on
//! [`CertificateRounds`]. Native cycle evaluation publishes the cycle outputs.

use super::certificate::CertificateTables;
use super::pair::PairRounds;
use super::product::CertificateRounds;
use crate::stages::hosted::device::{BridgeGatherSpec, HostedDeviceSpec, RecordCheckSpec};
use crate::stages::hosted::HostedProver;
use binary_jolt_arith::BitsRow;
use binary_jolt_verifier::bitz::bridge::coverage::RecordReduction;
#[cfg(test)]
use binary_jolt_verifier::bitz::bridge::gather::CYCLE_DEGREE;
use binary_jolt_verifier::bitz::bridge::slots::GATHER_DEGREES;
use jolt_field::{One, F128};
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{ProveRounds, SumcheckError};
use jolt_verifier::VerifierError;
#[cfg(not(target_os = "zkvm"))]
use std::ops::Range;
use std::sync::{Arc, OnceLock};

/// The rounds engine of one member.
#[expect(clippy::large_enum_variant, reason = "keep certificates inline")]
enum Rounds {
    Pair(PairRounds),
    Certificate(CertificateRounds),
}

/// A bridge member: its rounds, its degree per round, its input claim, and
/// which of its tables it reports as output claims.
pub(super) struct BridgeMember {
    rounds: Rounds,
    degrees: Vec<usize>,
    input: F128,
    outputs: Vec<usize>,
    exits: bool,
    /// Per exit field, the pairs whose exit value is this member's share.
    #[cfg(not(target_os = "zkvm"))]
    shares: Vec<Range<usize>>,
}

impl BridgeMember {
    pub(super) fn committed(
        reduction: &RecordReduction,
        rows: &[BitsRow],
    ) -> Result<Self, VerifierError> {
        let certificate = reduction.certificate();
        Ok(Self {
            rounds: Rounds::Certificate(CertificateRounds::new(
                CertificateTables::new(reduction, rows)?,
                reduction.shape().relation(),
                certificate.tau(),
                certificate.live(),
            )?),
            degrees: reduction.degrees().to_vec(),
            input: reduction.input_claim(),
            outputs: Vec::new(),
            exits: false,
            #[cfg(not(target_os = "zkvm"))]
            shares: Vec::new(),
        })
    }
    /// One source's `router.slots` prefix member:
    /// `Σ_b Σ_k B_k(b) U_k(b)` over the six word bits, with input claim the
    /// source's combined endpoint value. It leaves at the exit with no outputs.
    pub fn gather(tables: Vec<[Vec<F128>; 2]>, value: F128) -> Result<Self, VerifierError> {
        let coefficients = vec![F128::one(); tables.len()];
        Ok(Self {
            rounds: Rounds::Pair(PairRounds::new(tables, coefficients, GATHER_DEGREES.len())?),
            degrees: GATHER_DEGREES.to_vec(),
            input: value,
            outputs: Vec::new(),
            exits: true,
            #[cfg(not(target_os = "zkvm"))]
            shares: Vec::new(),
        })
    }

    /// This gather with an exit share per field: the value at the exit of
    /// each range of its pairs.
    #[cfg(not(target_os = "zkvm"))]
    pub fn with_shares(self, shares: Vec<Range<usize>>) -> Self {
        Self { shares, ..self }
    }

    /// Dense polynomial diagnostic for tests.
    /// Reports each weight factor's endpoint; production cycle rounds use the
    /// native evaluator instead of this independent table engine.
    #[cfg(test)]
    pub(super) fn cycles(
        sources: Vec<[Vec<F128>; 2]>,
        alphas: &[F128],
        residual: F128,
        log_T: usize,
    ) -> Result<Self, VerifierError> {
        let outputs = (0..sources.len()).map(|j| 2 * j).collect();
        Ok(Self {
            rounds: Rounds::Pair(PairRounds::new(sources, alphas.to_vec(), log_T)?),
            degrees: vec![CYCLE_DEGREE; log_T],
            input: residual,
            outputs,
            exits: false,
            #[cfg(not(target_os = "zkvm"))]
            shares: Vec::new(),
        })
    }
}

impl ProveRounds<F128> for BridgeMember {
    fn num_rounds(&self) -> usize {
        self.degrees.len()
    }

    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        match &mut self.rounds {
            Rounds::Pair(rounds) => rounds.prove_round(bind, round, previous_claim),
            Rounds::Certificate(rounds) => rounds.prove_round(bind, round, previous_claim),
        }
    }

    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        match &mut self.rounds {
            Rounds::Pair(rounds) => rounds.finish_rounds(bind),
            Rounds::Certificate(rounds) => rounds.finish_rounds(bind),
        }
    }
}

impl HostedProver for BridgeMember {
    fn absorbs_input(&self) -> bool {
        false
    }

    fn device_spec(&self) -> Option<HostedDeviceSpec<'_>> {
        Some(match &self.rounds {
            Rounds::Pair(rounds) => {
                let (pairs, coefficients) = rounds.factors();
                HostedDeviceSpec::BridgeGather(BridgeGatherSpec {
                    pairs,
                    coefficients,
                    outputs: &self.outputs,
                    #[cfg(not(target_os = "zkvm"))]
                    exit_shares: &self.shares,
                    #[cfg(target_os = "zkvm")]
                    exit_shares: &[],
                })
            }
            Rounds::Certificate(rounds) => {
                HostedDeviceSpec::BridgeCertificate(rounds.device_spec())
            }
        })
    }

    fn degrees(&self) -> &[usize] {
        &self.degrees
    }

    fn input_claim(&self) -> F128 {
        self.input
    }

    fn output_claims(&self) -> Result<Vec<F128>, SumcheckError<F128>> {
        let values = match &self.rounds {
            Rounds::Pair(rounds) => rounds.values(),
            Rounds::Certificate(rounds) => return Ok(rounds.read_values()),
        };
        Ok(self.outputs.iter().map(|&table| values[table]).collect())
    }

    fn exits(&self) -> bool {
        self.exits
    }

    #[cfg(not(target_os = "zkvm"))]
    fn exit_share(&self, point: &[F128]) -> Result<Vec<F128>, SumcheckError<F128>> {
        let (Rounds::Pair(rounds), Some(&last)) = (&self.rounds, point.last()) else {
            return Ok(Vec::new());
        };
        (self.shares.iter())
            .map(|pairs| rounds.last_round_sum(pairs.clone(), last))
            .collect::<Result<_, _>>()
            .map_err(SumcheckError::backend)
    }
}

pub(super) struct RecordCheck {
    reduction: RecordReduction,
    rows: Arc<[BitsRow]>,
    cpu: OnceLock<Result<CertificateRounds, String>>,
}

impl RecordCheck {
    pub(super) fn new(reduction: &RecordReduction, rows: &Arc<[BitsRow]>) -> Self {
        Self {
            reduction: reduction.clone(),
            rows: Arc::clone(rows),
            cpu: OnceLock::new(),
        }
    }

    fn cpu(&self) -> &Result<CertificateRounds, String> {
        self.cpu.get_or_init(|| {
            let reduction = &self.reduction;
            let certificate = reduction.certificate();
            CertificateTables::new(reduction, &self.rows)
                .and_then(|tables| {
                    CertificateRounds::new(
                        tables,
                        reduction.shape().relation(),
                        certificate.tau(),
                        certificate.live(),
                    )
                })
                .map_err(|error| error.to_string())
        })
    }

    fn cpu_mut(&mut self) -> Result<&mut CertificateRounds, SumcheckError<F128>> {
        let _ = self.cpu();
        self.cpu
            .get_mut()
            .ok_or(SumcheckError::MissingEvaluationSource {
                kind: "record check",
            })?
            .as_mut()
            .map_err(|error| SumcheckError::backend(super::failure(error.as_str())))
    }
}

impl ProveRounds<F128> for RecordCheck {
    fn num_rounds(&self) -> usize {
        self.degrees().len()
    }

    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        self.cpu_mut()?.prove_round(bind, round, previous_claim)
    }

    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        self.cpu_mut()?.finish_rounds(bind)
    }
}

impl HostedProver for RecordCheck {
    fn absorbs_input(&self) -> bool {
        false
    }

    fn device_spec(&self) -> Option<HostedDeviceSpec<'_>> {
        Some(HostedDeviceSpec::RecordCheck(RecordCheckSpec {
            reduction: &self.reduction,
            rows: &self.rows,
        }))
    }

    fn degrees(&self) -> &[usize] {
        self.reduction.degrees()
    }

    fn input_claim(&self) -> F128 {
        self.reduction.input_claim()
    }

    fn output_claims(&self) -> Result<Vec<F128>, SumcheckError<F128>> {
        self.cpu()
            .as_ref()
            .map(CertificateRounds::read_values)
            .map_err(|error| SumcheckError::backend(super::failure(error.as_str())))
    }
}

#[cfg(all(test, not(target_os = "zkvm")))]
mod device_tests {
    use super::*;
    use crate::prover::backend::{
        DeviceCompletion, DeviceMemberTerminal, DevicePrefixExit, PublishHosted,
    };
    use crate::state::Host;
    use jolt_field::Zero;
    use std::error::Error;

    // keep: (d) reference folds from the borrowed gather recipe, followed by device publication.
    #[test]
    fn gather_descriptor_matches_rounds_exit_and_publication() -> Result<(), Box<dyn Error>> {
        let tables: Vec<_> = [31, 47]
            .into_iter()
            .map(|seed| {
                std::array::from_fn(|column| {
                    (0..64)
                        .map(|row| F128::from_raw(((seed + row * 17 + column * 23) as u128).pow(3)))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        let input = tables
            .iter()
            .map(|[a, b]| a.iter().zip(b).map(|(&a, &b)| a * b).sum::<F128>())
            .sum();
        let mut cpu = BridgeMember::gather(tables.clone(), input)?.with_shares(vec![0..1, 1..2]);
        let device = BridgeMember::gather(tables, input)?.with_shares(vec![0..1, 1..2]);
        let Some(HostedDeviceSpec::BridgeGather(spec)) = device.device_spec() else {
            return Err("missing gather descriptor".into());
        };
        let mut factors = spec.pairs.to_vec();
        let coefficients = spec.coefficients;
        let point: Vec<_> = (71..77).map(F128::from_raw).collect();
        let mut claim = input;
        let mut bind = None;
        for (round, &challenge) in point.iter().enumerate() {
            let mut expected = [F128::zero(); 3];
            for ([a, b], &coefficient) in factors.iter().zip(coefficients) {
                for (&[a0, a1], &[b0, b1]) in a.as_chunks::<2>().0.iter().zip(b.as_chunks::<2>().0)
                {
                    let da = a0 + a1;
                    let db = b0 + b1;
                    expected[0] += coefficient * a0 * b0;
                    expected[1] += coefficient * (a0 * db + da * b0);
                    expected[2] += coefficient * da * db;
                }
            }
            let polynomial = cpu.prove_round(bind, round, claim)?;
            assert_eq!(polynomial.coefficients(), &expected);
            claim = polynomial.evaluate(challenge);
            bind = Some(challenge);
            for table in factors.iter_mut().flatten() {
                *table = table
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&[lo, hi]| lo + challenge * (lo + hi))
                    .collect();
            }
        }
        let endpoints = factors.iter().map(|pair| pair[0][0] * pair[1][0]);
        let shares = spec
            .exit_shares
            .iter()
            .map(|range| {
                endpoints
                    .clone()
                    .skip(range.start)
                    .take(range.len())
                    .sum::<F128>()
            })
            .collect::<Vec<_>>();
        assert_eq!(cpu.exit_share(&point)?, shares);
        assert_eq!(claim, shares.iter().copied().sum());
        let last = bind.ok_or("empty fixture point")?;
        cpu.finish_rounds(last)?;
        let claims = cpu.output_claims()?;
        let coefficient = F128::from_raw(91);
        let exit_fields = shares
            .iter()
            .map(|share| coefficient * *share)
            .collect::<Vec<_>>();
        let exit = DevicePrefixExit {
            native_claim: F128::from_raw(99),
            fields: &exit_fields,
        };
        let published = PublishHosted::from_device(
            Host::Slots,
            vec![Box::new(device)],
            &point,
            vec![DeviceMemberTerminal {
                coefficient,
                final_claim: claim,
                output_claims: claims.clone(),
                completion: DeviceCompletion::Wire,
            }],
            Some(&exit),
        )?;
        let [outcome] = published.outcomes.as_slice() else {
            return Err("expected one outcome".into());
        };
        assert_eq!(outcome.point, point);
        assert_eq!(outcome.final_claim, claim);
        assert_eq!(outcome.output_claims, claims);
        assert_eq!(outcome.exit_claim, Some(exit.native_claim));
        assert_eq!(outcome.exit_fields, exit_fields);
        Ok(())
    }
}
