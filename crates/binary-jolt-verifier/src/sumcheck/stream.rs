//! Native compressed rounds in challenge order. The admitted degrees fix every span.

use super::*;
use crate::{
    bitz::bridge::ports::prefix::{ExitShape, PortExit},
    error::BinaryJoltVerifierError,
    grinding::GrindBits,
    proof::stream::{Channel, Source},
    stages::{append_output_values, hosted::PrefixExit},
};
use jolt_verifier::VerifierError;

type Read<T> = Result<T, BinaryJoltVerifierError>;

/// The single exit of all router prefix members, and the continued native claim.
pub struct SlotReduction {
    pub point: Vec<F128>,
    pub value: F128,
    pub residual: F128,
    pub exit: F128,
    pub port_exit: PortExit,
}

struct Reduction {
    point: Vec<F128>,
    claim: F128,
    coefficients: Vec<F128>,
}

impl Reduction {
    fn new(rounds: usize, claim: F128) -> Read<Self> {
        let mut point = Vec::new();
        point
            .try_reserve_exact(rounds)
            .map_err(|_| ProofDecodeError::Length)?;
        Ok(Self {
            point,
            claim,
            coefficients: Vec::new(),
        })
    }
}

impl<'a, S: Source<'a>, T: FieldTranscript<F128>> Channel<'a, S, T> {
    pub fn reduce_rounds(
        &mut self,
        stage: &str,
        degrees: &DegreeSchedule,
        claimed_sum: F128,
    ) -> Read<EvaluationClaim<F128>> {
        let mut state = Reduction::new(degrees.num_rounds(), claimed_sum)?;
        self.reduce_window(stage, &mut state, degrees.degrees())?;
        Ok(EvaluationClaim::new(state.point, state.claim))
    }

    /// `providers` counts the occupied Bigint and Keccak port providers together.
    pub fn reduce_prefix(
        &mut self,
        stage: &str,
        schedule: &PrefixExit,
        claimed_sum: F128,
        providers: impl Into<ExitShape>,
    ) -> Read<SlotReduction> {
        let mut state = Reduction::new(schedule.degrees().len(), claimed_sum)?;
        let (head, tail) = schedule
            .degrees()
            .split_at_checked(schedule.exit())
            .ok_or(ProofDecodeError::ProofShape)?;
        self.reduce_window(stage, &mut state, head.iter().copied())?;

        let [exit] = self.stream.values()?;
        self.transcript.append(&exit);
        let residual = state.claim - exit;
        let providers = providers.into();
        let port_exit = if !providers.memory {
            PortExit::default()
        } else {
            let [memory] = self.stream.values()?;
            self.transcript.append(&memory);
            let deltas = self.stream.vector(providers.increments)?;
            append_output_values(&mut self.transcript, &deltas);
            PortExit {
                memory: Some(memory),
                deltas,
            }
        };
        state.claim = exit;
        self.reduce_window(stage, &mut state, tail.iter().copied())?;
        Ok(SlotReduction {
            point: state.point,
            value: state.claim,
            residual,
            exit,
            port_exit,
        })
    }

    fn reduce_window(
        &mut self,
        stage: &str,
        state: &mut Reduction,
        widths: impl Iterator<Item = usize>,
    ) -> Read<()> {
        let error = |source: SumcheckError<F128>| VerifierError::StageClaimSumcheckFailed {
            stage: stage.to_owned(),
            reason: source.to_string(),
        };
        let mut previous = None;
        for width in widths {
            if width == 0 {
                return Err(ProofDecodeError::ProofShape.into());
            }
            let (bits, grind) = match previous {
                Some((last, price)) if last == width => price,
                _ => {
                    let bits = round_pow_bits::<F128, T>(width).map_err(error)?;
                    let grind = if bits == 0 {
                        None
                    } else {
                        Some(
                            GrindBits::new(bits)
                                .ok_or(ProofDecodeError::GrindingDifficulty { bits })?,
                        )
                    };
                    previous = Some((width, (bits, grind)));
                    (bits, grind)
                }
            };
            let (fields, nonce) = self.stream.round(width, grind)?;
            // eval_round_wire needs contiguous F128s even when the source is only word-aligned.
            let coefficients = &mut state.coefficients;
            coefficients.clear();
            coefficients
                .try_reserve_exact(width)
                .map_err(|_| ProofDecodeError::Length)?;
            coefficients.extend(fields.lanes().map(F128::from_raw));
            append_scheduled_round(&mut self.transcript, coefficients);
            self.transcript
                .check_public_grind(bits, nonce.map(u64::from))
                .map_err(|_| {
                    error(SumcheckError::ProofOfWorkRejected {
                        round: state.point.len(),
                    })
                })?;
            let challenge = self
                .transcript
                .challenge()
                .map_err(|source| error(source.into()))?;
            state.claim =
                eval_round_wire(WireFormat::Compressed, coefficients, state.claim, challenge);
            state.point.push(challenge);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
