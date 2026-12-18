//! Degree-two masked advice reduction through the shared dense-pair kernel.

use binary_jolt_arith::{LOG_ROW_WORDS, ROW_WORDS};
use binary_jolt_kernels::pair_sum::PairSumCore;
use binary_jolt_transcript::{schedule::Output, sumcheck::append_scheduled_round};
use binary_jolt_verifier::advice::reduction::{
    aligned_variables, finish, instance, validate_points, AdviceReductionError,
    AdviceReductionProof,
};
use binary_jolt_verifier::advice::AdviceRegion;
use binary_jolt_verifier::points::{eq_index, equality_table, WordLift};
use binary_jolt_verifier::public::bytecode::packed_columns;
use binary_jolt_verifier::stages::reduce::cycles::columns::ColumnsClaim;
use jolt_field::{Zero, F128};
use jolt_sumcheck::{
    grind_round, prove_single, prove_single_with, ProverRoundChannel, SumcheckError,
};
use jolt_transcript::{FieldTranscript, ProverTranscript};

pub fn prove<T: FieldTranscript<F128> + ProverTranscript>(
    region: &AdviceRegion,
    rows: &[[u64; ROW_WORDS]],
    address: &[F128],
    bit: &[F128],
    transcript: &mut T,
) -> Result<(AdviceReductionProof, ColumnsClaim), AdviceReductionError> {
    let (mut kernel, evaluation) = prepare(region, rows, address, bit)?;
    let (rounds, reduction) = prove_single(&mut kernel, &instance(region, evaluation), transcript)?;
    let row_point = reduction
        .challenges
        .get(LOG_ROW_WORDS..)
        .ok_or(AdviceReductionError::Claim)?;
    let columns = packed_columns(rows, row_point)?;
    let claim = finish(
        region,
        address,
        bit,
        &reduction.challenges,
        reduction.output_claim,
        &columns,
        transcript,
    )?;
    Ok((
        AdviceReductionProof {
            evaluation,
            rounds,
            columns,
        },
        claim,
    ))
}

fn prepare(
    region: &AdviceRegion,
    rows: &[[u64; ROW_WORDS]],
    address: &[F128],
    bit: &[F128],
) -> Result<(PairSumCore, F128), AdviceReductionError> {
    validate_points(region, address, bit)?;
    let variables = usize::from(region.log_words());
    let length = 1_usize
        .checked_shl(variables as u32)
        .ok_or(AdviceReductionError::Claim)?;
    if rows.len().checked_mul(ROW_WORDS) != Some(length) {
        return Err(AdviceReductionError::Claim);
    }
    let d = aligned_variables(region);
    let (low, high) = address
        .split_at_checked(d)
        .ok_or(AdviceReductionError::Claim)?;
    let high = eq_index(high, (region.start_word() >> d) as usize)?;
    let mut weights = equality_table(low)?;
    weights.resize(length, F128::zero());
    let full_words =
        usize::try_from(region.byte_length() / 8).map_err(|_| AdviceReductionError::Claim)?;
    for (index, weight) in weights.iter_mut().enumerate() {
        *weight = if index < full_words {
            *weight * high
        } else {
            F128::zero()
        };
    }
    let lift = WordLift::new_for_words(bit, length)?;
    let words: Vec<_> = rows
        .iter()
        .flatten()
        .map(|&word| lift.evaluate(word))
        .collect();
    let mut evaluation = weights
        .iter()
        .zip(&words)
        .map(|(&a, &b)| a * b)
        .sum::<F128>();
    let mut pairs = vec![(weights, words)];
    let partial_bits = (region.byte_length() % 8 * 8) as u32;
    if partial_bits != 0 {
        let mask = (1_u64 << partial_bits) - 1;
        let mut weights = vec![F128::zero(); length];
        let weight = eq_index(address, (region.start_word() + full_words as u64) as usize)?;
        *weights
            .get_mut(full_words)
            .ok_or(AdviceReductionError::Claim)? = weight;
        let words: Vec<_> = rows
            .iter()
            .flatten()
            .map(|&word| lift.evaluate(word & mask))
            .collect();
        evaluation += weight
            * words
                .get(full_words)
                .copied()
                .ok_or(AdviceReductionError::Claim)?;
        pairs.push((weights, words));
    }
    let kernel = PairSumCore::new(pairs).map_err(SumcheckError::backend)?;
    Ok((kernel, evaluation))
}

pub fn prove_stream<T: FieldTranscript<F128> + ProverTranscript>(
    region: &AdviceRegion,
    rows: &[[u64; ROW_WORDS]],
    address: &[F128],
    bit: &[F128],
    transcript: &mut T,
    wire: &mut Output,
) -> Result<(F128, ColumnsClaim), AdviceReductionError> {
    let (mut kernel, evaluation) = prepare(region, rows, address, bit)?;
    let reduction = prove_single_with(
        &mut kernel,
        &instance(region, evaluation),
        &mut AdviceChannel {
            transcript,
            wire,
            nonces: Vec::new(),
        },
    )?;
    let row_point = reduction
        .challenges
        .get(LOG_ROW_WORDS..)
        .ok_or(AdviceReductionError::Claim)?;
    let columns = packed_columns(rows, row_point)?;
    wire.fields("advice.columns", &columns);
    let claim = finish(
        region,
        address,
        bit,
        &reduction.challenges,
        reduction.output_claim,
        &columns,
        transcript,
    )?;
    Ok((evaluation, claim))
}

struct AdviceChannel<'a, T> {
    transcript: &'a mut T,
    wire: &'a mut Output,
    nonces: Vec<u64>,
}

impl<T: FieldTranscript<F128> + ProverTranscript> ProverRoundChannel<F128>
    for AdviceChannel<'_, T>
{
    type Error = SumcheckError<F128>;

    fn bind_input_claim(&mut self, claim: &F128) -> Result<(), Self::Error> {
        self.wire.fields("advice.evaluation", &[*claim]);
        self.transcript.append(claim);
        Ok(())
    }

    fn send_round(&mut self, _: usize, wire: &[F128]) -> Result<(), Self::Error> {
        self.wire.fields("advice.round", wire);
        append_scheduled_round(self.transcript, wire);
        Ok(())
    }

    fn round_challenge(&mut self, round: usize, degree: usize) -> Result<F128, Self::Error> {
        self.nonces.clear();
        grind_round::<F128, _>(degree, round, &mut self.nonces, self.transcript)?;
        if let Some(nonce) = self.nonces.first() {
            self.wire
                .append("advice.round", "nonce", &nonce.to_le_bytes());
        }
        Ok(self.transcript.challenge()?)
    }
}

#[cfg(all(test, feature = "test-utils"))]
mod tests {
    use super::*;
    use binary_jolt_verifier::{
        advice::reduction::verify_stream,
        proof::stream::{ProofChannel, Stream},
        transcript::recorded_fixture,
    };

    // keep: (d) A nonzero Genesis reduction binds its input, grinds, and columns in verifier order.
    #[test]
    #[expect(clippy::unwrap_used, reason = "small admitted Genesis geometry")]
    fn genesis_stream_replays_prover_events() {
        let region = AdviceRegion::opening_domain().next().unwrap();
        let rows = vec![[0x8137; ROW_WORDS]; 1 << region.geometry().log_rows];
        let address = vec![F128::from_raw(3); usize::from(region.log_words())];
        let bit = [F128::from_raw(5); 6];
        let mut prover = recorded_fixture(b"genesis-replay");
        let mut wire = Output::default();
        let expected =
            prove_stream(&region, &rows, &address, &bit, &mut prover, &mut wire).unwrap();
        let bytes = wire.into_bytes();
        let mut channel = ProofChannel {
            stream: Stream::new(&bytes, 72),
            transcript: recorded_fixture(b"genesis-replay"),
        };
        assert_eq!(
            verify_stream(&region, &address, &bit, &mut channel).unwrap(),
            expected
        );
        channel.stream.finish().unwrap();
        assert_eq!(channel.transcript.events(), prover.events());
    }
}
