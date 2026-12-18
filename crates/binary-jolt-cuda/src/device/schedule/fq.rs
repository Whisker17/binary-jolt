use binary_jolt_integer::{ProofPrime, Residue};
use binary_jolt_transcript::schedule::{
    EndState, Failure, FieldSource, Op, Output, Run, RunRecords, Values,
};
use binary_jolt_verifier::transcript::PreparedTranscript;
use jolt_field::F128;
use jolt_transcript::{FieldTranscript, RuntimePrimeChallenge, Transcript};

use super::{ScheduleError, SchedulePlan};

impl SchedulePlan {
    /// Replays a device Fq receipt on the native lane. The caller supplies the
    /// proof's rounds (including the independently reconstructed omitted
    /// terms) and checked computed values in schedule order. The BitZ
    /// verifier separately checks the relation and its opening claims.
    ///
    /// Call under the proof's modulus lease. A mismatch invalidates the
    /// run and the transcript must be discarded.
    pub fn replay_fq<'q>(
        &self,
        transcript: &mut impl PreparedTranscript,
        fq: &ProofPrime<'q>,
        values: &Values,
        expected: &RunRecords,
        run: &Run,
        mut output: Option<&mut Output>,
    ) -> Result<(), ScheduleError> {
        let q = fq.modulus().value();
        if self.fq.as_ref() != Some(fq.modulus()) || Residue::<'q>::modulus() != q {
            return Err(ScheduleError::at(0, Failure::Challenge));
        }
        let transcript = transcript.integer_prover_transcript();
        let start = EndState::capture(transcript).map_err(|kind| ScheduleError::at(0, kind))?;
        let mut data = self.input(&start, values)?;
        let mut rounds = run.records.rounds.as_slice();
        let mut expected_rounds = expected.rounds.as_slice();
        let mut computed = run.records.computed.as_slice();
        let mut expected_computed = expected.computed.as_slice();
        let mut squeezed = run.records.squeezed.as_slice();
        let mut nonces = run.records.nonces.as_slice();
        let mut digests = run.records.digests.as_slice();
        let mut words = run.records.words.as_slice();

        for (i, (op, cmd)) in self.schedule.ops().iter().zip(&self.commands).enumerate() {
            let mut replay = || -> Result<(), Failure> {
                let start = cmd.a as usize;
                let len = cmd.b as usize;
                match *op {
                    Op::Label(label) => transcript.append(label),
                    Op::AbsorbWord(word) => {
                        compare(records(&mut words, 1)?, &[word], Failure::FramingWord)?;
                        transcript.append(&word);
                    }
                    Op::Absorb { source, .. } => {
                        let fields = &mut data[start..start + len];
                        if source == FieldSource::Computed {
                            let proof = records(&mut expected_computed, len)?;
                            compare(records(&mut computed, len)?, proof, Failure::ComputedValue)?;
                            fields.copy_from_slice(proof);
                        }
                        canonical(fields, q, Failure::ComputedValue)?;
                        if let (FieldSource::Computed, Some(out)) = (source, output.as_deref_mut())
                        {
                            out.fields("integer.piop.terminals", fields);
                        }
                        transcript.append_values(fields);
                    }
                    Op::AbsorbRound { .. } => {
                        let [round] = records(&mut expected_rounds, 1)? else {
                            return Err(Failure::MissingRecord);
                        };
                        if round.compressed.len() != len {
                            return Err(Failure::RoundWidth);
                        }
                        compare(
                            records(&mut rounds, 1)?,
                            std::slice::from_ref(round),
                            Failure::RoundFields,
                        )?;
                        canonical(&round.compressed, q, Failure::RoundFields)?;
                        canonical(&[round.omitted], q, Failure::RoundFields)?;
                        if let Some(out) = output.as_deref_mut() {
                            out.fields("integer.piop.round", &round.compressed);
                        }
                        transcript.append_values(&round.compressed);
                    }
                    Op::AbsorbDigest { digest } => {
                        let expected_digest = values.read_digest(digest)?;
                        compare(
                            records(&mut digests, 1)?,
                            &[expected_digest],
                            Failure::Digest,
                        )?;
                        transcript.append(&expected_digest);
                    }
                    Op::Grind { bits, .. } => {
                        let [nonce] = records(&mut nonces, 1)? else {
                            return Err(Failure::MissingRecord);
                        };
                        transcript
                            .check_submitted_public_grind(bits, *nonce)
                            .map_err(|_| Failure::Nonce)?;
                        if let (Some(out), Some(word)) = (output.as_deref_mut(), nonce) {
                            out.append("integer.piop", "nonce", &word.to_le_bytes());
                        }
                    }
                    Op::Squeeze { .. } => {
                        let draws: Vec<Residue<'q>> = transcript
                            .challenge_vector(len)
                            .map_err(|_| Failure::Challenge)?;
                        let actual = records(&mut squeezed, len)?;
                        if !actual
                            .iter()
                            .zip(draws)
                            .all(|(raw, draw)| raw.to_raw() == fq.to_canonical(draw))
                        {
                            return Err(Failure::Squeeze);
                        }
                        data[start..start + len].copy_from_slice(actual);
                    }
                    _ => return Err(Failure::Sink),
                }
                Ok(())
            };
            replay().map_err(|kind| ScheduleError::at(i, kind))?;
        }

        let end = self.schedule.ops().len();
        if [
            rounds.len(),
            expected_rounds.len(),
            computed.len(),
            expected_computed.len(),
            squeezed.len(),
            nonces.len(),
            digests.len(),
            words.len(),
        ]
        .into_iter()
        .any(|len| len != 0)
        {
            return Err(ScheduleError::at(end, Failure::ExtraRecord));
        }
        let state = EndState::capture(transcript).map_err(|kind| ScheduleError::at(end, kind))?;
        compare(&state, &run.end_state, Failure::EndState)
            .map_err(|kind| ScheduleError::at(end, kind))
    }
}

fn records<'a, T>(remaining: &mut &'a [T], count: usize) -> Result<&'a [T], Failure> {
    let (taken, rest) = remaining
        .split_at_checked(count)
        .ok_or(Failure::MissingRecord)?;
    *remaining = rest;
    Ok(taken)
}

fn compare<T: PartialEq + ?Sized>(actual: &T, expected: &T, kind: Failure) -> Result<(), Failure> {
    if actual == expected {
        Ok(())
    } else {
        Err(kind)
    }
}

fn canonical(fields: &[F128], q: u128, kind: Failure) -> Result<(), Failure> {
    if fields.iter().all(|value| value.to_raw() < q) {
        Ok(())
    } else {
        Err(kind)
    }
}

#[cfg(test)]
#[path = "fq_tests.rs"]
mod tests;
