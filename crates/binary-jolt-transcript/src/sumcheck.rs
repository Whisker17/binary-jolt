//! Binary Jolt's scheduled-width sumcheck transcript encoding.

use jolt_field::Field;
use jolt_sumcheck::{DegreeSchedule, MemberDegrees, RoundEncoding, SumcheckError};
use jolt_transcript::{Encoding, PrivateChannel, Transcript};

/// The public degree schedule fixes the length of each compressed coefficient message.
pub const BINARY_ROUND_ENCODING: RoundEncoding = RoundEncoding::ScheduledWidth;

/// Constructs schedules for Binary Jolt's compressed rounds.
pub trait BinaryDegreeSchedule {
    /// Schedules the same degree bound at every round.
    fn binary_uniform(num_rounds: usize, degree: usize) -> Self;

    /// Computes the schedule from the public windows and bounds of the batch members.
    fn binary_batched<F: Field>(
        num_rounds: usize,
        members: impl IntoIterator<Item = MemberDegrees>,
    ) -> Result<Self, SumcheckError<F>>
    where
        Self: Sized;
}

impl BinaryDegreeSchedule for DegreeSchedule {
    fn binary_uniform(num_rounds: usize, degree: usize) -> Self {
        DegreeSchedule::uniform(num_rounds, degree).with_round_encoding(BINARY_ROUND_ENCODING)
    }

    fn binary_batched<F: Field>(
        num_rounds: usize,
        members: impl IntoIterator<Item = MemberDegrees>,
    ) -> Result<Self, SumcheckError<F>> {
        DegreeSchedule::batched(num_rounds, members).map(|schedule| {
            schedule
                .into_compressed_widths()
                .with_round_encoding(BINARY_ROUND_ENCODING)
        })
    }
}

/// Absorbs the compressed coefficients when the verifier already knows their exact width.
pub fn append_scheduled_round<F: Field + Encoding, T: Transcript>(transcript: &mut T, sent: &[F]) {
    transcript.append_private(sent);
}
