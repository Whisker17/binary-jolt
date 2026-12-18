//! The opening's closing tail: the final values and the closing rounds.

#[cfg(feature = "test-utils")]
use super::fault::HostClosingWork;
use crate::commit::power;
use crate::rounds::RoundState;
use binary_jolt_verifier::whir::{
    error::{WhirError, WhirPart},
    params::Schedule,
};
use jolt_field::F128;

pub(super) struct TailExport {
    len: usize,
}

impl TailExport {
    pub(super) fn new(schedule: &Schedule) -> Result<Self, WhirError> {
        Ok(Self {
            len: power(WhirPart::FinalValues, schedule.res())?,
        })
    }

    pub(super) fn check(&self, dense: &RoundState) -> Result<(), WhirError> {
        for (part, actual) in [
            (WhirPart::FinalValues, dense.message.len()),
            (WhirPart::LaneValues, dense.weight.len()),
        ] {
            if actual != self.len {
                return Err(WhirError::Shape {
                    part,
                    expected: self.len,
                    actual,
                });
            }
        }
        Ok(())
    }
}

pub(super) fn coefficients(dense: &RoundState) -> Result<[F128; 2], WhirError> {
    #[cfg(feature = "test-utils")]
    HostClosingWork::coefficients(dense.message.len());
    dense.coefficients()
}

pub(super) fn fold(dense: &mut RoundState, challenge: F128) -> Result<(), WhirError> {
    #[cfg(feature = "test-utils")]
    HostClosingWork::fold(dense.message.len());
    dense.fold(challenge, false)
}
