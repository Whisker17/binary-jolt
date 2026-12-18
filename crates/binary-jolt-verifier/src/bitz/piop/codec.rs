use super::{IntegerLayout, PiopProof};
use crate::bitz::proof::wire::Reader;
use crate::error::ProofDecodeError;

impl PiopProof {
    pub(crate) fn read_prefix(
        bytes: &[u8],
        layout: &IntegerLayout,
        bound: u128,
    ) -> Result<(Self, usize), ProofDecodeError> {
        let mut reader = Reader::new(bytes);
        let proof = Self::read(&mut reader, layout)?;
        let length = reader.position();
        proof.check_bound(bound)?;
        Ok((proof, length))
    }

    pub(crate) fn check_bound(&self, bound: u128) -> Result<(), ProofDecodeError> {
        let rounds = self.outer.rounds.iter().chain(&self.inner.rounds).flatten();
        if rounds
            .chain(&self.claims)
            .chain(std::iter::once(&self.value))
            .any(|&value| value >= bound)
        {
            return Err(ProofDecodeError::ProofShape);
        }
        Ok(())
    }
}
