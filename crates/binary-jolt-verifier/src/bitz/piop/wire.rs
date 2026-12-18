//! Each PIOP phase sends its draw nonce, the coefficient pairs with their
//! individual nonces, then the phase's terminal residues.

use super::layout::IntegerLayout;
use super::PiopError;
use crate::{
    bitz::proof::wire::{write_nonce, Reader, WireBound},
    error::ProofDecodeError,
    grinding::policy::BITZ_PRIME_MAX_BITS,
};

/// One sumcheck on the wire: per round, the canonical residues of its two
/// coefficients in the order of `super::rounds`, then that round’s nonce.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SumcheckWire {
    pub rounds: Vec<[u128; 2]>,
    pub pow_nonces: Vec<u64>,
}

/// An integer PIOP proof. Residues cannot leave the lease that brands them, so
/// the proof carries canonical integers, which the verifier decodes under its
/// own lease and rejects at or above q.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PiopProof {
    pub outer_nonce: Option<u64>,
    pub outer: SumcheckWire,
    /// `A_e(rho), B_e(rho), C_e(rho)` for each equation slot `e`.
    pub claims: Vec<u128>,
    pub inner_nonce: Option<u64>,
    pub inner: SumcheckWire,
    /// `u = x(r)`.
    pub value: u128,
}

impl PiopProof {
    pub(crate) fn wire_bound(layout: &IntegerLayout) -> Result<u64, ProofDecodeError> {
        let rounds = layout
            .log_slots()
            .checked_add(layout.log_bits())
            .ok_or(ProofDecodeError::Length)?;
        let mut bound = WireBound::default();
        bound.fields(rounds)?;
        bound.fields(rounds)?;
        bound.nonces(BITZ_PRIME_MAX_BITS, rounds)?;
        bound.nonces(
            BITZ_PRIME_MAX_BITS,
            1 + usize::from(layout.outer_draw_loss() != 0),
        )?;
        bound.fields(
            3usize
                .checked_mul(layout.equation_slots())
                .ok_or(ProofDecodeError::Length)?,
        )?;
        bound.fields(1)?;
        Ok(bound.bytes())
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>, ProofDecodeError> {
        let mut bytes = Vec::new();
        self.write(&mut bytes)?;
        Ok(bytes)
    }

    pub(crate) fn write(&self, bytes: &mut Vec<u8>) -> Result<(), ProofDecodeError> {
        let mut phase = |draw: Option<u64>, sumcheck: &SumcheckWire, terminal: &[u128]| {
            if draw.is_some() {
                write_nonce(bytes, BITZ_PRIME_MAX_BITS, draw)?;
            }
            if sumcheck.rounds.len() != sumcheck.pow_nonces.len() {
                return Err(ProofDecodeError::ProofShape);
            }
            for ([a, b], &nonce) in sumcheck.rounds.iter().zip(&sumcheck.pow_nonces) {
                bytes.extend_from_slice(&a.to_le_bytes());
                bytes.extend_from_slice(&b.to_le_bytes());
                write_nonce(bytes, BITZ_PRIME_MAX_BITS, Some(nonce))?;
            }
            for value in terminal {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            Ok(())
        };
        phase(self.outer_nonce, &self.outer, &self.claims)?;
        phase(self.inner_nonce, &self.inner, &[self.value])
    }

    /// Decodes a proof for `layout`. Each nonce uses its canonical bounded
    /// encoding, with tighter difficulty-dependent bounds applied during replay.
    pub fn from_bytes(bytes: &[u8], layout: &IntegerLayout) -> Result<Self, PiopError> {
        let mut reader = Reader::new(bytes);
        let proof = Self::read(&mut reader, layout).map_err(|_| PiopError::Wire)?;
        reader.finish().map_err(|_| PiopError::Wire)?;
        Ok(proof)
    }

    pub(super) fn read(
        reader: &mut Reader<'_>,
        layout: &IntegerLayout,
    ) -> Result<Self, ProofDecodeError> {
        let read_phase = |reader: &mut Reader<'_>, draw: bool, count: usize| {
            let nonce = if draw {
                reader.nonce(BITZ_PRIME_MAX_BITS)?
            } else {
                None
            };
            let mut wire = SumcheckWire::default();
            for _ in 0..count {
                let mut fields = reader.words(2)?;
                let a = fields.next().ok_or(ProofDecodeError::Truncated)?;
                let b = fields.next().ok_or(ProofDecodeError::Truncated)?;
                let grind = reader
                    .nonce(BITZ_PRIME_MAX_BITS)?
                    .ok_or(ProofDecodeError::ProofShape)?;
                wire.rounds.push([a, b]);
                wire.pow_nonces.push(grind);
            }
            Ok::<_, ProofDecodeError>((nonce, wire))
        };
        let (outer_nonce, outer) =
            read_phase(reader, layout.outer_draw_loss() != 0, layout.log_slots())?;
        let claims = reader.integers(
            3usize
                .checked_mul(layout.equation_slots())
                .ok_or(ProofDecodeError::Length)?,
        )?;
        let (inner_nonce, inner) = read_phase(reader, true, layout.log_bits())?;
        let value = reader.words(1)?.next().ok_or(ProofDecodeError::Truncated)?;
        Ok(Self {
            outer_nonce,
            outer,
            claims,
            inner_nonce,
            inner,
            value,
        })
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test fixtures fail by panicking")]
mod tests {
    use super::*;
    use crate::{bitz::piop::RecordCounts, error::ProofDecodeError};
    use binary_jolt_arith::integer::MOpcode;

    fn layout() -> IntegerLayout {
        let counts: RecordCounts = MOpcode::ALL.map(|opcode| u64::from(opcode == MOpcode::DIV));
        IntegerLayout::new(&counts).unwrap()
    }

    fn proof(layout: &IntegerLayout) -> PiopProof {
        let wire = |rounds: usize, ground: bool| SumcheckWire {
            rounds: (0..rounds as u128).map(|i| [i, i << 100]).collect(),
            pow_nonces: if ground {
                (0..rounds as u64).collect()
            } else {
                vec![]
            },
        };
        PiopProof {
            outer_nonce: (layout.outer_draw_loss() != 0).then_some(7),
            outer: wire(layout.log_slots(), false),
            claims: (0..3 * layout.equation_slots() as u128).collect(),
            inner_nonce: Some(9),
            inner: wire(layout.log_bits(), true),
            value: u128::MAX,
        }
    }

    // keep: (d) Public Bitz proofs round-trip through the planned codec
    #[test]
    fn bytes_round_trip() {
        let layout = layout();
        let proof = proof(&layout);
        assert_eq!(
            PiopProof::from_bytes(&proof.to_bytes().unwrap(), &layout).unwrap(),
            proof
        );
        let mut invalid = proof;
        invalid.inner_nonce = Some(u64::MAX);
        assert_eq!(invalid.to_bytes(), Err(ProofDecodeError::ProofShape));
    }

    // keep: (e) Bitz prefix parsing rejects out-of-range nonces and residues
    #[test]
    fn registered_prefix_rejects_noncanonical_nonces_and_residues() {
        let layout = layout();
        assert_eq!(layout.log_slots(), 0);
        let mut proof = proof(&layout);
        assert_eq!(
            PiopProof::read_prefix(&proof.to_bytes().unwrap(), &layout, u128::MAX),
            Err(ProofDecodeError::ProofShape)
        );

        proof.value = 0;
        let mut bytes = proof.to_bytes().unwrap();
        let length = bytes.len();
        bytes.push(0xa5);
        assert_eq!(
            PiopProof::read_prefix(&bytes, &layout, u128::MAX),
            Ok((proof, length))
        );

        bytes
            .first_chunk_mut::<8>()
            .unwrap()
            .copy_from_slice(&u64::MAX.to_le_bytes());
        assert_eq!(
            PiopProof::read_prefix(&bytes, &layout, u128::MAX),
            Err(ProofDecodeError::ProofShape)
        );
    }

    // keep: (e) Bitz decoding rejects oversized or malformed proofs
    #[test]
    fn rejects_oversized_and_malformed_bytes() {
        let layout = layout();
        let mut proof = proof(&layout);
        proof.outer.pow_nonces = (0..layout.log_slots() as u64).collect();
        proof.inner_nonce = Some(9);
        let longest = proof.to_bytes().unwrap();
        assert_eq!(PiopProof::from_bytes(&longest, &layout).unwrap(), proof);
        let oversized = [longest.as_slice(), &[0]].concat();
        assert_eq!(
            PiopProof::from_bytes(&oversized, &layout),
            Err(PiopError::Wire)
        );

        proof.inner_nonce = None;
        let missing = proof.to_bytes().unwrap();
        assert_eq!(
            PiopProof::from_bytes(&missing, &layout),
            Err(PiopError::Wire)
        );
        let mut flag = longest.clone();
        flag.first_chunk_mut::<8>()
            .unwrap()
            .copy_from_slice(&u64::MAX.to_le_bytes());
        assert_eq!(PiopProof::from_bytes(&flag, &layout), Err(PiopError::Wire));
        let (_, truncated) = longest.split_last().unwrap();
        assert_eq!(
            PiopProof::from_bytes(truncated, &layout),
            Err(PiopError::Wire)
        );
    }
}
