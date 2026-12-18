//! Count-free endpoint wire grammar for the outer sparse members.

use super::{EndpointValues, SparseGeometry};
use crate::bitz::proof::wire::{write_values, Reader, WireBound};
use crate::error::ProofDecodeError;
use jolt_field::F128;

impl EndpointValues {
    pub fn from_values(&self, values: &[F128]) -> Result<Self, ProofDecodeError> {
        match self {
            Self::Comparison(_) => values.try_into().map(Self::Comparison),
            Self::SignedComparison(_) => values.try_into().map(Self::SignedComparison),
            Self::Decoder(_) => values.try_into().map(Self::Decoder),
        }
        .map_err(|_| ProofDecodeError::ProofShape)
    }
}

impl SparseGeometry {
    pub(crate) fn wire_bound(&self) -> Result<u64, ProofDecodeError> {
        let mut bound = WireBound::default();
        bound.nonces(self.prologue_bits()?, 1)?;
        for member in &self.members {
            bound.fields(member.endpoint.values().len())?;
        }
        Ok(bound.bytes())
    }

    pub(crate) fn read_endpoints(
        &self,
        reader: &mut Reader<'_>,
    ) -> Result<Vec<EndpointValues>, ProofDecodeError> {
        self.members
            .iter()
            .map(|member| {
                let endpoint = &member.endpoint;
                endpoint.from_values(&reader.values(endpoint.values().len())?)
            })
            .collect()
    }

    pub(crate) fn write_endpoints(
        &self,
        out: &mut Vec<u8>,
        endpoints: &[EndpointValues],
    ) -> Result<(), ProofDecodeError> {
        if self.members.len() != endpoints.len() {
            return Err(ProofDecodeError::ProofShape);
        }
        for (member, endpoint) in self.members.iter().zip(endpoints) {
            if std::mem::discriminant(&member.endpoint) != std::mem::discriminant(endpoint) {
                return Err(ProofDecodeError::ProofShape);
            }
            write_values(out, endpoint.values());
        }
        Ok(())
    }
}
