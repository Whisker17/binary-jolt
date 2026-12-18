//! The port part of the router prefix exit. The cycle join takes the residual
//! with the old-word contribution and each provider's increment removed.

use crate::error::ProofDecodeError;
use jolt_field::F128;

#[cfg(test)]
mod tests;

/// A virtual old-word claim can require memory without a post-state target.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExitShape {
    pub memory: bool,
    pub increments: usize,
}
impl From<usize> for ExitShape {
    fn from(increments: usize) -> Self {
        Self {
            memory: increments != 0,
            increments,
        }
    }
}

/// The memory target and one increment target per post-state provider.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PortExit {
    pub memory: Option<F128>,
    /// Ported Xbigint classes in class order, then Keccak short and sponge if present.
    pub deltas: Vec<F128>,
}

/// Field count after `c_native`: `c_mem` and one increment per provider.
pub(crate) fn field_count(providers: usize) -> usize {
    usize::from(providers > 0) + providers
}

/// Reads `c_mem` and the increments in provider order.
#[cfg(test)]
pub(crate) fn read_exit(
    providers: usize,
    read: impl FnOnce(usize) -> Result<Vec<F128>, ProofDecodeError>,
) -> Result<PortExit, ProofDecodeError> {
    PortExit::from_fields(providers, read(field_count(providers))?)
}

impl PortExit {
    pub fn from_fields(
        providers: impl Into<ExitShape>,
        fields: Vec<F128>,
    ) -> Result<Self, ProofDecodeError> {
        let mut fields = fields.into_iter();
        let exit = Self {
            memory: fields.next(),
            deltas: fields.collect(),
        };
        exit.check_shape(providers.into())?;
        Ok(exit)
    }

    #[cfg(test)]
    pub(crate) fn check(&self, providers: usize) -> Result<(), ProofDecodeError> {
        self.check_shape(providers.into())
    }
    fn check_shape(&self, shape: ExitShape) -> Result<(), ProofDecodeError> {
        if self.memory.is_some() != shape.memory
            || self.deltas.len() != shape.increments
            || (!shape.memory && shape.increments != 0)
        {
            return Err(ProofDecodeError::ProofShape);
        }
        Ok(())
    }

    /// The fields absorbed after `c_native`, in order: `c_mem`, then the increments.
    #[cfg(test)]
    pub(crate) fn port_exit_fields(&self) -> Vec<F128> {
        self.memory
            .into_iter()
            .chain(self.deltas.iter().copied())
            .collect()
    }

    /// The cycle join's input, `c_trace = c_gather + c_mem + Σ_P c_{Δ,P}`.
    pub(crate) fn trace(&self, gather: F128) -> F128 {
        self.memory
            .into_iter()
            .chain(self.deltas.iter().copied())
            .fold(gather, |trace, part| trace + part)
    }
}
