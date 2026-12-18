//! The Xbigint class counts of port mode: a port-mode
//! class's coverage output is `count_c = Σ_g live(g) Φ_{r_3}(g)`, which joins
//! the shared advice coverage equation instead of the bytecode lane.

use super::{failure, BigintCycleValues};
use crate::bitz::bigint::{BigintClassPlacement, BigintPlacement};
use jolt_field::F128;
use jolt_verifier::VerifierError;

/// Advice and Imm both push to the call cycle.
pub fn pushed_offsets(class: &BigintClassPlacement) -> Result<usize, VerifierError> {
    class
        .ports()
        .map(|_| 1)
        .ok_or_else(|| failure("bigint call requires port tiles"))
}

impl BigintCycleValues {
    /// `Σ_c count_c` over the port-mode classes, the bridge's term of
    /// the advice coverage equation in `check_port_advice_coverage`.
    pub fn class_counts(&self, placement: &BigintPlacement) -> F128 {
        (placement.classes().iter().zip(&self.coverage))
            .filter(|(class, _)| class.ports().is_some())
            .map(|(_, &count)| count)
            .sum()
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "test fixtures use checked valid geometry"
)]
mod tests;
