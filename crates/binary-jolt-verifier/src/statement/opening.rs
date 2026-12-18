//! The opening a checked statement selects for its trace commitment.

use super::*;
use crate::whir::params::TraceOpening;

impl<S: BitsCommitmentScheme> CheckedInputs<'_, S> {
    /// Static dimensions validated by a committed program key.
    pub fn static_geometry(&self) -> Option<StaticGeometry> {
        self.preprocessing.key().map(|key| key.metadata().geometry)
    }

    /// The opening the trace commitment serves, which fixes its commit samples:
    /// committed mode exactly when a program key supplies static geometry.
    pub fn trace_opening(&self) -> TraceOpening {
        TraceOpening::for_statement(self.static_geometry(), self.exponent_levels())
    }
}

impl TraceOpening {
    pub(crate) fn for_statement(statics: Option<StaticGeometry>, levels: Option<&Levels>) -> Self {
        // Only nonterminal BitZ levels contribute tables to the auxiliary root.
        if statics.is_none() && levels.is_some_and(|chain| chain.len() > 1) {
            Self::BeforeAuxiliary
        } else {
            Self::new(statics)
        }
    }
}
