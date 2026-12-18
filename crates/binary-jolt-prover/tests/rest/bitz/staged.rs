//! The module path that the regeneration scripts and the proof selections name.
pub(crate) mod continuations;
pub(crate) mod determinism;

pub(crate) mod default {
    pub(crate) use super::super::support::population::default_gate_fixture;
}
