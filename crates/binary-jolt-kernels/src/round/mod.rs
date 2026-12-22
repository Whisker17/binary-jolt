//! Round messages use monomial coefficients from distinct binary-field nodes and a leading coefficient.
//! [`RoundEngine`] owns the round lifecycle of the members migrated onto it.

mod cpu;
mod dense_product;
mod engine;
pub mod eq;
mod nodes;
pub mod outer;
pub(crate) mod pairs;
mod product;
pub mod query;
pub mod recipe;
#[cfg(test)]
mod recipe_tests;
mod scope;

pub use cpu::DenseBankLayout;
pub(crate) use cpu::{bind_reduce, bind_sum, merge, residual_block, residual_pair, terminal};
pub use dense_product::{DenseProducts, ProductError, ProductNodeView, ProductTerm};
pub(crate) use engine::sealed;
pub use engine::{
    CallAuthority, ConstructCall, Member, RoundBackend, RoundCall, RoundEngine, Step, TerminalCall,
};
pub use nodes::{coefficients_from_nodes, eval_at_node};
pub use pairs::{bind_pair, fold_adjacent, pair_sums};
pub use product::{linear_at_nodes, multiply_linear, quadratic, quadratic_at_nodes, BinaryField};
pub use scope::{visit_scope_causes, RoundScopeError};

use crate::error::BinaryJoltKernelError;
use jolt_field::Field;
use jolt_kernel_algorithms::TableError;
use jolt_kernels::SumcheckKernelError;
use jolt_sumcheck::SumcheckError;
use thiserror::Error;

/// Invalid round interpolation or equality geometry, or terminal values
/// requested before a [`RoundEngine`] finished.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum RoundError {
    #[error(transparent)]
    Table(#[from] TableError),
    #[error("degree {degree} is outside 2..=9")]
    Degree { degree: usize },
    #[error("expected {expected} node values, got {actual}")]
    Nodes { expected: usize, actual: usize },
    #[error("split equality requires a nonempty point")]
    EmptyPoint,
    #[error("terminal values requested with {remaining} variables unbound")]
    NotFullyBound { remaining: usize },
    #[error("every member identity has been issued")]
    IdentitiesExhausted,
    #[error("split equality has no unbound variable")]
    EqFinished,
}

/// Unfinished terminal access stays the scheduler's typed `NotFullyBound`;
/// every other round failure is a backend source.
impl<F: Field> From<RoundError> for SumcheckKernelError<F> {
    fn from(error: RoundError) -> Self {
        match error {
            RoundError::NotFullyBound { remaining } => Self::NotFullyBound { remaining },
            error => BinaryJoltKernelError::from(error).into(),
        }
    }
}

/// Inside a sumcheck backend a round failure is that backend's error.
impl<F: Field> From<RoundError> for SumcheckError<F> {
    fn from(error: RoundError) -> Self {
        BinaryJoltKernelError::from(error).into()
    }
}
