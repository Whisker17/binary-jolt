//! Packed-bit sum-check kernels over `F128`.
//!
//! Sources share packed lane words, cycle words and digit columns. Cores bind
//! variables from the low index bit upwards and return monomial coefficients.
//! Each constructor and pass checks its input geometry with a typed error.
//! The `test-utils` feature provides seeded traces and a dense summation oracle.

#![deny(unsafe_code)]

pub mod backend;
pub mod chunk_mirror;
pub mod chunk_product;
pub mod column_pass;
pub mod error;
pub mod fold;
pub mod link;
pub mod memory;
pub mod outer;
pub mod packed;
pub mod pair_sum;
pub mod par;
pub mod product_tree;
pub mod ram;
pub mod ram_output;
pub mod reduction;
pub mod registers;
pub mod residency;
pub mod round;
pub mod router;
mod simd;
pub mod source;
pub mod val_evaluation;

pub use error::BinaryJoltKernelError;
pub use registers::{register_claims, RegistersCore, RegistersError};

#[cfg(feature = "test-utils")]
pub mod oracle;
#[cfg(feature = "test-utils")]
pub mod synth;

pub use ram::{RamCore, RamError, RamOptions};
pub use ram_output::{RamOutputCore, RamOutputError};
pub use val_evaluation::{ValEvaluationCore, ValEvaluationError, ValEvaluationMember};
