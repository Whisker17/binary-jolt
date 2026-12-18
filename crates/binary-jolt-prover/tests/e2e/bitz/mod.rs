//! Integer proofs end to end: the staged prover, its BitZ components and their rejections.
use crate::{certify::certify, fixture};

mod admission;
mod auxiliary;
mod continuations;
mod envelope;
mod exponent;
mod guests;
mod hosting;
mod keccak_tamper;
mod masks;
mod mixed;
mod oracle;
mod pinned;
mod piop;
mod registration;
mod replay;
mod structural;
#[path = "../../support/bitz/mod.rs"]
pub(super) mod support;
mod tamper;
#[path = "../../support/tamper_matrix.rs"]
mod tamper_matrix;
