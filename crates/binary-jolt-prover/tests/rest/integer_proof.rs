//! Canonical component proofs and staged auxiliary proofs exercise the integer codec.
#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    reason = "fixtures and typed rejection assertions fail by panicking"
)]

use crate::bitz::fixture;

#[path = "../e2e/integer_proof/codec.rs"]
mod codec;
#[expect(
    dead_code,
    reason = "the component codec only reads transmitted fields"
)]
#[path = "../configured/wire.rs"]
pub(super) mod wire;

pub(super) use codec::with_proof;
