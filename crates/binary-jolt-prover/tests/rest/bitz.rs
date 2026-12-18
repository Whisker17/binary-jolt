//! The frozen integer proofs and the fixtures that other `rest` suites replay.
//! `e2e::bitz` holds the remaining integer tests.
#![cfg(feature = "test-utils")]
#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    reason = "fixture failures and typed verifier rejections fail the test"
)]

use crate::{asm, continuations::certify};

#[expect(dead_code, reason = "the e2e suite uses the remaining binary guests")]
#[path = "../support/binary_multiply.rs"]
pub(super) mod fixture;

pub(super) mod staged;
#[expect(dead_code, reason = "the e2e suite uses the remaining helpers")]
#[path = "../support/bitz/mod.rs"]
pub(super) mod support;
