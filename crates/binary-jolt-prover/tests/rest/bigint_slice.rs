//! Shared Xbigint inputs for wire vectors and the regeneration suite.
#![expect(clippy::unwrap_used, reason = "fixed fixture and registered inputs")]

use crate::{asm, bitz::fixture as binary_fixture};

#[expect(dead_code, reason = "the e2e suite uses the other Xbigint guests")]
#[path = "../support/bigint_fixture.rs"]
mod fixture;
#[path = "../e2e/bigint_slice/gates.rs"]
mod gates;

pub(super) use gates::{bigint_gate_inputs, bigint_with_m_gate_inputs};
