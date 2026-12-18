//! Protocol tests whose fixtures write crate-private `BinaryJoltWitness` fields, read the shared
//! final-RAM handle, or build the witness as a struct literal.
#[expect(
    dead_code,
    reason = "shared machine helpers serve the complete protocol corpus"
)]
#[path = "../../tests/support/mod.rs"]
pub(crate) mod support;
pub(crate) use support::{asm, interp};

#[cfg(feature = "test-utils")]
#[expect(
    dead_code,
    clippy::unwrap_used,
    reason = "the shared guest builders use valid test geometry across multiple binaries"
)]
#[path = "../../tests/support/binary_multiply.rs"]
pub(crate) mod binary_fixture;

#[expect(
    dead_code,
    clippy::unwrap_used,
    reason = "shared Xbigint fixtures include other guest programs and assume valid inputs"
)]
#[path = "../../tests/support/bigint_fixture.rs"]
pub(crate) mod bigint_fixture;

mod final_pc;
mod optimized;
mod read_checking;
mod tamper;
mod witness;
