//! Batch `reduce.ports` on checked statements
//! with a port plan: the shared late draws, the standalone batch, the tensor
//! claims, the static column point and the post-body wire section.
#![cfg(feature = "test-utils")]
#![expect(non_snake_case)]
#![expect(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    reason = "fixture or verification failures fail the test"
)]

#[expect(
    dead_code,
    reason = "the shared ISA encoder includes unrelated instructions"
)]
#[path = "../../binary-jolt-arith/tests/suite/common/asm.rs"]
mod asm;

#[expect(
    dead_code,
    reason = "the shared fixture also exports scheme and ELF preparation helpers"
)]
#[path = "support/binary_multiply.rs"]
mod fixture;

#[path = "support/segment_replay.rs"]
mod segment_replay;

#[path = "port_batch/batch.rs"]
mod batch;
#[path = "port_batch/columns.rs"]
mod columns;
#[path = "port_batch/key.rs"]
mod key;
#[path = "port_batch/proof_bytes.rs"]
mod proof_bytes;
#[path = "port_batch/records.rs"]
mod records;
#[path = "port_batch/stage.rs"]
mod stage;
#[path = "port_batch/wire.rs"]
mod wire;
#[path = "port_batch/xbigint.rs"]
mod xbigint;
