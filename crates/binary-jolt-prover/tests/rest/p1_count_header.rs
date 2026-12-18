#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "header fixture offsets must match exactly"
)]

#[path = "../support/record_block.rs"]
mod record_block;
#[path = "p1_count_header/wire.rs"]
mod shared_wire;

pub(super) mod wire {
    pub(crate) use super::class_block::keyed_exponents;
    pub(crate) use super::record_block::RecordBlock;
    pub(crate) use super::shared_wire::advised_native_start;
    pub(crate) use super::shared_wire::class_count_start;
}

mod class_block;

#[path = "../../../binary-jolt-verifier/tests/support/allocation_watch.rs"]
pub(super) mod allocation_watch;

#[path = "../support/mixed_records.rs"]
pub(super) mod matrix;
