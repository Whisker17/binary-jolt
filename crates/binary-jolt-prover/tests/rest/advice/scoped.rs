use crate::p1_count_header::wire::RecordBlock;

mod bigint;
#[expect(clippy::panic, reason = "intervals must export an interior port")]
#[path = "../../e2e/advice/scoped/chunks.rs"]
mod chunks;
