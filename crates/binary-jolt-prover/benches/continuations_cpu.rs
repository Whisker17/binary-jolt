#[path = "support/continuation/cpu.rs"]
mod continuation_cpu;
#[path = "support/continuation/stream.rs"]
mod continuation_stream;
#[cfg(feature = "continuation-heap")]
#[path = "support/continuation/heap.rs"]
mod heap;
#[cfg(not(feature = "continuation-heap"))]
use continuation_cpu::allocator::CountingAllocator;
#[cfg(feature = "continuation-heap")]
use heap::{HeapSpans, TrackingAllocator};
#[path = "support/ethblock/config.rs"]
#[cfg_attr(
    not(feature = "trace-timing"),
    expect(
        dead_code,
        reason = "the Keccak source profile is used by trace-timing diagnostics"
    )
)]
mod ethblock_config;
use std::error::Error;

#[cfg(feature = "continuation-heap")]
#[global_allocator]
static ALLOCATOR: TrackingAllocator = TrackingAllocator;
#[cfg(not(feature = "continuation-heap"))]
#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn main() -> Result<(), Box<dyn Error + Send + Sync>> {
    if std::env::args().any(|arg| arg == "--stream") {
        let result = continuation_stream::run();
        #[cfg(feature = "continuation-heap")]
        HeapSpans::finish()?;
        return result;
    }
    continuation_cpu::run()
}
