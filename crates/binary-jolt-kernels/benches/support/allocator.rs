#[path = "allocator_counting.rs"]
mod counting;
pub use counting::*;

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;
