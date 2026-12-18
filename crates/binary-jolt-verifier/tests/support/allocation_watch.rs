use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

struct WatchingAllocator;
std::thread_local! {
    static ALLOCATIONS: Cell<Option<usize>> = const { Cell::new(None) };
}

impl WatchingAllocator {
    fn record() {
        let _recorded = ALLOCATIONS.try_with(|count| {
            if let Some(watched) = count.get() {
                count.set(Some(watched + 1));
            }
        });
    }
}

pub fn watch<T>(run: impl FnOnce() -> T) -> (T, usize) {
    ALLOCATIONS.set(Some(0));
    let result = run();
    (result, ALLOCATIONS.replace(None).unwrap_or_default())
}

// SAFETY: pointers and allocation layouts pass unchanged to System; counting
// neither changes ownership nor reads any allocated memory.
unsafe impl GlobalAlloc for WatchingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        Self::record();
        // SAFETY: GlobalAlloc's caller supplies a valid allocation layout.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: the caller supplies the live pointer and its original layout.
        unsafe { System.dealloc(pointer, layout) }
    }
    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        Self::record();
        // SAFETY: pointer, original layout and size meet the allocator contract.
        unsafe { System.realloc(pointer, layout, size) }
    }
}

#[global_allocator]
static ALLOCATOR: WatchingAllocator = WatchingAllocator;
