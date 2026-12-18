// Single-hart census runtime. Allocation counters describe requested bytes and
// retained bump storage. The runtime has no threads or interrupts.

use std::{
    alloc::{GlobalAlloc, Layout},
    arch::{asm, global_asm},
    ffi::c_void,
    mem::MaybeUninit,
    num::NonZeroUsize,
    ops::Range,
    ptr::{self, NonNull},
};

global_asm!(
    ".section .text.entry",
    ".option norvc",
    ".option norelax",
    ".global _start",
    "_start:",
    "la gp, __global_pointer$",
    "la sp, __stack_top",
    // The pinned verifier can place guest_main beyond the range of JAL.
    "tail {entry}",
    entry = sym entry,
);

unsafe extern "C" {
    static __stack_top: u8;
    static __heap_start: u8;
    static __heap_end: u8;
}

#[derive(Clone, Copy)]
pub struct Stats {
    pub allocations: u64,
    pub reallocations: u64,
    pub deallocations: u64,
    pub live: u64,
    pub peak: u64,
    pub retained: u64,
    pub requested: u64,
}

static mut STATS: Stats = Stats {
    allocations: 0,
    reallocations: 0,
    deallocations: 0,
    live: 0,
    peak: 0,
    retained: 0,
    requested: 0,
};
// The header links to the previous block. A released block keeps its link
// until the whole suffix can be reclaimed.
struct Block {
    previous: Option<NonNull<Block>>,
    end: Option<NonZeroUsize>,
}

static mut TOP: Option<NonNull<Block>> = None;

struct Bump;

#[global_allocator]
static ALLOCATOR: Bump = Bump;

// SAFETY: live allocations are disjoint, aligned and bounded by the
// linker-owned heap. Only one hart can access the allocator state.
unsafe impl GlobalAlloc for Bump {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let base = ptr::addr_of!(__heap_start) as usize;
        let previous = TOP;
        let cursor = previous
            .and_then(|block| block.as_ref().end)
            .map_or(base, NonZeroUsize::get);
        let alignment = layout.align().max(align_of::<Block>());
        let Some(aligned) = cursor
            .checked_add(size_of::<Block>() + (alignment - 1))
            .map(|p| p & !(alignment - 1))
        else {
            return ptr::null_mut();
        };
        let Some(end) = aligned
            .checked_add(layout.size())
            .and_then(NonZeroUsize::new)
        else {
            return ptr::null_mut();
        };
        if end.get() > ptr::addr_of!(__heap_end) as usize {
            return ptr::null_mut();
        }
        let pointer = aligned as *mut u8;
        let block = ptr::with_exposed_provenance_mut::<Block>(aligned - size_of::<Block>());
        block.write(Block {
            previous,
            end: Some(end),
        });
        TOP = NonNull::new(block);
        if TRACK_ALLOCATOR_STATS {
            STATS.allocations += 1;
            STATS.live += layout.size() as u64;
            STATS.peak = STATS.peak.max(STATS.live);
            STATS.retained = (end.get() - base) as u64;
            STATS.requested += layout.size() as u64;
        }
        pointer
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // The header is in the arena before the allocation the caller owns.
        let block = ptr::with_exposed_provenance_mut::<Block>(pointer.addr() - size_of::<Block>());
        (*block).end = None;
        if TRACK_ALLOCATOR_STATS {
            STATS.deallocations += 1;
            STATS.live -= layout.size() as u64;
        }
        if TOP == NonNull::new(block) {
            let mut previous = (*block).previous;
            while let Some(top) = previous {
                let header = top.as_ref();
                if let Some(end) = header.end {
                    TOP = Some(top);
                    if TRACK_ALLOCATOR_STATS {
                        STATS.retained = (end.get() - ptr::addr_of!(__heap_start) as usize) as u64;
                    }
                    return;
                }
                previous = header.previous;
            }
            TOP = None;
            if TRACK_ALLOCATOR_STATS {
                STATS.retained = 0;
            }
        }
    }
    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        let Ok(next_layout) = Layout::from_size_align(size, layout.align()) else {
            return ptr::null_mut();
        };
        if let Some(mut top) = TOP.filter(|top| top.as_ptr().add(1).cast::<u8>() == pointer) {
            let Some(end) = pointer.addr().checked_add(size).and_then(NonZeroUsize::new) else {
                return ptr::null_mut();
            };
            if end.get() > ptr::addr_of!(__heap_end) as usize {
                return ptr::null_mut();
            }
            top.as_mut().end = Some(end);
            if TRACK_ALLOCATOR_STATS {
                STATS.reallocations += 1;
                STATS.live = STATS.live - layout.size() as u64 + size as u64;
                STATS.peak = STATS.peak.max(STATS.live);
                STATS.retained = (end.get() - ptr::addr_of!(__heap_start) as usize) as u64;
                STATS.requested += size as u64;
            }
            return pointer;
        }
        let next = self.alloc(next_layout);
        if !next.is_null() {
            ptr::copy_nonoverlapping(pointer, next, layout.size().min(size));
            self.dealloc(pointer, layout);
            if TRACK_ALLOCATOR_STATS {
                STATS.reallocations += 1;
            }
        }
        next
    }
}

pub fn output(index: usize, value: u64) {
    if index >= OUTPUT_BYTES / 8 {
        finish(true);
    }
    // SAFETY: these are aligned MMIO words in the fixed profiling MemoryConfig.
    unsafe {
        ptr::write_volatile((OUTPUT_ADDRESS + index * 8) as *mut u64, value);
    }
}

pub fn finish(failed: bool) -> ! {
    if failed {
        report_failure();
        // SAFETY: `ebreak` is Jolt's failure halt and touches no register or memory.
        unsafe { asm!("ebreak", options(noreturn)) }
    }
    // SAFETY: `jolt.success` (custom-2, funct3 3) is Jolt's success halt and
    // touches no register or memory.
    unsafe { asm!(".insn i 0x5B, 3, x0, x0, 0", options(noreturn)) }
}

/// Explicit guest errors end the run at the failure halt.
#[no_mangle]
#[inline(never)]
pub extern "C" fn census_abort() -> ! {
    finish(true)
}

// The zkvm standard-library PAL calls these ordinary ABI symbols.
#[no_mangle]
pub extern "C" fn sys_alloc_aligned(size: usize, align: usize) -> *mut u8 {
    let Ok(layout) = Layout::from_size_align(size, align) else {
        return ptr::null_mut();
    };
    // SAFETY: the ABI passes a validated layout to the same single-hart allocator.
    unsafe { ALLOCATOR.alloc(layout) }
}

#[no_mangle]
pub extern "C" fn sys_alloc_words(words: usize) -> *mut u32 {
    let Some(size) = words.checked_mul(4) else {
        return ptr::null_mut();
    };
    sys_alloc_aligned(size, 4).cast()
}

#[no_mangle]
pub extern "C" fn sys_panic(_message: *const u8, _len: usize) -> ! {
    output(0, 101);
    finish(true)
}
#[no_mangle]
pub extern "C" fn sys_halt() {
    output(0, 102);
    finish(true)
}
#[no_mangle]
pub extern "C" fn sys_log(_message: *const u8, _len: usize) {
    output(0, 103);
    finish(true)
}
#[no_mangle]
pub extern "C" fn sys_read(_fd: u32, _buffer: *mut u8, _len: usize) -> usize {
    output(0, 104);
    finish(true)
}
#[no_mangle]
pub extern "C" fn sys_write(_fd: u32, _buffer: *const u8, _len: usize) {
    output(0, 105);
    finish(true)
}
#[no_mangle]
pub extern "C" fn sys_argc() -> usize {
    output(0, 106);
    finish(true)
}
#[no_mangle]
pub extern "C" fn sys_argv(_out: *mut u32, _words: usize, _index: usize) -> usize {
    output(0, 107);
    finish(true)
}
#[no_mangle]
pub extern "C" fn sys_getenv(
    _out: *mut u32,
    _words: usize,
    _name: *const u8,
    _len: usize,
) -> usize {
    usize::MAX
}
#[no_mangle]
pub extern "C" fn sys_cycle_count() -> usize {
    output(0, 108);
    finish(true)
}
#[no_mangle]
pub extern "C" fn sys_output(_id: u32, _value: u32) {
    finish(true)
}

const COPY_WORD_BYTES: usize = size_of::<u64>();

// Volatile accesses prevent LLVM from lowering these loops to the same calls.
// MaybeUninit preserves the padding in aggregate copies.
#[inline(always)]
unsafe fn volatile_copy<T>(dest: *mut MaybeUninit<T>, source: *const MaybeUninit<T>) {
    ptr::write_volatile(dest, ptr::read_volatile(source));
}

#[inline(always)]
unsafe fn copy_bytes(dest: *mut u8, source: *const u8, range: Range<usize>) {
    for offset in range {
        volatile_copy(
            dest.add(offset).cast::<MaybeUninit<u8>>(),
            source.add(offset).cast(),
        );
    }
}

/// # Safety
///
/// `dest` and `source` are word aligned, and each is valid for `words` words.
#[inline(always)]
unsafe fn copy_words(
    mut dest: *mut MaybeUninit<u64>,
    mut source: *const MaybeUninit<u64>,
    mut words: usize,
) {
    // Literal offsets keep the bulk copy straight-line on RV64.
    macro_rules! copy_at {
        ($($offset:expr),+ $(,)?) => {
            $(volatile_copy(dest.add($offset), source.add($offset));)+
        };
    }
    while words >= 32 {
        copy_at!(
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
            24, 25, 26, 27, 28, 29, 30, 31,
        );
        dest = dest.add(32);
        source = source.add(32);
        words -= 32;
    }
    if words & 16 != 0 {
        copy_at!(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        dest = dest.add(16);
        source = source.add(16);
    }
    if words & 8 != 0 {
        copy_at!(0, 1, 2, 3, 4, 5, 6, 7);
        dest = dest.add(8);
        source = source.add(8);
    }
    if words & 4 != 0 {
        copy_at!(0, 1, 2, 3);
        dest = dest.add(4);
        source = source.add(4);
    }
    if words & 2 != 0 {
        copy_at!(0, 1);
        dest = dest.add(2);
        source = source.add(2);
    }
    if words & 1 != 0 {
        volatile_copy(dest, source);
    }
}

#[inline(always)]
unsafe fn copy_forward(dest: *mut u8, source: *const u8, size: usize) {
    let mask = COPY_WORD_BYTES - 1;
    // After the head aligns `dest`, `source` is aligned only if both started at
    // the same offset in a word, as `copy_words` requires.
    if (dest.addr() ^ source.addr()) & mask != 0 {
        // Keep byte copies inside the original ranges, including for overlapping memmove.
        let bulk = size & !7;
        for offset in (0..bulk).step_by(8) {
            copy_bytes(dest.add(offset), source.add(offset), 0..8);
        }
        copy_bytes(dest, source, bulk..size);
        return;
    }
    let head = (dest.addr().wrapping_neg() & mask).min(size);
    copy_bytes(dest, source, 0..head);
    let words = (size - head) / COPY_WORD_BYTES;
    copy_words(dest.add(head).cast(), source.add(head).cast(), words);
    copy_bytes(dest, source, head + words * COPY_WORD_BYTES..size);
}

#[no_mangle]
pub unsafe extern "C" fn memcpy(
    destination: *mut c_void,
    source: *const c_void,
    size: usize,
) -> *mut c_void {
    if (destination.addr() | source.addr() | size) & (COPY_WORD_BYTES - 1) == 0 {
        let dest = destination.cast::<MaybeUninit<u64>>();
        let source = source.cast::<MaybeUninit<u64>>();
        if size == 16 {
            copy_words(dest, source, 2);
        } else if size == 32 {
            copy_words(dest, source, 4);
        } else if size == 8 {
            volatile_copy(dest, source);
        } else {
            copy_words(dest, source, size / COPY_WORD_BYTES);
        }
    } else {
        copy_forward(destination.cast(), source.cast(), size);
    }
    destination
}

#[no_mangle]
pub unsafe extern "C" fn memmove(
    destination: *mut c_void,
    source: *const c_void,
    size: usize,
) -> *mut c_void {
    let dest = destination.cast::<u8>();
    let source = source.cast::<u8>();
    if dest.addr() < source.addr() {
        copy_forward(dest, source, size);
        return destination;
    }
    if dest.addr() == source.addr() {
        return destination;
    }
    let mask = COPY_WORD_BYTES - 1;
    let matching_alignment = (dest.addr() ^ source.addr()) & mask == 0;
    let tail = if matching_alignment {
        (dest.addr().wrapping_add(size) & mask).min(size)
    } else {
        size
    };
    let end = size - tail;
    for offset in (end..size).rev() {
        volatile_copy(
            dest.add(offset).cast::<MaybeUninit<u8>>(),
            source.add(offset).cast(),
        );
    }
    let head = end & mask;
    for index in (0..end / COPY_WORD_BYTES).rev() {
        let offset = head + index * COPY_WORD_BYTES;
        volatile_copy(
            dest.add(offset).cast::<MaybeUninit<u64>>(),
            source.add(offset).cast(),
        );
    }
    for offset in (0..head).rev() {
        volatile_copy(
            dest.add(offset).cast::<MaybeUninit<u8>>(),
            source.add(offset).cast(),
        );
    }
    destination
}

#[inline(always)]
unsafe fn fill_words(mut word_dest: *mut u64, pattern: u64, mut words: usize) {
    macro_rules! write_at {
        ($($offset:expr),+ $(,)?) => {
            $(ptr::write_volatile(word_dest.add($offset), pattern);)+
        };
    }
    while words >= 32 {
        write_at!(
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
            24, 25, 26, 27, 28, 29, 30, 31,
        );
        word_dest = word_dest.add(32);
        words -= 32;
    }
    if words & 16 != 0 {
        write_at!(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        word_dest = word_dest.add(16);
    }
    if words & 8 != 0 {
        write_at!(0, 1, 2, 3, 4, 5, 6, 7);
        word_dest = word_dest.add(8);
    }
    if words & 4 != 0 {
        write_at!(0, 1, 2, 3);
        word_dest = word_dest.add(4);
    }
    if words & 2 != 0 {
        write_at!(0, 1);
        word_dest = word_dest.add(2);
    }
    if words & 1 != 0 {
        ptr::write_volatile(word_dest, pattern);
    }
}

#[no_mangle]
pub unsafe extern "C" fn memset(destination: *mut c_void, value: i32, size: usize) -> *mut c_void {
    let byte = value as u8;
    let pattern = u64::from_ne_bytes([byte; COPY_WORD_BYTES]);
    if (destination.addr() | size) & (COPY_WORD_BYTES - 1) == 0 {
        fill_words(destination.cast(), pattern, size / COPY_WORD_BYTES);
        return destination;
    }
    let dest = destination.cast::<u8>();
    let head = (dest.addr().wrapping_neg() & (COPY_WORD_BYTES - 1)).min(size);
    for offset in 0..head {
        ptr::write_volatile(dest.add(offset), byte);
    }
    let words = (size - head) / COPY_WORD_BYTES;
    fill_words(dest.add(head).cast::<u64>(), pattern, words);
    let tail = (size - head) % COPY_WORD_BYTES;
    for offset in size - tail..size {
        ptr::write_volatile(dest.add(offset), byte);
    }
    destination
}

#[no_mangle]
pub unsafe extern "C" fn memcmp(left: *const c_void, right: *const c_void, size: usize) -> i32 {
    let mut left = left.cast::<u8>();
    let mut right = right.cast::<u8>();
    let mut rem = size;
    if (left.addr() | right.addr()) & (COPY_WORD_BYTES - 1) == 0 {
        while rem >= COPY_WORD_BYTES {
            let a = ptr::read_volatile(left.cast::<u64>());
            let b = ptr::read_volatile(right.cast::<u64>());
            if a != b {
                break;
            }
            left = left.add(COPY_WORD_BYTES);
            right = right.add(COPY_WORD_BYTES);
            rem -= COPY_WORD_BYTES;
        }
    }
    for offset in 0..rem {
        let a = ptr::read_volatile(left.add(offset));
        let b = ptr::read_volatile(right.add(offset));
        if a != b {
            return i32::from(a) - i32::from(b);
        }
    }
    0
}

#[no_mangle]
pub unsafe extern "C" fn __atomic_fetch_or_1(pointer: *mut u8, value: u8, _order: i32) -> u8 {
    let old = ptr::read_volatile(pointer);
    ptr::write_volatile(pointer, old | value);
    old
}

#[no_mangle]
pub unsafe extern "C" fn __atomic_fetch_or_8(pointer: *mut u64, value: u64, _order: i32) -> u64 {
    let old = ptr::read_volatile(pointer);
    ptr::write_volatile(pointer, old | value);
    old
}

// LLVM lowers the atomic APIs retained by std/Arc to these libatomic calls when
// A is disabled. Volatile read/modify/write is atomic in this single-hart,
// non-interruptible runtime. This is not a general concurrent atomic runtime.
macro_rules! atomic_abi {
    ($ty:ty, $load:ident, $store:ident, $exchange:ident, $add:ident, $sub:ident, $compare:ident) => {
        #[no_mangle]
        pub unsafe extern "C" fn $load(pointer: *const $ty, _order: i32) -> $ty {
            ptr::read_volatile(pointer)
        }
        #[no_mangle]
        pub unsafe extern "C" fn $store(pointer: *mut $ty, value: $ty, _order: i32) {
            ptr::write_volatile(pointer, value);
        }
        #[no_mangle]
        pub unsafe extern "C" fn $exchange(pointer: *mut $ty, value: $ty, _order: i32) -> $ty {
            let old = ptr::read_volatile(pointer);
            ptr::write_volatile(pointer, value);
            old
        }
        #[no_mangle]
        pub unsafe extern "C" fn $add(pointer: *mut $ty, value: $ty, _order: i32) -> $ty {
            let old = ptr::read_volatile(pointer);
            ptr::write_volatile(pointer, old.wrapping_add(value));
            old
        }
        #[no_mangle]
        pub unsafe extern "C" fn $sub(pointer: *mut $ty, value: $ty, _order: i32) -> $ty {
            let old = ptr::read_volatile(pointer);
            ptr::write_volatile(pointer, old.wrapping_sub(value));
            old
        }
        #[no_mangle]
        pub unsafe extern "C" fn $compare(
            pointer: *mut $ty,
            expected: *mut $ty,
            value: $ty,
            _success: i32,
            _failure: i32,
        ) -> bool {
            let old = ptr::read_volatile(pointer);
            if old == ptr::read_volatile(expected) {
                ptr::write_volatile(pointer, value);
                true
            } else {
                ptr::write_volatile(expected, old);
                false
            }
        }
    };
}

atomic_abi!(
    u8,
    __atomic_load_1,
    __atomic_store_1,
    __atomic_exchange_1,
    __atomic_fetch_add_1,
    __atomic_fetch_sub_1,
    __atomic_compare_exchange_1
);
atomic_abi!(
    u16,
    __atomic_load_2,
    __atomic_store_2,
    __atomic_exchange_2,
    __atomic_fetch_add_2,
    __atomic_fetch_sub_2,
    __atomic_compare_exchange_2
);
atomic_abi!(
    u32,
    __atomic_load_4,
    __atomic_store_4,
    __atomic_exchange_4,
    __atomic_fetch_add_4,
    __atomic_fetch_sub_4,
    __atomic_compare_exchange_4
);
atomic_abi!(
    u64,
    __atomic_load_8,
    __atomic_store_8,
    __atomic_exchange_8,
    __atomic_fetch_add_8,
    __atomic_fetch_sub_8,
    __atomic_compare_exchange_8
);
