use core::alloc::{GlobalAlloc, Layout};
use core::arch::{asm, global_asm};
use core::cell::UnsafeCell;
use core::panic::PanicInfo;
use core::ptr::{read_volatile, write_volatile};

const INPUT: usize = 0x7fff_ff80;
const OUTPUT: usize = 0x7fff_ffa0;
const HEAP_BYTES: usize = 8 << 20;

extern "C" {
    static __stack_top: u8;
}

struct Bump(UnsafeCell<usize>);

// SAFETY: the bare-metal entry point starts one thread and has no interrupts,
// atomics, callbacks, or concurrent allocator users.
unsafe impl Sync for Bump {}

unsafe impl GlobalAlloc for Bump {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: only this single guest thread accesses the allocation cursor.
        let cursor = unsafe { &mut *self.0.get() };
        let start = core::ptr::addr_of!(__stack_top) as usize;
        let current = start + *cursor;
        let aligned = (current + layout.align() - 1) & !(layout.align() - 1);
        let Some(end) = aligned.checked_add(layout.size()) else {
            return core::ptr::null_mut();
        };
        if end > start + HEAP_BYTES {
            return core::ptr::null_mut();
        }
        *cursor = end - start;
        aligned as *mut u8
    }

    unsafe fn dealloc(&self, _pointer: *mut u8, _layout: Layout) {}
}

#[global_allocator]
static ALLOCATOR: Bump = Bump(UnsafeCell::new(0));

#[no_mangle]
unsafe extern "C" fn continuations_reset_heap() {
    // SAFETY: algorithms call this only after a helper returns scalar/stack
    // output and drops every allocation. Nothing retains pointers across calls.
    unsafe { *ALLOCATOR.0.get() = 0 };
}

global_asm!(
    ".section .text.start,\"ax\",@progbits",
    ".option norvc",
    ".option norelax",
    ".globl _start",
    ".type _start,@function",
    "_start:",
    "lla sp, __stack_top",
    "andi sp, sp, -16",
    "lla gp, __global_pointer$",
    "call guest_main",
    "ebreak",
    ".size _start, .-_start",
);

#[no_mangle]
extern "C" fn guest_main() -> ! {
    // SAFETY: the harness supplies count, seed and scale in a 32-byte input
    // region under MemoryConfig(32, 32, 0, 0), with a 64 KiB stack and 8 MiB heap.
    let (count, seed, scale) = unsafe {
        (
            read_volatile(INPUT as *const u64),
            read_volatile((INPUT + 8) as *const u64),
            read_volatile((INPUT + 16) as *const u64),
        )
    };
    let output = continuation_guests::scaled(crate::workload, count, seed, scale);
    unsafe {
        for (i, word) in output.into_iter().enumerate() {
            write_volatile((OUTPUT + i * 8) as *mut u64, word);
        }
        // `jolt.success` (custom-2, funct3 3) is Jolt's success halt and
        // touches no register or memory.
        asm!(".insn i 0x5B, 3, x0, x0, 0", options(nostack));
    }
    unreached()
}

// The run ends at the halt before this loop. A `noreturn` halt would instead be
// followed by the compiler's unreachable trap.
fn unreached() -> ! {
    loop {
        // SAFETY: a self branch changes no memory, registers, or stack state.
        unsafe { asm!("2: jal zero, 2b", options(nomem, nostack)) };
    }
}

#[panic_handler]
fn panic(_info: &PanicInfo<'_>) -> ! {
    // SAFETY: `ebreak` is Jolt's failure halt and touches no register or memory.
    unsafe { asm!("ebreak", options(nostack)) };
    unreached()
}

#[alloc_error_handler]
fn allocation_error(_layout: Layout) -> ! {
    panic!("guest heap exhausted")
}

#[no_mangle]
unsafe extern "C" fn memcpy(destination: *mut u8, source: *const u8, count: usize) -> *mut u8 {
    for i in 0..count {
        // SAFETY: compiler memcpy calls provide valid non-overlapping ranges.
        unsafe { write_volatile(destination.add(i), read_volatile(source.add(i))) };
    }
    destination
}

#[no_mangle]
unsafe extern "C" fn memset(destination: *mut u8, value: i32, count: usize) -> *mut u8 {
    for i in 0..count {
        // SAFETY: compiler memset calls provide a valid writable byte range.
        unsafe { write_volatile(destination.add(i), value as u8) };
    }
    destination
}

#[no_mangle]
unsafe extern "C" fn memmove(destination: *mut u8, source: *const u8, count: usize) -> *mut u8 {
    if destination as usize <= source as usize {
        // SAFETY: increasing offsets preserve overlapping source bytes here.
        unsafe { memcpy(destination, source, count) }
    } else {
        for i in (0..count).rev() {
            // SAFETY: decreasing offsets preserve overlapping source bytes here.
            unsafe { write_volatile(destination.add(i), read_volatile(source.add(i))) };
        }
        destination
    }
}
