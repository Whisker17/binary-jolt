#![no_std]
#![no_main]

mod algorithms;
#[cfg(merge_sort)]
use algorithms::SORT_LEN;

use core::arch::{asm, global_asm};
use core::panic::PanicInfo;
use core::ptr::{read_volatile, write_volatile};

const INPUT: usize = 0x7fff_ffc0;
const OUTPUT: usize = 0x7fff_ffd0;

// The only runtime setup is the ABI stack/global pointers. No CSR or host-IO instructions.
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

#[cfg(merge_sort)]
static mut VALUES: [u64; SORT_LEN] = [0; SORT_LEN];
#[cfg(merge_sort)]
static mut SCRATCH: [u64; SORT_LEN] = [0; SORT_LEN];

#[no_mangle]
extern "C" fn guest_main() -> ! {
    // SAFETY: the benchmark supplies exactly two aligned u64 inputs in this I/O region.
    let (iterations, seed) = unsafe {
        (
            read_volatile(INPUT as *const u64),
            read_volatile((INPUT + 8) as *const u64),
        )
    };
    #[cfg(sha256_chain)]
    let output = algorithms::sha256_chain(iterations, seed);
    #[cfg(keccak_chain)]
    let output = algorithms::keccak_chain(iterations, seed);
    #[cfg(merge_sort)]
    // SAFETY: this guest is single-threaded and these two distinct static arrays have one caller.
    let output = unsafe {
        algorithms::merge_sort(
            iterations,
            seed,
            &mut *core::ptr::addr_of_mut!(VALUES),
            &mut *core::ptr::addr_of_mut!(SCRATCH),
        )
    };
    // SAFETY: four aligned output words match MemoryConfig(16, 32, 0, 0).
    // `jolt.success` (custom-2, funct3 3) is Jolt's success halt and touches no
    // register or memory.
    unsafe {
        write_volatile(OUTPUT as *mut u64, output[0]);
        write_volatile((OUTPUT + 8) as *mut u64, output[1]);
        write_volatile((OUTPUT + 16) as *mut u64, output[2]);
        write_volatile((OUTPUT + 24) as *mut u64, output[3]);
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

#[no_mangle]
unsafe extern "C" fn memcpy(destination: *mut u8, source: *const u8, count: usize) -> *mut u8 {
    let mut offset = 0;
    while offset < count {
        // SAFETY: the compiler's memcpy call supplies valid, non-overlapping ranges of count bytes.
        unsafe {
            write_volatile(destination.add(offset), read_volatile(source.add(offset)));
        }
        offset += 1;
    }
    destination
}

#[no_mangle]
unsafe extern "C" fn memset(destination: *mut u8, value: i32, count: usize) -> *mut u8 {
    let mut offset = 0;
    while offset < count {
        // SAFETY: the compiler's memset call supplies a valid writable range of count bytes.
        unsafe {
            write_volatile(destination.add(offset), value as u8);
        }
        offset += 1;
    }
    destination
}

#[no_mangle]
unsafe extern "C" fn memmove(destination: *mut u8, source: *const u8, count: usize) -> *mut u8 {
    if (destination as usize) <= (source as usize) {
        // SAFETY: increasing offsets preserve an overlapping source when destination is lower.
        unsafe { memcpy(destination, source, count) }
    } else {
        let mut remaining = count;
        while remaining > 0 {
            remaining -= 1;
            // SAFETY: decreasing offsets preserve an overlapping source when destination is higher.
            unsafe {
                write_volatile(
                    destination.add(remaining),
                    read_volatile(source.add(remaining)),
                );
            }
        }
        destination
    }
}
