use core::arch::{asm, global_asm};
use core::panic::PanicInfo;
use core::ptr::{read_volatile, write_volatile};

const INPUT: usize = 0x7fff_ffe0;
const OUTPUT: usize = 0x7fff_ffe8;

global_asm!(
    ".option norvc",
    ".option norelax",
    ".section .text.entry,\"ax\",@progbits",
    ".globl _start",
    "_start:",
    "la sp, __stack_top",
    "j guest_main",
);

pub fn input() -> u64 {
    // SAFETY: guests.rs supplies an aligned eight-byte public input region here.
    unsafe { read_volatile(INPUT as *const u64) }
}

pub fn finish(value: u64) -> ! {
    // SAFETY: guests.rs reserves this aligned output word. `jolt.success`
    // (custom-2, funct3 3) is Jolt's success halt and touches no register or memory.
    unsafe {
        write_volatile(OUTPUT as *mut u64, value);
        asm!(".insn i 0x5B, 3, x0, x0, 0", options(nostack));
    }
    unreached()
}

// The run ends at the halt before this loop. A `noreturn` halt would instead be
// followed by the compiler's unreachable trap, which Strict decoding rejects.
fn unreached() -> ! {
    loop {}
}

#[panic_handler]
fn panic(_info: &PanicInfo<'_>) -> ! {
    // SAFETY: `ebreak` is Jolt's failure halt and touches no register or memory.
    unsafe { asm!("ebreak", options(nostack)) };
    unreached()
}
