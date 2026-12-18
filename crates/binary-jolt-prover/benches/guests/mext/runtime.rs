#![no_std]
#![no_main]

#[expect(
    dead_code,
    reason = "each guest selects one workload from the shared native verifier module"
)]
mod algorithms;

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
    #[cfg(modmul256)]
    let output = algorithms::modmul256(iterations, seed);
    #[cfg(matrix_mul)]
    let output = algorithms::matrix_mul(iterations, seed);
    #[cfg(hash_probe)]
    let output = algorithms::hash_probe(iterations, seed);
    #[cfg(base_convert)]
    let output = algorithms::base_convert(iterations, seed);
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

// The imac sysroot's precompiled compiler-builtins may themselves use M instructions.
// Supply the integer multiply ABI on the software arm so linking cannot reintroduce them.
#[cfg(software_m)]
global_asm!(
    ".section .text.software_m,\"ax\",@progbits",
    ".option norvc",
    ".globl __muldi3",
    ".type __muldi3,@function",
    "__muldi3:",
    "li t0, 0",
    "1:",
    "beqz a1, 3f",
    "andi t1, a1, 1",
    "beqz t1, 2f",
    "add t0, t0, a0",
    "2:",
    "slli a0, a0, 1",
    "srli a1, a1, 1",
    "j 1b",
    "3:",
    "mv a0, t0",
    "ret",
    ".size __muldi3, .-__muldi3",
    ".globl __multi3",
    ".type __multi3,@function",
    "__multi3:",
    "li t0, 0",
    "li t1, 0",
    "1:",
    "or t2, a2, a3",
    "beqz t2, 3f",
    "andi t2, a2, 1",
    "beqz t2, 2f",
    "add t2, t0, a0",
    "sltu t3, t2, t0",
    "add t1, t1, a1",
    "add t1, t1, t3",
    "mv t0, t2",
    "2:",
    "srli t2, a0, 63",
    "slli a0, a0, 1",
    "slli a1, a1, 1",
    "or a1, a1, t2",
    "slli t2, a3, 63",
    "srli a2, a2, 1",
    "or a2, a2, t2",
    "srli a3, a3, 1",
    "j 1b",
    "3:",
    "mv a0, t0",
    "mv a1, t1",
    "ret",
    ".size __multi3, .-__multi3",
);

#[cfg(software_m)]
global_asm!(
    ".section .text.software_div,\"ax\",@progbits",
    ".option norvc",
    ".globl __udivdi3",
    ".type __udivdi3,@function",
    "__udivdi3:",
    "j .Ldivide",
    ".size __udivdi3, .-__udivdi3",
    ".globl __umoddi3",
    ".type __umoddi3,@function",
    "__umoddi3:",
    "mv a6, ra",
    "call .Ldivide",
    "mv a0, a1",
    "jr a6",
    ".size __umoddi3, .-__umoddi3",
    ".globl __divdi3",
    ".type __divdi3,@function",
    "__divdi3:",
    "srai a3, a0, 63",
    "srai a4, a1, 63",
    "xor a5, a3, a4",
    "xor a0, a0, a3",
    "sub a0, a0, a3",
    "xor a1, a1, a4",
    "sub a1, a1, a4",
    "mv a6, ra",
    "call .Ldivide",
    "xor a0, a0, a5",
    "sub a0, a0, a5",
    "jr a6",
    ".size __divdi3, .-__divdi3",
    ".globl __moddi3",
    ".type __moddi3,@function",
    "__moddi3:",
    "srai a3, a0, 63",
    "srai a4, a1, 63",
    "xor a0, a0, a3",
    "sub a0, a0, a3",
    "xor a1, a1, a4",
    "sub a1, a1, a4",
    "mv a6, ra",
    "call .Ldivide",
    "xor a0, a1, a3",
    "sub a0, a0, a3",
    "jr a6",
    ".size __moddi3, .-__moddi3",
    ".Ldivide:",
    "mv t0, a0",
    "li t1, 0",
    "li t2, 0",
    "li t3, 64",
    "1:",
    "srli t4, t0, 63",
    "slli t0, t0, 1",
    "srli t5, t2, 63",
    "slli t2, t2, 1",
    "or t2, t2, t4",
    "slli t1, t1, 1",
    "bnez t5, 2f",
    "bltu t2, a1, 3f",
    "2:",
    "sub t2, t2, a1",
    "ori t1, t1, 1",
    "3:",
    "addi t3, t3, -1",
    "bnez t3, 1b",
    "mv a0, t1",
    "mv a1, t2",
    "ret",
);
