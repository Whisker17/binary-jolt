//! Bare-metal entry and I/O for the guests. A guest built with `run::<IO>` reads an `IO`-byte padded I/O region that
//! ends at `RAM_START`: its first half is untrusted advice and the next sixteenth public input, with the 32-byte output
//! right after. The host proves it with the same capacities and a 64 KiB stack (`pq_sig_measure`), which place the
//! region there.

use core::arch::{asm, global_asm};
use core::panic::PanicInfo;
use pq_sig_guest::keccak::Input;

const RAM_START: usize = 0x8000_0000;

/// Runs `statement` on the public input and untrusted advice, writes its digest to the output and halts;
/// fails if it returns `None`.
pub fn run<const IO: usize>(statement: fn(&Input<'_>, &Input<'_>) -> Option<[u8; 32]>) -> ! {
    let advice_capacity = IO / 2;
    let input_capacity = IO / 16;
    let advice_start = RAM_START - IO;
    let input_start = advice_start + advice_capacity;
    // SAFETY: the host maps `IO / 2` aligned advice bytes at `RAM_START - IO` and `IO / 16` aligned public-input
    // bytes right after them.
    let advice_words =
        unsafe { core::slice::from_raw_parts(advice_start as *const u64, advice_capacity / 8) };
    let input_words =
        unsafe { core::slice::from_raw_parts(input_start as *const u64, input_capacity / 8) };
    let (Some(input), Some(advice)) = (
        Input::new(input_words, input_capacity - 16),
        Input::new(advice_words, advice_capacity - 16),
    ) else {
        fail()
    };
    let Some(digest) = statement(&input, &advice) else {
        fail()
    };
    let output = (input_start + input_capacity) as *mut u64;
    for (k, word) in digest.as_chunks::<8>().0.iter().enumerate() {
        // SAFETY: the host reserves 32 aligned output bytes right after the public input.
        unsafe { output.add(k).write_volatile(u64::from_le_bytes(*word)) };
    }
    finish()
}

// The entry the link script places first: a 16-byte aligned stack below `__stack_top`, then `guest_main`.
global_asm!(
    r#".section .text.start,"ax",@progbits
    .globl _start
    _start:
    .option push
    .option norelax
    lla sp, __stack_top
    andi sp, sp, -16
    lla gp, __global_pointer$
    call guest_main
    ebreak
    .option pop"#
);

/// Stops the run as a success: `jolt.success` (custom-2, funct3 3).
pub fn finish() -> ! {
    // SAFETY: the halt touches no register or memory.
    unsafe { asm!(".insn i 0x5B, 3, x0, x0, 0", options(nostack)) };
    unreached()
}

/// Stops the run as a failure: `ebreak`, Jolt's failure halt.
pub fn fail() -> ! {
    // SAFETY: the halt touches no register or memory.
    unsafe { asm!("ebreak", options(nostack)) };
    unreached()
}

// The run ends at the halt before this loop; a `noreturn` halt would be followed by an unreachable trap, which
// Strict decoding rejects.
fn unreached() -> ! {
    loop {}
}

#[panic_handler]
fn panic(_info: &PanicInfo<'_>) -> ! {
    fail()
}
