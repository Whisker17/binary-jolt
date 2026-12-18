#![no_std]
#![no_main]

use core::arch::asm;

#[path = "../common.rs"]
mod common;

#[no_mangle]
extern "C" fn guest_main() -> ! {
    let mut low = common::input();
    let mut high = 1_u64;
    let carryless: u64;
    // SAFETY: each multiply uses only registers; every F128 operand is a valid pair.
    unsafe {
        asm!(
            ".insn r 0x33, 1, 5, {carryless}, a0, a2",
            ".insn r 0x33, 3, 5, {carryless}, {carryless}, a3",
            ".insn r 0x33, 2, 5, {carryless}, {carryless}, a4",
            ".insn r 0x33, 0, 1, {carryless}, {carryless}, a2",
            ".insn r 0x33, 4, 1, {carryless}, {carryless}, a2",
            ".insn r 0x0b, 0, 0x60, a0, a0, a2",
            ".insn r 0x0b, 1, 0x60, a0, a2, a4",
            ".insn r 0x0b, 2, 0x60, a0, a2, a4",
            carryless = out(reg) carryless,
            inlateout("a0") low, inlateout("a1") high,
            in("a2") 5_u64, in("a3") 2_u64, in("a4") 7_u64, in("a5") 4_u64,
            options(nomem, nostack),
        );
    }
    common::finish(low ^ high ^ carryless)
}
