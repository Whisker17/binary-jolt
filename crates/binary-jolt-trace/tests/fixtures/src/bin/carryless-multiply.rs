#![no_std]
#![no_main]

use core::arch::asm;

#[path = "../common.rs"]
mod common;

#[no_mangle]
extern "C" fn guest_main() -> ! {
    let left = common::input();
    let right = 0x8000_0000_0000_0001_u64;
    let (low, high, reverse): (u64, u64, u64);
    // SAFETY: these register-only Zbc instructions have no memory effects.
    unsafe {
        asm!(
            ".insn r 0x33, 1, 5, {low}, {left}, {right}",
            ".insn r 0x33, 3, 5, {high}, {left}, {right}",
            ".insn r 0x33, 2, 5, {reverse}, {left}, {right}",
            left = in(reg) left, right = in(reg) right,
            low = out(reg) low, high = out(reg) high, reverse = out(reg) reverse,
            options(nomem, nostack),
        );
    }
    common::finish(low ^ high ^ reverse)
}
