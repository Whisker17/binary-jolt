#![no_std]
#![no_main]

use core::arch::asm;

#[path = "../common.rs"]
mod common;

#[no_mangle]
extern "C" fn guest_main() -> ! {
    let mut low = common::input();
    let mut high = 1_u64;
    // SAFETY: custom-0 0x60 uses the nonzero even pairs a0/a1, a2/a3 and a4/a5.
    unsafe {
        asm!(
            ".insn r 0x0b, 0, 0x60, a0, a0, a2",
            ".insn r 0x0b, 1, 0x60, a0, a2, a4",
            ".insn r 0x0b, 2, 0x60, a0, a2, a4",
            inlateout("a0") low, inlateout("a1") high,
            in("a2") 5_u64, in("a3") 2_u64, in("a4") 7_u64, in("a5") 4_u64,
            options(nomem, nostack),
        );
    }
    common::finish(low ^ high)
}
