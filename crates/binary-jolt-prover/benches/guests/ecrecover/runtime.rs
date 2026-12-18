//! Bare-metal I/O shared by the guest binaries. Each binary defines
//! `guest_main` and its I/O addresses as `crate::IO`; the addresses follow
//! from the binary's `MemoryConfig` in `examples/ecrecover_measure`.

use core::arch::asm;
use core::panic::PanicInfo;
use core::ptr::{read_volatile, write_volatile};

use ecrecover_guest::U256;

/// The aligned input and output words of one binary.
pub(crate) struct Io {
    pub(crate) input: usize,
    pub(crate) output: usize,
}

impl Io {
    pub(crate) fn read_word(&self, word: usize) -> u64 {
        // SAFETY: the harness supplies the aligned input region at `input`,
        // and every binary reads only words inside it.
        unsafe { read_volatile((self.input + 8 * word) as *const u64) }
    }

    /// Reads four input words holding a big-endian 32-byte integer.
    pub(crate) fn read_be(&self, word: usize) -> U256 {
        let words: [u64; 4] = core::array::from_fn(|i| self.read_word(word + i));
        U256([
            words[3].swap_bytes(),
            words[2].swap_bytes(),
            words[1].swap_bytes(),
            words[0].swap_bytes(),
        ])
    }

    pub(crate) fn write_output(&self, word: usize, value: u64) {
        // SAFETY: the harness reserves the aligned output region at `output`,
        // and every binary writes only words inside it.
        unsafe { write_volatile((self.output + 8 * word) as *mut u64, value) };
    }

    pub(crate) fn finish(&self) -> ! {
        // SAFETY: `jolt.success` (custom-2, funct3 3) is Jolt's success halt and
        // touches no register or memory.
        unsafe { asm!(".insn i 0x5B, 3, x0, x0, 0", options(nostack)) };
        unreached()
    }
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
