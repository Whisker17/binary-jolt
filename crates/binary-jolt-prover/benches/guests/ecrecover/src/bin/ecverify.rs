//! Verifies a 160-byte input `z ‖ r ‖ s ‖ x ‖ y` and writes one output word:
//! 1 when `(r, s)` is a signature of `z` under the key `(x, y)`, else 0. The
//! host supplies 160 input bytes, 8 output bytes and a 64 KiB stack.
#![cfg_attr(all(target_arch = "riscv64", target_os = "none"), no_std, no_main)]

#[cfg(all(target_arch = "riscv64", target_os = "none"))]
#[path = "../../runtime.rs"]
mod runtime;

#[cfg(all(target_arch = "riscv64", target_os = "none"))]
use runtime::Io;

#[cfg(all(target_arch = "riscv64", target_os = "none"))]
const IO: Io = Io {
    input: 0x7fff_ff00,
    output: 0x7fff_ffa0,
};

#[cfg(all(target_arch = "riscv64", target_os = "none"))]
#[no_mangle]
extern "C" fn guest_main() -> ! {
    use ecrecover_guest::{verify, Native, Signature};

    let signature = Signature {
        z: IO.read_be(0),
        r: IO.read_be(4),
        s: IO.read_be(8),
        v: 0,
    };
    let key = [IO.read_be(12), IO.read_be(16)];
    IO.write_output(
        0,
        u64::from(verify(&mut Native::default(), &key, &signature)),
    );
    IO.finish()
}

#[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
fn main() {}
