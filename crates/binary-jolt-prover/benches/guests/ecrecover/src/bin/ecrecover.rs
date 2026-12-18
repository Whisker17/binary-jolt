//! Recovers the keys of a batch of signatures in the input format of the
//! crate documentation and writes the 32-byte Keccak-256 digest that the crate
//! documentation defines. The host supplies `RECOVERY_INPUT_BYTES` input bytes,
//! 96 output bytes and a 64 KiB stack. A count above `CAPACITY` panics.
#![cfg_attr(all(target_arch = "riscv64", target_os = "none"), no_std, no_main)]

#[cfg(all(target_arch = "riscv64", target_os = "none"))]
#[path = "../../runtime.rs"]
mod runtime;

#[cfg(all(target_arch = "riscv64", target_os = "none"))]
use keccak::Keccak;
#[cfg(all(target_arch = "riscv64", target_os = "none"))]
use runtime::Io;

#[cfg(all(target_arch = "riscv64", target_os = "none"))]
const IO: Io = Io {
    input: 0x7fff_0000,
    output: 0x7fff_ff80,
};

#[cfg(all(target_arch = "riscv64", target_os = "none"))]
#[no_mangle]
extern "C" fn guest_main() -> ! {
    use ecrecover_guest::{recover, Native, Signature, CAPACITY, RECORD_WORDS};

    let count_word = IO.read_word(0);
    let count = usize::try_from(count_word).unwrap_or(usize::MAX);
    assert!(count <= CAPACITY, "the input region holds fewer records");
    let mut digest = Keccak256::default();
    digest.absorb(count_word);
    for record in 0..count {
        let word = 1 + RECORD_WORDS * record;
        let signature = Signature {
            z: IO.read_be(word),
            r: IO.read_be(word + 4),
            s: IO.read_be(word + 8),
            v: IO.read_word(word + 12),
        };
        let key = recover(&mut Native::default(), &signature).unwrap_or_default();
        // Key bytes 8i..8i+8 of `x ‖ y`, as one little-endian lane.
        for coordinate in &key {
            for limb in coordinate.iter().rev() {
                digest.absorb(limb.swap_bytes());
            }
        }
    }
    for (i, lane) in digest.finish().into_iter().enumerate() {
        IO.write_output(i, lane);
    }
    IO.finish()
}

/// A Keccak-256 sponge that absorbs whole 8-byte lanes.
#[cfg(all(target_arch = "riscv64", target_os = "none"))]
#[derive(Default)]
struct Keccak256 {
    state: [u64; 25],
    lane: usize,
}

#[cfg(all(target_arch = "riscv64", target_os = "none"))]
impl Keccak256 {
    /// Lanes in the 136-byte rate.
    const RATE: usize = 17;

    fn absorb(&mut self, lane: u64) {
        self.state[self.lane] ^= lane;
        self.lane += 1;
        if self.lane == Self::RATE {
            Keccak::new().with_f1600(|f1600| f1600(&mut self.state));
            self.lane = 0;
        }
    }

    fn finish(mut self) -> [u64; 4] {
        self.state[self.lane] ^= 0x01;
        self.state[Self::RATE - 1] ^= 0x80 << 56;
        Keccak::new().with_f1600(|f1600| f1600(&mut self.state));
        [self.state[0], self.state[1], self.state[2], self.state[3]]
    }
}

#[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
fn main() {}
