#![no_std]
#![no_main]

use core::mem::MaybeUninit;

#[path = "../common.rs"]
mod common;
#[path = "../keccak_buffers.rs"]
mod keccak_buffers;

const ROUND_CONSTANTS: [u64; 24] = [
    0x0000_0000_0000_0001,
    0x0000_0000_0000_8082,
    0x8000_0000_0000_808a,
    0x8000_0000_8000_8000,
    0x0000_0000_0000_808b,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8009,
    0x0000_0000_0000_008a,
    0x0000_0000_0000_0088,
    0x0000_0000_8000_8009,
    0x0000_0000_8000_000a,
    0x0000_0000_8000_808b,
    0x8000_0000_0000_008b,
    0x8000_0000_0000_8089,
    0x8000_0000_0000_8003,
    0x8000_0000_0000_8002,
    0x8000_0000_0000_0080,
    0x0000_0000_0000_800a,
    0x8000_0000_8000_000a,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8080,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8008,
];
const ROTATIONS: [u32; 25] = [
    0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14,
];

const DESTINATIONS: [usize; 25] = [
    0, 10, 20, 5, 15, 16, 1, 11, 21, 6, 7, 17, 2, 12, 22, 23, 8, 18, 3, 13, 14, 24, 9, 19, 4,
];

#[inline(never)]
fn keccakf(state: &mut [u64; 25]) {
    let mut rotated_storage = MaybeUninit::uninit();
    let rotated: &mut [u64; 25] = keccak_buffers::filled(&mut rotated_storage, 0);
    for constant in &ROUND_CONSTANTS {
        let mut parity_storage = MaybeUninit::uninit();
        let parity: &mut [u64; 5] = keccak_buffers::filled(&mut parity_storage, 0);
        for x in 0..5 {
            for y in 0..5 {
                parity[x] ^= state[x + 5 * y];
            }
        }
        for x in 0..5 {
            let previous = if x == 0 { 4 } else { x - 1 };
            let next = if x == 4 { 0 } else { x + 1 };
            let delta = parity[previous] ^ parity[next].rotate_left(1);
            for y in 0..5 {
                state[x + 5 * y] ^= delta;
            }
        }
        for x in 0..5 {
            for y in 0..5 {
                rotated[DESTINATIONS[x + 5 * y]] =
                    state[x + 5 * y].rotate_left(ROTATIONS[x + 5 * y]);
            }
        }
        for x in 0..5 {
            let next = if x == 4 { 0 } else { x + 1 };
            let after_next = if x >= 3 { x - 3 } else { x + 2 };
            for y in 0..5 {
                state[x + 5 * y] =
                    rotated[x + 5 * y] ^ ((!rotated[next + 5 * y]) & rotated[after_next + 5 * y]);
            }
        }
        state[0] ^= *constant;
    }
}

#[no_mangle]
extern "C" fn guest_main() -> ! {
    let count = common::input();
    let mut state_storage = MaybeUninit::uninit();
    let state = keccak_buffers::filled(&mut state_storage, 0);
    for _ in 0..count {
        keccakf(state);
    }
    common::finish(state[0])
}
