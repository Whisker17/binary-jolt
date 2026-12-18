#![no_std]
#![no_main]

use core::mem::MaybeUninit;

use jolt_platform::keccak;

#[path = "../common.rs"]
mod common;
#[path = "../keccak_buffers.rs"]
mod keccak_buffers;

#[no_mangle]
extern "C" fn guest_main() -> ! {
    let input = common::input();
    let mut state_storage = MaybeUninit::uninit();
    let state = keccak_buffers::filled(&mut state_storage, 0);
    state[0] = input;
    keccak::keccakf(state);
    let mut message_storage = MaybeUninit::uninit();
    let message = keccak_buffers::filled(&mut message_storage, input);
    keccak::keccakf_xor(state, message);
    let mut left_storage = MaybeUninit::uninit();
    let left = keccak_buffers::filled(&mut left_storage, input);
    let mut right_storage = MaybeUninit::uninit();
    let right = keccak_buffers::filled(&mut right_storage, 0);
    let mut sha3_storage = MaybeUninit::uninit();
    let sha3 = keccak_buffers::filled(&mut sha3_storage, 0);
    let mut legacy_storage = MaybeUninit::uninit();
    let legacy = keccak_buffers::filled(&mut legacy_storage, 0);
    keccak::sha3_256_64(left, right, sha3);
    keccak::keccak256_64(left, right, legacy);
    common::finish(state[0] ^ sha3[0] ^ legacy[0])
}
