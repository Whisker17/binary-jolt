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
    let count = common::input();
    let mut state_storage = MaybeUninit::uninit();
    let state = keccak_buffers::filled(&mut state_storage, 0);
    for _ in 0..count {
        keccak::keccakf(state);
    }
    common::finish(state[0])
}
