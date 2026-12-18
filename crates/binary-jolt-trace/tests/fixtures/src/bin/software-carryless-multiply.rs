#![no_std]
#![no_main]

#[path = "../common.rs"]
mod common;

#[no_mangle]
extern "C" fn guest_main() -> ! {
    let left = common::input();
    let mut right = 0x8000_0000_0000_0001_u64;
    let mut shifted = u128::from(left);
    let mut product = 0_u128;
    for _ in 0..64 {
        if right & 1 != 0 {
            product ^= shifted;
        }
        shifted <<= 1;
        right >>= 1;
    }
    common::finish(product as u64 ^ (product >> 64) as u64 ^ (product >> 63) as u64)
}
