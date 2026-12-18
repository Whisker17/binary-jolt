#![no_std]
#![no_main]

#[path = "../common.rs"]
mod common;

#[inline(never)]
fn multiply(mut left: u128, mut right: u128) -> u128 {
    let mut product = 0;
    for _ in 0..128 {
        if right & 1 != 0 {
            product ^= left;
        }
        let carry = left >> 127;
        left <<= 1;
        if carry != 0 {
            left ^= 0x87;
        }
        right >>= 1;
    }
    product
}

#[no_mangle]
extern "C" fn guest_main() -> ! {
    let mut value = u128::from(common::input()) | (1_u128 << 64);
    let left = 5 | (2_u128 << 64);
    let right = 7 | (4_u128 << 64);
    value = multiply(value, left);
    value ^= multiply(left, right);
    value = multiply(value, left) ^ right;
    common::finish(value as u64 ^ (value >> 64) as u64)
}
