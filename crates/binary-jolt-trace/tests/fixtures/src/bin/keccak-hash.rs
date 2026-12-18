#![no_std]
#![no_main]

use core::{
    mem::MaybeUninit,
    ptr::{read_volatile, write_volatile},
    slice,
};

use jolt_platform::keccak::hash::{self, Intrinsics};

#[path = "../common.rs"]
mod common;

fn word(index: usize) -> u64 {
    (index as u64).rotate_left(17) ^ 0xa5a5_5a5a_1234_5678
}
fn checksum([a, b, c, d]: [u64; 4]) -> u64 {
    a ^ b.rotate_left(13) ^ c.rotate_left(29) ^ d.rotate_left(47)
}

// Compiler-generated aggregate copies must use RV64I, including when linked
// core/compiler_builtins were compiled for the target's RV64IMAC defaults.
#[no_mangle]
unsafe extern "C" fn memcpy(destination: *mut u8, source: *const u8, count: usize) -> *mut u8 {
    for offset in 0..count {
        // SAFETY: the compiler's memcpy contract supplies readable/writable,
        // nonoverlapping regions of count bytes. Volatility prevents recursion.
        unsafe {
            let byte = read_volatile(source.add(offset));
            write_volatile(destination.add(offset), byte);
        }
    }
    destination
}

#[no_mangle]
extern "C" fn guest_main() -> ! {
    let case = common::input();
    let mut calls = Intrinsics;
    let digest = if case < 2 {
        let left = core::array::from_fn(|index| word(index));
        let right = core::array::from_fn(|index| word(index + 4));
        if case == 0 {
            hash::sha3_node(&mut calls, &left, &right)
        } else {
            hash::keccak_node(&mut calls, &left, &right)
        }
    } else if case < 4 {
        let mut storage = MaybeUninit::<[u64; 64]>::uninit();
        let words = storage.as_mut_ptr().cast::<u64>();
        for index in 0..64 {
            // SAFETY: each of the 64 aligned words is initialized exactly once.
            unsafe {
                write_volatile(words.add(index), word(index));
            }
        }
        // SAFETY: all 64 elements were initialized and storage remains exclusive.
        let words = unsafe { storage.assume_init_ref() };
        if case == 2 {
            hash::sha3_256_words(&mut calls, words)
        } else {
            hash::keccak256_words(&mut calls, words)
        }
    } else {
        let mut storage = MaybeUninit::<[u64; 35]>::uninit();
        let words = storage.as_mut_ptr().cast::<u64>();
        for index in 0..35 {
            // SAFETY: each aligned source word is initialized exactly once.
            unsafe {
                write_volatile(words.add(index), word(index));
            }
        }
        // SAFETY: the initialized 280-byte source lives through the hash call.
        let bytes = unsafe { slice::from_raw_parts(words.cast::<u8>(), 280) };
        let len = match case {
            4 | 9 => 135,
            5 | 10 => 136,
            6 | 11 => 137,
            7 => 0,
            _ => 272,
        };
        let bytes = &bytes[3..3 + len];
        if case < 9 {
            hash::sha3_256(&mut calls, bytes)
        } else {
            hash::keccak256(&mut calls, bytes)
        }
    };
    common::finish(checksum(digest))
}
