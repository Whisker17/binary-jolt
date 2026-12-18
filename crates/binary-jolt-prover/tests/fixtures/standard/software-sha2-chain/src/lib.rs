#![cfg_attr(feature = "guest", no_std)]

use sha2::{Digest, Sha256};

#[jolt::provable(heap_size = 32768, max_trace_length = 4194304)]
fn software_sha2_chain(input: [u8; 32], num_iters: u32) -> [u8; 32] {
    let mut hash = input;
    for _ in 0..num_iters {
        hash = Sha256::digest(hash).into();
    }
    hash
}
