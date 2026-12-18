#![no_std]
//! Portable CPU replacements for the corresponding `examples/` workloads.
//! SHA-256 and ECDSA use RustCrypto software implementations instead of custom
//! instructions. Merkle advice becomes four fixed public leaves. All functions
//! accept (count, seed). For SHA-256, ECDSA, and Merkle, count is the number of
//! hash-chain steps, signature verifications, and complete trees respectively.
//! BTreeMap performs one example insert/delete/range computation with count
//! initial entries. Large allocation fills and scans one count-byte Rust buffer
//! (at most 8 MiB minus 16 bytes), without the original std mmap/thread semantics.
//! Fibonacci performs count wrapping u128 recurrence steps. `scaled` repeats a
//! workload without increasing its per-iteration allocation.

extern crate alloc;

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;
use core::hint::black_box;
use k256::ecdsa::{signature::hazmat::PrehashVerifier, Signature, VerifyingKey};
use sha2::{Digest, Sha256};

fn words(bytes: [u8; 32]) -> [u64; 4] {
    core::array::from_fn(|i| u64::from_le_bytes(core::array::from_fn(|j| bytes[i * 8 + j])))
}

fn seed_bytes(seed: u64) -> [u8; 32] {
    let mut bytes = [0; 32];
    for (i, part) in bytes.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        part.copy_from_slice(&seed.wrapping_add(i as u64).to_le_bytes());
    }
    bytes
}

fn iteration_done() {
    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    unsafe {
        extern "C" {
            fn continuations_reset_heap();
        }
        // SAFETY: callers finish and drop every iteration-owned value before
        // entering this function. No returned result owns guest heap storage.
        continuations_reset_heap();
    }
}

pub fn software_sha2_chain(count: u64, seed: u64) -> [u64; 4] {
    let mut hash = seed_bytes(black_box(seed));
    for _ in 0..black_box(count) {
        hash = Sha256::digest(black_box(hash)).into();
    }
    black_box(words(hash))
}

fn be_limbs(limbs: [u64; 4]) -> [u8; 32] {
    let mut bytes = [0; 32];
    for (i, limb) in limbs.into_iter().rev().enumerate() {
        bytes[i * 8..(i + 1) * 8].copy_from_slice(&limb.to_be_bytes());
    }
    bytes
}

#[expect(
    clippy::unwrap_used,
    reason = "fixed example scalars and SEC1 point are valid; failure terminates the benchmark"
)]
fn verify_signature() -> u64 {
    // The fixed prehash/signature/public-key vector from the ECDSA example's
    // host program uses little-endian u64 limbs for each coordinate/scalar.
    let z = black_box([
        0x9088_f7ac_e2ef_cde9,
        0xc484_efe3_7a53_80ee,
        0xa52e_52d7_da7d_abfa,
        0xb94d_27b9_934d_3e08,
    ]);
    let r = black_box([
        0xb8fc_413b_4b96_7ed8,
        0x248d_4b0b_2829_ab00,
        0x587f_6929_6af3_cd88,
        0x3a5d_6a38_6e6c_f7c0,
    ]);
    let s = black_box([
        0x66a8_2f27_4e3d_cafc,
        0x299a_0248_6be4_0321,
        0x6212_d714_118f_617e,
        0x9d45_2f63_cf91_018d,
    ]);
    let x = black_box([
        0x0012_563f_32ed_0216,
        0xee00_716a_f6a7_3670,
        0x91fc_70e3_4e00_e6c8,
        0xeeb6_be8b_9e68_868b,
    ]);
    let y = black_box([
        0x4780_de3d_5fda_972d,
        0xcb1b_42d7_2491_e47f,
        0xdc7f_3126_2e4b_a2b7,
        0xdc7b_004d_3bb2_800d,
    ]);
    let signature = Signature::from_scalars(be_limbs(r), be_limbs(s)).unwrap();
    // k256's verifier requires low-S; (r, n-s) verifies the same ECDSA equation.
    let signature = signature.normalize_s().unwrap_or(signature);
    let mut encoded = [0; 65];
    encoded[0] = 4;
    encoded[1..33].copy_from_slice(&be_limbs(x));
    encoded[33..].copy_from_slice(&be_limbs(y));
    let key = VerifyingKey::from_sec1_bytes(&encoded).unwrap();
    u64::from(key.verify_prehash(&be_limbs(z), &signature).is_ok())
}

pub fn software_secp256k1_ecdsa_verify(count: u64, seed: u64) -> [u64; 4] {
    let mut valid = 0u64;
    let mut checksum = black_box(seed);
    for i in 0..black_box(count) {
        let result = black_box(verify_signature());
        assert_eq!(result, 1, "the example ECDSA signature must verify");
        valid = valid.wrapping_add(result);
        checksum = checksum.rotate_left(7).wrapping_add(result ^ i);
        iteration_done();
    }
    black_box([valid, checksum, count, seed])
}

fn wyhash64(mut x: u64) -> u64 {
    x ^= x >> 32;
    x = x.wrapping_mul(0xd6e8_feb8_6659_fd93);
    x ^= x >> 32;
    x = x.wrapping_mul(0xd6e8_feb8_6659_fd93);
    x
}

fn map_iteration(n: u64, seed: u64) -> u128 {
    let mut map = BTreeMap::new();
    let mut inserted_keys = Vec::with_capacity(n as usize);
    for i in 0..n {
        let key = wyhash64(i.wrapping_add(seed));
        inserted_keys.push(key);
        let _ = map.insert(key, i);
    }
    for key in inserted_keys.iter().take((n / 4) as usize) {
        let _ = map.remove(key);
    }
    for i in 0..n / 2 {
        let _ = map.insert(wyhash64((i + n * 2).wrapping_add(seed)), i + n);
    }
    let mut range_sum = 0u64;
    if let (Some((&min, _)), Some((&max, _))) = (map.first_key_value(), map.last_key_value()) {
        let width = (max - min) / 4;
        for (_, value) in map.range(min + width..min + width * 2) {
            range_sum = range_sum.wrapping_add(*value);
        }
    }
    (map.len() as u128).wrapping_add(u128::from(range_sum))
}

pub fn btreemap(count: u64, seed: u64) -> [u64; 4] {
    let checksum = black_box(map_iteration(black_box(count), black_box(seed)));
    iteration_done();
    black_box([checksum as u64, (checksum >> 64) as u64, count, seed])
}

fn merkle_iteration() -> [u8; 32] {
    let leaves = black_box([[0u8; 32], [1; 32], [2; 32], [3; 32]]);
    let hashes: [[u8; 32]; 4] = leaves.map(|leaf| Sha256::digest(leaf).into());
    let mut pair = [0; 64];
    pair[..32].copy_from_slice(&hashes[0]);
    pair[32..].copy_from_slice(&hashes[1]);
    let left: [u8; 32] = Sha256::digest(pair).into();
    pair[..32].copy_from_slice(&hashes[2]);
    pair[32..].copy_from_slice(&hashes[3]);
    let right: [u8; 32] = Sha256::digest(pair).into();
    pair[..32].copy_from_slice(&left);
    pair[32..].copy_from_slice(&right);
    Sha256::digest(pair).into()
}

pub fn software_merkle_tree(count: u64, seed: u64) -> [u64; 4] {
    let mut output = words(seed_bytes(black_box(seed)));
    for i in 0..black_box(count) {
        let root = words(black_box(merkle_iteration()));
        for j in 0..4 {
            output[j] = output[j].rotate_left(11).wrapping_add(root[j] ^ i);
        }
    }
    black_box(output)
}

fn allocation_iteration(bytes: usize, seed: u64) -> u64 {
    let mut buffer = black_box(vec![0u8; bytes]);
    for (i, byte) in buffer.iter_mut().enumerate() {
        *byte = seed.wrapping_add(i as u64) as u8;
    }
    let _ = black_box(&buffer);
    buffer
        .iter()
        .fold(0u64, |sum, byte| sum.wrapping_add(u64::from(*byte)))
}

pub fn portable_large_alloc(count: u64, seed: u64) -> [u64; 4] {
    assert!(
        count <= (8 << 20) - 16,
        "allocation exceeds guest heap budget"
    );
    let checksum = black_box(allocation_iteration(
        black_box(count) as usize,
        black_box(seed),
    ));
    iteration_done();
    black_box([checksum, count, seed, 8 << 20])
}

pub fn fibonacci(count: u64, seed: u64) -> [u64; 4] {
    let mut a = u128::from(black_box(seed));
    let mut b = 1u128;
    for _ in 0..black_box(count) {
        let next = black_box(a.wrapping_add(b));
        a = b;
        b = next;
    }
    black_box([a as u64, (a >> 64) as u64, b as u64, (b >> 64) as u64])
}

/// Repeats one workload with bounded per-iteration storage. Scale one preserves
/// the unscaled output; later repetitions vary the seed and fold every result.
pub fn scaled(workload: fn(u64, u64) -> [u64; 4], count: u64, seed: u64, scale: u64) -> [u64; 4] {
    assert!(scale > 0, "input scale must be positive");
    let mut output = workload(black_box(count), black_box(seed));
    for i in 1..black_box(scale) {
        let next = workload(black_box(count), black_box(seed.wrapping_add(i)));
        for (word, value) in output.iter_mut().zip(next) {
            *word = word.rotate_left(7).wrapping_add(value);
        }
    }
    black_box(output)
}
