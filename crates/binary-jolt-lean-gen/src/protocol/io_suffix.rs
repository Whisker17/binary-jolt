//! The number $a-v_2(h)$ of coordinates of the suffix of the RAM address point on which
//! `io_mask` evaluates `points::lt`, checked against Rust's `io_mask`.

use binary_jolt_verifier::points;
use binary_jolt_verifier::public::io::io_mask;
use common::jolt_device::{JoltDevice, MemoryConfig, MemoryLayout};
use jolt_field::{One, Zero, F128};
use jolt_program::preprocess::PublicIoMemory;
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// The number of coordinates of the I/O suffix, $a-v_2(h)$, at RAM exponent `a` and endpoint
/// `h`, or `None` when it is negative.
fn io_suffix_width(a: usize, h: u128) -> Option<usize> {
    a.checked_sub(usize::try_from(h.trailing_zeros()).ok()?)
}

/// The interior I/O mask endpoints checked at RAM exponent `a`: $2^v$, $3\cdot2^v$ and
/// $2^a-2^v$ for every $v<a$, so every value of $v_2(h)$ below $a$ occurs.
fn interior_endpoints(a: usize) -> Vec<u128> {
    let domain = 1_u128 << a;
    let mut out = Vec::new();
    for v in 0..a {
        for h in [1_u128 << v, 3_u128 << v, domain - (1_u128 << v)] {
            if 0 < h && h < domain && !out.contains(&h) {
                out.push(h);
            }
        }
    }
    out
}

/// Runs `io_mask` on the interval $[0,h)$ for every endpoint of `interior_endpoints(a)`, at a
/// random RAM address point, and compares it with `points::lt` on a suffix of the address
/// against the matching bits of $h$. The start $0$ contributes nothing. The values must agree
/// on the suffix of `io_suffix_width` coordinates and differ on the suffix one coordinate
/// shorter. `lt` on any longer suffix is the same polynomial, because the dropped bits of $h$
/// are zero. No evaluation can tell which longer suffix Rust passes. The two comparisons
/// show that this width is the shortest suffix that gives `io_mask`, which is the suffix
/// that `below` passes (`public/io.rs::below`; it skips the $v_2(h)$ low zero bits).
pub(super) fn check_io_suffix(a: usize) -> Result<(), String> {
    // The memory layout that `MemoryReadBatchSumchecks::for_geometry` uses.
    let memory_layout = MemoryLayout::try_new(&MemoryConfig {
        max_input_size: 0,
        max_output_size: 0,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 0,
        heap_size: 0,
        program_size: Some(8),
    })
    .map_err(|error| format!("MemoryLayout::try_new: {error:?}"))?;
    let mut io = PublicIoMemory::new(&JoltDevice {
        memory_layout,
        ..JoltDevice::default()
    })
    .map_err(|error| format!("PublicIoMemory::new: {error:?}"))?;
    io.segments.clear();
    io.io_mask_start = 0;
    let mut rng = ChaCha8Rng::seed_from_u64(0x10_5f);
    for h in interior_endpoints(a) {
        io.io_mask_end = h;
        let address: Vec<F128> = (0..a)
            .map(|_| F128::from_raw(u128::from(rng.next_u64()) << 64 | u128::from(rng.next_u64())))
            .collect();
        let rust = io_mask(&io, &address).map_err(|error| format!("io_mask: {error:?}"))?;
        let width = io_suffix_width(a, h)
            .filter(|width| (1..=a).contains(width))
            .ok_or_else(|| format!("a - v_2(h) is no suffix width at a = {a}, h = {h}"))?;
        let on_suffix = |width: usize| -> Result<F128, String> {
            let skip = a - width;
            let suffix = address
                .get(skip..)
                .ok_or("the suffix is longer than the address")?;
            let vertex: Vec<F128> = (0..width)
                .map(|bit| {
                    if (h >> (skip + bit)) & 1 == 1 {
                        F128::one()
                    } else {
                        F128::zero()
                    }
                })
                .collect();
            points::lt(suffix, &vertex).map_err(|error| format!("lt: {error:?}"))
        };
        if rust != on_suffix(width)? || rust == on_suffix(width - 1)? {
            return Err(format!(
                "io_mask on [0, {h}) at a = {a} is not lt on the shortest suffix, of \
                 a - v_2(h) = {width} coordinates"
            ));
        }
    }
    Ok(())
}
