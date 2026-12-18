#![expect(
    unsafe_code,
    clippy::unwrap_used,
    reason = "single-word conformance vectors"
)]

use binary_jolt_integer::{smallest_small_prime_factor, strong_probable_prime, SMALL_PRIMES};
use jolt_field::F128;

use super::{Modulus, PrimeConstants, PrimeWord};
use crate::native_suite::extent;

#[repr(u32)]
#[derive(Debug, Clone, Copy)]
enum Sum {
    Products = 9,
    Scaled,
    Signed,
}

#[repr(C)]
struct Launch {
    constants: PrimeConstants,
    a: u64,
    b: u64,
    out: u64,
    len: u64,
    operation: Sum,
    doublings: u32,
}

const _: () = assert!(size_of::<Launch>() == 96);

unsafe extern "C" {
    fn binary_jolt_prime_host(args: *const Launch);
    fn binary_jolt_prime_mul_unreduced_host(
        constants: *const PrimeConstants,
        a: *const PrimeWord,
        b: *const PrimeWord,
        out: *mut PrimeWord,
        top: *mut u64,
        len: u64,
    );
    fn binary_jolt_f128_product_sum_host(
        a: *const PrimeWord,
        b: *const PrimeWord,
        len: u64,
        out: *mut PrimeWord,
    );
    #[cfg(feature = "cuda")]
    fn binary_jolt_prime_launch(stream: *mut std::ffi::c_void, args: *const Launch) -> i32;
}

fn next_u128(seed: &mut u128) -> u128 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

fn moduli() -> Vec<u128> {
    let mut values = vec![
        (1 << 64) + 1,
        (1 << 64) + 13,
        (1 << 65) - 1,
        (1 << 114) + 1,
        (1 << 119) + 33,
        (1 << 126) - 1,
        (1 << 126) + 1,
        (1 << 127) - 1,
        (1 << 127) + 1,
        u128::MAX - 158,
        u128::MAX - 2,
        u128::MAX,
    ];
    let mut seed = 0x73f2_9364_7bcd_0e51_a908_3102_4937_129bu128;
    for _ in 0..extent(12, 0) {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        let mut candidate = seed | (1 << 64) | 1;
        loop {
            let modulus = Modulus::new(candidate).unwrap();
            if smallest_small_prime_factor(candidate).is_none()
                && SMALL_PRIMES
                    .iter()
                    .all(|&base| strong_probable_prime(&modulus, u128::from(base)).unwrap())
            {
                values.push(candidate);
                break;
            }
            candidate = candidate.checked_add(2).unwrap();
        }
    }
    values
}

fn vectors(mut run: impl FnMut(Launch, [u128; 2]) -> u128) {
    for q in moduli() {
        let modulus = Modulus::new(q).unwrap();
        let constants = PrimeConstants::new(&modulus);
        modulus.with_proof_prime(|fq| {
            let x = fq.mul(fq.reduce_u128(q - 1), fq.inverse(fq.radix()).unwrap());
            let signed = fq.mul(x, fq.from_u64(u64::MAX));
            for (operation, rhs, doublings, term) in [
                (Sum::Products, q - 1, 62, fq.mul(x, x)),
                (
                    Sum::Scaled,
                    u128::MAX,
                    62,
                    fq.mul(x, fq.reduce_u128(u128::MAX)),
                ),
                (Sum::Signed, u128::from(u64::MAX), 63, signed),
                (Sum::Signed, (1 << 65) - 1, 63, fq.neg(signed)),
            ] {
                let args = Launch {
                    constants,
                    a: 0,
                    b: 0,
                    out: 0,
                    len: 1,
                    operation,
                    doublings,
                };
                let sum = fq.mul(term, fq.reduce_u128(1 << doublings));
                let expected = fq.to_canonical(fq.mul(sum, fq.radix()));
                assert_eq!(
                    run(args, [q - 1, rhs]),
                    expected,
                    "q={q} {operation:?} {rhs}"
                );
            }
        });
    }
}

// keep: (c) doubling the largest products reaches the advertised carry limits.
#[test]
fn prime_carry_limits() {
    vectors(|mut args, values| {
        let [a, b] = values.map(PrimeWord::new);
        let mut out = PrimeWord::default();
        args.a = (&raw const a) as u64;
        args.b = (&raw const b) as u64;
        args.out = (&raw mut out) as u64;
        // SAFETY: the synchronous probe borrows two inputs and writes one word.
        unsafe { binary_jolt_prime_host(&raw const args) };
        out.value()
    });
}

// keep: (c) device carry propagation must match the ring at accumulator capacity.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an NVIDIA device"]
fn native_prime_carry_limits() {
    use crate::device::{Device, DeviceTable, Shape};

    let mut shape = Shape::new(0, 1, Vec::new());
    let input = shape.table::<F128>(2, 0..=0).unwrap();
    let result = shape.table::<F128>(1, 0..=0).unwrap();
    let ctx = Device::new(0, &shape).unwrap().begin().unwrap();
    vectors(|mut args, values| {
        let words = DeviceTable::from_host(&ctx, input, &values.map(F128::from_raw)).unwrap();
        let out = ctx.reserve(result, 1).unwrap();
        args.a = words.device().addr() as u64;
        args.b = args.a + 16;
        args.out = out.device_mut().addr() as u64;
        ctx.launch("prime carry limits", [&words, &out].into_iter(), |stream| {
            // SAFETY: both input words and the output lease live through readback.
            unsafe { binary_jolt_prime_launch(stream, &raw const args) }
        })
        .unwrap();
        out.to_host().unwrap()[0].to_raw()
    });
}

// keep: (c) 32-bit CIOS Montgomery reduction preserves carry and [0, 2q) bounds.
#[test]
fn prime_mul_unreduced_preserves_carry_and_lazy_bounds() {
    let mut saw_top_carry = false;
    for q in moduli() {
        let modulus = Modulus::new(q).unwrap();
        let constants = PrimeConstants::new(&modulus);
        modulus.with_proof_prime(|fq| {
            let inv_r = fq.inverse(fq.radix()).unwrap();
            let mut seed = q ^ 0x9e37_79b9_7f4a_7c15;
            let mut pairs = vec![
                (0u128, 0u128),
                (0, q - 1),
                (q - 1, q - 1),
                (u128::MAX, q - 1),
                (q - 1, u128::MAX),
                (u128::MAX, constants.r2.value()),
                (u64::MAX as u128, q - 1),
                ((1u128 << 32) - 1, q - 1),
                (1u128 << 96, q - 1),
            ];
            for _ in 0..64 {
                let x = next_u128(&mut seed) % q;
                let y = next_u128(&mut seed);
                pairs.push((x, y));
                pairs.push((y, x));
            }
            if q < 1 << 126 {
                for &(x, y) in &[(q - 1, q - 1), (0, q - 1), (1, q - 2)] {
                    pairs.push((x + q, y + q));
                }
            }
            let a: Vec<_> = pairs.iter().map(|&(x, _)| PrimeWord::new(x)).collect();
            let b: Vec<_> = pairs.iter().map(|&(_, y)| PrimeWord::new(y)).collect();
            let mut out = vec![PrimeWord::default(); pairs.len()];
            let mut top = vec![0u64; pairs.len()];
            // SAFETY: all buffers are owned, non-overlapping, and sized to pairs.len().
            unsafe {
                binary_jolt_prime_mul_unreduced_host(
                    &raw const constants,
                    a.as_ptr(),
                    b.as_ptr(),
                    out.as_mut_ptr(),
                    top.as_mut_ptr(),
                    pairs.len() as u64,
                );
            }
            for ((&(x, y), &low), &carry) in pairs.iter().zip(&out).zip(&top) {
                assert!(carry <= 1, "q={q}, x={x}, y={y}, carry={carry}");
                saw_top_carry |= carry == 1;
                let low_v = low.value();
                let reduced = if carry == 1 {
                    assert!(q >= 1u128 << 127 && low_v < q.wrapping_mul(2), "q={q}");
                    low_v.wrapping_sub(q)
                } else {
                    assert!(low_v.checked_sub(q).is_none_or(|rem| rem < q), "q={q}");
                    low_v % q
                };
                let expected =
                    fq.to_canonical(fq.mul(fq.mul(fq.reduce_u128(x), fq.reduce_u128(y)), inv_r));
                assert_eq!(reduced, expected, "q={q}, x={x}, y={y}");
            }
        });
    }
    assert!(saw_top_carry, "expected carry=1 on high-bit moduli");
}

// keep: (c) six-accumulator F128ProductSum matches CPU F128 on edge cases and batches.
#[test]
fn f128_product_sum_matches_cpu_on_edge_cases() {
    let edges: &[u128] = &[
        0,
        1,
        2,
        3,
        1 << 63,
        1 << 64,
        (1 << 64) | 1,
        1 << 121,
        1 << 126,
        1 << 127,
        u64::MAX as u128,
        (u64::MAX as u128) << 64,
        u128::MAX,
        0x0123_4567_89ab_cdef_0123_4567_89ab_cdef,
        0xfedc_ba98_7654_3210_fedc_ba98_7654_3210,
    ];
    let run = |pairs: &[(u128, u128)]| {
        let a: Vec<_> = pairs.iter().map(|&(x, _)| PrimeWord::new(x)).collect();
        let b: Vec<_> = pairs.iter().map(|&(_, y)| PrimeWord::new(y)).collect();
        let mut out = PrimeWord::default();
        // SAFETY: buffers are owned, aligned to 8 bytes, and sized to pairs.len().
        unsafe {
            binary_jolt_f128_product_sum_host(
                a.as_ptr(),
                b.as_ptr(),
                pairs.len() as u64,
                &raw mut out,
            );
        }
        let expected = pairs.iter().fold(F128::from_raw(0), |acc, &(x, y)| {
            acc + F128::from_raw(x) * F128::from_raw(y)
        });
        assert_eq!(out.value(), expected.to_raw());
    };
    run(&[]);
    for &x in edges {
        for &y in edges {
            run(&[(x, y)]);
        }
    }
    let mut seed = 0x243f_6a88_85a3_08d3_1319_8a2e_0370_7344u128;
    for len in [2, 3, 7, 64, 257] {
        let mut pairs: Vec<_> = (0..len)
            .map(|i| {
                if i < edges.len() {
                    (edges[i], edges[edges.len() - 1 - i])
                } else {
                    (next_u128(&mut seed), next_u128(&mut seed))
                }
            })
            .collect();
        run(&pairs);
        pairs.reverse();
        run(&pairs);
    }
}
