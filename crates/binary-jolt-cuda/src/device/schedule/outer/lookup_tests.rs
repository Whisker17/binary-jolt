//! The row and decode lookups of `cuda/outer/lookup.cuh`, built and read on the
//! host by `cuda/outer/lookup_host.cpp`, against the row moments and the decode
//! lift computed field product by field product from their definitions.
#![expect(
    unsafe_code,
    reason = "the host conformance FFI reads and writes fixed-size test arrays"
)]
#![expect(clippy::unwrap_used, reason = "fixture failures fail the test")]

use jolt_field::F128;

use super::super::equality;

extern "C" {
    fn binary_jolt_outer_row_lookup(
        round: u32,
        pairs: bool,
        resident: bool,
        low: *const F128,
        high: *const F128,
        theta: *const F128,
        words: *const [u64; 3],
        flags: *const u8,
        count: u32,
        corrupt: u32,
        out: *mut [F128; 3],
    ) -> bool;
    fn binary_jolt_outer_decode_lookup(
        low: *const F128,
        words: *const u64,
        count: u32,
        out: *mut F128,
    );
    fn binary_jolt_outer_resident_lookup(
        low: *const F128,
        theta: *const F128,
        words: *const [u64; 3],
        flags: *mut u8,
        count: u32,
        out: *mut [F128; 3],
    );
}

const ZERO: F128 = F128::from_raw(0);
/// No table entry: the lookups read the tables as built.
const INTACT: u32 = u32::MAX;

fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn field(seed: u64) -> F128 {
    F128::from_raw(u128::from(mix(seed)) << 64 | u128::from(mix(!seed)))
}

fn bit(word: u64, row: usize) -> F128 {
    F128::from_raw(u128::from((word >> row) & 1))
}

/// Random words, flag pairs and the all-zero, all-one and alternating words.
fn cycles(seed: u64, count: usize) -> (Vec<[u64; 3]>, Vec<u8>) {
    let edges = [
        0,
        u64::MAX,
        0x5555_5555_5555_5555,
        0xF0F0_F0F0_F0F0_F0F0,
        1,
        1 << 63,
    ];
    let mut words = Vec::with_capacity(count);
    let mut flags = Vec::with_capacity(count);
    for k in 0..count as u64 {
        let draw = |lane: u64| {
            let pick = mix(seed ^ k << 8 ^ lane);
            if pick.is_multiple_of(8) {
                edges[(pick >> 8) as usize % edges.len()]
            } else {
                mix(pick)
            }
        };
        words.push([draw(1), draw(2), draw(3)]);
        flags.push((mix(seed ^ k << 8 ^ 4) & 3) as u8);
    }
    (words, flags)
}

/// Round `round`'s moments of one cycle from the definitions: with `W = 2^round`,
/// `X_b(y) = sum_x low[x] X[x + W (2y + b)]`, `theta` added to `B_0(0)` by
/// `right_key`, and `high[0] theta` added to the first moment by `less_than`.
fn moments(
    round: usize,
    low: &[F128],
    high: &[F128],
    theta: F128,
    words: [u64; 3],
    flags: u8,
) -> [F128; 3] {
    let width = 1 << round;
    let side = |word: u64, b: usize, y: usize| {
        (0..width).fold(ZERO, |sum, x| {
            sum + low[x] * bit(word, x + width * (2 * y + b))
        })
    };
    let [a, b, c] = words;
    let mut sums = [ZERO; 3];
    for (y, &weight) in high.iter().enumerate().take(32 / width) {
        let (a0, a1, b1) = (side(a, 0, y), side(a, 1, y), side(b, 1, y));
        let mut b0 = side(b, 0, y);
        if y == 0 && flags & 1 == 1 {
            b0 += theta;
        }
        sums[0] += weight * (a0 * b0 + side(c, 0, y));
        sums[1] += weight * ((a0 + a1) * (b0 + b1));
        sums[2] += weight * (a1 * b1 + side(c, 1, y));
    }
    if flags & 2 == 2 {
        sums[0] += high[0] * theta;
    }
    sums
}

fn looked_up(
    round: u32,
    pairs: bool,
    resident: bool,
    weights: (&[F128], &[F128], F128),
    (words, flags): (&[[u64; 3]], &[u8]),
    corrupt: u32,
) -> Vec<[F128; 3]> {
    let (low, high, theta) = weights;
    assert!(low.len() >= 64 && high.len() >= 32 && words.len() == flags.len());
    let mut out = vec![[ZERO; 3]; words.len()];
    // SAFETY: `low` and `high` hold the 64 and 32 fields the host reads, and
    // `words`, `flags` and `out` hold `count` entries each.
    let done = unsafe {
        binary_jolt_outer_row_lookup(
            round,
            pairs,
            resident,
            low.as_ptr(),
            high.as_ptr(),
            &raw const theta,
            words.as_ptr(),
            flags.as_ptr(),
            u32::try_from(words.len()).unwrap(),
            corrupt,
            out.as_mut_ptr(),
        )
    };
    assert!(done, "round {round} pairs {pairs} refused");
    out
}

// keep: (a) every row round's lookups, from the chunk tables and from the pair tables of rounds 1 to 3, equal the moments computed from their definitions, and a corrupted table entry changes them
#[test]
fn outer_row_lookups_match_the_moments() {
    let (words, flags) = cycles(0x51, 1024);
    for round in 0..6_u32 {
        let seed = u64::from(round) << 32;
        // The rows a round binds read `low[..2^round]`; round 0 binds none.
        let mut low: Vec<F128> = (0..64).map(|k| field(seed ^ 0x100 ^ k)).collect();
        if round == 0 {
            low[0] = F128::from_raw(1);
        }
        let high: Vec<F128> = (0..32).map(|k| field(seed ^ 0x200 ^ k)).collect();
        let theta = field(seed ^ 0x300);
        let expected: Vec<[F128; 3]> = words
            .iter()
            .zip(&flags)
            .map(|(&w, &f)| moments(round as usize, &low, &high, theta, w, f))
            .collect();
        let kinds: &[bool] = if (1..=3).contains(&round) {
            &[false, true]
        } else {
            &[false]
        };
        for &pairs in kinds {
            let weights = (low.as_slice(), high.as_slice(), theta);
            let cycles = (words.as_slice(), flags.as_slice());
            let got = looked_up(round, pairs, false, weights, cycles, INTACT);
            for (k, (got, expected)) in got.iter().zip(&expected).enumerate() {
                assert_eq!(got, expected, "round {round} pairs {pairs} cycle {k}");
            }
            let corrupted = looked_up(round, pairs, false, weights, cycles, 0);
            assert_ne!(
                corrupted, expected,
                "round {round} pairs {pairs}: entry 0 unread"
            );
        }
    }
}

// keep: (c) the checked-word shortcuts preserve all three row moments.
#[test]
fn outer_resident_row_lookups_match_the_moments() {
    let (mut words, mut flags) = cycles(0x53, 512);
    for ([a, b, c], flag) in words.iter_mut().zip(&mut flags) {
        let right_key = *flag & 1 != 0 && (*a == 0 || *a == u64::MAX);
        let less_than = right_key && *a & 1 != 0;
        *flag = u8::from(right_key) | (u8::from(less_than) << 1);
        *c = *a & *b;
    }
    let mut low: Vec<F128> = (0..64).map(|k| field(0x500 ^ k)).collect();
    let high: Vec<F128> = (0..32).map(|k| field(0x600 ^ k)).collect();
    let theta = field(0x700);
    for round in (0..4).rev() {
        if round == 0 {
            low[0] = F128::from_raw(1);
        }
        let got = looked_up(
            round,
            round > 0,
            true,
            (&low, &high, theta),
            (&words, &flags),
            INTACT,
        );
        for ((&words, &flags), got) in words.iter().zip(&flags).zip(got) {
            assert_eq!(
                got,
                moments(round as usize, &low, &high, theta, words, flags)
            );
        }
    }
}

// keep: (a) the decode byte tables lift every word to the sum of `low` over its set rows
#[test]
fn outer_decode_lookups_match_the_lift() {
    let low: Vec<F128> = (0..64).map(|k| field(0x400 ^ k)).collect();
    let (words, _) = cycles(0x52, 512);
    let words = words.as_flattened();
    let mut out = vec![ZERO; words.len()];
    // SAFETY: `low` holds 64 fields; `words` and `out` hold `count` entries each.
    unsafe {
        binary_jolt_outer_decode_lookup(
            low.as_ptr(),
            words.as_ptr(),
            u32::try_from(words.len()).unwrap(),
            out.as_mut_ptr(),
        );
    }
    for (&word, got) in words.iter().zip(&out) {
        let expected = (0..64).fold(ZERO, |sum, x| sum + low[x] * bit(word, x));
        assert_eq!(*got, expected, "word {word:#x}");
    }
}

// keep: (c) a constant checked lane operand cancels all row moments and
// determines the bound C lane, including the right-key and less-than terms.
#[test]
fn outer_resident_constant_operand_preserves_bound_lanes() {
    let (a, b) = (0x5555_5555_5555_5555, 0xf0f0_f0f0_f0f0_f0f0);
    let words = [
        [0, 0, 0],
        [0, b, 0],
        [u64::MAX, b, b],
        [a, 0, 0],
        [a, u64::MAX, a],
        [u64::MAX, u64::MAX, u64::MAX],
        [a, b, a & b],
    ];
    let flags = [0, 1, 3, 0, 0, 0, 0];
    let mut encoded = flags;
    let mut out = [[ZERO; 3]; 7];
    let point: [F128; 6] = std::array::from_fn(|k| field(k as u64));
    let low = equality(&point);
    let theta = F128::from_raw(32) * low[0];
    // SAFETY: the FFI reads the 64 equality weights and theta, and
    // reads or writes seven entries of each cycle table.
    unsafe {
        binary_jolt_outer_resident_lookup(
            low.as_ptr(),
            &raw const theta,
            words.as_ptr(),
            encoded.as_mut_ptr(),
            7,
            out.as_mut_ptr(),
        );
    }
    assert_eq!(encoded, [8, 17, 19, 32, 32, 48, 0]);
    for ((words, flags), actual) in words.into_iter().zip(flags).zip(out) {
        let mut bound = words.map(|word| (0..64).map(|x| low[x] * bit(word, x)).sum::<F128>());
        if flags & 1 != 0 {
            bound[1] += theta;
        }
        if flags & 2 != 0 {
            bound[2] += theta;
        }
        assert_eq!(actual, bound);
    }
    for round in 0..6 {
        let low = equality(&point[..round]);
        let high = equality(&point[round + 1..]);
        let theta = F128::from_raw(32) * low[0];
        for (words, flags) in words[..6].iter().copied().zip(flags) {
            assert_eq!(moments(round, &low, &high, theta, words, flags), [ZERO; 3]);
        }
    }
}

// keep: (c) warp-coalesced bind/store/pair shuffles in outer.cu match scalar pair order
#[test]
fn warp_coalesced_outer_shuffles_match_scalar_pairs() {
    let r = field(0x99);
    let bind = |lo: F128, hi: F128| lo + r * (lo + hi);
    let input: [F128; 128] = std::array::from_fn(|i| field(0x1000 + i as u64));
    let expected: [F128; 64] = std::array::from_fn(|m| bind(input[2 * m], input[2 * m + 1]));
    let half = |off: usize| {
        let send: [F128; 32] =
            std::array::from_fn(|l| input[off + 32 * usize::from(l & 1 == 0) + l]);
        let bound: [F128; 32] = std::array::from_fn(|l| {
            let (lo, hi) = if l & 1 != 0 {
                (send[l ^ 1], input[off + 32 + l])
            } else {
                (input[off + l], send[l ^ 1])
            };
            bind(lo, hi)
        });
        let stored: [F128; 32] = std::array::from_fn(|l| bound[((l & 15) << 1) | (l >> 4)]);
        (bound, stored)
    };
    let ((b01, out0), (b23, out1)) = (half(0), half(64));
    assert_eq!((&out0[..], &out1[..]), (&expected[..32], &expected[32..]));
    let send2: [F128; 32] = std::array::from_fn(|l| if l & 2 != 0 { b01[l] } else { b23[l] });
    for l in 0..32 {
        let pair_id = ((l & 2) << 3) | ((l & 1) << 3) | (l >> 2);
        let pair = if l & 2 != 0 {
            (send2[l ^ 2], b23[l])
        } else {
            (b01[l], send2[l ^ 2])
        };
        assert_eq!(pair, (expected[2 * pair_id], expected[2 * pair_id + 1]));
    }
}
