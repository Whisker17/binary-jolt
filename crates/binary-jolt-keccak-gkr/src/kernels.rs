// Adapted from leanEthereum/leanVM at 5bd58de3; includes 8216589d, dd51f0f5.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! The bit-level kernels of the layer prover, over one block position at a time: the 32 packs of
//! one bit position of one block.
//!
//! x86 uses AVX2 or AVX-512, Arm uses NEON. With GFNI, Skip can work on byte residues.

#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "aes"))))]
use crate::primitives::packed::gf2_64::mul_wide;

use crate::primitives::packed::FIELD_WORDS;
use crate::rmfe::RMFE;
use crate::witness::BLOCK_WORDS;

/// Packs in a block position.
pub const PACKS: usize = 2 * GROUP;
/// Packs the bit-level rounds fold together: half a block.
pub const GROUP: usize = 1 << SKIP;
/// Variables indexing the packs of a group.
pub const SKIP: usize = 4;
/// Points of `{0, 1, infinity}^SKIP`, and those of them with a coordinate at infinity.
pub const TERNARY: usize = 3usize.pow(4);
pub const MIXED: usize = TERNARY - GROUP;
/// The mixed points of a block position's two groups, rounded up to whole vectors.
pub const MIXED_PADDED: usize = (2 * MIXED).next_multiple_of(8);
/// Lanes in each vector of values on the low two Boolean variables.
const VECTOR_LANES: usize = 4;
/// New high-variable vectors, beyond the four Boolean assignments.
const NEW_VECTORS: usize = HIGH.len() - VECTOR_LANES;
/// Start of the low-variable mixed points after the new vectors' Boolean points.
pub(crate) const LOW_AT: usize = VECTOR_LANES * NEW_VECTORS;
/// Start of each high-variable vector's sum over all four low-variable lanes.
pub(crate) const SUMS_AT: usize = LOW_AT + VECTOR_LANES * HIGH.len();
/// Whole-vector outputs per group; the remaining lane sums share a final vector.
const VECTOR_OUTPUTS: usize = MIXED - 1;
/// Start of the last output of each group.
const LAST_AT: usize = 2 * VECTOR_OUTPUTS;
// The extension equations are fixed to four variables, split two by two.
const _: () = assert!(SKIP == 4 && SUMS_AT + HIGH.len() == MIXED);
const _: () = assert!(VECTOR_OUTPUTS.is_multiple_of(VECTOR_LANES) && LAST_AT + 2 <= MIXED_PADDED);

/// The points of `{0, 1, infinity}^2` of the high two variables, with infinity as 2, in the
/// order [`extend_group`] builds their values: the four binary points, then the mixed ones.
const HIGH: [(usize, usize); 9] = [
    (0, 0),
    (1, 0),
    (0, 1),
    (1, 1),
    (2, 0),
    (2, 1),
    (0, 2),
    (1, 2),
    (2, 2),
];
/// The mixed points of the low two variables, in the order their values fill a vector.
const LOW_MIXED: [(usize, usize); 4] = [(2, 0), (2, 1), (0, 2), (1, 2)];

/// The mixed slot of output `i` of group `half` of a block position: each group's first 64 outputs
/// are whole vectors, and their last outputs share a pair of slots.
#[inline(always)]
pub const fn mixed_slot(half: usize, i: usize) -> usize {
    if i < VECTOR_OUTPUTS {
        VECTOR_OUTPUTS * half + i
    } else {
        LAST_AT + half
    }
}

/// Extend one group's values on the binary cube to the mixed points of `{0, 1, infinity}^SKIP`:
/// along each variable, the value at infinity is the sum of the two others.
///
/// The values are four vectors of four, the high two variables across the vectors and the low
/// two within them. Across, there are nine vectors, five of them new. Within each of the nine,
/// the low variables have five mixed points: four filling a vector, and the sum of all four
/// lanes. The outputs are the new vectors' binary points, every vector's four low mixed points,
/// then every vector's lane sum; [`mixed_points`] names each by its ternary digits.
#[cfg(any(
    test,
    not(any(
        all(
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "gfni"
        ),
        all(target_arch = "aarch64", target_feature = "aes")
    ))
))]
pub fn extend_group(v: &[u32; GROUP]) -> [u32; MIXED] {
    let q = |k: usize| -> [u32; 4] { v[4 * k..][..4].try_into().unwrap() };
    let x = |a: [u32; 4], b: [u32; 4]| -> [u32; 4] { std::array::from_fn(|l| a[l] ^ b[l]) };
    let (w4, w5) = (x(q(0), q(1)), x(q(2), q(3)));
    let w = [
        q(0),
        q(1),
        q(2),
        q(3),
        w4,
        w5,
        x(q(0), q(2)),
        x(q(1), q(3)),
        x(w4, w5),
    ];
    let mut out = [0u32; MIXED];
    for (k, w) in w[4..].iter().enumerate() {
        out[4 * k..][..4].copy_from_slice(w);
    }
    for (k, w) in w.iter().enumerate() {
        out[LOW_AT + VECTOR_LANES * k..][..4].copy_from_slice(&[
            w[0] ^ w[1],
            w[2] ^ w[3],
            w[0] ^ w[2],
            w[1] ^ w[3],
        ]);
        out[SUMS_AT + k] = w[0] ^ w[1] ^ w[2] ^ w[3];
    }
    out
}

/// The ternary index of each output of [`extend_group`]: variable `k`'s point is its `k`-th
/// digit, with infinity as 2.
pub fn mixed_points() -> [usize; MIXED] {
    let index = |(c0, c1): (usize, usize), (c2, c3): (usize, usize)| c0 + 3 * c1 + 9 * c2 + 27 * c3;
    std::array::from_fn(|i| match i {
        0..LOW_AT => index(((i % 4) & 1, (i % 4) >> 1), HIGH[4 + i / 4]),
        LOW_AT..SUMS_AT => index(LOW_MIXED[(i - LOW_AT) % 4], HIGH[(i - LOW_AT) / 4]),
        _ => index((2, 2), HIGH[i - SUMS_AT]),
    })
}

/// Both groups of a block position, at their [`mixed_slot`]s.
#[cfg(any(
    test,
    not(any(
        all(
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "gfni"
        ),
        all(target_arch = "aarch64", target_feature = "aes")
    ))
))]
pub fn extend(packs: &[u32; PACKS], out: &mut [u32; MIXED_PADDED]) {
    for half in 0..2 {
        let e = extend_group(packs[GROUP * half..][..GROUP].try_into().unwrap());
        for (i, &e) in e.iter().enumerate() {
            out[mixed_slot(half, i)] = e;
        }
    }
}

#[cfg(any(
    test,
    not(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "gfni"
    ))
))]
/// [`extend`] of [`embed`].
#[inline(always)]
pub fn embed_extend(words: &[u64; BLOCK_WORDS], out: &mut [u32; MIXED_PADDED]) {
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    neon::embed_extend(words, out);
    #[cfg(not(all(target_arch = "aarch64", target_feature = "aes")))]
    {
        let packs = embed(words);
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            // SAFETY: both groups fit one AVX2 vector per four positions.
            return unsafe { x86::extend(&packs, out) };
        }
        extend(&packs, out);
    }
}

#[cfg(target_arch = "x86_64")]
macro_rules! dispatch {
    ($name:ident($($arg:expr),*)) => {{
        if x86::wide() {
            // SAFETY: wide checks all features of the AVX-512 kernels.
            return unsafe { x86::wide::$name($($arg),*) };
        }
        if x86::narrow() {
            // SAFETY: narrow checks AVX2 and PCLMULQDQ.
            return unsafe { x86::narrow::$name($($arg),*) };
        }
    }};
}

/// The 32 packs of a block position, embedded.
#[inline(always)]
pub fn embed(words: &[u64; BLOCK_WORDS]) -> [u32; PACKS] {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::is_x86_feature_detected as has;
        // SAFETY: each branch checks the features used by that byte map.
        unsafe {
            match (has!("avx512bw"), has!("avx2"), has!("gfni")) {
                (true, _, true) => return x86::wide::embed_gfni(words),
                (true, _, false) => return x86::wide::embed(words),
                (_, true, true) => return x86::narrow::embed_gfni(words),
                (_, true, false) => return x86::narrow::embed(words),
                _ => {}
            }
        }
    }
    cfg_select! {
        all(target_arch = "aarch64", target_feature = "aes") => { neon::embed(words) }
        all(target_arch="x86_64",target_feature="avx512bw",target_feature="vpclmulqdq",target_feature="gfni") => {
            // SAFETY: this target always has AVX-512BW and GFNI.
            unsafe { x86::wide::embed_gfni(words) }
        }
        _ => embed_portable(words),
    }
}

#[cfg(any(
    test,
    not(any(
        all(target_arch = "aarch64", target_feature = "aes"),
        all(
            target_arch = "x86_64",
            target_feature = "avx512bw",
            target_feature = "vpclmulqdq",
            target_feature = "gfni"
        )
    ))
))]
pub fn embed_portable(words: &[u64; BLOCK_WORDS]) -> [u32; PACKS] {
    std::array::from_fn(|q| RMFE.embed((words[q / 4] >> (16 * (q % 4))) as u16))
}

#[cfg(any(
    test,
    not(all(
        target_arch = "aarch64",
        target_feature = "aes",
        target_endian = "little"
    ))
))]
/// The unprojected `chi` of 32 packs: `ones * (a + c) + b * c`.
#[inline(always)]
pub fn products(a: &[u32; PACKS], b: &[u32; PACKS], c: &[u32; PACKS]) -> [u64; PACKS] {
    #[cfg(target_arch = "x86_64")]
    dispatch!(products(a, b, c));
    cfg_select! {
        all(target_arch = "aarch64", target_feature = "aes") => neon::products(a,b,c),
        _ => products_portable(a,b,c),
    }
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "aes"))))]
pub fn products_portable(a: &[u32; PACKS], b: &[u32; PACKS], c: &[u32; PACKS]) -> [u64; PACKS] {
    let ones = u64::from(RMFE.ones);
    std::array::from_fn(|q| {
        (mul_wide(ones, u64::from(a[q] ^ c[q])) ^ mul_wide(u64::from(b[q]), u64::from(c[q]))) as u64
    })
}

// Block-level Skip dispatch adapted from leanEthereum/leanVM ce8ec4ff9 and 1e674918a.
cfg_select! {
    all(target_arch = "x86_64", target_feature = "avx2", target_feature = "gfni") => {
        pub(crate) use crate::skip_gfni::{SkipBlock, SkipWeights};
    }
    _ => { pub(crate) use skip_words::{SkipBlock, SkipWeights}; }
}

#[cfg(any(
    test,
    not(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "gfni"
    ))
))]
mod skip_words {
    use super::{embed_extend, FIELD_WORDS, MIXED_PADDED};
    use crate::basis::carry;
    #[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "aes"))))]
    use crate::primitives::packed::gf2_64::mul_wide;
    use crate::prover::{row_positions, words};
    use crate::witness::BLOCK_WORDS;

    /// One partial polynomial product per word of the position weight and mixed slot,
    /// stored contiguously per slot so NEON loads and stores stay linear.
    #[repr(C, align(64))]
    pub(super) struct SkipAcc(pub(super) [[u128; MIXED_PADDED]; FIELD_WORDS]);

    pub(crate) struct SkipBlock<'a> {
        acc: SkipAcc,
        weights: &'a [[u64; FIELD_WORDS]],
    }

    impl SkipAcc {
        pub(super) const ZERO: Self = Self([[0; MIXED_PADDED]; FIELD_WORDS]);
    }

    pub(crate) struct SkipWeights<'a>(&'a [[u64; FIELD_WORDS]]);

    impl<'a> SkipWeights<'a> {
        pub(crate) fn new(weights: &'a [[u64; FIELD_WORDS]]) -> Self {
            Self(weights)
        }
    }

    impl<'a> SkipBlock<'a> {
        pub(crate) fn new(weights: &SkipWeights<'a>) -> Box<Self> {
            Box::new(Self {
                acc: SkipAcc::ZERO,
                weights: weights.0,
            })
        }

        #[cfg(not(all(
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "gfni"
        )))]
        pub(crate) fn run(&mut self, block: &[u64]) {
            #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
            use super::neon::skip_row;

            #[cfg(not(all(target_arch = "aarch64", target_feature = "aes")))]
            let skip_row =
                |a: &mut SkipAcc, e: &[[u32; MIXED_PADDED]; 5], w: [&[u64; FIELD_WORDS]; 5]| {
                    #[cfg(target_arch = "x86_64")]
                    use super::x86;
                    #[cfg(target_arch = "x86_64")]
                    dispatch!(skip_row(a, e, w));
                    skip_row_portable(a, e, w);
                };
            self.run_with(block, embed_extend, skip_row);
        }

        #[cfg(test)]
        pub(super) fn run_portable(&mut self, block: &[u64]) {
            use super::{embed_portable, extend};
            self.run_with(
                block,
                |words, out| extend(&embed_portable(words), out),
                skip_row_portable,
            );
        }

        fn run_with(
            &mut self,
            block: &[u64],
            embed: impl Fn(&[u64; BLOCK_WORDS], &mut [u32; MIXED_PADDED]),
            sum_row: impl Fn(&mut SkipAcc, &[[u32; MIXED_PADDED]; 5], [&[u64; FIELD_WORDS]; 5]),
        ) {
            self.acc = SkipAcc::ZERO;
            let mut extended = [[0u32; MIXED_PADDED]; 5];
            for r in 0..5 {
                for z in 0..64 {
                    let js = row_positions(r, z);
                    for (out, &j) in extended.iter_mut().zip(&js) {
                        embed(words(block, j), out);
                    }
                    sum_row(&mut self.acc, &extended, js.map(|j| &self.weights[j]));
                }
            }
        }

        pub(crate) fn get(&self, i: usize) -> [u64; FIELD_WORDS + 1] {
            let partial: [u128; FIELD_WORDS] = std::array::from_fn(|k| self.acc.0[k][i]);
            carry(&partial)
        }
    }

    /// Add the weighted cyclic products of five positions to every mixed slot.
    #[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "aes"))))]
    pub(super) fn skip_row_portable(
        acc: &mut SkipAcc,
        e: &[[u32; MIXED_PADDED]; 5],
        weights: [&[u64; FIELD_WORDS]; 5],
    ) {
        for x in 0..5 {
            let (b, c) = (&e[(x + 1) % 5], &e[(x + 2) % 5]);
            for p in 0..MIXED_PADDED {
                let product = mul_wide(u64::from(b[p]), u64::from(c[p])) as u64;
                for (k, &weight) in weights[x].iter().enumerate() {
                    acc.0[k][p] ^= mul_wide(product, weight);
                }
            }
        }
    }
}

/// `sum over a group's packs of weights[.][q] * e[q]`, as two partial products.
#[inline(always)]
pub fn fold_group(e: &[u32; GROUP], weights: &[[u64; GROUP]; FIELD_WORDS]) -> [u128; FIELD_WORDS] {
    #[cfg(target_arch = "x86_64")]
    dispatch!(fold_group(e, weights));
    cfg_select! {
        all(target_arch = "aarch64", target_feature = "aes") => neon::fold_group(e,weights),
        _ => fold_group_portable(e,weights),
    }
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "aes"))))]
pub fn fold_group_portable(
    e: &[u32; GROUP],
    weights: &[[u64; GROUP]; FIELD_WORDS],
) -> [u128; FIELD_WORDS] {
    std::array::from_fn(|k| {
        (0..GROUP).fold(0, |acc, q| acc ^ mul_wide(u64::from(e[q]), weights[k][q]))
    })
}

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "aes")
))]
/// Byte `k` of the embedding of each nibble of a pack: table `4 * k + n` is nibble `n`, low
/// first.
static NIBBLES: [[u8; 16]; 12] = {
    let mut tables = [[0u8; 16]; 12];
    let mut i = 0;
    while i < 12 {
        let (k, n) = (i / 4, i % 4);
        let mut v = 0;
        while v < 16 {
            let mut e = 0;
            let mut t = 0;
            while t < 4 {
                if v >> t & 1 == 1 {
                    e ^= RMFE.emb[4 * n + t];
                }
                t += 1;
            }
            tables[i][v] = e.to_le_bytes()[k];
            v += 1;
        }
        i += 1;
    }
    tables
};

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{BLOCK_WORDS, FIELD_WORDS, GROUP, MIXED_PADDED, NIBBLES, PACKS, RMFE};
    use std::arch::is_x86_feature_detected as has;

    pub(super) fn wide() -> bool {
        has!("avx512bw") && has!("avx512f") && has!("vpclmulqdq")
    }
    pub(super) fn narrow() -> bool {
        has!("avx2") && has!("pclmulqdq")
    }

    /// The matrices sending a pack's low and high byte to each byte of its embedding. An affine
    /// byte map reads output bit `t` off matrix byte `7 - t`.
    const MATRICES: [[i64; 3]; 2] = {
        let mut out = [[0; 3]; 2];
        let mut t = 0;
        while t < 24 {
            let mut i = 0;
            while i < 16 {
                let bit = (RMFE.emb[i] >> t & 1) as i64;
                out[i / 8][t / 8] |= bit << (8 * (7 - t % 8) + i % 8);
                i += 1;
            }
            t += 1;
        }
        out
    };

    #[cfg(any(test, not(all(target_feature = "avx2", target_feature = "gfni"))))]
    #[target_feature(enable = "avx2")]
    pub(super) fn extend(packs: &[u32; PACKS], out: &mut [u32; MIXED_PADDED]) {
        use super::{mixed_slot, LOW_AT, SUMS_AT, VECTOR_OUTPUTS};
        use core::arch::x86_64::{
            _mm256_set_m128i, _mm256_shuffle_epi32, _mm256_storeu2_m128i, _mm256_xor_si256 as xor,
            _mm_loadu_si128,
        };
        // Each 128-bit lane extends one half. The first two low mixed points sum to the lane total.
        // SAFETY: the four loads per half cover GROUP packs; both 128-bit stores end before
        // each half's SUMS_AT slot (`i + VECTOR_OUTPUTS < MIXED_PADDED` and `i + 4 <= VECTOR_OUTPUTS`).
        unsafe {
            let [q0, q1, q2, q3] = std::array::from_fn(|i| {
                let p = packs.as_ptr().add(i * 4);
                _mm256_set_m128i(
                    _mm_loadu_si128(p.add(GROUP).cast()),
                    _mm_loadu_si128(p.cast()),
                )
            });
            let (q01, q23) = (xor(q0, q1), xor(q2, q3));
            let points = [
                q0,
                q1,
                q2,
                q3,
                q01,
                q23,
                xor(q0, q2),
                xor(q1, q3),
                xor(q01, q23),
            ];
            let dst = out.as_mut_ptr();
            let store = |i: usize, v| {
                _mm256_storeu2_m128i(dst.add(i + VECTOR_OUTPUTS).cast(), dst.add(i).cast(), v);
            };
            for (i, &v) in points.iter().enumerate() {
                if i >= 4 {
                    store(4 * (i - 4), v);
                }
                let low = xor(
                    _mm256_shuffle_epi32::<0x48>(v),
                    _mm256_shuffle_epi32::<0xed>(v),
                );
                store(LOW_AT + 4 * i, low);
                let t: [u32; 8] = core::mem::transmute(low);
                *dst.add(mixed_slot(0, SUMS_AT + i)) = t[0] ^ t[1];
                *dst.add(mixed_slot(1, SUMS_AT + i)) = t[4] ^ t[5];
            }
        }
    }

    macro_rules! kernels {
        ($features:literal, $byte_features:literal, $gfni:literal) => {
            use super::{BLOCK_WORDS, FIELD_WORDS, GROUP, MATRICES, NIBBLES, PACKS, RMFE};
            const LANES: usize = size_of::<V>() / 8;

            #[target_feature(enable=$byte_features)]
            pub(in super::super) fn embed(words: &[u64; BLOCK_WORDS]) -> [u32; PACKS] {
                let mut out = [0u32; PACKS];
                // SAFETY: each load widens half a register of u16s. Each table holds 16 bytes.
                unsafe {
                    for i in (0..PACKS).step_by(2 * LANES) {
                        let x = widen16(half_load(words.as_ptr().cast::<u16>().add(i).cast()));
                        let n = [x, shr::<4>(x), shr::<8>(x), shr::<12>(x)]
                            .map(|v| and(v, splat32(15)));
                        let byte = |k: usize| {
                            let lookup = |j: usize| {
                                shuffle(
                                    broadcast(_mm_loadu_si128(NIBBLES[4 * k + j].as_ptr().cast())),
                                    n[j],
                                )
                            };
                            and(
                                xor(xor(lookup(0), lookup(1)), xor(lookup(2), lookup(3))),
                                splat32(255),
                            )
                        };
                        store(
                            out.as_mut_ptr().add(i).cast(),
                            xor(byte(0), xor(shl::<8>(byte(1)), shl::<16>(byte(2)))),
                        );
                    }
                }
                out
            }

            #[target_feature(enable=$gfni)]
            pub(in super::super) fn embed_gfni(words: &[u64; BLOCK_WORDS]) -> [u32; PACKS] {
                let mut out = [0u32; PACKS];
                // SAFETY: each iteration reads and writes 2*LANES complete packs.
                unsafe {
                    for i in (0..PACKS).step_by(2 * LANES) {
                        let x = widen16(half_load(words.as_ptr().cast::<u16>().add(i).cast()));
                        let byte = |k: usize| {
                            let lo = map::<0>(x, splat(MATRICES[0][k]));
                            let hi = map::<0>(x, splat(MATRICES[1][k]));
                            and(xor(lo, shr::<8>(hi)), splat32(255))
                        };
                        store(
                            out.as_mut_ptr().add(i).cast(),
                            xor(byte(0), xor(shl::<8>(byte(1)), shl::<16>(byte(2)))),
                        );
                    }
                }
                out
            }

            #[target_feature(enable=$features)]
            pub(in super::super) fn products(
                a: &[u32; PACKS],
                b: &[u32; PACKS],
                c: &[u32; PACKS],
            ) -> [u64; PACKS] {
                let mut out = [0; PACKS];
                let ones = splat(i64::from(RMFE.ones));
                // SAFETY: LANES divides PACKS, so all widened loads and stores fit.
                unsafe {
                    for i in (0..PACKS).step_by(LANES) {
                        let [a, b, c] =
                            [a, b, c].map(|row| widen(half_load(row.as_ptr().add(i).cast())));
                        let x = xor(a, c);
                        let even = xor(mul::<0>(b, c), mul::<0>(x, ones));
                        let odd = xor(mul::<17>(b, c), mul::<17>(x, ones));
                        store(out.as_mut_ptr().add(i).cast(), interleave(even, odd));
                    }
                }
                out
            }

            #[target_feature(enable=$features)]
            pub(in super::super) fn fold_group(
                e: &[u32; GROUP],
                weights: &[[u64; GROUP]; FIELD_WORDS],
            ) -> [u128; FIELD_WORDS] {
                // SAFETY: LANES divides GROUP. Each product occupies a complete u128 lane.
                unsafe {
                    weights.each_ref().map(|w| {
                        let mut sum = splat(0);
                        for i in (0..GROUP).step_by(LANES) {
                            let a = widen(half_load(e.as_ptr().add(i).cast()));
                            let b = load(w.as_ptr().add(i).cast());
                            sum = xor(sum, xor(mul::<0>(a, b), mul::<17>(a, b)));
                        }
                        let lanes: [u128; LANES / 2] = core::mem::transmute(sum);
                        lanes.into_iter().fold(0, |s, v| s ^ v)
                    })
                }
            }

            #[cfg(any(test, not(all(target_feature = "avx2", target_feature = "gfni"))))]
            #[target_feature(enable=$features)]
            pub(in super::super) fn skip_row(
                acc: &mut super::super::skip_words::SkipAcc,
                row: &[[u32; super::MIXED_PADDED]; 5],
                weights: [&[u64; FIELD_WORDS]; 5],
            ) {
                // SAFETY: each iteration reads LANES slots and updates two half-vectors of u128s.
                unsafe {
                    let weights = weights.map(|w| w.map(|v| splat(v.cast_signed())));
                    for i in (0..super::MIXED_PADDED).step_by(LANES) {
                        let v = row
                            .each_ref()
                            .map(|e| widen(half_load(e.as_ptr().add(i).cast())));
                        let mut sums = [[splat(0); 2]; FIELD_WORDS];
                        for (x, w) in weights.iter().enumerate() {
                            let (b, c) = (v[(x + 1) % 5], v[(x + 2) % 5]);
                            let (even, odd) = (mul::<0>(b, c), mul::<17>(b, c));
                            for ([lo, hi], &weight) in sums.iter_mut().zip(w) {
                                *lo = xor(*lo, mul::<0>(even, weight));
                                *hi = xor(*hi, mul::<0>(odd, weight));
                            }
                        }
                        for (dst, [even, odd]) in acc.0.iter_mut().zip(sums) {
                            for (j, part) in ordered(even, odd).into_iter().enumerate() {
                                let p = dst.as_mut_ptr().add(i + j * LANES / 2).cast();
                                store(p, xor(load(p), part));
                            }
                        }
                    }
                }
            }
        };
    }

    pub(super) mod narrow {
        use core::arch::x86_64::{
            __m256i as V, _mm256_and_si256 as and, _mm256_broadcastsi128_si256 as broadcast,
            _mm256_castsi256_si128 as lo, _mm256_cvtepu16_epi32 as widen16,
            _mm256_cvtepu32_epi64 as widen, _mm256_extracti128_si256 as extract,
            _mm256_gf2p8affine_epi64_epi8 as map, _mm256_loadu_si256 as load,
            _mm256_permute2x128_si256 as permute, _mm256_set1_epi32 as splat32,
            _mm256_set1_epi64x as splat, _mm256_set_m128i, _mm256_shuffle_epi8 as shuffle,
            _mm256_slli_epi32 as shl, _mm256_srli_epi32 as shr, _mm256_storeu_si256 as store,
            _mm256_unpacklo_epi64 as interleave, _mm256_xor_si256 as xor,
            _mm_clmulepi64_si128 as clmul, _mm_loadu_si128, _mm_loadu_si128 as half_load,
        };
        #[target_feature(enable = "avx2,pclmulqdq")]
        fn mul<const M: i32>(a: V, b: V) -> V {
            _mm256_set_m128i(
                clmul::<M>(extract::<1>(a), extract::<1>(b)),
                clmul::<M>(lo(a), lo(b)),
            )
        }
        #[cfg(any(test, not(all(target_feature = "avx2", target_feature = "gfni"))))]
        #[target_feature(enable = "avx2")]
        fn ordered(e: V, o: V) -> [V; 2] {
            [permute::<0x20>(e, o), permute::<0x31>(e, o)]
        }
        kernels!("avx2,pclmulqdq", "avx2", "avx2,gfni");
    }

    pub(super) mod wide {
        use core::arch::x86_64::{
            __m512i as V, _mm256_loadu_si256 as half_load, _mm512_and_si512 as and,
            _mm512_broadcast_i32x4 as broadcast, _mm512_clmulepi64_epi128 as mul,
            _mm512_cvtepu16_epi32 as widen16, _mm512_cvtepu32_epi64 as widen,
            _mm512_gf2p8affine_epi64_epi8 as map, _mm512_loadu_si512 as load,
            _mm512_permutex2var_epi64 as permute, _mm512_set1_epi32 as splat32,
            _mm512_set1_epi64 as splat, _mm512_setr_epi64 as order, _mm512_shuffle_epi8 as shuffle,
            _mm512_slli_epi32 as shl, _mm512_srli_epi32 as shr, _mm512_storeu_si512 as store,
            _mm512_unpacklo_epi64 as interleave, _mm512_xor_si512 as xor, _mm_loadu_si128,
        };
        #[cfg(any(test, not(all(target_feature = "avx2", target_feature = "gfni"))))]
        #[target_feature(enable = "avx512f")]
        fn ordered(e: V, o: V) -> [V; 2] {
            [
                permute(e, order(0, 1, 8, 9, 2, 3, 10, 11), o),
                permute(e, order(4, 5, 12, 13, 6, 7, 14, 15), o),
            ]
        }
        kernels!("avx512f,avx512bw,vpclmulqdq", "avx512bw", "avx512bw,gfni");
    }

    // keep: (c) Exercise both widths even when dispatch prefers the wider kernel.
    #[test]
    fn both_widths_match_scalar() {
        use super::skip_words::{skip_row_portable, SkipAcc};
        use crate::primitives::test_rng::Rng;
        let mut rng = Rng::new(392);
        for _ in 0..8 {
            let words = std::array::from_fn(|_| rng.next_u64());
            let e = super::embed_portable(&words);
            let [b, c] = std::array::from_fn(|_| {
                super::embed_portable(&std::array::from_fn(|_| rng.next_u64()))
            });
            let weights = std::array::from_fn(|_| std::array::from_fn(|_| rng.next_u64()));
            let group = e.first_chunk().unwrap();
            let row =
                std::array::from_fn(|_| std::array::from_fn(|_| rng.next_u64() as u32 & 0xff_ffff));
            let w: [[u64; FIELD_WORDS]; 5] =
                std::array::from_fn(|_| std::array::from_fn(|_| rng.next_u64()));
            let mut expected = SkipAcc::ZERO;
            skip_row_portable(&mut expected, &row, w.each_ref());
            macro_rules! check {
                ($module:ident) => {
                    if $module() {
                        let mut acc = SkipAcc::ZERO;
                        // SAFETY: the predicate checks this width's features before every call.
                        unsafe {
                            assert_eq!($module::embed(&words), e);
                            if has!("gfni") {
                                assert_eq!($module::embed_gfni(&words), e);
                            }
                            assert_eq!(
                                $module::products(&e, &b, &c),
                                super::products_portable(&e, &b, &c)
                            );
                            assert_eq!(
                                $module::fold_group(group, &weights),
                                super::fold_group_portable(group, &weights)
                            );
                            $module::skip_row(&mut acc, &row, w.each_ref());
                        }
                        assert_eq!(acc.0, expected.0);
                    }
                };
            }
            check!(narrow);
            check!(wide);
        }
    }
}
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
pub(crate) mod neon;

// keep: (c) Unaligned blocks and extreme weight limbs must agree with scalar Skip, including scratch reuse.
#[test]
fn skip_matches_scalar_on_offset_blocks() {
    use self::skip_words::{SkipBlock as ScalarBlock, SkipWeights as ScalarWeights};
    use crate::keccak::BITS;
    use crate::primitives::test_rng::Rng;
    use crate::witness::BLOCK_LEN;
    let weights: Vec<_> = (0..BITS)
        .map(|i| [[0, 0], [1, 0], [0, 1 << 63], [u64::MAX; 2]][i % 4])
        .collect();
    let plan = SkipWeights::new(&weights);
    let mut fast = SkipBlock::new(&plan);
    let mut scalar = ScalarBlock::new(&ScalarWeights::new(&weights));
    let mut rng = Rng::new(753);
    let mut data: Vec<_> = (0..=3 * BLOCK_LEN).map(|_| rng.next_u64()).collect();
    let (blocks, _) = data[1..].as_chunks_mut::<BLOCK_LEN>();
    blocks[1].fill(0);
    for block in blocks {
        fast.run(block);
        scalar.run_portable(block);
        for i in 0..2 * MIXED {
            assert_eq!(fast.get(i), scalar.get(i));
        }
    }
}

#[cfg(test)]
mod tests;
