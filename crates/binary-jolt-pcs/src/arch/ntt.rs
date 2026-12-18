//! Hoisted-twiddle SIMD butterflies for `F128` additive NTT layers.

use jolt_field::F128;

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_feature = "aes",
    target_endian = "little"
))]
use core::arch::aarch64::uint64x2_t;

#[cfg(all(
    target_endian = "little",
    any(
        all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_feature = "aes"
        ),
        all(target_arch = "x86_64", target_feature = "pclmulqdq")
    )
))]
const MODULUS128: u64 = 0x87;

/// Precomputed twiddle for repeated butterflies across tiles and row pairs.
/// Hoists zero/one/word classification and Karatsuba or pre-reduced scalar limbs
/// out of inner loops.
#[derive(Clone, Copy)]
pub(crate) enum PreparedTwiddle {
    Zero,
    One,
    Word(u64),
    Full(FullTwiddle),
}

#[derive(Clone, Copy)]
pub(crate) struct FullTwiddle {
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_feature = "aes",
        target_endian = "little"
    ))]
    k_lo: uint64x2_t,
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_feature = "aes",
        target_endian = "little"
    ))]
    k_hi: uint64x2_t,
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "pclmulqdq",
        target_endian = "little"
    ))]
    raw: u128,
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "pclmulqdq",
        target_endian = "little"
    ))]
    cross: u64,
    #[cfg(not(any(
        all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_feature = "aes",
            target_endian = "little"
        ),
        all(
            target_arch = "x86_64",
            target_feature = "pclmulqdq",
            target_endian = "little"
        )
    )))]
    twiddle: F128,
}

impl FullTwiddle {
    #[inline]
    fn new(twiddle: F128) -> Self {
        #[cfg(all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_feature = "aes",
            target_endian = "little"
        ))]
        {
            use core::arch::aarch64::{
                vdupq_n_u64, veorq_u64, vextq_u64, vmull_high_p64, vreinterpretq_p64_u64,
                vreinterpretq_u64_p128, vzip1q_u64, vzip2q_u64,
            };
            // SAFETY: cfg enables NEON and AES (PMULL) on little-endian aarch64.
            unsafe {
                let t = vreinterpretq_u64_p128(twiddle.to_raw());
                let zero = vdupq_n_u64(0);
                let mod_vec = vdupq_n_u64(MODULUS128);
                let tail = vreinterpretq_u64_p128(vmull_high_p64(
                    vreinterpretq_p64_u64(t),
                    vreinterpretq_p64_u64(mod_vec),
                ));
                let u = veorq_u64(vextq_u64::<1>(zero, t), tail);
                Self {
                    k_lo: vzip1q_u64(t, u),
                    k_hi: vzip2q_u64(t, u),
                }
            }
        }
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "pclmulqdq",
            target_endian = "little"
        ))]
        {
            let raw = twiddle.to_raw();
            Self {
                raw,
                cross: (raw as u64) ^ ((raw >> 64) as u64),
            }
        }
        #[cfg(not(any(
            all(
                target_arch = "aarch64",
                target_feature = "neon",
                target_feature = "aes",
                target_endian = "little"
            ),
            all(
                target_arch = "x86_64",
                target_feature = "pclmulqdq",
                target_endian = "little"
            )
        )))]
        {
            Self { twiddle }
        }
    }

    #[inline]
    pub(crate) fn from_f128(twiddle: F128) -> Self {
        Self::new(twiddle)
    }

    /// GF(2)-linear sum of two precomputed full twiddles.
    #[inline(always)]
    pub(crate) fn xor(self, other: Self) -> Self {
        #[cfg(all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_feature = "aes",
            target_endian = "little"
        ))]
        // SAFETY: cfg enables NEON on little-endian aarch64.
        unsafe {
            Self {
                k_lo: core::arch::aarch64::veorq_u64(self.k_lo, other.k_lo),
                k_hi: core::arch::aarch64::veorq_u64(self.k_hi, other.k_hi),
            }
        }
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "pclmulqdq",
            target_endian = "little"
        ))]
        {
            Self {
                raw: self.raw ^ other.raw,
                cross: self.cross ^ other.cross,
            }
        }
        #[cfg(not(any(
            all(
                target_arch = "aarch64",
                target_feature = "neon",
                target_feature = "aes",
                target_endian = "little"
            ),
            all(
                target_arch = "x86_64",
                target_feature = "pclmulqdq",
                target_endian = "little"
            )
        )))]
        {
            Self {
                twiddle: self.twiddle + other.twiddle,
            }
        }
    }
}

impl PreparedTwiddle {
    #[inline]
    pub(crate) fn new(twiddle: F128) -> Self {
        let raw = twiddle.to_raw();
        if raw == 0 {
            Self::Zero
        } else if raw == 1 {
            Self::One
        } else if raw <= u64::MAX as u128 {
            Self::Word(raw as u64)
        } else {
            Self::Full(FullTwiddle::new(twiddle))
        }
    }

    #[inline]
    pub(crate) fn butterfly(self, top: &mut [F128], bot: &mut [F128]) {
        match self {
            Self::Zero => {
                for (a, b) in top.iter().zip(bot) {
                    *b += *a;
                }
            }
            Self::One => {
                for (a, b) in top.iter_mut().zip(bot) {
                    let old = *a;
                    *a = old + *b;
                    *b = old;
                }
            }
            Self::Word(word) => butterfly_word(top, bot, word),
            Self::Full(full) => butterfly_full(top, bot, full),
        }
    }

    /// Fused two-layer (radix-4) butterfly on `[a, b, c, d]` with a full layer-1
    /// twiddle `t1` and 64-bit (`Word`) layer-0 twiddles `t0a`, `t0b`.
    #[inline]
    pub(crate) fn butterfly_full_word_radix4(
        block: &mut [F128],
        stride: usize,
        t1: FullTwiddle,
        t0a: u64,
        t0b: u64,
    ) {
        #[cfg(all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_feature = "aes",
            target_endian = "little"
        ))]
        {
            kernels::butterfly_full_word_radix4(block, stride, t1, t0a, t0b);
        }
        #[cfg(not(all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_feature = "aes",
            target_endian = "little"
        )))]
        {
            let (top, bot) = block.split_at_mut(2 * stride);
            butterfly_full(top, bot, t1);
            let (a, b) = top.split_at_mut(stride);
            let (c, d) = bot.split_at_mut(stride);
            butterfly_word(a, b, t0a);
            butterfly_word(c, d, t0b);
        }
    }

    /// Fused two-layer (radix-4) butterfly for prepared twiddles on `[a, b, c, d]`.
    #[inline]
    pub(crate) fn butterfly_radix4(
        block: &mut [F128],
        stride: usize,
        t1: Self,
        t0a: Self,
        t0b: Self,
    ) {
        #[cfg(all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_feature = "aes",
            target_endian = "little"
        ))]
        if let Self::Full(right) = t0b {
            let left = match (t1, t0a) {
                (Self::Full(high), Self::Full(low)) => Some((high, low)),
                (Self::Zero, Self::Zero) => None,
                _ => return Self::split_radix4(block, stride, t1, t0a, t0b),
            };
            return kernels::butterfly_full_radix4(block, stride, left, right);
        }
        Self::split_radix4(block, stride, t1, t0a, t0b);
    }

    #[inline]
    fn split_radix4(block: &mut [F128], stride: usize, t1: Self, t0a: Self, t0b: Self) {
        let (top, bot) = block.split_at_mut(2 * stride);
        t1.butterfly(top, bot);
        let (a, b) = top.split_at_mut(stride);
        let (c, d) = bot.split_at_mut(stride);
        t0a.butterfly(a, b);
        t0b.butterfly(c, d);
    }

    #[inline]
    pub(crate) fn transpose_butterfly(self, top: &mut [F128], bot: &mut [F128]) {
        match self {
            Self::Zero => {
                for (a, b) in top.iter_mut().zip(bot) {
                    *a += *b;
                }
            }
            Self::One => {
                for (a, b) in top.iter_mut().zip(bot) {
                    let old = *a;
                    *a = old + *b;
                    *b = old;
                }
            }
            Self::Word(word) => transpose_butterfly_word(top, bot, word),
            Self::Full(full) => transpose_butterfly_full(top, bot, full),
        }
    }
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_feature = "aes",
    target_endian = "little"
))]
mod kernels {
    use super::{FullTwiddle, MODULUS128};
    #[cfg(target_feature = "sha3")]
    use core::arch::aarch64::veor3q_u64;
    use core::arch::aarch64::{
        uint64x2_t, vdupq_n_u64, veorq_u64, vextq_u64, vgetq_lane_u64, vld1q_u64, vmull_high_p64,
        vmull_p64, vreinterpretq_p64_u64, vreinterpretq_u64_p128, vst1q_u64,
    };
    use jolt_field::F128;

    #[inline(always)]
    unsafe fn xor3(a: uint64x2_t, b: uint64x2_t, c: uint64x2_t) -> uint64x2_t {
        #[cfg(target_feature = "sha3")]
        {
            veor3q_u64(a, b, c)
        }
        #[cfg(not(target_feature = "sha3"))]
        {
            veorq_u64(veorq_u64(a, b), c)
        }
    }

    #[inline(always)]
    unsafe fn mul_add_word_vec(
        addend: uint64x2_t,
        rhs: uint64x2_t,
        word: u64,
        word_vec: uint64x2_t,
        mod_vec: uint64x2_t,
        zero: uint64x2_t,
    ) -> uint64x2_t {
        let low = vreinterpretq_u64_p128(vmull_p64(vgetq_lane_u64::<0>(rhs), word));
        let mid = vreinterpretq_u64_p128(vmull_high_p64(
            vreinterpretq_p64_u64(rhs),
            vreinterpretq_p64_u64(word_vec),
        ));
        let tail = vreinterpretq_u64_p128(vmull_high_p64(
            vreinterpretq_p64_u64(mid),
            vreinterpretq_p64_u64(mod_vec),
        ));
        let sum_lo = veorq_u64(addend, low);
        xor3(sum_lo, vextq_u64::<1>(zero, mid), tail)
    }

    #[inline(always)]
    unsafe fn mul_add_full_vec(
        addend: uint64x2_t,
        rhs: uint64x2_t,
        full: FullTwiddle,
        k_lanes: (u64, u64),
        mod_vec: uint64x2_t,
        zero: uint64x2_t,
    ) -> uint64x2_t {
        let r_lo = vgetq_lane_u64::<0>(rhs);
        let p0 = vreinterpretq_u64_p128(vmull_p64(r_lo, k_lanes.0));
        let p1 = vreinterpretq_u64_p128(vmull_high_p64(
            vreinterpretq_p64_u64(rhs),
            vreinterpretq_p64_u64(full.k_lo),
        ));
        let p2 = vreinterpretq_u64_p128(vmull_p64(r_lo, k_lanes.1));
        let p3 = vreinterpretq_u64_p128(vmull_high_p64(
            vreinterpretq_p64_u64(rhs),
            vreinterpretq_p64_u64(full.k_hi),
        ));
        let low = xor3(addend, p0, p1);
        let mid = veorq_u64(p2, p3);
        let tail = vreinterpretq_u64_p128(vmull_high_p64(
            vreinterpretq_p64_u64(mid),
            vreinterpretq_p64_u64(mod_vec),
        ));
        xor3(low, vextq_u64::<1>(zero, mid), tail)
    }

    #[inline]
    pub(super) fn butterfly_word(top: &mut [F128], bot: &mut [F128], word: u64) {
        let n = top.len().min(bot.len());
        let top_ptr = top.as_mut_ptr().cast::<u64>();
        let bot_ptr = bot.as_mut_ptr().cast::<u64>();
        // SAFETY: `F128` is `#[repr(transparent)]` over little-endian `u128`;
        // `top` and `bot` are disjoint `&mut` slices of length >= `n`.
        unsafe {
            let word_vec = vdupq_n_u64(word);
            let mod_vec = vdupq_n_u64(MODULUS128);
            let zero = vdupq_n_u64(0);
            let mut i = 0usize;
            while i + 2 <= n {
                let off = i * 2;
                let a0 = vld1q_u64(top_ptr.add(off));
                let b0 = vld1q_u64(bot_ptr.add(off));
                let a1 = vld1q_u64(top_ptr.add(off + 2));
                let b1 = vld1q_u64(bot_ptr.add(off + 2));
                let t0 = mul_add_word_vec(a0, b0, word, word_vec, mod_vec, zero);
                let t1 = mul_add_word_vec(a1, b1, word, word_vec, mod_vec, zero);
                vst1q_u64(top_ptr.add(off), t0);
                vst1q_u64(bot_ptr.add(off), veorq_u64(b0, t0));
                vst1q_u64(top_ptr.add(off + 2), t1);
                vst1q_u64(bot_ptr.add(off + 2), veorq_u64(b1, t1));
                i += 2;
            }
            if i < n {
                let off = i * 2;
                let a = vld1q_u64(top_ptr.add(off));
                let b = vld1q_u64(bot_ptr.add(off));
                let t = mul_add_word_vec(a, b, word, word_vec, mod_vec, zero);
                vst1q_u64(top_ptr.add(off), t);
                vst1q_u64(bot_ptr.add(off), veorq_u64(b, t));
            }
        }
    }

    #[inline]
    pub(super) fn transpose_butterfly_word(top: &mut [F128], bot: &mut [F128], word: u64) {
        let n = top.len().min(bot.len());
        let top_ptr = top.as_mut_ptr().cast::<u64>();
        let bot_ptr = bot.as_mut_ptr().cast::<u64>();
        // SAFETY: `F128` is `#[repr(transparent)]` over little-endian `u128`;
        // `top` and `bot` are disjoint `&mut` slices of length >= `n`.
        unsafe {
            let word_vec = vdupq_n_u64(word);
            let mod_vec = vdupq_n_u64(MODULUS128);
            let zero = vdupq_n_u64(0);
            let mut i = 0usize;
            while i + 2 <= n {
                let off = i * 2;
                let a0 = vld1q_u64(top_ptr.add(off));
                let b0 = vld1q_u64(bot_ptr.add(off));
                let a1 = vld1q_u64(top_ptr.add(off + 2));
                let b1 = vld1q_u64(bot_ptr.add(off + 2));
                let na0 = veorq_u64(a0, b0);
                let na1 = veorq_u64(a1, b1);
                let nb0 = mul_add_word_vec(b0, na0, word, word_vec, mod_vec, zero);
                let nb1 = mul_add_word_vec(b1, na1, word, word_vec, mod_vec, zero);
                vst1q_u64(top_ptr.add(off), na0);
                vst1q_u64(bot_ptr.add(off), nb0);
                vst1q_u64(top_ptr.add(off + 2), na1);
                vst1q_u64(bot_ptr.add(off + 2), nb1);
                i += 2;
            }
            if i < n {
                let off = i * 2;
                let a = vld1q_u64(top_ptr.add(off));
                let b = vld1q_u64(bot_ptr.add(off));
                let na = veorq_u64(a, b);
                let nb = mul_add_word_vec(b, na, word, word_vec, mod_vec, zero);
                vst1q_u64(top_ptr.add(off), na);
                vst1q_u64(bot_ptr.add(off), nb);
            }
        }
    }

    #[inline]
    pub(super) fn butterfly_full_word_radix4(
        block: &mut [F128],
        stride: usize,
        t1: FullTwiddle,
        t0a: u64,
        t0b: u64,
    ) {
        assert!(stride <= block.len() / 4);
        let base = block.as_mut_ptr().cast::<u64>();
        // SAFETY: `F128` is `#[repr(transparent)]` over little-endian `u128`;
        // `block` has at least `4 * stride` elements, so the four segments are in bounds.
        unsafe {
            let k1 = (vgetq_lane_u64::<0>(t1.k_lo), vgetq_lane_u64::<0>(t1.k_hi));
            let (w0a, w0b) = (vdupq_n_u64(t0a), vdupq_n_u64(t0b));
            let (mod_vec, zero) = (vdupq_n_u64(MODULUS128), vdupq_n_u64(0));
            let (pa, pb, pc, pd) = (
                base,
                base.add(2 * stride),
                base.add(4 * stride),
                base.add(6 * stride),
            );
            for i in 0..stride {
                let off = i * 2;
                let (a, b, c, d) = (
                    vld1q_u64(pa.add(off)),
                    vld1q_u64(pb.add(off)),
                    vld1q_u64(pc.add(off)),
                    vld1q_u64(pd.add(off)),
                );
                let ta = mul_add_full_vec(a, c, t1, k1, mod_vec, zero);
                let tb = mul_add_full_vec(b, d, t1, k1, mod_vec, zero);
                let (tc, td) = (veorq_u64(c, ta), veorq_u64(d, tb));
                let oa = mul_add_word_vec(ta, tb, t0a, w0a, mod_vec, zero);
                let oc = mul_add_word_vec(tc, td, t0b, w0b, mod_vec, zero);
                vst1q_u64(pa.add(off), oa);
                vst1q_u64(pb.add(off), veorq_u64(tb, oa));
                vst1q_u64(pc.add(off), oc);
                vst1q_u64(pd.add(off), veorq_u64(td, oc));
            }
        }
    }

    /// At the origin the leftmost twiddle at each layer is zero. The four
    /// remaining multipliers fit in registers alongside all eight symbols.
    #[inline(never)]
    pub(crate) fn butterfly_radix8_origin(block: &mut [F128], stride: usize, t: &[FullTwiddle; 4]) {
        assert!(stride <= block.len() / 8);
        let base = block.as_mut_ptr().cast::<u64>();
        // SAFETY: the eight disjoint rows contain at least stride F128s each.
        // Each little-endian F128 occupies two u64 lanes. The module requires PMULL.
        unsafe {
            let modulus = vdupq_n_u64(MODULUS128);
            let zero = vdupq_n_u64(0);
            let pair = |a, b, k: usize| {
                let lanes = (
                    vgetq_lane_u64::<0>(t[k].k_lo),
                    vgetq_lane_u64::<0>(t[k].k_hi),
                );
                let x = mul_add_full_vec(a, b, t[k], lanes, modulus, zero);
                (x, veorq_u64(x, b))
            };
            for i in 0..stride {
                let at = |row: usize| base.add(2 * (row * stride + i));
                let load = |row| vld1q_u64(at(row));
                let (a, b, c, d) = (load(0), load(1), load(2), load(3));
                let (e, g) = pair(veorq_u64(a, load(4)), veorq_u64(c, load(6)), 0);
                let (f, h) = pair(veorq_u64(b, load(5)), veorq_u64(d, load(7)), 0);
                let store = |row, (x, y)| {
                    vst1q_u64(at(row), x);
                    vst1q_u64(at(row + 1), y);
                };
                store(0, (a, veorq_u64(a, b)));
                store(2, pair(veorq_u64(a, c), veorq_u64(b, d), 1));
                store(4, pair(e, f, 2));
                store(6, pair(g, h, 3));
            }
        }
    }

    #[inline]
    pub(super) fn butterfly_full_radix4(
        block: &mut [F128],
        stride: usize,
        left: Option<(FullTwiddle, FullTwiddle)>,
        t0b: FullTwiddle,
    ) {
        assert!(stride <= block.len() / 4);
        let base = block.as_mut_ptr().cast::<u64>();
        // SAFETY: `F128` is `#[repr(transparent)]` over little-endian `u128`;
        // `block` has at least `4 * stride` elements, so the four segments are in bounds.
        unsafe {
            let lanes = |t: FullTwiddle| (vgetq_lane_u64::<0>(t.k_lo), vgetq_lane_u64::<0>(t.k_hi));
            let (mod_vec, zero) = (vdupq_n_u64(MODULUS128), vdupq_n_u64(0));
            let (pa, pb, pc, pd) = (
                base,
                base.add(2 * stride),
                base.add(4 * stride),
                base.add(6 * stride),
            );
            for i in 0..stride {
                let off = i * 2;
                let (a, b, c, d) = (
                    vld1q_u64(pa.add(off)),
                    vld1q_u64(pb.add(off)),
                    vld1q_u64(pc.add(off)),
                    vld1q_u64(pd.add(off)),
                );
                // At the origin both left twiddles vanish. Only the right
                // child needs a product, and all four rows stay in registers.
                let (ta, tb, oa) = if let Some((high, low)) = left {
                    let ta = mul_add_full_vec(a, c, high, lanes(high), mod_vec, zero);
                    let tb = mul_add_full_vec(b, d, high, lanes(high), mod_vec, zero);
                    (
                        ta,
                        tb,
                        mul_add_full_vec(ta, tb, low, lanes(low), mod_vec, zero),
                    )
                } else {
                    (a, b, a)
                };
                let (tc, td) = (veorq_u64(c, ta), veorq_u64(d, tb));
                let oc = mul_add_full_vec(tc, td, t0b, lanes(t0b), mod_vec, zero);
                vst1q_u64(pa.add(off), oa);
                vst1q_u64(pb.add(off), veorq_u64(tb, oa));
                vst1q_u64(pc.add(off), oc);
                vst1q_u64(pd.add(off), veorq_u64(td, oc));
            }
        }
    }

    #[inline]
    pub(super) fn butterfly_full(top: &mut [F128], bot: &mut [F128], full: FullTwiddle) {
        let n = top.len().min(bot.len());
        let top_ptr = top.as_mut_ptr().cast::<u64>();
        let bot_ptr = bot.as_mut_ptr().cast::<u64>();
        // SAFETY: `F128` is `#[repr(transparent)]` over little-endian `u128`;
        // `top` and `bot` are disjoint `&mut` slices of length >= `n`.
        unsafe {
            let k_lanes = (
                vgetq_lane_u64::<0>(full.k_lo),
                vgetq_lane_u64::<0>(full.k_hi),
            );
            let mod_vec = vdupq_n_u64(MODULUS128);
            let zero = vdupq_n_u64(0);
            let mut i = 0usize;
            while i + 2 <= n {
                let off = i * 2;
                let a0 = vld1q_u64(top_ptr.add(off));
                let b0 = vld1q_u64(bot_ptr.add(off));
                let a1 = vld1q_u64(top_ptr.add(off + 2));
                let b1 = vld1q_u64(bot_ptr.add(off + 2));
                let t0 = mul_add_full_vec(a0, b0, full, k_lanes, mod_vec, zero);
                let t1 = mul_add_full_vec(a1, b1, full, k_lanes, mod_vec, zero);
                vst1q_u64(top_ptr.add(off), t0);
                vst1q_u64(bot_ptr.add(off), veorq_u64(b0, t0));
                vst1q_u64(top_ptr.add(off + 2), t1);
                vst1q_u64(bot_ptr.add(off + 2), veorq_u64(b1, t1));
                i += 2;
            }
            if i < n {
                let off = i * 2;
                let a = vld1q_u64(top_ptr.add(off));
                let b = vld1q_u64(bot_ptr.add(off));
                let t = mul_add_full_vec(a, b, full, k_lanes, mod_vec, zero);
                vst1q_u64(top_ptr.add(off), t);
                vst1q_u64(bot_ptr.add(off), veorq_u64(b, t));
            }
        }
    }

    #[inline]
    pub(super) fn transpose_butterfly_full(top: &mut [F128], bot: &mut [F128], full: FullTwiddle) {
        let n = top.len().min(bot.len());
        let top_ptr = top.as_mut_ptr().cast::<u64>();
        let bot_ptr = bot.as_mut_ptr().cast::<u64>();
        // SAFETY: `F128` is `#[repr(transparent)]` over little-endian `u128`;
        // `top` and `bot` are disjoint `&mut` slices of length >= `n`.
        unsafe {
            let k_lanes = (
                vgetq_lane_u64::<0>(full.k_lo),
                vgetq_lane_u64::<0>(full.k_hi),
            );
            let mod_vec = vdupq_n_u64(MODULUS128);
            let zero = vdupq_n_u64(0);
            let mut i = 0usize;
            while i + 2 <= n {
                let off = i * 2;
                let a0 = vld1q_u64(top_ptr.add(off));
                let b0 = vld1q_u64(bot_ptr.add(off));
                let a1 = vld1q_u64(top_ptr.add(off + 2));
                let b1 = vld1q_u64(bot_ptr.add(off + 2));
                let na0 = veorq_u64(a0, b0);
                let na1 = veorq_u64(a1, b1);
                let nb0 = mul_add_full_vec(b0, na0, full, k_lanes, mod_vec, zero);
                let nb1 = mul_add_full_vec(b1, na1, full, k_lanes, mod_vec, zero);
                vst1q_u64(top_ptr.add(off), na0);
                vst1q_u64(bot_ptr.add(off), nb0);
                vst1q_u64(top_ptr.add(off + 2), na1);
                vst1q_u64(bot_ptr.add(off + 2), nb1);
                i += 2;
            }
            if i < n {
                let off = i * 2;
                let a = vld1q_u64(top_ptr.add(off));
                let b = vld1q_u64(bot_ptr.add(off));
                let na = veorq_u64(a, b);
                let nb = mul_add_full_vec(b, na, full, k_lanes, mod_vec, zero);
                vst1q_u64(top_ptr.add(off), na);
                vst1q_u64(bot_ptr.add(off), nb);
            }
        }
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "pclmulqdq",
    target_endian = "little"
))]
mod kernels {
    use super::{FullTwiddle, MODULUS128};
    use core::arch::x86_64::{
        __m128i, _mm_clmulepi64_si128, _mm_cvtsi64_si128, _mm_loadu_si128, _mm_set_epi64x,
        _mm_shuffle_epi32, _mm_slli_epi64, _mm_slli_si128, _mm_srli_epi64, _mm_srli_si128,
        _mm_storeu_si128, _mm_xor_si128,
    };
    use jolt_field::F128;

    #[inline(always)]
    unsafe fn mul_add_word_sse(
        addend: __m128i,
        rhs: __m128i,
        word_vec: __m128i,
        mod_vec: __m128i,
    ) -> __m128i {
        let low = _mm_clmulepi64_si128::<0x00>(rhs, word_vec);
        let mid = _mm_clmulepi64_si128::<0x01>(rhs, word_vec);
        let tail = _mm_clmulepi64_si128::<0x01>(mid, mod_vec);
        let mid_hi = _mm_slli_si128::<8>(mid);
        _mm_xor_si128(_mm_xor_si128(addend, low), _mm_xor_si128(mid_hi, tail))
    }

    /// Karatsuba 3-pclmulqdq multiply-add with hoisted `t_cross = t_lo ^ t_hi`
    /// and shift-XOR reduction modulo `x^128 + x^7 + x^2 + x + 1`.
    #[inline(always)]
    unsafe fn mul_add_karatsuba_sse(
        addend: __m128i,
        rhs: __m128i,
        t_vec: __m128i,
        t_cross: __m128i,
    ) -> __m128i {
        let t0 = _mm_clmulepi64_si128::<0x00>(rhs, t_vec);
        let t2 = _mm_clmulepi64_si128::<0x11>(rhs, t_vec);
        let rhs_sum = _mm_xor_si128(rhs, _mm_shuffle_epi32::<0x4e>(rhs));
        let t1 = _mm_xor_si128(
            _mm_clmulepi64_si128::<0x00>(rhs_sum, t_cross),
            _mm_xor_si128(t0, t2),
        );
        let low = _mm_xor_si128(t0, _mm_slli_si128::<8>(t1));
        let high = _mm_xor_si128(t2, _mm_srli_si128::<8>(t1));
        let carry = _mm_xor_si128(
            _mm_xor_si128(_mm_srli_epi64::<63>(high), _mm_srli_epi64::<62>(high)),
            _mm_srli_epi64::<57>(high),
        );
        let first = _mm_xor_si128(
            _mm_xor_si128(high, _mm_slli_epi64::<1>(high)),
            _mm_xor_si128(
                _mm_xor_si128(_mm_slli_epi64::<2>(high), _mm_slli_epi64::<7>(high)),
                _mm_slli_si128::<8>(carry),
            ),
        );
        let overflow = _mm_srli_si128::<8>(carry);
        let second = _mm_xor_si128(
            _mm_xor_si128(overflow, _mm_slli_epi64::<1>(overflow)),
            _mm_xor_si128(_mm_slli_epi64::<2>(overflow), _mm_slli_epi64::<7>(overflow)),
        );
        _mm_xor_si128(addend, _mm_xor_si128(low, _mm_xor_si128(first, second)))
    }

    #[inline]
    fn has_avx512_clmul() -> bool {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("vpclmulqdq")
            && std::arch::is_x86_feature_detected!("gfni")
    }

    #[inline]
    pub(super) fn butterfly_word(top: &mut [F128], bot: &mut [F128], word: u64) {
        let n = top.len().min(bot.len());
        let top_ptr = top.as_mut_ptr().cast::<__m128i>();
        let bot_ptr = bot.as_mut_ptr().cast::<__m128i>();
        // SAFETY: cfg enables `pclmulqdq`; `top` and `bot` are disjoint `&mut` slices of >= `n`.
        unsafe {
            let word_vec = _mm_cvtsi64_si128(word as i64);
            let mod_vec = _mm_cvtsi64_si128(MODULUS128 as i64);
            let mut i = 0usize;
            while i + 2 <= n {
                let a0 = _mm_loadu_si128(top_ptr.add(i));
                let b0 = _mm_loadu_si128(bot_ptr.add(i));
                let a1 = _mm_loadu_si128(top_ptr.add(i + 1));
                let b1 = _mm_loadu_si128(bot_ptr.add(i + 1));
                let t0 = mul_add_word_sse(a0, b0, word_vec, mod_vec);
                let t1 = mul_add_word_sse(a1, b1, word_vec, mod_vec);
                _mm_storeu_si128(top_ptr.add(i), t0);
                _mm_storeu_si128(bot_ptr.add(i), _mm_xor_si128(b0, t0));
                _mm_storeu_si128(top_ptr.add(i + 1), t1);
                _mm_storeu_si128(bot_ptr.add(i + 1), _mm_xor_si128(b1, t1));
                i += 2;
            }
            if i < n {
                let a = _mm_loadu_si128(top_ptr.add(i));
                let b = _mm_loadu_si128(bot_ptr.add(i));
                let t = mul_add_word_sse(a, b, word_vec, mod_vec);
                _mm_storeu_si128(top_ptr.add(i), t);
                _mm_storeu_si128(bot_ptr.add(i), _mm_xor_si128(b, t));
            }
        }
    }

    #[inline]
    pub(super) fn transpose_butterfly_word(top: &mut [F128], bot: &mut [F128], word: u64) {
        let n = top.len().min(bot.len());
        let top_ptr = top.as_mut_ptr().cast::<__m128i>();
        let bot_ptr = bot.as_mut_ptr().cast::<__m128i>();
        // SAFETY: cfg enables `pclmulqdq`; `top` and `bot` are disjoint `&mut` slices of >= `n`.
        unsafe {
            let word_vec = _mm_cvtsi64_si128(word as i64);
            let mod_vec = _mm_cvtsi64_si128(MODULUS128 as i64);
            let mut i = 0usize;
            while i + 2 <= n {
                let a0 = _mm_loadu_si128(top_ptr.add(i));
                let b0 = _mm_loadu_si128(bot_ptr.add(i));
                let a1 = _mm_loadu_si128(top_ptr.add(i + 1));
                let b1 = _mm_loadu_si128(bot_ptr.add(i + 1));
                let na0 = _mm_xor_si128(a0, b0);
                let na1 = _mm_xor_si128(a1, b1);
                let nb0 = mul_add_word_sse(b0, na0, word_vec, mod_vec);
                let nb1 = mul_add_word_sse(b1, na1, word_vec, mod_vec);
                _mm_storeu_si128(top_ptr.add(i), na0);
                _mm_storeu_si128(bot_ptr.add(i), nb0);
                _mm_storeu_si128(top_ptr.add(i + 1), na1);
                _mm_storeu_si128(bot_ptr.add(i + 1), nb1);
                i += 2;
            }
            if i < n {
                let a = _mm_loadu_si128(top_ptr.add(i));
                let b = _mm_loadu_si128(bot_ptr.add(i));
                let na = _mm_xor_si128(a, b);
                let nb = mul_add_word_sse(b, na, word_vec, mod_vec);
                _mm_storeu_si128(top_ptr.add(i), na);
                _mm_storeu_si128(bot_ptr.add(i), nb);
            }
        }
    }

    #[inline]
    pub(super) fn butterfly_full(top: &mut [F128], bot: &mut [F128], full: FullTwiddle) {
        let n = top.len().min(bot.len());
        if n >= 4 && has_avx512_clmul() {
            F128::butterfly_assign(top, bot, F128::from_raw(full.raw));
            return;
        }
        let top_ptr = top.as_mut_ptr().cast::<__m128i>();
        let bot_ptr = bot.as_mut_ptr().cast::<__m128i>();
        // SAFETY: cfg enables `pclmulqdq`; `top` and `bot` are disjoint `&mut` slices of >= `n`.
        unsafe {
            let t_vec = _mm_set_epi64x((full.raw >> 64) as i64, full.raw as i64);
            let t_cross = _mm_cvtsi64_si128(full.cross as i64);
            let mut i = 0usize;
            while i + 2 <= n {
                let a0 = _mm_loadu_si128(top_ptr.add(i));
                let b0 = _mm_loadu_si128(bot_ptr.add(i));
                let a1 = _mm_loadu_si128(top_ptr.add(i + 1));
                let b1 = _mm_loadu_si128(bot_ptr.add(i + 1));
                let t0 = mul_add_karatsuba_sse(a0, b0, t_vec, t_cross);
                let t1 = mul_add_karatsuba_sse(a1, b1, t_vec, t_cross);
                _mm_storeu_si128(top_ptr.add(i), t0);
                _mm_storeu_si128(bot_ptr.add(i), _mm_xor_si128(b0, t0));
                _mm_storeu_si128(top_ptr.add(i + 1), t1);
                _mm_storeu_si128(bot_ptr.add(i + 1), _mm_xor_si128(b1, t1));
                i += 2;
            }
            if i < n {
                let a = _mm_loadu_si128(top_ptr.add(i));
                let b = _mm_loadu_si128(bot_ptr.add(i));
                let t = mul_add_karatsuba_sse(a, b, t_vec, t_cross);
                _mm_storeu_si128(top_ptr.add(i), t);
                _mm_storeu_si128(bot_ptr.add(i), _mm_xor_si128(b, t));
            }
        }
    }

    #[inline]
    pub(super) fn transpose_butterfly_full(top: &mut [F128], bot: &mut [F128], full: FullTwiddle) {
        let n = top.len().min(bot.len());
        if n >= 4 && has_avx512_clmul() {
            F128::transpose_butterfly_assign(top, bot, F128::from_raw(full.raw));
            return;
        }
        let top_ptr = top.as_mut_ptr().cast::<__m128i>();
        let bot_ptr = bot.as_mut_ptr().cast::<__m128i>();
        // SAFETY: cfg enables `pclmulqdq`; `top` and `bot` are disjoint `&mut` slices of >= `n`.
        unsafe {
            let t_vec = _mm_set_epi64x((full.raw >> 64) as i64, full.raw as i64);
            let t_cross = _mm_cvtsi64_si128(full.cross as i64);
            let mut i = 0usize;
            while i + 2 <= n {
                let a0 = _mm_loadu_si128(top_ptr.add(i));
                let b0 = _mm_loadu_si128(bot_ptr.add(i));
                let a1 = _mm_loadu_si128(top_ptr.add(i + 1));
                let b1 = _mm_loadu_si128(bot_ptr.add(i + 1));
                let na0 = _mm_xor_si128(a0, b0);
                let na1 = _mm_xor_si128(a1, b1);
                let nb0 = mul_add_karatsuba_sse(b0, na0, t_vec, t_cross);
                let nb1 = mul_add_karatsuba_sse(b1, na1, t_vec, t_cross);
                _mm_storeu_si128(top_ptr.add(i), na0);
                _mm_storeu_si128(bot_ptr.add(i), nb0);
                _mm_storeu_si128(top_ptr.add(i + 1), na1);
                _mm_storeu_si128(bot_ptr.add(i + 1), nb1);
                i += 2;
            }
            if i < n {
                let a = _mm_loadu_si128(top_ptr.add(i));
                let b = _mm_loadu_si128(bot_ptr.add(i));
                let na = _mm_xor_si128(a, b);
                let nb = mul_add_karatsuba_sse(b, na, t_vec, t_cross);
                _mm_storeu_si128(top_ptr.add(i), na);
                _mm_storeu_si128(bot_ptr.add(i), nb);
            }
        }
    }
}

#[cfg(not(any(
    all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_feature = "aes",
        target_endian = "little"
    ),
    all(
        target_arch = "x86_64",
        target_feature = "pclmulqdq",
        target_endian = "little"
    )
)))]
mod kernels {
    use super::FullTwiddle;
    use jolt_field::F128;

    #[inline]
    pub(super) fn butterfly_word(top: &mut [F128], bot: &mut [F128], word: u64) {
        for (a, b) in top.iter_mut().zip(bot) {
            let t = *a + b.mul_word(word);
            *a = t;
            *b += t;
        }
    }

    #[inline]
    pub(super) fn transpose_butterfly_word(top: &mut [F128], bot: &mut [F128], word: u64) {
        for (a, b) in top.iter_mut().zip(bot) {
            *a += *b;
            *b += a.mul_word(word);
        }
    }

    #[inline]
    pub(super) fn butterfly_full(top: &mut [F128], bot: &mut [F128], full: FullTwiddle) {
        F128::butterfly_assign(top, bot, full.twiddle);
    }

    #[inline]
    pub(super) fn transpose_butterfly_full(top: &mut [F128], bot: &mut [F128], full: FullTwiddle) {
        F128::transpose_butterfly_assign(top, bot, full.twiddle);
    }
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_feature = "aes",
    target_endian = "little"
))]
pub(crate) use kernels::butterfly_radix8_origin;

use kernels::{butterfly_full, butterfly_word, transpose_butterfly_full, transpose_butterfly_word};

#[cfg(test)]
mod tests;
