//! Parallel nonce candidates. Round zero starts after theta with the
//! nonce contribution split from the fixed state.

use super::constants::{RC_U64, RHO_RIGHT};
use super::{AtomicU64, Ordering, PreparedPow, CHECK_STRIDE};
use core::arch::x86_64::*;
use core::mem::transmute;

pub(super) struct Initial {
    theta: [u64; 25],
    nonce: usize,
}

impl Initial {
    pub(super) fn new(pow: &PreparedPow) -> Self {
        let nonce = pow.nonce_word_index();
        let mut theta = *pow.lanes();
        theta[nonce] = 0;
        let c: [u64; 5] = std::array::from_fn(|x| {
            theta[x] ^ theta[x + 5] ^ theta[x + 10] ^ theta[x + 15] ^ theta[x + 20]
        });
        for (i, word) in theta.iter_mut().enumerate() {
            *word ^= c[(i + 4) % 5] ^ c[(i + 1) % 5].rotate_left(1);
        }
        Self { theta, nonce }
    }
}

macro_rules! search {
    ($name:ident, $features:literal, $n:literal, $vec:ty, $splat:ident, $xor:ident, $add:ident, $rounds:ident) => {
        #[target_feature(enable = $features)]
        pub(super) fn $name(
            _pow: &PreparedPow,
            pre: &Initial,
            start: u64,
            mut end: u64,
            mask: u64,
            best: &AtomicU64,
        ) -> Option<u64> {
            let base = pre.theta.map(|word| $splat(word as i64));
            let offsets: [u64; $n] = std::array::from_fn(|i| start + i as u64);
            // SAFETY: the vector holds exactly $n u64s.
            let mut nonce = unsafe { transmute::<[u64; $n], $vec>(offsets) };
            let mut n = start;
            let mut check = start + CHECK_STRIDE;
            while n < end {
                if n >= check {
                    end = end.min(best.load(Ordering::Relaxed));
                    if n >= end {
                        break;
                    }
                    check = n + CHECK_STRIDE;
                }
                // Nonces fit in 32 bits, so doubling equals rotate_left(1).
                let mut delta = [$splat(0); 5];
                delta[(pre.nonce + 1) % 5] = nonce;
                delta[(pre.nonce + 4) % 5] = $add(nonce, nonce);
                let mut state = std::array::from_fn(|i| $xor(base[i], delta[i % 5]));
                state[pre.nonce] = $xor(state[pre.nonce], nonce);
                $rounds::<true>(&mut state);
                // SAFETY: each vector holds $n complete, little-endian candidate words.
                let words = unsafe { transmute::<[$vec; 25], [[u64; $n]; 25]>(state) };
                #[cfg(feature = "test-utils")]
                super::trace_batch(_pow, pre.nonce, n, &words);
                if let Some(i) = words[0].iter().position(|word| word & mask == 0) {
                    return (n + (i as u64) < end).then_some(n + i as u64);
                }
                n += $n;
                nonce = $add(nonce, $splat($n));
            }
            None
        }
    };
}

search!(
    search4,
    "avx2",
    4,
    __m256i,
    _mm256_set1_epi64x,
    _mm256_xor_si256,
    _mm256_add_epi64,
    rounds4
);
search!(
    search8,
    "avx512f",
    8,
    __m512i,
    _mm512_set1_epi64,
    _mm512_xor_si512,
    _mm512_add_epi64,
    rounds8
);

#[target_feature(enable = "avx2")]
#[inline]
pub(in crate::arch) fn permute4(state: &mut [[u64; 4]; 25]) {
    // SAFETY: the arrays have identical bit layout. Copy by value for alignment.
    unsafe {
        let mut s = transmute::<[[u64; 4]; 25], [__m256i; 25]>(*state);
        rounds4::<false>(&mut s);
        *state = transmute::<[__m256i; 25], [[u64; 4]; 25]>(s);
    }
}

#[target_feature(enable = "avx512f")]
#[inline]
pub(in crate::arch) fn permute8(state: &mut [[u64; 8]; 25]) {
    // SAFETY: the arrays have identical bit layout. Copy by value for alignment.
    unsafe {
        let mut s = transmute::<[[u64; 8]; 25], [__m512i; 25]>(*state);
        rounds8::<false>(&mut s);
        *state = transmute::<[__m512i; 25], [[u64; 8]; 25]>(s);
    }
}

#[target_feature(enable = "avx2")]
#[inline]
fn rounds4<const AFTER_THETA: bool>(s: &mut [__m256i; 25]) {
    use core::arch::x86_64::_mm256_xor_si256 as xor;
    for (round, rc) in RC_U64.into_iter().enumerate() {
        let mut d = [_mm256_setzero_si256(); 5];
        if !AFTER_THETA || round != 0 {
            let mut c = [s[0]; 5];
            for x in 0..5 {
                c[x] = xor(
                    s[x],
                    xor(xor(s[x + 5], s[x + 10]), xor(s[x + 15], s[x + 20])),
                );
            }
            for x in 0..5 {
                let p = c[(x + 1) % 5];
                d[x] = xor(
                    c[(x + 4) % 5],
                    _mm256_or_si256(_mm256_add_epi64(p, p), _mm256_srli_epi64::<63>(p)),
                );
            }
        }
        macro_rules! lane {
            ($i:literal) => {{
                const R: i32 = RHO_RIGHT[$i];
                let a = xor(s[$i], d[$i % 5]);
                if R == 0 {
                    a
                } else {
                    _mm256_or_si256(
                        _mm256_srli_epi64::<R>(a),
                        _mm256_slli_epi64::<{ 64 - R }>(a),
                    )
                }
            }};
        }
        macro_rules! row {
            ($($i:literal),+) => {{
                let b = [$(lane!($i)),+];
                std::array::from_fn::<_,5,_>(|x| xor(b[x],_mm256_andnot_si256(b[(x+1)%5],b[(x+2)%5])))
            }};
        }
        let rows = [
            row!(0, 6, 12, 18, 24),
            row!(3, 9, 10, 16, 22),
            row!(1, 7, 13, 19, 20),
            row!(4, 5, 11, 17, 23),
            row!(2, 8, 14, 15, 21),
        ];
        s.copy_from_slice(rows.as_flattened());
        s[0] = xor(s[0], _mm256_set1_epi64x(rc as i64));
    }
}

// The 25 lanes occupy zmm0..24, column parities zmm25..29. The two
// remaining registers suffice for an in-place chi and the single pi cycle.
#[target_feature(enable = "avx512f")]
#[inline]
fn rounds8<const AFTER_THETA: bool>(s: &mut [__m512i; 25]) {
    macro_rules! parity {
        ($p:literal,$a:literal,$b:literal,$c:literal,$d:literal,$e:literal) => {
            concat!(
                "vmovdqa64 zmm",
                $p,
                ", zmm",
                $a,
                "\n",
                "vpternlogq zmm",
                $p,
                ", zmm",
                $b,
                ", zmm",
                $c,
                ", 0x96\n",
                "vpternlogq zmm",
                $p,
                ", zmm",
                $d,
                ", zmm",
                $e,
                ", 0x96"
            )
        };
    }
    macro_rules! theta {
        ($l:literal,$r:literal,$($i:literal),+) => {
            concat!(
                "vprolq zmm30, zmm",$r,", 1\n",
                $("vpternlogq zmm",$i,", zmm",$l,", zmm30, 0x96\n",)+
            )
        };
    }
    macro_rules! chi {
        ($a:literal,$b:literal,$c:literal,$d:literal,$e:literal) => {
            concat!(
                "vmovdqa64 zmm30, zmm",
                $a,
                "\n",
                "vmovdqa64 zmm31, zmm",
                $b,
                "\n",
                "vpternlogq zmm",
                $a,
                ", zmm",
                $b,
                ", zmm",
                $c,
                ", 0xd2\n",
                "vpternlogq zmm",
                $b,
                ", zmm",
                $c,
                ", zmm",
                $d,
                ", 0xd2\n",
                "vpternlogq zmm",
                $c,
                ", zmm",
                $d,
                ", zmm",
                $e,
                ", 0xd2\n",
                "vpternlogq zmm",
                $d,
                ", zmm",
                $e,
                ", zmm30, 0xd2\n",
                "vpternlogq zmm",
                $e,
                ", zmm30, zmm31, 0xd2"
            )
        };
    }
    let constants = &RC_U64;
    // SAFETY: AVX-512F is enabled. All vector registers are operands or
    // clobbers. The only memory accesses read the 24 round constants in order.
    unsafe {
        core::arch::asm!(
            "test {skip:e}, {skip:e}",
            "jnz 3f",
            "2:",
            parity!(25,0,5,10,15,20), parity!(26,1,6,11,16,21),
            parity!(27,2,7,12,17,22), parity!(28,3,8,13,18,23),
            parity!(29,4,9,14,19,24),
            theta!(29,26,0,5,10,15,20), theta!(25,27,1,6,11,16,21),
            theta!(26,28,2,7,12,17,22), theta!(27,29,3,8,13,18,23),
            theta!(28,25,4,9,14,19,24),
            "3:",
            "vmovdqa64 zmm30, zmm1",
            "vprolq zmm1, zmm6, 44",
            "vprolq zmm6, zmm9, 20",
            "vprolq zmm9, zmm22, 61",
            "vprolq zmm22, zmm14, 39",
            "vprolq zmm14, zmm20, 18",
            "vprolq zmm20, zmm2, 62",
            "vprolq zmm2, zmm12, 43",
            "vprolq zmm12, zmm13, 25",
            "vprolq zmm13, zmm19, 8",
            "vprolq zmm19, zmm23, 56",
            "vprolq zmm23, zmm15, 41",
            "vprolq zmm15, zmm4, 27",
            "vprolq zmm4, zmm24, 14",
            "vprolq zmm24, zmm21, 2",
            "vprolq zmm21, zmm8, 55",
            "vprolq zmm8, zmm16, 45",
            "vprolq zmm16, zmm5, 36",
            "vprolq zmm5, zmm3, 28",
            "vprolq zmm3, zmm18, 21",
            "vprolq zmm18, zmm17, 15",
            "vprolq zmm17, zmm11, 10",
            "vprolq zmm11, zmm7, 6",
            "vprolq zmm7, zmm10, 3",
            "vprolq zmm10, zmm30, 1",
            chi!(0,1,2,3,4), chi!(5,6,7,8,9), chi!(10,11,12,13,14),
            chi!(15,16,17,18,19), chi!(20,21,22,23,24),
            "vpxorq zmm0, zmm0, qword ptr [{rc}]{{1to8}}",
            "add {rc}, 8",
            "cmp {rc}, {end}",
            "jne 2b",
            skip = in(reg) u32::from(AFTER_THETA),
            rc = inout(reg) constants.as_ptr() => _,
            end = in(reg) constants.as_ptr().add(24),
            inout("zmm0") s[0],
            inout("zmm1") s[1],
            inout("zmm2") s[2],
            inout("zmm3") s[3],
            inout("zmm4") s[4],
            inout("zmm5") s[5],
            inout("zmm6") s[6],
            inout("zmm7") s[7],
            inout("zmm8") s[8],
            inout("zmm9") s[9],
            inout("zmm10") s[10],
            inout("zmm11") s[11],
            inout("zmm12") s[12],
            inout("zmm13") s[13],
            inout("zmm14") s[14],
            inout("zmm15") s[15],
            inout("zmm16") s[16],
            inout("zmm17") s[17],
            inout("zmm18") s[18],
            inout("zmm19") s[19],
            inout("zmm20") s[20],
            inout("zmm21") s[21],
            inout("zmm22") s[22],
            inout("zmm23") s[23],
            inout("zmm24") s[24],
            out("zmm25") _, out("zmm26") _, out("zmm27") _, out("zmm28") _,
            out("zmm29") _, out("zmm30") _, out("zmm31") _,
            options(nostack,readonly),
        );
    }
}
