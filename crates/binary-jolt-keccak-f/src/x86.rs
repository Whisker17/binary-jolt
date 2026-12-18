// Adapted from Plonky3 keccak/src/avx2.rs at
// 3152b14a89067c83775a8076cc262ffc48a1fd7c, under the MIT licence.
// Notices: crates/binary-jolt-keccak-f/THIRD_PARTY_NOTICES.md.

use core::arch::x86_64::{
    __m256i, _mm256_add_epi64, _mm256_andnot_si256, _mm256_loadu_si256, _mm256_or_si256,
    _mm256_set1_epi64x, _mm256_shuffle_epi8, _mm256_slli_epi64, _mm256_srli_epi64,
    _mm256_storeu_si256, _mm256_xor_si256,
};
use core::mem::transmute;

const RC: [u64; 24] = [
    1u64,
    0x8082u64,
    0x8000_0000_0000_808au64,
    0x8000_0000_8000_8000u64,
    0x808bu64,
    0x8000_0001u64,
    0x8000_0000_8000_8081u64,
    0x8000_0000_0000_8009u64,
    0x8au64,
    0x88u64,
    0x8000_8009u64,
    0x8000_000au64,
    0x8000_808bu64,
    0x8000_0000_0000_008bu64,
    0x8000_0000_0000_8089u64,
    0x8000_0000_0000_8003u64,
    0x8000_0000_0000_8002u64,
    0x8000_0000_0000_0080u64,
    0x800au64,
    0x8000_0000_8000_000au64,
    0x8000_0000_8000_8081u64,
    0x8000_0000_0000_8080u64,
    0x8000_0001u64,
    0x8000_0000_8000_8008u64,
];

#[inline(always)]
fn form_matrix(buf: [__m256i; 25]) -> [[__m256i; 5]; 5] {
    // SAFETY: both representations have the same size and all bit patterns are valid.
    unsafe { transmute(buf) }
}

#[inline(always)]
fn flatten(mat: [[__m256i; 5]; 5]) -> [__m256i; 25] {
    // SAFETY: both representations have the same size and all bit patterns are valid.
    unsafe { transmute(mat) }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn rol_1(a: __m256i) -> __m256i {
    let shl = _mm256_add_epi64(a, a);
    let shr = _mm256_srli_epi64::<63>(a);
    _mm256_or_si256(shl, shr)
}

const ROL_8_CTRL: [u8; 32] = [
    0o07, 0o00, 0o01, 0o02, 0o03, 0o04, 0o05, 0o06, 0o17, 0o10, 0o11, 0o12, 0o13, 0o14, 0o15, 0o16,
    0o07, 0o00, 0o01, 0o02, 0o03, 0o04, 0o05, 0o06, 0o17, 0o10, 0o11, 0o12, 0o13, 0o14, 0o15, 0o16,
];

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn rol_8(a: __m256i) -> __m256i {
    let ctrl = _mm256_loadu_si256(ROL_8_CTRL.as_ptr().cast());
    _mm256_shuffle_epi8(a, ctrl)
}

const ROL_56_CTRL: [u8; 32] = [
    0o01, 0o02, 0o03, 0o04, 0o05, 0o06, 0o07, 0o00, 0o11, 0o12, 0o13, 0o14, 0o15, 0o16, 0o17, 0o10,
    0o01, 0o02, 0o03, 0o04, 0o05, 0o06, 0o07, 0o00, 0o11, 0o12, 0o13, 0o14, 0o15, 0o16, 0o17, 0o10,
];

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn rol_56(a: __m256i) -> __m256i {
    let ctrl = _mm256_loadu_si256(ROL_56_CTRL.as_ptr().cast());
    _mm256_shuffle_epi8(a, ctrl)
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn rol<const SHL_AMT: i32, const SHR_AMT: i32>(a: __m256i) -> __m256i {
    let shl = _mm256_slli_epi64::<SHL_AMT>(a);
    let shr = _mm256_srli_epi64::<SHR_AMT>(a);
    _mm256_or_si256(shl, shr)
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn get_theta_parities(state: &[[__m256i; 5]; 5]) -> [__m256i; 5] {
    let mut par0 = _mm256_xor_si256(state[0][0], state[1][0]);
    let mut par1 = _mm256_xor_si256(state[0][1], state[1][1]);
    let mut par2 = _mm256_xor_si256(state[0][2], state[1][2]);
    let mut par3 = _mm256_xor_si256(state[0][3], state[1][3]);
    let mut par4 = _mm256_xor_si256(state[0][4], state[1][4]);

    par0 = _mm256_xor_si256(par0, state[2][0]);
    par1 = _mm256_xor_si256(par1, state[2][1]);
    par2 = _mm256_xor_si256(par2, state[2][2]);
    par3 = _mm256_xor_si256(par3, state[2][3]);
    par4 = _mm256_xor_si256(par4, state[2][4]);

    par0 = _mm256_xor_si256(par0, state[3][0]);
    par1 = _mm256_xor_si256(par1, state[3][1]);
    par2 = _mm256_xor_si256(par2, state[3][2]);
    par3 = _mm256_xor_si256(par3, state[3][3]);
    par4 = _mm256_xor_si256(par4, state[3][4]);

    par0 = _mm256_xor_si256(par0, state[4][0]);
    par1 = _mm256_xor_si256(par1, state[4][1]);
    par2 = _mm256_xor_si256(par2, state[4][2]);
    par3 = _mm256_xor_si256(par3, state[4][3]);
    par4 = _mm256_xor_si256(par4, state[4][4]);

    [
        _mm256_xor_si256(par4, rol_1(par1)),
        _mm256_xor_si256(par0, rol_1(par2)),
        _mm256_xor_si256(par1, rol_1(par3)),
        _mm256_xor_si256(par2, rol_1(par4)),
        _mm256_xor_si256(par3, rol_1(par0)),
    ]
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn theta(state: &[[__m256i; 5]; 5]) -> [[__m256i; 5]; 5] {
    let theta_parities = get_theta_parities(state);

    [
        [
            _mm256_xor_si256(state[0][0], theta_parities[0]),
            _mm256_xor_si256(state[0][1], theta_parities[1]),
            _mm256_xor_si256(state[0][2], theta_parities[2]),
            _mm256_xor_si256(state[0][3], theta_parities[3]),
            _mm256_xor_si256(state[0][4], theta_parities[4]),
        ],
        [
            _mm256_xor_si256(state[1][0], theta_parities[0]),
            _mm256_xor_si256(state[1][1], theta_parities[1]),
            _mm256_xor_si256(state[1][2], theta_parities[2]),
            _mm256_xor_si256(state[1][3], theta_parities[3]),
            _mm256_xor_si256(state[1][4], theta_parities[4]),
        ],
        [
            _mm256_xor_si256(state[2][0], theta_parities[0]),
            _mm256_xor_si256(state[2][1], theta_parities[1]),
            _mm256_xor_si256(state[2][2], theta_parities[2]),
            _mm256_xor_si256(state[2][3], theta_parities[3]),
            _mm256_xor_si256(state[2][4], theta_parities[4]),
        ],
        [
            _mm256_xor_si256(state[3][0], theta_parities[0]),
            _mm256_xor_si256(state[3][1], theta_parities[1]),
            _mm256_xor_si256(state[3][2], theta_parities[2]),
            _mm256_xor_si256(state[3][3], theta_parities[3]),
            _mm256_xor_si256(state[3][4], theta_parities[4]),
        ],
        [
            _mm256_xor_si256(state[4][0], theta_parities[0]),
            _mm256_xor_si256(state[4][1], theta_parities[1]),
            _mm256_xor_si256(state[4][2], theta_parities[2]),
            _mm256_xor_si256(state[4][3], theta_parities[3]),
            _mm256_xor_si256(state[4][4], theta_parities[4]),
        ],
    ]
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn rho(state: &[[__m256i; 5]; 5]) -> [[__m256i; 5]; 5] {
    [
        [
            state[0][0],
            rol_1(state[0][1]),
            rol::<62, { 64 - 62 }>(state[0][2]),
            rol::<28, { 64 - 28 }>(state[0][3]),
            rol::<27, { 64 - 27 }>(state[0][4]),
        ],
        [
            rol::<36, { 64 - 36 }>(state[1][0]),
            rol::<44, { 64 - 44 }>(state[1][1]),
            rol::<6, { 64 - 6 }>(state[1][2]),
            rol::<55, { 64 - 55 }>(state[1][3]),
            rol::<20, { 64 - 20 }>(state[1][4]),
        ],
        [
            rol::<3, { 64 - 3 }>(state[2][0]),
            rol::<10, { 64 - 10 }>(state[2][1]),
            rol::<43, { 64 - 43 }>(state[2][2]),
            rol::<25, { 64 - 25 }>(state[2][3]),
            rol::<39, { 64 - 39 }>(state[2][4]),
        ],
        [
            rol::<41, { 64 - 41 }>(state[3][0]),
            rol::<45, { 64 - 45 }>(state[3][1]),
            rol::<15, { 64 - 15 }>(state[3][2]),
            rol::<21, { 64 - 21 }>(state[3][3]),
            rol_8(state[3][4]),
        ],
        [
            rol::<18, { 64 - 18 }>(state[4][0]),
            rol::<2, { 64 - 2 }>(state[4][1]),
            rol::<61, { 64 - 61 }>(state[4][2]),
            rol_56(state[4][3]),
            rol::<14, { 64 - 14 }>(state[4][4]),
        ],
    ]
}

#[inline(always)]
const fn pi(state: [[__m256i; 5]; 5]) -> [[__m256i; 5]; 5] {
    [
        [
            state[0][0],
            state[1][1],
            state[2][2],
            state[3][3],
            state[4][4],
        ],
        [
            state[0][3],
            state[1][4],
            state[2][0],
            state[3][1],
            state[4][2],
        ],
        [
            state[0][1],
            state[1][2],
            state[2][3],
            state[3][4],
            state[4][0],
        ],
        [
            state[0][4],
            state[1][0],
            state[2][1],
            state[3][2],
            state[4][3],
        ],
        [
            state[0][2],
            state[1][3],
            state[2][4],
            state[3][0],
            state[4][1],
        ],
    ]
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn chi_row(row: [__m256i; 5]) -> [__m256i; 5] {
    [
        _mm256_xor_si256(row[0], _mm256_andnot_si256(row[1], row[2])),
        _mm256_xor_si256(row[1], _mm256_andnot_si256(row[2], row[3])),
        _mm256_xor_si256(row[2], _mm256_andnot_si256(row[3], row[4])),
        _mm256_xor_si256(row[3], _mm256_andnot_si256(row[4], row[0])),
        _mm256_xor_si256(row[4], _mm256_andnot_si256(row[0], row[1])),
    ]
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn chi(state: &[[__m256i; 5]; 5]) -> [[__m256i; 5]; 5] {
    [
        chi_row(state[0]),
        chi_row(state[1]),
        chi_row(state[2]),
        chi_row(state[3]),
        chi_row(state[4]),
    ]
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn iota(i: usize, state: &mut [[__m256i; 5]; 5]) {
    state[0][0] = _mm256_xor_si256(state[0][0], _mm256_set1_epi64x(RC[i] as i64));
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn round(i: usize, state: &mut [__m256i; 25]) {
    let mut mat = form_matrix(*state);
    mat = theta(&mat);
    mat = rho(&mat);
    mat = pi(mat);
    mat = chi(&mat);
    iota(i, &mut mat);
    *state = flatten(mat);
}

/// Permutes eight independent lanes as two sequential 4-lane AVX2 passes.
///
/// # Safety
/// Caller must ensure x86_64 AVX2 is supported by the CPU.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn permute_x8(buf: &mut [[u64; 8]; 25]) {
    for half in [0usize, 4] {
        let mut state: [__m256i; 25] =
            core::array::from_fn(|w| _mm256_loadu_si256(buf[w].as_ptr().add(half).cast()));
        for i in 0..24 {
            round(i, &mut state);
        }
        for (w, vec) in state.into_iter().enumerate() {
            _mm256_storeu_si256(buf[w].as_mut_ptr().add(half).cast(), vec);
        }
    }
}
