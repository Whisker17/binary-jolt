// Adapted from Plonky3 keccak/src/avx512.rs at
// 3152b14a89067c83775a8076cc262ffc48a1fd7c, under the MIT licence.
// Notices: crates/binary-jolt-keccak-f/THIRD_PARTY_NOTICES.md.

use core::arch::x86_64::{
    __m512i, _mm512_rol_epi64, _mm512_set1_epi64, _mm512_ternarylogic_epi64, _mm512_xor_epi64,
};
use core::mem::transmute;

pub(super) const VECTOR_LEN: usize = 8;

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
fn form_matrix(buf: [__m512i; 25]) -> [[__m512i; 5]; 5] {
    // SAFETY: both representations have the same size and all bit patterns are valid.
    unsafe { transmute(buf) }
}

#[inline(always)]
fn flatten(mat: [[__m512i; 5]; 5]) -> [__m512i; 25] {
    // SAFETY: both representations have the same size and all bit patterns are valid.
    unsafe { transmute(mat) }
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn get_theta_parities(state: &[[__m512i; 5]; 5]) -> [(__m512i, __m512i); 5] {
    let mut par0 = _mm512_ternarylogic_epi64::<0b1001_0110>(state[0][0], state[1][0], state[2][0]);
    let mut par1 = _mm512_ternarylogic_epi64::<0b1001_0110>(state[0][1], state[1][1], state[2][1]);
    let mut par2 = _mm512_ternarylogic_epi64::<0b1001_0110>(state[0][2], state[1][2], state[2][2]);
    let mut par3 = _mm512_ternarylogic_epi64::<0b1001_0110>(state[0][3], state[1][3], state[2][3]);
    let mut par4 = _mm512_ternarylogic_epi64::<0b1001_0110>(state[0][4], state[1][4], state[2][4]);

    par0 = _mm512_ternarylogic_epi64::<0b1001_0110>(par0, state[3][0], state[4][0]);
    par1 = _mm512_ternarylogic_epi64::<0b1001_0110>(par1, state[3][1], state[4][1]);
    par2 = _mm512_ternarylogic_epi64::<0b1001_0110>(par2, state[3][2], state[4][2]);
    par3 = _mm512_ternarylogic_epi64::<0b1001_0110>(par3, state[3][3], state[4][3]);
    par4 = _mm512_ternarylogic_epi64::<0b1001_0110>(par4, state[3][4], state[4][4]);

    [
        (par4, _mm512_rol_epi64::<1>(par1)),
        (par0, _mm512_rol_epi64::<1>(par2)),
        (par1, _mm512_rol_epi64::<1>(par3)),
        (par2, _mm512_rol_epi64::<1>(par4)),
        (par3, _mm512_rol_epi64::<1>(par0)),
    ]
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn theta(state: &[[__m512i; 5]; 5]) -> [[__m512i; 5]; 5] {
    let theta_parities = get_theta_parities(state);

    [
        [
            _mm512_ternarylogic_epi64::<0b1001_0110>(
                state[0][0],
                theta_parities[0].0,
                theta_parities[0].1,
            ),
            _mm512_ternarylogic_epi64::<0b1001_0110>(
                state[0][1],
                theta_parities[1].0,
                theta_parities[1].1,
            ),
            _mm512_ternarylogic_epi64::<0b1001_0110>(
                state[0][2],
                theta_parities[2].0,
                theta_parities[2].1,
            ),
            _mm512_ternarylogic_epi64::<0b1001_0110>(
                state[0][3],
                theta_parities[3].0,
                theta_parities[3].1,
            ),
            _mm512_ternarylogic_epi64::<0b1001_0110>(
                state[0][4],
                theta_parities[4].0,
                theta_parities[4].1,
            ),
        ],
        [
            _mm512_ternarylogic_epi64::<0b1001_0110>(
                state[1][0],
                theta_parities[0].0,
                theta_parities[0].1,
            ),
            _mm512_ternarylogic_epi64::<0b1001_0110>(
                state[1][1],
                theta_parities[1].0,
                theta_parities[1].1,
            ),
            _mm512_ternarylogic_epi64::<0b1001_0110>(
                state[1][2],
                theta_parities[2].0,
                theta_parities[2].1,
            ),
            _mm512_ternarylogic_epi64::<0b1001_0110>(
                state[1][3],
                theta_parities[3].0,
                theta_parities[3].1,
            ),
            _mm512_ternarylogic_epi64::<0b1001_0110>(
                state[1][4],
                theta_parities[4].0,
                theta_parities[4].1,
            ),
        ],
        [
            _mm512_ternarylogic_epi64::<0b1001_0110>(
                state[2][0],
                theta_parities[0].0,
                theta_parities[0].1,
            ),
            _mm512_ternarylogic_epi64::<0b1001_0110>(
                state[2][1],
                theta_parities[1].0,
                theta_parities[1].1,
            ),
            _mm512_ternarylogic_epi64::<0b1001_0110>(
                state[2][2],
                theta_parities[2].0,
                theta_parities[2].1,
            ),
            _mm512_ternarylogic_epi64::<0b1001_0110>(
                state[2][3],
                theta_parities[3].0,
                theta_parities[3].1,
            ),
            _mm512_ternarylogic_epi64::<0b1001_0110>(
                state[2][4],
                theta_parities[4].0,
                theta_parities[4].1,
            ),
        ],
        [
            _mm512_ternarylogic_epi64::<0b1001_0110>(
                state[3][0],
                theta_parities[0].0,
                theta_parities[0].1,
            ),
            _mm512_ternarylogic_epi64::<0b1001_0110>(
                state[3][1],
                theta_parities[1].0,
                theta_parities[1].1,
            ),
            _mm512_ternarylogic_epi64::<0b1001_0110>(
                state[3][2],
                theta_parities[2].0,
                theta_parities[2].1,
            ),
            _mm512_ternarylogic_epi64::<0b1001_0110>(
                state[3][3],
                theta_parities[3].0,
                theta_parities[3].1,
            ),
            _mm512_ternarylogic_epi64::<0b1001_0110>(
                state[3][4],
                theta_parities[4].0,
                theta_parities[4].1,
            ),
        ],
        [
            _mm512_ternarylogic_epi64::<0b1001_0110>(
                state[4][0],
                theta_parities[0].0,
                theta_parities[0].1,
            ),
            _mm512_ternarylogic_epi64::<0b1001_0110>(
                state[4][1],
                theta_parities[1].0,
                theta_parities[1].1,
            ),
            _mm512_ternarylogic_epi64::<0b1001_0110>(
                state[4][2],
                theta_parities[2].0,
                theta_parities[2].1,
            ),
            _mm512_ternarylogic_epi64::<0b1001_0110>(
                state[4][3],
                theta_parities[3].0,
                theta_parities[3].1,
            ),
            _mm512_ternarylogic_epi64::<0b1001_0110>(
                state[4][4],
                theta_parities[4].0,
                theta_parities[4].1,
            ),
        ],
    ]
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn rho(state: &[[__m512i; 5]; 5]) -> [[__m512i; 5]; 5] {
    [
        [
            state[0][0],
            _mm512_rol_epi64::<1>(state[0][1]),
            _mm512_rol_epi64::<62>(state[0][2]),
            _mm512_rol_epi64::<28>(state[0][3]),
            _mm512_rol_epi64::<27>(state[0][4]),
        ],
        [
            _mm512_rol_epi64::<36>(state[1][0]),
            _mm512_rol_epi64::<44>(state[1][1]),
            _mm512_rol_epi64::<6>(state[1][2]),
            _mm512_rol_epi64::<55>(state[1][3]),
            _mm512_rol_epi64::<20>(state[1][4]),
        ],
        [
            _mm512_rol_epi64::<3>(state[2][0]),
            _mm512_rol_epi64::<10>(state[2][1]),
            _mm512_rol_epi64::<43>(state[2][2]),
            _mm512_rol_epi64::<25>(state[2][3]),
            _mm512_rol_epi64::<39>(state[2][4]),
        ],
        [
            _mm512_rol_epi64::<41>(state[3][0]),
            _mm512_rol_epi64::<45>(state[3][1]),
            _mm512_rol_epi64::<15>(state[3][2]),
            _mm512_rol_epi64::<21>(state[3][3]),
            _mm512_rol_epi64::<8>(state[3][4]),
        ],
        [
            _mm512_rol_epi64::<18>(state[4][0]),
            _mm512_rol_epi64::<2>(state[4][1]),
            _mm512_rol_epi64::<61>(state[4][2]),
            _mm512_rol_epi64::<56>(state[4][3]),
            _mm512_rol_epi64::<14>(state[4][4]),
        ],
    ]
}

#[inline(always)]
const fn pi(state: [[__m512i; 5]; 5]) -> [[__m512i; 5]; 5] {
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

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn chi_row(row: &[__m512i; 5]) -> [__m512i; 5] {
    [
        _mm512_ternarylogic_epi64::<0b1101_0010>(row[0], row[1], row[2]),
        _mm512_ternarylogic_epi64::<0b1101_0010>(row[1], row[2], row[3]),
        _mm512_ternarylogic_epi64::<0b1101_0010>(row[2], row[3], row[4]),
        _mm512_ternarylogic_epi64::<0b1101_0010>(row[3], row[4], row[0]),
        _mm512_ternarylogic_epi64::<0b1101_0010>(row[4], row[0], row[1]),
    ]
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn chi(state: &[[__m512i; 5]; 5]) -> [[__m512i; 5]; 5] {
    [
        chi_row(&state[0]),
        chi_row(&state[1]),
        chi_row(&state[2]),
        chi_row(&state[3]),
        chi_row(&state[4]),
    ]
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn iota(i: usize, state: &mut [[__m512i; 5]; 5]) {
    state[0][0] = _mm512_xor_epi64(state[0][0], _mm512_set1_epi64(RC[i] as i64));
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn round(i: usize, state: &mut [__m512i; 25]) {
    let mut mat = form_matrix(*state);
    mat = theta(&mat);
    mat = rho(&mat);
    mat = pi(mat);
    mat = chi(&mat);
    iota(i, &mut mat);
    *state = flatten(mat);
}

/// # Safety
/// Caller must ensure x86_64 AVX-512F is supported by the CPU.
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn permute(buf: &mut [[u64; VECTOR_LEN]; 25]) {
    // SAFETY: both representations have the same size and all bit patterns are valid.
    let mut state: [__m512i; 25] = transmute(*buf);
    for i in 0..24 {
        round(i, &mut state);
    }
    // SAFETY: both representations have the same size and all bit patterns are valid.
    *buf = transmute::<[__m512i; 25], [[u64; VECTOR_LEN]; 25]>(state);
}
