// Adapted from Plonky3 keccak/src/neon_sha3.rs at
// 3152b14a89067c83775a8076cc262ffc48a1fd7c, under the MIT licence.
// Notices: crates/binary-jolt-keccak-f/THIRD_PARTY_NOTICES.md.

use core::arch::aarch64::{uint64x2_t, vbcaxq_u64, veor3q_u64, veorq_u64, vrax1q_u64, vxarq_u64};
use core::mem::transmute;

pub(super) const VECTOR_LEN: usize = 2;

// Rho rotations to the right, indexed by x + 5*y.
const RHO_RIGHT: [i32; 25] = [
    0, 63, 2, 36, 37, 28, 20, 58, 9, 44, 61, 54, 21, 39, 25, 23, 19, 49, 43, 56, 46, 62, 3, 8, 50,
];

// SAFETY: both representations have the same size and all bit patterns are valid.
const RC: [uint64x2_t; 24] = unsafe {
    transmute([
        [1u64; 2],
        [0x8082u64; 2],
        [0x8000_0000_0000_808au64; 2],
        [0x8000_0000_8000_8000u64; 2],
        [0x808bu64; 2],
        [0x8000_0001u64; 2],
        [0x8000_0000_8000_8081u64; 2],
        [0x8000_0000_0000_8009u64; 2],
        [0x8au64; 2],
        [0x88u64; 2],
        [0x8000_8009u64; 2],
        [0x8000_000au64; 2],
        [0x8000_808bu64; 2],
        [0x8000_0000_0000_008bu64; 2],
        [0x8000_0000_0000_8089u64; 2],
        [0x8000_0000_0000_8003u64; 2],
        [0x8000_0000_0000_8002u64; 2],
        [0x8000_0000_0000_0080u64; 2],
        [0x800au64; 2],
        [0x8000_0000_8000_000au64; 2],
        [0x8000_0000_8000_8081u64; 2],
        [0x8000_0000_0000_8080u64; 2],
        [0x8000_0001u64; 2],
        [0x8000_0000_8000_8008u64; 2],
    ])
};

#[inline(always)]
fn form_matrix(buf: [uint64x2_t; 25]) -> [[uint64x2_t; 5]; 5] {
    // SAFETY: both representations have the same size and all bit patterns are valid.
    unsafe { transmute(buf) }
}

#[inline(always)]
fn flatten(mat: [[uint64x2_t; 5]; 5]) -> [uint64x2_t; 25] {
    // SAFETY: both representations have the same size and all bit patterns are valid.
    unsafe { transmute(mat) }
}

#[target_feature(enable = "sha3")]
#[inline]
unsafe fn get_theta_parities(state: &[[uint64x2_t; 5]; 5]) -> [uint64x2_t; 5] {
    let mut par0 = veor3q_u64(state[0][0], state[1][0], state[2][0]);
    let mut par1 = veor3q_u64(state[0][1], state[1][1], state[2][1]);
    let mut par2 = veor3q_u64(state[0][2], state[1][2], state[2][2]);
    let mut par3 = veor3q_u64(state[0][3], state[1][3], state[2][3]);
    let mut par4 = veor3q_u64(state[0][4], state[1][4], state[2][4]);

    par0 = veor3q_u64(par0, state[3][0], state[4][0]);
    par1 = veor3q_u64(par1, state[3][1], state[4][1]);
    par2 = veor3q_u64(par2, state[3][2], state[4][2]);
    par3 = veor3q_u64(par3, state[3][3], state[4][3]);
    par4 = veor3q_u64(par4, state[3][4], state[4][4]);

    [
        vrax1q_u64(par4, par1),
        vrax1q_u64(par0, par2),
        vrax1q_u64(par1, par3),
        vrax1q_u64(par2, par4),
        vrax1q_u64(par3, par0),
    ]
}

#[target_feature(enable = "sha3")]
#[inline]
unsafe fn theta_rho(state: &[[uint64x2_t; 5]; 5]) -> [[uint64x2_t; 5]; 5] {
    let theta_parities = get_theta_parities(state);

    [
        [
            veorq_u64(state[0][0], theta_parities[0]),
            vxarq_u64::<{ RHO_RIGHT[1] }>(state[0][1], theta_parities[1]),
            vxarq_u64::<{ RHO_RIGHT[2] }>(state[0][2], theta_parities[2]),
            vxarq_u64::<{ RHO_RIGHT[3] }>(state[0][3], theta_parities[3]),
            vxarq_u64::<{ RHO_RIGHT[4] }>(state[0][4], theta_parities[4]),
        ],
        [
            vxarq_u64::<{ RHO_RIGHT[5] }>(state[1][0], theta_parities[0]),
            vxarq_u64::<{ RHO_RIGHT[6] }>(state[1][1], theta_parities[1]),
            vxarq_u64::<{ RHO_RIGHT[7] }>(state[1][2], theta_parities[2]),
            vxarq_u64::<{ RHO_RIGHT[8] }>(state[1][3], theta_parities[3]),
            vxarq_u64::<{ RHO_RIGHT[9] }>(state[1][4], theta_parities[4]),
        ],
        [
            vxarq_u64::<{ RHO_RIGHT[10] }>(state[2][0], theta_parities[0]),
            vxarq_u64::<{ RHO_RIGHT[11] }>(state[2][1], theta_parities[1]),
            vxarq_u64::<{ RHO_RIGHT[12] }>(state[2][2], theta_parities[2]),
            vxarq_u64::<{ RHO_RIGHT[13] }>(state[2][3], theta_parities[3]),
            vxarq_u64::<{ RHO_RIGHT[14] }>(state[2][4], theta_parities[4]),
        ],
        [
            vxarq_u64::<{ RHO_RIGHT[15] }>(state[3][0], theta_parities[0]),
            vxarq_u64::<{ RHO_RIGHT[16] }>(state[3][1], theta_parities[1]),
            vxarq_u64::<{ RHO_RIGHT[17] }>(state[3][2], theta_parities[2]),
            vxarq_u64::<{ RHO_RIGHT[18] }>(state[3][3], theta_parities[3]),
            vxarq_u64::<{ RHO_RIGHT[19] }>(state[3][4], theta_parities[4]),
        ],
        [
            vxarq_u64::<{ RHO_RIGHT[20] }>(state[4][0], theta_parities[0]),
            vxarq_u64::<{ RHO_RIGHT[21] }>(state[4][1], theta_parities[1]),
            vxarq_u64::<{ RHO_RIGHT[22] }>(state[4][2], theta_parities[2]),
            vxarq_u64::<{ RHO_RIGHT[23] }>(state[4][3], theta_parities[3]),
            vxarq_u64::<{ RHO_RIGHT[24] }>(state[4][4], theta_parities[4]),
        ],
    ]
}

#[inline(always)]
const fn pi(state: [[uint64x2_t; 5]; 5]) -> [[uint64x2_t; 5]; 5] {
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

#[target_feature(enable = "sha3")]
#[inline]
unsafe fn chi_row(row: [uint64x2_t; 5]) -> [uint64x2_t; 5] {
    [
        vbcaxq_u64(row[0], row[2], row[1]),
        vbcaxq_u64(row[1], row[3], row[2]),
        vbcaxq_u64(row[2], row[4], row[3]),
        vbcaxq_u64(row[3], row[0], row[4]),
        vbcaxq_u64(row[4], row[1], row[0]),
    ]
}

#[target_feature(enable = "sha3")]
#[inline]
unsafe fn chi(state: &[[uint64x2_t; 5]; 5]) -> [[uint64x2_t; 5]; 5] {
    [
        chi_row(state[0]),
        chi_row(state[1]),
        chi_row(state[2]),
        chi_row(state[3]),
        chi_row(state[4]),
    ]
}

#[inline(always)]
fn iota(i: usize, state: [[uint64x2_t; 5]; 5]) -> [[uint64x2_t; 5]; 5] {
    let mut res = state;
    // SAFETY: the module cfg guarantees aarch64 NEON; operands are initialized vectors.
    unsafe {
        res[0][0] = veorq_u64(state[0][0], RC[i]);
    }
    res
}

#[target_feature(enable = "sha3")]
#[inline]
unsafe fn round(i: usize, state: &mut [uint64x2_t; 25]) {
    let mut mat = form_matrix(*state);
    mat = theta_rho(&mat);
    mat = pi(mat);
    mat = chi(&mat);
    mat = iota(i, mat);
    *state = flatten(mat);
}

/// # Safety
/// Caller must ensure ARMv8.2-SHA3 (`sha3`) is supported by the CPU.
#[target_feature(enable = "sha3")]
pub(super) unsafe fn permute(buf: &mut [[u64; VECTOR_LEN]; 25]) {
    // SAFETY: both representations have the same size and all bit patterns are valid.
    let mut state: [uint64x2_t; 25] = transmute(*buf);
    for i in 0..24 {
        round(i, &mut state);
    }
    // SAFETY: both representations have the same size and all bit patterns are valid.
    *buf = transmute::<[uint64x2_t; 25], [[u64; VECTOR_LEN]; 25]>(state);
}
