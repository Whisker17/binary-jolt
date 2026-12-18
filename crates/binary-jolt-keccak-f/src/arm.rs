// Adapted from Plonky3 keccak/src/neon.rs at
// 3152b14a89067c83775a8076cc262ffc48a1fd7c, under the MIT licence.
// Notices: crates/binary-jolt-keccak-f/THIRD_PARTY_NOTICES.md.

use core::arch::aarch64::{uint64x2_t, vbicq_u64, veorq_u64, vshlq_n_u64, vsriq_n_u64};
use core::mem::transmute;

pub(super) const VECTOR_LEN: usize = 2;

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

#[inline(always)]
fn rol<const SHL_AMT: i32, const SHR_AMT: i32>(a: uint64x2_t) -> uint64x2_t {
    // SAFETY: the module cfg guarantees aarch64 NEON; operands are initialized vectors.
    unsafe { vsriq_n_u64::<SHR_AMT>(vshlq_n_u64::<SHL_AMT>(a), a) }
}

#[inline(always)]
fn rol_1(a: uint64x2_t) -> uint64x2_t {
    rol::<1, { 64 - 1 }>(a)
}

#[inline(always)]
fn rol_8(a: uint64x2_t) -> uint64x2_t {
    rol::<8, { 64 - 8 }>(a)
}

#[inline(always)]
fn rol_56(a: uint64x2_t) -> uint64x2_t {
    rol::<56, { 64 - 56 }>(a)
}

#[inline(always)]
fn get_theta_parities(state: [[uint64x2_t; 5]; 5]) -> [uint64x2_t; 5] {
    // SAFETY: the module cfg guarantees aarch64 NEON; operands are initialized vectors.
    unsafe {
        let mut par0 = veorq_u64(state[0][0], state[1][0]);
        let mut par1 = veorq_u64(state[0][1], state[1][1]);
        let mut par2 = veorq_u64(state[0][2], state[1][2]);
        let mut par3 = veorq_u64(state[0][3], state[1][3]);
        let mut par4 = veorq_u64(state[0][4], state[1][4]);

        par0 = veorq_u64(par0, state[2][0]);
        par1 = veorq_u64(par1, state[2][1]);
        par2 = veorq_u64(par2, state[2][2]);
        par3 = veorq_u64(par3, state[2][3]);
        par4 = veorq_u64(par4, state[2][4]);

        par0 = veorq_u64(par0, state[3][0]);
        par1 = veorq_u64(par1, state[3][1]);
        par2 = veorq_u64(par2, state[3][2]);
        par3 = veorq_u64(par3, state[3][3]);
        par4 = veorq_u64(par4, state[3][4]);

        par0 = veorq_u64(par0, state[4][0]);
        par1 = veorq_u64(par1, state[4][1]);
        par2 = veorq_u64(par2, state[4][2]);
        par3 = veorq_u64(par3, state[4][3]);
        par4 = veorq_u64(par4, state[4][4]);

        [
            veorq_u64(par4, rol_1(par1)),
            veorq_u64(par0, rol_1(par2)),
            veorq_u64(par1, rol_1(par3)),
            veorq_u64(par2, rol_1(par4)),
            veorq_u64(par3, rol_1(par0)),
        ]
    }
}

#[inline(always)]
fn theta(state: [[uint64x2_t; 5]; 5]) -> [[uint64x2_t; 5]; 5] {
    let theta_parities = get_theta_parities(state);

    // SAFETY: the module cfg guarantees aarch64 NEON; operands are initialized vectors.
    unsafe {
        [
            [
                veorq_u64(state[0][0], theta_parities[0]),
                veorq_u64(state[0][1], theta_parities[1]),
                veorq_u64(state[0][2], theta_parities[2]),
                veorq_u64(state[0][3], theta_parities[3]),
                veorq_u64(state[0][4], theta_parities[4]),
            ],
            [
                veorq_u64(state[1][0], theta_parities[0]),
                veorq_u64(state[1][1], theta_parities[1]),
                veorq_u64(state[1][2], theta_parities[2]),
                veorq_u64(state[1][3], theta_parities[3]),
                veorq_u64(state[1][4], theta_parities[4]),
            ],
            [
                veorq_u64(state[2][0], theta_parities[0]),
                veorq_u64(state[2][1], theta_parities[1]),
                veorq_u64(state[2][2], theta_parities[2]),
                veorq_u64(state[2][3], theta_parities[3]),
                veorq_u64(state[2][4], theta_parities[4]),
            ],
            [
                veorq_u64(state[3][0], theta_parities[0]),
                veorq_u64(state[3][1], theta_parities[1]),
                veorq_u64(state[3][2], theta_parities[2]),
                veorq_u64(state[3][3], theta_parities[3]),
                veorq_u64(state[3][4], theta_parities[4]),
            ],
            [
                veorq_u64(state[4][0], theta_parities[0]),
                veorq_u64(state[4][1], theta_parities[1]),
                veorq_u64(state[4][2], theta_parities[2]),
                veorq_u64(state[4][3], theta_parities[3]),
                veorq_u64(state[4][4], theta_parities[4]),
            ],
        ]
    }
}

#[inline(always)]
fn rho(state: [[uint64x2_t; 5]; 5]) -> [[uint64x2_t; 5]; 5] {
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

#[inline(always)]
fn chi_row(row: [uint64x2_t; 5]) -> [uint64x2_t; 5] {
    // SAFETY: the module cfg guarantees aarch64 NEON; operands are initialized vectors.
    unsafe {
        [
            veorq_u64(row[0], vbicq_u64(row[2], row[1])),
            veorq_u64(row[1], vbicq_u64(row[3], row[2])),
            veorq_u64(row[2], vbicq_u64(row[4], row[3])),
            veorq_u64(row[3], vbicq_u64(row[0], row[4])),
            veorq_u64(row[4], vbicq_u64(row[1], row[0])),
        ]
    }
}

#[inline(always)]
fn chi(state: [[uint64x2_t; 5]; 5]) -> [[uint64x2_t; 5]; 5] {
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

#[inline(always)]
fn round(i: usize, state: [uint64x2_t; 25]) -> [uint64x2_t; 25] {
    let mut state = form_matrix(state);
    state = theta(state);
    state = rho(state);
    state = pi(state);
    state = chi(state);
    state = iota(i, state);
    flatten(state)
}

pub(super) fn permute(buf: &mut [[u64; VECTOR_LEN]; 25]) {
    // SAFETY: both representations have the same size and all bit patterns are valid.
    let mut state: [uint64x2_t; 25] = unsafe { transmute(*buf) };
    for i in 0..24 {
        state = round(i, state);
    }
    // SAFETY: both representations have the same size and all bit patterns are valid.
    *buf = unsafe { transmute::<[uint64x2_t; 25], [[u64; VECTOR_LEN]; 25]>(state) };
}
