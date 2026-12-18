//! The affine group law and the width-5 wNAF double-scalar product.
//!
//! P-256 has prime order `N`, so no point other than the identity has
//! `y = 0`, and every point of the curve other than the identity is affine.
//! `None` stands for the identity.

use super::{Backend, P};
use crate::arithmetic::{add_mod, sub_mod};
use crate::{Modulus, ONE, U256, ZERO};

/// A point of the curve other than the identity.
#[derive(Clone, Copy, Debug)]
pub(super) struct Affine {
    pub(super) x: U256,
    pub(super) y: U256,
}

const W: usize = 5;
const TABLE: usize = 1 << (W - 2);
/// A wNAF expansion of a scalar below `2^256` has at most 257 digits.
const DIGITS: usize = 257;
const TWO: U256 = U256([2, 0, 0, 0]);
/// `3/2 mod P`.
const THREE_HALVES: U256 = U256([
    0x0000_0000_0000_0001,
    0x0000_0000_8000_0000,
    0x8000_0000_0000_0000,
    0x7fff_ffff_8000_0000,
]);

const fn point(x: [u64; 4], y: [u64; 4]) -> Affine {
    Affine {
        x: U256(x),
        y: U256(y),
    }
}

/// `(2i + 1)·G` for `i < TABLE`.
#[rustfmt::skip]
const G_ODD: [Affine; TABLE] = [
    point(
        [0xf4a1_3945_d898_c296, 0x7703_7d81_2deb_33a0, 0xf8bc_e6e5_63a4_40f2, 0x6b17_d1f2_e12c_4247],
        [0xcbb6_4068_37bf_51f5, 0x2bce_3357_6b31_5ece, 0x8ee7_eb4a_7c0f_9e16, 0x4fe3_42e2_fe1a_7f9b],
    ),
    point(
        [0xfb41_661b_c6e7_fd6c, 0xe6c6_b721_efad_a985, 0xc8f7_ef95_1d4b_f165, 0x5ecb_e4d1_a633_0a44],
        [0x9a79_b127_a27d_5032, 0xd82a_b036_384f_b83d, 0x374b_06ce_1a64_a2ec, 0x8734_640c_4998_ff7e],
    ),
    point(
        [0x2155_4a0d_c3d0_33ed, 0xef8c_82fd_1f5b_e524, 0xd784_c856_0866_8fdf, 0x5159_0b7a_5151_40d2],
        [0xd1d0_bb44_fda1_6da4, 0x0d01_2f00_d4d8_0888, 0x8ae1_bf36_bf8a_7926, 0xe0c1_7da8_904a_727d],
    ),
    point(
        [0x3006_2870_3187_b2a3, 0x7ef9_f8b8_a80f_ef5b, 0x25bb_3066_7c01_fb60, 0x8e53_3b6f_a0bf_7b46],
        [0xc55e_1a86_c1f4_00b4, 0x53c7_3633_cb04_1b21, 0x6d06_9f83_a6f5_9000, 0x73eb_1dbd_e033_1836],
    ),
    point(
        [0xd79e_8a4b_9094_9ee0, 0x9e0a_cb8c_2c6d_f8b3, 0x8789_38d5_1d71_f872, 0xea68_d7b6_fedf_0b71],
        [0xe85a_224a_4dd0_48fa, 0x4d71_4fea_a4de_823f, 0x8701_4a96_4a8e_a0c8, 0x2a27_44c9_72c9_fce7],
    ),
    point(
        [0x4333_91d3_74bc_21d1, 0x1674_2ed0_2550_48bf, 0x0638_379d_b0c2_1cda, 0x3ed1_13b7_883b_4c59],
        [0xe2f8_eefc_e82a_3740, 0x090d_04da_5e98_89da, 0x24c8_43af_a4f4_c68a, 0x9099_209a_ccc4_c8a2],
    ),
    point(
        [0x98e1_5d9d_4607_2c01, 0x792e_284b_65ea_d58a, 0x6180_5df2_d85e_e2fc, 0x177c_837a_e0ac_495a],
        [0x9c43_bbe2_efc7_bfd8, 0x26ee_14c3_a1fb_4df3, 0xa240_91ad_b40f_4e72, 0x63bb_58cd_4ebe_a558],
    ),
    point(
        [0x6366_8c63_e59b_9d5f, 0xae03_af92_de3a_0ef1, 0xadfb_3789_9988_8265, 0xf045_4dc6_971a_bae7],
        [0x47e5_9cde_0d03_4f36, 0x2a3b_21ce_75b5_fa3f, 0x4e65_94e5_1f96_43e6, 0xb5b9_3ee3_592e_2d1f],
    ),
];

fn mul<B: Backend>(backend: &mut B, a: &U256, b: &U256) -> U256 {
    backend.mul(Modulus::Base, a, b)
}

/// `a − 1 mod P` for `a < P`, without a borrow chain in the common case.
fn decrement(a: &U256) -> U256 {
    if a[0] == 0 {
        sub_mod(a, &ONE, &P)
    } else {
        U256([a[0] - 1, a[1], a[2], a[3]])
    }
}

/// `2·a`, with the tangent slope `(3x² − 3)/(2y) = (x² − 1)·(3/2)·y⁻¹`.
fn double<B: Backend>(backend: &mut B, a: &Affine) -> Affine {
    let x2 = mul(backend, &a.x, &a.x);
    let y_inv = backend.inv(Modulus::Base, &a.y);
    let scaled = mul(backend, &decrement(&x2), &THREE_HALVES);
    let lambda = mul(backend, &scaled, &y_inv);
    let two_x = mul(backend, &a.x, &TWO);
    let x = sub_mod(&mul(backend, &lambda, &lambda), &two_x, &P);
    let y = sub_mod(&mul(backend, &lambda, &sub_mod(&a.x, &x, &P)), &a.y, &P);
    Affine { x, y }
}

/// `a + t`, or `a − t` when `negate`.
fn add<B: Backend>(backend: &mut B, a: Option<Affine>, t: &Affine, negate: bool) -> Option<Affine> {
    let Some(a) = a else {
        let y = if negate {
            sub_mod(&ZERO, &t.y, &P)
        } else {
            t.y
        };
        return Some(Affine { x: t.x, y });
    };
    // The chord slope `(±t.y − a.y)/(t.x − a.x)`, with both signs of `−t`
    // flipped so that its numerator is a sum.
    let (dx, dy) = if negate {
        (sub_mod(&a.x, &t.x, &P), add_mod(&t.y, &a.y, &P))
    } else {
        (sub_mod(&t.x, &a.x, &P), sub_mod(&t.y, &a.y, &P))
    };
    if dx == ZERO {
        // `a = ±t`: equal points double, opposite points sum to the identity.
        return (dy == ZERO).then(|| double(backend, &a));
    }
    let dx_inv = backend.inv(Modulus::Base, &dx);
    let lambda = mul(backend, &dy, &dx_inv);
    let x = sub_mod(
        &sub_mod(&mul(backend, &lambda, &lambda), &a.x, &P),
        &t.x,
        &P,
    );
    let y = sub_mod(&mul(backend, &lambda, &sub_mod(&a.x, &x, &P)), &a.y, &P);
    Some(Affine { x, y })
}

/// `(2i + 1)·q` for `i < TABLE`. Each sum is affine, since `N` is a prime
/// above `2·TABLE + 1`; the identity case only keeps the code total.
fn odd_multiples<B: Backend>(backend: &mut B, q: &Affine) -> Option<[Affine; TABLE]> {
    let q2 = double(backend, q);
    let mut table = [*q; TABLE];
    for i in 1..TABLE {
        table[i] = add(backend, Some(table[i - 1]), &q2, false)?;
    }
    Some(table)
}

/// The width-5 wNAF digits of `k`, least significant first: every nonzero
/// digit is odd and below 16 in magnitude, as libsecp256k1's
/// `secp256k1_ecmult_wnaf` computes them.
fn wnaf(k: &U256) -> [i8; DIGITS] {
    let bits = |position: usize, count: usize| -> i32 {
        let (limb, offset) = (position / 64, position % 64);
        if limb >= 4 {
            return 0;
        }
        let mut value = k[limb] >> offset;
        if offset + count > 64 && limb < 3 {
            value |= k[limb + 1] << (64 - offset);
        }
        (value & ((1 << count) - 1)) as i32
    };
    let mut digits = [0; DIGITS];
    let mut carry = 0;
    let mut bit = 0;
    while bit < DIGITS {
        if bits(bit, 1) == carry {
            bit += 1;
            continue;
        }
        let now = W.min(DIGITS - bit);
        let mut word = bits(bit, now) + carry;
        carry = (word >> (W - 1)) & 1;
        word -= carry << W;
        digits[bit] = word as i8;
        bit += now;
    }
    digits
}

/// `u1·G + u2·q`, or `None` for the identity.
pub(super) fn double_mul<B: Backend>(
    backend: &mut B,
    u1: &U256,
    u2: &U256,
    q: &Affine,
) -> Option<Affine> {
    let q_odd = odd_multiples(backend, q)?;
    let digits = [wnaf(u1), wnaf(u2)];
    let mut sum = None;
    for i in (0..DIGITS).rev() {
        if let Some(point) = &sum {
            sum = Some(double(backend, point));
        }
        for (digits, table) in digits.iter().zip([&G_ODD, &q_odd]) {
            let digit = digits[i];
            if digit != 0 {
                let entry = &table[usize::from(digit.unsigned_abs() / 2)];
                sum = add(backend, sum, entry, digit < 0);
            }
        }
    }
    sum
}
