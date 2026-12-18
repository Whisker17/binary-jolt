//! The secp256k1 group: Jacobian arithmetic, GLV splitting, wNAF expansion and
//! the interleaved double-scalar ladder shared by recovery and verification.

use crate::arithmetic::{add_p, mul_shift_384, quadruple_p, sub4, sub_p, triple_p};
use crate::{chain, square_times, Backend, Event, Modulus, Phase, Sign, N, ONE, U256, ZERO};

/// A cube root of unity mod `P`: `λ·(x, y) = (β·x, y)` for every point.
const BETA: U256 = U256([
    0xc139_6c28_7195_01ee,
    0x9cf0_4975_12f5_8995,
    0x6e64_479e_ac34_34e9,
    0x7ae9_6a2b_657c_0710,
]);
/// The cube root of unity mod `N` that acts as `β` on the curve.
const LAMBDA: U256 = U256([
    0xdf02_967c_1b23_bd72,
    0x122e_22ea_2081_6678,
    0xa526_1c02_8812_645a,
    0x5363_ad4c_c05c_30e0,
]);
// The lattice basis and rounding constants of libsecp256k1's
// `secp256k1_scalar_split_lambda`: `g1 = round(2^384·b2/N)`,
// `g2 = round(2^384·(−b1)/N)`.
const MINUS_B1: U256 = U256([0x6f54_7fa9_0abf_e4c3, 0xe443_7ed6_010e_8828, 0, 0]);
const MINUS_B2: U256 = U256([
    0xd765_cda8_3db1_562c,
    0x8a28_0ac5_0774_346d,
    0xffff_ffff_ffff_fffe,
    0xffff_ffff_ffff_ffff,
]);
const G1: U256 = U256([
    0xe893_209a_45db_b031,
    0x3daa_8a14_71e8_ca7f,
    0xe86c_90e4_9284_eb15,
    0x3086_d221_a7d4_6bcd,
]);
const G2: U256 = U256([
    0x1571_b4ae_8ac4_7f71,
    0x2212_08ac_9df5_06c6,
    0x6f54_7fa9_0abf_e4c4,
    0xe443_7ed6_010e_8828,
]);

/// wNAF window width. Digits are odd and below `2^(W−1)` in magnitude.
const W: usize = 5;
/// Odd multiples `1, 3, …, 2^(W−1) − 1` per table.
const TABLE: usize = 1 << (W - 2);
/// Digits of a GLV half below `2^128`.
const DIGITS: usize = 129;

/// `(2i + 1)·G` in affine coordinates.
const G_ODD: [Affine; TABLE] = [
    affine(
        [
            0x59f2_815b_16f8_1798,
            0x029b_fcdb_2dce_28d9,
            0x55a0_6295_ce87_0b07,
            0x79be_667e_f9dc_bbac,
        ],
        [
            0x9c47_d08f_fb10_d4b8,
            0xfd17_b448_a685_5419,
            0x5da4_fbfc_0e11_08a8,
            0x483a_da77_26a3_c465,
        ],
    ),
    affine(
        [
            0x8601_f113_bce0_36f9,
            0xb531_c845_836f_99b0,
            0x4934_4f85_f89d_5229,
            0xf930_8a01_9258_c310,
        ],
        [
            0x6cb9_fd75_84b8_e672,
            0x6500_a999_34c2_231b,
            0x0fe3_37e6_2a37_f356,
            0x388f_7b0f_632d_e814,
        ],
    ),
    affine(
        [
            0xcba8_d569_b240_efe4,
            0xe88b_84bd_dc61_9ab7,
            0x55b4_a725_0a5c_5128,
            0x2f8b_de4d_1a07_2093,
        ],
        [
            0xdca8_7d3a_a6ac_62d6,
            0xf788_271b_ab0d_6840,
            0xd4db_a9dd_a6c9_c426,
            0xd8ac_2226_36e5_e3d6,
        ],
    ),
    affine(
        [
            0xe92b_dded_cac4_f9bc,
            0x3d41_9b7e_0330_e39c,
            0xa398_f365_f2ea_7a0e,
            0x5cbd_f064_6e5d_b4ea,
        ],
        [
            0xa508_2628_0872_64da,
            0xa813_d0b8_13fd_e7b5,
            0xa317_8d6d_861a_54db,
            0x6aeb_ca40_ba25_5960,
        ],
    ),
    affine(
        [
            0xc35f_110d_fc27_ccbe,
            0xe097_9697_4c57_e714,
            0x09ad_178a_9f55_9abd,
            0xacd4_84e2_f0c7_f653,
        ],
        [
            0x05cc_262a_c64f_9c37,
            0xadd8_88a4_375f_8e0f,
            0x6438_0971_763b_61e9,
            0xcc33_8921_b0a7_d9fd,
        ],
    ),
    affine(
        [
            0xbbec_1789_5da0_08cb,
            0x5649_980b_e5c1_7891,
            0x5ef4_246b_70c6_5aac,
            0x774a_e7f8_58a9_411e,
        ],
        [
            0x301d_74c9_c953_c61b,
            0x372d_b1e2_dff9_d6a8,
            0x0243_dd56_d7b7_b365,
            0xd984_a032_eb6b_5e19,
        ],
    ),
    affine(
        [
            0xdeed_df8f_1940_5aa8,
            0xb075_fbc6_610e_58cd,
            0xc7d1_d205_c374_8651,
            0xf287_73c2_d975_288b,
        ],
        [
            0x29b5_cb52_db03_ed81,
            0x3a1a_06da_521f_a91f,
            0x7582_12eb_65cd_af47,
            0x0ab0_902e_8d88_0a89,
        ],
    ),
    affine(
        [
            0x44ad_bcf8_e27e_080e,
            0x31e5_946f_3c85_f79e,
            0x5a46_5ae3_095f_f411,
            0xd792_4d4f_7d43_ea96,
        ],
        [
            0xc504_dc9f_f6a2_6b58,
            0xea40_af2b_d896_d3a5,
            0x8384_2ec2_28cc_6def,
            0x581e_2872_a86c_72a6,
        ],
    ),
];

#[derive(Clone, Copy, Debug)]
pub(crate) struct Affine {
    pub(crate) x: U256,
    pub(crate) y: U256,
}

const fn affine(x: [u64; 4], y: [u64; 4]) -> Affine {
    Affine {
        x: U256(x),
        y: U256(y),
    }
}

/// `(X, Y, Z)` represents `(X/Z², Y/Z³)`; `Z = 0` is the point at infinity.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Jacobian {
    pub(crate) x: U256,
    pub(crate) y: U256,
    pub(crate) z: U256,
}

impl Jacobian {
    const INFINITY: Self = Self {
        x: ONE,
        y: ONE,
        z: ZERO,
    };

    pub(crate) fn is_infinity(&self) -> bool {
        self.z == ZERO
    }
}

/// Jacobian points stored by coordinate, so that storing or reading one
/// copies 32-byte values rather than a 96-byte point.
struct Multiples {
    x: [U256; TABLE],
    y: [U256; TABLE],
    z: [U256; TABLE],
}

impl Multiples {
    fn set(&mut self, i: usize, point: &Jacobian) {
        self.x[i] = point.x;
        self.y[i] = point.y;
        self.z[i] = point.z;
    }
}

/// A GLV half `±magnitude` with `magnitude < 2^128`.
#[derive(Clone, Copy, Debug)]
struct Half {
    magnitude: u128,
    negative: bool,
}

/// Field and scalar operations on canonical values (below their modulus).
/// Products go to the backend; additions, subtractions and small multiples
/// outside an `fma` are software and reported as events.
pub(crate) struct Ctx<'a, B: Backend> {
    pub(crate) backend: &'a mut B,
}

impl<B: Backend> Ctx<'_, B> {
    /// `k_g·G + k_p·point` by an interleaved wNAF ladder over the GLV halves
    /// of both scalars, or `None` when a split leaves the half range. Reports
    /// the `Tables` and `Ladder` phases; the caller reports `Split`.
    pub(crate) fn double_mul(
        &mut self,
        k_g: &U256,
        k_p: &U256,
        point: &Affine,
    ) -> Option<Jacobian> {
        let [k1, k2] = self.split(k_g)?;
        let [m1, m2] = self.split(k_p)?;

        self.phase(Phase::Tables);
        // `λ·(x, y) = (β·x, y)`, so the endomorphism tables hold only `x`.
        let g_lambda_x: [U256; TABLE] = core::array::from_fn(|i| self.fmul(&BETA, &G_ODD[i].x));
        let r_odd = self.odd_multiples(point);
        let r_lambda_x: [U256; TABLE] = core::array::from_fn(|i| self.fmul(&BETA, &r_odd.x[i]));

        self.phase(Phase::Ladder);
        let digits = [wnaf(k1), wnaf(k2), wnaf(m1), wnaf(m2)];
        // The ladder updates `q` in place and borrows table coordinates: copying
        // a 96-byte point compiles to a `memcpy` call.
        let mut q = Jacobian::INFINITY;
        for i in (0..DIGITS).rev() {
            self.double(&mut q);
            // The digits of `k1`, `k2`, `m1` and `m2` select multiples of `G`,
            // `λ·G`, `point` and `λ·point`.
            for (j, expansion) in digits.iter().enumerate() {
                let Some((index, negative)) = digit(expansion[i]) else {
                    continue;
                };
                let (x, y, z) = if j < 2 {
                    let point = &G_ODD[index];
                    let x = if j == 0 { &point.x } else { &g_lambda_x[index] };
                    (x, &point.y, None)
                } else {
                    let x = if j == 2 {
                        &r_odd.x[index]
                    } else {
                        &r_lambda_x[index]
                    };
                    (x, &r_odd.y[index], Some(&r_odd.z[index]))
                };
                let negated;
                let y = if negative {
                    negated = self.fneg(y);
                    &negated
                } else {
                    y
                };
                match z {
                    None => self.add_mixed(&mut q, x, y),
                    Some(z) => self.add(&mut q, x, y, z),
                }
            }
        }
        Some(q)
    }

    pub(crate) fn phase(&mut self, phase: Phase) {
        self.backend.observe(Event::Phase(phase));
    }

    pub(crate) fn fmul(&mut self, a: &U256, b: &U256) -> U256 {
        self.backend.mul(Modulus::Base, a, b)
    }

    pub(crate) fn ffma(&mut self, signs: [Sign; 2], operands: [&U256; 5]) -> U256 {
        self.backend.fma(Modulus::Base, signs, operands)
    }

    fn fadd(&mut self, a: &U256, b: &U256) -> U256 {
        self.backend.observe(Event::Add(Modulus::Base));
        add_p(a, b)
    }

    fn fsub(&mut self, a: &U256, b: &U256) -> U256 {
        self.backend.observe(Event::Sub(Modulus::Base));
        sub_p(a, b)
    }

    pub(crate) fn fneg(&mut self, a: &U256) -> U256 {
        self.fsub(&ZERO, a)
    }

    /// `3·a`, reported as one scaling.
    fn ftriple(&mut self, a: &U256) -> U256 {
        self.backend.observe(Event::Scale(Modulus::Base));
        triple_p(a)
    }

    /// `4·a`, reported as one scaling.
    fn fquadruple(&mut self, a: &U256) -> U256 {
        self.backend.observe(Event::Scale(Modulus::Base));
        quadruple_p(a)
    }

    /// The square root `a^((P+1)/4)`, or `None` when `a` is not a square.
    pub(crate) fn fsqrt(&mut self, a: &U256) -> Option<U256> {
        let [x2, x22, x223] = chain(self.backend, a);
        let t = square_times(self.backend, &x223, 23, &x22);
        let t = square_times(self.backend, &t, 6, &x2);
        let t = self.fmul(&t, &t);
        let root = self.fmul(&t, &t);
        (self.fmul(&root, &root) == *a).then_some(root)
    }

    /// Writes `k = k1 + k2·λ mod N` with `|k1|, |k2| < 2^128`
    /// (libsecp256k1 `secp256k1_scalar_split_lambda`).
    fn split(&mut self, k: &U256) -> Option<[Half; 2]> {
        let c1 = mul_shift_384(k, &G1);
        let c2 = mul_shift_384(k, &G2);
        let plus = [Sign::Plus, Sign::Plus];
        let k2 = self.backend.fma(
            Modulus::Order,
            plus,
            [&c1, &MINUS_B1, &c2, &MINUS_B2, &ZERO],
        );
        let k1 = self.backend.fma(
            Modulus::Order,
            [Sign::Minus, Sign::Plus],
            [k, &ONE, &k2, &LAMBDA, &ZERO],
        );
        Some([half(&k1)?, half(&k2)?])
    }

    /// `(2i + 1)·R` for `i < TABLE`.
    fn odd_multiples(&mut self, point: &Affine) -> Multiples {
        let mut table = Multiples {
            x: [point.x; TABLE],
            y: [point.y; TABLE],
            z: [ONE; TABLE],
        };
        let mut double = Jacobian {
            x: point.x,
            y: point.y,
            z: ONE,
        };
        self.double(&mut double);
        let mut multiple = double;
        self.add_mixed(&mut multiple, &point.x, &point.y);
        table.set(1, &multiple);
        for i in 2..TABLE {
            self.add(&mut multiple, &double.x, &double.y, &double.z);
            table.set(i, &multiple);
        }
        table
    }

    /// Replaces `p` by `2·p` (`dbl-2009-l` for `a = 0` with `D = 4·X·Y²`):
    /// seven products, two of them inside an `fma`.
    fn double(&mut self, p: &mut Jacobian) {
        if p.is_infinity() {
            return;
        }
        let a = self.fmul(&p.x, &p.x);
        let b = self.fmul(&p.y, &p.y);
        let b4 = self.fquadruple(&b);
        let d = self.fmul(&p.x, &b4);
        let e = self.ftriple(&a);
        // X3 = E² − 2D.
        let minus = [Sign::Minus, Sign::Minus];
        let x = self.ffma(minus, [&e, &e, &d, &ONE, &d]);
        let b8 = self.fadd(&b4, &b4);
        let c8 = self.fmul(&b, &b8);
        let dx = self.fsub(&d, &x);
        // Y3 = E·(D − X3) − 8C.
        let y = self.ffma([Sign::Plus, Sign::Minus], [&e, &dx, &ZERO, &ZERO, &c8]);
        let y2 = self.fadd(&p.y, &p.y);
        p.z = self.fmul(&y2, &p.z);
        p.x = x;
        p.y = y;
    }

    /// Replaces `p` by `p + (x2, y2)` for an affine second point
    /// (`madd-2004-hmv`): eleven products.
    fn add_mixed(&mut self, p: &mut Jacobian, x2: &U256, y2: &U256) {
        if p.is_infinity() {
            p.x = *x2;
            p.y = *y2;
            p.z = ONE;
            return;
        }
        let z1z1 = self.fmul(&p.z, &p.z);
        let z1z1z1 = self.fmul(&z1z1, &p.z);
        let u2 = self.fmul(x2, &z1z1);
        let s2 = self.fmul(y2, &z1z1z1);
        self.add_tail(p, None, &u2, &s2);
    }

    /// Replaces `p` by `p + (x2, y2, z2)` for a Jacobian second point
    /// (`add-2007-bl` without the doubled `r`): sixteen products.
    fn add(&mut self, p: &mut Jacobian, x2: &U256, y2: &U256, z2: &U256) {
        if p.is_infinity() {
            p.x = *x2;
            p.y = *y2;
            p.z = *z2;
            return;
        }
        if *z2 == ZERO {
            return;
        }
        let z1z1 = self.fmul(&p.z, &p.z);
        let z2z2 = self.fmul(z2, z2);
        let z1z1z1 = self.fmul(&z1z1, &p.z);
        let z2z2z2 = self.fmul(&z2z2, z2);
        let u1 = self.fmul(&p.x, &z2z2);
        let u2 = self.fmul(x2, &z1z1);
        let s1 = self.fmul(&p.y, &z2z2z2);
        let s2 = self.fmul(y2, &z1z1z1);
        let z1z2 = self.fmul(&p.z, z2);
        self.add_tail(p, Some([&u1, &s1, &z1z2]), &u2, &s2);
    }

    /// The common end of both additions for `x1 = U1`, `y1 = S1`, `x2 = U2`,
    /// `y2 = S2` on the common denominator `z`: seven products, three of them
    /// inside an `fma`. `first` holds `[U1, S1, z]`, or `None` when they are
    /// `p`'s own coordinates (an affine second point). The result replaces
    /// `p` after the last read of `first`.
    fn add_tail(&mut self, p: &mut Jacobian, first: Option<[&U256; 3]>, u2: &U256, s2: &U256) {
        let [u1, s1, z] = first.unwrap_or([&p.x, &p.y, &p.z]);
        let h = self.fsub(u2, u1);
        let r = self.fsub(s2, s1);
        if h == ZERO {
            if r == ZERO {
                self.double(p);
            } else {
                *p = Jacobian::INFINITY;
            }
            return;
        }
        let hh = self.fmul(&h, &h);
        let hhh = self.fmul(&hh, &h);
        let v = self.fmul(u1, &hh);
        let v2 = self.fadd(&v, &v);
        // X3 = R² − H³ − 2V.
        let x = self.ffma([Sign::Minus, Sign::Minus], [&r, &r, &hhh, &ONE, &v2]);
        let vx = self.fsub(&v, &x);
        // Y3 = R·(V − X3) − S1·H³.
        let y = self.ffma([Sign::Minus, Sign::Plus], [&r, &vx, s1, &hhh, &ZERO]);
        p.z = self.fmul(z, &h);
        p.x = x;
        p.y = y;
    }
}

/// The table index and sign of a nonzero wNAF digit.
fn digit(d: i8) -> Option<(usize, bool)> {
    (d != 0).then(|| ((d.unsigned_abs() >> 1) as usize, d < 0))
}

fn half(k: &U256) -> Option<Half> {
    let (magnitude, negative) = if k[2] == 0 && k[3] == 0 {
        (*k, false)
    } else {
        (sub4(&N, k).0, true)
    };
    (magnitude[2] == 0 && magnitude[3] == 0).then(|| Half {
        magnitude: u128::from(magnitude[0]) | u128::from(magnitude[1]) << 64,
        negative,
    })
}

/// The width-`W` NAF of a GLV half, with its sign folded into the digits
/// (libsecp256k1 `secp256k1_ecmult_wnaf`).
fn wnaf(half: Half) -> [i8; DIGITS] {
    let k = half.magnitude;
    let bits = |position: usize, count: usize| -> i32 {
        if position >= 128 {
            0
        } else {
            ((k >> position) & ((1 << count) - 1)) as i32
        }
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
        digits[bit] = (if half.negative { -word } else { word }) as i8;
        bit += now;
    }
    digits
}
