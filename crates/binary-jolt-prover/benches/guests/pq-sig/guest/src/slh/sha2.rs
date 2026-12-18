//! Native RV64 SLH-DSA-SHA2-128s verifier (FIPS 205 Algorithm 24, pure, empty context).
//!
//! Precomputes the SHA-256 midstate of `PK.seed || 0^48` once per signature, cutting every `F`, `H`, and `T_l`
//! call by one compression and eliminating byte-slice copying and unaligned accesses.

use super::MESSAGE_LEN;
use super::shake::{N, PK, SIGNATURE_WORDS};
use crate::keccak::Input;

const H_PRIME: usize = 9;
const D: usize = 7;
const A: usize = 12;
const K: usize = 14;
const LEN1: usize = 32;
const LEN: usize = 35;
const W: u32 = 16;

const WOTS_HASH: u32 = 0;
const WOTS_PK: u32 = 1;
const TREE: u32 = 2;
const FORS_TREE: u32 = 3;
const FORS_ROOTS: u32 = 4;

const FORS: usize = 2;
const OPENING: usize = 2 * (A + 1);
const LAYERS: usize = FORS + K * OPENING;
const LAYER: usize = 2 * (LEN + H_PRIME);

/// A 16-byte hash value as four big-endian `u32` words.
type Value = [u32; 4];

const SHA256_IV: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

const K256: [u32; 64] = [
    0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5, 0x3956_c25b, 0x59f1_11f1, 0x923f_82a4, 0xab1c_5ed5,
    0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3, 0x72be_5d74, 0x80de_b1fe, 0x9bdc_06a7, 0xc19b_f174,
    0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc, 0x2de9_2c6f, 0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da,
    0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7, 0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967,
    0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc, 0x5338_0d13, 0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85,
    0xa2bf_e8a1, 0xa81a_664b, 0xc24b_8b70, 0xc76c_51a3, 0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070,
    0x19a4_c116, 0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5, 0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
    0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208, 0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7, 0xc671_78f2,
];

#[inline(always)]
fn lanes_to_be(lanes: [u64; 2]) -> Value {
    [
        (lanes[0] as u32).swap_bytes(),
        ((lanes[0] >> 32) as u32).swap_bytes(),
        (lanes[1] as u32).swap_bytes(),
        ((lanes[1] >> 32) as u32).swap_bytes(),
    ]
}

#[inline(always)]
fn sig_value(sig: &[u64; SIGNATURE_WORDS], at: usize) -> Value {
    lanes_to_be([sig[at], sig[at + 1]])
}

/// One SHA-256 block compression on RV64I:
/// - Duplicates 32-bit inputs into both halves of a 64-bit register so every 32-bit rotate-right is one `srli`.
/// - Unrolls the 16-word circular schedule (`w0..w15`) so message-schedule accesses need zero index arithmetic.
fn compress(state: &mut [u32; 8], w: [u32; 16]) {
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    let [
        mut w0,
        mut w1,
        mut w2,
        mut w3,
        mut w4,
        mut w5,
        mut w6,
        mut w7,
        mut w8,
        mut w9,
        mut w10,
        mut w11,
        mut w12,
        mut w13,
        mut w14,
        mut w15,
    ] = w;

    macro_rules! round {
        ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $w:expr, $k:expr) => {{
            let eu = u64::from($e);
            let ex = eu | (eu << 32);
            let s1 = ((ex >> 6) ^ (ex >> 11) ^ (ex >> 25)) as u32;
            let ch = $g ^ ($e & ($f ^ $g));
            let t1 = $h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add($k)
                .wrapping_add($w);
            let au = u64::from($a);
            let ax = au | (au << 32);
            let s0 = ((ax >> 2) ^ (ax >> 13) ^ (ax >> 22)) as u32;
            let maj = ($a & $b) | ($c & ($a | $b));
            $d = $d.wrapping_add(t1);
            $h = t1.wrapping_add(s0).wrapping_add(maj);
        }};
    }

    macro_rules! step {
        ($w0:ident, $w1:ident, $w9:ident, $w14:ident) => {{
            let u1 = u64::from($w1);
            let x1 = u1 | (u1 << 32);
            let s0 = ((x1 >> 7) ^ (x1 >> 18) ^ (u1 >> 3)) as u32;
            let u14 = u64::from($w14);
            let x14 = u14 | (u14 << 32);
            let s1 = ((x14 >> 17) ^ (x14 >> 19) ^ (u14 >> 10)) as u32;
            $w0 = $w0.wrapping_add(s0).wrapping_add($w9).wrapping_add(s1);
            $w0
        }};
    }

    round!(a, b, c, d, e, f, g, h, w0, K256[0]);
    round!(h, a, b, c, d, e, f, g, w1, K256[1]);
    round!(g, h, a, b, c, d, e, f, w2, K256[2]);
    round!(f, g, h, a, b, c, d, e, w3, K256[3]);
    round!(e, f, g, h, a, b, c, d, w4, K256[4]);
    round!(d, e, f, g, h, a, b, c, w5, K256[5]);
    round!(c, d, e, f, g, h, a, b, w6, K256[6]);
    round!(b, c, d, e, f, g, h, a, w7, K256[7]);
    round!(a, b, c, d, e, f, g, h, w8, K256[8]);
    round!(h, a, b, c, d, e, f, g, w9, K256[9]);
    round!(g, h, a, b, c, d, e, f, w10, K256[10]);
    round!(f, g, h, a, b, c, d, e, w11, K256[11]);
    round!(e, f, g, h, a, b, c, d, w12, K256[12]);
    round!(d, e, f, g, h, a, b, c, w13, K256[13]);
    round!(c, d, e, f, g, h, a, b, w14, K256[14]);
    round!(b, c, d, e, f, g, h, a, w15, K256[15]);

    for base in [16usize, 32, 48] {
        let k = &K256[base..base + 16];
        let x0 = step!(w0, w1, w9, w14);
        round!(a, b, c, d, e, f, g, h, x0, k[0]);
        let x1 = step!(w1, w2, w10, w15);
        round!(h, a, b, c, d, e, f, g, x1, k[1]);
        let x2 = step!(w2, w3, w11, w0);
        round!(g, h, a, b, c, d, e, f, x2, k[2]);
        let x3 = step!(w3, w4, w12, w1);
        round!(f, g, h, a, b, c, d, e, x3, k[3]);
        let x4 = step!(w4, w5, w13, w2);
        round!(e, f, g, h, a, b, c, d, x4, k[4]);
        let x5 = step!(w5, w6, w14, w3);
        round!(d, e, f, g, h, a, b, c, x5, k[5]);
        let x6 = step!(w6, w7, w15, w4);
        round!(c, d, e, f, g, h, a, b, x6, k[6]);
        let x7 = step!(w7, w8, w0, w5);
        round!(b, c, d, e, f, g, h, a, x7, k[7]);
        let x8 = step!(w8, w9, w1, w6);
        round!(a, b, c, d, e, f, g, h, x8, k[8]);
        let x9 = step!(w9, w10, w2, w7);
        round!(h, a, b, c, d, e, f, g, x9, k[9]);
        let x10 = step!(w10, w11, w3, w8);
        round!(g, h, a, b, c, d, e, f, x10, k[10]);
        let x11 = step!(w11, w12, w4, w9);
        round!(f, g, h, a, b, c, d, e, x11, k[11]);
        let x12 = step!(w12, w13, w5, w10);
        round!(e, f, g, h, a, b, c, d, x12, k[12]);
        let x13 = step!(w13, w14, w6, w11);
        round!(d, e, f, g, h, a, b, c, x13, k[13]);
        let x14 = step!(w14, w15, w7, w12);
        round!(c, d, e, f, g, h, a, b, x14, k[14]);
        let x15 = step!(w15, w0, w8, w13);
        round!(b, c, d, e, f, g, h, a, x15, k[15]);
    }

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

/// First 14 bytes of compressed `ADRS^c`: `layer(1) | tree(8) | type(1) | keypair(4)`.
#[derive(Clone, Copy)]
struct Prefix {
    w0: u32,
    w1: u32,
    w2: u32,
    kp_lo: u32,
}

impl Prefix {
    #[inline(always)]
    fn new(layer: u32, tree: u64, typ: u32, keypair: u32) -> Self {
        Self {
            w0: (layer << 24) | ((tree >> 40) as u32 & 0x00FF_FFFF),
            w1: (tree >> 8) as u32,
            w2: ((tree as u32 & 0xFF) << 24) | (typ << 16) | (keypair >> 16),
            kp_lo: keypair << 16,
        }
    }

    #[inline(always)]
    fn f(&self, mid: &[u32; 8], word1: u32, word2: u32, x: &Value) -> Value {
        let mut s = *mid;
        compress(
            &mut s,
            [
                self.w0,
                self.w1,
                self.w2,
                self.kp_lo | (word1 >> 16),
                (word1 << 16) | (word2 >> 16),
                (word2 << 16) | (x[0] >> 16),
                (x[0] << 16) | (x[1] >> 16),
                (x[1] << 16) | (x[2] >> 16),
                (x[2] << 16) | (x[3] >> 16),
                (x[3] << 16) | 0x8000,
                0,
                0,
                0,
                0,
                0,
                816,
            ],
        );
        [s[0], s[1], s[2], s[3]]
    }

    #[inline(always)]
    fn h(&self, mid: &[u32; 8], word1: u32, word2: u32, left: &Value, right: &Value) -> Value {
        let mut s = *mid;
        compress(
            &mut s,
            [
                self.w0,
                self.w1,
                self.w2,
                self.kp_lo | (word1 >> 16),
                (word1 << 16) | (word2 >> 16),
                (word2 << 16) | (left[0] >> 16),
                (left[0] << 16) | (left[1] >> 16),
                (left[1] << 16) | (left[2] >> 16),
                (left[2] << 16) | (left[3] >> 16),
                (left[3] << 16) | (right[0] >> 16),
                (right[0] << 16) | (right[1] >> 16),
                (right[1] << 16) | (right[2] >> 16),
                (right[2] << 16) | (right[3] >> 16),
                (right[3] << 16) | 0x8000,
                0,
                944,
            ],
        );
        [s[0], s[1], s[2], s[3]]
    }

    fn fold(
        &self,
        mid: &[u32; 8],
        sig: &[u64; SIGNATURE_WORDS],
        mut node: Value,
        x: u32,
        path: usize,
        height: usize,
    ) -> Value {
        let mut idx = x;
        for z in 0..height {
            let bit = idx & 1;
            idx >>= 1;
            let other = sig_value(sig, path + 2 * z);
            node = if bit == 0 {
                self.h(mid, z as u32 + 1, idx, &node, &other)
            } else {
                self.h(mid, z as u32 + 1, idx, &other, &node)
            };
        }
        node
    }
}

/// Streaming `T_l` hash from `midstate` for `l` 16-byte values (22-byte `ADRS^c` with zero `word1`, `word2`).
struct TLen {
    state: [u32; 8],
    block: [u32; 16],
    pos: usize,
    carry: u32,
    bytes: u32,
}

impl TLen {
    #[inline(always)]
    fn new(mid: &[u32; 8], prefix: &Prefix) -> Self {
        let mut block = [0u32; 16];
        block[0] = prefix.w0;
        block[1] = prefix.w1;
        block[2] = prefix.w2;
        block[3] = prefix.kp_lo;
        Self {
            state: *mid,
            block,
            pos: 5,
            carry: 0,
            bytes: 64 + 22,
        }
    }

    #[inline(always)]
    fn push_word(&mut self, word: u32) {
        self.block[self.pos] = word;
        self.pos += 1;
        if self.pos == 16 {
            compress(&mut self.state, self.block);
            self.pos = 0;
        }
    }

    #[inline(always)]
    fn push(&mut self, v: &Value) {
        self.push_word(self.carry | (v[0] >> 16));
        self.push_word((v[0] << 16) | (v[1] >> 16));
        self.push_word((v[1] << 16) | (v[2] >> 16));
        self.push_word((v[2] << 16) | (v[3] >> 16));
        self.carry = v[3] << 16;
        self.bytes += 16;
    }

    #[inline(always)]
    fn finish(mut self) -> Value {
        self.block[self.pos] = self.carry | 0x8000;
        self.pos += 1;
        if self.pos > 14 {
            while self.pos < 16 {
                self.block[self.pos] = 0;
                self.pos += 1;
            }
            compress(&mut self.state, self.block);
            self.pos = 0;
        }
        while self.pos < 14 {
            self.block[self.pos] = 0;
            self.pos += 1;
        }
        self.block[14] = 0;
        self.block[15] = self.bytes << 3;
        compress(&mut self.state, self.block);
        [self.state[0], self.state[1], self.state[2], self.state[3]]
    }
}

/// `H_msg(R, PK.seed, PK.root, 0x00 || 0x00 || M)` for 32-byte `M`, returning the 8 big-endian words of MGF1-SHA-256.
fn h_msg(r: &Value, seed: &Value, root: &Value, m: &[u32; 8]) -> [u32; 8] {
    let mut inner = SHA256_IV;
    compress(
        &mut inner,
        [
            r[0],
            r[1],
            r[2],
            r[3],
            seed[0],
            seed[1],
            seed[2],
            seed[3],
            root[0],
            root[1],
            root[2],
            root[3],
            m[0] >> 16,
            (m[0] << 16) | (m[1] >> 16),
            (m[1] << 16) | (m[2] >> 16),
            (m[2] << 16) | (m[3] >> 16),
        ],
    );
    compress(
        &mut inner,
        [
            (m[3] << 16) | (m[4] >> 16),
            (m[4] << 16) | (m[5] >> 16),
            (m[5] << 16) | (m[6] >> 16),
            (m[6] << 16) | (m[7] >> 16),
            (m[7] << 16) | 0x8000,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            82 * 8,
        ],
    );

    let mut out = SHA256_IV;
    compress(
        &mut out,
        [
            r[0], r[1], r[2], r[3], seed[0], seed[1], seed[2], seed[3], inner[0], inner[1],
            inner[2], inner[3], inner[4], inner[5], inner[6], inner[7],
        ],
    );
    compress(
        &mut out,
        [0, 0x8000_0000, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 68 * 8],
    );
    out
}

#[inline(always)]
fn digest_byte(digest: &[u32; 8], b: usize) -> u8 {
    (digest[b / 4] >> (24 - 8 * (b % 4))) as u8
}

#[inline(always)]
fn nibble_sum_u32(word: u32) -> u32 {
    let low = (word & 0x0F0F_0F0F) + ((word >> 4) & 0x0F0F_0F0F);
    let pairs = (low & 0x00FF_00FF) + ((low >> 8) & 0x00FF_00FF);
    (pairs + (pairs >> 16)) & 0xFFFF
}

/// Whether `sig` signs the 32-byte message at byte `msg` under `PK.seed | PK.root` at byte `pk`.
pub fn verify(input: &Input<'_>, pk: usize, msg: usize, sig: &[u64; SIGNATURE_WORDS]) -> bool {
    if !(input.holds(pk, PK) && input.holds(msg, MESSAGE_LEN)) {
        return false;
    }
    let seed = lanes_to_be(input.lanes::<2>(pk));
    let root = lanes_to_be(input.lanes::<2>(pk + N));
    let m_lanes = input.lanes::<4>(msg);
    let m0 = lanes_to_be([m_lanes[0], m_lanes[1]]);
    let m1 = lanes_to_be([m_lanes[2], m_lanes[3]]);
    let m = [m0[0], m0[1], m0[2], m0[3], m1[0], m1[1], m1[2], m1[3]];
    let r = sig_value(sig, 0);

    let mut mid = SHA256_IV;
    compress(
        &mut mid,
        [
            seed[0], seed[1], seed[2], seed[3], 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ],
    );

    let digest = h_msg(&r, &seed, &root, &m);
    let bytes = |from: usize, len: usize| {
        (from..from + len).fold(0u64, |v, b| v << 8 | u64::from(digest_byte(&digest, b)))
    };
    let mut tree = bytes(21, 7) & ((1 << 54) - 1);
    let mut leaf = (bytes(28, 2) & ((1 << H_PRIME) - 1)) as u32;

    let mut node = fors(&mid, sig, &digest, tree, leaf);
    for layer in 0..D as u32 {
        if layer > 0 {
            leaf = (tree & ((1 << H_PRIME) - 1)) as u32;
            tree >>= H_PRIME;
        }
        let at = LAYERS + LAYER * layer as usize;
        node = xmss(&mid, sig, layer, tree, leaf, &node, at);
    }
    node == root
}

fn fors(
    mid: &[u32; 8],
    sig: &[u64; SIGNATURE_WORDS],
    digest: &[u32; 8],
    tree: u64,
    leaf: u32,
) -> Value {
    let prefix = Prefix::new(0, tree, FORS_TREE, leaf);
    let mut roots = TLen::new(mid, &Prefix::new(0, tree, FORS_ROOTS, leaf));
    for i in 0..K {
        let bit = A * i;
        let pair = u32::from(digest_byte(digest, bit / 8)) << 8
            | u32::from(digest_byte(digest, bit / 8 + 1));
        let index = (pair >> (4 - bit % 8)) & ((1 << A) - 1);
        let x = (i as u32) << A | index;
        let opening = FORS + OPENING * i;
        let leaf_node = prefix.f(mid, 0, x, &sig_value(sig, opening));
        let root = prefix.fold(mid, sig, leaf_node, x, opening + 2, A);
        roots.push(&root);
    }
    roots.finish()
}

fn xmss(
    mid: &[u32; 8],
    sig: &[u64; SIGNATURE_WORDS],
    layer: u32,
    tree: u64,
    leaf: u32,
    message: &Value,
    at: usize,
) -> Value {
    let sum = nibble_sum_u32(message[0])
        + nibble_sum_u32(message[1])
        + nibble_sum_u32(message[2])
        + nibble_sum_u32(message[3]);
    let checksum = (W - 1) * LEN1 as u32 - sum;

    let chain = Prefix::new(layer, tree, WOTS_HASH, leaf);
    let mut ots = TLen::new(mid, &Prefix::new(layer, tree, WOTS_PK, leaf));
    let mut i = 0u32;
    for &word in message {
        for shift in (0..32).step_by(4).rev() {
            let digit = (word >> shift) & 15;
            let mut end = sig_value(sig, at + 2 * i as usize);
            for j in digit..W - 1 {
                end = chain.f(mid, i, j, &end);
            }
            ots.push(&end);
            i += 1;
        }
    }
    for shift in [8u32, 4, 0] {
        let digit = (checksum >> shift) & 15;
        let mut end = sig_value(sig, at + 2 * i as usize);
        for j in digit..W - 1 {
            end = chain.f(mid, i, j, &end);
        }
        ots.push(&end);
        i += 1;
    }
    let ots = ots.finish();
    Prefix::new(layer, tree, TREE, 0).fold(mid, sig, ots, leaf, at + 2 * LEN, H_PRIME)
}
