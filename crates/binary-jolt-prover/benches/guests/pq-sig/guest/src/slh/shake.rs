//! SLH-DSA-SHAKE-128s verification on lanes (FIPS 205 Algorithm 24, pure, empty context).
//!
//! `F`, `H` and `T_l` are `SHAKE256(PK.seed | ADRS | M)` cut to 16 bytes. `PK.seed | ADRS` is 48 bytes, six lanes:
//! lanes 0 and 1 the seed, lane 2 the layer, lane 3 the tree, lane 4 the type and keypair, lane 5 the last two words
//! (chain and hash, or height and index), every field big endian. A [`Prefix`] holds lanes 0 to 4.

use core::mem::MaybeUninit;

use crate::block::Block;
use crate::keccak::{
    Input, Lanes, PAD_LAST, RATE_LANES, SHAKE_PAD, Sponge, State, out_byte, padded_lanes,
    permute_block, zero_state,
};
use crate::lean::{chain_words, for_each_digit, nibble_sum};

pub const N: usize = 16;
pub const PK: usize = 2 * N;
const H_PRIME: usize = 9;
const D: usize = 7;
const A: usize = 12;
const K: usize = 14;
const LEN1: usize = 32;
const LEN: usize = 35;
const W: u32 = 16;
const FORS_SIZE: usize = K * (A + 1) * N;
const XMSS_SIZE: usize = (H_PRIME + LEN) * N;
pub const SIGNATURE: usize = N + FORS_SIZE + D * XMSS_SIZE;
const _: () = assert!(SIGNATURE == 7856);

const WOTS_HASH: u32 = 0;
const WOTS_PK: u32 = 1;
const TREE: u32 = 2;
const FORS_TREE: u32 = 3;
const FORS_ROOTS: u32 = 4;
const PAD: u64 = SHAKE_PAD as u64;

/// The signature's words: `R`, the FORS openings, the hypertree layers.
pub const SIGNATURE_WORDS: usize = SIGNATURE / 8;
const FORS: usize = 2;
const OPENING: usize = 2 * (A + 1);
const LAYERS: usize = FORS + K * OPENING;
const LAYER: usize = 2 * (LEN + H_PRIME);
const _: () = assert!(LAYERS + D * LAYER == SIGNATURE_WORDS);

type Value = [u64; 2];

#[inline(always)]
fn value(sig: &[u64; SIGNATURE_WORDS], at: usize) -> Value {
    [sig[at], sig[at + 1]]
}

#[derive(Clone, Copy)]
struct Prefix([u64; 5]);

impl Prefix {
    #[inline(always)]
    fn new(seed: &Value, layer: u32, tree: u64, typ: u32, keypair: u32) -> Self {
        Self([
            seed[0],
            seed[1],
            u64::from(layer.swap_bytes()),
            tree.swap_bytes(),
            u64::from(typ.swap_bytes()) | u64::from(keypair.swap_bytes()) << 32,
        ])
    }

    /// The fixed lanes of a one-block message whose padding byte starts lane `pad_lane`.
    #[inline(always)]
    fn block(&self, pad_lane: usize) -> [u64; RATE_LANES] {
        let mut lanes = [0; RATE_LANES];
        lanes[..5].copy_from_slice(&self.0);
        lanes[pad_lane] = PAD;
        lanes[RATE_LANES - 1] |= PAD_LAST;
        lanes
    }

    /// A message in `buffer` that starts with `PK.seed | ADRS`, the last two words zero.
    #[inline(always)]
    fn lanes<'a, const L: usize>(&self, buffer: &'a mut MaybeUninit<[u64; L]>) -> Lanes<'a, L> {
        let mut lanes = Lanes::new(buffer);
        for lane in self.0 {
            lanes.push(lane);
        }
        lanes.push(0);
        lanes
    }
}

/// `F` under a prefix: lane 5 the last two address words, lanes 6 and 7 the value.
struct F<'a>(Block<'a, 0xE0>);

impl<'a> F<'a> {
    #[inline(always)]
    fn new(scratch: &'a mut MaybeUninit<State>, prefix: &Prefix) -> Self {
        Self(Block::new(scratch, prefix.block(8)))
    }

    #[inline(always)]
    fn hash(&mut self, words: u64, x: &Value) -> Value {
        let [a, b, _] = self.0.hash(|bytes| {
            bytes.u64(40, words);
            bytes.u64(48, x[0]);
            bytes.u64(56, x[1]);
        });
        [a, b]
    }
}

/// `H` under a prefix: lane 5 the last two address words, lanes 6 to 9 the children.
struct H<'a>(Block<'a, 0x3E0>);

impl<'a> H<'a> {
    #[inline(always)]
    fn new(scratch: &'a mut MaybeUninit<State>, prefix: &Prefix) -> Self {
        Self(Block::new(scratch, prefix.block(10)))
    }

    /// The root that `leaf`, at index `x` of its tree, and the `height` siblings from word `path` reach; `x` carries
    /// the tree's index base above bit `height`.
    #[inline(always)]
    fn fold(
        &mut self,
        sig: &[u64; SIGNATURE_WORDS],
        leaf: Value,
        x: u32,
        path: usize,
        height: usize,
    ) -> Value {
        crate::path::fold(
            leaf,
            x,
            height,
            |z| value(sig, path + 2 * z),
            |words, left, right| {
                let [a, b, _] = self.0.hash(|bytes| {
                    bytes.u64(40, words);
                    bytes.u64(48, left[0]);
                    bytes.u64(56, left[1]);
                    bytes.u64(64, right[0]);
                    bytes.u64(72, right[1]);
                });
                [a, b]
            },
        )
    }
}

fn finish<const L: usize>(lanes: Lanes<'_, L>) -> Value {
    let mut scratch = MaybeUninit::uninit();
    let state = zero_state(&mut scratch);
    lanes.finish(state, SHAKE_PAD);
    [state[0], state[1]]
}

/// Whether `sig` signs the `msg_len`-byte message at byte `msg` under `PK.seed | PK.root` at byte `pk`.
pub fn verify(
    input: &Input<'_>,
    pk: usize,
    msg: usize,
    msg_len: usize,
    sig: &[u64; SIGNATURE_WORDS],
) -> bool {
    if !(input.holds(pk, PK) && input.holds(msg, msg_len)) {
        return false;
    }
    let (seed, root) = (input.lanes::<2>(pk), input.lanes::<2>(pk + N));

    let mut digest = MaybeUninit::uninit();
    let digest = if msg_len == 32 {
        let m = input.lanes::<4>(msg);
        permute_block(
            &mut digest,
            [
                sig[0],
                sig[1],
                seed[0],
                seed[1],
                root[0],
                root[1],
                m[0] << 16,
                (m[0] >> 48) | (m[1] << 16),
                (m[1] >> 48) | (m[2] << 16),
                (m[2] >> 48) | (m[3] << 16),
                (m[3] >> 48) | (PAD << 16),
                0,
                0,
                0,
                0,
                0,
                PAD_LAST,
            ],
        )
    } else {
        let digest = zero_state(&mut digest);
        let mut sponge = Sponge::new(digest);
        sponge.push(sig[0], 64);
        sponge.push(sig[1], 64);
        for lane in [seed[0], seed[1], root[0], root[1]] {
            sponge.push(lane, 64);
        }
        sponge.push(0, 16);
        sponge.push_bytes(input, msg, msg_len);
        sponge.finish(SHAKE_PAD);
        digest
    };
    let bytes = |from: usize, len: usize| {
        (from..from + len).fold(0, |v, b| v << 8 | u64::from(out_byte(digest, b)))
    };
    let mut tree = bytes(21, 7) & ((1 << 54) - 1);
    let mut leaf = (bytes(28, 2) & ((1 << H_PRIME) - 1)) as u32;

    let mut node = fors(sig, &seed, digest, tree, leaf);
    for layer in 0..D as u32 {
        if layer > 0 {
            leaf = (tree & ((1 << H_PRIME) - 1)) as u32;
            tree >>= H_PRIME;
        }
        let at = LAYERS + LAYER * layer as usize;
        node = xmss(sig, &seed, layer, tree, leaf, &node, at);
    }
    node == root
}

/// `fors_pkFromSig`: index `i` is bits `12 i` to `12 i + 11` of the digest, most significant first.
fn fors(sig: &[u64; SIGNATURE_WORDS], seed: &Value, digest: &State, tree: u64, leaf: u32) -> Value {
    let prefix = Prefix::new(seed, 0, tree, FORS_TREE, leaf);
    let (mut leaf_lanes, mut node_lanes) = (MaybeUninit::uninit(), MaybeUninit::uninit());
    let mut secret = F::new(&mut leaf_lanes, &prefix);
    let mut node = H::new(&mut node_lanes, &prefix);
    let mut buffer = MaybeUninit::<[u64; padded_lanes(48 + K * N)]>::uninit();
    let mut roots = Prefix::new(seed, 0, tree, FORS_ROOTS, leaf).lanes(&mut buffer);
    for i in 0..K {
        let bit = A * i;
        let pair =
            u32::from(out_byte(digest, bit / 8)) << 8 | u32::from(out_byte(digest, bit / 8 + 1));
        let index = (pair >> (4 - bit % 8)) & ((1 << A) - 1);
        let x = (i as u32) << A | index;
        let opening = FORS + OPENING * i;
        let words = u64::from(x.swap_bytes()) << 32;
        let leaf = secret.hash(words, &value(sig, opening));
        let root = node.fold(sig, leaf, x, opening + 2, A);
        roots.push(root[0]);
        roots.push(root[1]);
    }
    finish(roots)
}

/// `xmss_pkFromSig` of layer `layer`'s signature at word `at` on `message`.
fn xmss(
    sig: &[u64; SIGNATURE_WORDS],
    seed: &Value,
    layer: u32,
    tree: u64,
    leaf: u32,
    message: &Value,
    at: usize,
) -> Value {
    let checksum =
        u64::from((W - 1) * LEN1 as u32 - nibble_sum(message[0]) - nibble_sum(message[1]));
    // The checksum's three nibbles, as digits 32 to 34 in the message's byte and nibble order.
    let digits = [
        message[0],
        message[1],
        (checksum >> 4) | (checksum & 15) << 12,
    ];

    let mut chain_lanes = MaybeUninit::uninit();
    let mut chain = F::new(
        &mut chain_lanes,
        &Prefix::new(seed, layer, tree, WOTS_HASH, leaf),
    );
    let mut buffer = MaybeUninit::<[u64; padded_lanes(48 + LEN * N)]>::uninit();
    let mut ots = Prefix::new(seed, layer, tree, WOTS_PK, leaf).lanes(&mut buffer);
    for_each_digit::<4, LEN, 3>(&digits, |i, digit| {
        let mut end = value(sig, at + 2 * i);
        for j in digit..W - 1 {
            end = chain.hash(chain_words(i as u32, j), &end);
        }
        ots.push(end[0]);
        ots.push(end[1]);
    });
    let ots = finish(ots);
    let mut node_lanes = MaybeUninit::uninit();
    let mut node = H::new(&mut node_lanes, &Prefix::new(seed, layer, tree, TREE, 0));
    node.fold(sig, ots, leaf, at + 2 * LEN, H_PRIME)
}
