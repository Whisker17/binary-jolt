//! leanSPHINCS verification on lanes, the same function as `lean_sphincs::verify`.
//!
//! A signature is `R`, seventeen FORS openings (secret, ten path nodes), then for each layer from the bottom a
//! big-endian counter, 40 chain values and the path. The digest `Keccak-256(R | P | root | FRAME | M)` names the
//! bottom leaf and the FORS leaves; FORS recovers a key, which each layer signs in turn up to the root.

use lean_sphincs::internals::{
    ADRS_CHAIN, ADRS_ENCODING, ADRS_FORS_ROOTS, ADRS_FORS_TREE, ADRS_TREE, ADRS_WOTS_PK, CHAIN_LEN,
    COUNTER_LEN, FORS_HEIGHT, FORS_TREES, FRAME, H, LAYER_HEIGHTS, MD_BYTES, N, PREFIX_LEN,
    TARGET_SUM, V,
};
#[cfg(not(target_os = "none"))]
use lean_sphincs::SIG_SIZE;
use lean_sphincs::{MESSAGE_LEN, PUB_KEY_SIZE};

use core::mem::MaybeUninit;

use super::{
    Prefix, Th1, Th2, Value, Values, chain_words, const_lane, const_u32, for_each_chain,
    pack_three, read, same, value,
};
use crate::keccak::{Input, KECCAK_PAD, PAD_LAST, State, out_byte, padded_lanes, permute_block};
#[cfg(not(target_os = "none"))]
use alloc::vec::Vec;

pub const PK: usize = PUB_KEY_SIZE;
pub const MESSAGE: usize = MESSAGE_LEN;

const FORS: usize = 3;
const OPENING: usize = 3 * (1 + FORS_HEIGHT);
const LAYERS: usize = FORS + FORS_TREES * OPENING;
const LAYER_WORDS: [usize; 3] = [
    layer_words(LAYER_HEIGHTS[0]),
    layer_words(LAYER_HEIGHTS[1]),
    layer_words(LAYER_HEIGHTS[2]),
];
/// The lane form's words: `R`, the FORS openings, the layers.
pub const SIGNATURE_WORDS: usize = LAYERS + LAYER_WORDS[0] + LAYER_WORDS[1] + LAYER_WORDS[2];
const _: () = assert!(
    N == 20
        && CHAIN_LEN == 16
        && V == 40
        && FORS_HEIGHT == 10
        && MD_BYTES == 22
        && COUNTER_LEN == 4
        && FRAME.len() == 20
        && MESSAGE_LEN == 40
        && LAYER_HEIGHTS.len() == 3
        && LAYER_HEIGHTS[0] == 5
        && H - LAYER_HEIGHTS[0] <= 32
);

const FRAME_HEAD: u64 = const_u32(&FRAME, 0) << 32;
const FRAME_L8: u64 = const_lane(&FRAME, 4);
const FRAME_L9: u64 = const_lane(&FRAME, 12);

/// A layer's words in lane form: the counter, the chain values, the path.
const fn layer_words(height: usize) -> usize {
    1 + 3 * V + 3 * height
}

/// The lane form of a signature's bytes.
#[cfg(not(target_os = "none"))]
pub fn lane_form(signature: &[u8]) -> Vec<u64> {
    let fors = core::iter::repeat_n(N, 1 + FORS_TREES * (1 + FORS_HEIGHT));
    let layers = LAYER_HEIGHTS.iter().flat_map(|&height| {
        core::iter::once(COUNTER_LEN).chain(core::iter::repeat_n(N, V + height))
    });
    let words = super::lane_form(signature, fors.chain(layers));
    assert_eq!((signature.len(), words.len()), (SIG_SIZE, SIGNATURE_WORDS));
    words
}

/// Whether `sig` signs the message at byte `msg` under the public key `P | root` at byte `pk`.
pub fn verify(input: &Input<'_>, pk: usize, msg: usize, sig: &[u64; SIGNATURE_WORDS]) -> bool {
    if !(input.holds(pk, PK) && input.holds(msg, MESSAGE_LEN)) {
        return false;
    }
    let (p, root) = (read(input, pk), read(input, pk + N));
    let head = pack_three(&value(sig, 0), &p, &root);
    let m = input.lanes::<5>(msg);

    let mut digest = MaybeUninit::uninit();
    let digest = permute_block(
        &mut digest,
        [
            head[0],
            head[1],
            head[2],
            head[3],
            head[4],
            head[5],
            head[6],
            head[7] | FRAME_HEAD,
            FRAME_L8,
            FRAME_L9,
            m[0],
            m[1],
            m[2],
            m[3],
            m[4],
            u64::from(KECCAK_PAD),
            PAD_LAST,
        ],
    );
    let tree = u32::from_be_bytes(core::array::from_fn(|k| out_byte(digest, MD_BYTES + k)));
    let tree = u64::from(tree) & ((1 << (H - LAYER_HEIGHTS[0])) - 1);
    let leaf = u64::from(out_byte(digest, MD_BYTES + 4)) & ((1 << LAYER_HEIGHTS[0]) - 1);
    let idx = tree << LAYER_HEIGHTS[0] | leaf;

    let mut signed = fors(sig, &p, digest, idx);
    let mut at = LAYERS;
    let mut below = 0;
    for (layer, &height) in LAYER_HEIGHTS.iter().enumerate() {
        let e = idx >> below;
        let key = Key {
            p: &p,
            layer: layer as u8,
            tree: e >> height,
            leaf: (e & ((1 << height) - 1)) as u32,
        };
        let Some(next) = key.root(sig, &signed, at, height) else {
            return false;
        };
        signed = next;
        at += LAYER_WORDS[layer];
        below += height;
    }
    same(&signed, &root)
}

/// The FORS key the openings reach under the bottom key of `idx`.
fn fors(sig: &[u64; SIGNATURE_WORDS], p: &Value, digest: &State, idx: u64) -> Value {
    let (tree, leaf) = (idx >> LAYER_HEIGHTS[0], (idx & 31) as u32);
    let prefix = Prefix::new(p, 0, tree, ADRS_FORS_TREE, leaf);
    let (mut leaf_lanes, mut node_lanes) = (MaybeUninit::uninit(), MaybeUninit::uninit());
    let mut secret = Th1::new(&mut leaf_lanes, &prefix);
    let mut node = Th2::new(&mut node_lanes, &prefix);
    let mut buffer = MaybeUninit::uninit();
    let mut roots = Values::<FORS_TREES, { padded_lanes(PREFIX_LEN + FORS_TREES * N) }>::new(
        &mut buffer,
        &Prefix::new(p, 0, tree, ADRS_FORS_ROOTS, leaf),
        0,
    );
    // Tree `c`'s leaf is the `FORS_HEIGHT` digest bits from bit `FORS_HEIGHT * c`, most significant first; they lie
    // within three bytes.
    const _: () = assert!(FORS_HEIGHT + 7 <= 24);
    let leaves: [u32; FORS_TREES] = core::array::from_fn(|c| {
        let bit = FORS_HEIGHT * c;
        let window = (0..3).fold(0, |w, k| w << 8 | u32::from(out_byte(digest, bit / 8 + k)));
        window >> (24 - FORS_HEIGHT - bit % 8) & ((1 << FORS_HEIGHT) - 1)
    });
    for (c, &s) in leaves.iter().enumerate() {
        let x = (c as u32) << FORS_HEIGHT | s;
        let opening = FORS + OPENING * c;
        let words = u64::from(x.swap_bytes()) << 32;
        let leaf = secret.hash(words, &value(sig, opening));
        // SAFETY: `leaves` has length `FORS_TREES`, matching `roots`'s capacity.
        unsafe { roots.push_unchecked(&node.fold(sig, leaf, x, opening + 3, FORS_HEIGHT)) };
    }
    roots.finish()
}

/// A one-time key's coordinates: its layer, tree and leaf, under `P`.
struct Key<'a> {
    p: &'a Value,
    layer: u8,
    tree: u64,
    leaf: u32,
}

impl Key<'_> {
    #[inline(always)]
    fn prefix(&self, typ: u8, keypair: u32) -> Prefix {
        Prefix::new(self.p, self.layer, self.tree, typ, keypair)
    }

    /// The root the layer signature at word `at` reaches from `signed`, or `None` if its counter is not admissible.
    fn root(
        &self,
        sig: &[u64; SIGNATURE_WORDS],
        signed: &Value,
        at: usize,
        height: usize,
    ) -> Option<Value> {
        let p = self.prefix(ADRS_ENCODING, self.leaf).lanes(0);
        let counter = sig[at];
        let mut encoding = MaybeUninit::uninit();
        let encoding = permute_block(
            &mut encoding,
            [
                p[0],
                p[1],
                p[2],
                p[3],
                p[4],
                p[5] | signed[0] << 16,
                signed[0] >> 48 | signed[1] << 16,
                signed[1] >> 48 | signed[2] << 16 | counter << 48,
                counter >> 16 & 0xFFFF | u64::from(KECCAK_PAD) << 16,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                PAD_LAST,
            ],
        );
        if encoding_sum(encoding) != TARGET_SUM as u32 {
            return None;
        }

        let values = at + 1;
        let mut scratch = MaybeUninit::uninit();
        let mut buffer = MaybeUninit::uninit();
        let mut ends = Values::<V, { padded_lanes(PREFIX_LEN + V * N) }>::new(
            &mut buffer,
            &self.prefix(ADRS_WOTS_PK, self.leaf),
            0,
        );
        {
            let mut chain = Th1::new(&mut scratch, &self.prefix(ADRS_CHAIN, self.leaf));
            for_each_chain::<4, V, 25>(encoding, &sig[values..], |i, digit, start| {
                let mut end = start;
                for j in digit..CHAIN_LEN as u32 - 1 {
                    end = chain.hash(chain_words(i as u32, j), &end);
                }
                // SAFETY: `for_each_chain::<4, V, 25>` invokes the closure exactly `V` times.
                unsafe { ends.push_unchecked(&end) };
            });
        }
        let leaf = ends.finish();
        let mut node = Th2::new(&mut scratch, &self.prefix(ADRS_TREE, 0));
        Some(node.fold(sig, leaf, self.leaf, values + 3 * V, height))
    }
}

/// The sum of the first 20 bytes' nibbles, via SWAR 16-bit lane accumulation (sum reaches up to 600 > 255).
#[inline(always)]
fn encoding_sum(encoding: &State) -> u32 {
    const LOW4: u64 = 0x0F0F_0F0F_0F0F_0F0F;
    const LOW8: u64 = 0x00FF_00FF_00FF_00FF;
    const U16S: u64 = 0x0001_0001_0001_0001;
    let pair = |w: u64| (w & LOW4) + ((w >> 4) & LOW4);
    let acc = pair(encoding[0]) + pair(encoding[1]) + pair(encoding[2] & 0xFFFF_FFFF);
    let wide = (acc & LOW8) + ((acc >> 8) & LOW8);
    (wide.wrapping_mul(U16S) >> 48) as u32
}
