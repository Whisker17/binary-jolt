//! The tweakable hash of leanXMSS and leanSPHINCS on lanes, `Th(P, A, x) = Trunc_20(Keccak-256(P | A | x))`.
//!
//! `P | A` is 42 bytes: a [`Prefix`] holds lanes 0 to 3 (`P`, then the address up to the first half of its keypair)
//! and the keypair's second half, fixed for one key and address type. The address's last two words, which change
//! from call to call, are one lane `w` (as [`chain_words`] and the path fold build it): bytes 34 to 39 go in lane 4
//! above the keypair, bytes 40 and 41 in lane 5 below the first value. So a value starts two bytes into a lane, and
//! every block is built from whole-lane stores.
//!
//! The guest reads signatures in lane form ([`lane_form`] on the host): every 20-byte value in three words, every
//! 4-byte field in one, so each value is three aligned loads. A [`Value`]'s third word holds only its last four bytes:
//! [`value`] and [`read`] clear the bytes above them, and every hash output is cut the same way.

pub mod sphincs;
pub mod xmss;

use core::mem::MaybeUninit;

use crate::block::Block;
use crate::keccak::{
    Input, KECCAK_PAD, PAD_LAST, RATE_LANES, State, absorb_block, padded_lanes, zero_state,
};
#[cfg(not(target_os = "none"))]
use alloc::vec::Vec;

/// A 20-byte value as lanes, little endian: lane 2 holds bytes 16 to 19 in its low 32 bits, and zero above.
pub type Value = [u64; 3];

const TAIL: u64 = 0xFFFF_FFFF;
const PAD: u64 = KECCAK_PAD as u64;

/// The value whose bytes are the first 20 of `lanes`.
#[inline(always)]
pub fn cut(lanes: [u64; 3]) -> Value {
    [lanes[0], lanes[1], lanes[2] & TAIL]
}

/// The 20 bytes at byte `at` of the claims.
#[inline(always)]
pub fn read(input: &Input<'_>, at: usize) -> Value {
    cut(input.lanes::<3>(at))
}

/// The value at word `at` of a signature in lane form.
#[inline(always)]
pub fn value<const S: usize>(sig: &[u64; S], at: usize) -> Value {
    cut([sig[at], sig[at + 1], sig[at + 2]])
}

/// Whether two values are equal. Comparing the arrays with `==` calls a byte-wise `memcmp`.
#[inline(always)]
pub fn same(a: &Value, b: &Value) -> bool {
    (a[0] ^ b[0]) | (a[1] ^ b[1]) | (a[2] ^ b[2]) == 0
}

/// The first 20 bytes of a Keccak-f output.
#[inline(always)]
fn digest(state: &State) -> Value {
    cut([state[0], state[1], state[2]])
}

/// Lanes 0 to 3 of `P | A` (`P`, the address's layer, tree, type and the keypair's first two bytes), then the
/// keypair's last two bytes, the low 16 bits of lane 4.
#[derive(Clone, Copy)]
pub struct Prefix([u64; 5]);

impl Prefix {
    /// The compressed address `layer (1) | tree (8) | type (1) | keypair (4) | word2 | word3`, big endian, after the
    /// 20-byte `P`: bytes 20 to 41 of the input.
    #[inline(always)]
    pub fn new(p: &Value, layer: u8, tree: u64, typ: u8, keypair: u32) -> Self {
        let tree = tree.swap_bytes();
        let keypair = u64::from(keypair.swap_bytes());
        Self([
            p[0],
            p[1],
            p[2] | u64::from(layer) << 32 | tree << 40,
            tree >> 24 | u64::from(typ) << 40 | keypair << 48,
            keypair >> 16,
        ])
    }

    /// Lanes 4 and 5 below the values: the keypair's end and the address's last two words `w`.
    #[inline(always)]
    fn words(&self, w: u64) -> [u64; 2] {
        [self.0[4] | w << 16, w >> 48]
    }

    /// The fixed lanes of a one-block hash: the prefix and the last padding bit.
    #[inline(always)]
    fn block(&self) -> [u64; RATE_LANES] {
        let mut lanes = [0; RATE_LANES];
        lanes[..4].copy_from_slice(&self.0[..4]);
        lanes[RATE_LANES - 1] = PAD_LAST;
        lanes
    }

    /// Lanes 0 to 5 of `P | A` for the address's last two words `w`; lane 5 holds bytes 40 and 41 only.
    #[inline(always)]
    pub fn lanes(&self, w: u64) -> [u64; 6] {
        let [l4, l5] = self.words(w);
        [self.0[0], self.0[1], self.0[2], self.0[3], l4, l5]
    }
}

/// Packs three values (`a | b | c`, 60 bytes) into lanes `0..7` and the low 32 bits of lane 7.
#[inline(always)]
pub fn pack_three(a: &Value, b: &Value, c: &Value) -> [u64; 8] {
    [
        a[0],
        a[1],
        a[2] | b[0] << 32,
        b[0] >> 32 | b[1] << 32,
        b[1] >> 32 | b[2] << 32,
        c[0],
        c[1],
        c[2],
    ]
}

/// Reads an 8-byte little-endian lane from a constant byte slice at `at`.
pub const fn const_lane(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes([
        bytes[at],
        bytes[at + 1],
        bytes[at + 2],
        bytes[at + 3],
        bytes[at + 4],
        bytes[at + 5],
        bytes[at + 6],
        bytes[at + 7],
    ])
}

/// Reads a 4-byte little-endian integer from a constant byte slice at `at`.
pub const fn const_u32(bytes: &[u8], at: usize) -> u64 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]) as u64
}

/// The address's last two words for chain `i`, step `j`, both below 256, so no byte swap.
#[inline(always)]
pub fn chain_words(i: u32, j: u32) -> u64 {
    debug_assert!(i < 256 && j < 256);
    u64::from(i) << 24 | u64::from(j) << 56
}

/// `Th` of one value under a prefix: a chain step or a FORS leaf. Lanes 4 to 7 change; the padding byte is byte 62.
pub struct Th1<'a> {
    block: Block<'a, 0xF0>,
    prefix: Prefix,
}

impl<'a> Th1<'a> {
    #[inline(always)]
    pub fn new(scratch: &'a mut MaybeUninit<State>, prefix: &Prefix) -> Self {
        Self {
            block: Block::new(scratch, prefix.block()),
            prefix: *prefix,
        }
    }

    #[inline(always)]
    pub fn hash(&mut self, w: u64, x: &Value) -> Value {
        let [l4, l5] = self.prefix.words(w);
        cut(self.block.hash(|bytes| {
            bytes.u64(32, l4);
            bytes.u64(40, l5 | x[0] << 16);
            bytes.u64(48, x[0] >> 48 | x[1] << 16);
            bytes.u64(56, x[1] >> 48 | x[2] << 16 | PAD << 48);
        }))
    }
}

/// `Th` of two values: a Merkle node from its children. Lanes 4 to 10 change; the padding byte is byte 82.
pub struct Th2<'a> {
    block: Block<'a, 0x7F0>,
    prefix: Prefix,
}

impl<'a> Th2<'a> {
    #[inline(always)]
    pub fn new(scratch: &'a mut MaybeUninit<State>, prefix: &Prefix) -> Self {
        Self {
            block: Block::new(scratch, prefix.block()),
            prefix: *prefix,
        }
    }

    #[inline(always)]
    pub fn hash(&mut self, w: u64, left: &Value, right: &Value) -> Value {
        let [l4, l5] = self.prefix.words(w);
        cut(self.block.hash(|bytes| {
            bytes.u64(32, l4);
            bytes.u64(40, l5 | left[0] << 16);
            bytes.u64(48, left[0] >> 48 | left[1] << 16);
            bytes.u64(56, left[1] >> 48 | left[2] << 16 | right[0] << 48);
            bytes.u64(64, right[0] >> 16 | right[1] << 48);
            bytes.u64(72, right[1] >> 16 | right[2] << 48);
            bytes.u64(80, right[2] >> 16 | PAD << 16);
        }))
    }

    /// The root that `leaf`, at index `x` of its tree, and the `height` siblings from word `path` of `sig` reach;
    /// `x` carries the tree's index base above bit `height`.
    #[inline(always)]
    pub fn fold<const S: usize>(
        &mut self,
        sig: &[u64; S],
        leaf: Value,
        x: u32,
        path: usize,
        height: usize,
    ) -> Value {
        crate::path::fold(
            leaf,
            x,
            height,
            |z| value(sig, path + 3 * z),
            |words, left, right| self.hash(words, left, right),
        )
    }
}

/// Calls `f(i, digit, start)` for the first `COUNT` `BITS`-bit digits of `lanes` (see [`for_each_digit`]), where
/// `start` is the `i`-th value of `values`, read through a pointer that moves one value per call.
#[inline(always)]
pub fn for_each_chain<const BITS: u32, const COUNT: usize, const N: usize>(
    lanes: &[u64; N],
    values: &[u64],
    mut f: impl FnMut(usize, u32, Value),
) {
    let (values, _) = values.as_chunks::<3>();
    assert!(values.len() >= COUNT);
    let mut next = values.as_ptr();
    for_each_digit::<BITS, COUNT, N>(lanes, |i, digit| {
        // SAFETY: `for_each_digit` calls this `COUNT` times, and `values` has at least `COUNT` values.
        let start = unsafe {
            let start = *next;
            next = next.add(1);
            start
        };
        f(i, digit, cut(start));
    });
}

/// Calls `f(i, digit)` for the first `COUNT` `BITS`-bit digits of `lanes`, little endian, most significant first
/// within a byte. Each lane's digits are reversed within their bytes once, so a digit is the low bits of a register
/// that shifts right.
#[inline(always)]
pub fn for_each_digit<const BITS: u32, const COUNT: usize, const N: usize>(
    lanes: &[u64; N],
    mut f: impl FnMut(usize, u32),
) {
    const NIBBLES: u64 = 0x0F0F_0F0F_0F0F_0F0F;
    const PAIRS: u64 = 0x3333_3333_3333_3333;
    let per_lane = 64 / BITS as usize;
    let () = const { assert!((BITS == 2 || BITS == 4) && COUNT * BITS as usize <= 64 * N) };
    for (lane, &word) in lanes.iter().enumerate().take(COUNT.div_ceil(per_lane)) {
        let word = (word >> 4) & NIBBLES | (word & NIBBLES) << 4;
        let mut word = if BITS == 2 {
            (word >> 2) & PAIRS | (word & PAIRS) << 2
        } else {
            word
        };
        for i in per_lane * lane..COUNT.min(per_lane * (lane + 1)) {
            f(i, (word & ((1 << BITS) - 1)) as u32);
            word >>= BITS;
        }
    }
}

/// The sum of a word's 16 nibbles.
#[inline(always)]
pub fn nibble_sum(word: u64) -> u32 {
    const LOW: u64 = 0x0F0F_0F0F_0F0F_0F0F;
    const BYTES: u64 = 0x0101_0101_0101_0101;
    (((word & LOW) + ((word >> 4) & LOW)).wrapping_mul(BYTES) >> 56) as u32
}

/// `Th` of `COUNT` values in a buffer of `L` lanes: `P | A`, the values at 20-byte steps from byte 42, then padding.
/// Two values are five lanes: an even value starts two bytes into a lane and an odd one six, and the bytes of the
/// lane it starts in that come before it are `carry`, written with it.
pub(super) struct Values<'a, const COUNT: usize, const L: usize> {
    lanes: &'a mut MaybeUninit<[u64; L]>,
    next: *mut u64,
    carry: u64,
    odd: bool,
}

impl<'a, const COUNT: usize, const L: usize> Values<'a, COUNT, L> {
    const END: usize = 42 + 20 * COUNT;
    const FITS: () = assert!(L == padded_lanes(Self::END) && L.is_multiple_of(RATE_LANES));

    #[inline(always)]
    pub(super) fn new(lanes: &'a mut MaybeUninit<[u64; L]>, prefix: &Prefix, w: u64) -> Self {
        let () = Self::FITS;
        let base = core::hint::black_box(lanes.as_mut_ptr().cast::<u64>());
        let [l0, l1, l2, l3, l4, carry] = prefix.lanes(w);
        for (k, lane) in [l0, l1, l2, l3, l4].into_iter().enumerate() {
            // SAFETY: `k < 5 < L`.
            unsafe { base.add(k).write(lane) };
        }
        Self {
            lanes,
            // SAFETY: lane 5 is inside the buffer.
            next: unsafe { base.add(5) },
            carry,
            odd: false,
        }
    }

    /// Stores the next value.
    ///
    /// # Safety
    /// Must be called at most `COUNT` times before [`Self::finish`].
    #[inline(always)]
    pub(super) unsafe fn push_unchecked(&mut self, x: &Value) {
        let p = self.next;
        // SAFETY: after `k < COUNT` calls `p` is lane `(42 + 20 k) / 8`, and the value's lanes end before lane
        // `END / 8 < L`.
        unsafe {
            if self.odd {
                p.write(self.carry | x[0] << 48);
                p.add(1).write(x[0] >> 16 | x[1] << 48);
                p.add(2).write(x[1] >> 16 | x[2] << 48);
                self.carry = x[2] >> 16;
                self.next = p.add(3);
            } else {
                p.write(self.carry | x[0] << 16);
                p.add(1).write(x[0] >> 48 | x[1] << 16);
                self.carry = x[1] >> 48 | x[2] << 16;
                self.next = p.add(2);
            }
        }
        self.odd = !self.odd;
    }

    /// `Th` of the `COUNT` values stored.
    #[inline(always)]
    pub(super) fn finish(self) -> Value {
        let base = core::hint::black_box(self.lanes.as_mut_ptr().cast::<u64>());
        let end = Self::END / 8;
        // SAFETY: `end < L` by `FITS`, and `push_unchecked` wrote every lane before it.
        let lanes = unsafe {
            assert!(self.next == base.add(end));
            base.add(end)
                .write_volatile(self.carry | PAD << (8 * (Self::END % 8)));
            for k in end + 1..L {
                base.add(k).write_volatile(0);
            }
            *base.add(L - 1) |= PAD_LAST;
            self.lanes.assume_init_ref()
        };
        let mut scratch = MaybeUninit::uninit();
        let state = zero_state(&mut scratch);
        for block in lanes.as_chunks::<RATE_LANES>().0 {
            absorb_block(state, block);
        }
        digest(state)
    }
}

/// A signature's lane form: each field of `widths` bytes in turn, little endian in `width.div_ceil(8)` words.
#[cfg(not(target_os = "none"))]
pub fn lane_form(bytes: &[u8], widths: impl IntoIterator<Item = usize>) -> Vec<u64> {
    let mut words = Vec::new();
    let mut at = 0;
    for width in widths {
        for chunk in bytes[at..at + width].chunks(8) {
            let mut lane = [0; 8];
            lane[..chunk.len()].copy_from_slice(chunk);
            words.push(u64::from_le_bytes(lane));
        }
        at += width;
    }
    assert_eq!(at, bytes.len());
    words
}
