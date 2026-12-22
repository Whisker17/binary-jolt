//! leanXMSS verification on lanes, the same function as `lean_xmss::verify`.
//!
//! A signature is `e (BE32) | R | v chain values | 32 path nodes`. The message digest is
//! `Keccak-256(R | P | root | FRAME | M | BE32(e))`; its first 20 bytes are `v` two-bit digits, most significant
//! first in a byte, which must sum to `T`. Each chain walks from its digit to `w - 1`, the ends hash to the leaf, and
//! the path folds the leaf to the root.

use lean_xmss::internals::{
    ADRS_CHAIN, ADRS_TREE, ADRS_WOTS_PK, CHAIN_LEN, FRAME, N, PREFIX_LEN, RANDOMIZER_LEN,
    TARGET_SUM, V,
};
use lean_xmss::{LOG_LIFETIME, MESSAGE_LEN, PUB_KEY_SIZE, SIG_SIZE};

use core::mem::MaybeUninit;

use super::{
    Prefix, Th1, Th2, Values, chain_words, const_lane, const_u32, for_each_chain, pack_three, read,
    same, value,
};
use crate::keccak::{Input, KECCAK_PAD, PAD_LAST, State, padded_lanes, permute_block};
#[cfg(not(target_os = "none"))]
use alloc::vec::Vec;

pub const PK: usize = PUB_KEY_SIZE;
pub const MESSAGE: usize = MESSAGE_LEN;

/// The lane form's words: `e`, `R`, the chain values, the path.
pub const SIGNATURE_WORDS: usize = 1 + 3 + 3 * V + 3 * LOG_LIFETIME;
const R: usize = 1;
const CHAINS: usize = 4;
const PATH: usize = CHAINS + 3 * V;
const _: () = assert!(
    N == 20
        && CHAIN_LEN == 4
        && V == 80
        && FRAME.len() == 20
        && MESSAGE_LEN == 40
        && 4 + RANDOMIZER_LEN + (V + LOG_LIFETIME) * N == SIG_SIZE
);

const FRAME_HEAD: u64 = const_u32(&FRAME, 0) << 32;
const FRAME_L8: u64 = const_lane(&FRAME, 4);
const FRAME_L9: u64 = const_lane(&FRAME, 12);

/// The lane form of a signature's bytes.
#[cfg(not(target_os = "none"))]
pub fn lane_form(signature: &[u8]) -> Vec<u64> {
    let fields = [4, RANDOMIZER_LEN]
        .into_iter()
        .chain(core::iter::repeat_n(N, V + LOG_LIFETIME));
    super::lane_form(signature, fields)
}

/// Whether `sig` signs the message at byte `msg` under the public key `P | root` at byte `pk`.
pub fn verify(input: &Input<'_>, pk: usize, msg: usize, sig: &[u64; SIGNATURE_WORDS]) -> bool {
    if !(input.holds(pk, PK) && input.holds(msg, MESSAGE_LEN)) {
        return false;
    }
    let (p, root) = (read(input, pk), read(input, pk + N));
    let e = (sig[0] as u32).swap_bytes();
    let e_be = u64::from(e.swap_bytes());
    let head = pack_three(&value(sig, R), &p, &root);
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
            e_be | u64::from(KECCAK_PAD) << 32,
            PAD_LAST,
        ],
    );
    if digit_sum(digest) != TARGET_SUM as u32 {
        return false;
    }

    let top = {
        let mut scratch = MaybeUninit::uninit();
        let mut buffer = MaybeUninit::uninit();
        let mut ends = Values::<V, { padded_lanes(PREFIX_LEN + V * N) }>::new(
            &mut buffer,
            &Prefix::new(&p, 0, 0, ADRS_WOTS_PK, e),
            0,
        );
        {
            let mut chain = Th1::new(&mut scratch, &Prefix::new(&p, 0, 0, ADRS_CHAIN, e));
            for_each_chain::<2, V, 25>(digest, &sig[CHAINS..], |i, digit, start| {
                let mut end = start;
                for j in digit..CHAIN_LEN as u32 - 1 {
                    end = chain.hash(chain_words(i as u32, j), &end);
                }
                // SAFETY: `for_each_chain::<2, V, 25>` invokes the closure exactly `V` times.
                unsafe { ends.push_unchecked(&end) };
            });
        }
        let leaf = ends.finish();

        let mut node = Th2::new(&mut scratch, &Prefix::new(&p, 0, 0, ADRS_TREE, 0));
        node.fold(sig, leaf, e, PATH, LOG_LIFETIME)
    };
    same(&top, &root)
}

/// The sum of the first 20 bytes' two-bit digits, via SWAR 8-bit lane accumulation and one byte-sum multiply.
#[inline(always)]
fn digit_sum(digest: &State) -> u32 {
    const M2: u64 = 0x3333_3333_3333_3333;
    const M4: u64 = 0x0F0F_0F0F_0F0F_0F0F;
    const BYTES: u64 = 0x0101_0101_0101_0101;
    let byte_sums = |w: u64| {
        let s = (w & M2) + ((w >> 2) & M2);
        (s & M4) + ((s >> 4) & M4)
    };
    let acc = byte_sums(digest[0]) + byte_sums(digest[1]) + byte_sums(digest[2] & 0xFFFF_FFFF);
    (acc.wrapping_mul(BYTES) >> 56) as u32
}
