//! leanVM's aggregation statement for raw signatures (`claims::AggregateClaims` without a DA root).
//!
//! Public input holds `AggregateClaims::to_bytes()` followed by [`END`]. Untrusted advice holds the leanXMSS
//! signatures and the leanSPHINCS signatures in lane form (`lean::xmss::lane_form`, `lean::sphincs::lane_form`),
//! each in claim order, followed by [`END`]. [`aggregate`] checks that each claim list is strictly sorted and that
//! every signature verifies, and returns Keccak-256 of the claim bytes.
#![no_std]

#[cfg(not(target_os = "none"))]
extern crate alloc;

#[cfg(not(target_os = "none"))]
use alloc::vec::Vec;

mod block;
pub mod keccak;
pub mod lean;
mod path;
pub mod slh;

use keccak::{Input, keccak256_prefix};
use lean::sphincs::{
    self, MESSAGE as SPHINCS_MESSAGE, PK as SPHINCS_PK, SIGNATURE_WORDS as SPHINCS_WORDS,
};
use lean::xmss::{self, MESSAGE as XMSS_MESSAGE, PK as XMSS_PK, SIGNATURE_WORDS as XMSS_WORDS};

/// The final byte must be nonzero because Jolt zero-fills missing input and advice bytes.
pub const END: u64 = u64::from_le_bytes(*b"PQSIG\0\0\x01");

fn check_end(input: &Input<'_>, word: usize) -> Option<()> {
    (*input.array::<1>(word)? == [END]).then_some(())
}

fn check_end_at(input: &Input<'_>, at: usize) -> Option<()> {
    (input.holds(at, 8) && input.lane(at) == END).then_some(())
}

/// A claim's bytes, `pk | message`, the same width for both schemes: ten lanes.
const CLAIM: usize = XMSS_PK + XMSS_MESSAGE;
const _: () = assert!(CLAIM == SPHINCS_PK + SPHINCS_MESSAGE && CLAIM == 80);

/// The claim digest, or `None` if a list is unsorted, either stream is malformed, or a signature fails.
pub fn aggregate(claims: &Input<'_>, advice: &Input<'_>) -> Option<[u8; 32]> {
    let (xmss_claims, at) = claim_list(claims, 0)?;
    let (sphincs_claims, at) = claim_list(claims, at)?;
    if at >= claims.len() || claims.byte(at) != 0 {
        return None;
    }
    check_end_at(claims, at + 1)?;
    let mut sig = 0;
    for k in 0..xmss_claims {
        let pk = 8 + CLAIM * k;
        let words = advice.array::<XMSS_WORDS>(sig)?;
        if !xmss::verify(claims, pk, pk + XMSS_PK, words) {
            return None;
        }
        sig += XMSS_WORDS;
    }
    let first = 16 + CLAIM * xmss_claims;
    for k in 0..sphincs_claims {
        let pk = first + CLAIM * k;
        let words = advice.array::<SPHINCS_WORDS>(sig)?;
        if !sphincs::verify(claims, pk, pk + SPHINCS_PK, words) {
            return None;
        }
        sig += SPHINCS_WORDS;
    }
    check_end(advice, sig)?;
    Some(keccak256_prefix(claims, at + 1))
}

/// Public input (`claims || END`) and untrusted advice (`signatures || END`) for `aggregate`.
#[cfg(not(target_os = "none"))]
pub fn aggregate_inputs(
    claims: &[u8],
    xmss: &[&[u8]],
    sphincs: &[&[u8]],
) -> (Vec<u8>, Vec<u8>) {
    let mut public_input = Vec::with_capacity(claims.len() + 8);
    public_input.extend_from_slice(claims);
    public_input.extend_from_slice(&END.to_le_bytes());

    let mut advice = Vec::new();
    let words = xmss
        .iter()
        .flat_map(|signature| xmss::lane_form(signature))
        .chain(
            sphincs
                .iter()
                .flat_map(|signature| sphincs::lane_form(signature)),
        );
    advice.extend(words.flat_map(u64::to_le_bytes));
    advice.extend_from_slice(&END.to_le_bytes());
    (public_input, advice)
}

/// The count of the strictly sorted claim list at byte `at` (a little-endian `u64` count, then the claims), and the
/// byte after it. `at` is a multiple of 8, and so is every claim's offset.
fn claim_list(input: &Input<'_>, at: usize) -> Option<(usize, usize)> {
    const _: () = assert!(CLAIM.is_multiple_of(8));
    let start = at.checked_add(8)?;
    if !at.is_multiple_of(8) || start > input.len() {
        return None;
    }
    let count = usize::try_from(input.lane(at)).ok()?;
    let end = count.checked_mul(CLAIM)?.checked_add(start)?;
    if end > input.len() {
        return None;
    }
    let first = start / 8;
    let claim = |k: usize| input.array::<{ CLAIM / 8 }>(first + CLAIM / 8 * k);
    // Byte-lexicographic order: the first lane that differs decides, as a big-endian number.
    let less = |a: &[u64; CLAIM / 8], b: &[u64; CLAIM / 8]| {
        (a.iter().zip(b).find(|(x, y)| x != y))
            .is_some_and(|(x, y)| x.swap_bytes() < y.swap_bytes())
    };
    let mut sorted = true;
    if count > 0 {
        let mut previous = claim(0)?;
        for k in 1..count {
            let next = claim(k)?;
            sorted &= less(previous, next);
            previous = next;
        }
    }
    sorted.then_some((count, end))
}
