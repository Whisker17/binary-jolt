//! Batch SLH-DSA verification (FIPS 205, pure, empty context).
//!
//! Public input holds a little-endian `u64` count `c`, `c` claims `vk | message` with 32-byte messages, and
//! [`crate::END`]. Untrusted advice holds `c` signatures in claim order, padded to 8 bytes if needed, and
//! [`crate::END`]. A batch verifier returns Keccak-256 of the count and claims if every signature verifies.

pub mod sha2;
pub mod shake;

use shake::{PK, SIGNATURE, SIGNATURE_WORDS};

use crate::keccak::{Input, keccak256_prefix};

pub const MESSAGE_LEN: usize = 32;

/// The claim digest if `verify(claims, vk, message, advice, sig)`, given byte offsets, holds for every claim.
fn batch(
    claims: &Input<'_>,
    advice: &Input<'_>,
    vk_len: usize,
    sig_len: usize,
    mut verify: impl FnMut(&Input<'_>, usize, usize, &Input<'_>, usize) -> bool,
) -> Option<[u8; 32]> {
    if claims.len() < 8 {
        return None;
    }
    let count = usize::try_from(claims.lane(0)).ok()?;
    let claim = vk_len + MESSAGE_LEN;
    let claims_end = count.checked_mul(claim)?.checked_add(8)?;
    crate::check_end(claims, claims_end.div_ceil(8))?;
    let advice_end = count.checked_mul(sig_len)?;
    crate::check_end(advice, advice_end.div_ceil(8))?;
    for k in 0..count {
        let vk = 8 + claim * k;
        if !verify(claims, vk, vk + vk_len, advice, sig_len * k) {
            return None;
        }
    }
    Some(keccak256_prefix(claims, claims_end))
}

/// SLH-DSA-SHAKE-128s with [`shake::verify`]. Every claim and signature is a whole number of words.
pub fn verify_batch_shake_128s(claims: &Input<'_>, advice: &Input<'_>) -> Option<[u8; 32]> {
    batch(claims, advice, PK, SIGNATURE, |claims, vk, msg, advice, sig| {
        advice
            .array::<SIGNATURE_WORDS>(sig / 8)
            .is_some_and(|sig| shake::verify(claims, vk, msg, MESSAGE_LEN, sig))
    })
}

/// SLH-DSA-SHA2-128s with [`sha2::verify`]. Every claim and signature is a whole number of words.
pub fn verify_batch_sha2_128s(claims: &Input<'_>, advice: &Input<'_>) -> Option<[u8; 32]> {
    batch(claims, advice, PK, SIGNATURE, |claims, vk, msg, advice, sig| {
        advice
            .array::<SIGNATURE_WORDS>(sig / 8)
            .is_some_and(|sig| sha2::verify(claims, vk, msg, sig))
    })
}
