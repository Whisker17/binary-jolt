//! Host-side inputs and expected outputs of the recovery guest. Recovery `i`
//! signs a Keccak-256-seeded message under a Keccak-256-seeded key with k256
//! (RFC 6979), so every count yields the same signatures on every host.

extern crate alloc;

use crate::{Signature, CAPACITY, U256};
use alloc::vec::Vec;
use k256::ecdsa::SigningKey;
use sha3::{Digest, Keccak256};

/// A signature and its signer's uncompressed key `x ‖ y`, computed by k256.
#[derive(Clone, Copy)]
pub struct Recovery {
    pub signature: Signature,
    pub key: [u8; 64],
}

fn seed(label: &str, index: u64) -> [u8; 32] {
    Keccak256::new()
        .chain_update(label)
        .chain_update(index.to_le_bytes())
        .finalize()
        .into()
}

/// Recovery `index`, or `None` in the negligible case that its key seed is
/// not a valid scalar.
pub fn recovery(index: u64) -> Option<Recovery> {
    let signer = SigningKey::from_bytes(&seed("ecrecover-key", index).into()).ok()?;
    let z = seed("ecrecover-message", index);
    let (signature, id) = signer.sign_prehash_recoverable(&z).ok()?;
    let key = signer
        .verifying_key()
        .to_encoded_point(false)
        .as_bytes()
        .get(1..)?
        .try_into()
        .ok()?;
    Some(Recovery {
        signature: Signature {
            z: U256::from_be_bytes(&z),
            r: U256::from_be_bytes(&signature.r().to_bytes().into()),
            s: U256::from_be_bytes(&signature.s().to_bytes().into()),
            v: u64::from(id.to_byte()),
        },
        key,
    })
}

/// Recoveries `0..count`, or `None` when `count` exceeds [`CAPACITY`] or a
/// recovery is `None`.
pub fn recoveries(count: usize) -> Option<Vec<Recovery>> {
    if count > CAPACITY {
        return None;
    }
    (0..count as u64).map(recovery).collect()
}

/// The guest input that recovers `signatures` in order.
pub fn input(signatures: &[Signature]) -> Vec<u8> {
    let mut input = Vec::with_capacity(8 + 104 * signatures.len());
    input.extend_from_slice(&(signatures.len() as u64).to_le_bytes());
    for signature in signatures {
        for value in [&signature.z, &signature.r, &signature.s] {
            input.extend_from_slice(&value.to_be_bytes());
        }
        input.extend_from_slice(&signature.v.to_le_bytes());
    }
    input
}

/// The guest output for `keys` in input order: Keccak-256 of their count as a
/// little-endian word followed by the keys.
pub fn digest<I>(keys: I) -> [u8; 32]
where
    I: IntoIterator<Item = [u8; 64]>,
    I::IntoIter: ExactSizeIterator,
{
    let keys = keys.into_iter();
    let count = keys.len() as u64;
    keys.fold(
        Keccak256::new().chain_update(count.to_le_bytes()),
        |hasher, key| hasher.chain_update(key),
    )
    .finalize()
    .into()
}

#[cfg(test)]
mod tests {
    use super::digest;

    // keep: (b) an XOR of the keys accepted swapped keys and corruptions that cancel in pairs
    #[test]
    fn digest_binds_order_and_each_key() {
        let a = [1; 64];
        let b = [2; 64];
        let mut a_flipped = a;
        a_flipped[0] ^= 4;
        let mut b_flipped = b;
        b_flipped[0] ^= 4;
        let expected = digest([a, b]);
        assert_ne!(digest([b, a]), expected);
        assert_ne!(digest([a_flipped, b_flipped]), expected);
        assert_ne!(digest([a, b, [0; 64]]), expected);
    }
}
