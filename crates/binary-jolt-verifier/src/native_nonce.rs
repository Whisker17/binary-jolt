//! Bounded little-endian words for the native binary proof envelope.

use binary_jolt_keccak::{nonce, Error};

use crate::{error::ProofDecodeError, grinding::GrindBits};

pub use binary_jolt_keccak::nonce::write;

/// Reads one nonce in the site's admitted range. Truncation,
/// overflow and range failures leave `offset` unchanged.
/// The caller must separately enforce the envelope's complete consumption.
pub fn read(bytes: &[u8], offset: &mut usize, bits: GrindBits) -> Option<u32> {
    read_checked(bytes, offset, bits).ok()
}

/// Distinguishes exhausted input from an invalid canonical nonce.
pub(crate) fn read_checked(
    bytes: &[u8],
    offset: &mut usize,
    bits: GrindBits,
) -> Result<u32, ProofDecodeError> {
    nonce::read(bytes, offset, bits).map_err(|error| {
        if error == Error::MissingNonce {
            ProofDecodeError::Truncated
        } else {
            ProofDecodeError::ProofShape
        }
    })
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "literal canonical wire vectors")]
mod tests {
    use super::{read, read_checked, write};
    use crate::{error::ProofDecodeError, grinding::GrindBits};

    // keep: (d) canonical bounded nonce encodings against little-endian vectors
    #[test]
    fn canonical_bounded_word_vectors() {
        let bits = GrindBits::new(25).unwrap();
        for nonce in [0, 1, 127, 128, 255, 16_383, 16_384, u32::MAX] {
            let expected = u64::from(nonce).to_le_bytes();
            let mut encoded = Vec::new();
            assert_eq!(write(&mut encoded, bits, nonce), Some(()));
            assert_eq!(encoded, expected);
            let mut offset = 0;
            assert_eq!(read(&encoded, &mut offset, bits), Some(nonce));
            assert_eq!(offset, encoded.len());
        }
        for difficulty in 1..=25 {
            let bits = GrindBits::new(difficulty).unwrap();
            let limit = bits.nonce_bound();
            let nonce = u32::try_from(limit - 1).unwrap();
            let mut encoded = Vec::new();
            write(&mut encoded, bits, nonce).unwrap();
            let mut offset = 0;
            assert_eq!(read(&encoded, &mut offset, bits), Some(nonce));
            assert_eq!(offset, encoded.len());
            if let Ok(outside) = u32::try_from(limit) {
                let mut encoded = vec![0x42];
                assert_eq!(write(&mut encoded, bits, outside), None);
                assert_eq!(encoded, [0x42]);
            }
        }
    }

    // keep: (e) malformed nonces leave the input offset unchanged
    #[test]
    fn malformed_nonce_does_not_consume_input() {
        let bits = GrindBits::new(25).unwrap();
        for encoded in [
            vec![],
            vec![0x80],
            vec![0x80, 0],
            vec![0x81, 0],
            vec![0x80, 0x80, 0],
            vec![0xff, 0xff, 0xff, 0xff, 0x10],
            vec![0xff, 0xff, 0xff, 0xff, 0x8f],
            vec![0x80, 0x80, 0x80, 0x80, 0x80, 1],
        ] {
            let mut bytes = vec![0x42];
            bytes.extend(encoded);
            let mut offset = 1;
            assert_eq!(read(&bytes, &mut offset, bits), None);
            assert_eq!(offset, 1);
        }
        let mut offset = 0;
        assert_eq!(
            read(&[0x80, 2], &mut offset, GrindBits::new(1).unwrap()),
            None
        );
        assert_eq!(offset, 0);
        // A parser consumes exactly one value, so an envelope can reject extras.
        assert_eq!(read(&[0; 9], &mut offset, bits), Some(0));
        assert_eq!(offset, 8);
        assert_ne!(offset, 9);
        let mut invalid_offset = usize::MAX;
        assert_eq!(read(&[], &mut invalid_offset, bits), None);
        assert_eq!(invalid_offset, usize::MAX);
        assert!(GrindBits::new(26).is_none());
    }

    // keep: (e) nonce parser distinguishes truncation from out-of-range words
    #[test]
    fn nonce_truncation_is_distinct_from_bound_failure() {
        let bits = GrindBits::new(25).unwrap();
        for (encoded, expected) in [
            (&[][..], ProofDecodeError::Truncated),
            (&[0x80][..], ProofDecodeError::Truncated),
            (&[0xff; 8][..], ProofDecodeError::ProofShape),
        ] {
            let mut offset = 0;
            assert_eq!(read_checked(encoded, &mut offset, bits), Err(expected));
            assert_eq!(offset, 0);
        }
    }
}
