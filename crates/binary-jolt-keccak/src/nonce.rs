use jolt_field::F128;
use jolt_transcript::FieldTranscript;

use crate::Error;

/// The binary proof protocol's maximum nonzero grinding difficulty.
pub const MAX_GRINDING_BITS: u32 = 25;

/// A nonzero difficulty whose bounded nonce fits in a `u32`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GrindBits(u8);

impl GrindBits {
    pub const fn new(bits: u32) -> Option<Self> {
        if bits >= 1 && bits <= MAX_GRINDING_BITS {
            Some(Self(bits as u8))
        } else {
            None
        }
    }

    pub const fn get(self) -> u8 {
        self.0
    }

    pub const fn nonce_bound(self) -> u64 {
        1u64 << (self.0 + 7)
    }
}

/// Read a full LE word before narrowing. Failure leaves the cursor unchanged.
pub fn read(bytes: &[u8], offset: &mut usize, bits: GrindBits) -> Result<u32, Error> {
    let end = offset.checked_add(8).ok_or(Error::MissingNonce)?;
    let word = bytes.get(*offset..end).ok_or(Error::MissingNonce)?;
    let nonce = u64::from_le_bytes(word.try_into().map_err(|_| Error::MissingNonce)?);
    if nonce >= bits.nonce_bound() {
        return Err(Error::NonceEncoding);
    }
    *offset = end;
    Ok(nonce as u32)
}

/// Append a positive site's bounded LE word.
pub fn write(out: &mut Vec<u8>, bits: GrindBits, nonce: u32) -> Option<()> {
    if u64::from(nonce) >= bits.nonce_bound() {
        return None;
    }
    out.extend_from_slice(&u64::from(nonce).to_le_bytes());
    Some(())
}

#[cfg_attr(feature = "test-utils", derive(Clone))]
pub(crate) struct ReplayNonces<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> ReplayNonces<'a> {
    pub(crate) fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, at: 0 }
    }

    pub(crate) fn next(&mut self, bits: GrindBits) -> Result<u64, Error> {
        read(self.bytes, &mut self.at, bits).map(u64::from)
    }

    pub(crate) fn position(&self) -> usize {
        self.at
    }

    pub(crate) fn protect<T: FieldTranscript<F128>>(
        &mut self,
        transcript: &mut T,
        bits: u32,
    ) -> Result<(), Error> {
        let nonce = self.next(GrindBits::new(bits).ok_or(Error::NonceEncoding)?)?;
        transcript
            .check_public_grind(bits, Some(nonce))
            .map_err(|_| Error::Transcript)
    }

    pub(crate) fn finish(&self) -> Result<(), Error> {
        if self.at == self.bytes.len() {
            Ok(())
        } else {
            Err(Error::ExtraNonces)
        }
    }
}
