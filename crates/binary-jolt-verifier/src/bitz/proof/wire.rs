use crate::{error::ProofDecodeError, grinding::GrindBits, native_nonce};
use jolt_field::F128;

#[derive(Default)]
pub(crate) struct WireBound(u64);

impl WireBound {
    pub(crate) fn append(&mut self, bytes: u64) -> Result<(), ProofDecodeError> {
        self.0 = self.0.checked_add(bytes).ok_or(ProofDecodeError::Length)?;
        Ok(())
    }

    pub(crate) fn fields(&mut self, count: usize) -> Result<(), ProofDecodeError> {
        self.append(
            u64::try_from(count)
                .map_err(|_| ProofDecodeError::Length)?
                .checked_mul(16)
                .ok_or(ProofDecodeError::Length)?,
        )
    }

    pub(crate) fn nonces(&mut self, bits: u32, count: usize) -> Result<(), ProofDecodeError> {
        if bits == 0 {
            return Ok(());
        }
        let _grind = GrindBits::new(bits).ok_or(ProofDecodeError::GrindingDifficulty { bits })?;
        self.append(
            u64::try_from(count)
                .map_err(|_| ProofDecodeError::Length)?
                .checked_mul(size_of::<u64>() as u64)
                .ok_or(ProofDecodeError::Length)?,
        )
    }

    pub(crate) fn bytes(self) -> u64 {
        self.0
    }
}

pub(crate) struct Reader<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl<'a> Reader<'a> {
    pub(crate) fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, position: 0 }
    }

    pub(crate) fn position(&self) -> usize {
        self.position
    }

    pub(crate) fn remaining(&self) -> &'a [u8] {
        self.bytes.get(self.position..).unwrap_or_default()
    }

    pub(crate) fn take(&mut self, count: usize) -> Result<&'a [u8], ProofDecodeError> {
        let end = self
            .position
            .checked_add(count)
            .ok_or(ProofDecodeError::Length)?;
        let bytes = self
            .bytes
            .get(self.position..end)
            .ok_or(ProofDecodeError::Truncated)?;
        self.position = end;
        Ok(bytes)
    }

    pub(crate) fn words(
        &mut self,
        count: usize,
    ) -> Result<impl Iterator<Item = u128> + 'a, ProofDecodeError> {
        let length = count
            .checked_mul(size_of::<u128>())
            .ok_or(ProofDecodeError::Length)?;
        Ok(self
            .take(length)?
            .as_chunks::<16>()
            .0
            .iter()
            .map(|bytes| u128::from_le_bytes(*bytes)))
    }

    pub(crate) fn integers(&mut self, count: usize) -> Result<Vec<u128>, ProofDecodeError> {
        Ok(self.words(count)?.collect())
    }

    pub(crate) fn values(&mut self, count: usize) -> Result<Vec<F128>, ProofDecodeError> {
        Ok(self.words(count)?.map(F128::from_raw).collect())
    }

    pub(crate) fn nonce(&mut self, bits: u32) -> Result<Option<u64>, ProofDecodeError> {
        if bits == 0 {
            return Ok(None);
        }
        let bits = GrindBits::new(bits).ok_or(ProofDecodeError::GrindingDifficulty { bits })?;
        native_nonce::read_checked(self.bytes, &mut self.position, bits)
            .map(|nonce| Some(u64::from(nonce)))
    }

    pub(crate) fn finish(self) -> Result<(), ProofDecodeError> {
        if self.position == self.bytes.len() {
            Ok(())
        } else {
            Err(ProofDecodeError::TrailingBytes)
        }
    }
}

pub(crate) fn write_nonce(
    out: &mut Vec<u8>,
    bits: u32,
    nonce: Option<u64>,
) -> Result<(), ProofDecodeError> {
    match (bits, nonce) {
        (0, None) => Ok(()),
        (0, Some(_)) | (_, None) => Err(ProofDecodeError::ProofShape),
        (bits, Some(nonce)) => {
            let grind =
                GrindBits::new(bits).ok_or(ProofDecodeError::GrindingDifficulty { bits })?;
            native_nonce::write(
                out,
                grind,
                u32::try_from(nonce).map_err(|_| ProofDecodeError::ProofShape)?,
            )
            .ok_or(ProofDecodeError::ProofShape)
        }
    }
}

pub(crate) fn write_values(out: &mut Vec<u8>, values: &[F128]) {
    for value in values {
        out.extend_from_slice(&value.to_raw().to_le_bytes());
    }
}
