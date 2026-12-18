//! Checked reads from an admitted body. The outer envelope remains a byte
//! frame, so an incomplete final lane is visible to truncation and end checks.

use crate::{
    error::{BinaryJoltVerifierError, ProofDecodeError},
    grinding::GrindBits,
};
use binary_jolt_integer::{ProofPrime, Residue};
use jolt_field::F128;
use jolt_transcript::FieldTranscript;

pub mod list;
type Read<T> = Result<T, BinaryJoltVerifierError>;

#[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
mod replay;
#[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
use replay::Kind;
#[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
pub use replay::{ProofReads, ReadSection};

macro_rules! record {
    ($stream:expr, $len:expr, $op:expr) => {
        #[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
        replay::record($stream, $len, || $op);
    };
}

#[cfg(target_os = "zkvm")]
type Body<'a> = &'a [u64];
#[cfg(not(target_os = "zkvm"))]
type Body<'a> = &'a [u8];

#[cfg_attr(feature = "test-utils", derive(Clone))]
pub struct Stream<'a, S = Body<'a>> {
    body: S,
    tail: &'a [u8],
    at: usize,
}

pub trait Source<'a>: Copy {
    fn split(self, bytes: usize) -> Option<(Self, Self)>;
    fn bytes(self) -> &'a [u8];
    fn last_word(self) -> Option<u64>;
}

impl<'a> Source<'a> for &'a [u64] {
    #[inline]
    fn split(self, bytes: usize) -> Option<(Self, Self)> {
        self.split_at_checked(bytes / 8)
    }
    #[inline]
    fn bytes(self) -> &'a [u8] {
        bytemuck::cast_slice(self)
    }
    #[inline]
    fn last_word(self) -> Option<u64> {
        self.last().copied().map(u64::from_le)
    }
}

impl<'a> Source<'a> for &'a [u8] {
    #[inline]
    fn split(self, bytes: usize) -> Option<(Self, Self)> {
        self.split_at_checked(bytes)
    }
    #[inline]
    fn bytes(self) -> &'a [u8] {
        self
    }
    #[inline]
    fn last_word(self) -> Option<u64> {
        self.as_rchunks::<8>()
            .1
            .last()
            .copied()
            .map(u64::from_le_bytes)
    }
}

impl<'a> Stream<'a> {
    pub fn new(bytes: &'a [u8], at: usize) -> Self {
        #[cfg(target_os = "zkvm")]
        {
            let (whole, tail) = bytes.as_chunks::<8>();
            match bytemuck::try_cast_slice(whole) {
                Ok(body) => Self { body, tail, at },
                Err(_) => Self {
                    body: &[],
                    tail: bytes,
                    at,
                },
            }
        }
        #[cfg(not(target_os = "zkvm"))]
        Self {
            body: bytes,
            tail: &[],
            at,
        }
    }
}

fn wire(at: usize, error: ProofDecodeError) -> BinaryJoltVerifierError {
    BinaryJoltVerifierError::Wire { at, error }
}

// Keep the aligned loads separate from callers that pack the digest into
// byte-aligned enums. Otherwise LLVM lowers the last words to byte loads on RV64.
#[cfg(target_os = "zkvm")]
#[inline(never)]
fn digest_words(words: &[u64; 4]) -> [u64; 4] {
    *words
}

fn checked_nonce(at: usize, word: u64, bits: GrindBits) -> Read<u32> {
    if word >= bits.nonce_bound() {
        return Err(wire(at, ProofDecodeError::ProofShape));
    }
    u32::try_from(word).map_err(|_| wire(at, ProofDecodeError::ProofShape))
}

/// A complete coefficient span with two little-endian words per field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fields<'a> {
    #[cfg(not(target_os = "zkvm"))]
    pairs: &'a [[u8; 16]],
    #[cfg(target_os = "zkvm")]
    pairs: &'a [[u64; 2]],
}

impl<'a> Fields<'a> {
    #[inline]
    fn read(bytes: &'a [u8], at: usize) -> Read<Self> {
        let pairs =
            bytemuck::try_cast_slice(bytes).map_err(|_| wire(at, ProofDecodeError::Length))?;
        Ok(Self { pairs })
    }

    pub fn bytes(self) -> &'a [u8] {
        bytemuck::cast_slice(self.pairs)
    }

    #[inline]
    pub fn lanes(self) -> impl ExactSizeIterator<Item = u128> + 'a {
        #[cfg(not(target_os = "zkvm"))]
        {
            self.pairs.iter().copied().map(u128::from_le_bytes)
        }
        #[cfg(target_os = "zkvm")]
        {
            self.pairs.iter().map(|&[lo, hi]| {
                u128::from(u64::from_le(lo)) | (u128::from(u64::from_le(hi)) << 64)
            })
        }
    }
}

impl<'a, S: Source<'a>> Stream<'a, S> {
    pub fn position(&self) -> usize {
        self.at
    }

    pub fn error(&self, error: ProofDecodeError) -> BinaryJoltVerifierError {
        wire(self.at, error)
    }

    #[inline]
    fn span(&mut self, len: usize, nonce: bool) -> Read<S> {
        if !len.is_multiple_of(8) {
            return Err(self.error(ProofDecodeError::Length));
        }
        let next = self
            .at
            .checked_add(len)
            .ok_or_else(|| self.error(ProofDecodeError::Length))?;
        let (part, rest) = self.body.split(len).ok_or_else(|| {
            let at = if nonce && self.body.bytes().len() >= len - 8 {
                next - 8
            } else {
                self.at
            };
            wire(at, ProofDecodeError::Truncated)
        })?;
        self.at = next;
        self.body = rest;
        Ok(part)
    }

    #[inline]
    pub fn take(&mut self, len: usize) -> Read<&'a [u8]> {
        record!(self, len, Kind::Take);
        Ok(self.span(len, false)?.bytes())
    }

    pub fn digest(&mut self) -> Read<[u8; 32]> {
        record!(self, 32, Kind::Digest);
        let bytes = self.span(32, false)?.bytes();
        #[cfg(target_os = "zkvm")]
        {
            let words: &[u64; 4] = bytemuck::try_from_bytes(bytes)
                .map_err(|_| wire(self.at - 32, ProofDecodeError::ProofShape))?;
            Ok(bytemuck::cast(digest_words(words)))
        }
        #[cfg(not(target_os = "zkvm"))]
        bytes
            .try_into()
            .map_err(|_| wire(self.at - 32, ProofDecodeError::Truncated))
    }

    pub fn rows(&mut self, count: usize, leaf_bytes: usize) -> Read<&'a [u8]> {
        if leaf_bytes == 0 || !leaf_bytes.is_multiple_of(8) {
            return Err(self.error(ProofDecodeError::Length));
        }
        let len = count
            .checked_mul(leaf_bytes)
            .ok_or_else(|| self.error(ProofDecodeError::Length))?;
        record!(self, len, Kind::Rows(leaf_bytes));
        Ok(self.span(len, false)?.bytes())
    }

    pub fn siblings(&mut self, count: usize) -> Read<&'a [u8]> {
        let len = count
            .checked_mul(32)
            .ok_or_else(|| self.error(ProofDecodeError::Length))?;
        record!(self, len, Kind::Siblings);
        Ok(self.span(len, false)?.bytes())
    }

    pub fn word(&mut self) -> Read<u64> {
        record!(self, 8, Kind::Word);
        self.read_word()
    }

    fn read_word(&mut self) -> Read<u64> {
        self.span(8, false)?
            .last_word()
            .ok_or_else(|| self.error(ProofDecodeError::Truncated))
    }

    #[cfg_attr(not(target_os = "zkvm"), inline)]
    pub fn nonce(&mut self, bits: Option<GrindBits>) -> Read<Option<u32>> {
        record!(self, 8 * usize::from(bits.is_some()), Kind::Nonce(bits));
        bits.map(|bits| {
            let at = self.at;
            checked_nonce(at, self.read_word()?, bits)
        })
        .transpose()
    }

    fn width(&self, count: usize) -> Read<usize> {
        count
            .checked_mul(16)
            .ok_or_else(|| self.error(ProofDecodeError::Length))
    }

    #[cfg_attr(not(target_os = "zkvm"), inline)]
    pub fn round(
        &mut self,
        width: usize,
        bits: Option<GrindBits>,
    ) -> Read<(Fields<'a>, Option<u32>)> {
        let bytes = self.width(width)?;
        let span = self.round_size(bytes, bits)?;
        record!(self, span, Kind::Round(width, bits));
        self.read_round(span, bits, Ok)
    }

    #[cfg_attr(not(target_os = "zkvm"), inline)]
    pub fn residue_round<'q>(
        &mut self,
        fq: &ProofPrime<'q>,
        bits: Option<GrindBits>,
    ) -> Read<([Residue<'q>; 2], Option<u32>)> {
        let at = self.at;
        let span = self.round_size(32, bits)?;
        record!(
            self,
            span,
            Kind::ResidueRound(Box::new(*fq.modulus()), bits)
        );
        self.read_round(span, bits, |bytes| {
            let mut values = [fq.zero(); 2];
            for (i, (slot, raw)) in values.iter_mut().zip(bytes.lanes()).enumerate() {
                *slot = fq
                    .from_canonical(raw)
                    .map_err(|_| wire(at + 16 * i, ProofDecodeError::ProofShape))?;
            }
            Ok(values)
        })
    }

    #[inline]
    fn round_size(&self, bytes: usize, bits: Option<GrindBits>) -> Read<usize> {
        bytes
            .checked_add(8 * usize::from(bits.is_some()))
            .ok_or_else(|| self.error(ProofDecodeError::Length))
    }

    #[inline]
    fn read_round<R>(
        &mut self,
        span: usize,
        bits: Option<GrindBits>,
        decode: impl FnOnce(Fields<'a>) -> Read<R>,
    ) -> Read<(R, Option<u32>)> {
        let at = self.at;
        let part = self.span(span, bits.is_some())?;
        let Some(bits) = bits else {
            return Ok((decode(Fields::read(part.bytes(), at)?)?, None));
        };
        let fields = part
            .bytes()
            .get(..span - 8)
            .ok_or_else(|| self.error(ProofDecodeError::Truncated))?;
        let values = decode(Fields::read(fields, at)?)?;
        let word = part
            .last_word()
            .ok_or_else(|| self.error(ProofDecodeError::Truncated))?;
        Ok((values, Some(checked_nonce(self.at - 8, word, bits)?)))
    }

    #[inline]
    fn field_storage<T>(&mut self, span: usize) -> Read<(Fields<'a>, Vec<T>)> {
        let at = self.at;
        let fields = Fields::read(self.span(span, false)?.bytes(), at)?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(span / 16)
            .map_err(|_| wire(at, ProofDecodeError::Length))?;
        Ok((fields, values))
    }

    pub fn raw_u128(&mut self, len: usize) -> Read<Vec<u128>> {
        let span = self.width(len)?;
        record!(self, span, Kind::Raw);
        let (fields, mut values) = self.field_storage(span)?;
        values.extend(fields.lanes());
        Ok(values)
    }

    pub fn residues<'q>(&mut self, fq: &ProofPrime<'q>, len: usize) -> Read<Vec<Residue<'q>>> {
        let span = self.width(len)?;
        record!(self, span, Kind::Residues(Box::new(*fq.modulus())));
        let at = self.at;
        let (fields, mut values) = self.field_storage(span)?;
        for (index, raw) in fields.lanes().enumerate() {
            values.push(
                fq.from_canonical(raw)
                    .map_err(|_| wire(at + 16 * index, ProofDecodeError::ProofShape))?,
            );
        }
        Ok(values)
    }

    pub fn vector(&mut self, len: usize) -> Read<Vec<F128>> {
        let span = self.width(len)?;
        record!(self, span, Kind::Vector);
        let (fields, mut values) = self.field_storage(span)?;
        values.extend(fields.lanes().map(F128::from_raw));
        Ok(values)
    }

    pub fn values<const N: usize>(&mut self) -> Read<[F128; N]> {
        let mut values = [F128::default(); N];
        self.values_into(&mut values)?;
        Ok(values)
    }

    #[inline]
    pub(crate) fn values_into<const N: usize>(&mut self, values: &mut [F128; N]) -> Read<()> {
        let span = self.width(N)?;
        record!(self, span, Kind::Values(replay::values::<N>));
        let at = self.at;
        let fields = Fields::read(self.span(span, false)?.bytes(), at)?;
        for (slot, raw) in values.iter_mut().zip(fields.lanes()) {
            *slot = F128::from_raw(raw);
        }
        Ok(())
    }

    pub fn finish(&self) -> Read<()> {
        if self.body.bytes().is_empty() && self.tail.is_empty() {
            Ok(())
        } else {
            Err(self.error(ProofDecodeError::TrailingBytes))
        }
    }
}

pub type ProofChannel<'a, T> = Channel<'a, Body<'a>, T>;

pub struct Channel<'a, S, T> {
    pub stream: Stream<'a, S>,
    pub transcript: T,
}

impl<'a, S: Source<'a>, T: FieldTranscript<F128>> Channel<'a, S, T> {
    pub fn grind(&mut self, bits: Option<GrindBits>) -> Read<()> {
        let nonce = self.stream.nonce(bits)?.map(u64::from);
        self.transcript
            .check_public_grind(bits.map_or(0, |b| b.get().into()), nonce)?;
        Ok(())
    }

    pub fn values<const N: usize>(&mut self) -> Read<[F128; N]> {
        let values = self.stream.values()?;
        self.transcript.append_values(&values);
        Ok(values)
    }

    pub fn vector(&mut self, count: usize) -> Read<Vec<F128>> {
        let values = self.stream.vector(count)?;
        self.transcript.append_values(&values);
        Ok(values)
    }
}

#[cfg(test)]
mod tests;
