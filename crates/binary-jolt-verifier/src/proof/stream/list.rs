//! The length directory bounds every item before callers descend into the first one.

use super::{wire, ProofDecodeError, Read, Stream};

pub struct List<'a> {
    directory: Stream<'a>,
    items: &'a [u8],
    at: usize,
    count: usize,
}

impl<'a> List<'a> {
    pub fn read(bytes: &'a [u8], at: usize, max_count: usize, max_len: usize) -> Read<Self> {
        let mut header = Stream::new(bytes, at);
        let invalid = || wire(at, ProofDecodeError::Length);
        let count = usize::try_from(header.word()?).map_err(|_| invalid())?;
        if count > max_count {
            return Err(invalid());
        }
        let directory_at = header.position();
        let directory = header.take(count.checked_mul(8).ok_or_else(invalid)?)?;
        let body_at = header.position();
        let items = bytes.get(body_at - at..).ok_or_else(invalid)?;
        let mut lengths = Stream::new(directory, directory_at);
        let mut total = 0usize;
        for _ in 0..count {
            let start = lengths.position();
            let bad = || wire(start, ProofDecodeError::Length);
            let length = usize::try_from(lengths.word()?).map_err(|_| bad())?;
            if length > max_len {
                return Err(bad());
            }
            total = total
                .checked_add(length.checked_next_multiple_of(8).ok_or_else(bad)?)
                .ok_or_else(bad)?;
        }
        let end = body_at.checked_add(total).ok_or_else(invalid)?;
        if total > items.len() {
            return Err(wire(at, ProofDecodeError::Truncated));
        }
        if total < items.len() {
            return Err(wire(end, ProofDecodeError::TrailingBytes));
        }
        Ok(Self {
            directory: Stream::new(directory, directory_at),
            items,
            at: body_at,
            count,
        })
    }

    pub fn remaining(&self) -> usize {
        self.count
    }

    pub fn item(&mut self) -> Read<(usize, &'a [u8])> {
        let start = self.at;
        let invalid = || wire(start, ProofDecodeError::Length);
        let next = self.count.checked_sub(1).ok_or_else(invalid)?;
        let length = usize::try_from(self.directory.word()?).map_err(|_| invalid())?;
        let (item, rest) = self.items.split_at_checked(length).ok_or_else(invalid)?;
        let (pad, rest) = rest
            .split_at_checked(length.wrapping_neg() & 7)
            .ok_or_else(invalid)?;
        if pad.iter().any(|&b| b != 0) {
            return Err(wire(start + length, ProofDecodeError::ProofShape));
        }
        self.items = rest;
        self.at += length + pad.len();
        self.count = next;
        Ok((start, item))
    }

    pub fn finish(self) -> Read<()> {
        if self.count != 0 || !self.items.is_empty() {
            return Err(wire(self.at, ProofDecodeError::TrailingBytes));
        }
        self.directory.finish()
    }
}

#[cfg(not(target_os = "zkvm"))]
pub fn encode(items: &[&[u8]], max_count: usize, max_bytes: usize) -> Read<Vec<u8>> {
    let invalid = || wire(0, ProofDecodeError::Length);
    if items.len() > max_count {
        return Err(invalid());
    }
    let start = items
        .len()
        .checked_add(1)
        .and_then(|n| n.checked_mul(8))
        .ok_or_else(invalid)?;
    let length = items
        .iter()
        .try_fold(start, |total, item| {
            total.checked_add(item.len().checked_next_multiple_of(8)?)
        })
        .filter(|&n| n <= max_bytes)
        .ok_or_else(invalid)?;
    let mut out = Vec::new();
    out.try_reserve_exact(length).map_err(|_| invalid())?;
    out.extend_from_slice(&(items.len() as u64).to_le_bytes());
    out.resize(start, 0);
    for (i, item) in items.iter().enumerate() {
        let slot = out.get_mut(8 + 8 * i..16 + 8 * i).ok_or_else(invalid)?;
        slot.copy_from_slice(&(item.len() as u64).to_le_bytes());
        out.extend_from_slice(item);
        out.resize(out.len().next_multiple_of(8), 0);
    }
    Ok(out)
}
