//! Test oracle for the retired family-local class encoding.

use super::Cursor;
use crate::{admission::descriptor::DomainError, error::ProofDecodeError, statement::LOG_T_MAX};

pub(super) mod tests;

const ENTRY_BYTES: usize = size_of::<u8>() + size_of::<u32>();
const MAX_TRACE_ROWS: u64 = 1 << LOG_T_MAX;

#[derive(Clone, Copy)]
pub(crate) struct ClassFamily {
    pub(crate) wire_ids: &'static [u8],
}

impl ClassFamily {
    pub(super) fn read(
        self,
        cursor: &mut Cursor<'_>,
        counts: &mut [u64],
        trace_rows: u64,
    ) -> Result<u64, ProofDecodeError> {
        self.check_inputs(counts, trace_rows)?;
        // The enclosing reader reports the cursor's absolute position on failure.
        // Advance only after checking each count or class ID.
        let (&count, entries) = cursor
            .bytes
            .split_first()
            .ok_or(ProofDecodeError::Truncated)?;
        if usize::from(count) > self.wire_ids.len() {
            return Err(ProofDecodeError::ProofShape);
        }
        cursor.bytes = entries;
        let mut previous = None;
        let mut total = 0;
        counts.fill(0);
        for _ in 0..count {
            let (&id, value) = cursor
                .bytes
                .split_first()
                .ok_or(ProofDecodeError::Truncated)?;
            let (encoded, next) = value
                .split_first_chunk()
                .ok_or(ProofDecodeError::Truncated)?;
            let position = self.position(id, &mut previous)?;
            cursor.bytes = value;
            let count = u64::from(u32::from_le_bytes(*encoded));
            total = admit_count(total, count, trace_rows)?;
            *counts
                .get_mut(position)
                .ok_or(ProofDecodeError::ProofShape)? = count;
            cursor.bytes = next;
        }
        Ok(total)
    }

    pub(super) fn write(
        self,
        out: &mut Vec<u8>,
        counts: &[u64],
        trace_rows: u64,
    ) -> Result<u64, ProofDecodeError> {
        self.check_inputs(counts, trace_rows)?;
        let entries = self.entries(counts);
        let (entry_count, total) = self.population(entries.clone(), trace_rows)?;
        out.push(entry_count);
        for (id, count) in entries {
            let count = u32::try_from(count).map_err(|_| ProofDecodeError::Dimensions)?;
            out.push(id);
            out.extend(count.to_le_bytes());
        }
        Ok(total)
    }

    pub(super) fn wire_len(
        self,
        counts: &[u64],
        trace_rows: u64,
    ) -> Result<usize, ProofDecodeError> {
        self.check_inputs(counts, trace_rows)?;
        let (entries, _) = self.population(self.entries(counts), trace_rows)?;
        block_len(usize::from(entries))
    }

    pub(super) fn max_wire_bytes(self) -> Result<usize, ProofDecodeError> {
        let entries = self.wire_ids.len().min(usize::from(u8::MAX));
        block_len(entries)
    }

    fn check_inputs(self, counts: &[u64], trace_rows: u64) -> Result<(), ProofDecodeError> {
        if counts.len() != self.wire_ids.len() || trace_rows > MAX_TRACE_ROWS {
            return Err(ProofDecodeError::Dimensions);
        }
        Ok(())
    }

    fn position(self, id: u8, previous: &mut Option<u8>) -> Result<usize, ProofDecodeError> {
        if previous.is_some_and(|previous| previous >= id) {
            return Err(ProofDecodeError::ProofShape);
        }
        let position = self
            .wire_ids
            .binary_search(&id)
            .map_err(|_| ProofDecodeError::ProofShape)?;
        *previous = Some(id);
        Ok(position)
    }

    fn entries(self, counts: &[u64]) -> impl Iterator<Item = (u8, u64)> + Clone + '_ {
        self.wire_ids
            .iter()
            .copied()
            .zip(counts.iter().copied())
            .filter(|&(_, count)| count != 0)
    }

    fn population(
        self,
        entries: impl Iterator<Item = (u8, u64)>,
        trace_rows: u64,
    ) -> Result<(u8, u64), ProofDecodeError> {
        let mut previous = None;
        let mut entry_count = 0_u8;
        let mut total = 0;
        for (id, count) in entries {
            let _position = self.position(id, &mut previous)?;
            total = admit_count(total, count, trace_rows)?;
            entry_count = entry_count.checked_add(1).ok_or(ProofDecodeError::Length)?;
        }
        Ok((entry_count, total))
    }
}

fn block_len(entries: usize) -> Result<usize, ProofDecodeError> {
    entry_bytes(entries)?
        .checked_add(size_of::<u8>())
        .ok_or(ProofDecodeError::Length)
}

fn entry_bytes(entries: usize) -> Result<usize, ProofDecodeError> {
    entries
        .checked_mul(ENTRY_BYTES)
        .ok_or(ProofDecodeError::Length)
}

fn admit_count(total: u64, count: u64, trace_rows: u64) -> Result<u64, ProofDecodeError> {
    if count == 0 {
        return Err(ProofDecodeError::ProofShape);
    }
    total
        .checked_add(count)
        .filter(|&total| total <= trace_rows)
        .ok_or_else(|| DomainError::Resource("live cycles").into())
}
