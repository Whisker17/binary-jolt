//! Independent reader of the sparse record-count block of a proof header.
use binary_jolt_arith::family::capacity::{RecordEntries, RecordType};
use std::ops::Range;

/// Independent wire offsets by global ID. Only the two Keccak partitions omit counts.
pub(crate) struct RecordBlock {
    offsets: [Option<usize>; RecordType::COUNT],
    pub(crate) end: usize,
}

impl RecordBlock {
    pub(crate) fn read(wire: &[u8], start: usize, records: &RecordEntries) -> Self {
        assert_eq!(usize::from(wire[start]), records.iter().len());
        let mut offsets = [None; RecordType::COUNT];
        let mut end = start + 1;
        let mut previous = None;
        for record in records {
            let id = wire[end];
            assert_eq!(id, record.ty().id());
            assert!(previous.is_none_or(|prev| id > prev));
            previous = Some(id);
            offsets[usize::from(id)] = Some(end);
            let capacity = u32::from_le_bytes(wire[end + 1..end + 5].try_into().unwrap());
            assert!(capacity > 0);
            assert_eq!(capacity, record.capacity());
            end += 5;
            if !matches!(id, 1 | 2) {
                let count = u32::from_le_bytes(wire[end..end + 4].try_into().unwrap());
                assert!(count <= capacity);
                assert_eq!(record.count(), Some(count));
                end += 4;
            } else {
                assert_eq!(record.count(), None);
            }
        }
        Self { offsets, end }
    }

    pub(crate) fn capacity(&self, id: u8) -> Option<Range<usize>> {
        let offset = self.offsets[usize::from(id)]?;
        Some(offset + 1..offset + 5)
    }

    pub(crate) fn count(&self, id: u8) -> Option<Range<usize>> {
        assert!(!matches!(id, 1 | 2));
        let start = self.capacity(id)?.end;
        Some(start..start + 4)
    }
}
