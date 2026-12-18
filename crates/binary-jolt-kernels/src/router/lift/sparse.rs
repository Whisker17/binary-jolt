use std::ops::Range;
use std::sync::Arc;

use jolt_field::F128;

use super::{eq_prefix_4, TILE};
use crate::router::cycle::{CycleSupport, SupportCursor};

pub(super) struct SparseLift {
    pub(super) shape: usize,
    pub(super) support: Arc<[CycleSupport; 2]>,
    pub(super) weights: [F128; 2],
}

struct SparseCursorEntry<'a> {
    shape: usize,
    weight: F128,
    cursor: SupportCursor<'a>,
}

enum SparseCursorStorage<'a> {
    Inline([Option<SparseCursorEntry<'a>>; 2]),
    Many(Vec<SparseCursorEntry<'a>>),
}

/// Chunk-scoped sequential cursors over sparse lift overlays (`with_sparse_sources`),
/// eliminating per-tile binary searches and per-tile equality-table allocations.
pub(crate) struct SparseTileCursors<'a> {
    bound_len: usize,
    prefix: [F128; 4],
    entries: SparseCursorStorage<'a>,
}

impl<'a> SparseTileCursors<'a> {
    pub(super) fn new(
        sparse: &'a [SparseLift],
        cycles: Range<usize>,
        bound: &[F128],
    ) -> Option<Self> {
        if sparse.is_empty() {
            return None;
        }
        let prefix = eq_prefix_4(bound)?;
        if sparse.len() == 1 {
            let s = &sparse[0];
            let mut items: [Option<SparseCursorEntry<'a>>; 2] = [None, None];
            let mut any = false;
            for (slot, (support, weight)) in items.iter_mut().zip(s.support.iter().zip(s.weights)) {
                let cursor = support.cursor(cycles.clone());
                if cursor.peek().is_some() {
                    *slot = Some(SparseCursorEntry {
                        shape: s.shape,
                        weight,
                        cursor,
                    });
                    any = true;
                }
            }
            return any.then_some(Self {
                bound_len: bound.len(),
                prefix,
                entries: SparseCursorStorage::Inline(items),
            });
        }
        let mut entries = Vec::new();
        for s in sparse {
            for (support, weight) in s.support.iter().zip(s.weights) {
                let cursor = support.cursor(cycles.clone());
                if cursor.peek().is_some() {
                    entries.push(SparseCursorEntry {
                        shape: s.shape,
                        weight,
                        cursor,
                    });
                }
            }
        }
        (!entries.is_empty()).then_some(Self {
            bound_len: bound.len(),
            prefix,
            entries: SparseCursorStorage::Many(entries),
        })
    }

    #[inline]
    pub(super) fn apply_tile(
        &mut self,
        start: usize,
        len: usize,
        row_masks: &[u32; 5],
        outputs: &mut [[F128; TILE]],
    ) {
        let first = start << self.bound_len;
        let end = (start + len) << self.bound_len;
        let low_mask = (1_usize << self.bound_len) - 1;
        let prefix = &self.prefix;
        let bound_len = self.bound_len;
        let mut step = |entry: &mut SparseCursorEntry<'_>| {
            let mask = row_masks.get(entry.shape).copied().unwrap_or(u32::MAX);
            while let Some((cycle, value)) = entry.cursor.peek() {
                if cycle >= end {
                    break;
                }
                entry.cursor.advance();
                if cycle < first || mask == 0 {
                    continue;
                }
                let row = (cycle >> bound_len) - start;
                if row < 32 && (mask & (1_u32 << row)) == 0 {
                    continue;
                }
                outputs[entry.shape][row] += prefix[cycle & low_mask] * entry.weight * value;
            }
        };
        match &mut self.entries {
            SparseCursorStorage::Inline(items) => {
                for slot in items.iter_mut().flatten() {
                    step(slot);
                }
            }
            SparseCursorStorage::Many(items) => {
                for slot in items.iter_mut() {
                    step(slot);
                }
            }
        }
    }
}
