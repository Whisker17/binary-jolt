use super::{AttachmentSums, AttachmentTile, SparsePairs, TermUse};
use jolt_field::F128;
#[cfg(test)]
use std::cell::Cell;

pub(super) struct DeferredTermCursor<'a> {
    pub(super) extra: usize,
    pub(super) term: TermUse,
    pub(super) cursor: SparsePairs<'a>,
    pub(super) peeked: (usize, [F128; 2]),
}

#[derive(Clone, Copy)]
struct ScheduledCursor {
    pair: usize,
    cursor: usize,
    extra_mask: u64,
}

/// Streams deferred attachment terms in strictly ascending pair order across
/// L1-sized tiles without materializing chunk-sized `preview.banks`.
/// Active cursors live in a min-heap keyed by their next pair index so empty
/// tiles skip in `O(1)` and occupied tiles touch only cursors active in that tile.
pub(crate) struct DeferredTileStreamer<'a> {
    cursors: Vec<DeferredTermCursor<'a>>,
    heap: Vec<ScheduledCursor>,
    all_extras_mask: u64,
    #[cfg(test)]
    work: Cell<(usize, usize)>,
}

impl<'a> DeferredTileStreamer<'a> {
    pub(super) fn new(cursors: Vec<DeferredTermCursor<'a>>) -> Option<Self> {
        if cursors.is_empty() {
            return None;
        }
        let mut all_extras_mask = 0_u64;
        let heap = (cursors.iter().enumerate())
            .map(|(cursor, entry)| {
                let extra_mask = 1_u64 << entry.extra.min(63);
                all_extras_mask |= extra_mask;
                ScheduledCursor {
                    pair: entry.peeked.0,
                    cursor,
                    extra_mask,
                }
            })
            .collect();
        let mut streamer = Self {
            cursors,
            heap,
            all_extras_mask,
            #[cfg(test)]
            work: Cell::new((0, 0)),
        };
        for index in (0..streamer.heap.len() / 2).rev() {
            streamer.sift_down(index);
        }
        Some(streamer)
    }

    /// Bitmask of deferred extra indices (clamped to bit 63) that have at least
    /// one weighted pair below `tile_pair_end`.
    #[inline]
    pub(crate) fn active_extras(&self, tile_pair_end: usize) -> u64 {
        if self.heap.first().is_none_or(|r| r.pair >= tile_pair_end) {
            return 0;
        }
        let mut mask = 0_u64;
        let _ = self.visit_active(0, tile_pair_end, &mut |node| {
            mask |= node.extra_mask;
            mask == self.all_extras_mask
        });
        mask
    }

    /// A wide bank needs exact indices even when several cursors share one extra.
    pub(crate) fn active_indices(&self, tile_pair_end: usize, indices: &mut Vec<usize>) {
        indices.clear();
        if !self.heap.is_empty() {
            let _ = self.visit_active(0, tile_pair_end, &mut |node| {
                indices.push(self.cursors[node.cursor].extra);
                false
            });
            indices.sort_unstable();
            indices.dedup();
        }
    }

    fn visit_active(
        &self,
        index: usize,
        tile_pair_end: usize,
        visit: &mut impl FnMut(ScheduledCursor) -> bool,
    ) -> bool {
        #[cfg(test)]
        {
            let (active, acc) = self.work.get();
            self.work.set((active + 1, acc));
        }
        let node = self.heap[index];
        if node.pair >= tile_pair_end {
            return false;
        }
        if visit(node) {
            return true;
        }
        let left = 2 * index + 1;
        (left < self.heap.len() && self.visit_active(left, tile_pair_end, visit))
            || (left + 1 < self.heap.len() && self.visit_active(left + 1, tile_pair_end, visit))
    }

    /// Smallest pair index among all unconsumed deferred attachment cursors.
    #[inline]
    pub(crate) fn min_next_pair(&self) -> Option<usize> {
        self.heap.first().map(|node| node.pair)
    }

    /// Consumes all deferred attachment pairs in `tile_pair_start..tile_pair_end`
    /// using the bound per-extra tile buffers (`extras[extra][2 * local_p .. +2]`).
    #[inline]
    pub(crate) fn accumulate_tile<const TILE: usize>(
        &mut self,
        tile_pair_start: usize,
        tile_pair_end: usize,
        extras: &[[F128; TILE]],
        AttachmentSums(sums): &mut AttachmentSums,
    ) {
        while let Some(top) = self
            .heap
            .first()
            .copied()
            .filter(|t| t.pair < tile_pair_end)
        {
            #[cfg(test)]
            {
                let (active, acc) = self.work.get();
                self.work.set((active, acc + 1));
            }
            let entry = &mut self.cursors[top.cursor];
            let values = &extras[entry.extra];
            let next_pair = loop {
                let (pair, weight) = entry.peeked;
                let row = 2 * (pair - tile_pair_start);
                AttachmentTile::add(
                    &mut sums[entry.term.group],
                    [values[row], values[row + 1]],
                    weight,
                    entry.term.coefficient,
                );
                match entry.cursor.next() {
                    Some(next) if next.0 < tile_pair_end => entry.peeked = next,
                    Some(next) => {
                        entry.peeked = next;
                        break Some(next.0);
                    }
                    None => break None,
                }
            };
            if let Some(pair) = next_pair {
                self.heap[0].pair = pair;
                self.sift_down(0);
            } else if let Some(last) = self.heap.pop().filter(|_| !self.heap.is_empty()) {
                self.heap[0] = last;
                self.sift_down(0);
            }
        }
    }

    fn sift_down(&mut self, mut index: usize) {
        let len = self.heap.len();
        let node = self.heap[index];
        loop {
            let left = 2 * index + 1;
            if left >= len {
                break;
            }
            let right = left + 1;
            let smallest = if right < len && self.heap[right].pair < self.heap[left].pair {
                right
            } else {
                left
            };
            if node.pair <= self.heap[smallest].pair {
                break;
            }
            self.heap[index] = self.heap[smallest];
            index = smallest;
        }
        self.heap[index] = node;
    }

    #[cfg(test)]
    pub(super) fn work_counts(&self) -> (usize, usize) {
        self.work.get()
    }
}
