use super::{Rect, MAX_LOG_ROWS};
use crate::layout::{LOG_SHEET_COLUMNS, SHEET_COLUMNS};
use std::ops::ControlFlow;

#[derive(Clone, Copy)]
enum Entry {
    Position(u64),
    Branch(usize),
}

#[derive(Clone, Copy)]
struct Branch {
    bit: u64,
    left: Entry,
    right: Entry,
}

enum Slot {
    Occupied(Branch),
    Vacant(Option<usize>),
}

/// Each width has a bit for each nonempty height bucket. A bucket holds
/// positions in a compressed binary radix tree, with the least at its left edge.
pub(super) struct FreeRects {
    populated: [u64; LOG_SHEET_COLUMNS + 1],
    buckets: [[Option<Entry>; MAX_LOG_ROWS + 1]; LOG_SHEET_COLUMNS + 1],
    branches: Vec<Slot>,
    vacant: Option<usize>,
}

impl FreeRects {
    pub(super) fn new(spare: &[Rect]) -> Self {
        let mut free = Self {
            populated: [0; LOG_SHEET_COLUMNS + 1],
            buckets: [[None; MAX_LOG_ROWS + 1]; LOG_SHEET_COLUMNS + 1],
            branches: Vec::new(),
            vacant: None,
        };
        for &rect in spare {
            free.insert(rect);
        }
        free
    }

    #[expect(
        clippy::indexing_slicing,
        reason = "rectangles inside the checked table bound width and height"
    )]
    pub(super) fn insert(&mut self, rect: Rect) {
        let w = rect.log_columns as usize;
        let h = rect.log_rows as usize;
        let position = (rect.row << LOG_SHEET_COLUMNS) | rect.column as u64;
        let entry = if let Some(root) = self.buckets[w][h] {
            self.insert_position(root, position)
        } else {
            self.populated[w] |= 1u64 << h;
            Entry::Position(position)
        };
        self.buckets[w][h] = Some(entry);
    }

    #[expect(
        clippy::indexing_slicing,
        reason = "entries only contain live branch indices assigned by insert_branch"
    )]
    fn branch(&self, index: usize) -> Branch {
        let Slot::Occupied(branch) = self.branches[index] else {
            unreachable!("a bucket only references occupied branches");
        };
        branch
    }

    fn insert_position(&mut self, root: Entry, position: u64) -> Entry {
        let mut leaf = root;
        let other = loop {
            match leaf {
                Entry::Position(other) => break other,
                Entry::Branch(index) => {
                    let branch = self.branch(index);
                    leaf = if position & branch.bit == 0 {
                        branch.left
                    } else {
                        branch.right
                    };
                }
            }
        };
        let bit = 1u64 << (position ^ other).ilog2();
        self.insert_branch(root, position, bit)
    }

    #[expect(
        clippy::indexing_slicing,
        reason = "tree entries and the vacant list contain indices allocated in the arena"
    )]
    fn insert_branch(&mut self, root: Entry, position: u64, bit: u64) -> Entry {
        if let Entry::Branch(index) = root {
            let mut branch = self.branch(index);
            if branch.bit > bit {
                let child = if position & branch.bit == 0 {
                    &mut branch.left
                } else {
                    &mut branch.right
                };
                *child = self.insert_branch(*child, position, bit);
                self.branches[index] = Slot::Occupied(branch);
                return root;
            }
        }
        let leaf = Entry::Position(position);
        let (left, right) = if position & bit == 0 {
            (leaf, root)
        } else {
            (root, leaf)
        };
        let branch = Slot::Occupied(Branch { bit, left, right });
        let index = if let Some(index) = self.vacant {
            let Slot::Vacant(next) = std::mem::replace(&mut self.branches[index], branch) else {
                unreachable!("vacant branches are linked separately");
            };
            self.vacant = next;
            index
        } else {
            let index = self.branches.len();
            self.branches.push(branch);
            index
        };
        Entry::Branch(index)
    }

    #[expect(
        clippy::indexing_slicing,
        reason = "tree entries contain indices allocated in the arena"
    )]
    fn pop_position(&mut self, root: Entry) -> (u64, Option<Entry>) {
        match root {
            Entry::Position(position) => (position, None),
            Entry::Branch(index) => {
                let branch = self.branch(index);
                let (position, left) = self.pop_position(branch.left);
                if let Some(left) = left {
                    self.branches[index] = Slot::Occupied(Branch { left, ..branch });
                    (position, Some(root))
                } else {
                    self.branches[index] = Slot::Vacant(self.vacant);
                    self.vacant = Some(index);
                    (position, Some(branch.right))
                }
            }
        }
    }

    #[expect(
        clippy::indexing_slicing,
        reason = "the width index and populated height bits correspond to the bucket array"
    )]
    pub(super) fn take(&mut self, size: u32) -> Option<Rect> {
        for (w, &heights) in self.populated.iter().enumerate().rev() {
            let heights = heights & (u64::MAX << size.saturating_sub(w as u32));
            if heights == 0 {
                continue;
            }
            let h = heights.trailing_zeros();
            let bucket = self.buckets[w][h as usize]?;
            let (position, rest) = self.pop_position(bucket);
            self.buckets[w][h as usize] = rest;
            if rest.is_none() {
                self.populated[w] ^= 1u64 << h;
            }
            return Some(Rect {
                column: position as usize & (SHEET_COLUMNS - 1),
                row: position >> LOG_SHEET_COLUMNS,
                log_columns: w as u32,
                log_rows: h,
            });
        }
        None
    }

    #[expect(
        clippy::indexing_slicing,
        reason = "the bin supplies a valid width and the run supplies original segment indices"
    )]
    pub(super) fn carve<B>(
        &mut self,
        rect: Rect,
        size: u32,
        indices: &[usize],
        descending_remaining: Option<usize>,
        rects: &mut [Rect],
        visit: &mut impl FnMut(Rect, &[usize]) -> ControlFlow<B>,
    ) -> ControlFlow<B, usize> {
        let Rect {
            column,
            row,
            log_columns,
            log_rows,
        } = rect;
        let width = size.min(log_columns);
        let height = size - width;
        // Each row split keeps its width and lowers its size, so it wins
        // ahead of the other rectangles eligible when this run took its bin.
        let capacity = 1u64 << (log_rows - height);
        // A narrower tile takes one row. If every remaining request fits
        // in one row at this width, the allocator will never choose any
        // narrower side piece. Each populated height h guarantees 2^h rows.
        let skip_sides = width == log_columns
            || descending_remaining.is_some_and(|remaining| {
                capacity + self.populated[log_columns as usize] >= remaining as u64
            });
        let count = if skip_sides {
            capacity.min(indices.len() as u64) as usize
        } else {
            1
        };
        let mut tile = Rect {
            column,
            row,
            log_columns: width,
            log_rows: height,
        };
        let batch = &indices[..count];
        visit(tile, batch)?;
        for &j in batch {
            rects[j] = tile;
            tile.row += 1u64 << height;
        }
        if descending_remaining == Some(count) {
            return ControlFlow::Continue(count);
        }
        let mut next_row = tile.row;
        let end = row + (1u64 << log_rows);
        while next_row < end {
            // The original rectangle and its end are aligned to its height.
            let h = next_row.trailing_zeros();
            self.insert(Rect {
                row: next_row,
                log_rows: h,
                ..rect
            });
            next_row += 1u64 << h;
        }
        if !skip_sides {
            for w in width..log_columns {
                self.insert(Rect {
                    column: column + (1 << w),
                    row,
                    log_columns: w,
                    log_rows: height,
                });
            }
        }
        ControlFlow::Continue(count)
    }
}
