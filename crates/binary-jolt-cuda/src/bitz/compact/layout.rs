use binary_jolt_verifier::bitz::piop::{Block, IntegerLayout, RecordCounts, Rectangle};

use super::CompactError;

#[derive(Clone, Copy, Debug)]
pub(super) struct ClassSlice {
    pub(super) block: Block,
    pub(super) first: u64,
}

#[derive(Debug)]
pub(crate) struct CompactLayout {
    pub(super) classes: Vec<ClassSlice>,
    pub(crate) rectangles: Vec<Rectangle>,
}

impl CompactLayout {
    pub(crate) fn new(layout: &IntegerLayout) -> Result<Self, CompactError> {
        if let Some(width) = layout.shared_width() {
            if layout.is_bigint() {
                return Err(CompactError::Shape);
            }
            return Self::shared(layout, width);
        }
        // Collapsed folds keep one scalar and a separate dummy for each span.
        if layout.blocks().iter().any(|block| block.records == 0) {
            return Err(CompactError::Shape);
        }
        let compact = Self {
            classes: layout
                .blocks()
                .iter()
                .copied()
                .enumerate()
                .map(|(index, block)| ClassSlice {
                    block,
                    first: layout.rank_start(index),
                })
                .collect(),
            rectangles: layout.rectangles().to_vec(),
        };
        if layout.is_bigint() {
            compact.check_wide(layout)?;
        }
        Ok(compact)
    }

    fn check_wide(&self, layout: &IntegerLayout) -> Result<(), CompactError> {
        if layout.log_bits() >= 63
            || layout.log_slots() > layout.log_bits()
            || self
                .blocks()
                .map(|block| block.kind.equations().len())
                .max()
                != Some(layout.equation_slots())
        {
            return Err(CompactError::Shape);
        }
        let slots = 1u64 << layout.log_slots();
        let bits = 1u64 << layout.log_bits();
        let mut intervals = Vec::with_capacity(self.classes.len());
        for block in self.blocks() {
            if block.log_capacity > layout.log_slots() {
                return Err(CompactError::Shape);
            }
            let rows = 1u64 << block.log_capacity;
            let start = block.offset;
            let end = start.checked_add(rows).ok_or(CompactError::Shape)?;
            if block.records > rows
                || start % rows != 0
                || end > slots
                || block.kind.equations().len() > layout.equation_slots()
            {
                return Err(CompactError::Shape);
            }
            intervals.push((start, end));
        }
        intervals.sort_unstable();
        if intervals.windows(2).any(|window| window[0].1 > window[1].0) {
            return Err(CompactError::Shape);
        }
        let mut end = 0;
        for rect in &self.rectangles {
            let block = self.block(rect.block).ok_or(CompactError::Shape)?;
            if rect.log_width.checked_add(block.log_capacity) != Some(rect.log_size)
                || rect.log_size > layout.log_bits()
            {
                return Err(CompactError::Shape);
            }
            let length = 1u64 << rect.log_size;
            if rect.offset < end || rect.offset % length != 0 {
                return Err(CompactError::Shape);
            }
            end = rect.offset.checked_add(length).ok_or(CompactError::Shape)?;
            if end > bits {
                return Err(CompactError::Shape);
            }
        }
        Ok(())
    }

    fn shared(layout: &IntegerLayout, width: usize) -> Result<Self, CompactError> {
        let log_rows = u8::try_from(layout.log_slots()).map_err(|_| CompactError::Shape)?;
        let log_width = u8::try_from(width).map_err(|_| CompactError::Shape)?;
        let mut counts = RecordCounts::default();
        for (opcode, block) in layout.m_blocks() {
            counts[opcode as usize] = block.records;
        }
        let canonical = IntegerLayout::from_shared(&counts, log_rows, log_width)
            .map_err(|_| CompactError::Shape)?;
        if &canonical != layout {
            return Err(CompactError::Shape);
        }
        let mut classes = Vec::new();
        let mut rectangles = Vec::new();
        for (first, tile) in layout.shared_record_ranges() {
            rectangles.push(Rectangle {
                block: classes.len(),
                first_bit: 0,
                log_width: width,
                log_size: width + tile.log_capacity,
                offset: tile.offset << width,
            });
            classes.push(ClassSlice {
                first: first as u64,
                block: tile,
            });
        }
        Ok(Self {
            classes,
            rectangles,
        })
    }

    pub(crate) fn blocks(&self) -> impl ExactSizeIterator<Item = Block> + '_ {
        self.classes.iter().map(|class| class.block)
    }

    pub(crate) fn rank_start(&self, index: usize) -> Option<u64> {
        self.classes.get(index).map(|slice| slice.first)
    }

    pub(crate) fn block(&self, class: usize) -> Option<Block> {
        self.classes.get(class).map(|slice| slice.block)
    }
}
