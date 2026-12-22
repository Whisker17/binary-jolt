use binary_jolt_arith::integer::{bigint::BigintRecord, MOpcode, Record, Width};
use binary_jolt_verifier::bitz::piop::{ClassKind, IntegerLayout, Rectangle, BIGINT_CLASSES};
use rayon::prelude::*;
use std::ops::Range;

use super::super::piop::witness::{logical_words, MAX_VIEWS, RECORD_WORDS};
use super::super::piop::BigintRows;
use super::source::{RecordSource, RECORD_TILE};
use super::{check_record_layout, WitnessError};

/// The canonical P1 logical table. All rectangle readers borrow this allocation.
#[derive(Clone, Debug)]
pub(crate) struct PackedLogical {
    layout: IntegerLayout,
    words: Vec<u64>,
    blocks: [Vec<LogicalBlock>; MOpcode::ALL.len()],
    bigint_dummies: Vec<Option<BigintRecord>>,
}

#[derive(Clone, Debug)]
pub(crate) struct ViewFragment {
    offset: usize,
    stride: usize,
    width: usize,
    shift: usize,
}

impl ViewFragment {
    pub(crate) fn cover(
        rectangles: &[Rectangle],
        first: usize,
        width: usize,
    ) -> impl Iterator<Item = Self> + '_ {
        rectangles.iter().filter_map(move |rectangle| {
            let rect_first = rectangle.first_bit as usize;
            let stride = 1usize << rectangle.log_width;
            let low = first.max(rect_first);
            let high = (first + width).min(rect_first + stride);
            (low < high).then_some(Self {
                offset: rectangle.offset as usize + low - rect_first,
                stride,
                width: high.saturating_sub(low),
                shift: low - first,
            })
        })
    }
}

#[derive(Clone, Debug)]
struct LogicalBlock {
    first: usize,
    offset: u64,
    views: Vec<Vec<ViewFragment>>,
    rectangles: Vec<Rectangle>,
    dummy: [u64; RECORD_WORDS],
    shared: Option<SharedRanks>,
}

#[derive(Clone, Debug)]
struct SharedRanks {
    live: usize,
    starts: Vec<usize>,
}

impl LogicalBlock {
    fn row(&self, rank: usize) -> Option<usize> {
        let Some(shared) = &self.shared else {
            return rank.checked_sub(self.first);
        };
        if rank >= shared.live {
            return None;
        }
        // The highest difference identifies the set bit of live that sizes this tile.
        let height = (shared.live ^ rank).ilog2();
        let tile = (shared.live >> (height + 1)).count_ones() as usize;
        let offset = rank & ((1 << height) - 1);
        shared.starts.get(tile).map(|&start| start + offset)
    }
}

impl PackedLogical {
    // A direct doubleword product has four unmodified word views. Preserve
    // supplied outputs even when they disagree with the operands.
    fn write_products(output: &mut [u64], records: &[Record]) {
        for (row, record) in output.as_chunks_mut::<4>().0.iter_mut().zip(records) {
            *row = [record.rs1, record.rs2, record.rd, record.advice];
        }
    }

    pub(crate) fn new(
        layout: &IntegerLayout,
        source: &dyn RecordSource,
    ) -> Result<Self, WitnessError> {
        Self::from_checked(check_record_layout(layout, &source.counts())?, source)
    }

    #[tracing::instrument(skip_all, name = "bitz.pack_bits", fields(variables = layout.log_bits()))]
    pub(super) fn from_checked(
        layout: IntegerLayout,
        source: &dyn RecordSource,
    ) -> Result<Self, WitnessError> {
        if let Some(width) = layout.shared_width() {
            return Self::new_shared(layout, source, width);
        }
        Self::new_packed(layout, source)
    }

    fn new_packed(layout: IntegerLayout, source: &dyn RecordSource) -> Result<Self, WitnessError> {
        let length = 1usize
            .checked_shl(layout.log_bits() as u32)
            .ok_or(WitnessError::Shape)?;
        let mut live_bits = 0usize;
        let mut tiled_bits = 0usize;
        for rectangle in layout.rectangles() {
            let block = layout
                .blocks()
                .get(rectangle.block)
                .ok_or(WitnessError::Shape)?;
            let capacity = 1usize
                .checked_shl(block.log_capacity as u32)
                .ok_or(WitnessError::Shape)?;
            let width = 1usize
                .checked_shl(rectangle.log_width as u32)
                .ok_or(WitnessError::Shape)?;
            let offset = usize::try_from(rectangle.offset).map_err(|_| WitnessError::Shape)?;
            let end = offset
                .checked_add(width.checked_mul(capacity).ok_or(WitnessError::Shape)?)
                .ok_or(WitnessError::Shape)?;
            if end > length {
                return Err(WitnessError::Shape);
            }
            let class_bits = match block.kind {
                ClassKind::M(opcode) => opcode.class().logical_bits() as usize,
                ClassKind::Bigint(class) => class.logical_bits() as usize,
            };
            let rect_bits = class_bits
                .saturating_sub(rectangle.first_bit as usize)
                .min(width);
            if rect_bits != 0 {
                let last_bit = offset + (capacity - 1) * width + rect_bits;
                live_bits = live_bits.max(last_bit);
            }
            if matches!(block.kind, ClassKind::M(_)) && capacity >= RECORD_TILE {
                tiled_bits = tiled_bits.max(end);
            }
        }
        // P1's tail past the last live class bit is public zero; retain the boundary word.
        let live_words = live_bits.div_ceil(64);
        let mut words = vec![0; live_bits.max(tiled_bits).div_ceil(64)];
        let mut blocks = std::array::from_fn(|_| Vec::new());
        for (index, block) in layout.blocks().iter().enumerate() {
            let ClassKind::M(opcode) = block.kind else {
                continue;
            };
            let capacity = 1usize
                .checked_shl(block.log_capacity as u32)
                .ok_or(WitnessError::Shape)?;
            let live = usize::try_from(block.records).map_err(|_| WitnessError::Shape)?;
            if live > capacity {
                return Err(WitnessError::Shape);
            }
            let rank =
                usize::try_from(layout.rank_start(index)).map_err(|_| WitnessError::Shape)?;
            let mut rectangles: Vec<_> = layout
                .rectangles()
                .iter()
                .filter(|r| r.block == index)
                .copied()
                .collect();
            let class = opcode.class();
            let dummy = logical_words(class, &opcode.dummy());
            let views = class
                .views()
                .iter()
                .map(|view| {
                    ViewFragment::cover(
                        &rectangles,
                        view.offset as usize,
                        view.kind.width(class.width()) as usize,
                    )
                    .collect()
                })
                .collect();
            if capacity >= RECORD_TILE {
                // Split only at whole words and bound the output descriptors by the pool size.
                let tiles = capacity / RECORD_TILE;
                let job_rows = tiles.div_ceil(4 * rayon::current_num_threads()) * RECORD_TILE;
                rectangles.sort_unstable_by_key(|rectangle| rectangle.offset);
                let mut rest = words.as_mut_slice();
                let mut consumed = 0;
                let mut jobs: Vec<Vec<_>> = (0..capacity.div_ceil(job_rows))
                    .map(|_| Vec::with_capacity(rectangles.len()))
                    .collect();
                for rectangle in &rectangles {
                    let width = 1usize << rectangle.log_width;
                    let offset = rectangle.offset as usize;
                    let bits = width * capacity;
                    if !offset.is_multiple_of(64) || !bits.is_multiple_of(64) {
                        return Err(WitnessError::Shape);
                    }
                    let first = offset / 64;
                    let (_, tail) =
                        rest.split_at_mut(first.checked_sub(consumed).ok_or(WitnessError::Shape)?);
                    let (output, tail) = tail.split_at_mut(bits / 64);
                    rest = tail;
                    consumed = first + bits / 64;
                    for (job, output) in jobs
                        .iter_mut()
                        .zip(output.chunks_mut(width * job_rows / 64))
                    {
                        job.push((rectangle, output));
                    }
                }
                jobs.into_par_iter()
                    .enumerate()
                    .try_for_each(|(job, mut outputs)| {
                        let first = job * job_rows;
                        let mut records = [Record::default(); RECORD_TILE];
                        let mut logical = [dummy; RECORD_TILE];
                        for start in (first..capacity.min(first + job_rows)).step_by(RECORD_TILE) {
                            let count = live.saturating_sub(start).min(RECORD_TILE);
                            if count != 0 {
                                source.fill_records(opcode, rank + start, &mut records[..count])?;
                            }
                            if let [(rectangle, output)] = outputs.as_mut_slice() {
                                if opcode.direct()
                                    && opcode.width() == Width::DOUBLEWORD
                                    && rectangle.first_bit == 0
                                    && rectangle.log_width == 8
                                {
                                    // The direct product's padding record is all zero.
                                    Self::write_products(
                                        &mut output[4 * (start - first)..],
                                        &records[..count],
                                    );
                                    continue;
                                }
                            }
                            for (row, record) in logical.iter_mut().zip(&records[..count]) {
                                *row = logical_words(class, record);
                            }
                            if count < RECORD_TILE && start != first && start < live + RECORD_TILE {
                                logical[count..].fill(dummy);
                            }
                            for (rectangle, output) in &mut outputs {
                                let width = 1usize << rectangle.log_width;
                                for (slot, row) in logical.iter().enumerate() {
                                    Self::write_row(
                                        output,
                                        row,
                                        rectangle.first_bit as usize,
                                        (start - first + slot) * width,
                                        width,
                                    );
                                }
                            }
                        }
                        Ok::<_, WitnessError>(())
                    })?;
            } else {
                let mut records = [Record::default(); RECORD_TILE];
                if live != 0 {
                    source.fill_records(opcode, rank, &mut records[..live])?;
                }
                for (slot, record) in records.iter().take(capacity).enumerate() {
                    let logical = if slot < live {
                        logical_words(class, record)
                    } else {
                        dummy
                    };
                    for rectangle in &rectangles {
                        let width = 1usize << rectangle.log_width;
                        let first_bit = rectangle.first_bit as usize;
                        let copy_bits = (class.logical_bits() as usize)
                            .saturating_sub(first_bit)
                            .min(width);
                        Self::write_row(
                            &mut words,
                            &logical,
                            first_bit,
                            rectangle.offset as usize + slot * width,
                            copy_bits,
                        );
                    }
                }
            }
            blocks[opcode as usize].push(LogicalBlock {
                first: rank,
                offset: block.offset,
                views,
                rectangles,
                dummy,
                shared: None,
            });
        }
        words.truncate(live_words);
        Ok(Self {
            layout,
            words,
            blocks,
            bigint_dummies: Vec::new(),
        })
    }

    fn new_shared(
        layout: IntegerLayout,
        source: &dyn RecordSource,
        log_width: usize,
    ) -> Result<Self, WitnessError> {
        let width = 1usize << log_width;
        let stride_words = width / u64::BITS as usize;
        if stride_words == 0 || stride_words > RECORD_WORDS {
            return Err(WitnessError::Shape);
        }
        let len = 1usize
            .checked_shl(layout.log_bits() as u32)
            .ok_or(WitnessError::Shape)?
            / u64::BITS as usize;
        let mut live_words = 0usize;
        for (_, block) in layout.shared_record_ranges() {
            let start = usize::try_from(block.offset).map_err(|_| WitnessError::Shape)?;
            let count = usize::try_from(block.records).map_err(|_| WitnessError::Shape)?;
            let end = start
                .checked_add(count)
                .and_then(|rows| rows.checked_mul(stride_words))
                .ok_or(WitnessError::Shape)?;
            if end > len {
                return Err(WitnessError::Shape);
            }
            live_words = live_words.max(end);
        }
        let mut words = vec![0; live_words];
        let mut blocks = std::array::from_fn(|_| Vec::new());
        for (opcode, block) in layout.m_blocks() {
            let class = opcode.class();
            let views = class
                .views()
                .iter()
                .map(|view| {
                    vec![ViewFragment {
                        offset: view.offset as usize,
                        stride: width,
                        width: view.kind.width(class.width()) as usize,
                        shift: 0,
                    }]
                })
                .collect();
            blocks[opcode as usize].push(LogicalBlock {
                first: 0,
                offset: block.offset,
                views,
                rectangles: Vec::new(),
                dummy: logical_words(class, &opcode.dummy()),
                shared: Some(SharedRanks {
                    live: block.records as usize,
                    starts: Vec::with_capacity(block.records.count_ones() as usize),
                }),
            });
        }
        for (class_local_start, block) in layout.shared_record_ranges() {
            let opcode = block.opcode().ok_or(WitnessError::Shape)?;
            let start = block.offset as usize;
            let end = start + block.records as usize;
            let shared = blocks[opcode as usize]
                .first_mut()
                .and_then(|block| block.shared.as_mut())
                .ok_or(WitnessError::Shape)?;
            shared.starts.push(start);
            let class = opcode.class();
            words[start * stride_words..end * stride_words]
                .par_chunks_mut(stride_words * RECORD_TILE)
                .enumerate()
                .try_for_each(|(tile, output)| {
                    let mut records = [Record::default(); RECORD_TILE];
                    let count = output.len() / stride_words;
                    source.fill_records(
                        opcode,
                        class_local_start + tile * RECORD_TILE,
                        &mut records[..count],
                    )?;
                    if stride_words == 4 && opcode.direct() && opcode.width() == Width::DOUBLEWORD {
                        Self::write_products(output, &records[..count]);
                    } else {
                        for (row, record) in output.chunks_exact_mut(stride_words).zip(&records) {
                            let words = logical_words(class, record);
                            row.copy_from_slice(&words[..stride_words]);
                        }
                    }
                    Ok::<_, WitnessError>(())
                })?;
        }
        Ok(Self {
            layout,
            words,
            blocks,
            bigint_dummies: Vec::new(),
        })
    }

    pub(crate) fn new_bigint(
        layout: &IntegerLayout,
        source: &dyn RecordSource,
        rows: &[BigintRows; BIGINT_CLASSES],
    ) -> Result<Self, WitnessError> {
        if !layout.matches_m_counts(&source.counts()) {
            return Err(WitnessError::Shape);
        }
        let mut packed = Self::new_packed(layout.clone(), source)?;
        packed.bigint_dummies = vec![None; BIGINT_CLASSES];
        // Slot order visits a class's rank spans from low to high, even
        // when another class has slots between them.
        let mut consumed = [0usize; BIGINT_CLASSES];
        for (index, block) in layout.blocks().iter().enumerate() {
            let ClassKind::Bigint(class) = block.kind else {
                continue;
            };
            let ordinal = class.ordinal();
            let live = rows.get(ordinal).ok_or(WitnessError::Shape)?;
            let first = consumed[ordinal];
            let height = 1usize
                .checked_shl(block.log_capacity as u32)
                .ok_or(WitnessError::Shape)?;
            let count = (live.len() - first).min(height);
            if live.flavour() != class.flavour() || count as u64 != block.records {
                return Err(WitnessError::Shape);
            }
            consumed[ordinal] += count;
            let dummy = packed.bigint_dummies[ordinal]
                .get_or_insert_with(|| class.dummy())
                .logical_words();
            for rectangle in layout
                .rectangles()
                .iter()
                .filter(|rect| rect.block == index)
            {
                let width = 1usize << rectangle.log_width;
                let offset = rectangle.offset as usize;
                let first_bit = rectangle.first_bit as usize;
                let copy_bits = (class.logical_bits() as usize)
                    .saturating_sub(first_bit)
                    .min(width);
                let records = live
                    .iter()
                    .skip(first)
                    .take(count)
                    .chain(std::iter::repeat_n(dummy, height - count));
                for (slot, record) in records.enumerate() {
                    Self::write_row(
                        &mut packed.words,
                        record,
                        first_bit,
                        offset + slot * width,
                        copy_bits,
                    );
                }
            }
        }
        if consumed != rows.each_ref().map(BigintRows::len) {
            return Err(WitnessError::Shape);
        }
        Ok(packed)
    }

    fn write_row(
        words: &mut [u64],
        logical: &[u64],
        mut source: usize,
        mut target: usize,
        mut width: usize,
    ) {
        width = width.min((64 * logical.len()).saturating_sub(source));
        while width != 0 {
            let take = width.min(64 - source % 64).min(64 - target % 64);
            let mask = u64::MAX >> (64 - take);
            let value = logical.get(source / 64).copied().unwrap_or(0);
            words[target / 64] |= ((value >> (source % 64)) & mask) << (target % 64);
            source += take;
            target += take;
            width -= take;
        }
    }

    pub fn layout(&self) -> &IntegerLayout {
        &self.layout
    }
    pub fn words(&self) -> &[u64] {
        &self.words
    }
    pub(crate) fn into_words(self) -> Vec<u64> {
        self.words
    }

    /// Reads up to 64 bits; bits past the trimmed zero tail read as zero.
    fn read(&self, first: usize, width: usize) -> u64 {
        let low = self.words.get(first / 64).copied().unwrap_or(0) >> (first % 64);
        let high = if !first.is_multiple_of(64) && width > 64 - first % 64 {
            self.words.get(first / 64 + 1).copied().unwrap_or(0) << (64 - first % 64)
        } else {
            0
        };
        (low | high) & (u64::MAX >> (64 - width))
    }

    pub(crate) fn span_index(&self, opcode: MOpcode, offset: u64) -> Option<usize> {
        self.blocks[opcode as usize]
            .iter()
            .position(|span| span.offset == offset)
    }

    fn span_at(&self, opcode: MOpcode, rank: usize) -> Option<usize> {
        self.blocks[opcode as usize]
            .partition_point(|span| span.first <= rank)
            .checked_sub(1)
    }

    /// A tile inside one span can stream a whole word view without looking
    /// up the span or unpacking fragments for every rank.
    pub(super) fn word_view(
        &self,
        opcode: MOpcode,
        ranks: Range<usize>,
        view: usize,
    ) -> Option<impl Iterator<Item = u64> + '_> {
        let span = self.span_at(opcode, ranks.start)?;
        let last = ranks.end.checked_sub(1)?;
        if self.span_at(opcode, last)? != span {
            return None;
        }
        let block = &self.blocks[opcode as usize][span];
        let [part] = block.views.get(view)?.as_slice() else {
            return None;
        };
        if part.width != 64
            || !part.offset.is_multiple_of(64)
            || !part.stride.is_multiple_of(64)
            || block.shared.is_some()
        {
            return None;
        }
        let index = |row| (part.offset + row * part.stride) / 64;
        let words = self
            .words
            .get(index(block.row(ranks.start)?)..=index(block.row(last)?))?;
        Some(words.iter().step_by(part.stride / 64).copied())
    }

    pub(crate) fn view(&self, opcode: MOpcode, slot: usize, view: usize) -> u64 {
        self.span_at(opcode, slot)
            .and_then(|span| {
                let block = &self.blocks[opcode as usize][span];
                Some((block.row(slot)?, block.views.get(view)?))
            })
            .map_or(0, |(row, fragments)| self.read_view(row, fragments))
    }

    pub(crate) fn read_view(&self, row: usize, fragments: &[ViewFragment]) -> u64 {
        fragments.iter().fold(0, |value, fragment| {
            value
                | (self.read(fragment.offset + row * fragment.stride, fragment.width)
                    << fragment.shift)
        })
    }

    #[cfg(test)]
    pub(crate) fn views(&self, opcode: MOpcode, slot: usize) -> [u64; MAX_VIEWS] {
        self.span_at(opcode, slot)
            .and_then(|span| Some((span, self.blocks[opcode as usize][span].row(slot)?)))
            .map_or([0; MAX_VIEWS], |(span, row)| {
                self.views_at(opcode, span, row)
            })
    }

    pub(crate) fn views_at(&self, opcode: MOpcode, span: usize, row: usize) -> [u64; MAX_VIEWS] {
        let mut out = [0; MAX_VIEWS];
        let block = &self.blocks[opcode as usize][span];
        for (value, fragments) in out.iter_mut().zip(&block.views) {
            *value = self.read_view(row, fragments);
        }
        out
    }

    pub(crate) fn copy_compact(
        &self,
        opcode: MOpcode,
        live: usize,
        start: usize,
        output: &mut [u8],
    ) -> Result<(), WitnessError> {
        const TILE_BYTES: usize = 1 << 16;
        let bits = opcode.class().logical_bits() as usize;
        let stride = bits.div_ceil(8);
        let extent = live.checked_mul(stride).ok_or(WitnessError::Shape)?;
        if start > extent || output.len() > extent - start {
            return Err(WitnessError::Shape);
        }
        if output.is_empty() {
            return Ok(());
        }
        let spans = &self.blocks[opcode as usize];
        let shared_stride = self.layout.shared_width().map(|width| (1 << width) / 64);
        output
            .par_chunks_mut(TILE_BYTES)
            .enumerate()
            .try_for_each(|(tile, mut output)| {
                let at = start + tile * TILE_BYTES;
                let mut rank = at / stride;
                let mut skip = at % stride;
                let mut span = self.span_at(opcode, rank).ok_or(WitnessError::Shape)?;
                while !output.is_empty() {
                    if spans.get(span + 1).is_some_and(|next| next.first == rank) {
                        span += 1;
                    }
                    let block = &spans[span];
                    let row = block.row(rank).ok_or(WitnessError::Shape)?;
                    let mut words = [0; RECORD_WORDS];
                    let logical = if let Some(stride) = shared_stride {
                        &self.words[row * stride..(row + 1) * stride]
                    } else {
                        for rectangle in &block.rectangles {
                            let column = rectangle.first_bit as usize;
                            let width = (1usize << rectangle.log_width).min(bits - column);
                            Self::write_row(
                                &mut words,
                                &self.words,
                                rectangle.offset as usize + (row << rectangle.log_width),
                                column,
                                width,
                            );
                        }
                        &words
                    };
                    let len = (stride - skip).min(output.len());
                    let (head, tail) = output.split_at_mut(len);
                    let mut offset = skip;
                    let mut head = head;
                    while !head.is_empty() {
                        let bytes = logical[offset / 8].to_le_bytes();
                        let first = offset % 8;
                        let len = (8 - first).min(head.len());
                        let (word, rest) = head.split_at_mut(len);
                        word.copy_from_slice(&bytes[first..first + len]);
                        offset += len;
                        head = rest;
                    }
                    output = tail;
                    rank += 1;
                    skip = 0;
                }
                Ok(())
            })
    }

    pub(crate) fn rectangle<'a>(&'a self, rectangle: &Rectangle) -> PackedRows<'a> {
        let block = &self.layout.blocks()[rectangle.block];
        PackedRows {
            logical: self,
            rectangle: *rectangle,
            live: block.records as usize,
            capacity: 1usize << block.log_capacity,
        }
    }

    pub(crate) fn shared_rows(&self, rectangle: Rectangle) -> PackedRows<'_> {
        let count = 1usize << (rectangle.log_size - rectangle.log_width);
        PackedRows {
            logical: self,
            rectangle,
            live: count,
            capacity: count,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct PackedRows<'a> {
    logical: &'a PackedLogical,
    rectangle: Rectangle,
    pub live: usize,
    pub capacity: usize,
}

impl PackedRows<'_> {
    pub fn row_bytes(&self) -> usize {
        (1usize << self.rectangle.log_width).div_ceil(8)
    }
    pub fn byte(&self, row: usize, byte: usize) -> u8 {
        let width = 1usize << self.rectangle.log_width;
        self.logical.read(
            self.rectangle.offset as usize + row * width + 8 * byte,
            width.min(8),
        ) as u8
    }
    /// Returns the contiguous `u64` words of `row` when rows are at least
    /// 64 bits wide, 64-bit aligned, and fully inside the trimmed backing.
    #[inline]
    pub fn row_words(&self, row: usize) -> Option<&[u64]> {
        let width = 1usize << self.rectangle.log_width;
        let offset = self.rectangle.offset as usize;
        if width >= 64 && offset.is_multiple_of(64) {
            let stride = width / 64;
            let start = offset / 64 + row * stride;
            self.logical.words.get(start..start + stride)
        } else {
            None
        }
    }

    /// All stored words at one position across aligned rows. A trimmed
    /// column ends early because all omitted words are zero.
    pub fn word_column(&self, row: usize, word: usize) -> Option<impl Iterator<Item = u64> + '_> {
        let width = 1usize << self.rectangle.log_width;
        let offset = self.rectangle.offset as usize;
        if width < 64 || !offset.is_multiple_of(64) {
            return None;
        }
        let stride = width / 64;
        let first = offset / 64 + row * stride + word;
        Some(
            self.logical
                .words
                .iter()
                .skip(first)
                .step_by(stride)
                .take(self.live - row)
                .copied(),
        )
    }

    pub fn dummy_byte(&self, byte: usize) -> u8 {
        if self.live == self.capacity && self.logical.layout.shared_width().is_some() {
            return 0;
        }
        let logical = self.logical;
        let words = match logical.layout.blocks()[self.rectangle.block].kind {
            ClassKind::Bigint(class) => logical.bigint_dummies[class.ordinal()]
                .as_ref()
                .map(BigintRecord::logical_words),
            ClassKind::M(opcode) => logical.blocks[opcode as usize]
                .first()
                .map(|block| block.dummy.as_slice()),
        };
        let Some(words) = words else { return 0 };
        let bit = self.rectangle.first_bit as usize + 8 * byte;
        let width = (1usize << self.rectangle.log_width).min(8);
        ((words.get(bit / 64).copied().unwrap_or(0) >> (bit % 64)) & (u64::MAX >> (64 - width)))
            as u8
    }
    pub fn indices(&self) -> impl IndexedParallelIterator<Item = usize> {
        (0..self.live).into_par_iter()
    }
}

#[cfg(test)]
#[path = "packed_tests.rs"]
mod tests;
