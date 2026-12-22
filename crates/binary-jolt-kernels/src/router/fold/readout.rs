use super::super::shape::{SelectorFactor, SlotVariable, BIT_VARIABLES};
use super::arena::{ArenaLayout, CycleArena};
use super::{
    BitEntry, BucketPlacement, ByteBuckets, DigitHistogram, FoldLayout, NibbleBuckets, RouterShape,
    ShapeLayout, WordSource, F128, ZERO,
};
use crate::source::CycleSource;

#[derive(Debug, Clone)]
pub(super) enum SourceStorage {
    Cycle(usize),
    Row(usize),
    Bits(Vec<ReadBit>),
    Zero,
}

#[derive(Debug, Clone, Copy)]
pub(super) enum ReadBit {
    One,
    Value {
        offset: usize,
        value: usize,
    },
    Bit {
        offset: usize,
        bound: usize,
        bit: usize,
    },
    Zero,
}

#[derive(Debug, Clone)]
pub(super) struct ReadoutShape {
    sources: Vec<WordSource>,
    factors: Vec<SelectorFactor>,
    slots: Vec<(usize, SlotVariable)>,
    columns: Vec<(usize, usize, bool)>,
    pub(super) source_storage: Vec<SourceStorage>,
    pub(super) destinations: Vec<usize>,
}

impl ReadoutShape {
    #[expect(
        clippy::expect_used,
        reason = "checked source words and entries have canonical storage"
    )]
    pub(super) fn new<S: CycleSource>(
        shape: &RouterShape,
        layout: &ShapeLayout,
        source: &S,
    ) -> Self {
        let source_storage = shape
            .sources()
            .iter()
            .enumerate()
            .map(|(slot, word)| match word {
                WordSource::Trace(_) | WordSource::Bytecode(_) => {
                    if let Some(index) = layout.words.iter().position(|(s, _)| *s == slot) {
                        SourceStorage::Cycle(index)
                    } else {
                        SourceStorage::Row(
                            layout
                                .row_words
                                .iter()
                                .position(|(s, _)| *s == slot)
                                .expect("checked word storage"),
                        )
                    }
                }
                WordSource::Zero => SourceStorage::Zero,
                WordSource::Bits(entries) => SourceStorage::Bits(
                    entries
                        .iter()
                        .map(|entry| match *entry {
                            BitEntry::One => ReadBit::One,
                            BitEntry::Zero => ReadBit::Zero,
                            BitEntry::Indicator { column, value } => {
                                if let Some((base, _)) = layout.digit_offset(column) {
                                    ReadBit::Value {
                                        offset: base,
                                        value,
                                    }
                                } else {
                                    let (base, bit) =
                                        layout.flag_offset(column).expect("checked flag storage");
                                    ReadBit::Bit {
                                        offset: base,
                                        bound: NibbleBuckets::ENTRIES_PER_POSITION,
                                        bit,
                                    }
                                }
                            }
                            BitEntry::DigitBit { column, bit } => {
                                let (base, bound) =
                                    layout.digit_offset(column).expect("checked digit storage");
                                ReadBit::Bit {
                                    offset: base,
                                    bound,
                                    bit,
                                }
                            }
                        })
                        .collect(),
                ),
            })
            .collect();
        let destinations = layout
            .selector_indices()
            .flat_map(|(h, _)| {
                (0..shape.sources().len())
                    .map(move |word| shape.fold_index(word << BIT_VARIABLES, h))
            })
            .collect();
        let mut columns = Vec::new();
        for column in shape
            .factors()
            .iter()
            .map(|factor| factor.column)
            .chain(layout.digits.iter().map(|&(column, _)| column))
            .chain(layout.flags.iter().copied())
        {
            if !columns.iter().any(|&(c, _, _)| c == column) {
                columns.push((column, source.bits(column), source.by_row(column)));
            }
        }
        Self {
            sources: shape.sources().to_vec(),
            factors: shape.factors().to_vec(),
            slots: shape.slot_map().to_vec(),
            columns,
            source_storage,
            destinations,
        }
    }

    pub(super) fn matches<S: CycleSource>(&self, shape: &RouterShape, source: &S) -> bool {
        self.sources == shape.sources()
            && self.factors == shape.factors()
            && self.slots == shape.slot_map()
            && self.columns.iter().all(|&(column, bits, by_row)| {
                source.bits(column) == bits && source.by_row(column) == by_row
            })
    }
}

#[expect(
    clippy::expect_used,
    reason = "checked metadata has checked power-of-two domains and valid bit indices"
)]
pub(super) fn readout_cycles(
    layout: &FoldLayout,
    arena_layout: &ArenaLayout,
    arena: &CycleArena,
    folds: &mut [Vec<F128>],
) {
    for (shape_idx, ((sl, geometry), fold)) in layout
        .shapes
        .iter()
        .zip(&layout.readout_shapes)
        .zip(folds)
        .enumerate()
    {
        for (_, h) in sl.selector_indices() {
            let flat = arena_layout.flat_slot(shape_idx, h);
            let slot_len = arena_layout.slot_lens[flat];
            let Some(slot) = arena.slot(flat, slot_len) else {
                continue;
            };
            let bytes = sl.bytes(h);
            let size = BucketPlacement::from_bytes(bytes).word_entries();
            let words_len = sl.words.len() * size;
            let words_slice = &slot[..words_len];
            let meta_slice = &slot[words_len..words_len + sl.meta_len];
            let total = if sl.totals.is_some() || !sl.words.is_empty() {
                slot[words_len + sl.meta_len]
            } else {
                ZERO
            };
            for (word, storage) in geometry.source_storage.iter().enumerate() {
                let destination = geometry.destinations[h * geometry.source_storage.len() + word];
                match storage {
                    SourceStorage::Cycle(index) => read_word(
                        words_slice,
                        index * size,
                        bytes,
                        &mut fold[destination..destination + 64],
                    ),
                    SourceStorage::Bits(entries) => {
                        for (bit, entry) in entries.iter().enumerate() {
                            if matches!(entry, ReadBit::One)
                                && sl.words.is_empty()
                                && sl.totals.is_none()
                            {
                                continue;
                            }
                            fold[destination + bit] = match *entry {
                                ReadBit::One => total,
                                ReadBit::Value { offset, value } => meta_slice[offset + value],
                                ReadBit::Bit { offset, bound, bit } => DigitHistogram::sum_bit(
                                    &meta_slice[offset..offset + bound],
                                    bound.ilog2() as usize,
                                    bit,
                                )
                                .expect("checked bit domain"),
                                ReadBit::Zero => ZERO,
                            };
                        }
                    }
                    SourceStorage::Row(_) | SourceStorage::Zero => {}
                }
            }
        }
    }
}

pub(super) fn readout_rows(layout: &FoldLayout, buckets: &[F128], folds: &mut [Vec<F128>]) {
    for ((sl, geometry), fold) in layout.shapes.iter().zip(&layout.readout_shapes).zip(folds) {
        if sl.row_words.is_empty() {
            continue;
        }
        for (_, h) in sl.selector_indices() {
            let bytes = sl.bytes(h);
            let size = BucketPlacement::from_bytes(bytes).word_entries();
            let total = word_total(buckets, sl.row_bases[h], bytes);
            for (word, storage) in geometry.source_storage.iter().enumerate() {
                let destination = geometry.destinations[h * geometry.source_storage.len() + word];
                match storage {
                    SourceStorage::Row(index) => {
                        let output = &mut fold[destination..destination + 64];
                        read_word(buckets, sl.row_bases[h] + index * size, bytes, output);
                        restore_row_basis(output, sl.row_words[*index].1.basis, total);
                    }
                    SourceStorage::Bits(entries) if sl.words.is_empty() && sl.totals.is_none() => {
                        for (bit, entry) in entries.iter().enumerate() {
                            if matches!(entry, ReadBit::One) {
                                fold[destination + bit] = total;
                            }
                        }
                    }
                    SourceStorage::Cycle(_) | SourceStorage::Bits(_) | SourceStorage::Zero => {}
                }
            }
        }
    }
}

// XOR changes coordinates only: each basis bit is restored with the selector's
// total weight. Rows need not share the prefix, including padded or unusual rows.
pub(super) fn restore_row_basis(output: &mut [F128], mut basis: u64, total: F128) {
    while basis != 0 {
        let bit = basis.trailing_zeros() as usize;
        output[bit] += total;
        basis &= basis - 1;
    }
}

#[expect(
    clippy::expect_used,
    reason = "checked word storage contains each complete position"
)]
pub(super) fn read_word(buckets: &[F128], base: usize, bytes: bool, output: &mut [F128]) {
    if bytes {
        for (position, output) in output
            .as_chunks_mut::<{ ByteBuckets::BITS_PER_POSITION }>()
            .0
            .iter_mut()
            .enumerate()
        {
            let offset = base + BucketPlacement::Byte.position_offset(position);
            *output = ByteBuckets::position_bits(
                buckets[offset..offset + ByteBuckets::ENTRIES_PER_POSITION]
                    .try_into()
                    .expect("byte position"),
            );
        }
    } else {
        for (position, output) in buckets[base..base + NibbleBuckets::ELEMENTS_PER_WORD]
            .as_chunks::<{ NibbleBuckets::ENTRIES_PER_POSITION }>()
            .0
            .iter()
            .zip(
                output
                    .as_chunks_mut::<{ NibbleBuckets::BITS_PER_POSITION }>()
                    .0,
            )
        {
            *output = NibbleBuckets::position_bits(position);
        }
    }
    let complemented = buckets[base + BucketPlacement::from_bytes(bytes).word_entries() - 1];
    if complemented != ZERO {
        let (rows, tail) = output.as_chunks_mut::<4>();
        for row in rows {
            *row = crate::simd::xor(*row, [complemented; 4]);
        }
        for bit in tail {
            *bit += complemented;
        }
    }
}

#[expect(
    clippy::expect_used,
    reason = "checked word storage contains its complete first position"
)]
pub(super) fn word_total(buckets: &[F128], base: usize, bytes: bool) -> F128 {
    if bytes {
        ByteBuckets::position_total(
            buckets[base..base + ByteBuckets::ENTRIES_PER_POSITION]
                .try_into()
                .expect("byte position"),
        )
    } else {
        NibbleBuckets::position_total(
            buckets[base..base + NibbleBuckets::ENTRIES_PER_POSITION]
                .try_into()
                .expect("nibble position"),
        )
    }
}
