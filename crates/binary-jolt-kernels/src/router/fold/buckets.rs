use super::{
    BitEntry, BucketPlacement, NibbleBuckets, RouterShape, ShapeLayout, WordRead, WordSource,
    DIGIT_TILE_CYCLES, GATHERED_WORDS,
};
use crate::source::CycleSource;
use jolt_field::F128;

#[derive(Debug, Clone, Copy)]
pub(super) struct RowWord {
    pub(super) column: usize,
    pub(super) basis: u64,
}

#[inline(always)]
pub(super) fn bucket_word<const BYTES: bool, const TRACK_ZERO: bool>(
    storage: &mut [F128],
    mut word: u64,
    weight: F128,
) {
    if !TRACK_ZERO && word == 0 {
        return;
    }
    let storage = &mut storage[..BucketPlacement::from_bytes(BYTES).word_entries()];
    // The final padding entry holds the weight of complemented sign extensions.
    // read_word restores their original bits; position zero still holds every weight
    // when `TRACK_ZERO` is set (RowPass).
    if word >> u32::BITS == u64::from(u32::MAX) {
        storage[BucketPlacement::from_bytes(BYTES).word_entries() - 1] += weight;
        word = !word;
        if !TRACK_ZERO && word == 0 {
            return;
        }
    }
    if BYTES {
        const P1: usize = BucketPlacement::Byte.position_offset(1);
        const P2: usize = BucketPlacement::Byte.position_offset(2);
        const P3: usize = BucketPlacement::Byte.position_offset(3);
        const P4: usize = BucketPlacement::Byte.position_offset(4);
        const P5: usize = BucketPlacement::Byte.position_offset(5);
        const P6: usize = BucketPlacement::Byte.position_offset(6);
        const P7: usize = BucketPlacement::Byte.position_offset(7);
        let b = word.to_le_bytes();
        storage[usize::from(b[0])] += weight;
        if word <= 0xFF {
            return;
        }
        storage[P1 + usize::from(b[1])] += weight;
        if word <= 0xFFFF {
            return;
        }
        storage[P2 + usize::from(b[2])] += weight;
        storage[P3 + usize::from(b[3])] += weight;
        if (word >> 32) != 0 {
            storage[P4 + usize::from(b[4])] += weight;
            storage[P5 + usize::from(b[5])] += weight;
            storage[P6 + usize::from(b[6])] += weight;
            storage[P7 + usize::from(b[7])] += weight;
        }
    } else {
        const N: usize = NibbleBuckets::ENTRIES_PER_POSITION;
        let lo = word as u32;
        storage[(lo & 0xF) as usize] += weight;
        storage[N + ((lo >> 4) & 0xF) as usize] += weight;
        if word <= 0xFF {
            return;
        }
        storage[2 * N + ((lo >> 8) & 0xF) as usize] += weight;
        storage[3 * N + ((lo >> 12) & 0xF) as usize] += weight;
        if word <= 0xFFFF {
            return;
        }
        storage[4 * N + ((lo >> 16) & 0xF) as usize] += weight;
        storage[5 * N + ((lo >> 20) & 0xF) as usize] += weight;
        storage[6 * N + ((lo >> 24) & 0xF) as usize] += weight;
        storage[7 * N + (lo >> 28) as usize] += weight;
        let hi = (word >> 32) as u32;
        if hi != 0 {
            storage[8 * N + (hi & 0xF) as usize] += weight;
            storage[9 * N + ((hi >> 4) & 0xF) as usize] += weight;
            storage[10 * N + ((hi >> 8) & 0xF) as usize] += weight;
            storage[11 * N + ((hi >> 12) & 0xF) as usize] += weight;
            storage[12 * N + ((hi >> 16) & 0xF) as usize] += weight;
            storage[13 * N + ((hi >> 20) & 0xF) as usize] += weight;
            storage[14 * N + ((hi >> 24) & 0xF) as usize] += weight;
            storage[15 * N + (hi >> 28) as usize] += weight;
        }
    }
}

#[inline(always)]
pub(super) fn bucket_words<const BYTES: bool, S: CycleSource>(
    source: &S,
    reads: &[WordRead],
    tile: &[[u64; DIGIT_TILE_CYCLES]; GATHERED_WORDS],
    offset: usize,
    cycle: usize,
    storage: &mut [F128],
    weight: F128,
) {
    let size = BucketPlacement::from_bytes(BYTES).word_entries();
    for (&read, storage) in reads.iter().zip(storage.chunks_exact_mut(size)) {
        let word = match read {
            WordRead::Gathered(slot) => tile[slot][offset],
            WordRead::Trace(index) => source.trace_word(index, cycle),
            WordRead::Bytecode(index) => source.bytecode_word(index, source.bytecode_index(cycle)),
            WordRead::Zero => 0,
        };
        bucket_word::<BYTES, false>(storage, word, weight);
    }
}

#[inline(always)]
pub(super) fn bucket_gathered_words<const BYTES: bool>(
    slots: &[usize],
    tile: &[[u64; DIGIT_TILE_CYCLES]; GATHERED_WORDS],
    offset: usize,
    storage: &mut [F128],
    weight: F128,
) {
    let size = BucketPlacement::from_bytes(BYTES).word_entries();
    for (&slot, storage) in slots.iter().zip(storage.chunks_exact_mut(size)) {
        bucket_word::<BYTES, false>(storage, tile[slot][offset], weight);
    }
}

#[inline(always)]
pub(super) fn bucket_row_words<const BYTES: bool, S: CycleSource>(
    source: &S,
    words: &[(usize, RowWord)],
    row: usize,
    storage: &mut [F128],
    weight: F128,
) {
    let size = BucketPlacement::from_bytes(BYTES).word_entries();
    for (&(_, word), storage) in words.iter().zip(storage.chunks_exact_mut(size)) {
        bucket_word::<BYTES, true>(
            storage,
            source.bytecode_word(word.column, row) ^ word.basis,
            weight,
        );
    }
}

pub(super) struct FastShape {
    pub(super) slot_base: usize,
    pub(super) factors: [(usize, usize); 3],
    pub(super) num_factors: usize,
    pub(super) gathered_words: Option<Vec<usize>>,
    pub(super) digits: Vec<(usize, usize, usize, u16)>,
    pub(super) flags: Vec<([usize; 4], usize, usize)>,
    pub(super) has_meta: bool,
    pub(super) has_total: bool,
}

impl FastShape {
    #[inline(always)]
    pub(super) fn selector(&self, row_digits: &[u16]) -> Option<usize> {
        match self.num_factors {
            0 => Some(0_usize),
            1 => {
                let (c0, s0) = self.factors[0];
                let d0 = row_digits[c0];
                (d0 != 0).then(|| (usize::from(d0) - 1) << s0)
            }
            2 => {
                let (c0, s0) = self.factors[0];
                let d0 = row_digits[c0];
                if d0 == 0 {
                    None
                } else {
                    let (c1, s1) = self.factors[1];
                    let d1 = row_digits[c1];
                    (d1 != 0).then(|| ((usize::from(d0) - 1) << s0) | ((usize::from(d1) - 1) << s1))
                }
            }
            _ => {
                let (c0, s0) = self.factors[0];
                let d0 = row_digits[c0];
                if d0 == 0 {
                    None
                } else {
                    let (c1, s1) = self.factors[1];
                    let d1 = row_digits[c1];
                    if d1 == 0 {
                        None
                    } else {
                        let (c2, s2) = self.factors[2];
                        let d2 = row_digits[c2];
                        (d2 != 0).then(|| {
                            ((usize::from(d0) - 1) << s0)
                                | ((usize::from(d1) - 1) << s1)
                                | ((usize::from(d2) - 1) << s2)
                        })
                    }
                }
            }
        }
    }

    pub(super) fn new(
        slot_base: usize,
        shape: &RouterShape,
        sl: &ShapeLayout,
        reads: &[WordRead],
        histogram_columns: &[usize],
    ) -> Self {
        let mut factors = [(0, 0); 3];
        let mut shift = 0;
        let num_factors = shape.factors().len();
        for (idx, factor) in shape.factors().iter().enumerate() {
            factors[idx] = (factor.column, shift);
            shift += factor.slots.len();
        }
        // Check the optional instruction kind before the position digits.
        factors[..num_factors].reverse();
        let gathered_words = reads
            .iter()
            .map(|r| match *r {
                WordRead::Gathered(slot) => Some(slot),
                _ => None,
            })
            .collect();
        let mut digits = Vec::with_capacity(sl.digits.len());
        let mut base = 0;
        for &(column, bound) in &sl.digits {
            // Digit zero has no set bits. Only an explicit zero indicator
            // or a requested marginal can observe its bucket.
            let keep_zero = histogram_columns.contains(&column) || shape.sources().iter().any(|word| {
                matches!(word, WordSource::Bits(bits) if bits.contains(&BitEntry::Indicator { column, value: 0 }))
            });
            digits.push((column, base, bound.saturating_sub(1), u16::from(!keep_zero)));
            base += bound;
        }
        let mut flags = Vec::new();
        for chunk in sl.flags.chunks(NibbleBuckets::BITS_PER_POSITION) {
            let mut cols = [0_usize; 4];
            for (i, &c) in chunk.iter().enumerate() {
                cols[i] = c;
            }
            flags.push((cols, chunk.len(), base));
            base += NibbleBuckets::ENTRIES_PER_POSITION;
        }
        let has_meta = !digits.is_empty() || !flags.is_empty();
        let has_total = sl.totals.is_some() || !sl.words.is_empty();
        Self {
            slot_base,
            factors,
            num_factors,
            gathered_words,
            digits,
            flags,
            has_meta,
            has_total,
        }
    }
}

pub(super) fn gather_plan(shapes: &[ShapeLayout]) -> (Vec<usize>, Vec<usize>, Vec<Vec<WordRead>>) {
    let mut all_trace_words: Vec<usize> = shapes
        .iter()
        .flat_map(|shape| {
            shape.words.iter().filter_map(|(_, word)| match *word {
                WordSource::Trace(index) => Some(index),
                _ => None,
            })
        })
        .collect();
    all_trace_words.sort_unstable();
    all_trace_words.dedup();
    let gathered: Vec<usize> = all_trace_words
        .iter()
        .copied()
        .take(GATHERED_WORDS)
        .collect();
    let reads: Vec<Vec<WordRead>> = shapes
        .iter()
        .map(|shape| {
            shape
                .words
                .iter()
                .map(|(_, word)| match *word {
                    WordSource::Trace(index) => gathered
                        .iter()
                        .position(|&g| g == index)
                        .map_or(WordRead::Trace(index), WordRead::Gathered),
                    WordSource::Bytecode(index) => WordRead::Bytecode(index),
                    WordSource::Bits(_) | WordSource::Zero => WordRead::Zero,
                })
                .collect()
        })
        .collect();
    (all_trace_words, gathered, reads)
}

pub(super) const PERIOD: usize = 8;

#[inline]
pub(super) fn period_weights(weights: &[F128; DIGIT_TILE_CYCLES]) -> [F128; PERIOD] {
    let mut mass = [F128::from_raw(0); PERIOD];
    for chunk in weights.as_chunks::<PERIOD>().0 {
        mass = crate::simd::xor(mass, *chunk);
    }
    mass
}

#[expect(
    clippy::too_many_arguments,
    reason = "one selector slot and its strided tile of cycle weights"
)]
pub(super) fn bucket_repeated<S: CycleSource>(
    source: &S,
    reads: &[WordRead],
    tile: &[[u64; DIGIT_TILE_CYCLES]; GATHERED_WORDS],
    offset: usize,
    cycle: usize,
    storage: &mut [F128],
    weights: &[F128],
    mass: F128,
    bytes: bool,
) {
    let size = BucketPlacement::from_bytes(bytes).word_entries();
    for (&read, storage) in reads.iter().zip(storage.chunks_exact_mut(size)) {
        let word = |delta: usize| match read {
            WordRead::Gathered(slot) => tile[slot][offset + delta],
            WordRead::Trace(index) => source.trace_word(index, cycle + delta),
            WordRead::Bytecode(index) => {
                source.bytecode_word(index, source.bytecode_index(cycle + delta))
            }
            WordRead::Zero => 0,
        };
        let mut bucket = |value, weight| {
            if bytes {
                bucket_word::<true, false>(storage, value, weight);
            } else {
                bucket_word::<false, false>(storage, value, weight);
            }
        };
        let first = word(0);
        if (PERIOD..DIGIT_TILE_CYCLES)
            .step_by(PERIOD)
            .all(|delta| word(delta) == first)
        {
            bucket(first, mass);
        } else {
            for delta in (0..DIGIT_TILE_CYCLES).step_by(PERIOD) {
                bucket(word(delta), weights[offset + delta]);
            }
        }
    }
}

#[cfg(all(test, feature = "test-utils"))]
mod tests {
    use super::{
        bucket_repeated, bucket_words, BucketPlacement, WordRead, DIGIT_TILE_CYCLES, F128,
        GATHERED_WORDS, PERIOD,
    };
    use crate::synth::{SynthProfile, SyntheticTrace};

    // keep: (c) Equal selector digits need not imply equal trace or bytecode words.
    #[test]
    #[expect(
        clippy::unwrap_used,
        reason = "the synthetic trace has a complete tile"
    )]
    fn repeated_digits_preserve_varying_words() {
        let source = SyntheticTrace::new(SynthProfile::AllRows, 8, 16, 37).unwrap();
        let reads = [
            WordRead::Gathered(0),
            WordRead::Gathered(1),
            WordRead::Bytecode(0),
            WordRead::Trace(0),
        ];
        let mut tile = [[0; DIGIT_TILE_CYCLES]; GATHERED_WORDS];
        tile[0].fill(u64::MAX);
        tile[1][DIGIT_TILE_CYCLES - 1] = 0x1234;
        let weights: [F128; DIGIT_TILE_CYCLES] = std::array::from_fn(|i| F128::from_raw(1 << i));
        for bytes in [false, true] {
            let size = BucketPlacement::from_bytes(bytes).word_entries();
            let mut direct = vec![F128::from_raw(0); reads.len() * size];
            let mut grouped = direct.clone();
            for (i, &weight) in weights.iter().enumerate() {
                if bytes {
                    bucket_words::<true, _>(&source, &reads, &tile, i, i, &mut direct, weight);
                } else {
                    bucket_words::<false, _>(&source, &reads, &tile, i, i, &mut direct, weight);
                }
            }
            for i in 0..PERIOD {
                let mass = weights[i..].iter().step_by(PERIOD).copied().sum();
                bucket_repeated(
                    &source,
                    &reads,
                    &tile,
                    i,
                    i,
                    &mut grouped,
                    &weights,
                    mass,
                    bytes,
                );
            }
            assert_eq!(grouped, direct);
        }
    }
}
