use std::ops::Range;

use binary_jolt_arith::BitLinearMap;
use jolt_field::{Accumulator, F128Accumulator, F128};

use super::{PackedReadMask, ZERO};
use crate::packed::buckets::ByteBuckets;
use crate::source::CycleSource;

pub(super) struct MaskBuckets {
    pub(super) mask: PackedReadMask,
    pub(super) range: Range<usize>,
}

pub(super) struct ByteWordBuckets {
    buckets: Box<[[F128; ByteBuckets::ENTRIES_PER_POSITION]]>,
    complement: F128,
}

impl Default for ByteWordBuckets {
    fn default() -> Self {
        Self {
            buckets: vec![
                [ZERO; ByteBuckets::ENTRIES_PER_POSITION];
                ByteBuckets::POSITIONS_PER_WORD
            ]
            .into_boxed_slice(),
            complement: ZERO,
        }
    }
}

impl ByteWordBuckets {
    #[inline(always)]
    fn push(&mut self, mut word: u64, e: F128) {
        if word == 0 {
            return;
        }
        if word >> u32::BITS == u64::from(u32::MAX) {
            self.complement += e;
            word = !word;
        }
        if word <= 0xFF {
            if word != 0 {
                self.buckets[0][word as usize] += e;
            }
            return;
        }
        // Bucket zero contributes to no bit sum. For a nonzero limb,
        // updating it is cheaper than branching on every interior byte.
        let bytes = word.to_le_bytes();
        let buckets = &mut self.buckets[..ByteBuckets::POSITIONS_PER_WORD];
        buckets[0][usize::from(bytes[0])] += e;
        buckets[1][usize::from(bytes[1])] += e;
        if word > 0xffff {
            buckets[2][usize::from(bytes[2])] += e;
            buckets[3][usize::from(bytes[3])] += e;
        }
        if word >> 32 != 0 {
            buckets[4][usize::from(bytes[4])] += e;
            buckets[5][usize::from(bytes[5])] += e;
            buckets[6][usize::from(bytes[6])] += e;
            buckets[7][usize::from(bytes[7])] += e;
        }
    }

    fn merge(&mut self, other: &Self) {
        self.complement += other.complement;
        for (dst, src) in self.buckets.iter_mut().zip(other.buckets.iter()) {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d += s;
            }
        }
    }

    fn finish(&self, lift: &BitLinearMap<F128>) -> F128 {
        let tables = lift.tables();
        let mut acc = F128Accumulator::default();
        for (byte, position) in self.buckets.iter().enumerate() {
            let bits = ByteBuckets::position_bits(position);
            for (bit, &sum) in bits.iter().enumerate() {
                if sum != ZERO {
                    acc.fmadd(sum, tables[byte][1_usize << bit]);
                }
            }
        }
        if self.complement != ZERO {
            acc.fmadd(self.complement, lift.evaluate(u64::MAX));
        }
        acc.reduce()
    }
}

pub(super) enum WordClaimAcc {
    Retained(F128Accumulator),
    Relift(ByteWordBuckets),
}

impl WordClaimAcc {
    pub(super) fn merge(&mut self, other: Self) {
        match (self, other) {
            (Self::Retained(a), Self::Retained(b)) => a.merge(b),
            (Self::Relift(a), Self::Relift(b)) => a.merge(&b),
            _ => {}
        }
    }
}

pub(super) enum WordClaim<'a> {
    Retained(&'a [F128]),
    Relift {
        word: usize,
        lift: &'a BitLinearMap<F128>,
    },
}

impl<'a> WordClaim<'a> {
    pub(super) fn retained(&self) -> Option<&'a [F128]> {
        match self {
            Self::Retained(table) => Some(table),
            Self::Relift { .. } => None,
        }
    }

    pub(super) fn new_acc(&self) -> WordClaimAcc {
        match self {
            Self::Retained(_) => WordClaimAcc::Retained(F128Accumulator::default()),
            Self::Relift { .. } => WordClaimAcc::Relift(ByteWordBuckets::default()),
        }
    }

    pub(super) fn finish(&self, acc: WordClaimAcc) -> F128 {
        match (self, acc) {
            (Self::Retained(_), WordClaimAcc::Retained(sum)) => sum.reduce(),
            (Self::Relift { lift, .. }, WordClaimAcc::Relift(buckets)) => buckets.finish(lift),
            _ => ZERO,
        }
    }

    pub(super) fn accumulate<S: CycleSource>(
        &self,
        source: &S,
        start: usize,
        equality: &[F128],
        e_sum: F128,
        acc: &mut WordClaimAcc,
    ) {
        let len = equality.len();
        if len == 0 {
            return;
        }
        match (self, acc) {
            (Self::Retained(table), WordClaimAcc::Retained(sum)) => {
                let slice = &table[start..start + len];
                let first = slice[0];
                if slice[len - 1] == first && slice.iter().all(|&v| v == first) {
                    if first != ZERO {
                        sum.fmadd(e_sum, first);
                    }
                    return;
                }
                for (&e, &value) in equality.iter().zip(slice) {
                    if value != ZERO {
                        sum.fmadd(e, value);
                    }
                }
            }
            (Self::Relift { word, .. }, WordClaimAcc::Relift(buckets)) => {
                const TILE: usize = 64;
                let mut offset = 0;
                let mut raw = [0_u64; TILE];
                while offset < len {
                    let count = TILE.min(len - offset);
                    source.trace_word_block(*word, start + offset, &mut raw[..count]);
                    let eq_chunk = &equality[offset..offset + count];
                    let first = raw[0];
                    if raw[count - 1] == first && raw[..count].iter().all(|&w| w == first) {
                        if first != 0 {
                            let chunk_sum = if count == len {
                                e_sum
                            } else {
                                eq_chunk.iter().copied().sum()
                            };
                            buckets.push(first, chunk_sum);
                        }
                    } else {
                        for (&e, &w) in eq_chunk.iter().zip(&raw[..count]) {
                            buckets.push(w, e);
                        }
                    }
                    offset += count;
                }
            }
            _ => {}
        }
    }
}

#[inline]
pub(super) fn accumulate_rows_tile<S: CycleSource>(
    source: &S,
    start: usize,
    equality: &[F128],
    e_sum: F128,
    local_rows: &mut [F128],
) {
    let len = equality.len();
    if len == 0 {
        return;
    }
    let first = source.bytecode_index(start);
    let mut all_same = source.bytecode_index(start + len - 1) == first;
    if all_same {
        for offset in 1..len - 1 {
            if source.bytecode_index(start + offset) != first {
                all_same = false;
                break;
            }
        }
    }
    if all_same {
        local_rows[first] += e_sum;
    } else {
        for (offset, &e) in equality.iter().enumerate() {
            local_rows[source.bytecode_index(start + offset)] += e;
        }
    }
}

#[inline]
pub(super) fn accumulate_packed_tile(
    start: usize,
    equality: &[F128],
    e_sum: F128,
    groups: &[Vec<MaskBuckets>],
    packed_words: &(impl Fn(usize, usize) -> u64 + Sync),
    buckets: &mut [F128],
) {
    let len = equality.len();
    if len == 0 {
        return;
    }
    let mut words_buf = [0_u64; 64];
    for (group, masks) in groups.iter().enumerate() {
        if masks.is_empty() {
            continue;
        }
        for (offset, dst) in words_buf[..len].iter_mut().enumerate() {
            *dst = packed_words(group, start + offset);
        }
        let w0 = words_buf[0];
        if words_buf[len - 1] == w0 && words_buf[..len].iter().all(|&w| w == w0) {
            for descriptor in masks {
                let pattern = descriptor.mask.pattern(w0);
                buckets[descriptor.range.start + pattern] += e_sum;
            }
        } else {
            for (&e, &word) in equality.iter().zip(&words_buf[..len]) {
                for descriptor in masks {
                    let pattern = descriptor.mask.pattern(word);
                    buckets[descriptor.range.start + pattern] += e;
                }
            }
        }
    }
}
