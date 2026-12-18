use super::super::{eq_bit, MAX_TABLE_VARIABLES};
use crate::field::{add_product, dot};
use jolt_field::{One, Zero, F128};
use std::ops::Range;

const CYCLE_WIDTHS: usize = MAX_TABLE_VARIABLES + 1;
const CHUNK_BITS: usize = 8;
const CHUNK_SIZE: usize = 1 << CHUNK_BITS;
const MAX_CHUNKS: usize = 4;

pub(in crate::stages::reduce) struct CycleTables {
    offsets: Vec<usize>,
    tables: Vec<F128>,
    zero_suffix: Vec<F128>,
    log_t: usize,
    chunk_count: usize,
    chunk_tables: Vec<F128>,
}

#[expect(
    clippy::indexing_slicing,
    reason = "cycle ranges and 8-bit chunk indices are bounded by log_t and MAX_TABLE_VARIABLES"
)]
impl CycleTables {
    pub(in crate::stages::reduce) fn new(cycle: &[F128]) -> Self {
        let log_t = cycle.len();
        let mut zero_suffix = vec![F128::one(); log_t + 1];
        let mut acc = F128::one();
        for index in (0..log_t).rev() {
            acc *= F128::one() + cycle[index];
            zero_suffix[index] = acc;
        }
        let chunk_count = (log_t / CHUNK_BITS).min(MAX_CHUNKS);
        let mut chunk_tables = vec![F128::zero(); chunk_count * CHUNK_SIZE];
        for chunk in 0..chunk_count {
            let start = chunk * CHUNK_BITS;
            let dst = &mut chunk_tables[chunk * CHUNK_SIZE..(chunk + 1) * CHUNK_SIZE];
            bind_equality(&cycle[start..start + CHUNK_BITS], F128::one(), dst);
        }
        Self {
            offsets: vec![0; (log_t + 1) * CYCLE_WIDTHS],
            tables: vec![F128::one()],
            zero_suffix,
            log_t,
            chunk_count,
            chunk_tables,
        }
    }

    #[inline]
    pub(in crate::stages::reduce) fn eval_selector(
        &self,
        cycle: &[F128],
        first: usize,
        mut row: u64,
    ) -> F128 {
        if row == 0 {
            return self.zero_suffix[first];
        }
        let mut pos = first;
        let mut acc = F128::one();
        let leading_end = ((pos + CHUNK_BITS) & !(CHUNK_BITS - 1)).min(self.log_t);
        if pos & (CHUNK_BITS - 1) != 0 {
            while pos < leading_end && row != 0 {
                acc *= eq_bit(row & 1 != 0, cycle[pos]);
                row >>= 1;
                pos += 1;
            }
            if row == 0 {
                return acc * self.zero_suffix[pos];
            }
        }
        let mut chunk = pos >> 3;
        while chunk < self.chunk_count && row != 0 {
            let byte = (row & 0xFF) as usize;
            acc *= self.chunk_tables[chunk * CHUNK_SIZE + byte];
            row >>= CHUNK_BITS;
            pos += CHUNK_BITS;
            chunk += 1;
        }
        if row == 0 {
            return acc * self.zero_suffix[pos];
        }
        while pos < self.log_t && row != 0 {
            acc *= eq_bit(row & 1 != 0, cycle[pos]);
            row >>= 1;
            pos += 1;
        }
        acc * self.zero_suffix[pos]
    }

    pub(in crate::stages::reduce) fn ensure(&mut self, range: &Range<usize>, cycle: &[F128]) {
        if range.is_empty() {
            return;
        }
        let offset = &mut self.offsets[range.start * CYCLE_WIDTHS + range.len()];
        if *offset == 0 {
            *offset = self.tables.len();
            self.tables
                .resize(*offset + (1 << range.len()), F128::zero());
            bind_equality(
                &cycle[range.clone()],
                F128::one(),
                &mut self.tables[*offset..],
            );
        }
    }

    #[inline]
    pub(in crate::stages::reduce) fn get(&self, range: &Range<usize>) -> &[F128] {
        let offset = self.offsets[range.start * CYCLE_WIDTHS + range.len()];
        &self.tables[offset..offset + (1 << range.len())]
    }
}

#[expect(
    clippy::indexing_slicing,
    reason = "the builder reserves one slot per vertex of each window"
)]
#[inline]
pub(in crate::stages::reduce) fn bind_equality(point: &[F128], scale: F128, entries: &mut [F128]) {
    match point {
        [] => {
            entries[0] = scale;
        }
        &[x0] => {
            let p = scale * x0;
            entries[0] = scale + p;
            entries[1] = p;
        }
        &[x0, x1] => {
            let p0 = scale * x0;
            let a0 = scale + p0;
            let a1 = p0;
            let b0 = a0 * x1;
            let b1 = a1 * x1;
            entries[0] = a0 + b0;
            entries[1] = a1 + b1;
            entries[2] = b0;
            entries[3] = b1;
        }
        _ => {
            entries[0] = scale;
            for (bit, &coordinate) in point.iter().enumerate() {
                let width = 1 << bit;
                let (low, high) = entries[..2 * width].split_at_mut(width);
                for (low, high) in low.iter_mut().zip(high) {
                    let product = *low * coordinate;
                    *low += product;
                    *high = product;
                }
            }
        }
    }
}

/// Computes `dst[c] = sum_i high[i] * columns[i * width + c]` without scaling by `s`.
#[expect(
    clippy::indexing_slicing,
    reason = "columns.len() == high.len() * dst.len() is guaranteed by the plan"
)]
#[inline]
pub(in crate::stages::reduce) fn project_set(high: &[F128], columns: &[F128], dst: &mut [F128]) {
    let width = dst.len();
    match width {
        1 => {
            dst[0] = dot(high, columns);
        }
        2 => {
            let mut a0 = F128::zero();
            let mut a1 = F128::zero();
            for (&w, block) in high.iter().zip(columns.as_chunks::<2>().0) {
                a0 = add_product(a0, w, block[0]);
                a1 = add_product(a1, w, block[1]);
            }
            dst[0] = a0;
            dst[1] = a1;
        }
        4 => {
            let mut a0 = F128::zero();
            let mut a1 = F128::zero();
            let mut a2 = F128::zero();
            let mut a3 = F128::zero();
            for (&w, block) in high.iter().zip(columns.as_chunks::<4>().0) {
                a0 = add_product(a0, w, block[0]);
                a1 = add_product(a1, w, block[1]);
                a2 = add_product(a2, w, block[2]);
                a3 = add_product(a3, w, block[3]);
            }
            dst[0] = a0;
            dst[1] = a1;
            dst[2] = a2;
            dst[3] = a3;
        }
        8 => {
            let mut acc = [F128::zero(); 8];
            for (&w, block) in high.iter().zip(columns.as_chunks::<8>().0) {
                for (a, &v) in acc.iter_mut().zip(block) {
                    *a = add_product(*a, w, v);
                }
            }
            dst.copy_from_slice(&acc);
        }
        _ => {
            let mut blocks = columns.chunks_exact(width);
            if let (Some(&w0), Some(b0)) = (high.first(), blocks.next()) {
                for (o, &v) in dst.iter_mut().zip(b0) {
                    *o = w0 * v;
                }
                for (&w, block) in high[1..].iter().zip(blocks) {
                    if w.is_zero() {
                        continue;
                    }
                    for (o, &v) in dst.iter_mut().zip(block) {
                        *o = add_product(*o, w, v);
                    }
                }
            } else {
                dst.fill(F128::zero());
            }
        }
    }
}

/// Computes `dst[c] = scale * sum_i high[i] * columns[i * width + c]` (overwrite or accumulate).
#[expect(
    clippy::indexing_slicing,
    reason = "columns.len() == high.len() * dst.len() is guaranteed by the plan"
)]
#[inline]
pub(in crate::stages::reduce) fn project_scaled(
    high: &[F128],
    columns: &[F128],
    scale: F128,
    dst: &mut [F128],
    overwrite: bool,
) {
    let width = dst.len();
    match width {
        1 => {
            let v = dot(high, columns);
            dst[0] = if overwrite {
                scale * v
            } else {
                add_product(dst[0], scale, v)
            };
        }
        2 => {
            let mut a0 = F128::zero();
            let mut a1 = F128::zero();
            for (&w, block) in high.iter().zip(columns.as_chunks::<2>().0) {
                a0 = add_product(a0, w, block[0]);
                a1 = add_product(a1, w, block[1]);
            }
            if overwrite {
                dst[0] = scale * a0;
                dst[1] = scale * a1;
            } else {
                dst[0] = add_product(dst[0], scale, a0);
                dst[1] = add_product(dst[1], scale, a1);
            }
        }
        4 => {
            let mut a0 = F128::zero();
            let mut a1 = F128::zero();
            let mut a2 = F128::zero();
            let mut a3 = F128::zero();
            for (&w, block) in high.iter().zip(columns.as_chunks::<4>().0) {
                a0 = add_product(a0, w, block[0]);
                a1 = add_product(a1, w, block[1]);
                a2 = add_product(a2, w, block[2]);
                a3 = add_product(a3, w, block[3]);
            }
            if overwrite {
                dst[0] = scale * a0;
                dst[1] = scale * a1;
                dst[2] = scale * a2;
                dst[3] = scale * a3;
            } else {
                dst[0] = add_product(dst[0], scale, a0);
                dst[1] = add_product(dst[1], scale, a1);
                dst[2] = add_product(dst[2], scale, a2);
                dst[3] = add_product(dst[3], scale, a3);
            }
        }
        8 => {
            let mut acc = [F128::zero(); 8];
            for (&w, block) in high.iter().zip(columns.as_chunks::<8>().0) {
                for (a, &v) in acc.iter_mut().zip(block) {
                    *a = add_product(*a, w, v);
                }
            }
            if overwrite {
                for (o, a) in dst.iter_mut().zip(acc) {
                    *o = scale * a;
                }
            } else {
                for (o, a) in dst.iter_mut().zip(acc) {
                    *o = add_product(*o, scale, a);
                }
            }
        }
        _ => {
            if width <= 64 && high.len() > 2 {
                let mut local = [F128::zero(); 64];
                let buf = &mut local[..width];
                project_set(high, columns, buf);
                if overwrite {
                    for (o, &v) in dst.iter_mut().zip(buf.iter()) {
                        *o = scale * v;
                    }
                } else {
                    for (o, &v) in dst.iter_mut().zip(buf.iter()) {
                        *o = add_product(*o, scale, v);
                    }
                }
            } else {
                let mut blocks = columns.chunks_exact(width);
                let mut first = overwrite;
                for (&w, block) in high.iter().zip(&mut blocks) {
                    let sw = scale * w;
                    if first {
                        for (o, &v) in dst.iter_mut().zip(block) {
                            *o = sw * v;
                        }
                        first = false;
                    } else if !sw.is_zero() {
                        for (o, &v) in dst.iter_mut().zip(block) {
                            *o = add_product(*o, sw, v);
                        }
                    }
                }
                if first {
                    dst.fill(F128::zero());
                }
            }
        }
    }
}

#[inline]
fn masked_dot(weights: &[F128], block: &[F128], start: usize, omitted: &[usize]) -> F128 {
    if omitted.is_empty() {
        return dot(weights, block);
    }
    if omitted.len() == 1 || omitted.windows(2).all(|w| w.first() < w.get(1)) {
        let mut acc = dot(weights, block);
        for &idx in omitted {
            if let Some(local) = idx.checked_sub(start) {
                if let (Some(&w), Some(&v)) = (weights.get(local), block.get(local)) {
                    acc = add_product(acc, w, v);
                }
            }
        }
        return acc;
    }
    weights
        .iter()
        .zip(block)
        .enumerate()
        .fold(F128::zero(), |sum, (i, (&w, &v))| {
            if omitted.contains(&(start + i)) {
                sum
            } else {
                add_product(sum, w, v)
            }
        })
}

pub(super) fn column_dot(
    columns: &[F128],
    factors: &[&[F128]],
    omitted: &[usize],
    partials: &mut Vec<F128>,
) -> F128 {
    match factors {
        [] if omitted.contains(&0) => F128::zero(),
        [] => columns.first().copied().unwrap_or_default(),
        [only] => masked_dot(only, columns, 0, omitted),
        [low, high] => {
            if omitted.is_empty() {
                let mut sum = F128::zero();
                if let &[l0, l1] = *low {
                    if l0 == F128::one() && l1.is_zero() {
                        for (&weight, &[b0, _]) in high.iter().zip(columns.as_chunks::<2>().0) {
                            sum = add_product(sum, weight, b0);
                        }
                        return sum;
                    }
                    if l0.is_zero() && l1 == F128::one() {
                        for (&weight, &[_, b1]) in high.iter().zip(columns.as_chunks::<2>().0) {
                            sum = add_product(sum, weight, b1);
                        }
                        return sum;
                    }
                    for (&weight, &[b0, b1]) in high.iter().zip(columns.as_chunks::<2>().0) {
                        sum = add_product(sum, weight, add_product(l0 * b0, l1, b1));
                    }
                    return sum;
                }
                for (&weight, block) in high.iter().zip(columns.chunks_exact(low.len())) {
                    sum = add_product(sum, weight, dot(low, block));
                }
                return sum;
            }
            let column_bits = low.len().ilog2() as usize;
            let blocks = column_block_count(columns.len(), column_bits);
            high.iter()
                .take(blocks)
                .enumerate()
                .fold(F128::zero(), |sum, (index, &weight)| {
                    let start = index << column_bits;
                    let block = columns.get(start..start + low.len()).unwrap_or_default();
                    add_product(sum, weight, masked_dot(low, block, start, omitted))
                })
        }
        [low, middle @ .., high] => {
            partials.clear();
            if omitted.is_empty() {
                partials.extend(columns.chunks_exact(low.len()).map(|block| dot(low, block)));
            } else {
                partials.extend(
                    columns
                        .chunks_exact(low.len())
                        .enumerate()
                        .map(|(i, block)| masked_dot(low, block, i * low.len(), omitted)),
                );
            }
            for factor in middle {
                let width = factor.len();
                let count = column_block_count(partials.len(), width.ilog2() as usize);
                for index in 0..count {
                    let start = index * width;
                    let value = dot(
                        factor,
                        partials.get(start..start + width).unwrap_or_default(),
                    );
                    if let Some(entry) = partials.get_mut(index) {
                        *entry = value;
                    }
                }
                partials.truncate(count);
            }
            dot(high, partials)
        }
    }
}

pub(in super::super) fn column_block_count(len: usize, column_bits: usize) -> usize {
    len >> column_bits
}

#[cfg(test)]
mod tests {
    use super::CycleTables;
    use crate::stages::reduce::cycles::family::eq_bit;
    use jolt_field::{One, F128};

    // keep: (c) 8-bit chunked selector evaluation matches the bit-by-bit definition
    #[test]
    fn chunked_selectors_match_bit_definition() {
        for log_t in [0, 1, 7, 8, 9, 16, 20, 26] {
            let cycle: Vec<F128> = (0..log_t)
                .map(|i| F128::from_raw((i as u128 + 3) * 0x9e37_79b9_7f4a_7c15))
                .collect();
            let tables = CycleTables::new(&cycle);
            for first in 0..=log_t {
                let rem_bits = log_t - first;
                let max_row = if rem_bits == 0 {
                    0
                } else {
                    (1u64 << rem_bits) - 1
                };
                for row in [
                    0,
                    1,
                    2,
                    7,
                    0x55 & max_row,
                    0x1234 & max_row,
                    0x001a_beef & max_row,
                    max_row,
                ] {
                    if row > max_row {
                        continue;
                    }
                    let mut expected = F128::one();
                    for (bit, &x) in cycle.get(first..).unwrap_or_default().iter().enumerate() {
                        expected *= eq_bit((row >> bit) & 1 != 0, x);
                    }
                    assert_eq!(
                        tables.eval_selector(&cycle, first, row),
                        expected,
                        "log_t={log_t} first={first} row={row:#x}"
                    );
                }
            }
        }
    }
}
