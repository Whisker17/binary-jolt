use super::{accumulate, zeroed, RamError, RANGES, ZERO};
use crate::round::eq::eq_table;
use binary_jolt_arith::BitLinearMap;
use jolt_field::{Accumulator, F128Accumulator, F128};
use rayon::prelude::*;

pub(super) struct Initial {
    pub(super) cells: Vec<u32>,
    pub(super) values: Vec<F128>,
}

impl Initial {
    pub(super) fn new(
        initial: &[(u64, u64)],
        lift: &BitLinearMap<F128>,
        bits: usize,
    ) -> Result<Self, RamError> {
        let bound = 1_u64 << bits;
        let mut cells = zeroed(initial.len(), 0_u32);
        let mut values = zeroed(initial.len(), ZERO);
        initial
            .par_chunks(4096)
            .zip(cells.par_chunks_mut(4096))
            .zip(values.par_chunks_mut(4096))
            .enumerate()
            .map(|(chunk, ((pairs, cells), values))| {
                let mut previous = chunk.checked_sub(1).map(|_| initial[chunk * 4096 - 1].0);
                for ((&(index, word), cell), value) in pairs.iter().zip(cells).zip(values) {
                    if index >= bound {
                        return Err(RamError::InitialIndex { index, bound });
                    }
                    if let Some(previous) = previous {
                        if previous >= index {
                            return Err(RamError::InitialOrder { previous, index });
                        }
                    }
                    *cell = index as u32;
                    *value = lift.evaluate(word);
                    previous = Some(index);
                }
                Ok(())
            })
            .collect::<Result<(), _>>()?;
        Ok(Self { cells, values })
    }

    /// Binds the low `challenges.len()` bits of every cell. Each range of whole
    /// groups sums its groups into its own front, then every front is copied
    /// into its own slice of the bound columns.
    #[inline(never)]
    pub(super) fn bind(&mut self, challenges: &[F128]) {
        if self.cells.is_empty() {
            return;
        }
        let table = eq_table(challenges, None);
        let width = challenges.len();
        let range_len = self.cells.len().div_ceil(RANGES).max(1);
        let ranges = self.cells.len().div_ceil(range_len);
        let mut bounds: Vec<_> = (0..ranges)
            .into_par_iter()
            .map(|range| {
                let cell = self.cells[range * range_len] >> width;
                self.cells.partition_point(|&old| (old >> width) < cell)
            })
            .collect();
        bounds.push(self.cells.len());
        let fronts: Vec<(&[u32], &[F128])> =
            split_ranges(&bounds, &mut self.cells, &mut self.values)
                .into_par_iter()
                .map(|(cells, values)| {
                    let count = Self::bind_range(cells, values, &table, width);
                    (&cells[..count], &values[..count])
                })
                .collect();
        let length = fronts.iter().map(|(cells, _)| cells.len()).sum();
        let mut cells = zeroed(length, 0_u32);
        let mut values = zeroed(length, ZERO);
        let mut offsets = vec![0];
        offsets.extend(fronts.iter().scan(0, |offset, (cells, _)| {
            *offset += cells.len();
            Some(*offset)
        }));
        (split_ranges(&offsets, &mut cells, &mut values).into_par_iter())
            .zip(fronts)
            .for_each(|((cells, values), (front_cells, front_values))| {
                cells.copy_from_slice(front_cells);
                values.copy_from_slice(front_values);
            });
        self.cells = cells;
        self.values = values;
    }

    /// Writes each group of `cells` (cells equal above the low `width` bits)
    /// as one cell at the front, and returns how many there are. A group's
    /// cell is written only after the group is read, so the front never
    /// overtakes the reads.
    fn bind_range(cells: &mut [u32], values: &mut [F128], table: &[F128], width: usize) -> usize {
        let sum_pairs = |(indices, values): (&[u32], &[F128])| {
            let mut sum = F128Accumulator::default();
            for (&index, &value) in indices.iter().zip(values) {
                accumulate(&mut sum, value, table[index as usize & (table.len() - 1)]);
            }
            sum
        };
        let mut front = 0;
        let mut index = 0;
        while index < cells.len() {
            let cell = cells[index] >> width;
            let mut end = index + 1;
            while end < cells.len() && cells[end] >> width == cell {
                end += 1;
            }
            let value = if end - index > 4096 {
                cells[index..end]
                    .par_chunks(4096)
                    .zip(values[index..end].par_chunks(4096))
                    .map(sum_pairs)
                    .reduce(F128Accumulator::default, |mut a, b| {
                        a.merge(b);
                        a
                    })
                    .reduce()
            } else {
                sum_pairs((&cells[index..end], &values[index..end])).reduce()
            };
            cells[front] = cell;
            values[front] = value;
            front += 1;
            index = end;
        }
        front
    }
}

/// `cells` and `values` split at the ascending `bounds`, which start at zero
/// and end at their length.
fn split_ranges<'a>(
    bounds: &[usize],
    mut cells: &'a mut [u32],
    mut values: &'a mut [F128],
) -> Vec<(&'a mut [u32], &'a mut [F128])> {
    (bounds.windows(2))
        .map(|range| {
            let (cell_range, cell_tail) =
                std::mem::take(&mut cells).split_at_mut(range[1] - range[0]);
            cells = cell_tail;
            let (value_range, value_tail) =
                std::mem::take(&mut values).split_at_mut(range[1] - range[0]);
            values = value_tail;
            (cell_range, value_range)
        })
        .collect()
}
