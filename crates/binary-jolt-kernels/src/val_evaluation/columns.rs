//! The value group's witness columns: the lazy `Rd` and `S` selectors over the
//! shared register store, and the dense `U` and `Ra` tables bound low to high.

use crate::memory::RegisterStore;
use jolt_field::{JoltField, F128};
use jolt_kernel_algorithms::lazy_ra::{ChunkIndexSource, GatherRow};
use jolt_utils::unsafe_allocate_zero_vec;
use std::borrow::Borrow;
use std::ops::Range;
use std::sync::Arc;

/// The lazy selector columns: `S` alone, or `Rd` then `S` when the register
/// relation is selected. Both index the shared register store.
pub(super) enum Selectors {
    Store(Arc<RegisterStore>),
    Registers(Arc<RegisterStore>),
    Destination(Arc<RegisterStore>),
}
impl Selectors {
    fn group(&self) -> &Arc<RegisterStore> {
        match self {
            Self::Store(group) | Self::Registers(group) | Self::Destination(group) => group,
        }
    }

    fn column(&self, column: usize) -> Option<Column<'_>> {
        match (self, column) {
            (Self::Registers(group) | Self::Destination(group), 0) => Some(Column::Rd(group)),
            (Self::Registers(group), 1) | (Self::Store(group), 0) => Some(Column::Store(group)),
            _ => None,
        }
    }

    /// Column `column`'s branch sum over `cycles`, one cycle per branch.
    #[inline]
    fn gather_column<F: JoltField>(
        &self,
        table: &[F],
        width: usize,
        column: usize,
        cycles: Range<usize>,
    ) -> F {
        self.column(column).map_or_else(F::zero, |column| {
            column.gather(table, table.len() / width, cycles)
        })
    }

    #[inline(always)]
    fn gather_registers_const<const W: usize, F: JoltField>(
        group: &RegisterStore,
        rd_table: &[F],
        store_table: &[F],
        start: usize,
    ) -> (F, F) {
        let stride = group.configuration().register_count();
        let mut rd = F::zero();
        let mut store = F::zero();
        for branch in 0..W {
            let cycle = start + branch;
            rd += rd_table[branch * stride + group.rd(cycle)];
            if group.store(cycle) {
                store += store_table[branch];
            }
        }
        (rd, store)
    }

    #[inline(always)]
    fn gather_registers<F: JoltField>(
        group: &RegisterStore,
        rd_table: &[F],
        store_table: &[F],
        width: usize,
        start: usize,
    ) -> (F, F) {
        match width {
            1 => Self::gather_registers_const::<1, F>(group, rd_table, store_table, start),
            2 => Self::gather_registers_const::<2, F>(group, rd_table, store_table, start),
            4 => Self::gather_registers_const::<4, F>(group, rd_table, store_table, start),
            8 => Self::gather_registers_const::<8, F>(group, rd_table, store_table, start),
            _ => {
                let stride = group.configuration().register_count();
                let mut rd = F::zero();
                let mut store = F::zero();
                for branch in 0..width {
                    let cycle = start + branch;
                    rd += rd_table[branch * stride + group.rd(cycle)];
                    if group.store(cycle) {
                        store += store_table[branch];
                    }
                }
                (rd, store)
            }
        }
    }
}

/// One selector column with its kind resolved, so gathers branch once per
/// row instead of once per cycle.
#[derive(Clone, Copy)]
enum Column<'a> {
    /// One-hot over registers at the cycle's `rd`.
    Rd(&'a RegisterStore),
    /// Single branch, set on store cycles.
    Store(&'a RegisterStore),
}
impl Column<'_> {
    #[inline]
    fn index(self, cycle: usize) -> Option<usize> {
        match self {
            Self::Rd(group) => Some(group.rd(cycle)),
            Self::Store(group) => group.store(cycle).then_some(0),
        }
    }

    fn index_bound(self) -> usize {
        match self {
            Self::Rd(group) => group.configuration().register_count(),
            Self::Store(_) => 1,
        }
    }

    #[inline]
    fn gather<F: JoltField>(self, table: &[F], stride: usize, cycles: Range<usize>) -> F {
        let mut sum = F::zero();
        match self {
            Self::Rd(group) => {
                for (branch, cycle) in cycles.enumerate() {
                    sum += table[branch * stride + group.rd(cycle)];
                }
            }
            Self::Store(group) => {
                for (branch, cycle) in cycles.enumerate() {
                    if group.store(cycle) {
                        sum += table[branch * stride];
                    }
                }
            }
        }
        sum
    }
}

impl ChunkIndexSource for Selectors {
    fn num_columns(&self) -> usize {
        match self {
            Self::Store(_) | Self::Destination(_) => 1,
            Self::Registers(_) => 2,
        }
    }
    fn cycles(&self) -> usize {
        self.group().cycles()
    }
    #[inline]
    fn index(&self, column: usize, cycle: usize) -> Option<usize> {
        self.column(column)?.index(cycle)
    }
    fn index_bound(&self, column: usize) -> Option<usize> {
        self.column(column).map(Column::index_bound)
    }

    #[inline]
    fn gather_packed_values<F: JoltField>(
        &self,
        gather: GatherRow<'_, F, (&mut [&mut [F]], usize)>,
    ) -> bool {
        let (tables, width, row, (out, output_row)) = gather.into_parts();
        let start = row * width;
        if let Self::Registers(group) = self {
            if tables.len() >= 2 && out.len() >= 2 {
                let (rd, store) =
                    Self::gather_registers(group, &tables[0], &tables[1], width, start);
                out[0][output_row] = rd;
                out[1][output_row] = store;
                return true;
            }
        }
        let cycles = start..start + width;
        for (column, (table, output)) in tables.iter().zip(out.iter_mut()).enumerate() {
            output[output_row] = self.gather_column(table, width, column, cycles.clone());
        }
        true
    }

    #[inline]
    fn gather_packed_pairs<F: JoltField>(&self, gather: GatherRow<'_, F, &mut [(F, F)]>) -> bool {
        let (tables, width, row, out) = gather.into_parts();
        let start = 2 * row * width;
        if let Self::Registers(group) = self {
            if tables.len() >= 2 && out.len() >= 2 {
                let (rd_lo, s_lo) =
                    Self::gather_registers(group, &tables[0], &tables[1], width, start);
                let (rd_hi, s_hi) =
                    Self::gather_registers(group, &tables[0], &tables[1], width, start + width);
                out[0] = (rd_lo, rd_hi);
                out[1] = (s_lo, s_hi);
                return true;
            }
        }
        for (column, (table, out)) in tables.iter().zip(out.iter_mut()).enumerate() {
            *out = (
                self.gather_column(table, width, column, start..start + width),
                self.gather_column(table, width, column, start + width..start + 2 * width),
            );
        }
        true
    }
}

/// A dense cycle table bound low to high: the caller's table until the first
/// bind, then the core's half-length table and the next bind's output.
pub(super) enum DenseColumn<T> {
    Unbound(T),
    Bound {
        values: Vec<F128>,
        scratch: Vec<F128>,
    },
}
impl<T: Borrow<Vec<F128>> + Send + 'static> DenseColumn<T> {
    pub(super) fn values(&self) -> &[F128] {
        match self {
            Self::Unbound(table) => Borrow::<Vec<F128>>::borrow(table),
            Self::Bound { values, .. } => values,
        }
    }
    /// Runs `bind` from the current table into the next. The first bind writes
    /// a fresh half-length table, drops the caller's table synchronously, and
    /// defers scratch allocation until the second bind.
    pub(super) fn bind_with<R>(&mut self, bind: impl FnOnce(&[F128], &mut [F128]) -> R) -> R {
        match self {
            Self::Unbound(table) => {
                let table = Borrow::<Vec<F128>>::borrow(&*table);
                let half = table.len() / 2;
                let mut values = unsafe_allocate_zero_vec(half);
                let result = bind(table, &mut values);
                *self = Self::Bound {
                    values,
                    scratch: Vec::new(),
                };
                result
            }
            Self::Bound { values, scratch } => {
                let half = values.len() / 2;
                if scratch.len() < half {
                    *scratch = unsafe_allocate_zero_vec(half);
                } else {
                    scratch.truncate(half);
                }
                let result = bind(values, scratch);
                std::mem::swap(values, scratch);
                result
            }
        }
    }
    pub(super) fn at_last_challenge(&self, challenge: F128) -> F128 {
        let values = self.values();
        bind_value((values[0], values[1]), challenge)
    }
}

pub(super) struct DenseBind<'a> {
    pub(super) inc: &'a [F128],
    pub(super) next_inc: &'a mut [F128],
    pub(super) ra: Option<(&'a [F128], &'a mut [F128])>,
}

/// The low-to-high bind `lo + challenge*(hi - lo)` of one adjacent pair.
#[inline(always)]
pub(super) fn bind_value((lo, hi): (F128, F128), challenge: F128) -> F128 {
    if lo == hi {
        lo
    } else {
        lo + challenge * (lo + hi)
    }
}

#[inline]
pub(super) fn bound_pair(values: &[F128], challenge: F128) -> [F128; 2] {
    [
        bind_value((values[0], values[1]), challenge),
        bind_value((values[2], values[3]), challenge),
    ]
}
