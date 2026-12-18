use super::{shared::read_plan, DummySuffix, RectangleWeight, Table};
use crate::bitz::leaves::{LeafSource, LeavesError};
use crate::bitz::piop::Rectangle;
use crate::field::add_product;
use binary_jolt_arith::integer::MOpcode;
use jolt_field::{One, Zero, F128};

struct RectRun {
    local_start: usize,
    table_idx: usize,
    bit_start: usize,
    len: usize,
    scale: F128,
    overwrite: bool,
}

#[expect(
    clippy::indexing_slicing,
    reason = "table indices, bit offsets, and row masks are checked when compiling the runs"
)]
pub(super) fn fill_m_rectangle(
    opcode: MOpcode,
    rectangle: &Rectangle,
    weights: &RectangleWeight<'_>,
    suffix: &mut DummySuffix,
    tables: &mut Vec<Table>,
) -> Result<(), LeavesError> {
    let plan = read_plan(opcode);
    let mut slot_to_table = [None; LeafSource::COUNT];
    let mut runs = Vec::with_capacity(8);
    let mut written = [0u64; LeafSource::COUNT];
    let one = F128::one();
    let rows_len = weights.rows.len();
    let first = rectangle.first_bit as usize;
    let range = first..first + (1 << rectangle.log_width);
    let mut dummy_bits = Vec::new();
    for a in plan.dummy_bits(range.clone()) {
        let local = a - first;
        dummy_bits.push((local, weights.bit_scale(local)?));
    }
    for (source, mut local, mut bit, mut remaining) in plan.clipped(range) {
        while remaining > 0 {
            // A row-page boundary can change the bit scale inside a run.
            let len = remaining.min(rows_len - (local & (rows_len - 1)));
            let scale = weights.bit_scale(local)?;
            if !scale.is_zero() {
                let slot = &mut slot_to_table[source.slot()];
                let table_idx = if let Some(index) = *slot {
                    index
                } else {
                    let index = tables.len();
                    tables.push(Table::new(
                        source.class(opcode),
                        source.bits(),
                        weights.low_log,
                    )?);
                    *slot = Some(index);
                    index
                };
                if bit + len > source.bits().width() {
                    return Err(LeavesError::Weight);
                }
                runs.push(RectRun {
                    local_start: local,
                    table_idx,
                    bit_start: bit,
                    len,
                    scale,
                    overwrite: false,
                });
            }
            local += len;
            bit += len;
            remaining -= len;
        }
    }

    for run in &mut runs {
        let mask = if run.len >= 64 {
            u64::MAX
        } else {
            ((1u64 << run.len) - 1) << run.bit_start
        };
        if written[run.table_idx] & mask == 0 {
            run.overwrite = true;
        }
        written[run.table_idx] |= mask;
    }

    let records = 1usize << weights.low_log;
    let mask = rows_len - 1;
    let stride = 1usize << rectangle.log_width;
    let rect_base = rectangle.offset as usize;
    let rows = weights.rows;

    if !dummy_bits.is_empty() {
        let mut next_acc = F128::zero();
        let mut cur_acc = F128::zero();
        for r in 0..records {
            let row_base = (rect_base + r * stride) & mask;
            let mut sum = F128::zero();
            for &(local, scale) in &dummy_bits {
                let v = rows[(row_base + local) & mask];
                if scale == one {
                    sum += v;
                } else {
                    sum = add_product(sum, scale, v);
                }
            }
            if r < suffix.live_low {
                next_acc += sum;
            } else {
                cur_acc += sum;
            }
        }
        suffix.weights[0] += next_acc;
        suffix.weights[1] += cur_acc;
    }

    for run in &runs {
        let table = &mut tables[run.table_idx];
        let width = table.bits.width();
        let win_rows = 1usize << table.low_log;
        let len = run.len;
        let scale = run.scale;
        let unit = scale == one;
        let overwrite = run.overwrite;
        let bit_start = run.bit_start;
        let local_start = run.local_start;
        let no_wrap = stride <= rows_len
            && (rect_base & (stride - 1)) == 0
            && (local_start & mask) + len <= rows_len
            && (local_start + len <= stride);
        for (index, window) in table.windows.iter_mut().enumerate() {
            let base = rect_base + index * win_rows * stride + local_start;
            for (row, dest) in window.chunks_exact_mut(width).enumerate() {
                let start = (base + row * stride) & mask;
                let dst = &mut dest[bit_start..bit_start + len];
                if no_wrap && overwrite && unit {
                    dst.copy_from_slice(&rows[start..start + len]);
                } else {
                    for (i, d) in dst.iter_mut().enumerate() {
                        let s = rows[(start + i) & mask];
                        if overwrite {
                            *d = if unit { s } else { scale * s };
                        } else if unit {
                            *d += s;
                        } else {
                            *d = add_product(*d, scale, s);
                        }
                    }
                }
            }
        }
    }
    Ok(())
}
