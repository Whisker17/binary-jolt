use super::tables::BoundLifts;
use super::{Plan, ShapePlan, TILE, ZERO};
use crate::round::bind_pair;
use crate::source::CycleSource;
use binary_jolt_arith::BitLinearMap;
use jolt_field::{Accumulator, F128Accumulator, F128};

/// Flat per-shape digit lookup tables so `shape_digits_at` avoids chasing a
/// `Vec<F128>` pointer per digit column on every cycle.
struct FlatShapeDigits {
    /// `(column, offset_in_data)` for every digit column read by the shape.
    entries: Vec<(usize, usize)>,
    data: Vec<F128>,
    has_any: bool,
}

impl FlatShapeDigits {
    fn new(shape: &ShapePlan) -> Self {
        let mut entries = Vec::with_capacity(shape.digits.len());
        let mut data = Vec::new();
        for digit in &shape.digits {
            let offset = data.len();
            entries.push((digit.column, offset));
            data.extend_from_slice(&digit.table);
        }
        let has_any = shape_has_digits(shape);
        Self {
            entries,
            data,
            has_any,
        }
    }

    #[inline(always)]
    fn eval(&self, shape: &ShapePlan, row: &[u16]) -> F128 {
        let mut acc = ZERO;
        let data = self.data.as_slice();
        for &(column, offset) in &self.entries {
            // `digit.table[0]` is always `ZERO`, so direct lookup is branchless.
            acc += data[offset + usize::from(row[column])];
        }
        for flags in &shape.flags_one {
            acc += flags.eval(row);
        }
        for flags in &shape.flags_two {
            acc += flags.eval(row);
        }
        for flags in &shape.flags_three {
            acc += flags.eval(row);
        }
        acc
    }
}

pub(super) struct CycleArithmetic {
    pub(super) columns: usize,
    /// Per-shape `(trace_word_index, coefficient)` list.
    shape_terms: Vec<Vec<(usize, F128)>>,
    /// Per-shape flattened digit lookup tables.
    shape_digits: Vec<FlatShapeDigits>,
}

#[inline(always)]
pub(super) fn bind_f128_4(
    v0: F128,
    v1: F128,
    v2: F128,
    v3: F128,
    r0: F128,
    r1: F128,
    r01: F128,
) -> F128 {
    let d1 = v0 + v1;
    let d2 = v0 + v2;
    let d3 = d1 + v2 + v3;
    if d1 == ZERO && d2 == ZERO && d3 == ZERO {
        return v0;
    }
    let mut acc = F128Accumulator::default();
    acc.add(v0);
    if d1 != ZERO {
        acc.fmadd(d1, r0);
    }
    if d2 != ZERO {
        acc.fmadd(d2, r1);
    }
    if d3 != ZERO {
        acc.fmadd(d3, r01);
    }
    acc.reduce()
}

#[inline]
fn shape_has_digits(shape: &ShapePlan) -> bool {
    !shape.digits.is_empty()
        || !shape.flags_one.is_empty()
        || !shape.flags_two.is_empty()
        || !shape.flags_three.is_empty()
}

#[inline]
pub(super) fn lift_words(lifts: &BoundLifts, raw: &[u64], values: &mut [F128; TILE]) {
    const { assert!(TILE == 32) };
    if raw.len() == TILE && raw[8..] == raw[..TILE - 8] {
        for (value, &word) in values[..8].iter_mut().zip(raw) {
            *value = lifts.eval(word);
        }
        values.copy_within(..8, 8);
        values.copy_within(..16, 16);
    } else {
        for (value, &word) in values.iter_mut().zip(raw) {
            *value = lifts.eval(word);
        }
    }
}

impl CycleArithmetic {
    pub(super) fn new(plan: &Plan) -> Self {
        let columns = plan
            .shapes
            .iter()
            .flat_map(|shape| {
                shape
                    .digits
                    .iter()
                    .map(|digit| digit.column)
                    .chain(shape.flags_one.iter().flat_map(|flags| flags.columns))
                    .chain(shape.flags_two.iter().flat_map(|flags| flags.columns))
                    .chain(shape.flags_three.iter().flat_map(|flags| flags.columns))
            })
            .max()
            .map_or(0, |column| column + 1);
        let mut shape_terms = vec![Vec::new(); plan.shapes.len()];
        for (wi, word) in plan.trace.iter().enumerate() {
            for term in &word.terms {
                shape_terms[term.shape].push((wi, term.coefficient));
            }
        }
        let shape_digits = plan.shapes.iter().map(FlatShapeDigits::new).collect();
        Self {
            columns,
            shape_terms,
            shape_digits,
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "a prepared source and its tile buffers"
    )]
    pub(super) fn trace<S: CycleSource>(
        &self,
        plan: &Plan,
        source: &S,
        lift: &BitLinearMap<F128>,
        start: usize,
        count: usize,
        digits: &mut [u16],
        word_tiles: &mut [[F128; TILE]],
    ) {
        let bound_lifts = BoundLifts::new(lift, &[]);
        self.trace_with_lifts(
            plan,
            source,
            &bound_lifts,
            start,
            count,
            None,
            true,
            digits,
            word_tiles,
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "a prepared source, per-shape row masks, and tile buffers"
    )]
    pub(super) fn trace_with_lifts<S: CycleSource>(
        &self,
        plan: &Plan,
        source: &S,
        lifts: &BoundLifts,
        start: usize,
        count: usize,
        row_masks: Option<&[u32]>,
        lift_all_words: bool,
        digits: &mut [u16],
        word_tiles: &mut [[F128; TILE]],
    ) {
        let all_mask = if count >= 32 {
            u32::MAX
        } else {
            (1_u32 << count) - 1
        };
        let need_digits = self.columns != 0
            && match row_masks {
                None => true,
                Some(masks) => plan.shapes.iter().enumerate().any(|(s, shape)| {
                    masks.get(s).copied().unwrap_or(all_mask) != 0 && shape_has_digits(shape)
                }),
            };
        if need_digits {
            let cycles = start..start + count;
            if self.columns == source.digit_columns() {
                source.digits(cycles, digits);
            } else {
                source.digits_prefix(cycles, self.columns, digits);
            }
        }
        let mut raw = [0; TILE];
        for (word, values) in plan.trace.iter().zip(word_tiles.iter_mut()) {
            let wmask = if lift_all_words {
                all_mask
            } else if let Some(masks) = row_masks {
                let mut m = 0_u32;
                for term in &word.terms {
                    m |= masks.get(term.shape).copied().unwrap_or(all_mask);
                }
                m & all_mask
            } else {
                all_mask
            };
            if wmask == 0 {
                continue;
            }
            source.trace_word_block(word.word, start, &mut raw[..count]);
            if wmask == all_mask {
                lift_words(lifts, &raw[..count], values);
            } else {
                let mut m = wmask;
                while m != 0 {
                    let r = m.trailing_zeros() as usize;
                    values[r] = lifts.eval(raw[r]);
                    m &= m - 1;
                }
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "a prepared source and its tile buffers"
    )]
    pub(super) fn shapes<S: CycleSource>(
        &self,
        plan: &Plan,
        source: &S,
        rows: &[Vec<F128>],
        start: usize,
        count: usize,
        digits: &[u16],
        word_tiles: &[[F128; TILE]],
        outputs: &mut [[F128; TILE]],
    ) {
        self.shapes_masked(
            plan, source, rows, start, count, None, digits, word_tiles, outputs,
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "a prepared source, per-shape row masks, and tile buffers"
    )]
    pub(super) fn shapes_masked<S: CycleSource>(
        &self,
        plan: &Plan,
        source: &S,
        rows: &[Vec<F128>],
        start: usize,
        count: usize,
        row_masks: Option<&[u32]>,
        digits: &[u16],
        word_tiles: &[[F128; TILE]],
        outputs: &mut [[F128; TILE]],
    ) {
        let columns = self.columns;
        let all_mask = if count >= 32 {
            u32::MAX
        } else {
            (1_u32 << count) - 1
        };
        let mask_of = |s: usize| {
            row_masks
                .and_then(|m| m.get(s).copied())
                .unwrap_or(all_mask)
                & all_mask
        };

        for (s, shape) in plan.shapes.iter().enumerate() {
            let m = mask_of(s);
            if m == 0 {
                continue;
            }
            let output = &mut outputs[s][..count];
            let terms = &self.shape_terms[s];
            let flat = &self.shape_digits[s];
            let has_dig = columns != 0 && flat.has_any;
            let row_table = shape.row_table.map(|idx| rows[idx].as_slice());
            let constant = shape.constant;
            let direct = shape.direct_trace;
            // Only the digit part repeats. Fetch rows and trace words remain independent.
            let repeat = has_dig
                && m == all_mask
                && count == TILE
                && digits[8 * columns..count * columns] == digits[..(count - 8) * columns];
            let period = repeat.then(|| {
                let mut values = [ZERO; 8];
                for (dst, row) in values.iter_mut().zip(digits.chunks_exact(columns)) {
                    *dst = flat.eval(shape, row);
                }
                values
            });
            let eval_one = |r: usize| -> F128 {
                let mut val = match row_table {
                    Some(rt) => rt[source.bytecode_index(start + r)],
                    None => constant,
                };
                if direct {
                    for &(wi, _) in terms {
                        val += word_tiles[wi][r];
                    }
                } else if !terms.is_empty() {
                    let mut acc = F128Accumulator::default();
                    for &(wi, coeff) in terms {
                        acc.fmadd(word_tiles[wi][r], coeff);
                    }
                    val += acc.reduce();
                }
                if let Some(values) = &period {
                    val += values[r % 8];
                } else if has_dig {
                    val += flat.eval(shape, &digits[r * columns..(r + 1) * columns]);
                }
                val
            };
            if m == all_mask {
                for (r, dst) in output.iter_mut().enumerate() {
                    *dst = eval_one(r);
                }
            } else {
                let mut rem = m;
                while rem != 0 {
                    let r = rem.trailing_zeros() as usize;
                    output[r] = eval_one(r);
                    rem &= rem - 1;
                }
            }
        }
    }

    /// Bind-first tile evaluation for 1 or 2 bound cycle variables (`bound.len()` in `1..=2`)
    /// using pre-scaled `BoundLifts` (zero per-cycle `F128` multiplications during word lifting)
    /// and optional per-shape row masks.
    #[expect(
        clippy::too_many_arguments,
        reason = "a prepared source, bound lifts, optional row masks, and tile scratch"
    )]
    pub(super) fn fill_bound<S: CycleSource>(
        &self,
        plan: &Plan,
        source: &S,
        lifts: &BoundLifts,
        row_tables: &[Vec<F128>],
        start: usize,
        count: usize,
        bound: &[F128],
        row_masks: Option<&[u32]>,
        digits: &mut [u16],
        word_tiles: &mut [[F128; TILE]],
        outputs: &mut [[F128; TILE]],
    ) {
        let block = 1 << bound.len();
        let out_rows = count / block;
        let all_mask = if out_rows >= 32 {
            u32::MAX
        } else {
            (1_u32 << out_rows) - 1
        };

        let mut raw = [0_u64; TILE];
        for (word, values) in plan.trace.iter().zip(word_tiles.iter_mut()) {
            let wmask = if let Some(masks) = row_masks {
                let mut m = 0_u32;
                for term in &word.terms {
                    m |= masks.get(term.shape).copied().unwrap_or(all_mask);
                }
                m & all_mask
            } else {
                all_mask
            };
            if wmask == 0 {
                continue;
            }
            source.trace_word_block(word.word, start, &mut raw[..count]);
            if bound.len() == 1 {
                if wmask == all_mask {
                    for (dst, pair) in values[..out_rows]
                        .iter_mut()
                        .zip(raw[..count].as_chunks::<2>().0)
                    {
                        *dst = lifts.bind_word_2(pair[0], pair[1]);
                    }
                } else {
                    let mut m = wmask;
                    while m != 0 {
                        let row = m.trailing_zeros() as usize;
                        values[row] = lifts.bind_word_2(raw[2 * row], raw[2 * row + 1]);
                        m &= m - 1;
                    }
                }
            } else if wmask == all_mask {
                for (dst, quad) in values[..out_rows]
                    .iter_mut()
                    .zip(raw[..count].as_chunks::<4>().0)
                {
                    *dst = lifts.bind_word_4(quad[0], quad[1], quad[2], quad[3]);
                }
            } else {
                let mut m = wmask;
                while m != 0 {
                    let row = m.trailing_zeros() as usize;
                    let b = 4 * row;
                    values[row] = lifts.bind_word_4(raw[b], raw[b + 1], raw[b + 2], raw[b + 3]);
                    m &= m - 1;
                }
            }
        }

        let mask_of = |s: usize| {
            row_masks
                .and_then(|m| m.get(s).copied())
                .unwrap_or(all_mask)
                & all_mask
        };
        let need_digits = self.columns != 0
            && plan
                .shapes
                .iter()
                .enumerate()
                .any(|(s, shape)| mask_of(s) != 0 && shape_has_digits(shape));
        if need_digits {
            let cycles = start..start + count;
            if self.columns == source.digit_columns() {
                source.digits(cycles, digits);
            } else {
                source.digits_prefix(cycles, self.columns, digits);
            }
        }

        self.shapes_from_bound_words(
            plan, source, row_tables, start, count, bound, row_masks, digits, word_tiles, outputs,
        );
    }

    /// Binds unbound lifted `word_tiles` in-place from `count` raw cycles down
    /// to `count / (1 << bound.len())` bound rows for all words needed by `row_masks`.
    pub(super) fn bind_words_in_place(
        plan: &Plan,
        count: usize,
        bound: &[F128],
        row_masks: Option<&[u32]>,
        word_tiles: &mut [[F128; TILE]],
    ) {
        let block = 1 << bound.len();
        let out_rows = count / block;
        let all_mask = if out_rows >= 32 {
            u32::MAX
        } else {
            (1_u32 << out_rows) - 1
        };
        let r0 = bound[0];
        let r1 = if bound.len() == 2 { bound[1] } else { ZERO };
        let r01 = if bound.len() == 2 { r0 * r1 } else { ZERO };
        for (word, values) in plan.trace.iter().zip(word_tiles.iter_mut()) {
            let wmask = if let Some(masks) = row_masks {
                let mut m = 0_u32;
                for term in &word.terms {
                    m |= masks.get(term.shape).copied().unwrap_or(all_mask);
                }
                m & all_mask
            } else {
                all_mask
            };
            if wmask == 0 {
                continue;
            }
            if bound.len() == 1 {
                if wmask == all_mask {
                    F128::fold_adjacent_assign(&mut values[..count], r0);
                } else {
                    let mut m = wmask;
                    while m != 0 {
                        let row = m.trailing_zeros() as usize;
                        let v0 = values[2 * row];
                        let v1 = values[2 * row + 1];
                        values[row] = if v0 == v1 { v0 } else { bind_pair(v0, v1, r0) };
                        m &= m - 1;
                    }
                }
            } else if wmask == all_mask {
                for row in 0..out_rows {
                    let b = 4 * row;
                    values[row] = bind_f128_4(
                        values[b],
                        values[b + 1],
                        values[b + 2],
                        values[b + 3],
                        r0,
                        r1,
                        r01,
                    );
                }
            } else {
                let mut m = wmask;
                while m != 0 {
                    let row = m.trailing_zeros() as usize;
                    let b = 4 * row;
                    values[row] = bind_f128_4(
                        values[b],
                        values[b + 1],
                        values[b + 2],
                        values[b + 3],
                        r0,
                        r1,
                        r01,
                    );
                    m &= m - 1;
                }
            }
        }
    }

    /// Evaluates masked native shapes on `out_rows = count / (1 << bound.len())`
    /// rows from already-bound `word_tiles` and pre-fetched `digits`.
    #[expect(
        clippy::too_many_arguments,
        reason = "a prepared source, pre-bound words, optional row masks, and tile buffers"
    )]
    pub(super) fn shapes_from_bound_words<S: CycleSource>(
        &self,
        plan: &Plan,
        source: &S,
        row_tables: &[Vec<F128>],
        start: usize,
        count: usize,
        bound: &[F128],
        row_masks: Option<&[u32]>,
        digits: &[u16],
        word_tiles: &[[F128; TILE]],
        outputs: &mut [[F128; TILE]],
    ) {
        let block = 1 << bound.len();
        let out_rows = count / block;
        let all_mask = if out_rows >= 32 {
            u32::MAX
        } else {
            (1_u32 << out_rows) - 1
        };
        let mask_of = |s: usize| {
            row_masks
                .and_then(|m| m.get(s).copied())
                .unwrap_or(all_mask)
                & all_mask
        };
        let r0 = bound[0];
        let r1 = if bound.len() == 2 { bound[1] } else { ZERO };
        let r01 = if bound.len() == 2 { r0 * r1 } else { ZERO };

        let columns = self.columns;
        for (s, shape) in plan.shapes.iter().enumerate() {
            let m = mask_of(s);
            if m == 0 {
                continue;
            }
            let out = &mut outputs[s][..out_rows];
            let terms = &self.shape_terms[s];
            let flat = &self.shape_digits[s];
            let has_dig = columns != 0 && flat.has_any;
            let row_table = shape.row_table.map(|idx| row_tables[idx].as_slice());
            let constant = shape.constant;
            let eval_row = |row: usize| -> F128 {
                let mut val = if has_dig {
                    let base_val = |c: usize| -> F128 {
                        let b = match row_table {
                            Some(rt) => rt[source.bytecode_index(start + c)],
                            None => constant,
                        };
                        b + flat.eval(shape, &digits[c * columns..(c + 1) * columns])
                    };
                    if bound.len() == 1 {
                        let v0 = base_val(2 * row);
                        let v1 = base_val(2 * row + 1);
                        if v0 == v1 {
                            v0
                        } else {
                            bind_pair(v0, v1, r0)
                        }
                    } else {
                        let b = 4 * row;
                        bind_f128_4(
                            base_val(b),
                            base_val(b + 1),
                            base_val(b + 2),
                            base_val(b + 3),
                            r0,
                            r1,
                            r01,
                        )
                    }
                } else if let Some(rt) = row_table {
                    if bound.len() == 1 {
                        let i0 = source.bytecode_index(start + 2 * row);
                        let i1 = source.bytecode_index(start + 2 * row + 1);
                        if i0 == i1 {
                            rt[i0]
                        } else {
                            bind_pair(rt[i0], rt[i1], r0)
                        }
                    } else {
                        let b = start + 4 * row;
                        let i0 = source.bytecode_index(b);
                        let i1 = source.bytecode_index(b + 1);
                        let i2 = source.bytecode_index(b + 2);
                        let i3 = source.bytecode_index(b + 3);
                        if i0 == i1 && i0 == i2 && i0 == i3 {
                            rt[i0]
                        } else {
                            bind_f128_4(rt[i0], rt[i1], rt[i2], rt[i3], r0, r1, r01)
                        }
                    }
                } else {
                    constant
                };
                if shape.direct_trace {
                    for &(wi, _) in terms {
                        val += word_tiles[wi][row];
                    }
                } else if !terms.is_empty() {
                    let mut acc = F128Accumulator::default();
                    for &(wi, coeff) in terms {
                        acc.fmadd(word_tiles[wi][row], coeff);
                    }
                    val += acc.reduce();
                }
                val
            };
            if m == all_mask {
                for (row, dst) in out.iter_mut().enumerate() {
                    *dst = eval_row(row);
                }
            } else {
                let mut rem = m;
                while rem != 0 {
                    let row = rem.trailing_zeros() as usize;
                    out[row] = eval_row(row);
                    rem &= rem - 1;
                }
            }
        }
    }
}
