use super::super::{eq_bit, failure, FamilyMember, TensorClaim, Window};
use super::kernels::{bind_equality, column_dot, project_scaled, project_set, CycleTables};
use super::{Factor, Placement, Restriction, Term, TermKind, TerminalPlan, WindowId};
use crate::error::BinaryJoltVerifierError;
use crate::field::{add_product, dot};
use crate::points::{fill_family_equality_table, fold_high};
use crate::stages::reduce::ports::evaluate_deferred_ports;
use binary_jolt_arith::{LOG_SHEET_COLUMNS, SHEET_COLUMNS};
use jolt_field::{One, Zero, F128};
use std::ops::Range;

#[inline(always)]
fn span_scale(scale: Option<(WindowId, usize)>, claims: &[TensorClaim]) -> F128 {
    match scale {
        Some((id, span)) => match id.get(claims) {
            Window::PlacedEq(eq) => eq.span_scale(span),
            Window::Eq(_)
            | Window::Vertex(_)
            | Window::Table(_)
            | Window::AffineEq { .. }
            | Window::SharedEq(_)
            | Window::SharedTable(_) => F128::one(),
        },
        None => F128::one(),
    }
}

#[expect(
    clippy::indexing_slicing,
    reason = "the builder assigns every ID and bounds every range"
)]
impl TerminalPlan {
    pub(in super::super) fn evaluate(
        &self,
        member: &FamilyMember,
        cycle: &[F128],
        mut output: TerminalOutput<'_>,
    ) -> Result<F128, BinaryJoltVerifierError> {
        let mut scratch = Scratch::default();
        let mut cycle_tables = CycleTables::new(cycle);
        let mut sum = F128::zero();
        if self.parts.is_empty() {
            sum += self.evaluate_part(
                &member.claims,
                &member.gammas,
                cycle,
                &mut output,
                &mut scratch,
                &mut cycle_tables,
            )?;
        } else {
            for (range, plan) in &self.parts {
                sum += plan.evaluate_part(
                    &member.claims[range.clone()],
                    &member.gammas[range.clone()],
                    cycle,
                    &mut output,
                    &mut scratch,
                    &mut cycle_tables,
                )?;
            }
        }
        if !member.deferred_keccak.is_empty() {
            sum += evaluate_deferred_ports(
                &member.deferred_keccak,
                &member.deferred_gammas,
                cycle,
                &mut cycle_tables,
                &mut output,
                member.log_t,
                member.log_committed_sheets,
            )?;
        }
        Ok(sum)
    }

    fn evaluate_part(
        &self,
        claims: &[TensorClaim],
        gammas: &[F128],
        cycle: &[F128],
        output: &mut TerminalOutput<'_>,
        scratch: &mut Scratch,
        cycle_tables: &mut CycleTables,
    ) -> Result<F128, BinaryJoltVerifierError> {
        bind_plan(self, claims, cycle, cycle_tables, scratch)?;
        let mut sum = F128::zero();
        for read in &self.reads {
            let source = read.source.get(claims);
            let scale = gammas[read.source.claim]
                * scratch.selectors[read.placement.selector]
                * span_scale(read.scale, claims);
            if scale.is_zero() {
                continue;
            }
            for sheet in read.placement.sheets.clone() {
                let mut scale = scale;
                let mut factors = [&[][..]; LOG_SHEET_COLUMNS];
                let mut count = 0;
                let mut contracted = None;
                let mut storage = scratch.columns.iter_mut();
                for factor in &self.factors[read.factors.clone()] {
                    let values = match factor {
                        Factor::Equality(index) => {
                            let (row, columns) = bound_equality(self, &scratch.equalities, *index, sheet);
                            scale *= row;
                            columns
                        }
                        Factor::Affine(id, restriction) => {
                            let Window::AffineEq { point, constant } = id.get(claims) else {
                                return Err(failure("an affine factor needs an affine window"));
                            };
                            let (columns, tail) = point.split_at(restriction.columns);
                            let row = row_equality(tail, restriction, cycle, sheet);
                            if columns.is_empty() {
                                scale *= row + *constant;
                                continue;
                            }
                            let buffer = storage
                                .next()
                                .ok_or_else(|| failure("too many column factors"))?;
                            fill_family_equality_table(columns, Some(row), buffer)
                                .map_err(|error| failure(error.to_string()))?;
                            for value in buffer.iter_mut() {
                                *value += *constant;
                            }
                            buffer
                        }
                        Factor::Table(id, restriction) => {
                            let table: &[F128] = match id.get(claims) {
                                Window::Table(entries) => entries.as_slice(),
                                Window::SharedTable(t) if t.is_dense() => t.entries(),
                                Window::SharedTable(t) => {
                                    let buffer = storage
                                        .next()
                                        .ok_or_else(|| failure("too many column factors"))?;
                                    buffer.clear();
                                    buffer.resize(t.len(), F128::zero());
                                    let src = t.slice();
                                    buffer[t.offset()..t.offset() + src.len()].copy_from_slice(src);
                                    buffer.as_slice()
                                }
                                Window::Eq(_)
                                | Window::Vertex(_)
                                | Window::SharedEq(_)
                                | Window::PlacedEq(_)
                                | Window::AffineEq { .. } => &[][..],
                            };
                            if table.len() == 1 {
                                scale *= table[0];
                                continue;
                            }
                            let width = 1 << (restriction.columns + restriction.cycle.len());
                            let start = restriction.sheet_vertex(sheet) * width;
                            let table = &table[start..start + width];
                            if restriction.columns == 0 {
                                scale *= dot(table, cycle_tables.get(&restriction.cycle));
                                continue;
                            }
                            if restriction.cycle.is_empty() {
                                table
                            } else {
                                if (1 << restriction.columns) == read.placement.column.len()
                                    && source.omitted.is_empty()
                                {
                                    if let Some((columns, sheet_weight)) =
                                        output.block(&read.placement, sheet)
                                    {
                                        let row = cycle_tables
                                            .get(&restriction.cycle)
                                            .iter()
                                            .enumerate()
                                            .fold(F128::zero(), |sum, (index, &weight)| {
                                                let start = index << restriction.columns;
                                                let row = &table[start..start + columns.len()];
                                                add_product(sum, weight, dot(row, columns))
                                            });
                                        contracted = Some(row * sheet_weight);
                                        continue;
                                    }
                                }
                                let buffer = storage
                                    .next()
                                    .ok_or_else(|| failure("too many column factors"))?;
                                fold_high(table, cycle[restriction.cycle.clone()].iter(), buffer)
                            }
                        }
                    };
                    if values.len() > 1 {
                        factors[count] = values;
                        count += 1;
                    }
                }
                if scale.is_zero() {
                    continue;
                }
                if let Some(value) = contracted {
                    sum = add_product(sum, scale, value);
                } else {
                    output.add_columns(
                        &mut sum,
                        &read.placement,
                        sheet,
                        scale,
                        &factors[..count],
                        &source.omitted,
                        &mut scratch.partials,
                    );
                }
            }
        }
        for group in &self.groups {
            let terms = &self.terms[group.terms.clone()];
            let spans = &self.spans[group.spans.clone()];
            if let TerminalOutput::Weights(_) = output {
                for span in spans {
                    let scale = scratch.selectors[span.placement.selector]
                        * span_scale(span.scale, claims);
                    let width = 1 << span.prefix.columns;
                    let cycle_weights = cycle_tables.get(&span.prefix.cycle);
                    let len = width * cycle_weights.len();
                    for sheet in span.placement.sheets.clone() {
                        let (row, high) =
                            bound_equality(self, &scratch.equalities, span.equality, sheet);
                        let scale = scale * row;
                        let base = span.prefix.sheet_vertex(sheet) * len;
                        scratch.merge.clear();
                        scratch.merge.resize(width, F128::zero());
                        for term in terms {
                            let gamma = term.gamma(claims, gammas);
                            if term.kind == TermKind::Factored {
                                let (low, high) = term.factored_slices(claims);
                                let w0 = low.len();
                                for (hi, &hv) in high.iter().enumerate() {
                                    let gh = gamma * hv;
                                    let row_start = term.offset + hi * w0;
                                    for (lo, &lv) in low.iter().enumerate() {
                                        if let Some(local) = (row_start + lo)
                                            .checked_sub(base)
                                            .filter(|&local| local < len)
                                        {
                                            let weight =
                                                gh * cycle_weights[local >> span.prefix.columns];
                                            let column = &mut scratch.merge[local & (width - 1)];
                                            *column = add_product(*column, weight, lv);
                                        }
                                    }
                                }
                                continue;
                            }
                            let (local_offset, values) = term.slice(claims);
                            for (vertex, &value) in (term.offset + local_offset..).zip(values) {
                                if let Some(local) =
                                    vertex.checked_sub(base).filter(|&local| local < len)
                                {
                                    let weight =
                                        gamma * cycle_weights[local >> span.prefix.columns];
                                    let column = &mut scratch.merge[local & (width - 1)];
                                    *column = add_product(*column, weight, value);
                                }
                            }
                        }
                        output.add_columns(
                            &mut sum,
                            &span.placement,
                            sheet,
                            scale,
                            &[&scratch.merge, high],
                            &[],
                            &mut scratch.partials,
                        );
                    }
                }
                continue;
            }
            let prefix_len = 1usize << group.prefix_bits;
            if let [span] = spans {
                if span.placement.sheets.len() == 1
                    && span.prefix.columns == group.prefix_bits
                    && span.prefix.sheet.is_empty()
                {
                    let s_base = scratch.selectors[span.placement.selector]
                        * span_scale(span.scale, claims);
                    if !s_base.is_zero() {
                        let sheet = span.placement.sheets.start;
                        if let Some((columns, sheet_weight)) = output.block(&span.placement, sheet)
                        {
                            let (row, high) =
                                bound_equality(self, &scratch.equalities, span.equality, sheet);
                            let s = s_base * row * sheet_weight;
                            if !s.is_zero() {
                                let partial = if high.len() == 1 {
                                    dot_terms(terms, claims, gammas, &columns[..prefix_len])
                                } else if prefix_len <= 64 {
                                    let mut local = [F128::zero(); 64];
                                    let buf = &mut local[..prefix_len];
                                    project_set(high, columns, buf);
                                    dot_terms(terms, claims, gammas, buf)
                                } else {
                                    if scratch.partials.len() < prefix_len {
                                        scratch.partials.resize(prefix_len, F128::zero());
                                    }
                                    let buf = &mut scratch.partials[..prefix_len];
                                    project_set(high, columns, buf);
                                    dot_terms(terms, claims, gammas, buf)
                                };
                                sum = add_product(sum, s, partial);
                            }
                        }
                    }
                    continue;
                }
            }
            let all_no_sheet = spans.iter().all(|span| span.prefix.sheet.is_empty());
            if all_no_sheet && (spans.len() > 1 || prefix_len <= terms.len().saturating_mul(64)) {
                let mut bucket_starts = [usize::MAX; LOG_SHEET_COLUMNS + 1];
                let mut active_cols = [0usize; LOG_SHEET_COLUMNS + 1];
                let mut active_count = 0usize;
                scratch.proj.clear();
                for span in spans {
                    let s_base = scratch.selectors[span.placement.selector]
                        * span_scale(span.scale, claims);
                    if s_base.is_zero() {
                        continue;
                    }
                    let cols = span.prefix.columns;
                    let width = 1usize << cols;
                    for sheet in span.placement.sheets.clone() {
                        let Some((columns, sheet_weight)) = output.block(&span.placement, sheet)
                        else {
                            continue;
                        };
                        let (row, high) =
                            bound_equality(self, &scratch.equalities, span.equality, sheet);
                        let s = s_base * row * sheet_weight;
                        if s.is_zero() {
                            continue;
                        }
                        let (start, overwrite) = if bucket_starts[cols] == usize::MAX {
                            let start = scratch.proj.len();
                            bucket_starts[cols] = start;
                            active_cols[active_count] = cols;
                            active_count += 1;
                            if high.len() == 1 {
                                scratch.proj.extend(columns.iter().take(width).map(|&v| s * v));
                                continue;
                            }
                            scratch.proj.resize(start + width, F128::zero());
                            (start, true)
                        } else {
                            (bucket_starts[cols], false)
                        };
                        let dst = &mut scratch.proj[start..start + width];
                        if high.len() == 1 {
                            for (out, &val) in dst.iter_mut().zip(columns) {
                                *out = add_product(*out, s, val);
                            }
                        } else {
                            project_scaled(high, columns, s, dst, overwrite);
                        }
                    }
                }
                if active_count == 0 {
                    continue;
                }
                if active_count == 1 && active_cols[0] == group.prefix_bits {
                    let start = bucket_starts[active_cols[0]];
                    let combined = &scratch.proj[start..start + prefix_len];
                    sum += dot_terms(terms, claims, gammas, combined);
                    continue;
                }
                if terms.iter().all(|term| term.kind == TermKind::Unit)
                    && terms.len().saturating_mul(active_count) <= prefix_len / 2
                {
                    let mut partial = F128::zero();
                    for &cols in &active_cols[..active_count] {
                        let width = 1usize << cols;
                        let mask = width - 1;
                        let start = bucket_starts[cols];
                        let proj = &scratch.proj[start..start + width];
                        let cycle_weights = cycle_tables.get(&(0..group.prefix_bits - cols));
                        for term in terms {
                            let value =
                                cycle_weights[term.offset >> cols] * proj[term.offset & mask];
                            partial = add_product(partial, term.gamma(claims, gammas), value);
                        }
                    }
                    sum += partial;
                    continue;
                }
                if scratch.merge.len() < prefix_len {
                    scratch.merge.resize(prefix_len, F128::zero());
                }
                let merge = &mut scratch.merge[..prefix_len];
                for (bucket_idx, &cols) in active_cols[..active_count].iter().enumerate() {
                    let width = 1usize << cols;
                    let start = bucket_starts[cols];
                    let proj = &scratch.proj[start..start + width];
                    let cycle_weights = cycle_tables.get(&(0..group.prefix_bits - cols));
                    if bucket_idx == 0 {
                        if cycle_weights.len() == 1 {
                            merge.copy_from_slice(proj);
                        } else {
                            for (c, &cw) in cycle_weights.iter().enumerate() {
                                let dst = &mut merge[c << cols..(c + 1) << cols];
                                if cw.is_zero() {
                                    dst.fill(F128::zero());
                                } else {
                                    for (d, &p) in dst.iter_mut().zip(proj) {
                                        *d = cw * p;
                                    }
                                }
                            }
                        }
                    } else if cycle_weights.len() == 1 {
                        for (d, &p) in merge.iter_mut().zip(proj) {
                            *d += p;
                        }
                    } else {
                        for (c, &cw) in cycle_weights.iter().enumerate() {
                            if cw.is_zero() {
                                continue;
                            }
                            let dst = &mut merge[c << cols..(c + 1) << cols];
                            for (d, &p) in dst.iter_mut().zip(proj) {
                                *d = add_product(*d, cw, p);
                            }
                        }
                    }
                }
                sum += dot_terms(terms, claims, gammas, merge);
            } else if spans.len() > 1 || prefix_len <= terms.len().saturating_mul(64) {
                scratch.merge.clear();
                scratch.merge.resize(prefix_len, F128::zero());
                for span in spans {
                    let s_base = scratch.selectors[span.placement.selector]
                        * span_scale(span.scale, claims);
                    if s_base.is_zero() {
                        continue;
                    }
                    let width = 1 << span.prefix.columns;
                    let cycle_weights = cycle_tables.get(&span.prefix.cycle);
                    let len = width * cycle_weights.len();
                    for sheet in span.placement.sheets.clone() {
                        let Some((columns, sheet_weight)) = output.block(&span.placement, sheet)
                        else {
                            continue;
                        };
                        let (row, high) =
                            bound_equality(self, &scratch.equalities, span.equality, sheet);
                        let s = s_base * row * sheet_weight;
                        if s.is_zero() {
                            continue;
                        }
                        let base = span.prefix.sheet_vertex(sheet) * len;
                        let projection = if high.len() == 1 {
                            columns
                        } else {
                            if scratch.partials.len() < width {
                                scratch.partials.resize(width, F128::zero());
                            }
                            project_set(high, columns, &mut scratch.partials[..width]);
                            &scratch.partials[..width]
                        };
                        if cycle_weights.len() == 1 {
                            for (dst, &value) in
                                scratch.merge[base..base + width].iter_mut().zip(projection)
                            {
                                *dst = add_product(*dst, s, value);
                            }
                        } else {
                            for (c, &cw) in cycle_weights.iter().enumerate() {
                                let cs = s * cw;
                                if cs.is_zero() {
                                    continue;
                                }
                                let dst_start = base + (c << span.prefix.columns);
                                for (dst, &value) in scratch.merge[dst_start..dst_start + width]
                                    .iter_mut()
                                    .zip(projection)
                                {
                                    *dst = add_product(*dst, cs, value);
                                }
                            }
                        }
                    }
                }
                sum += dot_terms(terms, claims, gammas, &scratch.merge);
            } else {
                for span in spans {
                    let scale = scratch.selectors[span.placement.selector]
                        * span_scale(span.scale, claims);
                    if scale.is_zero() {
                        continue;
                    }
                    let width = 1 << span.prefix.columns;
                    let cycle_weights = cycle_tables.get(&span.prefix.cycle);
                    let len = width * cycle_weights.len();
                    for sheet in span.placement.sheets.clone() {
                        let Some((columns, sheet_weight)) = output.block(&span.placement, sheet)
                        else {
                            continue;
                        };
                        let (row, high) =
                            bound_equality(self, &scratch.equalities, span.equality, sheet);
                        let scale = scale * row * sheet_weight;
                        if scale.is_zero() {
                            continue;
                        }
                        let base = span.prefix.sheet_vertex(sheet) * len;
                        let projection = if high.len() == 1 {
                            columns
                        } else {
                            if scratch.partials.len() < width {
                                scratch.partials.resize(width, F128::zero());
                            }
                            project_set(high, columns, &mut scratch.partials[..width]);
                            &scratch.partials[..width]
                        };
                        let mut partial = F128::zero();
                        for term in terms {
                            if term.kind == TermKind::Factored {
                                let (low, high) = term.factored_slices(claims);
                                let w0 = low.len();
                                let mut term_val = F128::zero();
                                for (hi, &hv) in high.iter().enumerate() {
                                    let start = term.offset + hi * w0;
                                    let from = base.max(start);
                                    let end = (base + len).min(start + w0);
                                    if from >= end {
                                        continue;
                                    }
                                    let mut acc = F128::zero();
                                    let mut pos = from;
                                    while pos < end {
                                        let local = pos - base;
                                        let col = local & (width - 1);
                                        let take = (width - col).min(end - pos);
                                        let v_start = pos - start;
                                        let chunk = dot(
                                            &low[v_start..v_start + take],
                                            &projection[col..col + take],
                                        );
                                        acc = add_product(
                                            acc,
                                            cycle_weights[local >> span.prefix.columns],
                                            chunk,
                                        );
                                        pos += take;
                                    }
                                    term_val = add_product(term_val, hv, acc);
                                }
                                partial = add_product(partial, term.gamma(claims, gammas), term_val);
                                continue;
                            }
                            let (local_offset, values) = term.slice(claims);
                            let start = term.offset + local_offset;
                            if values.is_empty() {
                                continue;
                            }
                            let value = if let Some(local) = start
                                .checked_sub(base)
                                .filter(|&n| n < len && (n & (width - 1)) + values.len() <= width)
                            {
                                let offset = local & (width - 1);
                                let value = if term.kind != TermKind::Unit {
                                    dot(values, &projection[offset..offset + values.len()])
                                } else {
                                    projection[offset]
                                };
                                if cycle_weights.len() == 1 {
                                    value
                                } else {
                                    value * cycle_weights[local >> span.prefix.columns]
                                }
                            } else {
                                let from = base.max(start);
                                let end = (base + len).min(start + values.len());
                                if from >= end {
                                    continue;
                                }
                                let mut acc = F128::zero();
                                let mut pos = from;
                                while pos < end {
                                    let local = pos - base;
                                    let col = local & (width - 1);
                                    let take = (width - col).min(end - pos);
                                    let v_start = pos - start;
                                    let chunk = dot(
                                        &values[v_start..v_start + take],
                                        &projection[col..col + take],
                                    );
                                    let cw = cycle_weights[local >> span.prefix.columns];
                                    acc = add_product(acc, cw, chunk);
                                    pos += take;
                                }
                                acc
                            };
                            partial = add_product(partial, term.gamma(claims, gammas), value);
                        }
                        sum = add_product(sum, scale, partial);
                    }
                }
            }
        }
        Ok(sum)
    }
}

#[expect(
    clippy::indexing_slicing,
    reason = "term offsets and lengths are bounded by the group prefix length"
)]
#[inline]
fn dot_terms(terms: &[Term], claims: &[TensorClaim], gammas: &[F128], combined: &[F128]) -> F128 {
    let mut partial = F128::zero();
    for term in terms {
        let gamma = term.gamma(claims, gammas);
        let value = match term.kind {
            TermKind::Unit => combined[term.offset],
            TermKind::Table | TermKind::Scaled => {
                let (local_offset, values) = term.slice(claims);
                let start = term.offset + local_offset;
                dot(values, &combined[start..start + values.len()])
            }
            TermKind::Factored => {
                let (low, high) = term.factored_slices(claims);
                let w0 = low.len();
                let mut acc = F128::zero();
                for (hi, &hv) in high.iter().enumerate() {
                    let start = term.offset + hi * w0;
                    acc = add_product(acc, hv, dot(low, &combined[start..start + w0]));
                }
                acc
            }
        };
        partial = add_product(partial, gamma, value);
    }
    partial
}

#[expect(
    clippy::indexing_slicing,
    reason = "indicator checks that scaled and factored terms carry table windows at 0 and 1"
)]
impl Term {
    #[inline(always)]
    fn slice(self, claims: &[TensorClaim]) -> (usize, &[F128]) {
        static UNIT: [F128; 1] = [F128::from_raw(1)];
        if self.kind != TermKind::Unit {
            let id = WindowId {
                read: self.read,
                window: 0,
            };
            id.get(claims)
                .table_slice()
                .map_or((0, &[][..]), |(offset, slice, _)| (offset, slice))
        } else {
            (0, &UNIT)
        }
    }

    #[inline(always)]
    fn factored_slices(self, claims: &[TensorClaim]) -> (&[F128], &[F128]) {
        let low = WindowId {
            read: self.read,
            window: 0,
        }
        .get(claims)
        .table_slice()
        .map_or(&[][..], |(_, slice, _)| slice);
        let high = WindowId {
            read: self.read,
            window: 1,
        }
        .get(claims)
        .table_slice()
        .map_or(&[][..], |(_, slice, _)| slice);
        (low, high)
    }

    #[inline(always)]
    fn gamma(self, claims: &[TensorClaim], gammas: &[F128]) -> F128 {
        let base = gammas[self.read.claim];
        if self.kind == TermKind::Scaled {
            let id = WindowId {
                read: self.read,
                window: 1,
            };
            let scalar = id
                .get(claims)
                .table_slice()
                .and_then(|(_, slice, _)| slice.first().copied())
                .unwrap_or_default();
            base * scalar
        } else {
            base
        }
    }
}

#[expect(
    clippy::indexing_slicing,
    reason = "the plan checks window bounds before assigning their arena offsets"
)]
fn bind_plan(
    plan: &TerminalPlan,
    claims: &[TensorClaim],
    cycle: &[F128],
    cycle_tables: &mut CycleTables,
    scratch: &mut Scratch,
) -> Result<(), BinaryJoltVerifierError> {
    if scratch.equalities.len() < plan.equality_entries {
        scratch
            .equalities
            .resize(plan.equality_entries, F128::zero());
    }
    let equalities = &mut scratch.equalities[..plan.equality_entries];
    for eq in &plan.equalities {
        let point = match eq.source.get(claims) {
            Window::Eq(point) => point,
            Window::SharedEq(point) => point.as_ref(),
            Window::PlacedEq(placed) => placed
                .span_rect_and_point(eq.span)
                .ok_or_else(|| failure("fused span outside its geometry"))?
                .1,
            Window::Vertex(vertex) => {
                let split = &eq.restriction;
                let column_count = 1 << split.columns;
                let sheet_count = 1 << split.sheet.len();
                equalities[eq.offset..eq.offset + column_count + sheet_count].fill(F128::zero());
                equalities[eq.offset + (vertex.offset & (column_count - 1))] = F128::one();
                let value = cycle[split.cycle.clone()]
                    .iter()
                    .enumerate()
                    .map(|(index, &x)| {
                        eq_bit(vertex.offset >> (split.columns + index) & 1 == 1, x)
                    })
                    .product();
                let sheet = vertex.offset >> (split.columns + split.cycle.len());
                equalities[eq.offset + column_count + sheet] = value;
                continue;
            }
            Window::Table(_) | Window::SharedTable(_) | Window::AffineEq { .. } => {
                return Err(failure("an equality factor needs an equality window"));
            }
        };
        let (columns, tail) = point.split_at(eq.restriction.columns);
        let (row, sheets) = tail.split_at(eq.restriction.cycle.len());
        let mut row_val = F128::one();
        for (&p, &x) in row.iter().zip(&cycle[eq.restriction.cycle.clone()]) {
            row_val *= F128::one() + p + x;
        }
        let split = eq.offset + (1 << columns.len());
        let end = split + (1 << sheets.len());
        bind_equality(columns, F128::one(), &mut equalities[eq.offset..split]);
        bind_equality(sheets, row_val, &mut equalities[split..end]);
    }
    scratch.selectors.clear();
    scratch.selectors.reserve(plan.selectors.len());
    for &(first, row) in &plan.selectors {
        scratch
            .selectors
            .push(cycle_tables.eval_selector(cycle, first, row));
    }
    for span in &plan.spans {
        cycle_tables.ensure(&span.prefix.cycle, cycle);
    }
    for factor in &plan.factors {
        if let Factor::Table(_, restriction) = factor {
            cycle_tables.ensure(&restriction.cycle, cycle);
        }
    }
    Ok(())
}

#[expect(
    clippy::indexing_slicing,
    reason = "the builder assigns every equality index and arena offset"
)]
#[inline(always)]
fn bound_equality<'a>(
    plan: &TerminalPlan,
    equalities: &'a [F128],
    index: usize,
    sheet: usize,
) -> (F128, &'a [F128]) {
    let eq = &plan.equalities[index];
    let end = eq.offset + (1 << eq.restriction.columns);
    (
        equalities[end + eq.restriction.sheet_vertex(sheet)],
        &equalities[eq.offset..end],
    )
}

fn row_equality(point: &[F128], restriction: &Restriction, cycle: &[F128], sheet: usize) -> F128 {
    let x = cycle
        .get(restriction.cycle.clone())
        .unwrap_or_default()
        .iter()
        .copied()
        .chain(
            restriction
                .sheet
                .clone()
                .map(|bit| F128::from_raw(((sheet >> bit) & 1) as u128)),
        );
    point
        .iter()
        .zip(x)
        .map(|(&p, x)| F128::one() + p + x)
        .product()
}

#[derive(Default)]
struct Scratch {
    columns: [Vec<F128>; LOG_SHEET_COLUMNS],
    partials: Vec<F128>,
    merge: Vec<F128>,
    proj: Vec<F128>,
    equalities: Vec<F128>,
    selectors: Vec<F128>,
}

pub(in crate::stages::reduce) enum TerminalOutput<'a> {
    Weights(&'a mut [F128]),
    Trace(&'a [F128]),
    Growth {
        columns: &'a [F128],
        sheets: &'a [F128],
    },
}

impl TerminalOutput<'_> {
    #[inline]
    pub(in crate::stages::reduce) fn block_range(
        &self,
        column: &Range<usize>,
        sheet: usize,
    ) -> Option<(&[F128], F128)> {
        match self {
            Self::Weights(_) => None,
            Self::Trace(values) => {
                let base = sheet * SHEET_COLUMNS;
                Some((
                    values.get(base + column.start..base + column.end)?,
                    F128::one(),
                ))
            }
            Self::Growth { columns, sheets } => {
                Some((columns.get(column.clone())?, *sheets.get(sheet)?))
            }
        }
    }

    fn block(&self, placement: &Placement, sheet: usize) -> Option<(&[F128], F128)> {
        self.block_range(&placement.column, sheet)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the dot receives its bounded column factors and reusable scratch"
    )]
    fn add_columns(
        &mut self,
        sum: &mut F128,
        placement: &Placement,
        sheet: usize,
        scale: F128,
        factors: &[&[F128]],
        omitted: &[usize],
        partials: &mut Vec<F128>,
    ) {
        if let Self::Weights(weights) = self {
            let start = sheet * SHEET_COLUMNS + placement.column.start;
            let end = start + placement.column.len();
            if let Some(block) = weights.get_mut(start..end) {
                for (column, output) in block.iter_mut().enumerate() {
                    if !omitted.contains(&column) {
                        let mut index = column;
                        let mut weight = scale;
                        for factor in factors {
                            weight *= factor
                                .get(index & (factor.len() - 1))
                                .copied()
                                .unwrap_or_default();
                            index >>= factor.len().ilog2();
                        }
                        *output += weight;
                    }
                }
            }
        } else if let Some((columns, sheet_weight)) = self.block(placement, sheet) {
            let value = column_dot(columns, factors, omitted, partials);
            *sum = add_product(*sum, scale * sheet_weight, value);
        }
    }
}
