use super::super::{failure, PlacedEq, TensorClaim, TensorRead, Window, MAX_TABLE_VARIABLES};
use super::{
    Equality, Factor, Group, GroupSpan, Placement, Read, ReadId, Restriction, Term, TermKind,
    TerminalPlan, WindowId,
};
use crate::error::BinaryJoltVerifierError;
use binary_jolt_arith::family::segments::Rect;
use jolt_field::{One, Zero, F128};
use std::convert::Infallible;
use std::num::NonZeroUsize;
use std::sync::Arc;

#[derive(Clone, Copy)]
struct Slot<const N: usize> {
    key: [u64; N],
    index: Option<NonZeroUsize>,
}

// The builder interns verifier-owned geometry and point identities. Each index
// has at most one insertion per read or window, keeping the table half full.
#[derive(Default)]
struct Indices<const N: usize> {
    slots: Vec<Slot<N>>,
    len: usize,
}

#[expect(
    clippy::indexing_slicing,
    reason = "the probe index is masked by the power-of-two table length"
)]
impl<const N: usize> Indices<N> {
    fn with_capacity(entries: usize) -> Self {
        let capacity = (entries.saturating_mul(2)).next_power_of_two().max(2);
        Self {
            slots: vec![
                Slot {
                    key: [0; N],
                    index: None,
                };
                capacity
            ],
            len: 0,
        }
    }

    fn intern(&mut self, key: [u64; N], next: usize) -> (usize, bool) {
        match self.try_intern(key, next, || Ok::<_, Infallible>(())) {
            Ok(entry) => entry,
            Err(never) => match never {},
        }
    }

    fn probe(&self, key: [u64; N]) -> usize {
        let mut hash = 0u64;
        for value in key {
            hash = (hash.rotate_left(17) ^ value).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
        let mask = self.slots.len() - 1;
        let mut probe = (hash ^ (hash >> 32)) as usize & mask;
        while self.slots[probe].index.is_some() && self.slots[probe].key != key {
            probe = (probe + 1) & mask;
        }
        probe
    }

    fn try_intern<E>(
        &mut self,
        key: [u64; N],
        next: usize,
        check: impl FnOnce() -> Result<(), E>,
    ) -> Result<(usize, bool), E> {
        let mut probe = 0;
        if !self.slots.is_empty() {
            probe = self.probe(key);
            if let Some(index) = self.slots[probe].index {
                return Ok((index.get() - 1, false));
            }
        }
        check()?;
        if self.len == self.slots.len() / 2 {
            let capacity = (self.slots.len() * 2).max(2);
            let old = std::mem::replace(
                &mut self.slots,
                vec![
                    Slot {
                        key: [0; N],
                        index: None
                    };
                    capacity
                ],
            );
            for slot in old {
                if slot.index.is_some() {
                    let index = self.probe(slot.key);
                    self.slots[index] = slot;
                }
            }
            probe = self.probe(key);
        }
        self.slots[probe] = Slot {
            key,
            index: NonZeroUsize::new(next + 1),
        };
        self.len += 1;
        Ok((next, true))
    }
}

// Each input links to the next read of its group in claim order. The plan
// writes each group's range once by following these links.
struct GroupInput<'a> {
    first: usize,
    last: usize,
    len: usize,
    point: RecordPoint<'a>,
    prefix: usize,
}

struct GroupedRead {
    source: ReadId,
    vertex: usize,
    kind: TermKind,
    next: Option<NonZeroUsize>,
}

struct EqValueTable {
    slots: Vec<Option<(u64, usize)>>,
    len: usize,
}

#[expect(
    clippy::indexing_slicing,
    reason = "probe index is masked by power-of-two slot length"
)]
impl EqValueTable {
    fn new() -> Self {
        Self {
            slots: Vec::new(),
            len: 0,
        }
    }

    fn hash(point: &[F128], columns: usize, row_start: usize) -> u64 {
        let len = point.len();
        let mut h = (len as u64).wrapping_mul(0x517c_c1b7_2722_0a95)
            ^ ((columns as u64) << 32)
            ^ (row_start as u64);
        if let Some(&first) = point.first() {
            let r = first.to_raw();
            h = (h.rotate_left(17) ^ (r as u64) ^ ((r >> 64) as u64))
                .wrapping_mul(0x517c_c1b7_2722_0a95);
            if len > 1 {
                let r = point[len - 1].to_raw();
                h = (h.rotate_left(17) ^ (r as u64) ^ ((r >> 64) as u64))
                    .wrapping_mul(0x517c_c1b7_2722_0a95);
                if len > 2 {
                    let r = point[len / 2].to_raw();
                    h = (h.rotate_left(17) ^ (r as u64) ^ ((r >> 64) as u64))
                        .wrapping_mul(0x517c_c1b7_2722_0a95);
                }
            }
        }
        h
    }

    fn find(
        &self,
        hash: u64,
        point: &[F128],
        restriction: &Restriction,
        equalities: &[Equality],
        claims: &[TensorClaim],
    ) -> Option<usize> {
        if self.slots.is_empty() {
            return None;
        }
        let mask = self.slots.len() - 1;
        let mut probe = (hash ^ (hash >> 32)) as usize & mask;
        while let Some((stored_hash, eq_idx)) = self.slots[probe] {
            if stored_hash == hash {
                let eq = &equalities[eq_idx];
                if eq.restriction == *restriction {
                    if let Window::Eq(existing) = eq.source.get(claims) {
                        if existing.as_slice() == point {
                            return Some(eq_idx);
                        }
                    }
                }
            }
            probe = (probe + 1) & mask;
        }
        None
    }

    fn insert(&mut self, hash: u64, eq_idx: usize) {
        if self.len * 2 >= self.slots.len() {
            let cap = (self.slots.len() * 2).max(16);
            let old = std::mem::replace(&mut self.slots, vec![None; cap]);
            let mask = cap - 1;
            for entry in old.into_iter().flatten() {
                let mut p = (entry.0 ^ (entry.0 >> 32)) as usize & mask;
                while self.slots[p].is_some() {
                    p = (p + 1) & mask;
                }
                self.slots[p] = Some(entry);
            }
        }
        let mask = self.slots.len() - 1;
        let mut probe = (hash ^ (hash >> 32)) as usize & mask;
        while self.slots[probe].is_some() {
            probe = (probe + 1) & mask;
        }
        self.slots[probe] = Some((hash, eq_idx));
        self.len += 1;
    }
}

fn fold_trailing_boolean(
    mut rect: Rect,
    windows: &[Window],
    omitted_empty: bool,
    allow_eq_values: bool,
) -> (Rect, usize) {
    let mut len = windows.len();
    while len > 0 {
        let Some(last) = windows.get(len - 1) else {
            break;
        };
        let (vars, value) = match last {
            Window::Vertex(v) if v.width <= 63 => (v.width, v.offset as u64),
            Window::Eq(bits) if allow_eq_values && bits.len() <= 63 => {
                let mut v = 0u64;
                let mut ok = true;
                for (bit, &x) in bits.iter().enumerate() {
                    if x == F128::one() {
                        v |= 1u64 << bit;
                    } else if !x.is_zero() {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    break;
                }
                (bits.len(), v)
            }
            Window::Vertex(_)
            | Window::Eq(_)
            | Window::Table(_)
            | Window::AffineEq { .. }
            | Window::SharedEq(_)
            | Window::PlacedEq(_)
            | Window::SharedTable(_) => break,
        };
        if vars == 0 {
            len -= 1;
            continue;
        }
        let log_rows = rect.log_rows as usize;
        if vars <= log_rows {
            let new_log_rows = log_rows - vars;
            rect.log_rows = new_log_rows as u32;
            rect.row |= value << new_log_rows;
            len -= 1;
        } else if omitted_empty {
            let col_bits = vars - log_rows;
            let log_cols = rect.log_columns as usize;
            if col_bits > log_cols {
                break;
            }
            let new_log_cols = log_cols - col_bits;
            let col_val = (value & ((1u64 << col_bits) - 1)) as usize;
            let row_val = value >> col_bits;
            rect.log_columns = new_log_cols as u32;
            rect.column |= col_val << new_log_cols;
            rect.log_rows = 0;
            rect.row |= row_val;
            len -= 1;
        } else {
            break;
        }
    }
    (rect, len)
}

struct Builder {
    plan: TerminalPlan,
    selectors: Indices<2>,
    shared: Indices<2>,
    vertices: Indices<2>,
    eq_values: EqValueTable,
    allow_value_opt: bool,
}

impl Builder {
    fn placement(&mut self, rect: Rect, log_t: usize) -> Placement {
        let height = rect.log_rows as usize;
        let key = (height.min(log_t), rect.row >> height.min(log_t));
        // The selector depends only on fixed cycle bits, not the rectangle's sheet.
        let key = (key.0, key.1 & ((1 << (log_t - key.0)) - 1));
        let (selector, added) = self
            .selectors
            .intern([key.0 as u64, key.1], self.plan.selectors.len());
        if added {
            self.plan.selectors.push(key);
        }
        let log_sheets = height.saturating_sub(log_t);
        let sheet = (rect.row >> log_t) as usize;
        Placement {
            column: rect.column..rect.column + (1 << rect.log_columns),
            sheets: sheet..sheet + (1 << log_sheets),
            selector,
        }
    }

    fn equality(
        &mut self,
        source: WindowId,
        restriction: Restriction,
        shared: Option<RecordPoint<'_>>,
        span: usize,
        claims: &[TensorClaim],
    ) -> usize {
        let next = self.plan.equalities.len();
        let (index, added) = if let Some(point) = shared {
            // Rank spans share a backing point but use different prefix lengths.
            let coords = point.coords(span);
            let meta = (coords.len() as u64)
                | ((restriction.columns as u64) << 16)
                | (((restriction.cycle.start + restriction.sheet.start) as u64) << 32);
            self.shared.intern([coords.as_ptr() as u64, meta], next)
        } else if let Window::Vertex(v) = source.get(claims) {
            let meta = (v.width as u64)
                | ((restriction.columns as u64) << 16)
                | (((restriction.cycle.start + restriction.sheet.start) as u64) << 32);
            self.vertices.intern([v.offset as u64, meta], next)
        } else if self.allow_value_opt {
            if let Window::Eq(point) = source.get(claims) {
                let row_start = restriction.cycle.start + restriction.sheet.start;
                let hash = EqValueTable::hash(point, restriction.columns, row_start);
                if let Some(existing) = self.eq_values.find(
                    hash,
                    point,
                    &restriction,
                    &self.plan.equalities,
                    claims,
                ) {
                    return existing;
                }
                self.eq_values.insert(hash, next);
            }
            (next, true)
        } else {
            (next, true)
        };
        if added {
            let plan = &mut self.plan;
            let offset = plan.equality_entries;
            plan.equality_entries += (1 << restriction.columns) + (1 << restriction.sheet.len());
            plan.equalities.push(Equality {
                source,
                restriction,
                offset,
                span,
            });
        }
        index
    }

    fn read(&mut self, source: ReadId, read: &TensorRead, log_t: usize, claims: &[TensorClaim]) {
        if let Some((Window::PlacedEq(eq), prefix)) = read
            .windows
            .split_last()
            .filter(|(last, _)| matches!(last, Window::PlacedEq(eq) if eq.is_fused()))
        {
            let last_id = WindowId {
                read: source,
                window: prefix.len(),
            };
            for span in 0..eq.span_count() {
                let Some((rect, coords)) = eq.span_rect_and_point(span) else {
                    continue;
                };
                let columns = rect.log_columns as usize;
                let placement = self.placement(rect, log_t);
                let start = self.plan.factors.len();
                let mut shift = 0;
                for (window, factor) in prefix.iter().enumerate() {
                    let id = WindowId {
                        read: source,
                        window,
                    };
                    let variables = factor.variables();
                    let restriction = Restriction::new(columns, shift, variables, log_t);
                    let factor = match factor {
                        Window::Eq(_) | Window::Vertex(_) => {
                            Factor::Equality(self.equality(id, restriction, None, 0, claims))
                        }
                        Window::SharedEq(point) => Factor::Equality(self.equality(
                            id,
                            restriction,
                            Some(RecordPoint::Shared(point)),
                            0,
                            claims,
                        )),
                        Window::PlacedEq(eq) => Factor::Equality(self.equality(
                            id,
                            restriction,
                            Some(RecordPoint::Placed(eq)),
                            0,
                            claims,
                        )),
                        Window::AffineEq { .. } => Factor::Affine(id, restriction),
                        Window::Table(_) | Window::SharedTable(_) => Factor::Table(id, restriction),
                    };
                    self.plan.factors.push(factor);
                    shift += variables;
                }
                let restriction = Restriction::new(columns, shift, coords.len(), log_t);
                let eq_factor = Factor::Equality(self.equality(
                    last_id,
                    restriction,
                    Some(RecordPoint::Placed(eq)),
                    span,
                    claims,
                ));
                self.plan.factors.push(eq_factor);
                self.plan.reads.push(Read {
                    source,
                    placement,
                    factors: start..self.plan.factors.len(),
                    scale: Some((last_id, span)),
                });
            }
            return;
        }
        let (rect, active_windows) = fold_trailing_boolean(
            read.rect,
            &read.windows,
            read.omitted.is_empty(),
            self.allow_value_opt,
        );
        let columns = rect.log_columns as usize;
        let placement = self.placement(rect, log_t);
        let start = self.plan.factors.len();
        let mut shift = 0;
        for (window, factor) in read.windows.iter().take(active_windows).enumerate() {
            let id = WindowId {
                read: source,
                window,
            };
            let variables = factor.variables();
            let restriction = Restriction::new(columns, shift, variables, log_t);
            let factor = match factor {
                Window::Eq(_) | Window::Vertex(_) => {
                    Factor::Equality(self.equality(id, restriction, None, 0, claims))
                }
                Window::SharedEq(point) => Factor::Equality(self.equality(
                    id,
                    restriction,
                    Some(RecordPoint::Shared(point)),
                    0,
                    claims,
                )),
                Window::PlacedEq(eq) => Factor::Equality(self.equality(
                    id,
                    restriction,
                    Some(RecordPoint::Placed(eq)),
                    0,
                    claims,
                )),
                Window::AffineEq { .. } => Factor::Affine(id, restriction),
                Window::Table(_) | Window::SharedTable(_) => Factor::Table(id, restriction),
            };
            self.plan.factors.push(factor);
            shift += variables;
        }
        self.plan.reads.push(Read {
            source,
            placement,
            factors: start..self.plan.factors.len(),
            scale: None,
        });
    }
}

#[derive(Clone, Copy)]
enum RecordPoint<'a> {
    Shared(&'a Arc<Vec<F128>>),
    Placed(&'a PlacedEq),
}

impl<'a> RecordPoint<'a> {
    fn coords(self, span: usize) -> &'a [F128] {
        match self {
            Self::Shared(point) => point,
            Self::Placed(eq) => eq
                .span_rect_and_point(span)
                .map_or_else(|| eq.point(), |(_, point)| point),
        }
    }
}

// The prefix is a table at a Boolean vertex. All terms with the same rectangle
// and record restriction can use the same projection of the opened columns.
struct Indicator<'a> {
    point: RecordPoint<'a>,
    prefix: usize,
    vertex: usize,
    kind: TermKind,
}

fn indicator(read: &TensorRead) -> Option<Indicator<'_>> {
    let (record, prefix) = read.windows.split_last()?;
    let point = match record {
        Window::SharedEq(point) => RecordPoint::Shared(point),
        Window::PlacedEq(eq)
            if eq.geometry.segments.get(eq.segment_index())?.0 == read.rect =>
        {
            RecordPoint::Placed(eq)
        }
        Window::Eq(_)
        | Window::Vertex(_)
        | Window::Table(_)
        | Window::AffineEq { .. }
        | Window::PlacedEq(_)
        | Window::SharedTable(_) => return None,
    };
    if !read.omitted.is_empty() {
        return None;
    }
    if let [Window::Vertex(vertex)] = prefix {
        return (vertex.width != 0 && vertex.width <= MAX_TABLE_VARIABLES).then_some(Indicator {
            point,
            prefix: vertex.width,
            vertex: vertex.offset,
            kind: TermKind::Unit,
        });
    }
    if let [low, high] = prefix {
        if let (Some((0, low_slice, low_len)), Some((0, high_slice, high_len))) =
            (low.table_slice(), high.table_slice())
        {
            if low_slice.len() == low_len
                && high_slice.len() == high_len
                && low_len.is_power_of_two()
                && high_len > 1
                && high_len.is_power_of_two()
            {
                let prefix_bits = (low_len.ilog2() + high_len.ilog2()) as usize;
                if prefix_bits <= MAX_TABLE_VARIABLES {
                    return Some(Indicator {
                        point,
                        prefix: prefix_bits,
                        vertex: 0,
                        kind: TermKind::Factored,
                    });
                }
            }
        }
    }
    let (table_len, select, scaled) = match prefix {
        [Window::Eq(select)] if !select.is_empty() => (None, select.as_slice(), false),
        [table, Window::Eq(select)] => (Some(table.table_slice()?.2), select.as_slice(), false),
        [table] => (Some(table.table_slice()?.2), &[][..], false),
        [table, scale] if scale.table_slice().is_some_and(|(_, _, len)| len == 1) => {
            (Some(table.table_slice()?.2), &[][..], true)
        }
        [table, scale, Window::Eq(select)]
            if scale.table_slice().is_some_and(|(_, _, len)| len == 1) =>
        {
            (Some(table.table_slice()?.2), select.as_slice(), true)
        }
        _ => return None,
    };
    let entries = table_len.unwrap_or(1);
    if !entries.is_power_of_two() {
        return None;
    }
    let width = entries.ilog2() as usize;
    let prefix = width + select.len();
    if prefix > MAX_TABLE_VARIABLES {
        return None;
    }
    let mut offset = 0;
    for (bit, &value) in select.iter().enumerate() {
        if value == F128::one() {
            offset |= 1 << (bit + width);
        } else if !value.is_zero() {
            return None;
        }
    }
    let kind = if table_len.is_none() {
        TermKind::Unit
    } else if scaled {
        TermKind::Scaled
    } else {
        TermKind::Table
    };
    Some(Indicator {
        point,
        prefix,
        vertex: offset,
        kind,
    })
}

#[expect(
    clippy::indexing_slicing,
    reason = "the builder assigns every ID and bounds every range"
)]
impl TerminalPlan {
    #[inline(never)]
    pub(crate) fn new(
        claims: &[TensorClaim],
        log_t: usize,
        log_sheets: usize,
    ) -> Result<Self, BinaryJoltVerifierError> {
        Self::compile(claims, log_t, log_sheets, false)
    }

    #[inline(never)]
    pub(crate) fn new_instance(
        claims: &[TensorClaim],
        log_t: usize,
        log_sheets: usize,
    ) -> Result<Self, BinaryJoltVerifierError> {
        Self::compile(claims, log_t, log_sheets, true)
    }

    fn compile(
        claims: &[TensorClaim],
        log_t: usize,
        log_sheets: usize,
        allow_value_opt: bool,
    ) -> Result<Self, BinaryJoltVerifierError> {
        let total_reads: usize = claims.iter().map(|entry| entry.reads.len()).sum();
        let mut ordinary = Vec::new();
        let mut ordinary_reads = 0usize;
        let mut factors = 0usize;
        let mut equality_count = 0usize;
        let mut span_count_total = 0usize;
        let mut placed = None;
        let mut segments: Vec<Option<usize>> = Vec::new();
        let mut fallback = Indices::default();
        let mut groups: Vec<GroupInput<'_>> = Vec::new();
        let mut grouped = Vec::<GroupedRead>::with_capacity(total_reads);
        let log_rows = log_t + log_sheets;
        for (claim, entry) in claims.iter().enumerate() {
            if entry.reads.is_empty() {
                return Err(failure("a tensor claim has no linear reads"));
            }
            for (read, tensor) in entry.reads.iter().enumerate() {
                let source = ReadId { claim, read };
                let Some(Indicator {
                    point,
                    prefix,
                    vertex,
                    kind,
                }) = indicator(tensor)
                else {
                    tensor.check(log_rows)?;
                    ordinary.push(source);
                    let spans = match tensor.windows.last() {
                        Some(Window::PlacedEq(eq)) if eq.is_fused() => eq.span_count(),
                        _ => 1,
                    };
                    ordinary_reads += spans;
                    factors += tensor.windows.len() * spans;
                    equality_count += tensor
                        .windows
                        .iter()
                        .filter(|window| matches!(window, Window::Eq(_) | Window::Vertex(_)))
                        .count()
                        * spans;
                    continue;
                };
                let rect = tensor.rect;
                let next = groups.len();
                let (group, added) = match point {
                    RecordPoint::Placed(eq) => {
                        let same_geometry =
                            placed.is_some_and(|last| Arc::ptr_eq(last, &eq.geometry));
                        let matching_group = same_geometry
                            .then(|| segments[eq.segment_index()])
                            .flatten()
                            .filter(|&group| {
                                matches!(
                                    groups[group].point,
                                    RecordPoint::Placed(prev) if prev.is_fused() == eq.is_fused()
                                )
                            });
                        if let Some(group) = matching_group {
                            (group, false)
                        } else {
                            tensor.check(log_rows)?;
                            if !same_geometry {
                                placed = Some(&eq.geometry);
                                segments.clear();
                                segments.resize(eq.geometry.segments.len(), None);
                            }
                            segments[eq.segment_index()] = Some(next);
                            (next, true)
                        }
                    }
                    RecordPoint::Shared(point) => fallback.try_intern(
                        [
                            Arc::as_ptr(point) as u64,
                            rect.column as u64,
                            rect.row,
                            (u64::from(rect.log_columns) << 32) | u64::from(rect.log_rows),
                        ],
                        next,
                        || tensor.check(log_rows),
                    )?,
                };
                let index = grouped.len();
                if added {
                    span_count_total += match point {
                        RecordPoint::Placed(eq) if eq.is_fused() => eq.span_count(),
                        RecordPoint::Shared(_) | RecordPoint::Placed(_) => 1,
                    };
                    groups.push(GroupInput {
                        first: index,
                        last: index,
                        len: 1,
                        point,
                        prefix,
                    });
                } else {
                    let group = &mut groups[group];
                    if prefix != group.prefix {
                        tensor.check(log_rows)?;
                    }
                    grouped[group.last].next = NonZeroUsize::new(index + 1);
                    group.last = index;
                    group.len += 1;
                }
                grouped.push(GroupedRead {
                    source,
                    vertex,
                    kind,
                    next: None,
                });
            }
        }

        let sel_cap = (ordinary_reads + span_count_total).clamp(4, 256);
        let shared_cap = (groups.len().saturating_mul(2) + ordinary_reads).clamp(4, 256);
        let mut builder = Builder {
            plan: Self {
                parts: Vec::new(),
                reads: Vec::with_capacity(ordinary_reads),
                factors: Vec::with_capacity(factors),
                equalities: Vec::with_capacity(
                    if allow_value_opt {
                        (equality_count / 4).max(16)
                    } else {
                        equality_count
                    } + span_count_total.min(256),
                ),
                equality_entries: 0,
                selectors: Vec::with_capacity(sel_cap),
                spans: Vec::with_capacity(span_count_total),
                groups: Vec::with_capacity(groups.len()),
                terms: Vec::with_capacity(grouped.len()),
            },
            selectors: Indices::with_capacity(sel_cap),
            shared: Indices::with_capacity(shared_cap),
            vertices: Indices::default(),
            eq_values: EqValueTable::new(),
            allow_value_opt,
        };
        for source in ordinary {
            builder.read(source, source.get(claims), log_t, claims);
        }
        for group in groups {
            let source = grouped[group.first].source;
            let tensor = source.get(claims);
            let start = builder.plan.terms.len();
            let mut input = &grouped[group.first];
            loop {
                builder.plan.terms.push(Term {
                    read: input.source,
                    offset: input.vertex,
                    kind: input.kind,
                });
                let Some(next) = input.next else {
                    break;
                };
                input = &grouped[next.get() - 1];
            }
            let last_id = WindowId {
                read: source,
                window: tensor.windows.len() - 1,
            };
            let span_start = builder.plan.spans.len();
            match group.point {
                RecordPoint::Placed(eq) if eq.is_fused() => {
                    for span in 0..eq.span_count() {
                        let Some((rect, coords)) = eq.span_rect_and_point(span) else {
                            return Err(failure("fused span outside its geometry"));
                        };
                        let columns = rect.log_columns as usize;
                        let equality = builder.equality(
                            last_id,
                            Restriction::new(columns, group.prefix, coords.len(), log_t),
                            Some(RecordPoint::Placed(eq)),
                            span,
                            claims,
                        );
                        let placement = builder.placement(rect, log_t);
                        builder.plan.spans.push(GroupSpan {
                            placement,
                            prefix: Restriction::new(columns, 0, group.prefix, log_t),
                            equality,
                            scale: Some((last_id, span)),
                        });
                    }
                }
                point @ (RecordPoint::Shared(_) | RecordPoint::Placed(_)) => {
                    let rect = tensor.rect;
                    let columns = rect.log_columns as usize;
                    let equality = builder.equality(
                        last_id,
                        Restriction::new(columns, group.prefix, point.coords(0).len(), log_t),
                        Some(point),
                        0,
                        claims,
                    );
                    let placement = builder.placement(rect, log_t);
                    builder.plan.spans.push(GroupSpan {
                        placement,
                        prefix: Restriction::new(columns, 0, group.prefix, log_t),
                        equality,
                        scale: None,
                    });
                }
            }
            builder.plan.groups.push(Group {
                prefix_bits: group.prefix,
                spans: span_start..builder.plan.spans.len(),
                terms: start..start + group.len,
            });
        }
        Ok(builder.plan)
    }
}
