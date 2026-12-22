//! The port member's ordered columns, flattened products and degree bounds.

use super::direction::WordForm;
use super::family::{CyclePoint, Functional, Pointer, PortError, PortFamily, Selector};
use super::members::{PortColumn, PortMember};
use super::reads::{PortShape, ReadPlan};
use crate::bitz::bridge::ports::PortView;
use crate::field::add_product;
use crate::stages::link::pointer::{MirrorSink, MirrorSource};
use crate::stages::link::record::{
    ColumnScope, ProductTerm, RecordCheck, RecordCheckError, RecordGeometry, RecordRelation,
};
use jolt_field::{One, Zero, F128};
use std::num::{NonZeroU16, NonZeroUsize};
use std::ops::Range;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Coefficient {
    One,
    VirtualFold,
    Mu,
    MuPrime,
    Eta(usize),
    Mirror { pointer: Pointer, chunk: usize },
    MirrorConstant(Pointer),
    StraddleClass,
    StraddleAddress,
    Link { term: usize, lift: Option<u64> },
}

impl Coefficient {
    pub(super) fn mirror(pointer: Pointer, source: MirrorSource) -> Self {
        match source {
            MirrorSource::Chunk(chunk) => Self::Mirror { pointer, chunk },
            MirrorSource::Constant => Self::MirrorConstant(pointer),
            MirrorSource::One => Self::One,
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Product {
    Single(Coefficient, Range<usize>),
    Run(usize),
}

#[derive(Debug, PartialEq, Eq)]
struct ProductRun {
    coefficient: Coefficient,
    prefix: Range<usize>,
    protected: Option<Range<usize>>,
    port: usize,
    chunks: usize,
    paths: usize,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct MemberPlan {
    pub(super) relation: RecordRelation,
    pub(super) slots: usize,
    pub(super) columns: Vec<PortColumn>,
    pub(super) degrees: Arc<[usize]>,
    record_degree: usize,
    pub(super) openings: Vec<Option<NonZeroUsize>>,
    scopes: Vec<(ColumnScope, Range<u8>)>,
    factors: Vec<usize>,
    terms: Vec<Product>,
    runs: Vec<ProductRun>,
    heads: Vec<Vec<usize>>,
    head_matrices: Vec<Vec<[[Option<usize>; 2]; 2]>>,
    term_count: usize,
}

impl MemberPlan {
    pub(super) fn degrees_for(&self, records: usize) -> Arc<[usize]> {
        if self.degrees.len() == self.slots + records {
            return Arc::clone(&self.degrees);
        }
        let mut out = Vec::with_capacity(self.slots + records);
        out.extend_from_slice(self.degrees.get(..self.slots).unwrap_or_default());
        out.resize(self.slots + records, self.record_degree);
        out.into()
    }

    pub(super) fn compact_term_count(&self) -> usize {
        self.terms.len() - self.runs.len()
            + self
                .runs
                .iter()
                .map(|run| 1 + usize::from(run.protected.is_some()))
                .sum::<usize>()
    }

    pub(super) fn compact_coefficients(&self) -> impl Iterator<Item = Coefficient> + '_ {
        self.terms.iter().flat_map(|term| match term {
            Product::Single(coefficient, _) => [Some(*coefficient), None].into_iter().flatten(),
            Product::Run(index) => {
                let run = self.runs.get(*index);
                let first = run.map(|run| run.coefficient);
                let second = run.and_then(|run| run.protected.is_some().then_some(Coefficient::Mu));
                [first, second].into_iter().flatten()
            }
        })
    }

    /// Evaluates the member expression using 2x2 carry-matrix DP for every
    /// `ProductRun` head instead of expanding all carry paths.
    pub(super) fn evaluate_compact(
        &self,
        values: &[F128],
        coefficients: &[F128],
    ) -> Result<F128, RecordCheckError> {
        let value_at = |column: usize| -> Result<F128, RecordCheckError> {
            values.get(column).copied().ok_or(RecordCheckError::Column {
                column,
                columns: values.len(),
            })
        };
        let mut port_heads = Vec::with_capacity(self.head_matrices.len());
        for matrices in &self.head_matrices {
            if matrices.is_empty() {
                port_heads.push(F128::zero());
                continue;
            }
            let mut state = [F128::one(), F128::zero()];
            for entries in matrices {
                let mut next = [F128::zero(); 2];
                for (input, row) in state.into_iter().zip(*entries) {
                    if input.is_zero() {
                        continue;
                    }
                    for (output, entry) in next.iter_mut().zip(row) {
                        if let Some(column) = entry {
                            *output = add_product(*output, input, value_at(column)?);
                        }
                    }
                }
                state = next;
            }
            port_heads.push(state[0]);
        }
        let mut coeffs = coefficients.iter().copied();
        let mut sum = F128::zero();
        for term in &self.terms {
            match term {
                Product::Single(_, range) => {
                    let mut product = coeffs.next().ok_or_else(|| RecordCheckError::Terms {
                        expected: self.compact_term_count(),
                        actual: coefficients.len(),
                    })?;
                    let factors = self
                        .factors
                        .get(range.clone())
                        .ok_or(RecordCheckError::Size)?;
                    for &column in factors {
                        product *= value_at(column)?;
                    }
                    sum += product;
                }
                Product::Run(index) => {
                    let run = self.runs.get(*index).ok_or(RecordCheckError::Size)?;
                    let head_val = port_heads
                        .get(run.port)
                        .copied()
                        .ok_or(RecordCheckError::Size)?;
                    let mut prefix_val = coeffs.next().ok_or_else(|| RecordCheckError::Terms {
                        expected: self.compact_term_count(),
                        actual: coefficients.len(),
                    })?;
                    for &column in self
                        .factors
                        .get(run.prefix.clone())
                        .ok_or(RecordCheckError::Size)?
                    {
                        prefix_val *= value_at(column)?;
                    }
                    if let Some(protected) = &run.protected {
                        let mut prot_val =
                            coeffs.next().ok_or_else(|| RecordCheckError::Terms {
                                expected: self.compact_term_count(),
                                actual: coefficients.len(),
                            })?;
                        for &column in self
                            .factors
                            .get(protected.clone())
                            .ok_or(RecordCheckError::Size)?
                        {
                            prot_val *= value_at(column)?;
                        }
                        prefix_val += prot_val;
                    }
                    sum = add_product(sum, prefix_val, head_val);
                }
            }
        }
        Ok(sum)
    }

    pub(super) fn products(
        &self,
    ) -> impl Iterator<Item = (Coefficient, (&[usize], &[usize]))> + Clone {
        self.expand(false)
    }

    fn expand(
        &self,
        degrees_only: bool,
    ) -> impl Iterator<Item = (Coefficient, (&[usize], &[usize]))> + Clone {
        self.terms.iter().flat_map(move |term| {
            let (single, run) = match term {
                Product::Single(coefficient, range) => (Some((*coefficient, range)), None),
                Product::Run(run) => (None, self.runs.get(*run)),
            };
            let protected = usize::from(run.is_some_and(|run| run.protected.is_some()));
            // All paths have exactly one read from each chunk, with the same
            // scope. One path per prefix suffices for the degree calculation.
            let paths = if degrees_only {
                1
            } else {
                run.map_or(1, |run| run.paths)
            };
            (0..(paths << protected)).filter_map(move |i| {
                if let Some((coefficient, range)) = single {
                    return Some((coefficient, (self.factors.get(range.clone())?, &[][..])));
                }
                let run = run?;
                let (coefficient, prefix) = if i & protected == 0 {
                    (run.coefficient, &run.prefix)
                } else {
                    (Coefficient::Mu, run.protected.as_ref()?)
                };
                let offset = (i >> protected) * run.chunks;
                let tail = self.heads.get(run.port)?.get(offset..offset + run.chunks)?;
                Some((coefficient, (self.factors.get(prefix.clone())?, tail)))
            })
        })
    }

    pub(super) fn bind(
        self,
        family: &PortFamily,
        point: &[F128],
        mut coefficient: impl FnMut(Coefficient) -> Result<F128, PortError>,
    ) -> Result<PortMember, PortError> {
        let terms = self
            .products()
            .map(|(recipe, (prefix, suffix))| {
                Ok(ProductTerm {
                    coefficient: coefficient(recipe)?,
                    factors: prefix.iter().chain(suffix).copied().collect(),
                })
            })
            .collect::<Result<_, PortError>>()?;
        let (scopes, lanes) = self
            .scopes
            .into_iter()
            .map(|(scope, slots)| (scope, usize::from(slots.start)..usize::from(slots.end)))
            .unzip();
        let geometry = RecordGeometry::new(family.records, self.slots)?;
        Ok(PortMember {
            check: RecordCheck::with_slots(self.relation, geometry, scopes, lanes, terms)?,
            columns: self.columns,
            point: point.to_vec(),
            selector: family.selector.clone(),
            trace: None,
        })
    }
}

/// The fixed column ranges of a family. Member columns retain first-use order.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct ColumnLayout {
    pub(super) count: usize,
    bases: Vec<(usize, usize, usize)>,
    cycle: usize,
    cycle_chunks: usize,
    flags: usize,
    pushed: usize,
    words: Vec<WordForm>,
}

impl ColumnLayout {
    const CARRY_DIGITS: usize = 33;
    const CHUNK: usize = 4 + 2 * Self::CARRY_DIGITS;

    pub(super) fn new(family: &PortFamily, ports: &[Arc<PortShape>]) -> Self {
        let words = family.word_functionals();
        let masks = 1 + (1 << family.lane_bits());
        let flags = words.len() + 4 + masks;
        let pushed = flags + family.lowering.flags();
        let cycle = pushed + PortView::ALL.len() * family.bases.len();
        let cycle_chunks = family.cycle.chunks().len();
        let mut count = cycle + 5 * cycle_chunks + 2;
        let bases = ports
            .iter()
            .map(|port| {
                let start = count;
                let chunks = start + port.head.count();
                let padding = chunks + port.chunks * Self::CHUNK;
                count = padding + 1;
                (start, chunks, padding)
            })
            .collect();
        Self {
            count,
            bases,
            cycle,
            cycle_chunks,
            flags,
            pushed,
            words,
        }
    }

    #[inline(always)]
    pub(super) fn slot(&self, column: &PortColumn) -> Option<usize> {
        let word_end = self.words.len();
        match column {
            PortColumn::Equality => Some(word_end),
            PortColumn::Tile { .. } => Some(word_end + 1),
            PortColumn::JointTile { .. } => Some(word_end + 2),
            PortColumn::TraceWeight => Some(word_end + 3),
            PortColumn::Mask { words } => Some(word_end + 4 + words),
            PortColumn::Pushed { port, view } => {
                Some(self.pushed + PortView::ALL.len() * port + view.index())
            }
            PortColumn::Read(key) => self.read_slot(key),
        }
    }

    #[inline(always)]
    pub(super) fn read_slot(&self, key: &Functional) -> Option<usize> {
        use super::straddle::{StraddlePoint, StraddleRead};
        let chunk_slot = |port, chunk, offset| {
            let &(_, start, _) = self.bases.get(port)?;
            Some(start + Self::CHUNK * chunk + offset)
        };
        match key {
            Functional::Word(form) => self.words.iter().position(|word| word == form),
            Functional::Flag(flag) => Some(self.flags + flag),
            Functional::Head { port, entry } => Some(self.bases.get(*port)?.0 + entry),
            Functional::Carry {
                port,
                chunk,
                kind,
                addend,
            } => {
                // Bound addends are below 32. The byte address uses the last
                // index if its one addend for this digit is at least 32.
                chunk_slot(
                    *port,
                    *chunk,
                    4 + *kind as usize * Self::CARRY_DIGITS + (*addend).min(32),
                )
            }
            Functional::Address { port, chunk, delta } => {
                chunk_slot(*port, *chunk, usize::from(*delta))
            }
            Functional::Direct { port, chunk } => chunk_slot(*port, *chunk, 2),
            Functional::Mirror { port, chunk } => chunk_slot(*port, *chunk, 3),
            Functional::Padding { port } => Some(self.bases.get(*port)?.2),
            Functional::Cycle { point, chunk } => {
                Some(self.cycle + *point as usize * self.cycle_chunks + chunk)
            }
            Functional::Straddle(read) => Some(
                self.cycle
                    + match read {
                        StraddleRead::Cycle {
                            point: StraddlePoint::Link,
                            chunk,
                        } => 3 * self.cycle_chunks + chunk,
                        StraddleRead::Mirror { chunk } => 4 * self.cycle_chunks + chunk,
                        StraddleRead::Padding => 5 * self.cycle_chunks,
                        StraddleRead::Base => 5 * self.cycle_chunks + 1,
                    },
            ),
        }
    }
}

pub(super) struct Builder<'a> {
    family: &'a PortFamily,
    lanes: usize,
    reads: &'a ReadPlan,
    columns: Vec<PortColumn>,
    indices: Vec<Option<NonZeroU16>>,
    openings: Vec<Option<NonZeroUsize>>,
    scopes: Vec<(ColumnScope, Range<u8>)>,
    factors: Vec<usize>,
    terms: Vec<Product>,
    runs: Vec<ProductRun>,
    heads: Vec<Vec<usize>>,
    head_matrices: Vec<Vec<[[Option<usize>; 2]; 2]>>,
    cycle_factors: [Option<Range<usize>>; 3],
    #[cfg(test)]
    legacy: bool,
}

impl<'a> Builder<'a> {
    pub(super) fn new(family: &'a PortFamily, reads: &'a ReadPlan) -> Self {
        Self {
            family,
            lanes: family.lane_bits(),
            reads,
            indices: vec![None; reads.columns.count],
            openings: Vec::new(),
            columns: Vec::new(),
            scopes: Vec::new(),
            factors: Vec::new(),
            terms: Vec::new(),
            runs: Vec::new(),
            heads: vec![Vec::new(); reads.ports.len()],
            head_matrices: vec![Vec::new(); reads.ports.len()],
            cycle_factors: [None, None, None],
            #[cfg(test)]
            legacy: reads.legacy,
        }
    }

    #[inline(always)]
    pub(super) fn column(&mut self, column: PortColumn) -> usize {
        let slot = self.reads.columns.slot(&column);
        self.insert_column(&column, slot)
    }

    #[inline(always)]
    fn insert_column(&mut self, column: &PortColumn, slot: Option<usize>) -> usize {
        #[cfg(test)]
        if self.legacy {
            if let Some(index) = self.columns.iter().position(|key| key == column) {
                return index;
            }
            let next = self.columns.len();
            self.push_column(*column, slot.and_then(|slot| NonZeroUsize::new(slot + 1)));
            return next;
        }
        let next = self.columns.len();
        if let Some(index) = slot.and_then(|slot| self.indices.get_mut(slot)) {
            if let Some(previous) = *index {
                return usize::from(previous.get()) - 1;
            }
            if let Ok(number) = u16::try_from(next + 1) {
                *index = NonZeroU16::new(number);
            } else {
                // Wider plans retain first-use order beyond the compact index.
                let limit = usize::from(u16::MAX);
                if let Some(offset) = self
                    .columns
                    .get(limit..)
                    .and_then(|tail| tail.iter().position(|c| c == column))
                {
                    return limit + offset;
                }
            }
        }
        self.push_column(*column, slot.and_then(|slot| NonZeroUsize::new(slot + 1)));
        next
    }

    #[inline(always)]
    fn push_column(&mut self, column: PortColumn, slot: Option<NonZeroUsize>) {
        if matches!(column, PortColumn::Read(_)) {
            self.openings.push(slot);
        }
        let lanes = 0..self.lanes as u8;
        let scope = match column {
            PortColumn::Mask { .. } => (ColumnScope::Slot, lanes),
            PortColumn::Pushed { .. } | PortColumn::Read(Functional::Word(_)) => {
                (ColumnScope::Record, lanes)
            }
            PortColumn::Read(Functional::Head { port, entry }) => self
                .reads
                .port(port)
                .map_or((ColumnScope::Call, 0..0), |shape| {
                    Self::head_scope(shape, entry)
                }),
            PortColumn::Equality
            | PortColumn::Tile { .. }
            | PortColumn::TraceWeight
            | PortColumn::JointTile { .. }
            | PortColumn::Read(_) => (ColumnScope::Call, 0..0),
        };
        self.scopes.push(scope);
        self.columns.push(column);
    }

    fn head_scope(shape: &PortShape, entry: usize) -> (ColumnScope, Range<u8>) {
        let lanes = shape
            .entries
            .get(entry)
            .and_then(|kept| shape.lanes.get(kept.chunk))
            .cloned()
            .unwrap_or(0..0);
        if lanes.is_empty() {
            (ColumnScope::Call, 0..0)
        } else {
            (ColumnScope::Record, lanes)
        }
    }

    fn push_heads(&mut self, port: usize, base: usize, shape: &PortShape, entries: &[usize]) {
        for &entry in entries {
            #[cfg(test)]
            if self.legacy {
                let _ = self.column(PortColumn::Read(Functional::Head { port, entry }));
                continue;
            }
            self.openings.push(NonZeroUsize::new(base + entry + 1));
            self.scopes.push(Self::head_scope(shape, entry));
            self.columns
                .push(PortColumn::Read(Functional::Head { port, entry }));
        }
    }

    pub(super) fn selector(&self, flavour: usize) -> PortColumn {
        match &self.family.selector {
            Selector::Flags => PortColumn::Read(Functional::Flag(flavour)),
            Selector::Tiles(tiles) => PortColumn::Tile {
                class: tiles.class(),
            },
        }
    }

    pub(super) fn reserve_terms(&mut self, terms: usize, factors: usize) {
        self.terms.reserve(terms);
        self.factors.reserve(factors);
    }

    pub(super) fn reserve_columns(&mut self, columns: usize, openings: usize) {
        self.columns.reserve(columns);
        self.scopes.reserve(columns);
        self.openings.reserve(openings);
    }

    pub(super) fn term(&mut self, coefficient: Coefficient, factors: &[PortColumn]) {
        let start = self.factors.len();
        for &factor in factors {
            let index = self.column(factor);
            self.factors.push(index);
        }
        self.terms
            .push(Product::Single(coefficient, start..self.factors.len()));
    }

    pub(super) fn indexed<const N: usize>(
        &mut self,
        coefficient: Coefficient,
        head: &[usize; N],
        tail: &[usize],
    ) {
        let start = self.factors.len();
        self.factors.extend(head);
        self.factors.extend_from_slice(tail);
        self.terms
            .push(Product::Single(coefficient, start..self.factors.len()));
    }

    fn cycle_prefix(&mut self, point: CyclePoint) {
        let cached = self
            .cycle_factors
            .get(point as usize)
            .and_then(Clone::clone);
        if let Some(cached) = cached {
            self.factors.extend_from_within(cached);
        } else {
            let start = self.factors.len();
            for chunk in 0..self.family.cycle.chunks().len() {
                let key = PortColumn::Read(Functional::Cycle { point, chunk });
                let index = self.column(key);
                self.factors.push(index);
            }
            if let Some(cache) = self.cycle_factors.get_mut(point as usize) {
                *cache = Some(start..self.factors.len());
            }
        }
    }

    pub(super) fn head_terms(
        &mut self,
        port: usize,
        (coefficient, prefix, cycle): (Coefficient, &[PortColumn], CyclePoint),
        protected: Option<CyclePoint>,
    ) -> Result<(), PortError> {
        let shape = self.reads.port(port)?;
        if shape.product_count == 0 {
            return Ok(());
        }
        let start = self.factors.len();
        for &key in prefix {
            let index = self.column(key);
            self.factors.push(index);
        }
        let public = start..self.factors.len();
        self.cycle_prefix(cycle);
        let prefix = start..self.factors.len();
        let (base, _, _) = self
            .reads
            .columns
            .bases
            .get(port)
            .copied()
            .ok_or(PortError::Geometry("a head column outside its ports"))?;
        let mut mapped = self
            .heads
            .get_mut(port)
            .map(std::mem::take)
            .ok_or(PortError::Geometry("a head column outside its ports"))?;
        let prepare = mapped.is_empty();
        let first_start = self.columns.len();
        let split = shape.chunks;
        if prepare {
            let count = shape.head_order.len();
            self.columns.reserve(count);
            self.scopes.reserve(count);
            self.openings.reserve(count);
            self.push_heads(
                port,
                base,
                shape,
                shape.head_order.get(..split).unwrap_or_default(),
            );
        }
        let protected = protected.map(|cycle| {
            let start = self.factors.len();
            self.factors.extend_from_within(public);
            self.cycle_prefix(cycle);
            start..self.factors.len()
        });
        if prepare {
            // The optional protection cycle inserts its columns after the
            // first path, before the other head entries are first used.
            let rest_start = self.columns.len() - split;
            self.push_heads(
                port,
                base,
                shape,
                shape.head_order.get(split..).unwrap_or_default(),
            );
            #[cfg(test)]
            if self.legacy {
                mapped.extend(shape.products.iter().filter_map(|&ordinal| {
                    let &entry = shape.head_order.get(ordinal)?;
                    let key = PortColumn::Read(Functional::Head { port, entry });
                    self.columns.iter().position(|column| column == &key)
                }));
            }
            if mapped.is_empty() {
                mapped.extend(shape.products.iter().map(|&ordinal| {
                    let start = if ordinal < split {
                        first_start
                    } else {
                        rest_start
                    };
                    start + ordinal
                }));
            }
            let mut entry_to_col = vec![None; shape.head.count()];
            for (ordinal, &entry) in shape.head_order.iter().enumerate() {
                let col = {
                    #[cfg(test)]
                    if self.legacy {
                        let key = PortColumn::Read(Functional::Head { port, entry });
                        self.columns.iter().position(|column| column == &key)
                    } else {
                        Some(if ordinal < split {
                            first_start + ordinal
                        } else {
                            rest_start + ordinal
                        })
                    }
                    #[cfg(not(test))]
                    {
                        Some(if ordinal < split {
                            first_start + ordinal
                        } else {
                            rest_start + ordinal
                        })
                    }
                };
                if let Some(slot) = entry_to_col.get_mut(entry) {
                    *slot = col;
                }
            }
            let matrices = shape
                .head
                .matrices_entries()
                .map(|entries| {
                    entries.map(|row| {
                        row.map(|entry| entry.and_then(|e| entry_to_col.get(e).copied().flatten()))
                    })
                })
                .collect();
            if let Some(slot) = self.head_matrices.get_mut(port) {
                *slot = matrices;
            }
        }
        self.terms.push(Product::Run(self.runs.len()));
        self.runs.push(ProductRun {
            coefficient,
            prefix,
            protected,
            port,
            chunks: shape.chunks,
            paths: shape.product_count,
        });
        if let Some(head) = self.heads.get_mut(port) {
            *head = mapped;
        }
        Ok(())
    }

    pub(super) fn finish(
        self,
        relation: RecordRelation,
        lanes: bool,
    ) -> Result<MemberPlan, PortError> {
        let slots = if lanes { self.family.lane_bits() } else { 0 };
        let geometry = RecordGeometry::new(self.family.records.max(1), slots)?;
        let mut plan = MemberPlan {
            relation,
            slots,
            columns: self.columns,
            openings: self.openings,
            scopes: self.scopes,
            factors: self.factors,
            term_count: self.terms.len() - self.runs.len()
                + self
                    .runs
                    .iter()
                    .map(|run| run.paths * (1 + usize::from(run.protected.is_some())))
                    .sum::<usize>(),
            terms: self.terms,
            runs: self.runs,
            heads: self.heads,
            head_matrices: self.head_matrices,
            degrees: Arc::default(),
            record_degree: 1,
        };
        if slots == 0 {
            for (_, lanes) in &mut plan.scopes {
                *lanes = 0..0;
            }
        }
        let mut computed = RecordCheck::scoped_degrees(
            geometry,
            &plan.scopes,
            plan.expand(true).map(|(_, factors)| factors),
        );
        plan.record_degree = computed.get(slots).copied().unwrap_or(1);
        computed.truncate(slots + self.family.records);
        plan.degrees = computed.into();
        Ok(plan)
    }
}

pub(super) fn words(forms: Vec<WordForm>) -> impl Iterator<Item = PortColumn> {
    forms
        .into_iter()
        .map(|form| PortColumn::Read(Functional::Word(form)))
}

pub(super) struct MirrorBuilder<'a, 'b, F> {
    pub(super) builder: &'a mut Builder<'b>,
    pub(super) pointer: Pointer,
    pub(super) selector: F,
}

impl<U, F: Fn(&mut Builder<'_>, U) -> usize> MirrorSink<U> for MirrorBuilder<'_, '_, F> {
    #[inline(always)]
    fn product<const N: usize>(&mut self, source: MirrorSource, factors: [usize; N]) {
        self.builder
            .indexed(Coefficient::mirror(self.pointer, source), &factors, &[]);
    }

    #[inline(always)]
    fn used(&mut self, source: MirrorSource, [a, b]: [usize; 2], monomial: U) {
        let selector = (self.selector)(self.builder, monomial);
        self.product(source, [a, b, selector]);
    }
}
