//! A family's member tables in the family's own variables: lanes
//! `0..ν` then records `ν..ν+m_P`. Each distinct table is built once, the
//! record-indexed ones in one pass over the records, and an equality as two
//! half tables. The equalities at one record point share their record
//! weights and their high half.

mod factored;
mod scalar;
mod symbolic;

use super::engine::{FactorInput, PortFamilyEngine};
use super::pointer::PointerTable;
use super::weights::FactoredPortWeights;
use super::{port, port_error, PortProver, PortRecord, PortWitness};
use crate::stages::hosted::device::{PortTableSpec, SymbolicPortFamily};
use crate::stages::link::RecordPrepareError;
use binary_jolt_arith::BitLinearMap;
use binary_jolt_kernels::link::{FamilyFactor, FamilyMember, FamilyShape, ProductTerm};
use binary_jolt_kernels::round::eq::eq_table;
use binary_jolt_verifier::bitz::bridge::ports::PortView;
use binary_jolt_verifier::points::equality_table;
use binary_jolt_verifier::stages::reduce::ports::{
    ClassId, Functional, Pointer, PortColumn, PortError, PortMember, PortReads, Selector,
    TileTable, WordForm,
};
use jolt_field::{One, Zero, F128};
use jolt_utils::unsafe_allocate_zero_vec;
use rayon::prelude::*;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::sync::Arc;

/// Records per task of the record pass, and of the masked lane products.
const RECORDS_PER_TASK: usize = 512;

/// One distinct table of a family. Members that agree on all of these read
/// the same table.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct TableKey {
    pub(super) column: PortColumn,
    /// The reading member's lane bits, for a column whose value reads the
    /// member's row index; zero otherwise.
    pub(super) slots: usize,
    /// The lane variables the column varies in, `start..end`.
    pub(super) lanes: (usize, usize),
    records: bool,
    /// The member's point, for an equality or a joint tile.
    point: Vec<u128>,
}

impl TableKey {
    fn of(member: &PortMember) -> Vec<Self> {
        let check = member.check();
        let geometry = check.geometry();
        let slots = geometry.slots();
        (member.columns().iter().enumerate())
            .map(|(index, &column)| {
                let lanes: Vec<_> = (0..slots).filter(|&r| check.depends(index, r)).collect();
                let lanes = match (lanes.first(), lanes.last()) {
                    (Some(&first), Some(&last)) => (first, last + 1),
                    _ => (0, 0),
                };
                let pointed = matches!(column, PortColumn::Equality | PortColumn::JointTile { .. });
                let indexed = matches!(column, PortColumn::Pushed { .. });
                Self {
                    column,
                    slots: if indexed { slots } else { 0 },
                    lanes,
                    records: (slots..geometry.rounds()).any(|r| check.depends(index, r)),
                    point: if pointed {
                        member.point().iter().map(|value| value.to_raw()).collect()
                    } else {
                        Vec::new()
                    },
                }
            })
            .collect()
    }

    /// A table for a sent field no member opens, at its first functional. A
    /// word or head entry read may vary over the lanes; any other read is
    /// the same at every lane.
    fn sent(functional: Functional, lanes: usize) -> Self {
        let width = match functional {
            Functional::Word(_) | Functional::Head { .. } => lanes,
            _ => 0,
        };
        Self {
            column: PortColumn::Read(functional),
            slots: 0,
            lanes: (0, width),
            records: true,
            point: Vec::new(),
        }
    }

    pub(super) fn lane_range(&self) -> Range<usize> {
        self.lanes.0..self.lanes.1
    }

    pub(super) fn width(&self) -> usize {
        self.lanes.1 - self.lanes.0
    }

    /// The member lane of local lane `index`.
    pub(super) fn lane(&self, index: usize) -> usize {
        index << self.lanes.0
    }

    /// Each local lane cell with its member lane.
    fn cells<'s>(&self, lanes: &'s mut [F128]) -> impl Iterator<Item = (usize, &'s mut F128)> {
        let shift = self.lanes.0;
        (lanes.iter_mut().enumerate()).map(move |(index, cell)| (index << shift, cell))
    }
}

/// How one record fills a table's lanes.
enum Cell<'a> {
    Tile(Option<(&'a TileTable, ClassId)>),
    Mask(usize),
    Pushed(usize, PortView),
    Flag(usize),
    Word(WordForm),
    Pointer {
        pointer: Pointer,
        table: PointerTable,
    },
}

/// A record table's rows from the first record of the range it is filled
/// over.
struct Part<'r, 'a> {
    cell: &'r Cell<'a>,
    key: &'r TableKey,
    rows: &'r mut [F128],
}

/// A family's distinct tables, their members' views and the table of each
/// read functional.
pub struct FamilyTables {
    pub provers: Vec<PortProver>,
    /// For each functional a member opens or a sent field reads, a table
    /// whose endpoint is its value at the family endpoint `(ℓ*, g*)`: the
    /// widest in lanes.
    pub opened: BTreeMap<Functional, usize>,
    /// Semantic source and lane window of each shared family table in index order.
    pub tables: Vec<PortTableSpec>,
}

/// Device-only symbolic lowering of one occupied port family without tensor
/// expansion or dense witness materialization.
pub struct SymbolicFamilyTables {
    /// Shared symbolic family backing every member's `SymbolicPortSpec`.
    pub family: Arc<SymbolicPortFamily>,
    /// Widest-lane family table index for each opened or sent functional.
    pub opened: BTreeMap<Functional, usize>,
    /// Semantic source and lane window of each logical family table (`0..all_keys.len()`).
    pub tables: Vec<PortTableSpec>,
}

impl PortWitness<'_> {
    /// One prover per member over the family's shared tables, which also
    /// hold a table for each sent field no member opens. The tables live in
    /// the family's lane variables, so some member must have as many lane
    /// bits as the family; `FamilyKernel::build` rejects a set without one.
    pub fn family(&self, members: &[&PortMember]) -> Result<FamilyTables, RecordPrepareError> {
        self.family_inner(members, None)
    }

    /// Like [`Self::family`], preserving virtual `PortColumn::Pushed` weights in
    /// factored `O(2^{m/2})` `FamilyFactor` form when `factored` is supplied.
    pub fn family_with_factored(
        &self,
        members: &[&PortMember],
        factored: Option<&FactoredPortWeights>,
    ) -> Result<FamilyTables, RecordPrepareError> {
        self.family_inner(members, factored)
    }

    /// Device-only symbolic lowering of `members` before tensor expansion and
    /// dense `Tile`/`Read` construction. Emits one logical `Pushed` per key,
    /// one implicit `Tile`, one `Read` per `(functional, window)` key, unexpanded
    /// `RecordProductNode` DAGs, and ungrouped term coefficients in `O(1)` host
    /// work and memory with respect to `T` and `live`.
    pub fn family_symbolic(
        &self,
        members: &[&PortMember],
        live: usize,
    ) -> Result<SymbolicFamilyTables, RecordPrepareError> {
        self.family_symbolic_inner(members, live)
    }

    pub(super) fn collect_keys(
        &self,
        members: &[&PortMember],
    ) -> Result<(Vec<Vec<TableKey>>, Vec<TableKey>), RecordPrepareError> {
        let lanes = self.family.lane_bits();
        let keys: Vec<_> = members.iter().map(|member| TableKey::of(member)).collect();
        let read: BTreeSet<Functional> = (keys.iter().flatten())
            .filter_map(|key| match key.column {
                PortColumn::Read(functional) => Some(functional),
                _ => None,
            })
            .collect();
        let reads = PortReads::compile(
            self.family,
            self.points,
            &vec![F128::zero(); lanes],
            self.mirror,
        );
        let sent: Vec<_> = (self.family.fields(&reads.map_err(port)?).map_err(port)?)
            .into_iter()
            .filter(|field| !field.iter().any(|functional| read.contains(functional)))
            .filter_map(|field| field.first().map(|&first| TableKey::sent(first, lanes)))
            .collect();
        Ok((keys, sent))
    }

    fn family_inner(
        &self,
        members: &[&PortMember],
        factored: Option<&FactoredPortWeights>,
    ) -> Result<FamilyTables, RecordPrepareError> {
        let _span = tracing::info_span!("mext.record_check.setup.kernel").entered();
        let lanes = self.family.lane_bits();
        let (keys, sent) = self.collect_keys(members)?;
        let all_keys: Vec<&TableKey> = (keys.iter().flatten().chain(&sent))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        if let Some(weights) = factored {
            if weights.geometry() != (self.family.lowering.ports(), lanes, self.family.records) {
                return Err(port_error(
                    "factored port weights disagree with family geometry",
                ));
            }
        }
        let use_factored = factored.filter(|_| self.family.lowering.straddle_family().is_none());
        let (normal_keys, pushed_keys): (Vec<&TableKey>, Vec<&TableKey>) = match use_factored {
            Some(_) => all_keys
                .iter()
                .copied()
                .partition(|key| !matches!(key.column, PortColumn::Pushed { .. })),
            None => (all_keys, Vec::new()),
        };
        let distinct_normal: BTreeMap<&TableKey, usize> = normal_keys
            .iter()
            .enumerate()
            .map(|(index, &key)| (key, index))
            .collect();
        let live = self.live();
        let (mut factors, mut tables) = self.build(&normal_keys, Some(live), factored)?;
        let mut table_specs: Vec<PortTableSpec> = normal_keys
            .iter()
            .map(|key| PortTableSpec {
                column: key.column,
                lane_start: key.lanes.0,
                lane_end: key.lanes.1,
            })
            .collect();
        let mut pushed_tables: BTreeMap<&TableKey, Vec<usize>> = BTreeMap::new();
        if let Some(weights) = use_factored {
            let mut eq_cache: BTreeMap<(usize, usize, Vec<u128>), usize> = BTreeMap::new();
            let mut zero_table: Option<usize> = None;
            for &key in &pushed_keys {
                let expanded = self.build_factored_pushed(
                    key,
                    weights,
                    &mut factors,
                    &mut tables,
                    &mut eq_cache,
                    &mut zero_table,
                )?;
                while table_specs.len() < tables.len() {
                    table_specs.push(PortTableSpec {
                        column: key.column,
                        lane_start: key.lanes.0,
                        lane_end: key.lanes.1,
                    });
                }
                let _ = pushed_tables.insert(key, expanded);
            }
        }
        let views = (members.iter().zip(&keys))
            .map(|(member, keys)| {
                let offset = (lanes.checked_sub(member.check().geometry().slots()))
                    .ok_or_else(|| port_error("a member wider than its family's lanes"))?;
                let mut columns = Vec::with_capacity(keys.len());
                let mut expansions: Vec<Vec<usize>> = Vec::with_capacity(keys.len());
                let mut extra = Vec::new();
                for (local, key) in keys.iter().enumerate() {
                    if let Some(&table) = distinct_normal.get(key) {
                        columns.push(table);
                        expansions.push(vec![local]);
                    } else if let Some(expanded) = pushed_tables.get(key) {
                        let first = *expanded
                            .first()
                            .ok_or_else(|| port_error("empty factored pushed expansion"))?;
                        columns.push(first);
                        let mut locs = Vec::with_capacity(expanded.len());
                        locs.push(local);
                        for &table in &expanded[1..] {
                            let idx = keys.len() + extra.len();
                            extra.push(table);
                            locs.push(idx);
                        }
                        expansions.push(locs);
                    } else {
                        return Err(port_error("missing port table key"));
                    }
                }
                columns.extend(extra);
                let mut expanded_terms = Vec::new();
                for term in terms(member) {
                    let mut partials = vec![Vec::with_capacity(term.factors.len())];
                    for &col in &term.factors {
                        let choices = expansions
                            .get(col)
                            .ok_or_else(|| port_error("term factor out of bounds"))?;
                        let mut next = Vec::with_capacity(partials.len() * choices.len());
                        for prefix in &partials {
                            for &choice in choices {
                                let mut row = prefix.clone();
                                row.push(choice);
                                next.push(row);
                            }
                        }
                        partials = next;
                    }
                    for factors in partials {
                        expanded_terms.push(ProductTerm {
                            coefficient: term.coefficient,
                            factors,
                        });
                    }
                }
                Ok(FamilyMember {
                    offset,
                    columns,
                    terms: expanded_terms,
                })
            })
            .collect::<Result<Vec<_>, RecordPrepareError>>()?;
        let shape = FamilyShape {
            lanes,
            records: self.family.records,
            live,
        };
        let kernels = PortFamilyEngine::build_inputs(shape, factors, tables, views)?;
        let mut opened = BTreeMap::new();
        for (key, &table) in &distinct_normal {
            if let PortColumn::Read(functional) = key.column {
                let entry = opened.entry(functional).or_insert((key.width(), table));
                if key.width() > entry.0 {
                    *entry = (key.width(), table);
                }
            }
        }
        Ok(FamilyTables {
            provers: (members.iter().zip(kernels))
                .map(|(member, kernel)| PortProver::with_kernel(member, kernel))
                .collect(),
            opened: (opened.into_iter())
                .map(|(functional, (_, table))| (functional, table))
                .collect(),
            tables: table_specs,
        })
    }

    /// The tables of `member` in column order, rows `ℓ + 2^slots g`.
    #[cfg(test)]
    pub fn tables(&self, member: &PortMember) -> Result<Vec<Vec<F128>>, RecordPrepareError> {
        let keys = TableKey::of(member);
        let (factors, tables) = self.build(&keys.iter().collect::<Vec<_>>(), None, None)?;
        let geometry = member.check().geometry();
        let offset = self.family.lane_bits() - geometry.slots();
        Ok((tables.iter())
            .map(|table| {
                (0..1usize << geometry.rounds())
                    .map(|row| {
                        (table.iter()).fold(F128::one(), |value, &factor| {
                            let factor = &factors[factor];
                            let variables = factor.low().clone().chain(factor.high().clone());
                            let index = (variables.enumerate())
                                .map(|(bit, variable)| (row >> (variable - offset) & 1) << bit)
                                .sum::<usize>();
                            value * factor.at(index)
                        })
                    })
                    .collect()
            })
            .collect())
    }

    /// The records a table stores: the live witness records and, for tiles,
    /// their records `[0, live)`. Every later record is empty.
    fn live(&self) -> usize {
        let active = self
            .records
            .iter()
            .rposition(|record| {
                record.flavour.is_some()
                    || record.cycle != 0
                    || record.bases.iter().any(|&base| base != 0)
                    || record
                        .words
                        .iter()
                        .any(|(_, words)| words.iter().any(|&word| word != 0))
            })
            .map_or(0, |last| last + 1);
        match &self.family.selector {
            Selector::Tiles(tiles) => (tiles.live() as usize).max(active),
            Selector::Flags => active,
        }
    }

    /// Every table of `keys`, in key order, as its factors' indices in the
    /// returned factors.
    fn build(
        &self,
        keys: &[&TableKey],
        live: Option<usize>,
        factored: Option<&FactoredPortWeights>,
    ) -> Result<(Vec<FactorInput>, Vec<Vec<usize>>), RecordPrepareError> {
        let family = self.family;
        let calls = 1usize << family.records;
        if self.records.len() > calls {
            return Err(port(PortError::Geometry(
                "more records than the record cube",
            )));
        }
        let live = live.unwrap_or_else(|| self.live());
        if live > calls {
            return Err(port(PortError::Geometry(
                "more records than the record cube",
            )));
        }
        if self.points.r_bit.len() != 6 {
            return Err(port_error("r_bit must have 6 coordinates"));
        }
        let bit_weights: [F128; 64] = equality_table(&self.points.r_bit)?
            .try_into()
            .map_err(|_| port_error("r_bit must have 6 coordinates"))?;
        let lift = BitLinearMap::new(&bit_weights);
        let reads = self.lane_reads(keys)?;
        let mut equalities = Vec::new();
        let mut filled = Vec::new();
        let mut factors = Vec::with_capacity(keys.len());
        let mut tables = vec![Vec::new(); keys.len()];
        for (index, &key) in keys.iter().enumerate() {
            match key.column {
                PortColumn::Equality => equalities.push((index, key)),
                _ => {
                    if let Some(factor) = self.scalar_factor(key, live, factored)? {
                        tables[index] = vec![factors.len()];
                        factors.push(FactorInput::Dense(factor));
                    } else {
                        filled.push((index, key));
                    }
                }
            }
        }
        for (index, halves) in self.equalities(&equalities, &mut factors)? {
            tables[index] = halves;
        }
        let lanes = family.lane_bits();
        let records = lanes..lanes + family.records;
        let cells = (filled.iter())
            .map(|&(_, key)| self.cell(key, &reads))
            .collect::<Result<Vec<_>, _>>()?;
        let empty = PortRecord {
            flavour: None,
            cycle: 0,
            bases: vec![0; family.bases.len()],
            words: Vec::new(),
        };
        // Single-chunk and constant record pointer tables stay dictionary-compressed,
        // avoiding O(live * 2^lanes) materialization for Head and pointer chunk reads.
        let mut validated_ptrs: BTreeSet<(Pointer, usize)> = BTreeSet::new();
        let mut digit_cache: BTreeMap<(Pointer, usize, usize), Arc<[u8]>> = BTreeMap::new();
        let mut dense_entries = Vec::with_capacity(filled.len());
        for ((index, key), cell) in filled.into_iter().zip(cells) {
            if key.records {
                if let Cell::Pointer { pointer, ref table } = cell {
                    let bits = table.bits();
                    if let Some((shift, mask, radix, dict)) = table.single_chunk() {
                        if validated_ptrs.insert((pointer, bits)) {
                            self.validate_pointer(pointer, bits, live)?;
                        }
                        let digits = if let Some(cached) = digit_cache.get(&(pointer, shift, mask))
                        {
                            Arc::clone(cached)
                        } else {
                            let built = self.pointer_digits(pointer, shift, mask, live);
                            let _ = digit_cache.insert((pointer, shift, mask), Arc::clone(&built));
                            built
                        };
                        let width = 1usize << key.width();
                        tables[index] = vec![factors.len()];
                        factors.push(FactorInput::Dict {
                            low: key.lane_range(),
                            high: records.clone(),
                            digits,
                            dict: dict.to_vec(),
                            radix,
                            tail: dict[..width].to_vec(),
                        });
                        continue;
                    }
                    if let Some(row) = table.constant_row() {
                        if validated_ptrs.insert((pointer, bits)) {
                            self.validate_pointer(pointer, bits, live)?;
                        }
                        tables[index] = vec![factors.len()];
                        factors.push(FactorInput::Dense(FamilyFactor {
                            low: key.lane_range(),
                            high: records.end..records.end,
                            values: row.to_vec(),
                            tail: Vec::new(),
                        }));
                        continue;
                    }
                }
            }
            dense_entries.push((index, key, cell));
        }
        // A record table repeats its row of the empty record past the live
        // records, except a pushed weight, which varies with the call there
        // too.
        let tailed =
            |key: &TableKey, cell: &Cell<'_>| key.records && !matches!(cell, Cell::Pushed(..));
        let mut stores = Vec::with_capacity(dense_entries.len());
        let mut tails = Vec::with_capacity(dense_entries.len());
        for &(_, key, ref cell) in &dense_entries {
            let rows = match (key.records, tailed(key, cell)) {
                (false, _) => 1,
                (true, false) => calls,
                (true, true) => live,
            };
            let mut store = unsafe_allocate_zero_vec::<F128>(rows << key.width());
            let mut tail = Vec::new();
            if !key.records {
                let record = self.records.first().unwrap_or(&empty);
                self.fill(cell, key, &lift, 0, record, &mut store)?;
            } else if tailed(key, cell) {
                tail = vec![F128::zero(); 1 << key.width()];
                self.fill(cell, key, &lift, live, &empty, &mut tail)?;
            }
            stores.push(store);
            tails.push(tail);
        }
        let rows: Vec<_> = (dense_entries.iter().zip(&mut stores))
            .filter(|((_, key, _), _)| key.records)
            .map(|((_, key, cell), store)| Part {
                cell,
                key,
                rows: store.as_mut_slice(),
            })
            .collect();
        let max_rows = rows
            .iter()
            .map(|part| part.rows.len() >> part.key.width())
            .max()
            .unwrap_or(0);
        self.fill_records(&lift, &empty, max_rows, rows)?;
        for (((index, key, _), values), tail) in dense_entries.into_iter().zip(stores).zip(tails) {
            tables[index] = vec![factors.len()];
            factors.push(FactorInput::Dense(FamilyFactor {
                low: key.lane_range(),
                high: if key.records {
                    records.clone()
                } else {
                    records.end..records.end
                },
                values,
                tail,
            }));
        }
        Ok((factors, tables))
    }

    fn validate_pointer(
        &self,
        pointer: Pointer,
        bits: usize,
        live: usize,
    ) -> Result<(), RecordPrepareError> {
        let slice = &self.records[..live.min(self.records.len())];
        let bad = |record: &PortRecord| {
            let value = match pointer {
                Pointer::Cycle => record.cycle,
                Pointer::Base(port) => record.bases.get(port).copied().unwrap_or(0),
            };
            value >> bits != 0
        };
        let invalid = if slice.len() <= RECORDS_PER_TASK {
            slice.iter().any(bad)
        } else {
            slice.par_iter().any(bad)
        };
        if invalid {
            Err(port_error("a pointer outside its layout"))
        } else {
            Ok(())
        }
    }

    fn pointer_digits(
        &self,
        pointer: Pointer,
        shift: usize,
        mask: usize,
        live: usize,
    ) -> Arc<[u8]> {
        let present = live.min(self.records.len());
        let mut out = vec![0u8; live];
        let extract = |record: &PortRecord| -> u8 {
            let value = match pointer {
                Pointer::Cycle => record.cycle,
                Pointer::Base(port) => record.bases.get(port).copied().unwrap_or(0),
            };
            ((value >> shift) & mask) as u8
        };
        if present <= RECORDS_PER_TASK {
            for (dst, record) in out[..present].iter_mut().zip(&self.records[..present]) {
                *dst = extract(record);
            }
        } else {
            out[..present]
                .par_chunks_mut(RECORDS_PER_TASK)
                .zip(self.records[..present].par_chunks(RECORDS_PER_TASK))
                .for_each(|(dst, records)| {
                    for (d, record) in dst.iter_mut().zip(records) {
                        *d = extract(record);
                    }
                });
        }
        Arc::from(out)
    }

    /// Fills the rows of records `0..max_rows` of every table of `parts`.
    /// Processes blocks of `RECORDS_PER_TASK` records in parallel, and inside
    /// each block streams one table at a time for sequential writes and zero
    /// per-record enum dispatch.
    fn fill_records(
        &self,
        lift: &BitLinearMap<F128>,
        empty: &PortRecord,
        max_rows: usize,
        mut parts: Vec<Part<'_, '_>>,
    ) -> Result<(), RecordPrepareError> {
        parts.retain(|part| !part.rows.is_empty());
        if parts.is_empty() || max_rows == 0 {
            return Ok(());
        }
        let num_blocks = max_rows.div_ceil(RECORDS_PER_TASK);
        if num_blocks <= 1 {
            for Part { cell, key, rows } in parts {
                self.fill_table_range(cell, key, lift, empty, 0, rows)?;
            }
            return Ok(());
        }
        let mut block_parts: Vec<Vec<(&Cell<'_>, &TableKey, &mut [F128])>> = (0..num_blocks)
            .map(|_| Vec::with_capacity(parts.len()))
            .collect();
        for Part { cell, key, rows } in parts {
            let chunk_elems = RECORDS_PER_TASK << key.width();
            for (block, slice) in block_parts.iter_mut().zip(rows.chunks_mut(chunk_elems)) {
                block.push((cell, key, slice));
            }
        }
        block_parts
            .into_par_iter()
            .enumerate()
            .try_for_each(|(block_idx, items)| {
                let start = block_idx * RECORDS_PER_TASK;
                for (cell, key, slice) in items {
                    self.fill_table_range(cell, key, lift, empty, start, slice)?;
                }
                Ok(())
            })
    }

    fn fill_table_range(
        &self,
        cell: &Cell<'_>,
        key: &TableKey,
        lift: &BitLinearMap<F128>,
        empty: &PortRecord,
        start: usize,
        rows: &mut [F128],
    ) -> Result<(), RecordPrepareError> {
        let width = 1usize << key.width();
        let shift = key.lanes.0;
        let count = rows.len() >> key.width();
        match cell {
            Cell::Tile(None) => {}
            Cell::Tile(Some((tiles, class))) => {
                for (offset, lanes) in rows.chunks_exact_mut(width).enumerate() {
                    if tiles.selects(*class, start + offset) {
                        lanes.fill(F128::one());
                    }
                }
            }
            Cell::Mask(words) => {
                for lanes in rows.chunks_exact_mut(width) {
                    for (index, cell) in lanes.iter_mut().enumerate() {
                        if (index << shift) < *words {
                            *cell = F128::one();
                        }
                    }
                }
            }
            Cell::Pushed(port, view) => {
                for (offset, lanes) in rows.chunks_exact_mut(width).enumerate() {
                    let base = (start + offset) << key.slots;
                    for (index, cell) in lanes.iter_mut().enumerate() {
                        *cell = (self.pushed)(*port, *view, base + (index << shift));
                    }
                }
            }
            Cell::Flag(flavour) => {
                let target = Some(*flavour);
                for (offset, lanes) in rows.chunks_exact_mut(width).enumerate() {
                    let record = self.records.get(start + offset).unwrap_or(empty);
                    if record.flavour == target {
                        lanes.fill(F128::one());
                    }
                }
            }
            Cell::Word(form) => {
                let active_lanes = (0..width)
                    .take_while(|&index| (index << shift) < form.words)
                    .count();
                for (offset, lanes) in rows.chunks_exact_mut(width).enumerate() {
                    let record = self.records.get(start + offset).unwrap_or(empty);
                    let words = scalar::word(record, form);
                    if let Some(words) = words {
                        if shift == 0 {
                            let len = active_lanes.min(words.len());
                            for (dst, &word) in lanes[..len].iter_mut().zip(&words[..len]) {
                                if word != 0 {
                                    *dst = lift.evaluate(word);
                                }
                            }
                        } else {
                            for (index, dst) in lanes[..active_lanes].iter_mut().enumerate() {
                                if let Some(&word) = words.get(index << shift) {
                                    if word != 0 {
                                        *dst = lift.evaluate(word);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            Cell::Pointer { pointer, table } => match pointer {
                Pointer::Cycle => {
                    for (offset, lanes) in rows.chunks_exact_mut(width).enumerate().take(count) {
                        let record = self.records.get(start + offset).unwrap_or(empty);
                        table.fill(record.cycle, lanes)?;
                    }
                }
                Pointer::Base(port) => {
                    let port = *port;
                    for (offset, lanes) in rows.chunks_exact_mut(width).enumerate().take(count) {
                        let record = self.records.get(start + offset).unwrap_or(empty);
                        let value = record.bases.get(port).copied().unwrap_or(0);
                        table.fill(value, lanes)?;
                    }
                }
            },
        }
        Ok(())
    }

    /// The compiled reads at each member lane a pointer table reads.
    fn lane_reads(
        &self,
        keys: &[&TableKey],
    ) -> Result<BTreeMap<usize, PortReads>, RecordPrepareError> {
        let lanes: BTreeSet<usize> = (keys.iter())
            .filter(|key| matches!(key.column, PortColumn::Read(f) if f.pointer().is_some()))
            .flat_map(|key| (0..1usize << key.width()).map(|index| key.lane(index)))
            .collect();
        (lanes.into_par_iter())
            .map(|lane| {
                let point = super::lane_point(self.family.lane_bits(), lane);
                let reads = PortReads::compile(self.family, self.points, &point, self.mirror);
                Ok((lane, reads.map_err(port)?))
            })
            .collect()
    }

    /// The record fill of `key`, which is no equality.
    fn cell<'a>(
        &'a self,
        key: &TableKey,
        reads: &BTreeMap<usize, PortReads>,
    ) -> Result<Cell<'a>, RecordPrepareError> {
        let family = self.family;
        let tiles = |class| match &family.selector {
            Selector::Tiles(tiles) => Some((tiles, class)),
            Selector::Flags => None,
        };
        Ok(match key.column {
            PortColumn::Tile { class } => Cell::Tile(tiles(class)),
            PortColumn::JointTile { .. } | PortColumn::TraceWeight => {
                return Err(port_error("missing scalar table"))
            }
            PortColumn::Mask { words } => Cell::Mask(words),
            PortColumn::Pushed { port, view } => Cell::Pushed(port, view),
            PortColumn::Read(Functional::Flag(flavour)) => Cell::Flag(flavour),
            PortColumn::Read(Functional::Word(form)) => Cell::Word(form),
            PortColumn::Equality => {
                return Err(port_error("an equality filled by records"));
            }
            PortColumn::Read(functional) => {
                let pointer = (functional.pointer())
                    .ok_or_else(|| port_error("a pointer read outside its table"))?;
                let layout = match pointer {
                    Pointer::Cycle => &family.cycle,
                    Pointer::Base(port) => (family.bases.get(port))
                        .ok_or_else(|| port_error("a read of an absent pointer"))?,
                };
                let table = PointerTable::new(layout, key, family, functional, reads)?;
                Cell::Pointer { pointer, table }
            }
        })
    }

    /// Equalities at one record point share two half tables.
    fn equalities(
        &self,
        keys: &[(usize, &TableKey)],
        factors: &mut Vec<FactorInput>,
    ) -> Result<Vec<(usize, Vec<usize>)>, RecordPrepareError> {
        let lanes = self.family.lane_bits();
        let records = self.family.records;
        let half = records / 2;
        let split = lanes + half;
        let end = lanes + records;
        let field = |point: &[u128]| -> Vec<F128> {
            point.iter().map(|&value| F128::from_raw(value)).collect()
        };
        let mut points = Vec::new();
        let mut indices = BTreeMap::new();
        let keys = (keys.iter())
            .map(|&(table, key)| {
                let record = key.point.as_slice();
                if record.len() != records {
                    return Err(port_error("an equality outside the member point"));
                }
                let point = *indices.entry(record).or_insert_with(|| {
                    points.push(record);
                    points.len() - 1
                });
                Ok((table, point))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut weights: Vec<_> = (points.par_iter())
            .map(|&record| {
                let record = field(record);
                let (low, high) = record.split_at(half);
                (eq_table(low, None), eq_table(high, None))
            })
            .collect();
        let push = |factors: &mut Vec<FactorInput>, low, high, values| {
            factors.push(FactorInput::Dense(FamilyFactor {
                low,
                high,
                values,
                tail: Vec::new(),
            }));
            factors.len() - 1
        };
        let mut shared: Vec<[Option<usize>; 2]> = vec![[None; 2]; points.len()];
        let mut tables = Vec::with_capacity(keys.len());
        for (table, point) in keys {
            let [low, high] = &mut shared[point];
            let low = *low.get_or_insert_with(|| {
                let values = std::mem::take(&mut weights[point].0);
                push(factors, lanes..lanes, lanes..split, values)
            });
            let high = *high.get_or_insert_with(|| {
                let values = std::mem::take(&mut weights[point].1);
                push(factors, split..end, end..end, values)
            });
            tables.push((table, vec![low, high]));
        }
        Ok(tables)
    }

    /// The local lanes of `key` at record `call`.
    fn fill(
        &self,
        cell: &Cell<'_>,
        key: &TableKey,
        lift: &BitLinearMap<F128>,
        call: usize,
        record: &PortRecord,
        lanes: &mut [F128],
    ) -> Result<(), RecordPrepareError> {
        match cell {
            Cell::Tile(tiles) => {
                if tiles.is_some_and(|(tiles, class)| tiles.selects(class, call)) {
                    lanes.fill(F128::one());
                }
            }
            Cell::Mask(words) => {
                for (_, cell) in key.cells(lanes).filter(|(lane, _)| lane < words) {
                    *cell = F128::one();
                }
            }
            Cell::Pushed(port, view) => {
                for (lane, cell) in key.cells(lanes) {
                    *cell = (self.pushed)(*port, *view, (call << key.slots) + lane);
                }
            }
            Cell::Flag(flavour) => {
                if record.flavour == Some(*flavour) {
                    lanes.fill(F128::one());
                }
            }
            Cell::Word(form) => {
                let words = scalar::word(record, form);
                for (lane, cell) in key.cells(lanes).filter(|(lane, _)| *lane < form.words) {
                    let word = words
                        .and_then(|words| words.get(lane))
                        .copied()
                        .unwrap_or(0);
                    if word != 0 {
                        *cell = lift.evaluate(word);
                    }
                }
            }
            Cell::Pointer { pointer, table } => {
                let value = match pointer {
                    Pointer::Cycle => record.cycle,
                    Pointer::Base(port) => record.bases.get(*port).copied().unwrap_or(0),
                };
                table.fill(value, lanes)?;
            }
        }
        Ok(())
    }
}

/// The member's products over its column indices.
pub(super) fn terms(member: &PortMember) -> Vec<ProductTerm> {
    (member.check().terms().iter())
        .map(|term| ProductTerm {
            coefficient: term.coefficient,
            factors: term.factors.clone(),
        })
        .collect()
}
