//! Device-only symbolic lowering (`PortWitness::family_symbolic`) without
//! tensor expansion or dense `Tile`/`Read` materialization.

use super::{port, port_error, PortWitness, SymbolicFamilyTables, TableKey};
use crate::stages::hosted::device::{
    PortTableSpec, SymbolicPortFactor, SymbolicPortFamily, SymbolicPortMember, SymbolicPortTable,
    SymbolicPtrChunk,
};
use crate::stages::link::ports::pointer::PointerTable;
use crate::stages::link::RecordPrepareError;
use binary_jolt_kernels::link::{RecordKernelError, RecordProductNode};
use binary_jolt_verifier::stages::reduce::ports::{
    Functional, Pointer, PortColumn, PortError, PortMember, PortReads, Selector,
};
use jolt_field::{One, Zero, F128};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

const MAX_CHUNK_RADIX: usize = 256;

/// Shared unexpanded `RecordProductNode` DAG builder over logical family tables.
///
/// Mirrors `binary_jolt_kernels::link::fused::Plan::insert` so shared
/// multi-factor sub-products are factored across sibling members while keeping
/// every member's term list ungrouped and independent of sampled challenges.
struct SymbolicDagBuilder {
    nodes: Vec<RecordProductNode>,
    products: BTreeMap<Vec<usize>, usize>,
    common: Vec<Vec<usize>>,
}

impl SymbolicDagBuilder {
    fn new(columns: usize, lists: &[Vec<usize>]) -> Self {
        let unique: Vec<&Vec<usize>> = lists.iter().collect::<BTreeSet<_>>().into_iter().collect();
        let mut common = BTreeSet::new();
        let mut part = Vec::new();
        for (i, a) in unique.iter().enumerate() {
            for b in unique.iter().skip(i + 1) {
                intersect(a, b, &mut part);
                if part.len() > 1 && !common.contains(part.as_slice()) {
                    let _ = common.insert(part.clone());
                }
            }
        }
        Self {
            nodes: (0..columns).map(RecordProductNode::Column).collect(),
            products: (0..columns).map(|i| (vec![i], i)).collect(),
            common: common.into_iter().collect(),
        }
    }

    fn insert(&mut self, factors: &[usize]) -> usize {
        if let Some(&node) = self.products.get(factors) {
            return node;
        }
        let shared = (self.common.iter())
            .filter(|part| part.len() < factors.len() && contains(factors, part))
            .max_by_key(|part| part.len())
            .cloned();
        let inputs = if let Some(part) = shared {
            let rest = difference(factors, &part);
            vec![self.insert(&part), self.insert(&rest)]
        } else {
            factors.to_vec()
        };
        let index = self.nodes.len();
        self.nodes.push(match inputs.as_slice() {
            &[a, b] => RecordProductNode::Product2(a, b),
            _ => RecordProductNode::Product(inputs),
        });
        let _ = self.products.insert(factors.to_vec(), index);
        index
    }

    fn into_nodes(self) -> Vec<RecordProductNode> {
        self.nodes
    }
}

fn intersect(a: &[usize], b: &[usize], out: &mut Vec<usize>) {
    out.clear();
    let mut b = b.iter().peekable();
    for &factor in a {
        while b.next_if(|&&other| other < factor).is_some() {}
        if b.next_if_eq(&&factor).is_some() {
            out.push(factor);
        }
    }
}

fn contains(factors: &[usize], part: &[usize]) -> bool {
    let mut factors = factors.iter().peekable();
    part.iter().all(|&factor| {
        while factors.next_if(|&&other| other < factor).is_some() {}
        factors.next_if_eq(&&factor).is_some()
    })
}

fn difference(factors: &[usize], part: &[usize]) -> Vec<usize> {
    let mut part = part.iter().peekable();
    (factors.iter().copied())
        .filter(|&factor| {
            while part.next_if(|&&other| other < factor).is_some() {}
            part.next_if_eq(&&factor).is_none()
        })
        .collect()
}

impl PortWitness<'_> {
    pub(super) fn family_symbolic_inner(
        &self,
        members: &[&PortMember],
        live: usize,
    ) -> Result<SymbolicFamilyTables, RecordPrepareError> {
        let _span = tracing::info_span!("mext.record_check.setup.symbolic").entered();
        let lanes = self.family.lane_bits();
        let records = self.family.records;
        let variables =
            lanes
                .checked_add(records)
                .filter(|&v| v < 64)
                .ok_or(RecordKernelError::Rounds {
                    rounds: lanes.saturating_add(records),
                })?;
        let calls = 1usize << records;
        if live > calls {
            return Err(port(PortError::Geometry(
                "more records than the record cube",
            )));
        }
        if self.points.r_bit.len() != 6 {
            return Err(port_error("r_bit must have 6 coordinates"));
        }
        let (keys, sent) = self.collect_keys(members)?;
        let all_keys: Vec<&TableKey> = (keys.iter().flatten().chain(&sent))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let distinct: BTreeMap<&TableKey, usize> = all_keys
            .iter()
            .enumerate()
            .map(|(index, &key)| (key, index))
            .collect();

        let reads = self.lane_reads(&all_keys)?;
        let mut symbolic_tables = Vec::with_capacity(all_keys.len());
        let mut table_specs = Vec::with_capacity(all_keys.len());
        for &key in &all_keys {
            let table = self.lower_symbolic_table(key, &reads, lanes, records, calls)?;
            table_specs.push(PortTableSpec {
                column: key.column,
                lane_start: table.lane_start,
                lane_end: table.lane_end,
            });
            symbolic_tables.push(table);
        }

        let mut offsets = Vec::with_capacity(members.len());
        let mut member_columns = Vec::with_capacity(members.len());
        let mut raw_member_terms = Vec::with_capacity(members.len());
        let mut needs_const_one = false;
        for (member, member_keys) in members.iter().zip(&keys) {
            let offset = lanes
                .checked_sub(member.check().geometry().slots())
                .ok_or_else(|| port_error("a member wider than its family's lanes"))?;
            let columns: Vec<usize> = member_keys
                .iter()
                .map(|key| {
                    distinct
                        .get(key)
                        .copied()
                        .ok_or_else(|| port_error("missing port table key"))
                })
                .collect::<Result<_, _>>()?;
            let mut terms = Vec::with_capacity(member.check().terms().len());
            for term in member.check().terms() {
                let mut factors = Vec::with_capacity(term.factors.len());
                for &col in &term.factors {
                    let &table = columns
                        .get(col)
                        .ok_or_else(|| port_error("term factor out of bounds"))?;
                    factors.push(table);
                }
                factors.sort_unstable();
                if factors.is_empty() {
                    needs_const_one = true;
                }
                terms.push((term.coefficient, factors));
            }
            offsets.push(offset);
            member_columns.push(columns);
            raw_member_terms.push(terms);
        }
        if variables > 0 && !members.is_empty() && offsets.iter().all(|&offset| offset > 0) {
            return Err(RecordKernelError::Schedule.into());
        }

        if needs_const_one {
            let const_one = symbolic_tables
                .iter()
                .position(|t| matches!(t.factor, SymbolicPortFactor::ConstOne))
                .unwrap_or_else(|| {
                    let idx = symbolic_tables.len();
                    symbolic_tables.push(SymbolicPortTable {
                        column: None,
                        slots: 0,
                        lane_start: 0,
                        lane_end: 0,
                        records: false,
                        factor: SymbolicPortFactor::ConstOne,
                    });
                    idx
                });
            for terms in &mut raw_member_terms {
                for (_, factors) in terms {
                    if factors.is_empty() {
                        factors.push(const_one);
                    }
                }
            }
        }

        let all_lists: Vec<Vec<usize>> = raw_member_terms
            .iter()
            .flat_map(|terms| terms.iter().map(|(_, factors)| factors.clone()))
            .collect();
        let mut dag = SymbolicDagBuilder::new(symbolic_tables.len(), &all_lists);
        let mut built_members = Vec::with_capacity(members.len());
        for (((member, offset), columns), raw_terms) in members
            .iter()
            .zip(offsets)
            .zip(member_columns)
            .zip(raw_member_terms)
        {
            let terms = raw_terms
                .into_iter()
                .map(|(coeff, factors)| (coeff, dag.insert(&factors)))
                .collect();
            built_members.push(SymbolicPortMember {
                relation: member.check().relation(),
                degrees: member.check().degrees(),
                offset,
                columns,
                terms,
            });
        }

        let mut opened = BTreeMap::new();
        for (key, &table) in &distinct {
            if let PortColumn::Read(functional) = key.column {
                let entry = opened.entry(functional).or_insert((key.width(), table));
                if key.width() > entry.0 {
                    *entry = (key.width(), table);
                }
            }
        }
        let opened: BTreeMap<Functional, usize> = opened
            .into_iter()
            .map(|(functional, (_, table))| (functional, table))
            .collect();

        let family = Arc::new(SymbolicPortFamily::new(
            lanes,
            records,
            live,
            symbolic_tables,
            dag.into_nodes(),
            opened.clone(),
            built_members,
        ));
        Ok(SymbolicFamilyTables {
            family,
            opened,
            tables: table_specs,
        })
    }

    fn lower_symbolic_table(
        &self,
        key: &TableKey,
        reads: &BTreeMap<usize, PortReads>,
        lanes: usize,
        records: usize,
        calls: usize,
    ) -> Result<SymbolicPortTable, RecordPrepareError> {
        let has_records = records > 0;
        let check_lanes = |start: usize, end: usize| -> Result<(), RecordPrepareError> {
            if start > end || end > lanes {
                return Err(port_error("port table lane window exceeds family lanes"));
            }
            Ok(())
        };
        match key.column {
            PortColumn::Equality => {
                if key.slots != 0 || key.point.len() != records {
                    return Err(port_error("an equality outside the member point"));
                }
                if !has_records {
                    return Ok(SymbolicPortTable {
                        column: Some(key.column),
                        slots: 0,
                        lane_start: 0,
                        lane_end: 0,
                        records: false,
                        factor: SymbolicPortFactor::ConstOne,
                    });
                }
                let record_point = key.point.iter().map(|&v| F128::from_raw(v)).collect();
                Ok(SymbolicPortTable {
                    column: Some(key.column),
                    slots: 0,
                    lane_start: 0,
                    lane_end: 0,
                    records: true,
                    factor: SymbolicPortFactor::SplitEq {
                        record_point,
                        lane_weights: None,
                    },
                })
            }
            PortColumn::Mask { words } => {
                let (lane_start, lane_end) = key.lanes;
                check_lanes(lane_start, lane_end)?;
                let width = 1usize << (lane_end - lane_start);
                let values: Vec<F128> = (0..width)
                    .map(|idx| {
                        if (idx << lane_start) < words {
                            F128::one()
                        } else {
                            F128::zero()
                        }
                    })
                    .collect();
                if values.iter().all(|&v| v == F128::one()) {
                    Ok(SymbolicPortTable {
                        column: Some(key.column),
                        slots: 0,
                        lane_start: 0,
                        lane_end: 0,
                        records: false,
                        factor: SymbolicPortFactor::ConstOne,
                    })
                } else {
                    Ok(SymbolicPortTable {
                        column: Some(key.column),
                        slots: 0,
                        lane_start,
                        lane_end,
                        records: false,
                        factor: SymbolicPortFactor::ConstLane { values },
                    })
                }
            }
            PortColumn::Tile { class } | PortColumn::JointTile { class } => {
                let tile_live = match &self.family.selector {
                    Selector::Tiles(tiles) => {
                        let count = usize::try_from(tiles.live())
                            .map_err(|_| port_error("tile live count overflows usize"))?;
                        if count > calls {
                            return Err(port(PortError::Geometry(
                                "more records than the record cube",
                            )));
                        }
                        if tiles.class() == class {
                            count
                        } else {
                            0
                        }
                    }
                    Selector::Flags => 0,
                };
                Ok(SymbolicPortTable {
                    column: Some(key.column),
                    slots: 0,
                    lane_start: 0,
                    lane_end: 0,
                    records: has_records,
                    factor: if matches!(key.column, PortColumn::JointTile { .. }) {
                        if key.point.len() != records {
                            return Err(port_error("a joint tile outside the record cube"));
                        }
                        SymbolicPortFactor::JointTile {
                            record_point: key.point.iter().copied().map(F128::from_raw).collect(),
                            live: tile_live,
                        }
                    } else {
                        SymbolicPortFactor::Tile {
                            class,
                            live: tile_live,
                        }
                    },
                })
            }
            PortColumn::TraceWeight => {
                let kind = self
                    .family
                    .lowering
                    .straddle_family()
                    .ok_or_else(|| port_error("a trace weight outside a scalar family"))?;
                let weight = self
                    .points
                    .straddle
                    .as_ref()
                    .and_then(|points| points.trace_weight(kind))
                    .cloned()
                    .unwrap_or_default();
                Ok(SymbolicPortTable {
                    column: Some(key.column),
                    slots: 0,
                    lane_start: 0,
                    lane_end: 0,
                    records: has_records,
                    factor: SymbolicPortFactor::TraceWeight {
                        weight,
                        r_bit: self.points.r_bit.clone(),
                        records,
                    },
                })
            }
            PortColumn::Pushed { port, view } => {
                let (lane_start, lane_end) = key.lanes;
                check_lanes(lane_start, lane_end)?;
                if key.slots > lanes {
                    return Err(port_error("pushed column slot width exceeds family lanes"));
                }
                Ok(SymbolicPortTable {
                    column: Some(key.column),
                    slots: key.slots,
                    lane_start,
                    lane_end,
                    records: has_records,
                    factor: SymbolicPortFactor::Pushed { port, view },
                })
            }
            PortColumn::Read(Functional::Flag(flavour)) => {
                let (lane_start, lane_end) = key.lanes;
                check_lanes(lane_start, lane_end)?;
                Ok(SymbolicPortTable {
                    column: Some(key.column),
                    slots: 0,
                    lane_start,
                    lane_end,
                    records: has_records,
                    factor: SymbolicPortFactor::Flag { flavour },
                })
            }
            PortColumn::Read(Functional::Word(form)) => {
                let (lane_start, lane_end) = key.lanes;
                check_lanes(lane_start, lane_end)?;
                Ok(SymbolicPortTable {
                    column: Some(key.column),
                    slots: 0,
                    lane_start,
                    lane_end,
                    records: has_records,
                    factor: SymbolicPortFactor::Word { form },
                })
            }
            PortColumn::Read(functional) => {
                let (lane_start, lane_end) = key.lanes;
                check_lanes(lane_start, lane_end)?;
                let pointer = functional
                    .pointer()
                    .ok_or_else(|| port_error("a pointer read outside its table"))?;
                let layout = match pointer {
                    Pointer::Cycle => &self.family.cycle,
                    Pointer::Base(port) => self
                        .family
                        .bases
                        .get(port)
                        .ok_or_else(|| port_error("a read of an absent pointer"))?,
                };
                let table = PointerTable::new(layout, key, self.family, functional, reads)?;
                if let Some(row) = table.constant_row() {
                    return Ok(SymbolicPortTable {
                        column: Some(key.column),
                        slots: 0,
                        lane_start,
                        lane_end,
                        records: false,
                        factor: SymbolicPortFactor::ConstLane {
                            values: row.to_vec(),
                        },
                    });
                }
                if let Some((shift, mask, radix, dict)) = table.single_chunk() {
                    return Ok(SymbolicPortTable {
                        column: Some(key.column),
                        slots: 0,
                        lane_start,
                        lane_end,
                        records: has_records,
                        factor: SymbolicPortFactor::DictPtr {
                            pointer,
                            bits: table.bits(),
                            shift,
                            mask,
                            radix,
                            dict: dict.to_vec(),
                        },
                    });
                }
                let raw_chunks = table.chunks();
                if raw_chunks.len() < 2 {
                    return Err(port_error("pointer chunk radix exceeds 256"));
                }
                let mut chunks = Vec::with_capacity(raw_chunks.len());
                for (shift, mask, radix, dict) in raw_chunks {
                    if radix == 0 || radix > MAX_CHUNK_RADIX {
                        return Err(port_error("pointer chunk radix exceeds 256"));
                    }
                    chunks.push(SymbolicPtrChunk {
                        shift,
                        mask,
                        radix,
                        dict: dict.to_vec(),
                    });
                }
                Ok(SymbolicPortTable {
                    column: Some(key.column),
                    slots: 0,
                    lane_start,
                    lane_end,
                    records: has_records,
                    factor: SymbolicPortFactor::MultiPtr {
                        pointer,
                        bits: table.bits(),
                        chunks,
                    },
                })
            }
        }
    }
}
