//! Register-bounded post-order bytecode DAG scheduler for compact port members.
//!
//! Compiles each member's shared `RecordProductNode` DAG and ungrouped terms into
//! `CompactOp` bytecode guaranteeing peak live slots `S_live <= COMPACT_MAX_SLOTS` (`24`),
//! with streaming `Sum`/`Product` reduction, column rematerialization, selective compound
//! pinning, and `GroupFlagsPrefix` recognition for Straddle `GroupFlags`.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use binary_jolt_kernels::link::RecordProductNode;
use binary_jolt_prover::stages::hosted::device::{SymbolicPortFactor, SymbolicPortTable};
use binary_jolt_verifier::stages::reduce::ports::{Functional, Pointer, PortColumn};
use jolt_field::{Field, One, Zero, F128};

use super::super::compact::{
    CompactMemberProg, CompactOp, CompactOpcode, COMPACT_HOT_SLOTS, COMPACT_MAX_GROUP_FLAGS,
    COMPACT_MAX_SLOTS, COMPACT_NONE,
};
use super::{offset, HostedRecordError, Meta};

const SKIP_MIN_PRODUCTS: usize = 4;
const MAX_GROUP_GATES: usize = 2;
// Factoring must keep a hot program within the hot slot limit.
const FACTOR_MIN_PRODUCTS: usize = 48;
const MAX_EXPANDED_MONOMIALS: usize = 1024;

/// Compiled bytecode schedule for one member DAG.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScheduledMemberDag {
    pub ops_at: u32,
    pub num_ops: u32,
    pub result_slot: u8,
    pub peak_slots: usize,
    pub product_count: usize,
}

impl ScheduledMemberDag {
    pub(in super::super) fn program(self, width: u32) -> CompactMemberProg {
        CompactMemberProg {
            ops_at: self.ops_at,
            num_ops: self.num_ops,
            result_slot: u32::from(self.result_slot),
            width,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotState {
    Free,
    Temp,
    Pinned { node: usize, remaining: usize },
}

#[derive(Clone, Copy, Debug)]
struct EvalResult {
    slot: u8,
    /// True iff the caller owns this slot and must release it when consumed.
    owned: bool,
    /// If `owned == false`, the pinned node whose use was just consumed (released
    /// by the caller once its instruction finishes reading `slot`).
    pinned_node: Option<usize>,
}

/// Flattens a purely multiplicative node into non-`ConstOne` column indices.
fn flatten_product_cols(
    nodes: &[RecordProductNode],
    tables: &[SymbolicPortTable],
    idx: usize,
    out: &mut Vec<usize>,
) -> Option<()> {
    match nodes.get(idx)? {
        RecordProductNode::Column(col) => {
            let table = tables.get(*col)?;
            if !matches!(table.factor, SymbolicPortFactor::ConstOne) {
                out.push(*col);
            }
            Some(())
        }
        RecordProductNode::Product2(a, b) => {
            flatten_product_cols(nodes, tables, *a, out)?;
            flatten_product_cols(nodes, tables, *b, out)
        }
        RecordProductNode::Product(children) => {
            for &c in children {
                flatten_product_cols(nodes, tables, c, out)?;
            }
            Some(())
        }
        RecordProductNode::Sum(_) => None,
    }
}

/// Recognizes Straddle `GroupFlags`: `sum_{0 <= j < i < N} coeff_{i-1} * [eq] * flag_i * flag_j`.
fn try_match_group_flags(
    nodes: &[RecordProductNode],
    terms: &[(F128, usize)],
    tables: &[SymbolicPortTable],
    meta: &mut Meta,
    pub_tables: &mut Vec<F128>,
) -> Result<Option<ScheduledMemberDag>, HostedRecordError> {
    if terms.is_empty() {
        return Ok(None);
    }
    let mut eq_col: Option<Option<usize>> = None;
    let mut flag_by_flavour: BTreeMap<usize, usize> = BTreeMap::new();
    let mut pairs: Vec<(usize, usize, F128)> = Vec::with_capacity(terms.len());
    let mut leaves = Vec::with_capacity(4);

    for &(coeff, node_idx) in terms {
        leaves.clear();
        if flatten_product_cols(nodes, tables, node_idx, &mut leaves).is_none() {
            return Ok(None);
        }
        let mut flags = Vec::with_capacity(2);
        let mut eq_here = None;
        for &col in &leaves {
            match tables.get(col).map(|t| &t.factor) {
                Some(SymbolicPortFactor::Flag { flavour }) => {
                    flags.push((*flavour, col));
                }
                Some(SymbolicPortFactor::SplitEq { .. } | SymbolicPortFactor::ConstLane { .. }) => {
                    if eq_here.is_some() {
                        return Ok(None);
                    }
                    eq_here = Some(col);
                }
                _ => return Ok(None),
            }
        }
        if flags.len() != 2 || flags[0].0 == flags[1].0 {
            return Ok(None);
        }
        match eq_col {
            None => eq_col = Some(eq_here),
            Some(prev) if prev != eq_here => return Ok(None),
            Some(_) => {}
        }
        let (f0, c0) = flags[0];
        let (f1, c1) = flags[1];
        if let Some(&prev) = flag_by_flavour.get(&f0) {
            if prev != c0 {
                return Ok(None);
            }
        } else {
            let _ = flag_by_flavour.insert(f0, c0);
        }
        if let Some(&prev) = flag_by_flavour.get(&f1) {
            if prev != c1 {
                return Ok(None);
            }
        } else {
            let _ = flag_by_flavour.insert(f1, c1);
        }
        let (lo, hi) = if f0 < f1 { (f0, f1) } else { (f1, f0) };
        pairs.push((hi, lo, coeff));
    }

    let count = flag_by_flavour.len();
    if !(2..=COMPACT_MAX_GROUP_FLAGS).contains(&count) {
        return Ok(None);
    }
    if terms.len() != count * (count - 1) / 2 {
        return Ok(None);
    }
    let ordered_flags: Vec<(usize, usize)> = flag_by_flavour.into_iter().collect();
    let mut pos_by_flavour: BTreeMap<usize, usize> = BTreeMap::new();
    for (pos, &(flavour, _)) in ordered_flags.iter().enumerate() {
        let _ = pos_by_flavour.insert(flavour, pos);
    }

    let mut seen = BTreeSet::new();
    let mut row_coeffs: Vec<Option<F128>> = vec![None; count - 1];
    for (hi_f, lo_f, coeff) in pairs {
        let i = pos_by_flavour[&hi_f];
        let j = pos_by_flavour[&lo_f];
        if j >= i || !seen.insert((i, j)) {
            return Ok(None);
        }
        match row_coeffs[i - 1] {
            None => row_coeffs[i - 1] = Some(coeff),
            Some(prev) if prev != coeff => return Ok(None),
            Some(_) => {}
        }
    }
    if seen.len() != count * (count - 1) / 2 {
        return Ok(None);
    }

    let coeffs_off = offset(pub_tables.len())?;
    for c in row_coeffs {
        pub_tables.push(c.unwrap_or_else(F128::zero));
    }
    let eq_word = match eq_col.flatten() {
        Some(col) => offset(col)?,
        None => COMPACT_NONE,
    };
    let payload_at = meta.at()?;
    meta.extend([eq_word, coeffs_off]);
    for &(_, col) in &ordered_flags {
        meta.extend([offset(col)?]);
    }
    let ops_at = meta.at()?;
    let op = CompactOp::encode(
        CompactOpcode::GroupFlagsPrefix,
        0,
        0,
        count as u8,
        payload_at,
    );
    meta.extend(op.to_words());
    let product_count = 2 * (count - 1) + usize::from(eq_word != COMPACT_NONE);
    Ok(Some(ScheduledMemberDag {
        ops_at,
        num_ops: 1,
        result_slot: 0,
        peak_slots: 1,
        product_count,
    }))
}

#[derive(Clone, Debug)]
struct SimState {
    slots: Vec<SlotState>,
    node_slot: BTreeMap<usize, usize>,
    ops: Vec<CompactOp>,
    consts: Vec<F128>,
    live_count: usize,
    peak_slots: usize,
    peak_pinned: Vec<usize>,
    pin_birth: BTreeMap<usize, usize>,
    product_count: usize,
}

impl SimState {
    fn new() -> Self {
        Self {
            slots: Vec::with_capacity(COMPACT_MAX_SLOTS),
            node_slot: BTreeMap::new(),
            ops: Vec::new(),
            consts: Vec::new(),
            live_count: 0,
            peak_slots: 0,
            peak_pinned: Vec::new(),
            pin_birth: BTreeMap::new(),
            product_count: 0,
        }
    }

    fn alloc_slot(&mut self, state: SlotState) -> usize {
        let idx = self
            .slots
            .iter()
            .position(|s| *s == SlotState::Free)
            .unwrap_or_else(|| {
                let n = self.slots.len();
                self.slots.push(SlotState::Free);
                n
            });
        self.slots[idx] = state;
        self.live_count += 1;
        if self.live_count > self.peak_slots {
            self.peak_slots = self.live_count;
            self.peak_pinned = self.node_slot.keys().copied().collect();
        }
        idx
    }

    fn free_temp(&mut self, slot: usize) {
        if let Some(entry) = self.slots.get_mut(slot) {
            if *entry == SlotState::Temp {
                *entry = SlotState::Free;
                self.live_count = self.live_count.saturating_sub(1);
            }
        }
    }

    fn consume_pinned(&mut self, node: usize) {
        let Some(&slot) = self.node_slot.get(&node) else {
            return;
        };
        if let Some(SlotState::Pinned { remaining, .. }) = self.slots.get_mut(slot) {
            *remaining = remaining.saturating_sub(1);
            if *remaining == 0 {
                self.slots[slot] = SlotState::Free;
                let _ = self.node_slot.remove(&node);
                self.live_count = self.live_count.saturating_sub(1);
            }
        }
    }

    fn release(&mut self, res: EvalResult) {
        if res.owned {
            self.free_temp(usize::from(res.slot));
        } else if let Some(node) = res.pinned_node {
            self.consume_pinned(node);
        }
    }

    fn push_const(&mut self, value: F128) -> u32 {
        if let Some(pos) = self.consts.iter().position(|&c| c == value) {
            return pos as u32;
        }
        let idx = self.consts.len() as u32;
        self.consts.push(value);
        idx
    }

    fn emit(&mut self, op: CompactOpcode, dst: usize, src_a: usize, src_b: usize, imm32: u32) {
        if matches!(
            op,
            CompactOpcode::Mul
                | CompactOpcode::MulCol
                | CompactOpcode::MulConst
                | CompactOpcode::FmaConst
        ) {
            self.product_count += 1;
        }
        self.ops.push(CompactOp::encode(
            op,
            dst as u8,
            src_a as u8,
            src_b as u8,
            imm32,
        ));
    }
}

/// Counts dynamic uses of every node given which compound nodes are pinned.
fn compute_uses(
    nodes: &[RecordProductNode],
    active_terms: &[(F128, usize)],
    pin: &[bool],
) -> Result<Vec<usize>, HostedRecordError> {
    let mut uses = vec![0usize; nodes.len()];
    let mut expanded_pinned = vec![false; nodes.len()];
    let mut stack: Vec<usize> = active_terms.iter().map(|&(_, n)| n).collect();
    while let Some(idx) = stack.pop() {
        let Some(node) = nodes.get(idx) else {
            return Err(HostedRecordError::Shape("port DAG node out of bounds"));
        };
        uses[idx] += 1;
        if pin[idx] {
            if expanded_pinned[idx] {
                continue;
            }
            expanded_pinned[idx] = true;
        }
        match node {
            RecordProductNode::Column(_) => {}
            RecordProductNode::Product2(a, b) => {
                if *a >= idx || *b >= idx {
                    return Err(HostedRecordError::Shape("non-topological port DAG"));
                }
                stack.push(*a);
                stack.push(*b);
            }
            RecordProductNode::Product(children) | RecordProductNode::Sum(children) => {
                for &c in children {
                    if c >= idx {
                        return Err(HostedRecordError::Shape("non-topological port DAG"));
                    }
                    stack.push(c);
                }
            }
        }
    }
    Ok(uses)
}

/// Estimates Sethi-Ullman temporary register need for each node under `pin`.
fn compute_su_needs(nodes: &[RecordProductNode], pin: &[bool]) -> Vec<usize> {
    let mut su = vec![1usize; nodes.len()];
    for (idx, node) in nodes.iter().enumerate() {
        su[idx] = match node {
            RecordProductNode::Column(_) => 1,
            RecordProductNode::Product2(a, b) => su_combine(&[*a, *b], nodes, pin, &su),
            RecordProductNode::Product(ch) | RecordProductNode::Sum(ch) => {
                su_combine(ch, nodes, pin, &su)
            }
        };
    }
    su
}

fn su_combine(
    children: &[usize],
    nodes: &[RecordProductNode],
    pin: &[bool],
    su: &[usize],
) -> usize {
    let mut needs = Vec::new();
    for &c in children {
        if !matches!(nodes[c], RecordProductNode::Column(_)) && !pin[c] {
            needs.push(su[c]);
        }
    }
    if needs.is_empty() {
        return 1;
    }
    needs.sort_unstable_by(|a, b| b.cmp(a));
    let mut peak = needs[0];
    for &n in &needs[1..] {
        peak = peak.max(1 + n);
    }
    peak
}

fn is_const_one(nodes: &[RecordProductNode], tables: &[SymbolicPortTable], idx: usize) -> bool {
    matches!(
        nodes.get(idx),
        Some(RecordProductNode::Column(col))
            if matches!(tables.get(*col).map(|t| &t.factor), Some(SymbolicPortFactor::ConstOne))
    )
}

/// Collects flattened factors of a product node, stopping at pinned compound nodes.
fn collect_product_children(
    nodes: &[RecordProductNode],
    tables: &[SymbolicPortTable],
    pin: &[bool],
    idx: usize,
    out_compounds: &mut Vec<usize>,
    out_cols: &mut Vec<usize>,
) {
    match &nodes[idx] {
        RecordProductNode::Column(col) => {
            if !matches!(tables[*col].factor, SymbolicPortFactor::ConstOne) {
                out_cols.push(*col);
            }
        }
        RecordProductNode::Product2(a, b) => {
            for &child in &[*a, *b] {
                if !pin[child]
                    && matches!(
                        nodes[child],
                        RecordProductNode::Product2(_, _) | RecordProductNode::Product(_)
                    )
                {
                    collect_product_children(nodes, tables, pin, child, out_compounds, out_cols);
                } else if let RecordProductNode::Column(col) = nodes[child] {
                    if !matches!(tables[col].factor, SymbolicPortFactor::ConstOne) {
                        out_cols.push(col);
                    }
                } else {
                    out_compounds.push(child);
                }
            }
        }
        RecordProductNode::Product(children) => {
            for &child in children {
                if !pin[child]
                    && matches!(
                        nodes[child],
                        RecordProductNode::Product2(_, _) | RecordProductNode::Product(_)
                    )
                {
                    collect_product_children(nodes, tables, pin, child, out_compounds, out_cols);
                } else if let RecordProductNode::Column(col) = nodes[child] {
                    if !matches!(tables[col].factor, SymbolicPortFactor::ConstOne) {
                        out_cols.push(col);
                    }
                } else {
                    out_compounds.push(child);
                }
            }
        }
        RecordProductNode::Sum(_) => out_compounds.push(idx),
    }
}

/// Collects flattened summands of a sum node, stopping at pinned compound nodes.
fn collect_sum_children(
    nodes: &[RecordProductNode],
    pin: &[bool],
    idx: usize,
    out_compounds: &mut Vec<usize>,
    out_cols: &mut Vec<usize>,
) {
    if let RecordProductNode::Sum(children) = &nodes[idx] {
        for &child in children {
            if !pin[child] && matches!(nodes[child], RecordProductNode::Sum(_)) {
                collect_sum_children(nodes, pin, child, out_compounds, out_cols);
            } else if let RecordProductNode::Column(col) = nodes[child] {
                out_cols.push(col);
            } else {
                out_compounds.push(child);
            }
        }
    } else {
        out_compounds.push(idx);
    }
}

fn eval_node(
    sim: &mut SimState,
    nodes: &[RecordProductNode],
    tables: &[SymbolicPortTable],
    pin: &[bool],
    uses: &[usize],
    su: &[usize],
    idx: usize,
) -> EvalResult {
    if pin[idx] {
        if let Some(&slot) = sim.node_slot.get(&idx) {
            return EvalResult {
                slot: slot as u8,
                owned: false,
                pinned_node: Some(idx),
            };
        }
    }

    let computed = match &nodes[idx] {
        RecordProductNode::Column(col) => {
            let dst = sim.alloc_slot(SlotState::Temp);
            if matches!(tables[*col].factor, SymbolicPortFactor::ConstOne) {
                sim.emit(CompactOpcode::LoadOne, dst, 0, 0, 0);
            } else {
                sim.emit(CompactOpcode::LoadCol, dst, 0, 0, *col as u32);
            }
            EvalResult {
                slot: dst as u8,
                owned: true,
                pinned_node: None,
            }
        }
        RecordProductNode::Product2(_, _) | RecordProductNode::Product(_) => {
            let mut compounds = Vec::new();
            let mut cols = Vec::new();
            collect_product_children(nodes, tables, pin, idx, &mut compounds, &mut cols);
            eval_product_list(sim, nodes, tables, pin, uses, su, compounds, cols)
        }
        RecordProductNode::Sum(_) => {
            let mut compounds = Vec::new();
            let mut cols = Vec::new();
            collect_sum_children(nodes, pin, idx, &mut compounds, &mut cols);
            eval_sum_list(sim, nodes, tables, pin, uses, su, compounds, cols)
        }
    };

    if pin[idx] && uses[idx] > 1 {
        let slot = if computed.owned {
            usize::from(computed.slot)
        } else {
            let dst = sim.alloc_slot(SlotState::Temp);
            let one_off = sim.push_const(F128::one());
            sim.emit(
                CompactOpcode::MulConst,
                dst,
                usize::from(computed.slot),
                0,
                one_off,
            );
            sim.release(computed);
            dst
        };
        sim.slots[slot] = SlotState::Pinned {
            node: idx,
            remaining: uses[idx],
        };
        let _ = sim.node_slot.insert(idx, slot);
        let _ = sim.pin_birth.insert(idx, sim.ops.len());
        return EvalResult {
            slot: slot as u8,
            owned: false,
            pinned_node: Some(idx),
        };
    }
    computed
}

#[expect(
    clippy::too_many_arguments,
    reason = "DAG scheduling context plus flattened factor lists"
)]
fn eval_product_list(
    sim: &mut SimState,
    nodes: &[RecordProductNode],
    tables: &[SymbolicPortTable],
    pin: &[bool],
    uses: &[usize],
    su: &[usize],
    mut compounds: Vec<usize>,
    cols: Vec<usize>,
) -> EvalResult {
    // Evaluate uncached heavy compounds first, cached compounds last.
    compounds.sort_unstable_by(|&a, &b| {
        let cached_a = sim.node_slot.contains_key(&a);
        let cached_b = sim.node_slot.contains_key(&b);
        cached_a
            .cmp(&cached_b)
            .then_with(|| su[b].cmp(&su[a]))
            .then_with(|| a.cmp(&b))
    });

    if compounds.is_empty() {
        let dst = sim.alloc_slot(SlotState::Temp);
        let Some((&first_col, rest_cols)) = cols.split_first() else {
            sim.emit(CompactOpcode::LoadOne, dst, 0, 0, 0);
            return EvalResult {
                slot: dst as u8,
                owned: true,
                pinned_node: None,
            };
        };
        sim.emit(CompactOpcode::LoadCol, dst, 0, 0, first_col as u32);
        for &col in rest_cols {
            sim.emit(CompactOpcode::MulCol, dst, dst, 0, col as u32);
        }
        return EvalResult {
            slot: dst as u8,
            owned: true,
            pinned_node: None,
        };
    }

    let first_res = eval_node(sim, nodes, tables, pin, uses, su, compounds[0]);
    if compounds.len() == 1 && cols.is_empty() {
        return first_res;
    }

    let mut acc_slot = if first_res.owned {
        usize::from(first_res.slot)
    } else if let Some(&second) = compounds.get(1) {
        let second_res = eval_node(sim, nodes, tables, pin, uses, su, second);
        let dst = if second_res.owned {
            usize::from(second_res.slot)
        } else {
            sim.alloc_slot(SlotState::Temp)
        };
        sim.emit(
            CompactOpcode::Mul,
            dst,
            usize::from(first_res.slot),
            usize::from(second_res.slot),
            0,
        );
        sim.release(first_res);
        if !second_res.owned {
            sim.release(second_res);
        }
        let acc = dst;
        for &child in &compounds[2..] {
            let rhs = eval_node(sim, nodes, tables, pin, uses, su, child);
            sim.emit(CompactOpcode::Mul, acc, acc, usize::from(rhs.slot), 0);
            sim.release(rhs);
        }
        for &col in &cols {
            sim.emit(CompactOpcode::MulCol, acc, acc, 0, col as u32);
        }
        return EvalResult {
            slot: acc as u8,
            owned: true,
            pinned_node: None,
        };
    } else {
        // Single borrowed compound plus at least one column leaf.
        let dst = sim.alloc_slot(SlotState::Temp);
        sim.emit(
            CompactOpcode::MulCol,
            dst,
            usize::from(first_res.slot),
            0,
            cols[0] as u32,
        );
        sim.release(first_res);
        for &col in &cols[1..] {
            sim.emit(CompactOpcode::MulCol, dst, dst, 0, col as u32);
        }
        return EvalResult {
            slot: dst as u8,
            owned: true,
            pinned_node: None,
        };
    };

    for &child in &compounds[1..] {
        let rhs = eval_node(sim, nodes, tables, pin, uses, su, child);
        sim.emit(
            CompactOpcode::Mul,
            acc_slot,
            acc_slot,
            usize::from(rhs.slot),
            0,
        );
        sim.release(rhs);
    }
    for &col in &cols {
        sim.emit(CompactOpcode::MulCol, acc_slot, acc_slot, 0, col as u32);
    }
    let _ = &mut acc_slot;
    EvalResult {
        slot: acc_slot as u8,
        owned: true,
        pinned_node: None,
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "DAG scheduling context plus flattened summand lists"
)]
fn eval_sum_list(
    sim: &mut SimState,
    nodes: &[RecordProductNode],
    tables: &[SymbolicPortTable],
    pin: &[bool],
    uses: &[usize],
    su: &[usize],
    mut compounds: Vec<usize>,
    cols: Vec<usize>,
) -> EvalResult {
    compounds.sort_unstable_by(|&a, &b| {
        let cached_a = sim.node_slot.contains_key(&a);
        let cached_b = sim.node_slot.contains_key(&b);
        cached_a
            .cmp(&cached_b)
            .then_with(|| su[b].cmp(&su[a]))
            .then_with(|| a.cmp(&b))
    });

    if compounds.is_empty() {
        let dst = sim.alloc_slot(SlotState::Temp);
        let Some((&first_col, rest_cols)) = cols.split_first() else {
            let zero_off = sim.push_const(F128::zero());
            sim.emit(CompactOpcode::LoadConst, dst, 0, 0, zero_off);
            return EvalResult {
                slot: dst as u8,
                owned: true,
                pinned_node: None,
            };
        };
        if matches!(tables[first_col].factor, SymbolicPortFactor::ConstOne) {
            sim.emit(CompactOpcode::LoadOne, dst, 0, 0, 0);
        } else {
            sim.emit(CompactOpcode::LoadCol, dst, 0, 0, first_col as u32);
        }
        for &col in rest_cols {
            sim.emit(CompactOpcode::AddCol, dst, dst, 0, col as u32);
        }
        return EvalResult {
            slot: dst as u8,
            owned: true,
            pinned_node: None,
        };
    }

    let first_res = eval_node(sim, nodes, tables, pin, uses, su, compounds[0]);
    if compounds.len() == 1 && cols.is_empty() {
        return first_res;
    }

    let acc_slot = if first_res.owned {
        usize::from(first_res.slot)
    } else if let Some(&second) = compounds.get(1) {
        let second_res = eval_node(sim, nodes, tables, pin, uses, su, second);
        let dst = if second_res.owned {
            usize::from(second_res.slot)
        } else {
            sim.alloc_slot(SlotState::Temp)
        };
        sim.emit(
            CompactOpcode::Add,
            dst,
            usize::from(first_res.slot),
            usize::from(second_res.slot),
            0,
        );
        sim.release(first_res);
        if !second_res.owned {
            sim.release(second_res);
        }
        for &child in &compounds[2..] {
            let rhs = eval_node(sim, nodes, tables, pin, uses, su, child);
            sim.emit(CompactOpcode::Add, dst, dst, usize::from(rhs.slot), 0);
            sim.release(rhs);
        }
        for &col in &cols {
            sim.emit(CompactOpcode::AddCol, dst, dst, 0, col as u32);
        }
        return EvalResult {
            slot: dst as u8,
            owned: true,
            pinned_node: None,
        };
    } else {
        let dst = sim.alloc_slot(SlotState::Temp);
        sim.emit(
            CompactOpcode::AddCol,
            dst,
            usize::from(first_res.slot),
            0,
            cols[0] as u32,
        );
        sim.release(first_res);
        for &col in &cols[1..] {
            sim.emit(CompactOpcode::AddCol, dst, dst, 0, col as u32);
        }
        return EvalResult {
            slot: dst as u8,
            owned: true,
            pinned_node: None,
        };
    };

    for &child in &compounds[1..] {
        let rhs = eval_node(sim, nodes, tables, pin, uses, su, child);
        sim.emit(
            CompactOpcode::Add,
            acc_slot,
            acc_slot,
            usize::from(rhs.slot),
            0,
        );
        sim.release(rhs);
    }
    for &col in &cols {
        sim.emit(CompactOpcode::AddCol, acc_slot, acc_slot, 0, col as u32);
    }
    EvalResult {
        slot: acc_slot as u8,
        owned: true,
        pinned_node: None,
    }
}

struct Program {
    ops: Vec<CompactOp>,
    consts: Vec<F128>,
    product_count: usize,
    peak_slots: usize,
    result_slot: usize,
}

impl Program {
    fn improves_on(&self, other: &Self, max_slots: usize, max_consts: usize) -> bool {
        if self.peak_slots > max_slots || self.consts.len() > max_consts {
            return false;
        }
        if self.peak_slots <= COMPACT_HOT_SLOTS && other.peak_slots > COMPACT_HOT_SLOTS {
            return self.product_count <= other.product_count && self.ops.len() <= other.ops.len();
        }
        self.ops.len() <= other.ops.len()
            && self.product_count <= other.product_count
            && (self.product_count < other.product_count || self.ops.len() < other.ops.len())
    }

    fn append(
        self,
        meta: &mut Meta,
        pub_tables: &mut Vec<F128>,
    ) -> Result<ScheduledMemberDag, HostedRecordError> {
        if self.ops.is_empty() {
            return Ok(ScheduledMemberDag {
                ops_at: meta.at()?,
                num_ops: 0,
                result_slot: 0,
                peak_slots: 0,
                product_count: 0,
            });
        }
        if self.result_slot >= self.peak_slots || self.peak_slots > COMPACT_MAX_SLOTS {
            return Err(HostedRecordError::Shape(
                "port member result slot outside live slots",
            ));
        }

        let const_base = offset(pub_tables.len())?;
        pub_tables.extend_from_slice(&self.consts);

        let ops_at = meta.at()?;
        let num_ops = offset(self.ops.len())?;
        for mut op in self.ops {
            let code = op.word0 & 0xff;
            if code == CompactOpcode::LoadConst as u32
                || code == CompactOpcode::MulConst as u32
                || code == CompactOpcode::FmaConst as u32
            {
                op.word1 = const_base
                    .checked_add(op.word1)
                    .ok_or(HostedRecordError::Shape("port metadata offset exceeds u32"))?;
            }
            meta.extend(op.to_words());
        }

        Ok(ScheduledMemberDag {
            ops_at,
            num_ops,
            result_slot: self.result_slot as u8,
            peak_slots: self.peak_slots,
            product_count: self.product_count,
        })
    }
}

fn simulate(
    nodes: &[RecordProductNode],
    active_terms: &[(F128, usize)],
    tables: &[SymbolicPortTable],
    pin: &[bool],
) -> Result<(SimState, usize), HostedRecordError> {
    let uses = compute_uses(nodes, active_terms, pin)?;
    let su = compute_su_needs(nodes, pin);
    let mut sim = SimState::new();
    let mut acc_slot: Option<usize> = None;

    for &(coeff, node_idx) in active_terms {
        if is_const_one(nodes, tables, node_idx) {
            if let Some(acc) = acc_slot {
                let tmp = sim.alloc_slot(SlotState::Temp);
                if coeff == F128::one() {
                    sim.emit(CompactOpcode::LoadOne, tmp, 0, 0, 0);
                } else {
                    let c_off = sim.push_const(coeff);
                    sim.emit(CompactOpcode::LoadConst, tmp, 0, 0, c_off);
                }
                sim.emit(CompactOpcode::Add, acc, acc, tmp, 0);
                sim.free_temp(tmp);
            } else {
                let dst = sim.alloc_slot(SlotState::Temp);
                if coeff == F128::one() {
                    sim.emit(CompactOpcode::LoadOne, dst, 0, 0, 0);
                } else {
                    let c_off = sim.push_const(coeff);
                    sim.emit(CompactOpcode::LoadConst, dst, 0, 0, c_off);
                }
                acc_slot = Some(dst);
            }
            continue;
        }

        if let (Some(acc), RecordProductNode::Column(col)) = (acc_slot, &nodes[node_idx]) {
            if coeff == F128::one() {
                sim.emit(CompactOpcode::AddCol, acc, acc, 0, *col as u32);
                continue;
            }
        }

        let res = eval_node(&mut sim, nodes, tables, pin, &uses, &su, node_idx);
        if let Some(acc) = acc_slot {
            if coeff == F128::one() {
                sim.emit(CompactOpcode::Add, acc, acc, usize::from(res.slot), 0);
            } else {
                let c_off = sim.push_const(coeff);
                sim.emit(
                    CompactOpcode::FmaConst,
                    acc,
                    usize::from(res.slot),
                    0,
                    c_off,
                );
            }
            sim.release(res);
        } else if coeff == F128::one() {
            if res.owned {
                acc_slot = Some(usize::from(res.slot));
            } else {
                // Borrowed pinned slot cannot be clobbered by subsequent terms.
                let dst = sim.alloc_slot(SlotState::Temp);
                let c_off = sim.push_const(F128::one());
                sim.emit(
                    CompactOpcode::MulConst,
                    dst,
                    usize::from(res.slot),
                    0,
                    c_off,
                );
                sim.release(res);
                acc_slot = Some(dst);
            }
        } else {
            let c_off = sim.push_const(coeff);
            if res.owned {
                let dst = usize::from(res.slot);
                sim.emit(CompactOpcode::MulConst, dst, dst, 0, c_off);
                acc_slot = Some(dst);
            } else {
                let dst = sim.alloc_slot(SlotState::Temp);
                sim.emit(
                    CompactOpcode::MulConst,
                    dst,
                    usize::from(res.slot),
                    0,
                    c_off,
                );
                sim.release(res);
                acc_slot = Some(dst);
            }
        }
    }

    let result = acc_slot.ok_or(HostedRecordError::Shape("empty port program"))?;
    Ok((sim, result))
}

impl SimState {
    fn finish(self, result_slot: usize) -> Program {
        Program {
            ops: self.ops,
            consts: self.consts,
            product_count: self.product_count,
            peak_slots: self.peak_slots,
            result_slot,
        }
    }
}

type CarryMatrix = [[Option<usize>; 2]; 2];
type CarryLayers = Vec<CarryMatrix>;

enum ExprNode {
    ConstOne,
    Col(usize),
    Product(Vec<usize>),
    Sum(Vec<(F128, usize)>),
    CarryDfa(CarryLayers),
}

type NormPoly = Vec<(Vec<usize>, u128)>;

struct ExprDag {
    nodes: Vec<ExprNode>,
    col_map: BTreeMap<usize, usize>,
    one_id: Option<usize>,
    memo: BTreeMap<NormPoly, usize>,
    base_cols: usize,
    dfas: Vec<CarryLayers>,
}

impl ExprDag {
    fn new(base_cols: usize, dfas: Vec<CarryLayers>) -> Self {
        Self {
            nodes: Vec::new(),
            col_map: BTreeMap::new(),
            one_id: None,
            memo: BTreeMap::new(),
            base_cols,
            dfas,
        }
    }

    fn one(&mut self) -> usize {
        if let Some(id) = self.one_id {
            return id;
        }
        let id = self.nodes.len();
        self.nodes.push(ExprNode::ConstOne);
        self.one_id = Some(id);
        id
    }

    fn col(&mut self, col: usize) -> usize {
        if let Some(&id) = self.col_map.get(&col) {
            return id;
        }
        let id = self.nodes.len();
        let node = if col < self.base_cols {
            ExprNode::Col(col)
        } else {
            ExprNode::CarryDfa(self.dfas[col - self.base_cols].clone())
        };
        self.nodes.push(node);
        let _ = self.col_map.insert(col, id);
        id
    }

    fn make_prod(&mut self, ids: &[usize]) -> usize {
        let mut flat = Vec::with_capacity(ids.len());
        for &id in ids {
            match &self.nodes[id] {
                ExprNode::ConstOne => {}
                ExprNode::Product(children) => flat.extend_from_slice(children),
                ExprNode::Col(_) | ExprNode::Sum(_) | ExprNode::CarryDfa(_) => flat.push(id),
            }
        }
        match flat.as_slice() {
            [] => self.one(),
            &[only] => only,
            _ => {
                let id = self.nodes.len();
                self.nodes.push(ExprNode::Product(flat));
                id
            }
        }
    }

    fn make_sum(&mut self, sum_terms: Vec<(F128, usize)>) -> usize {
        let mut items: Vec<(F128, Vec<usize>)> = Vec::with_capacity(sum_terms.len());
        for (coeff, nid) in sum_terms {
            if coeff.is_zero() {
                continue;
            }
            match &self.nodes[nid] {
                ExprNode::ConstOne => items.push((coeff, Vec::new())),
                ExprNode::Product(children) => items.push((coeff, children.clone())),
                ExprNode::Col(_) | ExprNode::Sum(_) | ExprNode::CarryDfa(_) => {
                    items.push((coeff, vec![nid]));
                }
            }
        }
        loop {
            let mut freq: BTreeMap<usize, usize> = BTreeMap::new();
            for (_, factors) in &items {
                let mut prev = None;
                let mut sorted = factors.clone();
                sorted.sort_unstable();
                for fid in sorted {
                    if prev != Some(fid) {
                        *freq.entry(fid).or_default() += 1;
                        prev = Some(fid);
                    }
                }
            }
            let Some((&fid, &count)) = freq
                .iter()
                .max_by(|&(a, fa), &(b, fb)| fa.cmp(fb).then_with(|| b.cmp(a)))
            else {
                break;
            };
            if count < 2 {
                break;
            }
            let mut with_f = Vec::new();
            let mut without_f = Vec::new();
            for (coeff, mut factors) in items {
                if let Some(pos) = factors.iter().position(|&x| x == fid) {
                    let _ = factors.remove(pos);
                    with_f.push((coeff, factors));
                } else {
                    without_f.push((coeff, factors));
                }
            }
            let sub_terms: Vec<(F128, usize)> = with_f
                .into_iter()
                .map(|(c, fl)| (c, self.make_prod(&fl)))
                .collect();
            let sub_id = self.make_sum(sub_terms);
            without_f.push((F128::one(), vec![fid, sub_id]));
            items = without_f;
        }
        let final_terms: Vec<(F128, usize)> = items
            .into_iter()
            .map(|(c, fl)| (c, self.make_prod(&fl)))
            .collect();
        match final_terms.as_slice() {
            [] => self.one(),
            &[(c, only)] if c == F128::one() => only,
            _ => {
                let id = self.nodes.len();
                self.nodes.push(ExprNode::Sum(final_terms));
                id
            }
        }
    }

    fn factor(&mut self, terms: Vec<(Vec<usize>, F128)>) -> Option<(F128, usize)> {
        let mut combined: BTreeMap<Vec<usize>, F128> = BTreeMap::new();
        for (cols, coeff) in terms {
            if coeff.is_zero() {
                continue;
            }
            let entry = combined.entry(cols).or_insert_with(F128::zero);
            *entry += coeff;
        }
        let poly: Vec<(Vec<usize>, F128)> =
            combined.into_iter().filter(|(_, c)| !c.is_zero()).collect();
        if poly.is_empty() {
            return Some((F128::zero(), self.one()));
        }
        let scale = pick_factor_scale(&poly);
        let inv = if scale == F128::one() {
            scale
        } else {
            scale.inverse()?
        };
        let norm: NormPoly = poly
            .iter()
            .map(|(cols, c)| (cols.clone(), (*c * inv).to_raw()))
            .collect();
        if let Some(&cached) = self.memo.get(&norm) {
            return Some((scale, cached));
        }
        if norm.len() == 1 {
            let ids: Vec<usize> = norm[0].0.iter().map(|&c| self.col(c)).collect();
            let nid = self.make_prod(&ids);
            let _ = self.memo.insert(norm, nid);
            return Some((scale, nid));
        }

        let common = multiset_intersection(&norm);
        if !common.is_empty() {
            let rest: Vec<(Vec<usize>, F128)> = norm
                .iter()
                .map(|(cols, raw)| (multiset_difference(cols, &common), F128::from_raw(*raw)))
                .collect();
            let (s_r, id_r) = self.factor(rest)?;
            let mut ids: Vec<usize> = common.iter().map(|&c| self.col(c)).collect();
            ids.push(id_r);
            let nid = self.make_prod(&ids);
            if s_r == F128::one() {
                let _ = self.memo.insert(norm, nid);
            }
            return Some((scale * s_r, nid));
        }

        let mut freq: BTreeMap<usize, usize> = BTreeMap::new();
        for (cols, _) in &norm {
            let mut prev = None;
            for &c in cols {
                if prev != Some(c) {
                    *freq.entry(c).or_default() += 1;
                    prev = Some(c);
                }
            }
        }
        let mut best: Option<(usize, (usize, usize))> = None;
        for (&col, &f) in &freq {
            if f < 2 {
                continue;
            }
            let inter_len = matching_intersection_len(&norm, col);
            let score = (inter_len * (f - 1), f);
            let replace = match best {
                None => true,
                Some((best_col, best_score)) => {
                    score > best_score || (score == best_score && col < best_col)
                }
            };
            if replace {
                best = Some((col, score));
            }
        }

        let nid = if let Some((pivot, _)) = best {
            let mut with_x = Vec::new();
            let mut without_x = Vec::new();
            for (cols, raw) in &norm {
                let c = F128::from_raw(*raw);
                if let Some(pos) = cols.iter().position(|&x| x == pivot) {
                    let mut rem = Vec::with_capacity(cols.len() - 1);
                    rem.extend_from_slice(&cols[..pos]);
                    rem.extend_from_slice(&cols[pos + 1..]);
                    with_x.push((rem, c));
                } else {
                    without_x.push((cols.clone(), c));
                }
            }
            let (s_w, id_w) = self.factor(with_x)?;
            let pivot_id = self.col(pivot);
            let p_w = self.make_prod(&[pivot_id, id_w]);
            let (s_o, id_o) = self.factor(without_x)?;
            let mut sum_terms = vec![(s_w, p_w)];
            if let ExprNode::Sum(other) = &self.nodes[id_o] {
                for &(c2, id2) in other {
                    sum_terms.push((s_o * c2, id2));
                }
            } else {
                sum_terms.push((s_o, id_o));
            }
            self.make_sum(sum_terms)
        } else {
            let sum_terms: Vec<(F128, usize)> = norm
                .iter()
                .map(|(cols, raw)| {
                    let ids: Vec<usize> = cols.iter().map(|&c| self.col(c)).collect();
                    (F128::from_raw(*raw), self.make_prod(&ids))
                })
                .collect();
            self.make_sum(sum_terms)
        };
        let _ = self.memo.insert(norm, nid);
        Some((scale, nid))
    }
}

fn pick_factor_scale(poly: &[(Vec<usize>, F128)]) -> F128 {
    if poly.len() == 1 {
        return poly[0].1;
    }
    // Prefer unit scale so terms with coefficient 1 stay Add/AddCol without ratio constants.
    if poly.iter().any(|&(_, c)| c == F128::one()) {
        return F128::one();
    }
    let mut counts: BTreeMap<u128, (usize, usize)> = BTreeMap::new();
    for (idx, &(_, c)) in poly.iter().enumerate() {
        let entry = counts.entry(c.to_raw()).or_insert((0, idx));
        entry.0 += 1;
    }
    let best_raw = counts
        .into_iter()
        .max_by(|&(_, (ca, ia)), &(_, (cb, ib))| ca.cmp(&cb).then_with(|| ib.cmp(&ia)))
        .map_or_else(|| poly[0].1.to_raw(), |(raw, _)| raw);
    F128::from_raw(best_raw)
}

fn head_port_and_shift(tables: &[SymbolicPortTable], col: usize) -> Option<(usize, usize)> {
    let table = tables.get(col)?;
    let Some(PortColumn::Read(Functional::Head { port, .. })) = table.column else {
        return None;
    };
    match &table.factor {
        SymbolicPortFactor::DictPtr { pointer, shift, .. } if *pointer == Pointer::Base(port) => {
            Some((port, *shift))
        }
        _ => None,
    }
}

fn has_head_columns(tables: &[SymbolicPortTable]) -> bool {
    tables
        .iter()
        .any(|t| matches!(t.column, Some(PortColumn::Read(Functional::Head { .. }))))
}

// Reconstructs the minimal 2-state carry automaton (Myhill-Nerode) over sorted chunk shifts.
fn build_carry_dfa(
    head_paths: &[Vec<usize>],
    tables: &[SymbolicPortTable],
    port: usize,
) -> Option<CarryLayers> {
    if head_paths.len() < 2 {
        return None;
    }
    let mut shifts = Vec::new();
    for path in head_paths {
        for &col in path {
            let (p, shift) = head_port_and_shift(tables, col)?;
            if p != port {
                return None;
            }
            shifts.push(shift);
        }
    }
    shifts.sort_unstable();
    shifts.dedup();
    let num_layers = shifts.len();
    if num_layers < 2 {
        return None;
    }
    let mut ordered_paths: Vec<Vec<usize>> = Vec::with_capacity(head_paths.len());
    for path in head_paths {
        if path.len() != num_layers {
            return None;
        }
        let mut ordered = vec![None; num_layers];
        for &col in path {
            let (_, shift) = head_port_and_shift(tables, col)?;
            let pos = shifts.binary_search(&shift).ok()?;
            if ordered[pos].is_some() {
                return None;
            }
            ordered[pos] = Some(col);
        }
        ordered_paths.push(ordered.into_iter().collect::<Option<Vec<usize>>>()?);
    }
    ordered_paths.sort();

    type SuffixSet = Vec<Vec<usize>>;
    let mut cur_states: Vec<SuffixSet> = vec![ordered_paths];
    let mut layers: CarryLayers = Vec::with_capacity(num_layers);
    for _ in 0..num_layers {
        let mut matrix: CarryMatrix = [[None; 2]; 2];
        let mut next_map: BTreeMap<SuffixSet, usize> = BTreeMap::new();
        let mut next_states: Vec<SuffixSet> = Vec::new();
        for (q, suffixes) in cur_states.iter().enumerate() {
            let mut by_col: BTreeMap<usize, SuffixSet> = BTreeMap::new();
            for path in suffixes {
                by_col.entry(path[0]).or_default().push(path[1..].to_vec());
            }
            for (col, mut rest) in by_col {
                rest.sort();
                let next_q = if let Some(&id) = next_map.get(&rest) {
                    id
                } else {
                    let id = next_states.len();
                    if id >= 2 {
                        return None;
                    }
                    let _ = next_map.insert(rest.clone(), id);
                    next_states.push(rest);
                    id
                };
                if matrix[q][next_q].is_some() {
                    return None;
                }
                matrix[q][next_q] = Some(col);
            }
        }
        layers.push(matrix);
        cur_states = next_states;
    }
    if cur_states.len() != 1 || cur_states[0].len() != 1 || !cur_states[0][0].is_empty() {
        return None;
    }
    Some(layers)
}

fn extract_carry_dfas(
    monomials: Vec<(Vec<usize>, F128)>,
    tables: &[SymbolicPortTable],
) -> (Vec<(Vec<usize>, F128)>, Vec<CarryLayers>) {
    let mut combined: BTreeMap<Vec<usize>, F128> = BTreeMap::new();
    for (cols, coeff) in monomials {
        if coeff.is_zero() {
            continue;
        }
        let entry = combined.entry(cols).or_insert_with(F128::zero);
        *entry += coeff;
    }
    let mut groups: BTreeMap<(usize, Vec<usize>, u128), Vec<Vec<usize>>> = BTreeMap::new();
    let mut out: Vec<(Vec<usize>, F128)> = Vec::new();
    for (cols, coeff) in combined {
        if coeff.is_zero() {
            continue;
        }
        let mut head_port: Option<usize> = None;
        let mut mixed_ports = false;
        let mut head_cols = Vec::new();
        let mut prefix_cols = Vec::new();
        for &col in &cols {
            if let Some((port, _)) = head_port_and_shift(tables, col) {
                match head_port {
                    None => head_port = Some(port),
                    Some(prev) if prev != port => mixed_ports = true,
                    Some(_) => {}
                }
                head_cols.push(col);
            } else {
                prefix_cols.push(col);
            }
        }
        if let Some(port) = head_port {
            if !mixed_ports && head_cols.len() >= 2 {
                groups
                    .entry((port, prefix_cols, coeff.to_raw()))
                    .or_default()
                    .push(head_cols);
                continue;
            }
        }
        out.push((cols, coeff));
    }

    let mut dfas: Vec<CarryLayers> = Vec::new();
    let mut dfa_map: BTreeMap<CarryLayers, usize> = BTreeMap::new();
    let base_cols = tables.len();
    for ((port, prefix, raw), head_paths) in groups {
        let coeff = F128::from_raw(raw);
        if let Some(layers) = build_carry_dfa(&head_paths, tables, port) {
            let dfa_idx = if let Some(&idx) = dfa_map.get(&layers) {
                idx
            } else {
                let idx = dfas.len();
                let _ = dfa_map.insert(layers.clone(), idx);
                dfas.push(layers);
                idx
            };
            let mut merged = prefix;
            merged.push(base_cols + dfa_idx);
            out.push((merged, coeff));
        } else {
            for head in head_paths {
                let mut merged = Vec::with_capacity(prefix.len() + head.len());
                merged.extend_from_slice(&prefix);
                merged.extend_from_slice(&head);
                merged.sort_unstable();
                out.push((merged, coeff));
            }
        }
    }
    (out, dfas)
}

fn carry_dfa_peak_slots(layers: &[CarryMatrix]) -> usize {
    let mut peak = 1usize;
    for (idx, m) in layers.iter().enumerate() {
        let need = if idx == 0 {
            usize::from(m[0][0].is_some()) + usize::from(m[0][1].is_some())
        } else {
            let edges = usize::from(m[0][0].is_some())
                + usize::from(m[0][1].is_some())
                + usize::from(m[1][0].is_some())
                + usize::from(m[1][1].is_some());
            match edges {
                0..=2 => 2,
                3 => 3,
                _ => 4,
            }
        };
        peak = peak.max(need);
    }
    peak
}

fn eval_carry_dfa(sim: &mut SimState, layers: &[CarryMatrix]) -> EvalResult {
    let mut cur: [Option<usize>; 2] = [None, None];
    if let Some(first) = layers.first() {
        for (out_idx, &entry) in first[0].iter().enumerate() {
            if let Some(col) = entry {
                let dst = sim.alloc_slot(SlotState::Temp);
                sim.emit(CompactOpcode::LoadCol, dst, 0, 0, col as u32);
                cur[out_idx] = Some(dst);
            }
        }
    }
    for m in layers.iter().skip(1) {
        let mut rem_uses = [0usize; 2];
        for in_idx in 0..2 {
            if cur[in_idx].is_some() {
                rem_uses[in_idx] =
                    usize::from(m[in_idx][0].is_some()) + usize::from(m[in_idx][1].is_some());
                if rem_uses[in_idx] == 0 {
                    if let Some(slot) = cur[in_idx].take() {
                        sim.free_temp(slot);
                    }
                }
            }
        }
        let order: [usize; 2] = if rem_uses[1] <= 1 && rem_uses[0] == 2 {
            [1, 0]
        } else {
            [0, 1]
        };
        let mut next: [Option<usize>; 2] = [None, None];
        for out_idx in order {
            let mut acc: Option<usize> = None;
            for in_idx in 0..2 {
                let (Some(src), Some(col)) = (cur[in_idx], m[in_idx][out_idx]) else {
                    continue;
                };
                rem_uses[in_idx] -= 1;
                if rem_uses[in_idx] == 0 {
                    sim.emit(CompactOpcode::MulCol, src, src, 0, col as u32);
                    cur[in_idx] = None;
                    if let Some(a) = acc {
                        sim.emit(CompactOpcode::Add, a, a, src, 0);
                        sim.free_temp(src);
                    } else {
                        acc = Some(src);
                    }
                } else {
                    let tmp = sim.alloc_slot(SlotState::Temp);
                    sim.emit(CompactOpcode::MulCol, tmp, src, 0, col as u32);
                    if let Some(a) = acc {
                        sim.emit(CompactOpcode::Add, a, a, tmp, 0);
                        sim.free_temp(tmp);
                    } else {
                        acc = Some(tmp);
                    }
                }
            }
            next[out_idx] = acc;
        }
        cur = next;
    }
    if let Some(extra) = cur[1].take() {
        sim.free_temp(extra);
    }
    let dst = cur[0].unwrap_or_else(|| {
        let slot = sim.alloc_slot(SlotState::Temp);
        sim.emit(CompactOpcode::Add, slot, 0, 0, 0);
        slot
    });
    EvalResult {
        slot: dst as u8,
        owned: true,
        pinned_node: None,
    }
}

fn multiset_intersection_two(a: &[usize], b: &[usize]) -> Vec<usize> {
    let mut out = Vec::new();
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            Ordering::Less => i += 1,
            Ordering::Greater => j += 1,
            Ordering::Equal => {
                out.push(a[i]);
                i += 1;
                j += 1;
            }
        }
    }
    out
}

fn multiset_intersection(poly: &NormPoly) -> Vec<usize> {
    let Some((first, rest)) = poly.split_first() else {
        return Vec::new();
    };
    let mut acc = first.0.clone();
    for (cols, _) in rest {
        acc = multiset_intersection_two(&acc, cols);
        if acc.is_empty() {
            break;
        }
    }
    acc
}

fn multiset_difference(cols: &[usize], common: &[usize]) -> Vec<usize> {
    let mut out = Vec::with_capacity(cols.len().saturating_sub(common.len()));
    let mut j = 0;
    for &c in cols {
        if j < common.len() && c == common[j] {
            j += 1;
        } else {
            out.push(c);
        }
    }
    out
}

fn matching_intersection_len(poly: &NormPoly, col: usize) -> usize {
    let mut acc: Option<Vec<usize>> = None;
    for (cols, _) in poly {
        if cols.binary_search(&col).is_ok() {
            acc = Some(match acc {
                None => cols.clone(),
                Some(prev) => multiset_intersection_two(&prev, cols),
            });
        }
    }
    acc.as_ref().map_or(0, Vec::len)
}

fn expand_monomials(
    nodes: &[RecordProductNode],
    tables: &[SymbolicPortTable],
    idx: usize,
    coeff: F128,
    out: &mut Vec<(Vec<usize>, F128)>,
) -> bool {
    if coeff.is_zero() {
        return true;
    }
    let Some(node) = nodes.get(idx) else {
        return false;
    };
    match node {
        RecordProductNode::Column(col) => {
            let Some(table) = tables.get(*col) else {
                return false;
            };
            let cols = if matches!(table.factor, SymbolicPortFactor::ConstOne) {
                Vec::new()
            } else {
                vec![*col]
            };
            out.push((cols, coeff));
            out.len() <= MAX_EXPANDED_MONOMIALS
        }
        RecordProductNode::Sum(children) => {
            for &ch in children {
                if !expand_monomials(nodes, tables, ch, coeff, out) {
                    return false;
                }
            }
            true
        }
        RecordProductNode::Product2(a, b) => {
            expand_product_monomials(nodes, tables, &[*a, *b], coeff, out)
        }
        RecordProductNode::Product(children) => {
            expand_product_monomials(nodes, tables, children, coeff, out)
        }
    }
}

fn expand_product_monomials(
    nodes: &[RecordProductNode],
    tables: &[SymbolicPortTable],
    children: &[usize],
    coeff: F128,
    out: &mut Vec<(Vec<usize>, F128)>,
) -> bool {
    let mut current: Vec<(Vec<usize>, F128)> = vec![(Vec::new(), coeff)];
    for &ch in children {
        let mut sub = Vec::new();
        if !expand_monomials(nodes, tables, ch, F128::one(), &mut sub) {
            return false;
        }
        let size = current.len().saturating_mul(sub.len());
        if size > MAX_EXPANDED_MONOMIALS {
            return false;
        }
        let mut next = Vec::with_capacity(size);
        for (f1, c1) in &current {
            for (f2, c2) in &sub {
                let mut merged = Vec::with_capacity(f1.len() + f2.len());
                merged.extend_from_slice(f1);
                merged.extend_from_slice(f2);
                merged.sort_unstable();
                next.push((merged, *c1 * *c2));
            }
        }
        current = next;
    }
    out.extend(current);
    out.len() <= MAX_EXPANDED_MONOMIALS
}

fn expr_uses(dag: &ExprDag, root: usize, pin: &[bool]) -> Vec<usize> {
    let mut uses = vec![0usize; dag.nodes.len()];
    let mut expanded = vec![false; dag.nodes.len()];
    let mut stack = vec![root];
    while let Some(idx) = stack.pop() {
        uses[idx] += 1;
        if pin[idx] {
            if expanded[idx] {
                continue;
            }
            expanded[idx] = true;
        }
        match &dag.nodes[idx] {
            ExprNode::ConstOne | ExprNode::Col(_) | ExprNode::CarryDfa(_) => {}
            ExprNode::Product(children) => stack.extend_from_slice(children),
            ExprNode::Sum(terms) => stack.extend(terms.iter().map(|&(_, ch)| ch)),
        }
    }
    uses
}

fn expr_su(dag: &ExprDag, pin: &[bool]) -> Vec<usize> {
    let mut su = vec![1usize; dag.nodes.len()];
    for (idx, node) in dag.nodes.iter().enumerate() {
        let combine = |children: &[usize]| {
            let mut needs: Vec<usize> = children
                .iter()
                .copied()
                .filter(|&c| {
                    !matches!(dag.nodes[c], ExprNode::ConstOne | ExprNode::Col(_)) && !pin[c]
                })
                .map(|c| su[c])
                .collect();
            if needs.is_empty() {
                return 1;
            }
            needs.sort_unstable_by(|a, b| b.cmp(a));
            let mut peak = needs[0];
            for &n in &needs[1..] {
                peak = peak.max(1 + n);
            }
            peak
        };
        su[idx] = match node {
            ExprNode::ConstOne | ExprNode::Col(_) => 1,
            ExprNode::CarryDfa(layers) => carry_dfa_peak_slots(layers),
            ExprNode::Product(children) => combine(children),
            ExprNode::Sum(terms) => {
                let ids: Vec<usize> = terms.iter().map(|&(_, ch)| ch).collect();
                combine(&ids)
            }
        };
    }
    su
}

fn eval_expr_node(
    sim: &mut SimState,
    dag: &ExprDag,
    pin: &[bool],
    uses: &[usize],
    su: &[usize],
    idx: usize,
) -> EvalResult {
    if pin[idx] {
        if let Some(&slot) = sim.node_slot.get(&idx) {
            return EvalResult {
                slot: slot as u8,
                owned: false,
                pinned_node: Some(idx),
            };
        }
    }

    let computed = match &dag.nodes[idx] {
        ExprNode::ConstOne => {
            let dst = sim.alloc_slot(SlotState::Temp);
            sim.emit(CompactOpcode::LoadOne, dst, 0, 0, 0);
            EvalResult {
                slot: dst as u8,
                owned: true,
                pinned_node: None,
            }
        }
        ExprNode::Col(col) => {
            let dst = sim.alloc_slot(SlotState::Temp);
            sim.emit(CompactOpcode::LoadCol, dst, 0, 0, *col as u32);
            EvalResult {
                slot: dst as u8,
                owned: true,
                pinned_node: None,
            }
        }
        ExprNode::CarryDfa(layers) => eval_carry_dfa(sim, layers),
        ExprNode::Product(children) => {
            let mut compounds = Vec::new();
            let mut cols = Vec::new();
            for &ch in children {
                match &dag.nodes[ch] {
                    ExprNode::ConstOne => {}
                    ExprNode::Col(col) => cols.push(*col),
                    ExprNode::Product(_) | ExprNode::Sum(_) | ExprNode::CarryDfa(_) => {
                        compounds.push(ch);
                    }
                }
            }
            compounds.sort_unstable_by(|&a, &b| {
                let ca = sim.node_slot.contains_key(&a);
                let cb = sim.node_slot.contains_key(&b);
                ca.cmp(&cb)
                    .then_with(|| su[b].cmp(&su[a]))
                    .then_with(|| a.cmp(&b))
            });
            if compounds.is_empty() {
                let dst = sim.alloc_slot(SlotState::Temp);
                if let Some((&first, rest)) = cols.split_first() {
                    sim.emit(CompactOpcode::LoadCol, dst, 0, 0, first as u32);
                    for &col in rest {
                        sim.emit(CompactOpcode::MulCol, dst, dst, 0, col as u32);
                    }
                } else {
                    sim.emit(CompactOpcode::LoadOne, dst, 0, 0, 0);
                }
                EvalResult {
                    slot: dst as u8,
                    owned: true,
                    pinned_node: None,
                }
            } else {
                let first_res = eval_expr_node(sim, dag, pin, uses, su, compounds[0]);
                if compounds.len() == 1 && cols.is_empty() {
                    first_res
                } else if first_res.owned {
                    let acc = usize::from(first_res.slot);
                    for &ch in &compounds[1..] {
                        let rhs = eval_expr_node(sim, dag, pin, uses, su, ch);
                        sim.emit(CompactOpcode::Mul, acc, acc, usize::from(rhs.slot), 0);
                        sim.release(rhs);
                    }
                    for &col in &cols {
                        sim.emit(CompactOpcode::MulCol, acc, acc, 0, col as u32);
                    }
                    EvalResult {
                        slot: acc as u8,
                        owned: true,
                        pinned_node: None,
                    }
                } else if let Some(&second) = compounds.get(1) {
                    let second_res = eval_expr_node(sim, dag, pin, uses, su, second);
                    let dst = if second_res.owned {
                        usize::from(second_res.slot)
                    } else {
                        sim.alloc_slot(SlotState::Temp)
                    };
                    sim.emit(
                        CompactOpcode::Mul,
                        dst,
                        usize::from(first_res.slot),
                        usize::from(second_res.slot),
                        0,
                    );
                    sim.release(first_res);
                    if !second_res.owned {
                        sim.release(second_res);
                    }
                    for &ch in &compounds[2..] {
                        let rhs = eval_expr_node(sim, dag, pin, uses, su, ch);
                        sim.emit(CompactOpcode::Mul, dst, dst, usize::from(rhs.slot), 0);
                        sim.release(rhs);
                    }
                    for &col in &cols {
                        sim.emit(CompactOpcode::MulCol, dst, dst, 0, col as u32);
                    }
                    EvalResult {
                        slot: dst as u8,
                        owned: true,
                        pinned_node: None,
                    }
                } else {
                    let dst = sim.alloc_slot(SlotState::Temp);
                    sim.emit(
                        CompactOpcode::MulCol,
                        dst,
                        usize::from(first_res.slot),
                        0,
                        cols[0] as u32,
                    );
                    sim.release(first_res);
                    for &col in &cols[1..] {
                        sim.emit(CompactOpcode::MulCol, dst, dst, 0, col as u32);
                    }
                    EvalResult {
                        slot: dst as u8,
                        owned: true,
                        pinned_node: None,
                    }
                }
            }
        }
        ExprNode::Sum(terms) => {
            let mut items = terms.clone();
            items.sort_unstable_by(|&(_, a), &(_, b)| {
                let leaf_a = matches!(dag.nodes[a], ExprNode::ConstOne | ExprNode::Col(_));
                let leaf_b = matches!(dag.nodes[b], ExprNode::ConstOne | ExprNode::Col(_));
                let ca = sim.node_slot.contains_key(&a);
                let cb = sim.node_slot.contains_key(&b);
                leaf_a
                    .cmp(&leaf_b)
                    .then_with(|| ca.cmp(&cb))
                    .then_with(|| su[b].cmp(&su[a]))
                    .then_with(|| a.cmp(&b))
            });
            let mut acc_slot: Option<usize> = None;
            for (coeff, ch) in items {
                match (&dag.nodes[ch], acc_slot) {
                    (ExprNode::ConstOne, Some(acc)) => {
                        let tmp = sim.alloc_slot(SlotState::Temp);
                        if coeff == F128::one() {
                            sim.emit(CompactOpcode::LoadOne, tmp, 0, 0, 0);
                        } else {
                            let c_off = sim.push_const(coeff);
                            sim.emit(CompactOpcode::LoadConst, tmp, 0, 0, c_off);
                        }
                        sim.emit(CompactOpcode::Add, acc, acc, tmp, 0);
                        sim.free_temp(tmp);
                    }
                    (ExprNode::ConstOne, None) => {
                        let dst = sim.alloc_slot(SlotState::Temp);
                        if coeff == F128::one() {
                            sim.emit(CompactOpcode::LoadOne, dst, 0, 0, 0);
                        } else {
                            let c_off = sim.push_const(coeff);
                            sim.emit(CompactOpcode::LoadConst, dst, 0, 0, c_off);
                        }
                        acc_slot = Some(dst);
                    }
                    (ExprNode::Col(col), Some(acc)) if coeff == F128::one() => {
                        sim.emit(CompactOpcode::AddCol, acc, acc, 0, *col as u32);
                    }
                    _ => {
                        let res = eval_expr_node(sim, dag, pin, uses, su, ch);
                        if let Some(acc) = acc_slot {
                            if coeff == F128::one() {
                                sim.emit(CompactOpcode::Add, acc, acc, usize::from(res.slot), 0);
                            } else {
                                let c_off = sim.push_const(coeff);
                                sim.emit(
                                    CompactOpcode::FmaConst,
                                    acc,
                                    usize::from(res.slot),
                                    0,
                                    c_off,
                                );
                            }
                            sim.release(res);
                        } else if coeff == F128::one() {
                            if res.owned {
                                acc_slot = Some(usize::from(res.slot));
                            } else {
                                let dst = sim.alloc_slot(SlotState::Temp);
                                let c_off = sim.push_const(F128::one());
                                sim.emit(
                                    CompactOpcode::MulConst,
                                    dst,
                                    usize::from(res.slot),
                                    0,
                                    c_off,
                                );
                                sim.release(res);
                                acc_slot = Some(dst);
                            }
                        } else {
                            let c_off = sim.push_const(coeff);
                            if res.owned {
                                let dst = usize::from(res.slot);
                                sim.emit(CompactOpcode::MulConst, dst, dst, 0, c_off);
                                acc_slot = Some(dst);
                            } else {
                                let dst = sim.alloc_slot(SlotState::Temp);
                                sim.emit(
                                    CompactOpcode::MulConst,
                                    dst,
                                    usize::from(res.slot),
                                    0,
                                    c_off,
                                );
                                sim.release(res);
                                acc_slot = Some(dst);
                            }
                        }
                    }
                }
            }
            let acc = acc_slot.unwrap_or_else(|| {
                let dst = sim.alloc_slot(SlotState::Temp);
                sim.emit(CompactOpcode::Add, dst, 0, 0, 0);
                dst
            });
            EvalResult {
                slot: acc as u8,
                owned: true,
                pinned_node: None,
            }
        }
    };

    if pin[idx] && uses[idx] > 1 {
        let slot = if computed.owned {
            usize::from(computed.slot)
        } else {
            let dst = sim.alloc_slot(SlotState::Temp);
            let one_off = sim.push_const(F128::one());
            sim.emit(
                CompactOpcode::MulConst,
                dst,
                usize::from(computed.slot),
                0,
                one_off,
            );
            sim.release(computed);
            dst
        };
        sim.slots[slot] = SlotState::Pinned {
            node: idx,
            remaining: uses[idx],
        };
        let _ = sim.node_slot.insert(idx, slot);
        let _ = sim.pin_birth.insert(idx, sim.ops.len());
        return EvalResult {
            slot: slot as u8,
            owned: false,
            pinned_node: Some(idx),
        };
    }
    computed
}

fn factor_program_with_limit(
    nodes: &[RecordProductNode],
    active_terms: &[(F128, usize)],
    tables: &[SymbolicPortTable],
    max_slots: usize,
) -> Option<Program> {
    let mut monomials = Vec::with_capacity(active_terms.len());
    for &(coeff, root) in active_terms {
        if !expand_monomials(nodes, tables, root, coeff, &mut monomials) {
            return None;
        }
    }
    let (reduced, dfas) = extract_carry_dfas(monomials, tables);
    let mut dag = ExprDag::new(tables.len(), dfas);
    let (scale, root) = dag.factor(reduced)?;
    if scale.is_zero() {
        return Some(Program {
            ops: Vec::new(),
            consts: Vec::new(),
            product_count: 0,
            peak_slots: 0,
            result_slot: 0,
        });
    }
    let init_uses = expr_uses(&dag, root, &vec![true; dag.nodes.len()]);
    let mut pin: Vec<bool> = dag
        .nodes
        .iter()
        .enumerate()
        .map(|(i, n)| !matches!(n, ExprNode::ConstOne | ExprNode::Col(_)) && init_uses[i] > 1)
        .collect();
    loop {
        let uses = expr_uses(&dag, root, &pin);
        let su = expr_su(&dag, &pin);
        let mut sim = SimState::new();
        let res = if matches!(dag.nodes[root], ExprNode::ConstOne) && scale != F128::one() {
            let dst = sim.alloc_slot(SlotState::Temp);
            let c_off = sim.push_const(scale);
            sim.emit(CompactOpcode::LoadConst, dst, 0, 0, c_off);
            EvalResult {
                slot: dst as u8,
                owned: true,
                pinned_node: None,
            }
        } else {
            let mut r = eval_expr_node(&mut sim, &dag, &pin, &uses, &su, root);
            if scale != F128::one() {
                let c_off = sim.push_const(scale);
                if r.owned {
                    let dst = usize::from(r.slot);
                    sim.emit(CompactOpcode::MulConst, dst, dst, 0, c_off);
                } else {
                    let dst = sim.alloc_slot(SlotState::Temp);
                    sim.emit(CompactOpcode::MulConst, dst, usize::from(r.slot), 0, c_off);
                    sim.release(r);
                    r = EvalResult {
                        slot: dst as u8,
                        owned: true,
                        pinned_node: None,
                    };
                }
            }
            r
        };
        if sim.peak_slots <= max_slots {
            return Some(sim.finish(usize::from(res.slot)));
        }
        let victim = sim
            .peak_pinned
            .iter()
            .copied()
            .filter(|&n| pin[n])
            .min_by_key(|&n| (sim.pin_birth.get(&n).copied().unwrap_or(usize::MAX), n))?;
        pin[victim] = false;
    }
}

fn best_program_with_limit(
    nodes: &[RecordProductNode],
    active_terms: &[(F128, usize)],
    tables: &[SymbolicPortTable],
    max_slots: usize,
    max_consts: usize,
) -> Result<Program, HostedRecordError> {
    let plain = bounded_program_with_limit(nodes, active_terms, tables, max_slots)?;
    Ok(pick_factored_or_plain(
        plain,
        nodes,
        active_terms,
        tables,
        max_slots,
        max_consts,
    ))
}

fn pick_factored_or_plain(
    plain: Program,
    nodes: &[RecordProductNode],
    active_terms: &[(F128, usize)],
    tables: &[SymbolicPortTable],
    max_slots: usize,
    max_consts: usize,
) -> Program {
    let force_factor = plain.peak_slots > COMPACT_HOT_SLOTS || has_head_columns(tables);
    if (!force_factor && plain.product_count < FACTOR_MIN_PRODUCTS) || active_terms.len() < 2 {
        return plain;
    }
    // A gated group reserves one extra slot for the outer accumulator.
    let reserved = COMPACT_MAX_SLOTS - max_slots;
    let hot_limit = max_slots.min(COMPACT_HOT_SLOTS.saturating_sub(reserved));
    if let Some(factored) = factor_program_with_limit(nodes, active_terms, tables, hot_limit) {
        if factored.improves_on(&plain, hot_limit, max_consts) {
            return factored;
        }
    }
    plain
}

struct FactoredDag {
    nodes: Vec<RecordProductNode>,
    terms: Vec<(F128, usize)>,
}

// Factor c * P * (f0 + ... + fn) only for identical coefficients and remaining
// factors. Folded flags need not be Boolean or mutually exclusive.
fn build_factored_flag_dag(
    nodes: &[RecordProductNode],
    terms: &[(F128, usize)],
    tables: &[SymbolicPortTable],
) -> Option<FactoredDag> {
    if terms.len() < 2 {
        return None;
    }
    let mut groups = BTreeMap::<(u128, Vec<usize>), Vec<usize>>::new();
    for &(coeff, root) in terms {
        let mut cols = Vec::new();
        flatten_product_cols(nodes, tables, root, &mut cols)?;
        let at = cols
            .iter()
            .position(|&c| matches!(tables[c].factor, SymbolicPortFactor::Flag { .. }))?;
        let flag = cols.swap_remove(at);
        cols.sort_unstable();
        groups.entry((coeff.to_raw(), cols)).or_default().push(flag);
    }
    if groups.len() == terms.len() {
        return None;
    }

    let mut dag: Vec<_> = (0..tables.len()).map(RecordProductNode::Column).collect();
    let mut sums = BTreeMap::new();
    let mut factored = Vec::with_capacity(groups.len());
    for ((raw, mut cols), mut flags) in groups {
        flags.sort_unstable();
        let selector = if flags.len() == 1 {
            flags[0]
        } else {
            *sums.entry(flags.clone()).or_insert_with(|| {
                let id = dag.len();
                dag.push(RecordProductNode::Sum(flags));
                id
            })
        };
        cols.push(selector);
        factored.push((F128::from_raw(raw), dag.len()));
        dag.push(RecordProductNode::Product(cols));
    }
    // At most one pinned slot per sum, one running product and the accumulator.
    if sums.len() + 2 > COMPACT_MAX_SLOTS {
        return None;
    }
    Some(FactoredDag {
        nodes: dag,
        terms: factored,
    })
}

fn gate_priority(table: &SymbolicPortTable) -> Option<u8> {
    match &table.factor {
        SymbolicPortFactor::Flag { .. } => Some(0),
        SymbolicPortFactor::Word { .. } => Some(1),
        SymbolicPortFactor::ConstLane { values } if values.iter().any(Zero::is_zero) => Some(2),
        _ => None,
    }
}

type Gate = (u8, usize);

// A zero factor kills a product. A sum can only inherit a gate shared by every summand.
fn compute_node_gates(
    nodes: &[RecordProductNode],
    tables: &[SymbolicPortTable],
) -> Result<Vec<BTreeSet<Gate>>, HostedRecordError> {
    let mut gates: Vec<BTreeSet<Gate>> = Vec::with_capacity(nodes.len());
    for node in nodes {
        let prior = |i: usize| {
            gates
                .get(i)
                .ok_or(HostedRecordError::Shape("non-topological port DAG"))
        };
        let mut set = BTreeSet::new();
        match node {
            RecordProductNode::Column(col) => {
                let table = tables
                    .get(*col)
                    .ok_or(HostedRecordError::Shape("port DAG column out of bounds"))?;
                if let Some(priority) = gate_priority(table) {
                    let _ = set.insert((priority, *col));
                }
            }
            RecordProductNode::Product2(a, b) => {
                set.extend(prior(*a)?);
                set.extend(prior(*b)?);
            }
            RecordProductNode::Product(children) => {
                for &child in children {
                    set.extend(prior(child)?);
                }
            }
            RecordProductNode::Sum(children) => {
                if let Some((&first, rest)) = children.split_first() {
                    set.clone_from(prior(first)?);
                    for &child in rest {
                        let other = prior(child)?;
                        set.retain(|gate| other.contains(gate));
                    }
                }
            }
        }
        gates.push(set);
    }
    Ok(gates)
}

fn common_gates(terms: &[(F128, usize)], gates: &[BTreeSet<Gate>]) -> Vec<usize> {
    gates[terms[0].1]
        .iter()
        .copied()
        .filter(|gate| {
            terms[1..]
                .iter()
                .all(|&(_, root)| gates[root].contains(gate))
        })
        .take(MAX_GROUP_GATES)
        .map(|(_, col)| col)
        .collect()
}

// All guards jump past the whole group, including its accumulator update.
fn emit_gates(ops: &mut Vec<CompactOp>, gates: &[usize], body_len: usize) -> bool {
    let end = gates.len() + body_len;
    for (i, &gate) in gates.iter().enumerate() {
        let Ok(skip) = u16::try_from(end - i - 1) else {
            return false;
        };
        ops.push(CompactOp::skip_if_col_zero(skip, gate as u32));
    }
    true
}

fn remap_slot(slot: usize, acc_slot: usize) -> usize {
    slot + usize::from(slot >= acc_slot)
}

fn remap_op(
    op: CompactOp,
    acc_slot: usize,
    const_map: &[u32],
) -> Result<CompactOp, HostedRecordError> {
    let code = op.word0 & 0xff;
    if code == CompactOpcode::SkipIfColZero as u32 {
        return Ok(op);
    }
    let dst = remap_slot(((op.word0 >> 8) & 0xff) as usize, acc_slot) as u32;
    let src_a_raw = ((op.word0 >> 16) & 0xff) as usize;
    let src_b_raw = ((op.word0 >> 24) & 0xff) as usize;
    let (src_a, src_b) = if code == CompactOpcode::Add as u32 || code == CompactOpcode::Mul as u32 {
        (
            remap_slot(src_a_raw, acc_slot) as u32,
            remap_slot(src_b_raw, acc_slot) as u32,
        )
    } else if code == CompactOpcode::AddCol as u32
        || code == CompactOpcode::MulCol as u32
        || code == CompactOpcode::MulConst as u32
        || code == CompactOpcode::FmaConst as u32
    {
        (remap_slot(src_a_raw, acc_slot) as u32, src_b_raw as u32)
    } else {
        (src_a_raw as u32, src_b_raw as u32)
    };
    let word1 = if code == CompactOpcode::LoadConst as u32
        || code == CompactOpcode::MulConst as u32
        || code == CompactOpcode::FmaConst as u32
    {
        *const_map
            .get(op.word1 as usize)
            .ok_or(HostedRecordError::Shape(
                "port constant offset out of bounds",
            ))?
    } else {
        op.word1
    };
    Ok(CompactOp {
        word0: code | (dst << 8) | (src_a << 16) | (src_b << 24),
        word1,
    })
}

fn schedule_gated(
    nodes: &[RecordProductNode],
    active_terms: &[(F128, usize)],
    tables: &[SymbolicPortTable],
    base: &Program,
    max_consts: usize,
) -> Result<Option<Program>, HostedRecordError> {
    if base.ops.is_empty() {
        return Ok(None);
    }
    let node_gates = compute_node_gates(nodes, tables)?;
    let mut ungated: Vec<(F128, usize)> = Vec::new();
    let mut groups: BTreeMap<Gate, Vec<(F128, usize)>> = BTreeMap::new();
    for &(coeff, root) in active_terms {
        match node_gates[root].first().copied() {
            Some(key) => groups.entry(key).or_default().push((coeff, root)),
            None => ungated.push((coeff, root)),
        }
    }
    if groups.is_empty() {
        return Ok(None);
    }

    if ungated.is_empty() && groups.len() == 1 {
        if base.product_count < SKIP_MIN_PRODUCTS {
            return Ok(None);
        }
        let common = common_gates(active_terms, &node_gates);
        let mut ops = Vec::with_capacity(base.ops.len() + common.len() + 1);
        // x + x clears the result even when a previous member used this slot.
        let dst = base.result_slot as u8;
        ops.push(CompactOp::encode(CompactOpcode::Add, dst, 0, 0, 0));
        if !emit_gates(&mut ops, &common, base.ops.len()) {
            return Ok(None);
        }
        ops.extend_from_slice(&base.ops);
        return Ok(Some(Program {
            ops,
            consts: base.consts.clone(),
            product_count: base.product_count,
            peak_slots: base.peak_slots.max(base.result_slot + 1),
            result_slot: base.result_slot,
        }));
    }

    let mut surviving: Vec<(Vec<usize>, Program)> = Vec::new();
    for (_, group_terms) in groups {
        let common = common_gates(&group_terms, &node_gates);
        match best_program_with_limit(
            nodes,
            &group_terms,
            tables,
            COMPACT_MAX_SLOTS - 1,
            max_consts,
        ) {
            Ok(prog) if prog.ops.is_empty() => {}
            Ok(prog) if prog.product_count >= SKIP_MIN_PRODUCTS => {
                surviving.push((common, prog));
            }
            Ok(_) | Err(_) => ungated.extend(group_terms),
        }
    }
    if surviving.is_empty() {
        return Ok(None);
    }

    let surviving_count = surviving.len();
    let mut combined = if ungated.is_empty() {
        Program {
            ops: vec![CompactOp::encode(CompactOpcode::Add, 0, 0, 0, 0)],
            consts: Vec::new(),
            product_count: 0,
            peak_slots: 1,
            result_slot: 0,
        }
    } else {
        let Ok(program) =
            best_program_with_limit(nodes, &ungated, tables, COMPACT_MAX_SLOTS, max_consts)
        else {
            return Ok(None);
        };
        if program.ops.is_empty() {
            Program {
                ops: vec![CompactOp::encode(CompactOpcode::Add, 0, 0, 0, 0)],
                consts: Vec::new(),
                product_count: 0,
                peak_slots: 1,
                result_slot: 0,
            }
        } else {
            program
        }
    };
    let acc_slot = combined.result_slot;

    for (common, group_prog) in surviving {
        if !emit_gates(&mut combined.ops, &common, group_prog.ops.len() + 1) {
            return Ok(None);
        }
        let mut const_map = Vec::with_capacity(group_prog.consts.len());
        for c in group_prog.consts {
            let mapped = if let Some(pos) = combined.consts.iter().position(|&x| x == c) {
                offset(pos)?
            } else {
                let idx = offset(combined.consts.len())?;
                combined.consts.push(c);
                idx
            };
            const_map.push(mapped);
        }
        for op in group_prog.ops {
            combined.ops.push(remap_op(op, acc_slot, &const_map)?);
        }
        let remapped_res = remap_slot(group_prog.result_slot, acc_slot);
        combined.ops.push(CompactOp::encode(
            CompactOpcode::Add,
            acc_slot as u8,
            acc_slot as u8,
            remapped_res as u8,
            0,
        ));
        combined.product_count += group_prog.product_count;
        combined.peak_slots = combined.peak_slots.max(group_prog.peak_slots + 1);
    }

    let op_limit = base.ops.len() + base.ops.len() / 2 + 4 * surviving_count;
    let hot_demotion =
        base.peak_slots <= COMPACT_HOT_SLOTS && combined.peak_slots > COMPACT_HOT_SLOTS;
    if combined.peak_slots > COMPACT_MAX_SLOTS
        || hot_demotion
        || combined.consts.len() > max_consts
        || combined.ops.len() > op_limit
    {
        return Ok(None);
    }
    Ok(Some(combined))
}

fn bounded_program_with_limit(
    nodes: &[RecordProductNode],
    active_terms: &[(F128, usize)],
    tables: &[SymbolicPortTable],
    max_slots: usize,
) -> Result<Program, HostedRecordError> {
    // Start by pinning every multi-use compound node, then selectively unpin longest-lived
    // pinned nodes at the peak until `peak_slots <= max_slots`.
    let initial_pin = vec![true; nodes.len()];
    let initial_uses = compute_uses(nodes, active_terms, &initial_pin)?;
    let mut pin: Vec<bool> = nodes
        .iter()
        .enumerate()
        .map(|(i, n)| !matches!(n, RecordProductNode::Column(_)) && initial_uses[i] > 1)
        .collect();

    loop {
        let (sim, result) = simulate(nodes, active_terms, tables, &pin)?;
        if sim.peak_slots <= max_slots {
            return Ok(sim.finish(result));
        }
        // Evict the oldest-born (longest-span) pinned compound node active at peak pressure.
        let victim = sim
            .peak_pinned
            .iter()
            .copied()
            .filter(|&n| pin[n])
            .min_by_key(|&n| (sim.pin_birth.get(&n).copied().unwrap_or(usize::MAX), n));
        let Some(victim) = victim else {
            return Err(HostedRecordError::Shape(
                "port member DAG exceeds live F128 slot budget",
            ));
        };
        pin[victim] = false;
    }
}

/// Compiles one member's `RecordProductNode` DAG and ungrouped terms into register-bounded
/// `CompactOp` bytecode (`peak_slots <= COMPACT_MAX_SLOTS`), appending constants to
/// `pub_tables` and instructions to `meta`.
pub fn schedule_member_dag(
    nodes: &[RecordProductNode],
    terms: &[(F128, usize)],
    tables: &[SymbolicPortTable],
    meta: &mut Meta,
    pub_tables: &mut Vec<F128>,
) -> Result<ScheduledMemberDag, HostedRecordError> {
    if let Some(matched) = try_match_group_flags(nodes, terms, tables, meta, pub_tables)? {
        return Ok(matched);
    }

    let active_terms: Vec<(F128, usize)> = terms
        .iter()
        .copied()
        .filter(|(c, _)| !c.is_zero())
        .collect();
    if active_terms.is_empty() {
        return Ok(ScheduledMemberDag {
            ops_at: meta.at()?,
            num_ops: 0,
            result_slot: 0,
            peak_slots: 0,
            product_count: 0,
        });
    }

    let plain = bounded_program_with_limit(nodes, &active_terms, tables, COMPACT_MAX_SLOTS)?;
    let max_consts = plain.consts.len().max(active_terms.len());
    let best_plain = pick_factored_or_plain(
        plain,
        nodes,
        &active_terms,
        tables,
        COMPACT_MAX_SLOTS,
        max_consts,
    );
    if let Some(dag) = build_factored_flag_dag(nodes, &active_terms, tables) {
        let (dn, dt) = (&dag.nodes, &dag.terms);
        let folded = best_program_with_limit(dn, dt, tables, COMPACT_MAX_SLOTS, max_consts)?;
        let hot_ok =
            folded.peak_slots <= COMPACT_HOT_SLOTS || best_plain.peak_slots > COMPACT_HOT_SLOTS;
        if hot_ok
            && folded.product_count <= best_plain.product_count
            && folded.ops.len() <= best_plain.ops.len()
            && folded.consts.len() <= max_consts
        {
            return schedule_gated(&dag.nodes, &dag.terms, tables, &folded, max_consts)?
                .unwrap_or(folded)
                .append(meta, pub_tables);
        }
    }
    schedule_gated(nodes, &active_terms, tables, &best_plain, max_consts)?
        .unwrap_or(best_plain)
        .append(meta, pub_tables)
}
