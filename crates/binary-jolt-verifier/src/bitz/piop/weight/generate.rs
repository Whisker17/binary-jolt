//! Derives every [`RectanglePlan`] from the catalog and renders the committed
//! table `plans.rs`. [`plans_are_generated`] fails when the table is stale;
//! regenerate it with
//! `BITZ_WRITE_PLANS=1 cargo nextest run -p binary-jolt-verifier -E 'test(plans_are_generated)'`.

use std::collections::BTreeMap;
use std::fmt::Write;

use binary_jolt_arith::integer::{MOpcode, Operand};

use super::super::claims::{claim_index, slot_form, Side};
use super::super::layout::columns_for_width;
use super::Scaled;
use crate::bitz::plan::Part;

/// A signed aligned block: `(sign, height, start)`.
pub(super) type Block = (i64, usize, u64);

/// Solved [`cover`] subproblems by `(height, start, low, high)`, shared by every
/// plan: the answer depends on nothing else.
pub(super) type Covers = BTreeMap<(usize, u64, u64, u64), Vec<Block>>;

/// The least signed aligned blocks covering `[low, high)` inside the node of
/// height `height` at `start`. Each split node either covers its two halves
/// separately or adds the whole node and subtracts the complement; ties take
/// the split. Each subproblem is solved once into `memo`.
pub(super) fn cover(
    memo: &mut Covers,
    height: usize,
    start: u64,
    low: u64,
    high: u64,
) -> Vec<Block> {
    let end = start + (1 << height);
    let (low, high) = (low.max(start), high.min(end));
    if low >= high {
        return Vec::new();
    }
    if low == start && high == end {
        return vec![(1, height, start)];
    }
    if let Some(blocks) = memo.get(&(height, start, low, high)) {
        return blocks.clone();
    }
    let middle = start + (1 << (height - 1));
    let mut split = cover(memo, height - 1, start, low, high);
    split.extend(cover(memo, height - 1, middle, low, high));
    let mut whole = vec![(1, height, start)];
    for (child, from, to) in [
        (start, start, low),
        (middle, start, low),
        (start, high, end),
        (middle, high, end),
    ] {
        for (sign, h, s) in cover(memo, height - 1, child, from, to) {
            whole.push((-sign, h, s));
        }
    }
    let best = if whole.len() < split.len() {
        whole
    } else {
        split
    };
    memo.entry((height, start, low, high))
        .or_insert(best)
        .clone()
}

/// Internal trie nodes above `indices` (sorted, distinct) folded `levels` times.
fn fold_nodes(indices: &[u64], levels: usize) -> usize {
    let mut level = indices.to_vec();
    let mut nodes = 0;
    for _ in 0..levels {
        for p in &mut level {
            *p >>= 1;
        }
        level.dedup();
        nodes += level.len();
    }
    nodes
}

/// One height's blocks: `(index p, (scaled slot, signed count) pairs)`.
type Leaves = Vec<(u64, Vec<(usize, i64)>)>;

/// A [`super::RectanglePlan`] under construction: the leaves of each height.
struct Built {
    log_width: usize,
    scaled: Vec<Scaled>,
    heights: Vec<(usize, Leaves)>,
}

impl Built {
    /// The plan of `opcode`'s bits `first_bit..first_bit + 2^log_width`.
    fn new(covers: &mut Covers, opcode: MOpcode, first_bit: u32, log_width: usize) -> Self {
        let class = opcode.class();
        let offsets: Vec<u32> = class.views().iter().map(|view| view.offset).collect();
        let width = 1u64 << log_width;
        let mut blocks: BTreeMap<(usize, u64), BTreeMap<Scaled, i64>> = BTreeMap::new();
        let forms = (0..class.equations().len())
            .flat_map(|slot| Side::ALL.map(|side| (slot, side)))
            .filter_map(|(slot, side)| {
                Some((claim_index(slot, side), slot_form(class, slot, side)?))
            });
        for (claim, form) in forms {
            for term in form.terms() {
                let Operand::Slice { view, lo, len } = term.operand else {
                    continue;
                };
                let offset = offsets[view];
                let a = i64::from(offset) + i64::from(lo) - i64::from(first_bit);
                let low = a.max(0).unsigned_abs();
                let high = (a + i64::from(len)).clamp(0, width as i64).unsigned_abs();
                for (sign, height, start) in cover(covers, log_width, 0, low, high) {
                    let key = Scaled {
                        claim,
                        scale: term.scale.unsigned_abs(),
                        exponent: i64::from(term.shift) + start as i64 - a,
                    };
                    *blocks
                        .entry((height, start >> height))
                        .or_default()
                        .entry(key)
                        .or_default() += sign * term.scale.signum();
                }
            }
        }
        let mut scaled: Vec<Scaled> = Vec::new();
        let mut heights: Vec<(usize, Leaves)> = Vec::new();
        for ((height, index), entries) in blocks {
            let terms: Vec<(usize, i64)> = entries
                .into_iter()
                .filter(|&(_, count)| count != 0)
                .map(|(key, count)| {
                    let slot = scaled.iter().position(|&k| k == key).unwrap_or_else(|| {
                        scaled.push(key);
                        scaled.len() - 1
                    });
                    (slot, count)
                })
                .collect();
            if terms.is_empty() {
                continue;
            }
            match heights.last_mut() {
                Some((last, leaves)) if *last == height => leaves.push((index, terms)),
                Some(_) | None => heights.push((height, vec![(index, terms)])),
            }
        }
        Self {
            log_width,
            scaled,
            heights,
        }
    }

    /// One product per non-unit [`Scaled`] value, one per trie node of each
    /// height's fold, and one per `S_h` with `h > 0`.
    fn multiplications(&self) -> usize {
        let constants = self.scaled.iter().filter(|s| !s.is_unit()).count();
        let folds: usize = self
            .heights
            .iter()
            .map(|(height, leaves)| {
                let indices: Vec<u64> = leaves.iter().map(|(p, _)| *p).collect();
                fold_nodes(&indices, self.log_width - height) + usize::from(*height > 0)
            })
            .sum();
        constants + folds
    }
}

/// Every part of every M class, in [`MOpcode::ALL`] order; a split part is a
/// set bit of the `u32` logical width. Parts with the same columns share one
/// plan.
fn built() -> Vec<(MOpcode, u32, Built)> {
    let mut plans: Vec<(MOpcode, u32, Built)> = Vec::new();
    let mut covers = Covers::new();
    for opcode in MOpcode::ALL {
        let parts = std::iter::once(Part::Whole).chain((0u8..32).map(Part::Bit));
        let width = opcode.class().logical_bits();
        for (first_bit, log_width) in parts.filter_map(|part| columns_for_width(width, part)) {
            let known = plans
                .iter()
                .any(|(o, f, plan)| *o == opcode && *f == first_bit && plan.log_width == log_width);
            if !known {
                let plan = Built::new(&mut covers, opcode, first_bit, log_width);
                plans.push((opcode, first_bit, plan));
            }
        }
    }
    plans
}

/// `plans.rs` for `plans`.
fn render(plans: &[(MOpcode, u32, Built)]) -> String {
    let mut out = String::new();
    out.push_str(
        "// @generated by `BITZ_WRITE_PLANS=1 cargo nextest run -p binary-jolt-verifier -E \
         'test(plans_are_generated)'`; do not edit.\n\n",
    );
    out.push_str("use binary_jolt_arith::integer::MOpcode;\n\n");
    out.push_str("use super::{Height, Scaled, StaticPlan};\n\n");
    out.push_str("/// The `W(r)` plan of every M class part, by opcode and first bit.\n");
    let count = plans.len();
    writeln!(
        out,
        "pub(super) static PLANS: [(MOpcode, u32, StaticPlan); {count}] = ["
    )
    .unwrap();
    for (opcode, first_bit, plan) in plans {
        writeln!(out, "    (MOpcode::{opcode:?}, {first_bit}, StaticPlan {{").unwrap();
        writeln!(out, "        log_width: {},", plan.log_width).unwrap();
        writeln!(out, "        multiplications: {},", plan.multiplications()).unwrap();
        out.push_str("        scaled: &[\n");
        for Scaled {
            claim,
            scale,
            exponent,
        } in &plan.scaled
        {
            writeln!(
                out,
                "            Scaled {{ claim: {claim}, scale: {scale}, exponent: {exponent} }},"
            )
            .unwrap();
        }
        out.push_str("        ],\n        heights: &[\n");
        for (height, leaves) in &plan.heights {
            writeln!(out, "            Height {{ height: {height}, leaves: &[").unwrap();
            for (index, terms) in leaves {
                let terms: Vec<String> = terms.iter().map(|(s, c)| format!("({s}, {c})")).collect();
                writeln!(out, "                ({index}, &[{}]),", terms.join(", ")).unwrap();
            }
            out.push_str("            ] },\n");
        }
        out.push_str("        ],\n    }),\n");
    }
    out.push_str("];\n");
    out
}

pub fn weight_plans() -> String {
    render(&built())
}

/// The committed table is the catalog's: regenerate it (module docs) when the
/// catalog or the decomposition changes.
// keep: (d) Committed weight plans match the catalogue and its encoding
#[test]
fn plans_are_generated() {
    let text = weight_plans();
    let committed = include_str!("plans.rs");
    if std::env::var_os("BITZ_WRITE_PLANS").is_some() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/src/bitz/piop/weight/plans.rs");
        std::fs::write(path, &text).unwrap();
        return;
    }
    assert!(
        text == committed,
        "plans.rs is stale; regenerate it (module docs)"
    );
}
