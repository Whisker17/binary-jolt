//! The Fq multiplications of the integer PIOP verifier, from the P1 layout. For the M
//! classes the count is exact: it reads the per-rectangle `W(r)` plans and constant forms the
//! verifier itself uses. The bigint fixture prices its aligned limb forms. Legacy bigint
//! projections retain their stand-in cost.

use std::sync::OnceLock;

use crate::bitz::piop::{constant_forms, ClassKind, RectanglePlan};
use binary_jolt_arith::family::capacity::{spans, tile_charge};
use binary_jolt_arith::integer::bigint::BigintClass;

use super::catalog::{IntegerClass, BIGINT_CLASSES};
use super::layout::{Layout, Present};
use super::{Part, PlanError};

/// The highest dyadic block of a bigint rectangle: its 64-bit limbs.
const BIGINT_HEIGHT: usize = 6;
/// Slot 0 caches `Part::Whole`; slots `1..BIGINT_PART_SLOTS` cache `Part::Bit(0..12)`.
const BIGINT_PART_SLOTS: usize = 13;

/// One rectangle's `D_k(r)` products and highest block.
#[derive(Clone, Copy)]
struct Cost {
    multiplications: u64,
    height: usize,
}

#[derive(Clone, Copy)]
struct CachedPlanCost {
    log_width: usize,
    cost: Cost,
}

static BIGINT_PLAN_COSTS: [[OnceLock<Option<CachedPlanCost>>; BIGINT_PART_SLOTS]; BIGINT_CLASSES] =
    [const { [const { OnceLock::new() }; BIGINT_PART_SLOTS] }; BIGINT_CLASSES];

fn bigint_part_slot(part: Part) -> Option<usize> {
    match part {
        Part::Whole => Some(0),
        Part::Bit(bit) if usize::from(bit) + 1 < BIGINT_PART_SLOTS => Some(1 + usize::from(bit)),
        Part::Bit(_) => None,
    }
}

fn bigint_plan_cost(class: &'static BigintClass, part: Part) -> Option<CachedPlanCost> {
    let compute = || {
        let plan = RectanglePlan::of_part(ClassKind::Bigint(class), part)?;
        Some(CachedPlanCost {
            log_width: plan.log_width(),
            cost: Cost {
                multiplications: plan.multiplications() as u64,
                height: plan.max_height(),
            },
        })
    };
    let Some(slot) = bigint_part_slot(part).and_then(|s| {
        BIGINT_PLAN_COSTS
            .get(usize::from(class.flavour().index()))?
            .get(s)
    }) else {
        return compute();
    };
    *slot.get_or_init(compute)
}

impl Cost {
    /// A bigint rectangle of width `2^log_width`: one product per form per coordinate, plus one.
    fn bigint(equations: u64, log_width: usize) -> Self {
        Self {
            multiplications: 3 * equations * (log_width as u64 + 1),
            height: BIGINT_HEIGHT.min(log_width),
        }
    }
}

/// The F_q products of [`crate::bitz::piop::verify`] on the layout of `present` with
/// `m = log_records` record variables, an upper bound that is exact when no weighted block's
/// batched constant is zero: `3m` for the normalized zerocheck rounds, `2E - 1` for the
/// terminal check, `3E` for the claim batching, `2n` for the bit-query rounds and one for its
/// final check; per block of `2^c` slots, `m - c` for its weight and `K_b (+1 when m > c)` for
/// its `K_b` constant forms; per bit range, its plan's products once, then per piece `2c` for the
/// record factor and `n - j - c` for its position; and `2K - 2` for `S_1..S_K`, `K` the highest
/// block of any plan.
pub(super) fn multiplications(
    present: &[Present],
    layout: &Layout,
    log_records: u8,
    includes_xbigint: bool,
) -> Result<u64, PlanError> {
    let class_kind = |p: &Present| {
        p.class.opcode().map(ClassKind::M).or_else(|| {
            includes_xbigint
                .then(|| p.class.bigint())
                .flatten()
                .map(ClassKind::Bigint)
        })
    };
    let (m, n) = (u64::from(log_records), u64::from(layout.log_N));
    let equations = present
        .iter()
        .map(|p| u64::from(p.descriptor.fq_rows))
        .max()
        .unwrap_or(0);
    let mut total = 3 * m + 2 * equations - 1 + 3 * equations + 2 * n + 1;
    for p in present {
        let constants = match class_kind(p) {
            Some(kind) => constant_forms(kind) as u64,
            None => u64::from(p.descriptor.fq_rows),
        };
        for log in spans(p.cap) {
            let c = u64::from(log);
            total += m.saturating_sub(c) + constants + u64::from(constants > 0 && m > c);
        }
    }
    let mut by_class = [None; IntegerClass::COUNT];
    for p in present {
        if let Some(slot) = by_class.get_mut(p.class as usize) {
            *slot = Some(p);
        }
    }
    let mut height = 0;
    for rectangle in &layout.rectangles {
        let p = by_class
            .get(rectangle.class as usize)
            .copied()
            .flatten()
            .ok_or(PlanError::Catalog(rectangle.class))?;
        let log_size = u64::from(rectangle.size.trailing_zeros());
        let log_width = match rectangle.part {
            Part::Whole => p
                .descriptor
                .logical_bits
                .next_power_of_two()
                .trailing_zeros() as usize,
            Part::Bit(bit) => usize::from(bit),
        };
        let c = log_size
            .checked_sub(log_width as u64)
            .ok_or(PlanError::Catalog(p.class))?;
        if p.cap & (1 << c) == 0 {
            return Err(PlanError::Catalog(rectangle.class));
        }
        total += 2 * c + n.saturating_sub(log_size);
        // Each bit range occurs once in the highest span, then repeats unchanged.
        if c != u64::from(p.cap.ilog2()) {
            continue;
        }
        let cost = match class_kind(p) {
            Some(ClassKind::Bigint(class)) => bigint_plan_cost(class, rectangle.part)
                .filter(|cached| cached.log_width == log_width)
                .map(|cached| cached.cost)
                .ok_or(PlanError::Catalog(rectangle.class))?,
            Some(kind @ ClassKind::M(_)) => {
                let plan = RectanglePlan::of_part(kind, rectangle.part)
                    .filter(|plan| plan.log_width() == log_width)
                    .ok_or(PlanError::Catalog(rectangle.class))?;
                Cost {
                    multiplications: plan.multiplications() as u64,
                    height: plan.max_height(),
                }
            }
            None => Cost::bigint(u64::from(p.descriptor.fq_rows), log_width),
        };
        height = height.max(cost.height);
        total += cost.multiplications;
    }
    Ok(total + 2 * (height as u64).saturating_sub(1))
}

pub(super) fn shared_multiplications(
    present: &[Present],
    log_width: u8,
    log_records: u8,
) -> Result<u64, PlanError> {
    let m = u64::from(log_records);
    let b = u64::from(log_width);
    let equations = present
        .iter()
        .map(|p| u64::from(p.descriptor.fq_rows))
        .max()
        .ok_or(PlanError::Overflow)?;
    let mut total = 3 * m + 5 * equations + 2 * (m + b) + 10;
    let mut tiles = 0u64;
    for p in present {
        let opcode = p.class.opcode().ok_or(PlanError::Catalog(p.class))?;
        let kind = ClassKind::M(opcode);
        let plan = RectanglePlan::of_part(kind, Part::Whole).ok_or(PlanError::Catalog(p.class))?;
        let padding = b
            .checked_sub(plan.log_width() as u64)
            .ok_or(PlanError::Catalog(p.class))?;
        total += plan.multiplications() as u64 + padding + constant_forms(kind) as u64 + 2;
        tiles += u64::from(tile_charge(
            u32::try_from(p.cap).map_err(|_| PlanError::Overflow)?,
        ));
    }
    let unary = m.saturating_sub(1);
    let edges = 2 * (tiles - 1) + unary;
    // Two walks, three products per coordinate of the paired point, one per nonscalar tile.
    let tile_work = 2 * edges + 3 * m + tiles;
    let reserved_work = (4 + 2 * present.len() as u64) * m;
    Ok(total + tile_work.max(reserved_work))
}
