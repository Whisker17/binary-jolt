//! Canonical joint sizing and admission geometry.

/// Version of the deterministic Epoch 1 placement rules used in admission cells.
pub const PLACEMENT_RULE_VERSION: u32 = 1;

use crate::family::segments::{Rect, MAX_LOG_ROWS};
use crate::layout::balanced_partition;
use crate::{Layout, LayoutError, LOG_T_MAX};
use std::cmp::Ordering;
use std::ops::RangeInclusive;
use thiserror::Error;

const VERIFIER_OP_WEIGHT: u128 = 1_000_000_000_000_000_000;
const WIRE_ELEMENT_WEIGHT: u128 = 160 * VERIFIER_OP_WEIGHT;
const NATIVE_DIGIT_WEIGHT: u128 = 607_967_376_708_984_375 / 64;
const FAMILY_DIGIT_WEIGHT: u128 = 607_967_376_708_984_375 / 8;
const SHEET_CELL_WEIGHT: u128 = 8_877_790_946_830_000;
const INSIDE_BIT_WEIGHT: u128 = 375_848_685_508_000;
const COMPACT_BIT_WEIGHT: u128 = 1_000_000_000_000_000;
const GRINDING_HASH_WEIGHT: u128 = 17_016_830_444_335_937_500;
const LEVELS: usize = 49;

#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum PointerKind {
    F128 = 2,
    Carryless,
    KeccakA,
    KeccakB,
    KeccakC,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Mode {
    Compact,
    Natural,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shape {
    pub trace_bits: u8,
    pub bytecode_bits: u8,
    pub ram_bits: u8,
    pub families: Vec<(PointerKind, u8)>,
    pub fixed: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Choice {
    pub kind: PointerKind,
    pub n: u8,
    pub digits: u8,
    pub mode: Mode,
    pub useful: u128,
    pub segments: Vec<u8>,
    pub degree: u8,
    pub full: u128,
    pub endpoints: u128,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Native {
    pub bytecode_digits: u8,
    pub ram_digits: u8,
    pub bytecode_widths: Vec<u8>,
    pub ram_widths: Vec<u8>,
    pub trace_sheets: u64,
    pub used: u64,
    pub gaps: Vec<(u64, u64)>,
    pub indicators: u128,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    pub native: Native,
    pub choices: Vec<Choice>,
    pub sheets: u64,
}

impl Plan {
    /// Expanded digit coefficient templates, including each implicit zero indicator.
    pub fn coefficient_entries(&self) -> Result<u128, PlannerError> {
        let native = add(
            self.native.indicators,
            u128::from(self.native.bytecode_digits) + u128::from(self.native.ram_digits),
        )?;
        add(
            native,
            total(self.choices.iter().map(|choice| choice.full))?,
        )
    }
}

#[derive(Clone)]
struct Candidate {
    score: u128,
    plan: Plan,
}

impl Candidate {
    fn compare(&self, other: &Self) -> Ordering {
        let a = &self.plan;
        let b = &other.plan;
        self.score
            .cmp(&other.score)
            .then(a.native.bytecode_digits.cmp(&b.native.bytecode_digits))
            .then(a.native.ram_digits.cmp(&b.native.ram_digits))
            .then_with(|| {
                a.choices
                    .iter()
                    .map(|c| (c.digits, c.mode))
                    .cmp(b.choices.iter().map(|c| (c.digits, c.mode)))
            })
            .then(a.sheets.cmp(&b.sheets))
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum PlannerError {
    #[error("trace exponent {log_t} exceeds {LOG_T_MAX}")]
    TraceExponentTooLarge { log_t: u8 },
    #[error("shape exponent {bits} exceeds {maximum}")]
    Exponent { bits: u8, maximum: u8 },
    #[error("duplicate family pointer {kind:?}")]
    Duplicate { kind: PointerKind },
    #[error("{digits} digits cannot split {bits} bits into widths of 1..={maximum}")]
    Digits { bits: u8, digits: u8, maximum: u8 },
    #[error("selector has {actual} family entries; expected {expected}")]
    SelectorLength { expected: usize, actual: usize },
    #[error("family-free shape cannot contain fixed family tiles")]
    FixedWithoutFamily,
    #[error("selected geometry exceeds the physical row limit")]
    Capacity,
    #[error("no common proposal fits the physical row limit")]
    NoCommonPlan,
    #[error("planner integer arithmetic overflow")]
    Overflow,
}

fn add(a: u128, b: u128) -> Result<u128, PlannerError> {
    a.checked_add(b).ok_or(PlannerError::Overflow)
}
fn mul(a: u128, b: u128) -> Result<u128, PlannerError> {
    a.checked_mul(b).ok_or(PlannerError::Overflow)
}
fn pow(bits: u8) -> Result<u128, PlannerError> {
    1_u128
        .checked_shl(u32::from(bits))
        .ok_or(PlannerError::Overflow)
}
fn total(values: impl IntoIterator<Item = u128>) -> Result<u128, PlannerError> {
    values.into_iter().try_fold(0, add)
}
fn log_ceil(value: u128) -> u8 {
    value.saturating_sub(1).bit_width() as u8
}
fn legal_digits(bits: u8, maximum: u8) -> RangeInclusive<u8> {
    bits.div_ceil(maximum)..=bits
}

fn widths(bits: u8, digits: u8, maximum: u8) -> Result<Vec<u8>, PlannerError> {
    if bits == 0 && digits == 0 {
        return Ok(Vec::new());
    }
    let (width, wider) = balanced_partition(usize::from(bits), usize::from(digits))
        .filter(|&(width, wider)| width + usize::from(wider > 0) <= usize::from(maximum))
        .ok_or(PlannerError::Digits {
            bits,
            digits,
            maximum,
        })?;
    Ok((0..usize::from(digits))
        .map(|index| (width + usize::from(index < wider)) as u8)
        .collect())
}

impl Shape {
    fn canonical(&self) -> Result<Self, PlannerError> {
        if self.trace_bits > LOG_T_MAX {
            return Err(PlannerError::TraceExponentTooLarge {
                log_t: self.trace_bits,
            });
        }
        for &bits in &[self.bytecode_bits, self.ram_bits] {
            if bits > 32 {
                return Err(PlannerError::Exponent { bits, maximum: 32 });
            }
        }
        for &(_, bits) in &self.families {
            if bits > 32 {
                return Err(PlannerError::Exponent { bits, maximum: 32 });
            }
        }
        for &bits in &self.fixed {
            if usize::from(bits) >= LEVELS {
                return Err(PlannerError::Exponent { bits, maximum: 48 });
            }
        }
        if self.families.is_empty() && !self.fixed.is_empty() {
            return Err(PlannerError::FixedWithoutFamily);
        }
        let mut shape = self.clone();
        shape.families.sort_unstable();
        for (a, b) in shape.families.iter().zip(shape.families.iter().skip(1)) {
            if a.0 == b.0 {
                return Err(PlannerError::Duplicate { kind: a.0 });
            }
        }
        Ok(shape)
    }
}

impl Native {
    /// Reconstructs the native columns from this plan's stored widths, preserving
    /// the base layout's address domains and configuration. Rejects unsupported
    /// widths, chunk counts, address-bit totals, or trace-sheet geometry.
    pub fn layout(&self, base: &Layout) -> Result<Layout, LayoutError> {
        for (count, widths) in [
            (self.bytecode_digits, &self.bytecode_widths),
            (self.ram_digits, &self.ram_widths),
        ] {
            if usize::from(count) != widths.len() {
                return Err(LayoutError::LogSizeOutOfRange {
                    name: "read_address_chunks",
                    log_size: usize::from(count),
                });
            }
        }
        Layout::from_widths(
            base.log_K_bytecode(),
            base.log_K_ram(),
            base.lowest_address(),
            base.configuration(),
            &self.bytecode_widths,
            &self.ram_widths,
        )
    }

    fn new(bytecode_widths: Vec<u8>, ram_widths: Vec<u8>) -> Result<Self, PlannerError> {
        let mut used = 81_u64;
        let mut gaps = Vec::new();
        let mut indicators = 0;
        for &width in ram_widths.iter().chain(&bytecode_widths) {
            let count = (1_u64 << width) - 1;
            if used % 256 + count > 256 {
                let end = used.div_ceil(256) * 256;
                gaps.push((used, end));
                used = end;
            }
            used += count;
            indicators += u128::from(count);
        }
        Ok(Self {
            bytecode_digits: u8::try_from(bytecode_widths.len())
                .map_err(|_| PlannerError::Overflow)?,
            ram_digits: u8::try_from(ram_widths.len()).map_err(|_| PlannerError::Overflow)?,
            bytecode_widths,
            ram_widths,
            trace_sheets: used.div_ceil(256).next_power_of_two(),
            used,
            gaps,
            indicators,
        })
    }

    fn balanced(shape: &Shape, bytecode: u8, ram: u8) -> Result<Self, PlannerError> {
        Self::new(
            widths(shape.bytecode_bits, bytecode, 8)?,
            widths(shape.ram_bits, ram, 8)?,
        )
    }

    /// Canonical native holes, in gap order followed by the unused tail.
    /// Both admission placement and capacity accounting consume these rectangles.
    pub fn spare_rects(&self, trace_bits: u8) -> Result<Vec<Rect>, PlannerError> {
        if trace_bits > LOG_T_MAX {
            return Err(PlannerError::TraceExponentTooLarge { log_t: trace_bits });
        }
        if !self.trace_sheets.is_power_of_two()
            || usize::from(trace_bits) + self.trace_sheets.ilog2() as usize > MAX_LOG_ROWS
        {
            return Err(PlannerError::Capacity);
        }
        let end = self
            .trace_sheets
            .checked_mul(256)
            .ok_or(PlannerError::Overflow)?;
        if self.used > end || self.gaps.iter().any(|&(a, b)| a > b || b > self.used) {
            return Err(PlannerError::Capacity);
        }
        let mut out = Vec::new();
        for (start, end) in self.gaps.iter().copied().chain([(self.used, end)]) {
            let mut at = start;
            while at < end {
                let mut width = 0_u32;
                while at.is_multiple_of(2_u64 << width)
                    && at / 256 == (at + (2_u64 << width) - 1) / 256
                    && at + (2_u64 << width) <= end
                {
                    width += 1;
                }
                out.push(Rect {
                    column: usize::try_from(at % 256).map_err(|_| PlannerError::Overflow)?,
                    row: (at / 256)
                        .checked_shl(u32::from(trace_bits))
                        .ok_or(PlannerError::Overflow)?,
                    log_columns: width,
                    log_rows: u32::from(trace_bits),
                });
                at = at
                    .checked_add(1_u64 << width)
                    .ok_or(PlannerError::Overflow)?;
            }
        }
        Ok(out)
    }

    fn capacities(&self, trace_bits: u8) -> Result<[u128; LEVELS], PlannerError> {
        let mut capacity = [0; LEVELS];
        for rect in self.spare_rects(trace_bits)? {
            let size = (rect.log_columns + rect.log_rows) as u8;
            for entry in capacity.iter_mut().take(usize::from(size) + 1) {
                *entry = add(*entry, pow(size)?)?;
            }
        }
        Ok(capacity)
    }

    fn required_sheets(
        &self,
        trace_bits: u8,
        signature: &[u128; LEVELS],
    ) -> Result<u64, PlannerError> {
        if usize::from(trace_bits) + self.trace_sheets.ilog2() as usize > MAX_LOG_ROWS {
            return Err(PlannerError::Capacity);
        }
        let capacity = self.capacities(trace_bits)?;
        let sheet_bits = u32::from(trace_bits) + 8;
        let mut needed = u128::from(self.trace_sheets);
        for (level, (&demand, available)) in signature.iter().zip(capacity).enumerate() {
            if demand > available {
                let start = u128::from(self.trace_sheets)
                    .max(pow((level as u8).saturating_sub(trace_bits + 8))?);
                let sheets = ((demand - available - 1) >> sheet_bits) + 1;
                needed = needed.max(add(start, sheets)?);
            }
        }
        let log_sheets = log_ceil(needed);
        if usize::from(trace_bits) + usize::from(log_sheets) > MAX_LOG_ROWS {
            return Err(PlannerError::Capacity);
        }
        Ok(1_u64 << log_sheets)
    }
}

fn choice(
    trace_bits: u8,
    kind: PointerKind,
    n: u8,
    digits: u8,
    mode: Mode,
) -> Result<Choice, PlannerError> {
    let widths = widths(trace_bits, digits, 12)?;
    let full = total(widths.iter().map(|&w| 1_u128 << w))?;
    let degree = match kind {
        PointerKind::F128 | PointerKind::Carryless => 3.max(digits + 1),
        PointerKind::KeccakA | PointerKind::KeccakB | PointerKind::KeccakC => digits + 2,
    };
    let (kept, mut tiles): (u128, Vec<u8>) = match kind {
        PointerKind::F128 | PointerKind::Carryless => (64, vec![6]),
        PointerKind::KeccakA | PointerKind::KeccakB | PointerKind::KeccakC => (0, Vec::new()),
    };
    let useful = add(kept, full - u128::from(digits))?;
    if mode == Mode::Natural {
        tiles.extend(widths);
    } else {
        tiles = (0..128_u8)
            .rev()
            .filter(|&i| useful >> i & 1 == 1)
            .collect();
    }
    let segments = tiles
        .into_iter()
        .map(|w| n.checked_add(w).ok_or(PlannerError::Overflow))
        .collect::<Result<_, _>>()?;
    let endpoints = if matches!(
        kind,
        PointerKind::KeccakA | PointerKind::KeccakB | PointerKind::KeccakC
    ) {
        2 * u128::from(digits) + 1
    } else if digits == 0 {
        0
    } else if kind == PointerKind::F128 {
        3 * u128::from(digits) + 1
    } else {
        2 * u128::from(digits) + 1
    };
    Ok(Choice {
        kind,
        n,
        digits,
        mode,
        useful,
        segments,
        degree,
        full,
        endpoints,
    })
}

fn signature(shape: &Shape, choices: &[Choice]) -> Result<[u128; LEVELS], PlannerError> {
    let mut result = [0; LEVELS];
    for &size in shape
        .fixed
        .iter()
        .chain(choices.iter().flat_map(|c| &c.segments))
    {
        if usize::from(size) >= LEVELS {
            return Err(PlannerError::Exponent {
                bits: size,
                maximum: 48,
            });
        }
        let cells = pow(size)?;
        for entry in result.iter_mut().take(usize::from(size) + 1) {
            *entry = add(*entry, cells)?;
        }
    }
    Ok(result)
}

/// Compiles a sent selector without inspecting prices or running the optimizer.
/// Family choices are in registered pointer order, independent of input shape order.
pub fn compile(
    shape: &Shape,
    bytecode: u8,
    ram: u8,
    selected: &[(u8, Mode)],
) -> Result<Plan, PlannerError> {
    let shape = shape.canonical()?;
    if selected.len() != shape.families.len() {
        return Err(PlannerError::SelectorLength {
            expected: shape.families.len(),
            actual: selected.len(),
        });
    }
    let native = Native::balanced(&shape, bytecode, ram)?;
    let choices = shape
        .families
        .iter()
        .zip(selected)
        .map(|(&(kind, n), &(digits, mode))| choice(shape.trace_bits, kind, n, digits, mode))
        .collect::<Result<Vec<_>, _>>()?;
    let sheets = native.required_sheets(shape.trace_bits, &signature(&shape, &choices)?)?;
    Ok(Plan {
        native,
        choices,
        sheets,
    })
}

fn grinding_score(bits: u8) -> Result<u128, PlannerError> {
    if bits == 0 {
        return Ok(0);
    }
    mul(pow(bits)?, GRINDING_HASH_WEIGHT)
}

fn native_score(shape: &Shape, native: &Native, sheets: u64) -> Result<u128, PlannerError> {
    let count = u128::from(native.bytecode_digits) + u128::from(native.ram_digits);
    let rounds = u128::from(shape.trace_bits);
    let width = u128::from(native.bytecode_digits.max(native.ram_digits)) + 1;
    let trace_rows = pow(shape.trace_bits)?;
    let closing = if sheets == 1 {
        0
    } else {
        2 * (8 + u128::from(sheets.ilog2())) + 128
    };
    total([
        mul(mul(NATIVE_DIGIT_WEIGHT, count)?, trace_rows)?,
        mul(VERIFIER_OP_WEIGHT, add(native.indicators, 8 * count)?)?,
        mul(WIRE_ELEMENT_WEIGHT, rounds * width + closing)?,
        mul(rounds, grinding_score(log_ceil(width))?)?,
        mul(
            SHEET_CELL_WEIGHT,
            mul(u128::from(sheets - 1), pow(shape.trace_bits + 8)?)?,
        )?,
        if sheets == 1 {
            mul(INSIDE_BIT_WEIGHT, mul(native.indicators, trace_rows)?)?
        } else {
            0
        },
    ])
}

fn family_score(choice: &Choice) -> Result<u128, PlannerError> {
    total([
        mul(
            add(
                mul(FAMILY_DIGIT_WEIGHT, u128::from(choice.digits))?,
                if choice.mode == Mode::Compact {
                    mul(COMPACT_BIT_WEIGHT, choice.useful)?
                } else {
                    0
                },
            )?,
            pow(choice.n)?,
        )?,
        mul(
            VERIFIER_OP_WEIGHT,
            total([
                choice.full,
                8 * u128::from(choice.digits),
                choice.segments.len() as u128,
            ])?,
        )?,
        mul(WIRE_ELEMENT_WEIGHT, choice.endpoints)?,
    ])
}

fn round_score(choices: &[Choice]) -> Result<u128, PlannerError> {
    let rounds = choices.iter().map(|c| c.n).max().unwrap_or(0);
    let mut degrees = vec![1_u8; usize::from(rounds)];
    for choice in choices {
        for (round, degree) in degrees.iter_mut().enumerate() {
            if round >= usize::from(rounds - choice.n) {
                *degree = (*degree).max(choice.degree);
            }
        }
    }
    degrees.into_iter().try_fold(0, |score, degree| {
        total([
            score,
            mul(WIRE_ELEMENT_WEIGHT, u128::from(degree))?,
            grinding_score(log_ceil(u128::from(degree)))?,
        ])
    })
}

fn best_native(
    shape: &Shape,
    choices: &[Choice],
    natives: &[Native],
) -> Result<Option<Candidate>, PlannerError> {
    let signature = signature(shape, choices)?;
    let common = add(
        choices
            .iter()
            .try_fold(0, |score, choice| add(score, family_score(choice)?))?,
        round_score(choices)?,
    )?;
    let inside = choices.iter().try_fold(0, |score, choice| {
        add(score, mul(choice.useful, pow(choice.n)?)?)
    })?;
    let mut best: Option<Candidate> = None;
    for native in natives {
        let sheets = match native.required_sheets(shape.trace_bits, &signature) {
            Ok(sheets) => sheets,
            Err(PlannerError::Capacity) => continue,
            Err(error) => return Err(error),
        };
        let candidate = Candidate {
            plan: Plan {
                native: native.clone(),
                choices: choices.to_vec(),
                sheets,
            },
            score: total([
                native_score(shape, native, sheets)?,
                common,
                if sheets == 1 {
                    mul(INSIDE_BIT_WEIGHT, inside)?
                } else {
                    0
                },
            ])?,
        };
        if best
            .as_ref()
            .is_none_or(|old| candidate.compare(old).is_lt())
        {
            best = Some(candidate);
        }
    }
    Ok(best)
}

/// Chooses the layout from the statement's shape. The rank uses the fixed host
/// weights and the lexicographic selector order to preserve existing layouts.
pub fn canonical_layout(shape: &Shape) -> Result<Plan, PlannerError> {
    let shape = shape.canonical()?;
    let mut natives = Vec::new();
    for bytecode in legal_digits(shape.bytecode_bits, 8) {
        for ram in legal_digits(shape.ram_bits, 8) {
            natives.push(Native::balanced(&shape, bytecode, ram)?);
        }
    }
    let mut current: Option<Candidate> = None;
    for digits in legal_digits(shape.trace_bits, 12) {
        for mode in [Mode::Natural, Mode::Compact] {
            let chosen = shape
                .families
                .iter()
                .map(|&(kind, n)| choice(shape.trace_bits, kind, n, digits, mode))
                .collect::<Result<Vec<_>, _>>()?;
            if let Some(proposal) = best_native(&shape, &chosen, &natives)? {
                if current
                    .as_ref()
                    .is_none_or(|old| proposal.compare(old).is_lt())
                {
                    current = Some(proposal);
                }
            }
        }
    }
    let mut current = current.ok_or(PlannerError::NoCommonPlan)?;
    loop {
        let mut best = current.clone();
        for (index, &(kind, n)) in shape.families.iter().enumerate() {
            for digits in legal_digits(shape.trace_bits, 12) {
                for mode in [Mode::Compact, Mode::Natural] {
                    let mut chosen = current.plan.choices.clone();
                    if let Some(slot) = chosen.get_mut(index) {
                        *slot = choice(shape.trace_bits, kind, n, digits, mode)?;
                    }
                    if let Some(proposal) = best_native(&shape, &chosen, &natives)? {
                        if proposal.compare(&best).is_lt() {
                            best = proposal;
                        }
                    }
                }
            }
        }
        if !best.compare(&current).is_lt() {
            return Ok(current.plan);
        }
        current = best;
    }
}
