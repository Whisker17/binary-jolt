//! Native widths and packed record strides for the joint family placement.

#[cfg(not(target_os = "zkvm"))]
mod incremental;

use super::capacity::{piece_exponents, spans, RecordTable};
use super::pointer::packed::pareto_pointer_frontier;
use super::pointer::{Pointer, PointerError};
use super::segments::{segment_area, Placement, SegmentError, SegmentOrder, Site, MAX_LOG_ROWS};
#[cfg(target_os = "zkvm")]
use crate::integer::placement::RecordPlacement;
use crate::layout::{balanced_widths, chunk_count_candidates};
use crate::{
    Layout, LayoutError, TraceExponent, FIXED_COLUMNS, MAX_CHUNKS, MAX_LOG_K_RAM, SHEET_COLUMNS,
};
use std::{cmp::Ordering, ops::ControlFlow};
use thiserror::Error;

/// Exponent and read classification of one rectangle in the joint placement.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Segment {
    pub exponent: u32,
    pub packed_read: bool,
}

/// A non-M prefix entry. RAM base pointers use the chunk widths of the
/// candidate being placed. A packed base can expand to a different number
/// of rectangles for each candidate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PrefixEntry {
    Segment(Segment),
    /// One per-chunk block, numbered in [`indicator_blocks`] order.
    RamBlock {
        capacity_log: u32,
        block: usize,
    },
    /// A base pointer on the exact rank spans of a Keccak partition.
    PackedRamTable(RecordTable),
    /// One base pointer, with dyadic spans over all of its indicator cells.
    PackedRam {
        capacity_log: u32,
    },
}

/// The dyadic blocks `(first, k)` of a pointer's committed indicators: per
/// chunk of width `w`, one block of `2^k` columns for each `k` from `w − 1`
/// down to zero, consecutive from column zero. Ends early at the first block
/// whose columns overflow a `usize`.
pub fn indicator_blocks(
    widths: impl IntoIterator<Item = u32>,
) -> impl Iterator<Item = (usize, u32)> {
    block_widths(widths).scan(0usize, |first, log_width| {
        let block = (*first, log_width);
        *first = first.checked_add(1usize.checked_shl(log_width)?)?;
        Some(block)
    })
}

fn block_widths(widths: impl IntoIterator<Item = u32>) -> impl Iterator<Item = u32> {
    widths.into_iter().flat_map(|width| (0..width).rev())
}

fn packed_cells(ram: &[u8]) -> Option<u64> {
    ram.iter().try_fold(0u64, |total, &width| {
        total.checked_add(1u64.checked_shl(u32::from(width))? - 1)
    })
}

/// The prefix's segments over RAM chunk widths `ram`; `None` when the
/// indicator cells, block index or exponent are out of range.
pub fn prefix_segments(prefix: &[PrefixEntry], ram: &[u8]) -> Option<Vec<Segment>> {
    let mut segments = Vec::with_capacity(prefix.len());
    append_prefix(&mut segments, prefix, ram, &mut None)?;
    Some(segments)
}

fn append_prefix(
    segments: &mut Vec<Segment>,
    prefix: &[PrefixEntry],
    ram: &[u8],
    blocks: &mut Option<Vec<u32>>,
) -> Option<()> {
    let packed_cells = if prefix.iter().any(|entry| {
        matches!(
            entry,
            PrefixEntry::PackedRam { .. } | PrefixEntry::PackedRamTable(_)
        )
    }) {
        packed_cells(ram)?
    } else {
        0
    };
    for &entry in prefix {
        match entry {
            PrefixEntry::Segment(segment) => segments.push(segment),
            PrefixEntry::RamBlock {
                capacity_log,
                block,
            } => {
                let widths = blocks.get_or_insert_with(|| {
                    block_widths(ram.iter().map(|&w| u32::from(w))).collect::<Vec<_>>()
                });
                segments.push(Segment {
                    exponent: capacity_log.checked_add(*widths.get(block)?)?,
                    packed_read: false,
                });
            }
            PrefixEntry::PackedRamTable(table) => {
                segments.extend(piece_exponents(packed_cells, u64::from(table.ranks())).map(
                    |exponent| Segment {
                        exponent,
                        packed_read: false,
                    },
                ));
            }
            PrefixEntry::PackedRam { capacity_log } => {
                for width in spans(packed_cells) {
                    segments.push(Segment {
                        exponent: capacity_log.checked_add(width)?,
                        packed_read: false,
                    });
                }
            }
        }
    }
    Some(())
}

fn ram_widths(layout: &Layout) -> Vec<u8> {
    layout.ram_ra().iter().map(|chunk| chunk.bits()).collect()
}

/// The families a selection places. A present `prefix` is a leading
/// pointer-free family whose RAM blocks take each placed layout's widths.
#[derive(Clone, Copy)]
pub(crate) struct Families<'a> {
    pub(crate) prefix: Option<&'a [PrefixEntry]>,
    pub(crate) rest: &'a [FamilySegments<'a>],
}

#[derive(Default)]
struct PrefixCost {
    fixed: u64,
    ranks: u64,
    blocks: [u64; MAX_LOG_K_RAM],
}

impl PrefixCost {
    fn area(&self, widths: &[u8]) -> Option<u64> {
        let cells = packed_cells(widths)?;
        let mut area = self.fixed.saturating_add(self.ranks.saturating_mul(cells));
        for (&ranks, log) in self
            .blocks
            .iter()
            .zip(block_widths(widths.iter().copied().map(u32::from)))
        {
            area = area.saturating_add(ranks.saturating_mul(1u64 << log));
        }
        Some(area)
    }
}

impl Families<'_> {
    fn prefix_on(&self, ram: &[u8]) -> Result<Vec<Segment>, SelectError> {
        prefix_segments(self.prefix.unwrap_or_default(), ram).ok_or(SelectError::NoFit)
    }

    // A packed base covers the Cartesian product of indicator cells and
    // ranks. Only placement needs the individual dyadic pieces.
    fn prefix_cost(&self, ram_bits: usize) -> Option<PrefixCost> {
        let mut cost = PrefixCost::default();
        for entry in self.prefix.unwrap_or_default() {
            match *entry {
                PrefixEntry::Segment(s) => {
                    cost.fixed = cost.fixed.saturating_add(segment_area(&[s.exponent]));
                }
                PrefixEntry::PackedRamTable(table) => {
                    cost.ranks = cost.ranks.saturating_add(u64::from(table.ranks()));
                }
                PrefixEntry::PackedRam { capacity_log } => {
                    cost.ranks = cost.ranks.saturating_add(segment_area(&[capacity_log]));
                }
                PrefixEntry::RamBlock {
                    capacity_log,
                    block,
                } => {
                    // Every candidate partitions exactly ram_bits bits into blocks.
                    let ranks = cost.blocks.get_mut(..ram_bits)?.get_mut(block)?;
                    *ranks = ranks.saturating_add(segment_area(&[capacity_log]));
                }
            }
        }
        Some(cost)
    }

    fn with<'b>(&'b self, prefix: &'b [Segment]) -> Vec<FamilySegments<'b>> {
        (self.prefix.map(|_| FamilySegments {
            fixed: prefix,
            pointer: None,
            word_log: None,
        }))
        .into_iter()
        .chain(self.rest.iter().copied())
        .collect()
    }
}

type Point = (u8, u16); // (chunk count, indicator cells per record)

/// A packed pointer on the ranks `[0, ranks)` with cells.
#[derive(Clone, Copy)]
pub(crate) struct PointerTable {
    pub(crate) ranks: u64,
    pub(crate) packed_read: bool,
}

impl PointerTable {
    /// `m = ceil(log2 R)`, the record point's dimension.
    fn log_records(&self) -> u32 {
        self.ranks.next_power_of_two().ilog2()
    }
}

/// One family's segments; its rectangles follow the fixed segments, then the pointer.
/// With `word_log`, each fixed segment keeps `2^word_log`-cell words that the
/// writer updates in one store, so its rectangle needs that many columns.
#[derive(Clone, Copy)]
pub(crate) struct FamilySegments<'a> {
    pub(crate) fixed: &'a [Segment],
    pub(crate) pointer: Option<PointerTable>,
    pub(crate) word_log: Option<u32>,
}

#[derive(Clone, Copy)]
struct Choice<'a> {
    family: &'a FamilySegments<'a>,
    point: Point,
    wider: &'a [Point],
}

impl<'a> Choice<'a> {
    /// One segment per aligned span of the pointer's cells and of the ranks,
    /// cell spans outermost, each widest first.
    fn variable(self) -> impl Iterator<Item = Segment> + 'a {
        let cells = u64::from(self.point.1);
        self.family.pointer.iter().flat_map(move |table| {
            piece_exponents(cells, table.ranks).map(move |exponent| Segment {
                exponent,
                packed_read: table.packed_read,
            })
        })
    }

    fn variable_area(self) -> u64 {
        self.family
            .pointer
            .map_or(0, |table| table.ranks * u64::from(self.point.1))
    }

    fn next(self) -> Option<Self> {
        let (point, wider) = self.wider.split_first()?;
        Some(Self {
            point: *point,
            wider,
            ..self
        })
    }
}

fn area(segments: impl Iterator<Item = Segment>) -> u64 {
    segments
        .map(|s| segment_area(&[s.exponent]))
        .fold(0, u64::saturating_add)
}

fn fixed_area(families: &[FamilySegments<'_>]) -> u64 {
    area(families.iter().flat_map(|f| f.fixed.iter().copied()))
}

/// Places largest first. When that narrows a word segment below its word,
/// places the word segments first instead, so each takes the widest free
/// columns, unless that needs more committed sheets.
#[derive(Default)]
struct PlacementInput {
    largest: Option<SegmentOrder>,
    leading: Option<SegmentOrder>,
    segments: Vec<Segment>,
    word_checks: Vec<(usize, u32)>,
}

impl PlacementInput {
    fn new<'a>(choices: impl Iterator<Item = Choice<'a>> + Clone) -> Self {
        let mut input = Self::default();
        input.reset(choices);
        input
    }

    fn reset<'a>(&mut self, choices: impl Iterator<Item = Choice<'a>> + Clone) {
        self.largest = None;
        self.leading = None;
        let segments = &mut self.segments;
        let word_checks = &mut self.word_checks;
        segments.clear();
        word_checks.clear();
        let count = choices
            .clone()
            .map(|c| {
                c.family.fixed.len()
                    + c.family.pointer.map_or(0, |table| {
                        (table.ranks.count_ones() * c.point.1.count_ones()) as usize
                    })
            })
            .sum();
        segments.reserve(count);
        for c in choices {
            if let Some(word) = c.family.word_log {
                word_checks.extend(
                    (segments.len()..segments.len() + c.family.fixed.len())
                        .map(|index| (index, word)),
                );
            }
            segments.extend_from_slice(c.family.fixed);
            segments.extend(c.variable());
        }
    }

    #[expect(
        clippy::indexing_slicing,
        reason = "word positions are recorded in the placement's original segment order"
    )]
    fn aligned(&self, placement: &Placement) -> bool {
        self.word_checks
            .iter()
            .all(|&(index, word)| placement.rects()[index].log_columns >= word)
    }

    fn place(&mut self, site: &Site) -> Option<Placement> {
        let order = self.largest.get_or_insert_with(|| {
            SegmentOrder::from_exponents(
                self.segments.len(),
                self.segments.iter().map(|s| s.exponent),
            )
        });
        let largest = site.place_in_order(order).ok()?;
        if self.aligned(&largest) {
            return Some(largest);
        }
        let leading = self.leading.get_or_insert_with(|| {
            SegmentOrder::with_leading(
                self.segments.len(),
                self.segments.iter().map(|s| s.exponent),
                &self.word_checks,
            )
        });
        site.place_in_order(leading)
            .ok()
            .filter(|placement| {
                self.aligned(placement)
                    && placement.committed_sheets() <= largest.committed_sheets()
            })
            .or(Some(largest))
    }

    #[expect(
        clippy::indexing_slicing,
        reason = "the allocator returns original indices into the input's segment flags"
    )]
    fn place_unmixed(
        &mut self,
        site: &Site,
        used: usize,
        log_t: TraceExponent,
    ) -> Result<ControlFlow<u32, Placement>, SegmentError> {
        let order = self.largest.get_or_insert_with(|| {
            SegmentOrder::from_exponents(
                self.segments.len(),
                self.segments.iter().map(|s| s.exponent),
            )
        });
        let end = used.next_multiple_of(u64::BITS as usize);
        let trace_rows = 1u64 << log_t.get();
        site.place_until(order, |rect, indices| {
            if rect.row < trace_rows
                && rect.column < end
                && indices.iter().any(|&j| self.segments[j].packed_read)
            {
                ControlFlow::Break(rect.log_rows + rect.log_columns)
            } else {
                ControlFlow::Continue(())
            }
        })
    }

    fn mixed_words(&self, layout: &Layout, placement: &Placement, log_t: TraceExponent) -> usize {
        let trace_rows = 1u64 << log_t.get();
        let mut rects = self
            .segments
            .iter()
            .zip(placement.rects())
            .filter(|(segment, rect)| segment.packed_read && rect.row < trace_rows);
        if layout.log_sheets() == 0 {
            let used = layout.used_columns();
            let end = used.next_multiple_of(u64::BITS as usize);
            return usize::from(used != end && rects.any(|(_, rect)| rect.column < end));
        }
        let words = |start: usize, end: usize| {
            (2u32 << ((end - 1) / u64::BITS as usize)) - (1 << (start / u64::BITS as usize))
        };
        let native = layout
            .ram_ra()
            .iter()
            .chain(layout.bytecode_ra())
            .filter(|chunk| usize::from(chunk.start()) < SHEET_COLUMNS)
            .fold(0, |mask, chunk| {
                let start = usize::from(chunk.start());
                mask | words(start, start + chunk.indicators())
            });
        rects
            .fold(0, |mask, (_, rect)| {
                mask | (native & words(rect.column, rect.column + (1 << rect.log_columns)))
            })
            .count_ones() as usize
    }
}

enum Budget<'a> {
    /// Gap-free native sheet. Its initial free bins and growth bins have distinct sizes.
    Single {
        used: usize,
        log_t: TraceExponent,
    },
    Fixed(&'a Site),
}

#[derive(Clone)]
enum Fit {
    Area(usize),
    Exact(Placement),
}

impl Fit {
    fn log_sheets(&self) -> usize {
        match self {
            Self::Area(g) => *g,
            Self::Exact(placement) => placement.log_committed_sheets(),
        }
    }
}

impl Budget<'_> {
    fn fit<'a>(&self, area: u64, choices: impl Iterator<Item = Choice<'a>> + Clone) -> Option<Fit> {
        match *self {
            Self::Single { used, log_t } => {
                let columns = ((area >> log_t.get())
                    + u64::from(area & ((1u64 << log_t.get()) - 1) != 0))
                .checked_add(used as u64)?;
                let sheets = columns
                    .div_ceil(SHEET_COLUMNS as u64)
                    .checked_next_power_of_two()?;
                let g = sheets.ilog2() as usize;
                (usize::from(log_t.get()) + g <= MAX_LOG_ROWS).then_some(Fit::Area(g))
            }
            Self::Fixed(site) => PlacementInput::new(choices).place(site).map(Fit::Exact),
        }
    }
}

struct Upgrade<'a> {
    index: usize,
    next: Choice<'a>,
    saved_chunks: u32,
    extra_width: u32,
    log_records: u32,
}

impl Upgrade<'_> {
    /// A chunk costs two certificate tables of `2^m` entries; each added cell
    /// costs a coefficient in the direct, mirror and padding reads the verifier folds.
    fn pays(&self) -> bool {
        Self::worth(self.extra_width, self.saved_chunks, self.log_records)
    }

    fn worth(extra_width: u32, saved_chunks: u32, log_records: u32) -> bool {
        3 * u64::from(extra_width) <= u64::from(saved_chunks) << (log_records + 1)
    }

    fn priority(&self, other: &Self) -> Ordering {
        (self.saved_chunks * other.extra_width)
            .cmp(&(other.saved_chunks * self.extra_width))
            .then(self.log_records.cmp(&other.log_records))
            .then(other.index.cmp(&self.index))
    }
}

fn preferred(frontier: &[Point]) -> usize {
    frontier
        .partition_point(|&(_, cells)| cells <= 64)
        .saturating_sub(1)
}

#[derive(Clone)]
struct Baseline<'a> {
    choices: Vec<Choice<'a>>,
    area: u64,
    fit: Fit,
}

impl<'a> Baseline<'a> {
    fn choose(
        frontier: &'a [Point],
        families: &'a [FamilySegments<'a>],
        fixed_area: u64,
        budget: &Budget,
    ) -> Result<Self, SelectError> {
        let preferred = preferred(frontier);
        let try_compact = preferred != 0 && families.iter().any(|f| f.pointer.is_some());
        std::iter::once(preferred)
            .chain(try_compact.then_some(0))
            .filter_map(|index| {
                let (point, wider) = frontier.get(index..)?.split_first()?;
                let choices: Vec<_> = families
                    .iter()
                    .map(|family| Choice {
                        family,
                        point: *point,
                        wider,
                    })
                    .collect();
                let area = choices
                    .iter()
                    .map(|c| c.variable_area())
                    .fold(fixed_area, u64::saturating_add);
                let fit = budget.fit(area, choices.iter().copied())?;
                Some(Baseline { choices, area, fit })
            })
            .min_by_key(|p| p.fit.log_sheets())
            .ok_or(SelectError::NoFit)
    }

    fn upgrade(&mut self, budget: &Budget) {
        loop {
            let mut best = None;
            for (index, old) in self.choices.iter().copied().enumerate() {
                let (Some(next), Some(table)) = (old.next(), &old.family.pointer) else {
                    continue;
                };
                let upgrade = Upgrade {
                    index,
                    next,
                    saved_chunks: u32::from(old.point.0 - next.point.0),
                    extra_width: u32::from(next.point.1 - old.point.1),
                    log_records: table.log_records(),
                };
                if !upgrade.pays()
                    || best
                        .as_ref()
                        .is_some_and(|(prior, _, _)| upgrade.priority(prior).is_le())
                {
                    continue;
                }
                let next_area = self
                    .area
                    .saturating_add(next.variable_area() - old.variable_area());
                let trial = self
                    .choices
                    .iter()
                    .enumerate()
                    .map(|(i, c)| if i == index { next } else { *c });
                if let Some(fit) = budget
                    .fit(next_area, trial)
                    .filter(|fit| fit.log_sheets() == self.fit.log_sheets())
                {
                    best = Some((upgrade, next_area, fit));
                }
            }
            let Some((upgrade, area, fit)) = best else {
                break;
            };
            if let Some(choice) = self.choices.get_mut(upgrade.index) {
                *choice = upgrade.next;
            }
            self.area = area;
            self.fit = fit;
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub(crate) enum SelectError {
    #[error(transparent)]
    Trace(#[from] PointerError),
    #[error(transparent)]
    Layout(#[from] LayoutError),
    #[error("record exponent exceeds the trace exponent")]
    RecordExponent,
    #[error("no family placement fits the committed row limit")]
    NoFit,
}

/// Rectangles follow the family order; each family's chunk count is `None` without a pointer.
/// `misaligned` is set when a word-update segment got narrower columns than its word.
/// `mixed_words` counts the trace-row words holding both native indicators and a
/// packed-read rectangle; the CPU cycle reduction projects each such word in full.
#[cfg_attr(test, derive(Debug, PartialEq, Eq))]
pub(crate) struct UnifiedPlan {
    pub(crate) layout: Layout,
    pub(crate) placement: Placement,
    pub(crate) pointer_chunks: Vec<Option<u8>>,
    pub(crate) misaligned: bool,
    mixed_words: usize,
}

impl UnifiedPlan {
    fn frontier(
        log_t: TraceExponent,
        families: &[FamilySegments],
    ) -> Result<Vec<Point>, SelectError> {
        #[cfg(feature = "test-utils")]
        super::work::unified_layout_search();
        let frontier = pareto_pointer_frontier(log_t)?;
        if families
            .iter()
            .filter_map(|f| f.pointer.as_ref())
            .any(|t| t.log_records() > u32::from(log_t.get()))
        {
            return Err(SelectError::RecordExponent);
        }
        Ok(frontier)
    }

    /// Selects pointers and places every family on `layout`'s native widths.
    pub(crate) fn on_layout(
        layout: &Layout,
        log_t: TraceExponent,
        families: Families,
    ) -> Result<Self, SelectError> {
        let frontier = Self::frontier(log_t, families.rest)?;
        let prefix = families.prefix_on(&ram_widths(layout))?;
        let families = families.with(&prefix);
        let site = Site::new(layout, usize::from(log_t.get())).map_err(|_| SelectError::NoFit)?;
        let budget = Budget::Fixed(&site);
        let mut selected = Baseline::choose(&frontier, &families, fixed_area(&families), &budget)?;
        selected.upgrade(&budget);
        let Fit::Exact(placement) = selected.fit else {
            return Err(SelectError::NoFit);
        };
        let input = PlacementInput::new(selected.choices.iter().copied());
        Ok(Self::new(
            layout.clone(),
            placement,
            &selected.choices,
            log_t,
            &input,
        ))
    }

    #[cfg(test)]
    pub(crate) fn select(
        base: &Layout,
        log_t: TraceExponent,
        families: &[FamilySegments],
    ) -> Result<Self, SelectError> {
        Self::select_with(
            base,
            log_t,
            Families {
                prefix: None,
                rest: families,
            },
        )
    }

    /// Selects native widths and pointers jointly. The prefix's RAM blocks
    /// take each candidate's RAM widths, so its baseline is chosen per RAM
    /// chunk count at the minimum occupied width, then fitted at each
    /// candidate's own; only candidates at the least committed sheets compete.
    pub(crate) fn select_with(
        base: &Layout,
        log_t: TraceExponent,
        families: Families,
    ) -> Result<Self, SelectError> {
        if base.log_sheets() > 0 {
            return Self::on_layout(base, log_t, families);
        }
        #[cfg(not(target_os = "zkvm"))]
        if let Some(plan) = incremental::select(base, log_t, families) {
            #[cfg(feature = "test-utils")]
            super::work::unified_layout_search();
            return Ok(plan);
        }
        Self::select_full(base, log_t, families)
    }

    fn select_full(
        base: &Layout,
        log_t: TraceExponent,
        families: Families,
    ) -> Result<Self, SelectError> {
        let frontier = Self::frontier(log_t, families.rest)?;

        let mut pairs: Vec<_> =
            chunk_count_candidates(base.log_K_bytecode(), base.log_K_ram()).collect();
        // Minimum occupied width attains the global sheet minimum for each baseline.
        let min_used = FIXED_COLUMNS
            + pairs
                .iter()
                .map(|(key, _)| key.2)
                .min()
                .ok_or(SelectError::NoFit)?;
        pairs.sort_unstable();
        let mut used_ram = [false; MAX_CHUNKS + 1];
        for &(_, (_, ram)) in &pairs {
            *used_ram.get_mut(ram).ok_or(SelectError::NoFit)? = true;
        }
        let cost = families
            .prefix_cost(base.log_K_ram())
            .ok_or(SelectError::NoFit)?;
        let shared = cost.ranks == 0 && cost.blocks.iter().all(|&r| r == 0);
        let at_least = Budget::Single {
            used: min_used,
            log_t,
        };
        let fixed = fixed_area(families.rest);
        // The prefix has no pointer. Only its area enters the baseline
        // and upgrade comparisons, so defer expansion until placement.
        let list = families.with(&[]);
        let baselines = used_ram
            .into_iter()
            .enumerate()
            .map(|(ram, present)| {
                let needed = if shared { ram == 0 } else { present };
                if !needed {
                    return Ok(None);
                }
                let prefix_area = if shared {
                    cost.fixed
                } else {
                    let widths =
                        balanced_widths(base.log_K_ram(), ram).ok_or(SelectError::NoFit)?;
                    cost.area(&widths).ok_or(SelectError::NoFit)?
                };
                Ok(Baseline::choose(
                    &frontier,
                    &list,
                    fixed.saturating_add(prefix_area),
                    &at_least,
                )
                .ok())
            })
            .collect::<Result<Vec<_>, SelectError>>()?;
        let mut orders: [_; MAX_CHUNKS + 1] = std::array::from_fn(|_| Vec::new());
        let fitted = |native_key: (usize, usize, usize, usize), ram: usize| {
            let baseline = baselines.get(if shared { 0 } else { ram })?.as_ref()?;
            let budget = Budget::Single {
                used: FIXED_COLUMNS + native_key.2,
                log_t,
            };
            let fit = budget.fit(baseline.area, baseline.choices.iter().copied())?;
            Some((baseline, budget, fit))
        };
        let least = (pairs.iter())
            .filter_map(|&(key, (_, ram))| fitted(key, ram).map(|(_, _, fit)| fit.log_sheets()))
            .min()
            .ok_or(SelectError::NoFit)?;
        let packed = families.rest.iter().any(|f| {
            f.pointer.is_some_and(|p| p.packed_read && p.ranks > 0)
                || f.fixed.iter().any(|s| s.packed_read)
        });
        let word = families
            .rest
            .iter()
            .filter(|f| !f.fixed.is_empty())
            .filter_map(|f| f.word_log)
            .max();
        let mut best = None;
        for (native_key, (bc, ram)) in pairs {
            let Some((baseline, budget, fit)) =
                fitted(native_key, ram).filter(|(_, _, fit)| fit.log_sheets() == least)
            else {
                continue;
            };
            let used = FIXED_COLUMNS + native_key.2;
            // If the entire spare region shares the last native word,
            // every packed placement mixes. A wider word cannot align there.
            if least == 0
                && packed
                && used > SHEET_COLUMNS - u64::BITS as usize
                && best.as_ref().is_some_and(|(_, plan): &(_, Self)| {
                    !plan.misaligned
                        || word.is_some_and(|w| {
                            (SHEET_COLUMNS - used)
                                .checked_ilog2()
                                .is_none_or(|width| width < w)
                        })
                })
            {
                continue;
            }
            let mut selected = baseline.clone();
            selected.fit = fit;
            selected.upgrade(&budget);
            // Candidate keys already determine every spare column. Materialize
            // the layout only after the candidate passes placement.
            let site = Site::single(used, usize::from(log_t.get()));
            let orders = orders
                .get_mut(if shared { 0 } else { ram })
                .ok_or(SelectError::NoFit)?;
            let index = orders.iter().position(|(points, _): &(Vec<Point>, _)| {
                points
                    .iter()
                    .copied()
                    .eq(selected.choices.iter().map(|c| c.point))
            });
            let index = if let Some(index) = index {
                index
            } else {
                let widths = balanced_widths(base.log_K_ram(), ram).ok_or(SelectError::NoFit)?;
                let prefix = families.prefix_on(&widths)?;
                let actual = families.with(&prefix);
                let choices = selected
                    .choices
                    .iter()
                    .zip(&actual)
                    .map(|(choice, family)| Choice { family, ..*choice });
                orders.push((
                    selected.choices.iter().map(|c| c.point).collect(),
                    PlacementInput::new(choices),
                ));
                orders.len() - 1
            };
            let (_, input) = orders.get_mut(index).ok_or(SelectError::NoFit)?;
            // Every contender fits the same sheet count. With no alignment
            // retry, a packed rectangle in the last native word cannot beat
            // an aligned incumbent, whose native key preceded this one.
            let placement = if input.word_checks.is_empty()
                && best
                    .as_ref()
                    .is_some_and(|(_, plan): &(_, Self)| !plan.misaligned)
            {
                match input
                    .place_unmixed(&site, used, log_t)
                    .map_err(|_| SelectError::NoFit)?
                {
                    ControlFlow::Continue(placement) => placement,
                    ControlFlow::Break(_) => continue,
                }
            } else {
                input.place(&site).ok_or(SelectError::NoFit)?
            };
            let layout = base.with_read_address_counts(bc, ram)?;
            let winner = Self::new(layout, placement, &selected.choices, log_t, input);
            let key = (winner.cost(), native_key);
            if best.as_ref().is_none_or(|(k, _)| key < *k) {
                if winner.mixed_words == 0 && !winner.misaligned {
                    return Ok(winner);
                }
                best = Some((key, winner));
            }
        }
        best.map(|(_, plan)| plan).ok_or(SelectError::NoFit)
    }

    /// Places `families` on this plan's layout and pointers, unless that is worse
    /// in any part of [`Self::cost`].
    pub(crate) fn replace(&self, log_t: TraceExponent, families: Families) -> Option<Self> {
        let plan = self.replacement(log_t, families)?;
        let (new, old) = (plan.cost(), self.cost());
        (new.0 <= old.0 && new.1 <= old.1 && new.2 <= old.2).then_some(plan)
    }

    fn replacement(&self, log_t: TraceExponent, families: Families) -> Option<Self> {
        #[cfg(not(target_os = "zkvm"))]
        if let Some(plan) = incremental::replacement(self, log_t, families) {
            return Some(plan);
        }
        let prefix = families.prefix_on(&ram_widths(&self.layout)).ok()?;
        let families = families.with(&prefix);
        let choices = (families.iter().zip(&self.pointer_chunks))
            .map(|(family, &chunks)| {
                let point = match chunks {
                    Some(chunks) => {
                        let pointer = Pointer::balanced(u32::from(log_t.get()), u32::from(chunks));
                        (chunks, u16::try_from(pointer.ok()?.committed_bits()).ok()?)
                    }
                    None => (0, 0),
                };
                Some(Choice {
                    family,
                    point,
                    wider: &[],
                })
            })
            .collect::<Option<Vec<_>>>()?;
        let site = Site::new(&self.layout, usize::from(log_t.get())).ok()?;
        self.replace_on(log_t, &site, &choices, &mut PlacementInput::default())
    }

    fn replace_on(
        &self,
        log_t: TraceExponent,
        site: &Site,
        choices: &[Choice],
        input: &mut PlacementInput,
    ) -> Option<Self> {
        input.reset(choices.iter().copied());
        let placement = input.place(site)?;
        Some(Self::new(
            self.layout.clone(),
            placement,
            choices,
            log_t,
            input,
        ))
    }

    /// The selector's order: committed sheets, mixed words, then misalignment.
    fn cost(&self) -> (u64, usize, bool) {
        (
            self.placement.committed_sheets(),
            self.mixed_words,
            self.misaligned,
        )
    }

    fn new(
        layout: Layout,
        placement: Placement,
        choices: &[Choice],
        log_t: TraceExponent,
        input: &PlacementInput,
    ) -> Self {
        let pointer_chunks = choices
            .iter()
            .map(|c| c.family.pointer.as_ref().map(|_| c.point.0))
            .collect();
        let misaligned = !input.aligned(&placement);
        let mixed_words = input.mixed_words(&layout, &placement, log_t);
        Self {
            layout,
            placement,
            pointer_chunks,
            misaligned,
            mixed_words,
        }
    }
}

#[cfg(target_os = "zkvm")]
impl RecordPlacement {
    /// Guest builds always use the full selector.
    pub fn with_selection_cache<R>(_enabled: bool, run: impl FnOnce() -> R) -> R {
        run()
    }
}

#[cfg(test)]
mod tests;
