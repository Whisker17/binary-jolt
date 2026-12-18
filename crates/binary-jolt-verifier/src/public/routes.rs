//! Sparse binary route tensors generated from the configuration's decode forms.

use crate::ids::Router;
use crate::points::{self, PointsError};
pub use binary_jolt_arith::RouteEntry;
use binary_jolt_arith::{Configuration, Layout};
#[cfg(any(test, feature = "test-utils"))]
use builder::Builder;
use jolt_field::JoltField;
pub use source_list::{
    factor_bits, source_list, Factor, SourceList, SourceWord, VARIANT_BITS_SOURCE,
    VARIANT_COUNT_SOURCES, VARIANT_ONE_SOURCE,
};
use source_list::{source_factors, source_words_for};
use std::borrow::Cow;
#[cfg(feature = "test-utils")]
use std::cell::Cell;
#[cfg(any(test, feature = "test-utils"))]
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
#[cfg(any(test, feature = "test-utils"))]
pub use template::{check_lane_template, lane_template_layouts, LaneTemplateCheck};
use template::{LaneParameters, Template, INACTIVE};

mod builder;
pub mod lane;
mod source_list;
mod template;
#[cfg(feature = "fixture-generation")]
pub use template::generate::{lane_route_bytes, lane_routes_fresh};

#[cfg(feature = "test-utils")]
std::thread_local! {
    static DISABLE_STRADDLE_CONTROL: Cell<bool> = const { Cell::new(false) };
}

#[cfg(feature = "test-utils")]
pub fn straddle_control_disabled_for_test() -> bool {
    DISABLE_STRADDLE_CONTROL.with(Cell::get)
}

#[cfg(feature = "test-utils")]
pub fn without_straddle_control_for_test<T>(test: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            DISABLE_STRADDLE_CONTROL.with(|value| value.set(self.0));
        }
    }
    let _restore = Restore(DISABLE_STRADDLE_CONTROL.with(|value| value.replace(true)));
    test()
}

/// Evaluation weights of the two scalar count sources at the short source point.
pub fn variant_count_weights<F: JoltField>(x: &[F]) -> Result<[F; 2], PointsError> {
    let end = LOW + VARIANT_WORD_BITS;
    let source = x.get(..end).ok_or(PointsError::Dimension {
        expected: end,
        actual: x.len(),
    })?;
    let [load, store] = VARIANT_COUNT_SOURCES;
    Ok([
        points::eq_index(source, load)?,
        points::eq_index(source, store)?,
    ])
}

/// Number of routing variables of the short sum-check: the widest router's extent.
pub const SHORT_VARIABLES: usize = {
    let mut variables = 0;
    let mut rest: &[Router] = &ROUTERS;
    while let [router, tail @ ..] = rest {
        let extent = RouterSlots::extent(*router);
        if extent > variables {
            variables = extent;
        }
        rest = tail;
    }
    variables
};

pub const ROUTERS: [Router; 5] = [
    Router::Variant,
    Router::Shift,
    Router::Memory,
    Router::Compare,
    Router::Branch,
];

/// Variant source words: the named words, the `Bits` words 8–11, the constant in word 12
/// and the two straddle counts in words 13–14 under `zicclsm`.
const VARIANT_WORD_BITS: usize = 4;
/// Most factors in one source list; the kernels' row selector reads at most three.
const MAX_FACTORS: usize = 3;

/// One router's routing variables, laid out once at the widths of
/// `Configuration::ALL_ON`: the bit of a word in slots 0–5, then the `Pos` digits the
/// router reads (the low digit in slots 6–8, the high digit in slots 9–11), then its word
/// index, then its other selector factors in order. The slots above them are idle, so
/// every router is active on a prefix of the slots and each field has the same slots in
/// every configuration. A configuration that needs fewer bits in a field uses the field's
/// low slots and leaves its top slots idle.
#[derive(Debug)]
struct RouterSlots {
    /// The word slots the configuration uses, low bit first.
    words: Range<usize>,
    /// The source list's factors in order, each with the slots the configuration uses.
    factors: [Option<(Factor, Range<usize>)>; MAX_FACTORS],
    /// Source slots, then selector slots in factor order, then idle slots ascending.
    order: [usize; SHORT_VARIABLES],
    sources: usize,
    selectors: usize,
}

/// The routers' slots in `ROUTERS` order, indexed by `zicclsm`: a source list's word-index
/// width depends on the configuration only through `zicclsm` (`source_words_for`), and
/// every factor width is the same in every configuration.
static SLOTS: [[RouterSlots; 5]; 2] = [
    RouterSlots::routers(Configuration::RV64I),
    RouterSlots::routers(Configuration::ALL_ON),
];
const _: () = assert!(!Configuration::RV64I.zicclsm() && Configuration::ALL_ON.zicclsm());

impl RouterSlots {
    const fn routers(configuration: Configuration) -> [Self; 5] {
        [
            Self::new(Router::Variant, configuration),
            Self::new(Router::Shift, configuration),
            Self::new(Router::Memory, configuration),
            Self::new(Router::Compare, configuration),
            Self::new(Router::Branch, configuration),
        ]
    }

    /// Bits of the router's word index under `configuration`.
    const fn word_bits(router: Router, configuration: Configuration) -> usize {
        match router {
            Router::Variant => VARIANT_WORD_BITS,
            Router::Shift | Router::Memory | Router::Compare | Router::Branch => {
                source_words_for(router, configuration.zicclsm())
                    .len()
                    .next_power_of_two()
                    .ilog2() as usize
            }
        }
    }

    #[expect(
        clippy::panic,
        reason = "evaluated only for SLOTS and SHORT_VARIABLES, where a factor without a width stops the build"
    )]
    const fn bits(factor: Factor, configuration: Configuration) -> usize {
        match factor_bits(factor, configuration) {
            Ok(bits) => bits,
            Err(_) => panic!("source-list factor without a width"),
        }
    }

    /// First slot of `Pos` digit `digit`: the digits follow the bit slots in order.
    const fn pos_start(digit: u8) -> usize {
        let mut start = LOW;
        let mut lower = 0;
        while lower < digit {
            start += Self::bits(Factor::Pos(lower), Configuration::ALL_ON);
            lower += 1;
        }
        start
    }

    /// First slot of the word field: above the bit slots and every `Pos` digit the
    /// router reads.
    const fn word_start(router: Router) -> usize {
        let mut start = LOW;
        let mut rest = source_factors(router);
        while let [factor, tail @ ..] = rest {
            if let Factor::Pos(digit) = *factor {
                let end = Self::pos_start(digit) + Self::bits(*factor, Configuration::ALL_ON);
                if end > start {
                    start = end;
                }
            }
            rest = tail;
        }
        start
    }

    /// First slot of the selector factors other than `Pos` digits, after the word field.
    const fn upper_start(router: Router) -> usize {
        Self::word_start(router) + Self::word_bits(router, Configuration::ALL_ON)
    }

    /// Slots of the all-on layout, the widest every configuration fits in.
    const fn extent(router: Router) -> usize {
        let mut end = Self::upper_start(router);
        let mut rest = source_factors(router);
        while let [factor, tail @ ..] = rest {
            if !matches!(factor, Factor::Pos(_)) {
                end += Self::bits(*factor, Configuration::ALL_ON);
            }
            rest = tail;
        }
        end
    }

    #[expect(
        clippy::indexing_slicing,
        reason = "evaluated only for SLOTS, where an out-of-range factor stops the build"
    )]
    const fn new(router: Router, configuration: Configuration) -> Self {
        let start = Self::word_start(router);
        let words = start..start + Self::word_bits(router, configuration);
        let mut order = [0; SHORT_VARIABLES];
        let mut taken = [false; SHORT_VARIABLES];
        let mut len = Self::take(&mut order, &mut taken, 0, 0..LOW);
        len = Self::take(&mut order, &mut taken, len, words.start..words.end);
        let sources = len;
        let mut factors = [const { None }; MAX_FACTORS];
        let mut upper = Self::upper_start(router);
        let mut index = 0;
        let mut rest = source_factors(router);
        while let [factor, tail @ ..] = rest {
            let start = if let Factor::Pos(digit) = *factor {
                Self::pos_start(digit)
            } else {
                upper += Self::bits(*factor, Configuration::ALL_ON);
                upper - Self::bits(*factor, Configuration::ALL_ON)
            };
            let bits = Self::bits(*factor, configuration);
            len = Self::take(&mut order, &mut taken, len, start..start + bits);
            factors[index] = Some((*factor, start..start + bits));
            index += 1;
            rest = tail;
        }
        let selectors = len - sources;
        let mut slot = 0;
        while slot < SHORT_VARIABLES {
            if !taken[slot] {
                order[len] = slot;
                len += 1;
            }
            slot += 1;
        }
        Self {
            words,
            factors,
            order,
            sources,
            selectors,
        }
    }

    /// Appends `slots` to `order` from `len`; a slot placed twice stops the build.
    #[expect(
        clippy::indexing_slicing,
        reason = "evaluated only for SLOTS, where an out-of-range slot stops the build"
    )]
    const fn take(
        order: &mut [usize; SHORT_VARIABLES],
        taken: &mut [bool; SHORT_VARIABLES],
        mut len: usize,
        slots: Range<usize>,
    ) -> usize {
        let mut slot = slots.start;
        while slot < slots.end {
            assert!(!taken[slot], "router slots overlap");
            taken[slot] = true;
            order[len] = slot;
            len += 1;
            slot += 1;
        }
        len
    }

    fn for_configuration(router: Router, configuration: Configuration) -> &'static Self {
        let [narrow, wide] = &SLOTS;
        let [variant, shift, memory, compare, branch] = if configuration.zicclsm() {
            wide
        } else {
            narrow
        };
        match router {
            Router::Variant => variant,
            Router::Shift => shift,
            Router::Memory => memory,
            Router::Compare => compare,
            Router::Branch => branch,
        }
    }

    /// Source, selector and idle slots.
    #[expect(
        clippy::indexing_slicing,
        reason = "`new` places sources and selectors among the SHORT_VARIABLES slots"
    )]
    fn parts(&self) -> (&[usize], &[usize], &[usize]) {
        let selectors = self.sources + self.selectors;
        (
            &self.order[..self.sources],
            &self.order[self.sources..selectors],
            &self.order[selectors..],
        )
    }
}

pub fn source_slots_for(router: Router, configuration: Configuration) -> &'static [usize] {
    RouterSlots::for_configuration(router, configuration)
        .parts()
        .0
}
pub fn selector_slots_for(router: Router, configuration: Configuration) -> &'static [usize] {
    RouterSlots::for_configuration(router, configuration)
        .parts()
        .1
}
pub fn idle_slots_for(router: Router, configuration: Configuration) -> &'static [usize] {
    RouterSlots::for_configuration(router, configuration)
        .parts()
        .2
}
pub fn word_slots_for(router: Router, configuration: Configuration) -> Range<usize> {
    RouterSlots::for_configuration(router, configuration)
        .words
        .clone()
}

/// Always absent. Retained for reference router proving and Lean citations.
pub fn capture_weights<F: JoltField>(
    _x: &[F],
    _configuration: Configuration,
) -> Result<Option<[F; 2]>, PointsError> {
    Ok(None)
}

pub fn factor_slots_for(
    router: Router,
    factor: Factor,
    configuration: Configuration,
) -> Result<Range<usize>, PointsError> {
    RouterSlots::for_configuration(router, configuration)
        .factors
        .iter()
        .flatten()
        .find(|(entry, _)| *entry == factor)
        .map(|(_, slots)| slots.clone())
        .ok_or(PointsError::MissingFactor { router, factor })
}
pub fn restriction_for<F: Copy>(
    router: Router,
    point: &[F],
    configuration: Configuration,
) -> Result<Vec<F>, PointsError> {
    if point.len() != SHORT_VARIABLES {
        return Err(PointsError::Dimension {
            expected: SHORT_VARIABLES,
            actual: point.len(),
        });
    }
    source_slots_for(router, configuration)
        .iter()
        .chain(selector_slots_for(router, configuration))
        .map(|&slot| {
            point.get(slot).copied().ok_or(PointsError::Dimension {
                expected: SHORT_VARIABLES,
                actual: point.len(),
            })
        })
        .collect()
}
pub fn source_slots(router: Router) -> &'static [usize] {
    source_slots_for(router, Configuration::RV64I)
}
pub fn selector_slots(router: Router) -> &'static [usize] {
    selector_slots_for(router, Configuration::RV64I)
}
pub fn idle_slots(router: Router) -> &'static [usize] {
    idle_slots_for(router, Configuration::RV64I)
}
pub fn word_slots(router: Router) -> Range<usize> {
    word_slots_for(router, Configuration::RV64I)
}
pub fn factor_slots(router: Router, factor: Factor) -> Result<Range<usize>, PointsError> {
    factor_slots_for(router, factor, Configuration::RV64I)
}
pub fn restriction<F: Copy>(router: Router, point: &[F]) -> Result<Vec<F>, PointsError> {
    restriction_for(router, point, Configuration::RV64I)
}
/// Recovers the shared short point from the router with no idle coordinates.
pub(crate) fn short_point<F: JoltField>(compare: &[F]) -> Result<Vec<F>, PointsError> {
    if compare.len() != SHORT_VARIABLES {
        return Err(PointsError::Dimension {
            expected: SHORT_VARIABLES,
            actual: compare.len(),
        });
    }
    let mut point = vec![F::zero(); SHORT_VARIABLES];
    for (slot, value) in source_slots(Router::Compare)
        .iter()
        .chain(selector_slots(Router::Compare))
        .zip(compare)
    {
        let target = point.get_mut(*slot).ok_or(PointsError::Dimension {
            expected: SHORT_VARIABLES,
            actual: *slot,
        })?;
        *target = *value;
    }
    Ok(point)
}
pub fn projected_index_for(
    router: Router,
    index: usize,
    configuration: Configuration,
) -> (usize, usize) {
    let project = |slots: &[usize]| {
        let mut value = 0;
        for (i, slot) in slots.iter().enumerate() {
            value |= ((index >> slot) & 1) << i;
        }
        value
    };
    (
        project(source_slots_for(router, configuration)),
        project(selector_slots_for(router, configuration)),
    )
}

/// The five routers' sparse tensors, stored as runs inside 64-aligned column and source blocks.
/// The lane tensors are the substituted templates: their `Variant` runs leave out the
/// lowest-address and RAM-address wires, which `lane` holds.
#[derive(Clone, Debug)]
pub struct RouteTensors {
    routers: [RouteRuns; 5],
    lane: Option<LaneParameters<'static>>,
    configuration: Configuration,
    straddle_load: bool,
}

impl RouteTensors {
    #[cfg(feature = "test-utils")]
    fn built(
        builder: Builder<'_>,
        layout: &Layout,
        straddle_load: bool,
    ) -> Result<Self, PointsError> {
        let [variant, shift, memory, compare, branch] = builder.routes()?;
        Ok(Self {
            configuration: layout.configuration(),
            straddle_load,
            routers: [
                RouteRuns::new(&variant)?,
                RouteRuns::new(&shift)?,
                RouteRuns::new(&memory)?,
                RouteRuns::new(&compare)?,
                RouteRuns::new(&branch)?,
            ],
            lane: None,
        })
    }
    /// The tensors into the 448 columns of the one-lane relation: the configuration's
    /// template with `layout`'s lowest address and RAM chunks substituted.
    pub fn lane(layout: &Layout, straddle_load: bool) -> Result<Self, PointsError> {
        #[cfg(feature = "test-utils")]
        if straddle_control_disabled_for_test() {
            let builder = Builder::new(layout, straddle_load).without_straddle_control();
            return Self::built(builder, layout, straddle_load);
        }
        let (routers, lane) = Template::lane().substitute(layout, straddle_load)?;
        Ok(Self {
            configuration: layout.configuration(),
            straddle_load,
            routers,
            lane: Some(lane),
        })
    }
    pub const fn straddle_load(&self) -> bool {
        self.straddle_load
    }
    /// The router's entries in canonical order, expanded from its runs.
    /// A run stream whose counts overrun it returns `TableIndex` for the last word the
    /// overrunning read needed.
    pub fn entries(&self, router: Router) -> Result<Vec<RouteEntry>, PointsError> {
        let mut entries = self.runs(router)?.entries()?;
        match &self.lane {
            Some(lane) if router == Router::Variant => {
                entries.extend(lane.entries()?);
                Ok(cancel_even_runs(entries))
            }
            _ => {
                entries.sort_unstable();
                Ok(entries)
            }
        }
    }
    fn runs(&self, router: Router) -> Result<&RouteRuns, PointsError> {
        self.routers.get(router.index()).ok_or(PointsError::Index {
            index: router.index(),
            variables: 3,
        })
    }
    /// Evaluates one tensor at the witness-column point behind `tables` and the short point `x`.
    /// Each group of runs costs one product, so the work is far below one per entry.
    pub(crate) fn weight<F: JoltField>(
        &self,
        router: Router,
        tables: &RouteTables<F>,
        x: &[F],
    ) -> Result<F, PointsError> {
        let restricted = restriction_for(router, x, self.configuration)?;
        let (source, selector) =
            restricted.split_at(source_slots_for(router, self.configuration).len());
        // The tables evaluate the low six source slots at `x[..6]`, which holds because every
        // router's low six source slots are the identity; the runs test asserts this.
        let high = source.get(LOW..).ok_or(PointsError::Dimension {
            expected: LOW,
            actual: source.len(),
        })?;
        let sources = points::equality_table(high)?;
        let selectors = points::equality_table(selector)?;
        let mut sum = self.runs(router)?.evaluate(tables, &sources, &selectors)?;
        if let (Some(lane), Router::Variant) = (&self.lane, router) {
            sum += lane.weight(tables, &sources, &selectors)?;
        }
        for slot in idle_slots_for(router, self.configuration) {
            sum *= F::one()
                + *x.get(*slot).ok_or(PointsError::Dimension {
                    expected: SHORT_VARIABLES,
                    actual: x.len(),
                })?;
        }
        Ok(sum)
    }
}

/// Variables of a column or source within its 64-aligned block.
const LOW: usize = 6;
const BLOCK: usize = 1 << LOW;
/// Offsets of the 127 diagonals `source - column` of a block, each holding its
/// `BLOCK - |d| + 1` prefix sums; the last entry is the table length.
#[expect(
    clippy::indexing_slicing,
    reason = "constant evaluation fails on an out-of-range index"
)]
const DIAGONALS: [u16; 2 * BLOCK] = {
    let mut offsets = [0; 2 * BLOCK];
    let mut k = 1;
    while k < 2 * BLOCK {
        let d = (k - 1).abs_diff(BLOCK - 1);
        offsets[k] = offsets[k - 1] + (BLOCK - d + 1) as u16;
        k += 1;
    }
    offsets
};

/// Prefix sums of one 64-entry column vector `v` against the short point's low table:
/// `column_prefix` along columns, and `diagonals` of `v[a]·eq(x_low, a + d)` along each
/// diagonal `d`, laid out by [`DIAGONALS`].
#[derive(Clone, Debug)]
struct LowTables<F> {
    column_prefix: Vec<F>,
    diagonals: Vec<F>,
}
impl<F: JoltField> LowTables<F> {
    /// Uses `BLOCK^2` products.
    fn new(column_low: &[F], source_low: &[F]) -> Self {
        let mut sum = F::zero();
        let column_prefix: Vec<F> = std::iter::once(sum)
            .chain(column_low.iter().map(|value| {
                sum += *value;
                sum
            }))
            .collect();
        let mut diagonals = Vec::with_capacity(DIAGONALS.last().map_or(0, |len| usize::from(*len)));
        for d in 1 - BLOCK as isize..BLOCK as isize {
            let (columns, sources) = if d < 0 {
                (column_low.get(d.unsigned_abs()..), source_low.get(..))
            } else {
                (column_low.get(..), source_low.get(d.unsigned_abs()..))
            };
            let mut sum = F::zero();
            diagonals.push(sum);
            diagonals.extend(
                columns
                    .unwrap_or_default()
                    .iter()
                    .zip(sources.unwrap_or_default())
                    .map(|(column, source)| {
                        sum += *column * *source;
                        sum
                    }),
            );
        }
        Self {
            column_prefix,
            diagonals,
        }
    }
}

/// Tables at one column weighting and short point `x`, shared by the five routers.
/// Column `64b + a` weighs `scale_b·low_b[a]`, where block `b` names its scale and one of
/// a few 64-entry low vectors, each with its own [`LowTables`].
#[derive(Clone, Debug)]
pub(crate) struct RouteTables<F> {
    x_low: Vec<F>,
    source_low: Vec<F>,
    blocks: Vec<(F, usize)>,
    lows: Vec<LowTables<F>>,
}
impl<F: JoltField> RouteTables<F> {
    /// Column block `b` weighs `blocks[b].0` times the low vector `lows[blocks[b].1]`,
    /// each of `BLOCK` entries; a missing block or low vector fails when a run reads it.
    pub(crate) fn with_blocks(
        lows: &[Vec<F>],
        blocks: Vec<(F, usize)>,
        x: &[F],
    ) -> Result<Self, PointsError> {
        let x_low = x
            .get(..LOW)
            .ok_or(PointsError::Dimension {
                expected: LOW,
                actual: x.len(),
            })?
            .to_vec();
        let source_low = points::equality_table(&x_low)?;
        if let Some(low) = lows.iter().find(|low| low.len() != BLOCK) {
            return Err(PointsError::Dimension {
                expected: BLOCK,
                actual: low.len(),
            });
        }
        Ok(Self {
            lows: lows
                .iter()
                .map(|low| LowTables::new(low, &source_low))
                .collect(),
            x_low,
            source_low,
            blocks,
        })
    }
    /// The weight of column `c`, `scale_b·low_b[a]`.
    fn column_weight(&self, column: usize) -> Result<F, PointsError> {
        let (scale, low) = entry(&self.blocks, column / BLOCK)?;
        let prefix = &self
            .lows
            .get(low)
            .ok_or(PointsError::TableIndex {
                index: low,
                entries: self.lows.len(),
            })?
            .column_prefix;
        Ok(scale * (entry(prefix, column % BLOCK + 1)? - entry(prefix, column % BLOCK)?))
    }
    /// Whether these tables were built at the short point `x`.
    pub(crate) fn is_at(&self, x: &[F]) -> bool {
        x.get(..LOW) == Some(self.x_low.as_slice())
    }
}

/// Bit offset of the count in block and group words.
const COUNT: u32 = 16;
/// Bit offsets of the 13-bit start and end of a diagonal run.
const DIAGONAL_START: u32 = 6;
const DIAGONAL_END: u32 = 19;
const _: () = assert!(DIAGONALS[2 * BLOCK - 1] < 1 << (u32::BITS - DIAGONAL_END));

const fn field(word: u32, shift: u32, bits: u32) -> usize {
    ((word >> shift) & ((1 << bits) - 1)) as usize
}

/// One router's entries as a word stream grouped by block, then selector, then run.
/// With `selectors`, a group's selector is a pseudo-selector that `selectors` maps to the
/// selector, or to [`INACTIVE`] for a group outside the configuration.
/// A block word `column | source << 8 | groups << 16` names a `(column block, source block)`
/// pair and precedes its groups; a group word `selector | runs << 16` precedes its runs.
/// A diagonal run `start << 6 | end << 19` covers the cells behind diagonal-table entries
/// `start..end`, and a column run `1 | column << 8 | source << 16 | end << 24` the cells
/// `(a, source)` for `column <= a < end`.
#[derive(Clone, Debug, Default)]
struct RouteRuns {
    words: Cow<'static, [u32]>,
    selectors: Option<Vec<u16>>,
}
impl RouteRuns {
    #[cfg(any(test, feature = "test-utils"))]
    /// Covers each block-and-selector cell set with diagonal runs of length at least two,
    /// then column runs, then single cells.
    fn new(entries: &[RouteEntry]) -> Result<Self, PointsError> {
        let narrow = |value: usize, bits: u32| {
            if value >> bits == 0 {
                Ok(value as u32)
            } else {
                Err(PointsError::Index {
                    index: value,
                    variables: bits as usize,
                })
            }
        };
        let mut cells: BTreeMap<(u32, u32, u32), BTreeSet<(usize, usize)>> = BTreeMap::new();
        for entry in entries {
            let key = (
                narrow(entry.column >> LOW, u8::BITS)?,
                narrow(entry.source >> LOW, u8::BITS)?,
                narrow(entry.selector, u16::BITS)?,
            );
            let _ = cells
                .entry(key)
                .or_default()
                .insert((entry.column % BLOCK, entry.source % BLOCK));
        }
        let mut words = Vec::new();
        let mut block = None;
        for ((column, source, selector), mut set) in cells {
            let header = column | source << 8;
            let at = match block {
                Some((at, open)) if open == header => at,
                _ => {
                    words.push(header);
                    words.len() - 1
                }
            };
            block = Some((at, header));
            if let Some(word) = words.get_mut(at) {
                *word = word.checked_add(1 << COUNT).ok_or(PointsError::Index {
                    index: (*word >> COUNT) as usize + 1,
                    variables: (u32::BITS - COUNT) as usize,
                })?;
            }
            let group = words.len();
            words.push(selector);
            let mut diagonal: Vec<_> = set.iter().map(|&(a, f)| (f + BLOCK - a, a)).collect();
            diagonal.sort_unstable();
            for run in diagonal.chunk_by(|x, y| x.0 == y.0 && x.1 + 1 == y.1) {
                if let (Some(&(key, a)), true) = (run.first(), run.len() > 1) {
                    let f = key + a - BLOCK;
                    for i in 0..run.len() {
                        let _ = set.remove(&(a + i, f + i));
                    }
                    words.push(Self::diagonal(a, f, run.len()));
                }
            }
            let mut fill: Vec<_> = set.iter().map(|&(a, f)| (f, a)).collect();
            fill.sort_unstable();
            for run in fill.chunk_by(|x, y| x.0 == y.0 && x.1 + 1 == y.1) {
                if let Some(&(f, a)) = run.first() {
                    words.push(if run.len() > 1 {
                        1 | (a as u32) << 8 | (f as u32) << 16 | ((a + run.len()) as u32) << 24
                    } else {
                        Self::diagonal(a, f, 1)
                    });
                }
            }
            let runs = narrow(words.len() - group - 1, u32::BITS - COUNT)?;
            if let Some(word) = words.get_mut(group) {
                *word |= runs << COUNT;
            }
        }
        Ok(Self {
            words: Cow::Owned(words),
            selectors: None,
        })
    }
    /// The selector of a group word, `None` for an inactive group.
    fn selector(&self, group: u32) -> Result<Option<usize>, PointsError> {
        let selector = field(group, 0, 16);
        match &self.selectors {
            None => Ok(Some(selector)),
            Some(map) => Ok(Some(entry(map, selector)?)
                .filter(|h| *h != INACTIVE)
                .map(usize::from)),
        }
    }
    #[cfg(any(test, feature = "test-utils"))]
    #[expect(
        clippy::indexing_slicing,
        reason = "a and f are block offsets, so their diagonal is one of the 127"
    )]
    fn diagonal(a: usize, f: usize, len: usize) -> u32 {
        let start = u32::from(DIAGONALS[f + BLOCK - 1 - a]) + a.min(f) as u32;
        start << DIAGONAL_START | (start + len as u32) << DIAGONAL_END
    }

    /// The first cell of one run as `(column, source)` offsets within its block, its
    /// length and its source step.
    #[expect(
        clippy::indexing_slicing,
        reason = "partition_point over offsets starting at zero is at least one and at most their count"
    )]
    fn span(run: u32) -> (usize, usize, usize, usize) {
        if run & 1 == 0 {
            let start = field(run, DIAGONAL_START, 13);
            let k = DIAGONALS.partition_point(|offset| usize::from(*offset) <= start) - 1;
            let j = start - usize::from(DIAGONALS[k]);
            let (a, f) = if k < BLOCK - 1 {
                (j + BLOCK - 1 - k, j)
            } else {
                (j, j + k + 1 - BLOCK)
            };
            (a, f, Self::len_of(run), 1)
        } else {
            (field(run, 8, 8), field(run, 16, 8), Self::len_of(run), 0)
        }
    }
    /// The number of cells of one run.
    const fn len_of(run: u32) -> usize {
        if run & 1 == 0 {
            field(run, DIAGONAL_END, 13).saturating_sub(field(run, DIAGONAL_START, 13))
        } else {
            field(run, 24, 8).saturating_sub(field(run, 8, 8))
        }
    }
    /// The cells of one run as `(column, source)` offsets within its block.
    fn cells(run: u32) -> impl Iterator<Item = (usize, usize)> {
        let (a, f, len, step) = Self::span(run);
        (0..len).map(move |i| (a + i, f + step * i))
    }
    /// Calls `visit` with each active group's column and source block starts, selector and
    /// runs, in stream order.
    fn for_each_group(
        &self,
        mut visit: impl FnMut(usize, usize, usize, &[u32]),
    ) -> Result<(), PointsError> {
        let mut stream = Stream::new(&self.words);
        while let Some(block) = stream.block() {
            for _ in 0..block >> COUNT {
                let group = stream.word()?;
                let runs = stream.take(group >> COUNT)?;
                if let Some(selector) = self.selector(group)? {
                    visit(
                        BLOCK * field(block, 0, 8),
                        BLOCK * field(block, 8, 8),
                        selector,
                        runs,
                    );
                }
            }
        }
        Ok(())
    }
    /// Appends the cells of one group's `runs`.
    fn extend(
        entries: &mut Vec<RouteEntry>,
        column: usize,
        source: usize,
        selector: usize,
        runs: &[u32],
    ) {
        for &run in runs {
            entries.extend(Self::cells(run).map(|(a, f)| RouteEntry {
                column: column + a,
                source: source + f,
                selector,
            }));
        }
    }
    /// The active groups' entries in stream order.
    fn entries(&self) -> Result<Vec<RouteEntry>, PointsError> {
        let mut entries = Vec::new();
        self.for_each_group(|column, source, selector, runs| {
            Self::extend(&mut entries, column, source, selector, runs);
        })?;
        Ok(entries)
    }
    /// `sources` is the equality table over the router's source slots above the low block,
    /// `selectors` the one over its selector slots. A count that overruns the stream, or an
    /// index that overruns its table, returns `TableIndex` with that index and length.
    fn evaluate<F: JoltField>(
        &self,
        tables: &RouteTables<F>,
        sources: &[F],
        selectors: &[F],
    ) -> Result<F, PointsError> {
        let mut stream = Stream::new(&self.words);
        let mut sum = F::zero();
        while let Some(block) = stream.block() {
            let (scale, low) = entry(&tables.blocks, field(block, 0, 8))?;
            let low = tables.lows.get(low).ok_or(PointsError::TableIndex {
                index: low,
                entries: tables.lows.len(),
            })?;
            let evaluate = |run| -> Result<F, PointsError> {
                if run & 1 == 0 {
                    Ok(entry(&low.diagonals, field(run, DIAGONAL_END, 13))?
                        - entry(&low.diagonals, field(run, DIAGONAL_START, 13))?)
                } else {
                    Ok(entry(&tables.source_low, field(run, 16, 8))?
                        * (entry(&low.column_prefix, field(run, 24, 8))?
                            - entry(&low.column_prefix, field(run, 8, 8))?))
                }
            };
            let mut block_sum = F::zero();
            let mut active = false;
            let mut previous: &[u32] = &[];
            let mut previous_weight = F::zero();
            let mut selector_sum = F::zero();
            for _ in 0..block >> COUNT {
                let group = stream.word()?;
                let runs = stream.take(group >> COUNT)?;
                // An inactive group leaves the cached span intact.
                let Some(selector) = self.selector(group)? else {
                    continue;
                };
                active = true;
                if let [run] = runs {
                    let weight = evaluate(*run)?;
                    block_sum += entry(selectors, selector)? * weight;
                    continue;
                }
                // Singleton groups leave the cached multi-run span intact.
                if !same_runs(runs, previous) {
                    block_sum += previous_weight * selector_sum;
                    previous = runs;
                    previous_weight = F::zero();
                    for &run in runs {
                        previous_weight += evaluate(run)?;
                    }
                    selector_sum = F::zero();
                }
                selector_sum += entry(selectors, selector)?;
            }
            if !previous.is_empty() {
                block_sum += previous_weight * selector_sum;
            }
            // A block of inactive groups may name a source block outside the configuration.
            if active {
                sum += scale * entry(sources, field(block, 8, 8))? * block_sum;
            }
        }
        Ok(sum)
    }
}

// These spans contain aligned words. Compare them directly, stopping at the first different run.
fn same_runs(left: &[u32], right: &[u32]) -> bool {
    left.len() == right.len() && left.iter().zip(right).all(|(&a, &b)| a == b)
}

fn entry<F: Copy>(table: &[F], index: usize) -> Result<F, PointsError> {
    table.get(index).copied().ok_or(PointsError::TableIndex {
        index,
        entries: table.len(),
    })
}

/// A cursor over a run stream; reading past its end returns `TableIndex` for the last word
/// the read needed.
struct Stream<'a> {
    words: &'a [u32],
    at: usize,
}
impl<'a> Stream<'a> {
    fn new(words: &'a [u32]) -> Self {
        Self { words, at: 0 }
    }
    /// The next block word, or `None` at the end of the stream.
    fn block(&mut self) -> Option<u32> {
        let word = self.words.get(self.at).copied()?;
        self.at += 1;
        Some(word)
    }
    fn word(&mut self) -> Result<u32, PointsError> {
        let word = entry(self.words, self.at)?;
        self.at += 1;
        Ok(word)
    }
    fn take(&mut self, count: u32) -> Result<&'a [u32], PointsError> {
        let end = self.at + count as usize;
        let words = self
            .words
            .get(self.at..end)
            .ok_or(PointsError::TableIndex {
                index: end - 1,
                entries: self.words.len(),
            })?;
        self.at = end;
        Ok(words)
    }
}
fn cancel_even_runs(mut entries: Vec<RouteEntry>) -> Vec<RouteEntry> {
    entries.sort_unstable();
    let mut start = 0;
    let mut write = 0;
    while let Some(entry) = entries.get(start).copied() {
        let mut end = start + 1;
        while entries.get(end) == Some(&entry) {
            end += 1;
        }
        if (end - start) % 2 != 0 {
            if let Some(target) = entries.get_mut(write) {
                *target = entry;
                write += 1;
            }
        }
        start = end;
    }
    entries.truncate(write);
    entries
}
#[cfg(test)]
mod tests;
