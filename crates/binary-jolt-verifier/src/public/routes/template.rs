//! Lane route templates: the lane routes of every configuration, generated offline with
//! the lowest-address and RAM-address sources left symbolic, and their substitution for
//! one layout.
//!
//! The other sources of the lane routes are the named words, the constant and the
//! committed columns below `Layout::FIXED_COLUMNS`, the same in every layout of a
//! configuration. Each router's routes are one run stream (`RouteRuns`) whose group
//! selectors are *pseudo-selectors*: one per distinct pair of a selector's meaning and
//! its entries across configurations and StraddleLoad occupancies. A pseudo-selector record maps it to the
//! configuration's selector: a `Variant` record names its variant, whose selector is the
//! variant's position in `Configuration::variants`; any other router's record names the
//! selector itself. A `Variant` record may also name a *pattern*, its cancelled
//! `(column, reference)` wires to a lowest-address or RAM-address bit.
//!
//! The asset is a sequence of little-endian sections, each a length word and that many
//! words: the five routers' streams, their pseudo-selector records, the pattern offsets
//! and pairs, the RAM-order offsets and bits, and each configuration mask's RAM order. A
//! RAM order lists the RAM address bits of the configuration's wires in the builder's
//! order of first use, so the substitution rejects a layout with the builder's first
//! `MissingColumn`.
//!
//! The build decodes and parses the asset into [`LANE`] at compile time, and fails if a
//! section overruns, a pattern sits on a router other than `Variant`, or a RAM order
//! repeats a bit or omits one its configuration's wires read. The test
//! `template::generate::lane_route_templates_are_fresh` regenerates the asset, compares
//! it with [`WORDS`] and checks that no layout reaches the builder's entry caps, so the
//! substitution needs none; the ignored test `write_lane_route_templates` rewrites it.

use super::builder::{indicator_columns, ram_address_digit};
use super::{entry, source_list, RouteEntry, RouteRuns, RouteTables, SourceList, BLOCK, ROUTERS};
use crate::ids::Router;
use crate::points::PointsError;
use binary_jolt_arith::{Chunk, Layout, Variant};
use jolt_field::JoltField;
use std::borrow::Cow;
#[cfg(any(test, feature = "test-utils"))]
use {
    super::{Builder, RouteTensors},
    binary_jolt_arith::{Configuration, LayoutError, MAX_LOG_K_RAM},
};

const BYTES: &[u8] = include_bytes!("lane_routes.bin");
const _: () = assert!(
    BYTES.len().is_multiple_of(4),
    "lane_routes.bin is not whole words"
);
/// The asset's words in host order.
pub(super) static WORDS: [u32; BYTES.len() / 4] = decode(BYTES);
/// The parsed and validated asset.
static LANE: Template<'static> = match Template::parse(&WORDS) {
    Ok(template) => template,
    Err(_) => panic!("lane_routes.bin is malformed or inconsistent; regenerate it"),
};

/// Sections: five streams, five record lists, then [`Template`]'s five other parts.
pub(super) const SECTIONS: usize = 2 * ROUTERS.len() + 5;
const _: () = assert!(matches!(ROUTERS[0], Router::Variant));
/// The selector of a pseudo-selector the configuration does not use.
pub(super) const INACTIVE: u16 = u16::MAX;
/// The pattern field of a record without a pattern.
pub(super) const NO_PATTERN: u32 = 0xffff;
/// Reference code of lowest-address bit 0; codes below it are RAM address bits.
const LOWEST_ADDRESS: u32 = 64;
const MASKS: usize = 64;

/// The little-endian words of `bytes`, which holds `4 * N`.
#[expect(
    clippy::indexing_slicing,
    reason = "evaluated at compile time, where an index past `N` fails the build"
)]
pub(super) const fn decode<const N: usize>(bytes: &[u8]) -> [u32; N] {
    let mut words = [0; N];
    let (mut chunks, _) = bytes.as_chunks::<4>();
    let mut index = 0;
    while let Some((chunk, rest)) = chunks.split_first() {
        words[index] = u32::from_le_bytes(*chunk);
        chunks = rest;
        index += 1;
    }
    words
}

/// `?` for the `const fn`s below.
macro_rules! check {
    ($result:expr) => {
        match $result {
            Ok(value) => value,
            Err(error) => return Err(error),
        }
    };
}

const fn malformed(index: usize, entries: usize) -> PointsError {
    PointsError::TableIndex { index, entries }
}

/// Word `index` of `table`.
const fn word(table: &[u32], index: usize) -> Result<u32, PointsError> {
    match table.split_at_checked(index) {
        Some((_, [word, ..])) => Ok(*word),
        _ => Err(malformed(index, table.len())),
    }
}

/// Words `offsets[index]..offsets[index + 1]` of `values`.
const fn list<'a>(
    offsets: &[u32],
    values: &'a [u32],
    index: usize,
) -> Result<&'a [u32], PointsError> {
    let start = check!(word(offsets, index)) as usize;
    let end = check!(word(offsets, index.saturating_add(1))) as usize;
    match values.split_at_checked(end) {
        Some((head, _)) => match head.split_at_checked(start) {
            Some((_, list)) => Ok(list),
            None => Err(malformed(start, end)),
        },
        None => Err(malformed(end, values.len())),
    }
}

/// A layout-dependent `Variant` source.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Reference {
    /// RAM address bit `3..64`, routed to the indicators of its `Layout::ram_ra` digit bit.
    RamAddress(u8),
    /// Lowest-address bit, routed to the constant when it is set.
    LowestAddress(u8),
}
impl Reference {
    const fn decode(code: u32) -> Result<Self, PointsError> {
        match code {
            3..LOWEST_ADDRESS => Ok(Self::RamAddress(code as u8)),
            LOWEST_ADDRESS..128 => Ok(Self::LowestAddress((code - LOWEST_ADDRESS) as u8)),
            _ => Err(malformed(code as usize, 128)),
        }
    }
    #[cfg(any(test, feature = "fixture-generation"))]
    pub(super) fn code(self) -> u32 {
        match self {
            Self::RamAddress(bit) => u32::from(bit),
            Self::LowestAddress(bit) => LOWEST_ADDRESS + u32::from(bit),
        }
    }
}

/// The parsed asset.
#[derive(Clone, Copy, Debug)]
pub(super) struct Template<'a> {
    streams: [&'a [u32]; ROUTERS.len()],
    /// `[meaning | pattern << 16, masks in four LE words]` per pseudo-selector.
    records: [&'a [[u32; 5]]; ROUTERS.len()],
    pattern_offsets: &'a [u32],
    pairs: &'a [u32],
    order_offsets: &'a [u32],
    orders: &'a [u32],
    mask_orders: &'a [u32],
}

const fn active(record: &[u32; 5], key: usize) -> bool {
    let [_, a, b, c, d] = *record;
    let word = match key / 32 {
        0 => a,
        1 => b,
        2 => c,
        _ => d,
    };
    word >> (key % 32) & 1 != 0
}

impl<'a> Template<'a> {
    /// Splits `words` into its sections and validates every RAM order: see the module docs.
    pub(super) const fn parse(words: &'a [u32]) -> Result<Self, PointsError> {
        let total = words.len();
        let mut rest = words;
        let mut sections: [&[u32]; SECTIONS] = [&[]; SECTIONS];
        let mut slots: &mut [&[u32]] = &mut sections;
        while let Some((slot, more)) = slots.split_first_mut() {
            let Some((&len, tail)) = rest.split_first() else {
                return Err(malformed(total, total));
            };
            let at = total - tail.len();
            let Some((body, tail)) = tail.split_at_checked(len as usize) else {
                return Err(malformed(at.saturating_add(len as usize), total));
            };
            *slot = body;
            rest = tail;
            slots = more;
        }
        if !rest.is_empty() {
            return Err(malformed(total - rest.len(), total));
        }
        let [v, s, m, c, b, records @ .., pattern_offsets, pairs, order_offsets, orders, mask_orders] =
            sections;
        let mut cast: [&[[u32; 5]]; ROUTERS.len()] = [&[]; ROUTERS.len()];
        let mut slots: &mut [&[[u32; 5]]] = &mut cast;
        let mut lists: &[&[u32]] = &records;
        while let (Some((slot, more)), Some((words, rest))) =
            (slots.split_first_mut(), lists.split_first())
        {
            let (chunks, remainder) = words.as_chunks::<5>();
            if !remainder.is_empty() {
                return Err(malformed(words.len(), total));
            }
            *slot = chunks;
            slots = more;
            lists = rest;
        }
        if mask_orders.len() != 2 * MASKS {
            return Err(malformed(mask_orders.len(), 2 * MASKS));
        }
        let template = Self {
            streams: [v, s, m, c, b],
            records: cast,
            pattern_offsets,
            pairs,
            order_offsets,
            orders,
            mask_orders,
        };
        check!(template.check_orders());
        Ok(template)
    }

    /// Each mask's RAM order lists distinct bits in `3..64`, among them every RAM bit that
    /// the configuration's active patterns read; only `Variant` records carry a pattern.
    const fn check_orders(&self) -> Result<(), PointsError> {
        let [variant, others @ ..] = self.records;
        let mut others: &[&[[u32; 5]]] = &others;
        while let Some((records, rest)) = others.split_first() {
            let mut records: &[[u32; 5]] = records;
            while let Some((record, rest)) = records.split_first() {
                if record[0] >> 16 != NO_PATTERN {
                    return Err(malformed((record[0] >> 16) as usize, 0));
                }
                records = rest;
            }
            others = rest;
        }
        let mut mask = 0;
        while mask < 2 * MASKS {
            let order = check!(word(self.mask_orders, mask)) as usize;
            let mut order = check!(list(self.order_offsets, self.orders, order));
            let mut listed = 0_u64;
            while let Some((&bit, rest)) = order.split_first() {
                if bit < 3 || bit >= LOWEST_ADDRESS {
                    return Err(malformed(bit as usize, LOWEST_ADDRESS as usize));
                }
                if (listed >> bit) & 1 != 0 {
                    return Err(PointsError::RamOrderDuplicate {
                        mask,
                        bit: bit as usize,
                    });
                }
                listed |= 1 << bit;
                order = rest;
            }
            let read = check!(self.ram_reads(variant, mask));
            if read & !listed != 0 {
                return Err(PointsError::RamOrderMissing {
                    mask,
                    bit: (read & !listed).trailing_zeros() as usize,
                });
            }
            mask += 1;
        }
        Ok(())
    }

    /// The RAM address bits read by the patterns of `mask`'s active `Variant` records.
    const fn ram_reads(&self, mut records: &[[u32; 5]], mask: usize) -> Result<u64, PointsError> {
        let mut read = 0_u64;
        while let Some((record, rest)) = records.split_first() {
            let pattern = record[0] >> 16;
            if pattern != NO_PATTERN && active(record, mask) {
                let mut pairs = check!(list(self.pattern_offsets, self.pairs, pattern as usize));
                while let Some((&pair, rest)) = pairs.split_first() {
                    if let Reference::RamAddress(bit) = check!(Reference::decode(pair >> 16)) {
                        read |= 1 << bit;
                    }
                    pairs = rest;
                }
            }
            records = rest;
        }
        Ok(read)
    }
}

/// How one layout routes a RAM address bit `3..64`.
#[derive(Clone, Copy, Debug)]
enum RamBit {
    /// The configuration's RAM order omits it, so a wire to it is a template defect.
    Unlisted,
    /// Above the layout's RAM exponent: the route builder wires nothing.
    AboveExponent,
    /// Digit bit of a `Layout::ram_ra` chunk, its indicator columns checked against the
    /// `Variant` sources.
    Digit(Chunk, u8),
}

impl Template<'static> {
    /// The embedded asset.
    pub(super) fn lane() -> &'static Self {
        &LANE
    }

    /// The configuration's routers and the lowest-address and RAM sources of `layout`.
    /// Rejects `layout` exactly where the route builder does: at the first RAM address bit,
    /// in its order of first use, with an indicator column outside the `Variant` sources.
    pub(super) fn substitute(
        &'static self,
        layout: &Layout,
        straddle_load: bool,
    ) -> Result<([RouteRuns; ROUTERS.len()], LaneParameters<'static>), PointsError> {
        let configuration = layout.configuration();
        let mask = usize::from(configuration.mask()) + MASKS * usize::from(straddle_load);
        let mut positions = [INACTIVE; Variant::COUNT];
        for (h, variant) in configuration.variants().enumerate() {
            if let Some(position) = positions.get_mut(variant.index()) {
                *position = h as u16;
            }
        }
        let mut uses = Vec::new();
        let mut routers = std::array::from_fn(|_| RouteRuns::default());
        for ((router, runs), (stream, records)) in ROUTERS
            .iter()
            .zip(&mut routers)
            .zip(self.streams.into_iter().zip(self.records))
        {
            let mut selectors = Vec::with_capacity(records.len());
            for record in records {
                let tag = record[0] & 0xffff;
                let active = active(record, mask);
                let h = if !active {
                    INACTIVE
                } else if *router == Router::Variant {
                    entry(&positions, tag as usize)?
                } else {
                    tag as u16
                };
                if h == INACTIVE && active {
                    return Err(malformed(tag as usize, positions.len()));
                }
                if h != INACTIVE && record[0] >> 16 != NO_PATTERN {
                    uses.push(((record[0] >> 16) as usize, usize::from(h)));
                }
                selectors.push(h);
            }
            *runs = RouteRuns {
                words: Cow::Borrowed(stream),
                selectors: Some(selectors),
            };
        }
        let order = word(self.mask_orders, mask)? as usize;
        let sources = source_list(Router::Variant, layout, straddle_load);
        let mut ram = [RamBit::Unlisted; 64];
        for &bit in list(self.order_offsets, self.orders, order)? {
            let slot = ram
                .get_mut(bit as usize)
                .filter(|_| bit >= 3)
                .ok_or(malformed(bit as usize, 64))?;
            *slot = match ram_address_digit(layout, bit as u8) {
                Some((chunk, digit)) => {
                    for column in indicator_columns(chunk, digit)? {
                        let _ = sources.committed_source(column)?;
                    }
                    RamBit::Digit(chunk, digit)
                }
                None => RamBit::AboveExponent,
            };
        }
        Ok((
            routers,
            LaneParameters {
                template: self,
                mask,
                uses,
                ram,
                lowest_address: layout.lowest_address(),
                one: sources.one_source()?,
                sources,
            },
        ))
    }
}

/// The `Variant` wires to the lowest address and RAM address bits of one layout.
#[derive(Clone, Debug)]
pub(super) struct LaneParameters<'a> {
    template: &'a Template<'a>,
    /// The configuration mask.
    mask: usize,
    /// `(pattern, selector)` of each active pseudo-selector with a pattern.
    uses: Vec<(usize, usize)>,
    ram: [RamBit; 64],
    lowest_address: u64,
    one: usize,
    sources: SourceList,
}

impl LaneParameters<'_> {
    /// `pattern`'s `(column, reference)` wires.
    fn pattern(
        &self,
        pattern: usize,
    ) -> Result<impl Iterator<Item = Result<(usize, Reference), PointsError>> + '_, PointsError>
    {
        let template = self.template;
        let pairs = list(template.pattern_offsets, template.pairs, pattern)?;
        Ok(pairs
            .iter()
            .map(|&pair| Ok(((pair & 0xffff) as usize, Reference::decode(pair >> 16)?))))
    }

    /// How this layout routes RAM address bit `bit`; an unlisted bit is a template defect.
    fn ram_bit(&self, bit: u8) -> Result<RamBit, PointsError> {
        match entry(&self.ram, usize::from(bit))? {
            RamBit::Unlisted => Err(PointsError::RamOrderMissing {
                mask: self.mask,
                bit: usize::from(bit),
            }),
            routed @ (RamBit::AboveExponent | RamBit::Digit(..)) => Ok(routed),
        }
    }

    /// The sources a reference routes to in this layout.
    fn sources(&self, reference: Reference) -> Result<Vec<usize>, PointsError> {
        match reference {
            Reference::LowestAddress(bit) if (self.lowest_address >> bit) & 1 != 0 => {
                Ok(vec![self.one])
            }
            Reference::LowestAddress(_) => Ok(Vec::new()),
            Reference::RamAddress(bit) => match self.ram_bit(bit)? {
                RamBit::Digit(chunk, digit) => indicator_columns(chunk, digit)?
                    .map(|column| self.sources.committed_source(column))
                    .collect(),
                RamBit::AboveExponent | RamBit::Unlisted => Ok(Vec::new()),
            },
        }
    }

    /// The symbolic `Variant` entries, before cancellation against the stream's.
    pub(super) fn entries(&self) -> Result<Vec<RouteEntry>, PointsError> {
        let mut entries = Vec::new();
        for &(pattern, selector) in &self.uses {
            for pair in self.pattern(pattern)? {
                let (column, reference) = pair?;
                entries.extend(
                    self.sources(reference)?
                        .into_iter()
                        .map(|source| RouteEntry {
                            column,
                            source,
                            selector,
                        }),
                );
            }
        }
        Ok(entries)
    }

    /// The symbolic `Variant` entries' weight: each pattern's wires weighed once against
    /// its selectors' sum. `sources` and `selectors` are as in `RouteRuns::evaluate`.
    pub(super) fn weight<F: JoltField>(
        &self,
        tables: &RouteTables<F>,
        sources: &[F],
        selectors: &[F],
    ) -> Result<F, PointsError> {
        let mut sums = vec![F::zero(); self.template.pattern_offsets.len().saturating_sub(1)];
        for &(pattern, selector) in &self.uses {
            let sum = sums
                .get_mut(pattern)
                .ok_or(malformed(pattern, self.template.pattern_offsets.len()))?;
            *sum += entry(selectors, selector)?;
        }
        let one = entry(sources, self.one / BLOCK)? * entry(&tables.source_low, self.one % BLOCK)?;
        let mut ram = [F::zero(); 64];
        for (value, digit) in ram.iter_mut().zip(&self.ram) {
            let RamBit::Digit(chunk, digit) = *digit else {
                continue;
            };
            // One product per source block that the digit's indicators reach.
            let mut block: Option<(usize, F)> = None;
            for column in indicator_columns(chunk, digit)? {
                let source = self.sources.committed_source(column)?;
                let low = entry(&tables.source_low, source % BLOCK)?;
                match &mut block {
                    Some((open, partial)) if *open == source / BLOCK => *partial += low,
                    _ => {
                        if let Some((open, partial)) = block {
                            *value += entry(sources, open)? * partial;
                        }
                        block = Some((source / BLOCK, low));
                    }
                }
            }
            if let Some((open, partial)) = block {
                *value += entry(sources, open)? * partial;
            }
        }
        let mut sum = F::zero();
        for (pattern, selector) in sums.iter().enumerate() {
            if selector.is_zero() {
                continue;
            }
            let mut wires = F::zero();
            for pair in self.pattern(pattern)? {
                let value = match pair? {
                    (column, Reference::RamAddress(bit)) => {
                        let _ = self.ram_bit(bit)?;
                        tables.column_weight(column)? * entry(&ram, usize::from(bit))?
                    }
                    (column, Reference::LowestAddress(bit))
                        if (self.lowest_address >> bit) & 1 != 0 =>
                    {
                        tables.column_weight(column)? * one
                    }
                    (_, Reference::LowestAddress(_)) => F::zero(),
                };
                wires += value;
            }
            sum += *selector * wires;
        }
        Ok(sum)
    }
}

/// How the substituted template compares with the route builder on one layout.
#[cfg(any(test, feature = "test-utils"))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LaneTemplateCheck {
    /// Both give the same entries, `entries` of them over the five routers.
    Equal { entries: usize },
    /// Both reject the layout with this error.
    Rejected(PointsError),
}

/// Compares [`RouteTensors::lane`] with the route builder's lane routes on `layout`, and
/// describes the first disagreement.
#[cfg(any(test, feature = "test-utils"))]
pub fn check_lane_template(
    layout: &Layout,
    straddle_load: bool,
) -> Result<LaneTemplateCheck, String> {
    match (
        Builder::new(layout, straddle_load).routes(),
        RouteTensors::lane(layout, straddle_load),
    ) {
        (Ok(built), Ok(substituted)) => {
            let mut entries = 0;
            for (router, built) in ROUTERS.into_iter().zip(&built) {
                let routed = substituted
                    .entries(router)
                    .map_err(|error| format!("{router:?}: the substitution fails with {error}"))?;
                if routed != *built {
                    return Err(format!(
                        "{router:?}: the substitution gives {} entries, the builder {}",
                        routed.len(),
                        built.len()
                    ));
                }
                entries += built.len();
            }
            Ok(LaneTemplateCheck::Equal { entries })
        }
        (Err(built), Err(substituted)) if built == substituted => {
            Ok(LaneTemplateCheck::Rejected(built))
        }
        (built, substituted) => Err(format!(
            "the builder returns {:?}, the substitution {:?}",
            built.err(),
            substituted.err()
        )),
    }
}

/// Layouts at the substitution's boundaries: every RAM exponent, the widest and narrowest
/// RAM chunks, high lowest-address bits, and RAM indicators past the first sheet.
#[cfg(any(test, feature = "test-utils"))]
pub fn lane_template_layouts(configuration: Configuration) -> Result<Vec<Layout>, LayoutError> {
    let mut layouts = Vec::new();
    for log_K_ram in configuration.min_log_ram()..=MAX_LOG_K_RAM {
        let lowest_address = (u64::MAX - (8 << log_K_ram) + 1) & !7;
        let layout = Layout::new_with_configuration(8, log_K_ram, lowest_address, configuration)?;
        // A chunk count the layout cannot split its RAM address into is skipped.
        for chunks in [log_K_ram.div_ceil(6), log_K_ram.min(8)] {
            layouts.extend(layout.with_read_address_counts(8, chunks));
        }
        layouts.push(layout);
    }
    layouts.push(Layout::new_with_configuration(
        8,
        12,
        0x5555_5550,
        configuration,
    )?);
    Ok(layouts)
}

#[cfg(any(test, feature = "fixture-generation"))]
pub(super) mod generate;
