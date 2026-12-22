//! The statement's occupied port families and the `reduce.ports` schedule
//! their public geometry fixes before any draw.

use super::super::builder::MemberPlan;
use super::super::direction::FamilyLowering;
use super::super::endpoint::EndpointPlan;
use super::super::family::{PortError, PortFamily, PortSegments, Selector, TileTable};
use super::super::reads::ReadPlan;
use super::draws::{family_parameter_groups, parameter_groups};
use super::late::{schedule_links, LinkShape};
use super::links::FamilyLinks;
use super::members::plan_members;
use crate::bitz::piop::BigintCounts;
use crate::grinding::{PhaseGroups, PhaseSite};
#[cfg(feature = "test-utils")]
use crate::stages::hosted::HostSchedule;
use crate::stages::link::pointer::PointerLayout;
use crate::stages::memory::read::ports::{RamPortFields, RamPortPlan};
use crate::stages::memory::read::verify::RamProtection;
use crate::stages::reduce::cycles::family::RecordPieces;
use crate::stages::router::cycles::ports::PortLinks;
use binary_jolt_arith::family::capacity::{spans, RecordEntries};
use binary_jolt_arith::family::segments::Rect;
use binary_jolt_arith::{Layout, MemoryFamily, SHEET_COLUMNS};
use binary_jolt_isa::PortCall;
use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex};

/// The widest committed word segment, in lane bits: the Keccak state's 25
/// words take 32 lanes in the fixed record layout. A family's sumcheck lane
/// cube may be narrower; a `SHA3_256_64`-only family has two lane bits but
/// reads message words 4–7.
const MAX_WORD_LANE_BITS: usize = 5;

/// One occupied family: its key index, its public geometry and the
/// allocated rank spans of each segment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PortGeometry {
    /// `256 · kind + class`, as in [`RamPortPlan`].
    pub id: usize,
    pub family: PortFamily,
    /// Segment order, then rank spans widest first.
    pub rects: Vec<Rect>,
}

impl PortGeometry {
    pub fn capacity(&self) -> Result<u64, PortError> {
        let invalid = PortError::Geometry("a segment read outside its rectangle");
        if let Selector::Tiles(table) = &self.family.selector {
            return table.capacity();
        }
        let (last, width) = segment_variables(&self.family)
            .max_by_key(|&(segment, _)| segment)
            .ok_or(invalid.clone())?;
        let segments = last.checked_add(1).ok_or(invalid.clone())?;
        if !self.rects.len().is_multiple_of(segments) {
            return Err(invalid);
        }
        let count = self.rects.len() / segments;
        let tail = self
            .rects
            .get(self.rects.len() - count..)
            .ok_or(invalid.clone())?;
        RecordPieces::height(tail, width.ok_or(invalid.clone())?, self.family.records)
            .ok_or(invalid)
    }

    /// A full pointer stores the zero digit at the start of each committed
    /// chunk. The segment can pack several chunks or split a chunk.
    pub(super) fn stored_zero_columns(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        let family = &self.family;
        let segments = &family.segments;
        std::iter::once((&family.cycle, &segments.cycle))
            .chain(family.bases.iter().zip(&segments.bases))
            .filter(|(layout, _)| !layout.is_affine())
            .flat_map(|(_, pointer)| {
                pointer.chunks.iter().filter_map(|chunk| {
                    let block = pointer
                        .blocks
                        .iter()
                        .find(|b| b.columns.contains(&chunk.start))?;
                    Some((block.segment, chunk.start - block.columns.start))
                })
            })
    }

    fn rects_fit(&self) -> Result<bool, PortError> {
        let capacity = self.capacity()?;
        let count = capacity.count_ones() as usize;
        let mut end = 0;
        let valid = segment_variables(&self.family).all(|(segment, variables)| {
            let Some(start) = segment.checked_mul(count) else {
                return false;
            };
            let Some(rects) = self.rects.get(start..).and_then(|tail| tail.get(..count)) else {
                return false;
            };
            end = end.max(start + count);
            rects.iter().zip(spans(capacity)).all(|(rect, log)| {
                variables.and_then(|width| width.checked_add(log as usize))
                    == Some(rect.log_columns as usize + rect.log_rows as usize)
                    && aligned(rect)
            })
        });
        Ok(valid && end == self.rects.len())
    }

    /// The memory-family kind whose tensor-claim group the family joins.
    pub fn kind(&self) -> Result<MemoryFamily, PortError> {
        u8::try_from(self.id >> 8)
            .ok()
            .and_then(MemoryFamily::from_kind)
            .ok_or(PortError::Geometry(
                "a port family is Keccak or an Xbigint class",
            ))
    }
}

/// What the geometry fixes about batch `reduce.ports`: its rounds, each
/// family's sent field count, its parameter and mixing squeezes, and the
/// challenge groups of every port-family phase.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PortSchedule {
    /// Each check's own round degrees in statement order, shared with its member plan.
    pub members: Vec<Arc<[usize]>>,
    /// Per family in key order, the number of sent endpoint fields.
    pub fields: Vec<usize>,
    /// The `reduce.ports` parameter field elements drawn after the tag.
    pub parameters: usize,
    /// One batching coefficient per member.
    pub mixing: usize,
    /// The port-family phases in transcript order: the link phase,
    /// `RamProtect` and `Ports`.
    pub groups: Vec<PhaseGroups>,
}

impl PortSchedule {
    #[cfg(feature = "test-utils")]
    pub(crate) fn widths(&self) -> Result<Vec<usize>, PortError> {
        let mut widths = Vec::new();
        HostSchedule::merge_widths(&mut widths, self.members.iter().map(AsRef::as_ref))
            .map_err(|_| PortError::Geometry("the port members do not merge"))?;
        Ok(widths)
    }

    #[cfg(feature = "test-utils")]
    pub(crate) fn project(
        families: &[PortGeometry],
        plan: &RamPortPlan,
        links: &PortLinks,
    ) -> Result<Self, PortError> {
        if families.is_empty() {
            return Ok(Self::default());
        }
        let fields = plan.fields(plan.fields(true).read_writers != 0);
        let mut schedule = port_schedule_with_links(families, fields, links)?.schedule;
        schedule.groups = phase_groups(families, plan, fields, links);
        Ok(schedule)
    }
}

#[cfg(feature = "test-utils")]
pub struct PortContribution {
    pub(crate) widths: Vec<usize>,
    pub(crate) members: usize,
    pub(crate) fields: usize,
    pub(crate) parameters: usize,
    pub(crate) loss: u64,
}

#[cfg(feature = "test-utils")]
impl PortContribution {
    /// Compiles one family's late members with the complete plan's protection
    /// and class-link mode. Its parameter groups have one disjoint relation.
    pub fn project(
        geometry: &PortGeometry,
        fields: RamPortFields,
        links: &PortLinks,
    ) -> Result<Self, PortError> {
        use super::late::schedule_link;
        use crate::grinding::phase;

        let family = &geometry.family;
        let link = schedule_link(geometry, links)?;
        let (plan, endpoint) =
            FamilyPlan::contribution(family, fields, !links.classes.is_empty(), link)?;
        let mut widths = Vec::new();
        HostSchedule::merge_widths(
            &mut widths,
            member_degrees(std::slice::from_ref(&plan)).map(AsRef::as_ref),
        )
        .map_err(|_| PortError::Geometry("the port members do not merge"))?;
        let groups = parameter_groups([family], fields);
        Ok(Self {
            widths,
            members: plan.members.len() + plan.link_members.len(),
            fields: endpoint.len(),
            parameters: family_parameters(family, fields),
            loss: phase::loss(&groups.groups),
        })
    }
}

/// The occupied port families of a statement, in key order, with their
/// schedule under the read batch's protection choice.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PortFamilies {
    families: Arc<Vec<PortGeometry>>,
    protected: bool,
    fields: RamPortFields,
    schedule: Arc<PortSchedule>,
    endpoints: Arc<[Arc<EndpointPlan>]>,
    plans: Arc<[Arc<FamilyPlan>]>,
}

const MAX_CACHED_PORT_PLANS: usize = 64;

#[derive(Clone, Debug, PartialEq, Eq)]
struct PortFamilyPlanKey {
    tile_class: Option<u8>,
    fields: RamPortFields,
    link_cycle: bool,
    lowering: FamilyLowering,
    link: Option<LinkShape>,
    ram: Layout,
    cycle: PointerLayout,
    bases: Vec<PointerLayout>,
    segments: PortSegments,
}

impl PortFamilyPlanKey {
    fn matches(
        &self,
        family: &PortFamily,
        fields: RamPortFields,
        link_cycle: bool,
        link: Option<&LinkShape>,
    ) -> bool {
        let tile_class = match &family.selector {
            Selector::Flags => None,
            Selector::Tiles(tiles) => Some(tiles.class()),
        };
        self.tile_class == tile_class
            && self.fields == fields
            && self.link_cycle == link_cycle
            && self.lowering == family.lowering
            && self.link.as_ref() == link
            && self.matches_geometry(family)
    }

    fn matches_geometry(&self, family: &PortFamily) -> bool {
        self.ram == family.ram
            && self.cycle == family.cycle
            && self.bases == family.bases
            && self.segments == family.segments
    }

    // Xbigint reads and endpoint fields depend on port geometry. Members
    // carry the class selector, so only a full key match can reuse them.
    fn matches_bigint_reads(&self, family: &PortFamily, link_cycle: bool) -> bool {
        let ([cached], [current]) = (self.lowering.flavours(), family.lowering.flavours()) else {
            return false;
        };
        let (PortCall::Bigint(left), PortCall::Bigint(right)) = (cached.call, current.call) else {
            return false;
        };
        self.tile_class.is_some()
            && matches!(family.selector, Selector::Tiles(_))
            && self.link_cycle == link_cycle
            && left.operation() == right.operation()
            && cached.active == current.active
            && cached.ports == current.ports
            && self.matches_geometry(family)
    }

    fn from_family(
        family: &PortFamily,
        fields: RamPortFields,
        link_cycle: bool,
        link: Option<LinkShape>,
    ) -> Self {
        let tile_class = match &family.selector {
            Selector::Flags => None,
            Selector::Tiles(tiles) => Some(tiles.class()),
        };
        Self {
            tile_class,
            fields,
            link_cycle,
            lowering: family.lowering.clone(),
            link,
            ram: family.ram.clone(),
            cycle: family.cycle.clone(),
            bases: family.bases.clone(),
            segments: family.segments.clone(),
        }
    }
}

type CachedPortEntry = (PortFamilyPlanKey, Arc<FamilyPlan>, Arc<EndpointPlan>);

/// Bounded per-family cache reusing compiled `FamilyPlan` and `EndpointPlan`
/// across chunks whose exact capacities differ but whose port-family shape agrees.
#[derive(Default)]
pub(crate) struct PortPlanCache(Mutex<Vec<CachedPortEntry>>);

impl PortPlanCache {
    fn get_or_compile(
        &self,
        family: &PortFamily,
        fields: RamPortFields,
        link_cycle: bool,
        link: Option<LinkShape>,
    ) -> Result<(Arc<FamilyPlan>, Arc<EndpointPlan>), PortError> {
        let mut shared = None;
        if let Ok(entries) = self.0.lock() {
            if let Some((_, plan, endpoint)) = entries
                .iter()
                .find(|(key, ..)| key.matches(family, fields, link_cycle, link.as_ref()))
            {
                return Ok((Arc::clone(plan), Arc::clone(endpoint)));
            }
            shared = entries
                .iter()
                .find(|(key, ..)| key.matches_bigint_reads(family, link_cycle))
                .map(|(_, plan, endpoint)| (Arc::clone(&plan.reads), Arc::clone(endpoint)));
        }
        let (plan, endpoint) = if let Some((reads, endpoint)) = shared {
            let mut plan = FamilyPlan::new(family, fields, reads, link.clone())?;
            plan.index_openings(&endpoint);
            (plan, endpoint)
        } else {
            let (plan, endpoint) =
                FamilyPlan::contribution(family, fields, link_cycle, link.clone())?;
            (plan, Arc::new(endpoint))
        };
        let plan = Arc::new(plan);
        if let Ok(mut entries) = self.0.lock() {
            if entries.len() < MAX_CACHED_PORT_PLANS
                && !entries
                    .iter()
                    .any(|(key, ..)| key.matches(family, fields, link_cycle, link.as_ref()))
            {
                entries.push((
                    PortFamilyPlanKey::from_family(family, fields, link_cycle, link),
                    Arc::clone(&plan),
                    Arc::clone(&endpoint),
                ));
            }
        }
        Ok((plan, endpoint))
    }
}

fn family_parameters(family: &PortFamily, fields: RamPortFields) -> usize {
    family_parameter_groups(family, fields)
        .into_iter()
        .map(|group| group.len())
        .sum()
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct FamilyPlan {
    pub(super) reads: Arc<ReadPlan>,
    pub(super) members: Vec<MemberPlan>,
    pub(super) link: Option<LinkShape>,
    pub(super) link_members: Vec<MemberPlan>,
    pub(super) protected: bool,
}

impl FamilyPlan {
    #[cfg_attr(
        test,
        expect(
            clippy::panic_in_result_fn,
            reason = "test admissions compare first-use indices"
        )
    )]
    fn new(
        family: &PortFamily,
        fields: RamPortFields,
        reads: Arc<ReadPlan>,
        link: Option<LinkShape>,
    ) -> Result<Self, PortError> {
        let members = plan_members(family, &reads, fields)?;
        let mut link_members = Vec::new();
        if let Some(link) = &link {
            link_members.push(family.plan_link_addr(&reads, link.terms.iter().copied())?);
            if link.weights {
                link_members.push(family.plan_link_weights(&reads)?);
            }
        }
        #[cfg(test)]
        {
            let mut first_use = ReadPlan::new(family, reads.linked)?;
            assert_eq!(*reads, first_use);
            first_use.legacy = true;
            assert_eq!(members, plan_members(family, &first_use, fields)?);
            if let Some(link) = &link {
                let mut expected =
                    vec![family.plan_link_addr(&first_use, link.terms.iter().copied())?];
                if link.weights {
                    expected.push(family.plan_link_weights(&first_use)?);
                }
                assert_eq!(link_members, expected);
            }
        }
        Ok(Self {
            reads,
            members,
            link,
            link_members,
            protected: family.lowering.writes() && fields.read_writers > 0,
        })
    }
    fn contribution(
        family: &PortFamily,
        fields: RamPortFields,
        link_cycle: bool,
        link: Option<LinkShape>,
    ) -> Result<(Self, EndpointPlan), PortError> {
        let reads = Arc::new(ReadPlan::new(family, link_cycle)?);
        let mut plan = Self::new(family, fields, reads, link)?;
        let endpoint = family.grouped(&plan.reads)?;
        plan.index_openings(&endpoint);
        for form in endpoint.words() {
            let _ = family.segments.word_pieces(form)?;
        }
        Ok((plan, endpoint))
    }

    pub(super) fn index_openings(&mut self, endpoint: &EndpointPlan) {
        let layout = &self.reads.columns;
        let mut indices = vec![None; layout.count];
        let mut index = 0;
        endpoint.each_key(|key| {
            if let Some(slot) = layout.read_slot(key).and_then(|slot| indices.get_mut(slot)) {
                *slot = NonZeroUsize::new(index + 1);
            }
            index += 1;
        });
        for member in self.members.iter_mut().chain(&mut self.link_members) {
            for index in &mut member.openings {
                *index = index.and_then(|slot| indices.get(slot.get() - 1).copied().flatten());
            }
        }
    }
}

pub(super) struct PortAdmission {
    pub(super) schedule: PortSchedule,
    pub(super) endpoints: Vec<Arc<EndpointPlan>>,
    pub(super) plans: Vec<Arc<FamilyPlan>>,
}

impl PortFamilies {
    /// Checks `families` against the port plan and its record exponents
    /// `m_P`, one per occupied family: the same keys in key order, the
    /// plan's lowering and record coordinates, the statement's cycle and RAM
    /// exponents, the checks of [`PortFamily::new`] (each pointer's chunks
    /// and blocks inside its layout's padded auxiliary columns, each
    /// indicator in one block), word segments of at most
    /// [`MAX_WORD_LANE_BITS`] lanes that hold every word form the endpoint
    /// reads, and an aligned in-sheet rectangle for each allocated rank
    /// span of each segment. Its exponent is [`segment_variables`] plus the
    /// span exponent. Its far edges must fit their integer types. The endpoint sizes each segment read by these widths and
    /// `reduce.cycles` bounds each rectangle by the committed height, so
    /// [`verify_linked_batch`](super::verify_linked_batch) takes only geometry admitted here.
    pub fn new(
        families: Vec<PortGeometry>,
        plan: (&RamPortPlan, &[usize]),
        protected: bool,
        exponents: (usize, usize),
    ) -> Result<Self, PortError> {
        Self::with_links(families, plan, protected, exponents, &PortLinks::default())
    }

    pub(crate) fn with_links(
        families: Vec<PortGeometry>,
        (plan, records): (&RamPortPlan, &[usize]),
        protected: bool,
        (log_T, log_K_ram): (usize, usize),
        links: &PortLinks,
    ) -> Result<Self, PortError> {
        Self::with_links_cached(
            families,
            (plan, records),
            protected,
            (log_T, log_K_ram),
            links,
            None,
        )
    }

    pub(crate) fn with_links_cached(
        families: Vec<PortGeometry>,
        (plan, records): (&RamPortPlan, &[usize]),
        protected: bool,
        (log_T, log_K_ram): (usize, usize),
        links: &PortLinks,
        cache: Option<&PortPlanCache>,
    ) -> Result<Self, PortError> {
        if families.len() != plan.families().len() || records.len() != families.len() {
            return Err(PortError::Geometry("one geometry per occupied family"));
        }
        for ((geometry, planned), &records) in families.iter().zip(plan.families()).zip(records) {
            let family = &geometry.family;
            let words_bounded = (family.segments.words.iter())
                .all(|(_, word)| word.lane_bits <= MAX_WORD_LANE_BITS);
            if geometry.id != planned.id
                || family.lowering != planned.lowering
                || family.records != records
                || family.cycle.bits() != log_T
                || family.ram.log_K_ram() != log_K_ram
                || family.check().is_err()
                || !words_bounded
                || !geometry.rects_fit()?
                || (geometry.kind().is_err() && !geometry.is_straddle())
            {
                return Err(PortError::Geometry("a port family disagrees with the plan"));
            }
        }
        let fields = plan.fields(protected);
        let PortAdmission {
            mut schedule,
            endpoints,
            plans,
        } = port_schedule_with_links_cached(&families, fields, links, cache)?;
        schedule.groups = phase_groups(&families, plan, fields, links);
        Ok(Self {
            families: Arc::new(families),
            protected,
            fields,
            schedule: Arc::new(schedule),
            endpoints: endpoints.into(),
            plans: plans.into(),
        })
    }

    /// Prepares externally supplied links for a standalone batch over this
    /// geometry. Statement verification uses the links fixed by admission.
    pub fn prepare_standalone_links(
        &self,
        links: &FamilyLinks<'_>,
        link_cycle: bool,
    ) -> Result<Self, PortError> {
        if links.len() != self.families.len() || self.plans.iter().any(|plan| plan.link.is_some()) {
            return Err(PortError::Geometry(
                "the admitted port links disagree with their families",
            ));
        }
        let shapes = links.iter().map(|link| {
            link.map(|link| LinkShape {
                terms: link
                    .link
                    .terms
                    .iter()
                    .map(|term| (term.port, term.selector))
                    .collect(),
                weights: link.weight.is_some(),
            })
        });
        let PortAdmission {
            mut schedule,
            endpoints,
            plans,
        } = port_schedule(&self.families, self.fields, link_cycle, shapes, None)?;
        schedule.groups.clone_from(&self.schedule.groups);
        Ok(Self {
            families: Arc::clone(&self.families),
            protected: self.protected,
            fields: self.fields,
            schedule: Arc::new(schedule),
            endpoints: endpoints.into(),
            plans: plans.into(),
        })
    }

    pub(crate) fn bind_bigint_counts(&mut self, counts: &BigintCounts) -> Result<(), PortError> {
        if !self
            .families
            .iter()
            .any(|geometry| geometry.kind() == Ok(MemoryFamily::Bigint))
        {
            return Ok(());
        }
        for geometry in Arc::make_mut(&mut self.families) {
            if geometry.kind() != Ok(MemoryFamily::Bigint) {
                continue;
            }
            let Selector::Tiles(table) = &mut geometry.family.selector else {
                return Err(PortError::Geometry("a bigint port without class tiles"));
            };
            let live = counts
                .get(usize::from(table.class()))
                .and_then(|&live| u32::try_from(live).ok())
                .ok_or(PortError::Geometry("a bigint port without a live count"))?;
            *table = table.rebind(live)?;
        }
        Ok(())
    }

    pub(crate) fn bind_straddle_tiles(
        &mut self,
        records: &RecordEntries,
    ) -> Result<bool, PortError> {
        if !self.families.iter().any(PortGeometry::is_straddle) {
            return Ok(false);
        }
        for geometry in Arc::make_mut(&mut self.families) {
            let Some(family) = geometry.family.lowering.straddle_family() else {
                continue;
            };
            let Selector::Tiles(table) = &mut geometry.family.selector else {
                return Err(PortError::Geometry("a straddle port without class tiles"));
            };
            let updated = TileTable::straddle(records, family)?;
            if updated.records() != geometry.family.records
                || updated.capacity()? != table.capacity()?
                || updated.class() != table.class()
            {
                return Ok(false);
            }
            *table = updated;
        }
        Ok(true)
    }

    pub(super) fn fields(&self) -> RamPortFields {
        self.fields
    }

    pub fn families(&self) -> &[PortGeometry] {
        &self.families
    }

    pub fn is_empty(&self) -> bool {
        self.families.is_empty()
    }

    /// Whether the read batch sends `WA_P(a_ram, b, r_4)`.
    pub fn protected(&self) -> bool {
        self.protected
    }

    pub(super) fn endpoint_plans(&self) -> &[Arc<EndpointPlan>] {
        &self.endpoints
    }

    pub(super) fn plans(&self) -> &[Arc<FamilyPlan>] {
        &self.plans
    }

    pub fn schedule(&self) -> &PortSchedule {
        &self.schedule
    }
}

/// Each segment's local variables before its `m_P` record coordinates,
/// numbered as in `family.segments`: `6 + ν_s` for a word segment, the padded
/// flavour count for the flag group and the padded column count for a pointer
/// block, the widths the endpoint's segment reads take. `None` when a width
/// does not fit a `usize`.
pub fn segment_variables(family: &PortFamily) -> impl Iterator<Item = (usize, Option<usize>)> + '_ {
    let padded = |count: usize| {
        count
            .checked_next_power_of_two()
            .map(|count| count.trailing_zeros() as usize)
    };
    let segments = &family.segments;
    let words =
        (segments.words.iter()).map(|(_, word)| (word.segment, word.lane_bits.checked_add(6)));
    let flags = segments
        .flags
        .map(|flags| (flags, padded(family.lowering.flavours().len())))
        .into_iter();
    let blocks = (std::iter::once(&segments.cycle).chain(&segments.bases))
        .flat_map(|pointer| &pointer.blocks)
        .map(move |block| (block.segment, padded(block.columns.len())));
    words.chain(flags).chain(blocks)
}

/// The aligned-subcube check of `reduce.cycles`' tensor reads without the
/// committed height, which admission does not know: `rect` starts at a
/// multiple of its width and height, lies inside one sheet, and its last row
/// plus one fits a `u64`.
pub(super) fn aligned(rect: &Rect) -> bool {
    let width = 1_usize.checked_shl(rect.log_columns);
    let height = 1_u64.checked_shl(rect.log_rows);
    width.zip(height).is_some_and(|(width, height)| {
        rect.column & (width - 1) == 0
            && rect
                .column
                .checked_add(width)
                .is_some_and(|end| end <= SHEET_COLUMNS)
            && rect.row & (height - 1) == 0
            && rect.row.checked_add(height).is_some()
    })
}

/// The challenge groups of every port-family phase, built by the functions
/// next to each draw, in transcript order: the port links of `router.cycles`,
/// `RamProtect`, and the `reduce.ports`
/// parameters. Empty without an occupied family. The straddle draws follow
/// the configuration, not the port families, so
/// [`Hosting`](crate::hosting::Hosting) adds them.
fn phase_groups(
    families: &[PortGeometry],
    plan: &RamPortPlan,
    fields: RamPortFields,
    links: &PortLinks,
) -> Vec<PhaseGroups> {
    let Some(first) = families.first() else {
        return Vec::new();
    };
    let mut link = PhaseGroups::new(PhaseSite::Link);
    links.push_groups(&mut link);
    let mut phases = vec![link];
    phases.push(RamProtection::groups(plan, first.family.ram.log_K_ram()));
    phases.push(parameter_groups(
        families.iter().map(|geometry| &geometry.family),
        fields,
    ));
    phases.retain(|phase| !phase.groups.is_empty());
    phases
}

/// The member and endpoint plan fixes the schedule before any draw.
#[cfg(any(test, feature = "test-utils"))]
pub(super) fn port_schedule_with_links(
    families: &[PortGeometry],
    fields: RamPortFields,
    links: &PortLinks,
) -> Result<PortAdmission, PortError> {
    port_schedule_with_links_cached(families, fields, links, None)
}

pub(super) fn port_schedule_with_links_cached(
    families: &[PortGeometry],
    fields: RamPortFields,
    links: &PortLinks,
    cache: Option<&PortPlanCache>,
) -> Result<PortAdmission, PortError> {
    let late = schedule_links(families, links)?;
    port_schedule(families, fields, !links.classes.is_empty(), late, cache)
}

fn port_schedule(
    families: &[PortGeometry],
    fields: RamPortFields,
    link_cycle: bool,
    links: impl IntoIterator<Item = Option<LinkShape>>,
    cache: Option<&PortPlanCache>,
) -> Result<PortAdmission, PortError> {
    let mut plans = Vec::with_capacity(families.len());
    let mut schedule = PortSchedule::default();
    let mut endpoints = Vec::with_capacity(families.len());
    for (PortGeometry { family, .. }, link) in families.iter().zip(links) {
        let (plan, endpoint) = if let Some(cache) = cache {
            cache.get_or_compile(family, fields, link_cycle, link)?
        } else {
            let (plan, endpoint) = FamilyPlan::contribution(family, fields, link_cycle, link)?;
            (Arc::new(plan), Arc::new(endpoint))
        };
        schedule.mixing += plan.members.len() + plan.link_members.len();
        schedule.fields.push(endpoint.len());
        schedule.parameters += family_parameters(family, fields);
        for member in plan.members.iter().chain(&plan.link_members) {
            schedule.members.push(member.degrees_for(family.records));
        }
        plans.push(plan);
        endpoints.push(endpoint);
    }
    Ok(PortAdmission {
        schedule,
        endpoints,
        plans,
    })
}

#[cfg(feature = "test-utils")]
fn member_degrees<'a>(
    plans: impl IntoIterator<Item = &'a FamilyPlan>,
) -> impl Iterator<Item = &'a Arc<[usize]>> {
    plans.into_iter().flat_map(|plan| {
        plan.members
            .iter()
            .chain(&plan.link_members)
            .map(|member| &member.degrees)
    })
}
