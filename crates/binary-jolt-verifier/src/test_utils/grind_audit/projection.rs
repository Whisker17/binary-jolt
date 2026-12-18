use std::collections::{BTreeMap, BTreeSet};

use super::{BinaryPhase, Phase, PhaseLoss, LANE_RATE_BYTES, WORD_BYTES};
use crate::admission::descriptor::{DomainError, RegistrationDescriptor};
use crate::bitz::bigint::{pointer::BigintPointer, BigintClassPlacement};
use crate::bitz::bridge::bigint::{
    append_class_record, append_record_geometry, class_draws, class_pushed_count,
};
use crate::error::ProofDecodeError;
use crate::grinding::{
    phase, ChallengeGroup, GrindBits, PhaseGroups, PhaseSite, PhaseTable, PlanEntry, RoundBatch,
};

mod memory;
use memory::placement::{Costs, PlacementFronts};
pub(super) use memory::{
    check_memory_projection,
    ingress::{AddressOccupancy, MemoryIngress},
    project_ports,
};
pub use memory::{
    read_ceiling, BytecodeHull, FixedMemory, MemoryClass, MemoryEnvelope, MemoryFrontier,
    MemoryProjection, RetainedMemory,
};

/// A closed physical run. Joined logical sites carry a single price and checked nonce.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PricedEvent {
    pub site: EventSite,
    pub tail: Option<PhaseSite>,
    pub price: Option<EventPrice>,
    pub coordinates: usize,
    pub executions: usize,
    pub inventory: EventInventory,
}

/// An exact loss in units of 2^-128 and the nonce checked for that loss.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EventPrice {
    pub loss: u64,
    pub checked_bits: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EventSite {
    Phase(Option<PhaseSite>),
    Rounds {
        batch: RoundBatch,
        first: usize,
        degree: usize,
    },
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct EventInventory {
    pub absorbed_blocks: usize,
    pub squeezed_blocks: usize,
    pub max_phase_blocks: usize,
    pub other_queries: usize,
}

impl EventInventory {
    fn of_phase(phase: BinaryPhase, executions: usize) -> Self {
        Self {
            absorbed_blocks: phase.absorbed_blocks * executions,
            squeezed_blocks: phase.squeezed_blocks * executions,
            max_phase_blocks: if executions == 0 {
                0
            } else {
                phase.squeezed_blocks
            },
            other_queries: 0,
        }
    }

    fn then(self, next: Self) -> Self {
        Self {
            absorbed_blocks: self.absorbed_blocks + next.absorbed_blocks,
            squeezed_blocks: self.squeezed_blocks + next.squeezed_blocks,
            max_phase_blocks: self.max_phase_blocks.max(next.max_phase_blocks),
            other_queries: self.other_queries + next.other_queries,
        }
    }

    fn enclose(&mut self, next: Self) {
        self.absorbed_blocks = self.absorbed_blocks.max(next.absorbed_blocks);
        self.squeezed_blocks = self.squeezed_blocks.max(next.squeezed_blocks);
        self.max_phase_blocks = self.max_phase_blocks.max(next.max_phase_blocks);
        self.other_queries = self.other_queries.max(next.other_queries);
    }
}

impl PricedEvent {
    fn rounds(
        batch: RoundBatch,
        first: usize,
        count: usize,
        degree: usize,
        bits: Option<GrindBits>,
    ) -> Self {
        let bits = bits.map_or(0, |bits| u32::from(bits.get()));
        Self::binary(
            EventSite::Rounds {
                batch,
                first,
                degree,
            },
            BinaryPhase::scheduled_round(degree, bits),
            count,
            count,
        )
    }

    fn binary(site: EventSite, phase: BinaryPhase, coordinates: usize, executions: usize) -> Self {
        let price = (phase.loss != 0 && executions != 0).then_some(EventPrice {
            loss: phase.loss,
            checked_bits: phase.bits,
        });
        Self {
            site,
            tail: None,
            price,
            coordinates,
            executions,
            inventory: EventInventory::of_phase(phase, executions),
        }
    }

    pub(super) fn phase(
        site: Option<PhaseSite>,
        groups: &[ChallengeGroup],
        bits: Option<GrindBits>,
        extra_draws: usize,
    ) -> Self {
        let coordinates = phase::elements(groups) + extra_draws;
        Self::binary(
            EventSite::Phase(site),
            BinaryPhase::from_groups(groups, bits, extra_draws, 0),
            coordinates,
            usize::from(coordinates != 0),
        )
    }

    pub(super) fn matches_recorded(&self, run: &Phase) -> bool {
        let PhaseLoss::Algebraic { price } = &run.loss else {
            return false;
        };
        let squeezed = run.squeeze.bytes + run.squeeze.grind_check_bytes;
        self.price.as_ref().is_some_and(|scheduled| {
            scheduled.loss == price.loss
                && scheduled.checked_bits == run.bits
                && self.coordinates == run.squeeze.coordinates
                && run.squeeze.grind_check_bytes == usize::from(run.bits != 0) * WORD_BYTES
                && self.inventory.squeezed_blocks == squeezed.div_ceil(LANE_RATE_BYTES)
        })
    }

    fn from_entry(entry: &PlanEntry) -> Option<Self> {
        if let PlanEntry::Rounds {
            batch,
            first,
            count,
            degree,
            bits,
        } = *entry
        {
            return Some(Self::rounds(batch, first, count, degree, bits));
        }
        let (site, groups, bits) = entry.physical_phase()?;
        let mut event = Self::phase(site, &groups, bits, 0);
        if let PlanEntry::Phase {
            tail: Some((tail, _)),
            ..
        } = entry
        {
            event.tail = Some(*tail);
        }
        Some(event)
    }
}

/// Walks structural events in verifier order. The supplied window determines
/// which framing and unpriced effects must accompany these entries.
pub fn visit_scheduled(table: &PhaseTable, mut visit: impl FnMut(PricedEvent)) {
    for event in table.entries().iter().filter_map(PricedEvent::from_entry) {
        visit(event);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct StateId(pub usize);

pub trait ProjectionSink {
    fn edge(&mut self, from: StateId, to: StateId, run: &[PricedEvent]);
    fn accept(&mut self, end: StateId);

    /// The last edge of a path whose accepting state has no other edges.
    fn terminal(&mut self, from: StateId, end: StateId, run: &[PricedEvent]) {
        self.edge(from, end, run);
        self.accept(end);
    }
}

#[derive(Clone, Copy)]
pub enum Window<'a> {
    BigintRegistration,
    /// Per-class geometry at a fixed placement skeleton. Each occupied
    /// choice must come from that skeleton's placement guard.
    BigintRecord(&'a [BigintClassPlacement]),
    /// One W2 memory host's reduction, at a fixed placement and ingress guard.
    Memory(&'a MemoryProjection, &'a [MemoryClass]),
}

// The pre-capacity placement fixture in statement/bigint/ports still passes this token.
#[cfg(test)]
pub(crate) enum CountRule {
    LeastLive,
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct DomainSlice {
    axes: Vec<Vec<RecordChoice>>,
    available_cycles: u64,
}

/// A height-only phase needs the cheapest capacity. A placement guard must
/// still distinguish every capacity in the reachable part of the interval.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct RecordChoice {
    height: Option<usize>,
    cycles: u64,
    through: u64,
}

impl RecordChoice {
    const ABSENT: Self = Self {
        height: None,
        cycles: 0,
        through: 0,
    };

    fn at_height(height: u32, cap: u64) -> Option<Self> {
        let rows = 1u64 << height;
        let cycles = DomainSlice::first_capacity(rows);
        let through = rows.min(cap);
        (cycles <= through).then_some(Self {
            height: Some(height as usize),
            cycles,
            through,
        })
    }

    fn contains(self, capacity: u64) -> bool {
        (self.cycles..=self.through).contains(&capacity)
    }
}

impl DomainSlice {
    pub(crate) fn first_capacity(rows: u64) -> u64 {
        (rows >> 1) + 1
    }

    #[cfg(test)]
    pub(crate) fn registration(
        row: &RegistrationDescriptor,
        trace: u8,
        available_cycles: u64,
        _: CountRule,
    ) -> Result<Self, DomainError> {
        Self::registration_capacities(row, trace, available_cycles)
    }

    pub(crate) fn registration_capacities(
        row: &RegistrationDescriptor,
        trace: u8,
        available_cycles: u64,
    ) -> Result<Self, DomainError> {
        let axes = crate::admission::descriptor::bigint_keys()
            .map(|key| {
                let Some(domain) = row.fields().record_domains.iter().find(|d| d.key == key) else {
                    return Ok(vec![RecordChoice::ABSENT]);
                };
                let mut mask = row.record_exponent_mask(domain, trace);
                let mut choices = Vec::with_capacity(
                    mask.count_ones() as usize + usize::from(domain.allow_absent),
                );
                if domain.allow_absent {
                    choices.push(RecordChoice::ABSENT);
                }
                while mask != 0 {
                    let height = mask.trailing_zeros();
                    mask &= mask - 1;
                    choices.extend(RecordChoice::at_height(height, domain.max_real_records));
                }
                if choices.is_empty() {
                    return Err(DomainError::Declarations);
                }
                Ok(choices)
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            axes,
            available_cycles,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
struct OpenPhase {
    loss: Option<u64>,
    coordinates: usize,
    pushed: usize,
}

impl OpenPhase {
    fn then(self, next: Self) -> Self {
        Self {
            loss: self.loss.max(next.loss),
            coordinates: self.coordinates + next.coordinates,
            pushed: self.pushed + next.pushed,
        }
    }

    fn price(self) -> Result<Option<BinaryPhase>, ProofDecodeError> {
        let Some(loss) = self.loss else {
            return Ok(None);
        };
        let loss = loss + u64::from(self.pushed != 0);
        let bits = crate::grinding::phase_bits(loss)?.map_or(0, |bits| u32::from(bits.get()));
        Ok(Some(BinaryPhase::scheduled(
            loss,
            bits,
            self.coordinates + self.pushed,
            0,
        )))
    }

    fn event(self, site: PhaseSite) -> Result<Option<PricedEvent>, ProofDecodeError> {
        let Some(price) = self.price()? else {
            return Ok(None);
        };
        let coordinates = self.coordinates + self.pushed;
        Ok(Some(PricedEvent::binary(
            EventSite::Phase(Some(site)),
            price,
            coordinates,
            usize::from(coordinates != 0),
        )))
    }
}

/// Independent class ceilings for the draws on either side of router.cycles.
pub fn bigint_bridge_ceiling(
    trace: usize,
    heights: impl Iterator<Item = Option<usize>>,
) -> Result<[Vec<BinaryPhase>; 2], ProofDecodeError> {
    let pointer =
        BigintPointer::geometry(trace as u32).map_err(|_| ProofDecodeError::ProofShape)?;
    let mut gather = 0;
    let mut record = OpenPhase::default();
    for (ordinal, height) in heights.enumerate() {
        let Some(height) = height else { continue };
        let mut groups = PhaseGroups::new(PhaseSite::BigintRecord);
        append_record_geometry(1 << height, &pointer, &mut groups, 0)?;
        let lane = class_draws(ordinal, false)?;
        let port = class_draws(ordinal, true)?;
        // Native pieces combine by source, RamPre and RamPost.
        gather += 2 + lane.0.max(port.0);
        record = record.then(OpenPhase {
            loss: Some(phase::loss(&groups.groups)),
            coordinates: groups.elements(),
            pushed: lane.1.max(port.1),
        });
    }
    let gather = (gather != 0).then(|| BinaryPhase::scheduled(1, 0, gather, 0));
    Ok([
        gather.into_iter().collect(),
        record.price()?.into_iter().collect(),
    ])
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectionStats {
    pub frontiers: Vec<usize>,
    pub transitions: usize,
    pub accepted: usize,
    pub price_groups: usize,
    pub distinct_keys: usize,
    pub coordinates_max: usize,
    pub placement_coordinates: usize,
    pub budget_frontiers: Vec<usize>,
}

pub fn project_joint(
    domain: &DomainSlice,
    window: Window<'_>,
    sink: &mut impl ProjectionSink,
) -> Result<ProjectionStats, ProofDecodeError> {
    let site = match window {
        Window::BigintRegistration => PhaseSite::BigintRegistration,
        Window::BigintRecord(_) => PhaseSite::BigintRecord,
        Window::Memory(memory, classes) => return memory.project(domain, classes, sink),
    };
    let axes = domain
        .axes
        .iter()
        .enumerate()
        .map(|(ordinal, choices)| {
            let mut axis = Vec::new();
            for &choice in choices {
                match (choice.height, window) {
                    (None, _) => axis.push((choice.cycles, None, OpenPhase::default())),
                    (Some(height), Window::BigintRegistration) => axis.push((
                        choice.cycles,
                        None,
                        OpenPhase {
                            loss: Some(height as u64),
                            coordinates: height,
                            pushed: 0,
                        },
                    )),
                    (Some(_), Window::BigintRecord(geometries)) => {
                        for class in matching_classes(geometries, ordinal, choice) {
                            let mut groups = PhaseGroups::new(site);
                            append_class_record(class, &mut groups, 0)?;
                            axis.push((
                                class.live(),
                                None,
                                OpenPhase {
                                    loss: Some(phase::loss(&groups.groups)),
                                    coordinates: groups.elements(),
                                    pushed: class_pushed_count(class)?,
                                },
                            ));
                        }
                    }
                    (Some(_), Window::Memory(..)) => return Err(ProofDecodeError::ProofShape),
                }
            }
            Ok(axis)
        })
        .collect::<Result<Vec<_>, ProofDecodeError>>()?;
    project_phases(site, axes, domain.available_cycles, sink)
}

fn matching_classes(
    classes: &[BigintClassPlacement],
    ordinal: usize,
    choice: RecordChoice,
) -> impl Iterator<Item = &BigintClassPlacement> {
    classes
        .iter()
        .filter(move |class| class.ordinal() == ordinal && choice.contains(class.live()))
}

fn project_phases(
    site: PhaseSite,
    axes: Vec<Vec<(u64, Option<usize>, OpenPhase)>>,
    available_cycles: u64,
    sink: &mut impl ProjectionSink,
) -> Result<ProjectionStats, ProofDecodeError> {
    let (frontier, mut stats) = fold_domain(
        &axes,
        available_cycles,
        OpenPhase::default(),
        &mut PlacementFronts::default(),
        |_, prefix, choice| Ok(prefix.then(choice)),
    )?;
    for (index, (shape, _)) in frontier.into_iter().enumerate() {
        stats.coordinates_max = stats.coordinates_max.max(shape.coordinates + shape.pushed);
        let end = StateId(index + 1);
        let event = shape.event(site)?;
        sink.terminal(StateId(0), end, event.as_slice());
    }
    Ok(stats)
}

type Folded<Key> = (Vec<(Key, u64)>, ProjectionStats);

fn fold_domain<Key: Copy + Ord, Choice: Copy>(
    axes: &[Vec<(u64, Option<usize>, Choice)>],
    available_cycles: u64,
    start: Key,
    placement: &mut PlacementFronts,
    mut append: impl FnMut(usize, Key, Choice) -> Result<Key, ProofDecodeError>,
) -> Result<Folded<Key>, ProofDecodeError> {
    let mut frontier = BTreeMap::from([(start, Costs::root())]);
    let mut distinct = BTreeSet::from([start]);
    let mut stats = ProjectionStats {
        frontiers: vec![1],
        transitions: 0,
        accepted: 0,
        price_groups: 0,
        distinct_keys: 0,
        coordinates_max: 0,
        placement_coordinates: placement.coordinates(),
        budget_frontiers: vec![1],
    };
    for (axis, choices) in axes.iter().enumerate() {
        let mut next = BTreeMap::<_, Costs>::new();
        for (&prefix, costs) in &frontier {
            for &(cycles, class, choice) in choices {
                stats.transitions += 1;
                let Some(before) = available_cycles.checked_sub(cycles) else {
                    continue;
                };
                if costs.least() > before {
                    continue;
                }
                let key = append(axis, prefix, choice)?;
                let dest = next.entry(key).or_default();
                placement.transfer(costs, dest, axis, (cycles, class), before)?;
            }
        }
        next.retain(|_, costs| !costs.is_empty());
        placement.advance_layer();
        frontier = next;
        distinct.extend(frontier.keys().copied());
        stats.frontiers.push(frontier.len());
        stats
            .budget_frontiers
            .push(frontier.values().map(Costs::len).sum());
    }
    if frontier.is_empty() {
        return Err(ProofDecodeError::ProofShape);
    }
    stats.accepted = frontier.len();
    stats.price_groups = stats.accepted;
    stats.distinct_keys = distinct.len();
    Ok((
        frontier
            .into_iter()
            .map(|(key, costs)| (key, costs.least()))
            .collect(),
        stats,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitz::bridge::bigint::registration_groups;
    use std::error::Error;

    #[derive(Default)]
    struct Runs(Vec<Vec<PricedEvent>>);

    impl ProjectionSink for Runs {
        fn edge(&mut self, _from: StateId, _to: StateId, run: &[PricedEvent]) {
            if !self.0.iter().any(|seen| seen == run) {
                self.0.push(run.to_vec());
            }
        }

        fn accept(&mut self, _end: StateId) {}
    }

    // keep: (c) all legal capacities at each height share the same minimum cycle charge
    #[test]
    #[expect(clippy::panic_in_result_fn, reason = "compares projected axis limits")]
    fn registration_preserves_partial_heights() -> Result<(), DomainError> {
        use crate::admission::descriptor::rows;
        use binary_jolt_arith::{Addon, Configuration};

        let row = rows::scoped_eth_block(Configuration::ALL_ON.with(Addon::Xbigint))?;
        let domain = row.registration_hull(26)?;
        assert_eq!(domain.axes.iter().map(Vec::len).sum::<usize>(), 280);
        for axis in domain.axes {
            assert_eq!(axis.first().map(|choice| choice.height), Some(None));
            let h32 = axis.iter().find(|choice| choice.height == Some(5));
            assert_eq!(
                h32.map(|choice| (choice.cycles, choice.through)),
                Some((17, 32))
            );
        }
        let fixture = rows::fixture(Configuration::RV64I.with(Addon::Xbigint), 1)?;
        let mut fields = fixture.fields().clone();
        for domain in &mut fields.record_domains {
            domain.max_real_records = 13;
        }
        let partial = RegistrationDescriptor::new(fields)?.registration_hull(10)?;
        for axis in partial.axes {
            let last = axis.last().ok_or(DomainError::Declarations)?;
            assert_eq!(last.height, Some(4));
            assert_eq!((last.cycles, last.through), (9, 13));
            assert!((9..=13).all(|capacity| last.contains(capacity)));
            assert!(!last.contains(14));
        }
        Ok(())
    }

    // keep: (c) the Bytecode fold preserves checked rounds for absent, scalar and positive classes
    #[test]
    #[expect(
        clippy::panic_in_result_fn,
        reason = "the test compares fully priced rounds"
    )]
    fn memory_projection_matches_the_concrete_bytecode_schedule() -> Result<(), Box<dyn Error>> {
        use crate::bitz::bigint::pointer::BigintPointer;
        use crate::continuation::Role;
        use crate::hosting::Hosting;
        use crate::key::FamilyEntry;
        use crate::statement::FamilyDescriptor;
        use binary_jolt_arith::{
            family::segments::Placement, Addon, Configuration, FamilyKind, Layout,
        };

        let configuration = Configuration::RV64I
            .with(Addon::Zicclsm)
            .with(Addon::Xkeccak);
        let trace = 12;
        let layout = Layout::new_with_configuration(8, 10, 0, configuration)?;
        let families = FamilyEntry::of(configuration);
        let exponents = FamilyEntry::exponent_slots(&families)
            .map(|(entry, _)| {
                if entry.kind == FamilyKind::Keccak.code() {
                    1 + entry.n_min()
                } else {
                    0
                }
            })
            .collect::<Vec<_>>();
        let descriptor = FamilyDescriptor::new(&layout, trace, &families, &exponents)?;
        let (_, _, ports) = descriptor.staged_ports()?;
        let ports = ports.schedule();
        let geometry = BigintPointer::geometry(trace as u32)?;
        let extents = BigintPointer::blocks_for(&geometry)
            .map(|(_, width)| width)
            .collect::<Vec<_>>();
        let placement = Placement::new(&layout, trace, &extents)?;
        let pointer =
            BigintPointer::placed(geometry, placement.rects()).ok_or("invalid pointer")?;
        let classes =
            [(0, 1), (0, 4), (1, 1), (1, 8)].map(|(ordinal, live)| BigintClassPlacement {
                ordinal,
                live,
                rects: Vec::new(),
                pointer: Some(pointer.clone()),
                ports: None,
            });
        let choices = |height| {
            [
                RecordChoice::ABSENT,
                RecordChoice {
                    height: Some(0),
                    cycles: 1,
                    through: 1,
                },
                RecordChoice {
                    height: Some(height),
                    cycles: 1 << height,
                    through: 1 << height,
                },
            ]
        };
        let domain = DomainSlice {
            axes: vec![choices(2).to_vec(), choices(3).to_vec()],
            available_cycles: 8,
        };
        let projection = MemoryProjection::for_placement(&descriptor, Role::Single, ports, false)?;
        let batch = RoundBatch::Bytecode;
        let mut actual = Runs::default();
        let alternatives = classes
            .iter()
            .map(MemoryClass::placed)
            .collect::<Result<Vec<_>, _>>()?;
        let _ = project_joint(
            &domain,
            Window::Memory(&projection, &alternatives),
            &mut actual,
        )?;
        let in_batch = |event: &PricedEvent| matches!(event.site, EventSite::Rounds { batch: owner, .. } if owner == batch);
        let actual = actual
            .0
            .into_iter()
            .map(|run| run.into_iter().filter(in_batch).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let mut expected = Vec::new();
        for a in choices(2) {
            for b in choices(3) {
                if a.cycles + b.cycles > domain.available_cycles {
                    continue;
                }
                let mut hosting = Hosting::before_bigint_records(&descriptor)?;
                let geometries = &classes;
                let live = [a, b]
                    .into_iter()
                    .enumerate()
                    .flat_map(|(ordinal, choice)| {
                        choice
                            .height
                            .into_iter()
                            .flat_map(move |_| matching_classes(geometries, ordinal, choice))
                    });
                hosting.place_bigint_records(live)?;
                let table = PhaseTable::hosted(
                    trace,
                    descriptor.layout(),
                    None,
                    &hosting.with_port_schedule(ports),
                )?;
                let mut run = Vec::new();
                visit_scheduled(&table, |event| {
                    if in_batch(&event) {
                        run.push(event);
                    }
                });
                expected.push(run);
            }
        }
        assert!(actual.iter().all(|run| expected.contains(run)));
        assert!(expected.iter().all(|run| actual.contains(run)));
        Ok(())
    }

    // keep: (c) a capped class fold yields the same physical registration runs as the verifier
    #[test]
    #[expect(
        clippy::panic_in_result_fn,
        reason = "the test compares complete schedules"
    )]
    fn bigint_registration_matches_exhaustive_schedules() -> Result<(), ProofDecodeError> {
        let axis = [
            RecordChoice::ABSENT,
            RecordChoice {
                height: Some(0),
                cycles: 1,
                through: 1,
            },
            RecordChoice {
                height: Some(1),
                cycles: 2,
                through: 2,
            },
            RecordChoice {
                height: Some(8),
                cycles: 129,
                through: 129,
            },
            RecordChoice {
                height: Some(9),
                cycles: 257,
                through: 257,
            },
        ];
        let domain = DomainSlice {
            axes: vec![axis.to_vec(); 3],
            available_cycles: 260,
        };
        let mut projected = Runs::default();
        let stats = project_joint(&domain, Window::BigintRegistration, &mut projected)?;
        assert_eq!(stats.accepted, projected.0.len());
        let mut want = Runs::default();
        for a in axis {
            for b in axis {
                for c in axis {
                    if a.cycles + b.cycles + c.cycles > 260 {
                        continue;
                    }
                    let heights: Vec<_> = [a, b, c]
                        .into_iter()
                        .filter_map(|choice| choice.height)
                        .collect();
                    let table = PhaseTable::for_phases(
                        (!heights.is_empty()).then(|| registration_groups(heights)),
                    )?;
                    let mut events = Vec::new();
                    visit_scheduled(&table, |event| events.push(event));
                    want.edge(StateId(0), StateId(1), &events);
                }
            }
        }
        assert_eq!(projected.0.len(), want.0.len());
        assert!(projected.0.iter().all(|run| want.0.contains(run)));
        Ok(())
    }

    // keep: (d) both Keccak slots keep their hosted round degrees and the empty straddle route skips Link
    #[test]
    #[expect(
        clippy::panic_in_result_fn,
        reason = "the test compares scheduled events"
    )]
    fn scheduled_events_preserve_hosted_nonce_order() -> Result<(), Box<dyn Error>> {
        use crate::grinding::FrontEndSite;
        use crate::hosting::Hosting;
        use crate::key::FamilyEntry;
        use crate::statement::FamilyDescriptor;
        use binary_jolt_arith::{Addon, Configuration, FamilyKind, Layout};

        let configuration = Configuration::RV64I
            .with(Addon::Zicclsm)
            .with(Addon::Xkeccak);
        let layout = Layout::new_with_configuration(8, 10, 0, configuration)?;
        let families = FamilyEntry::of(configuration);
        for slots in [[false, false], [true, false], [false, true], [true, true]] {
            let exponents = FamilyEntry::exponent_slots(&families)
                .map(|(entry, slot)| {
                    if entry.kind == FamilyKind::Keccak.code()
                        && slots.get(slot).copied().unwrap_or_default()
                    {
                        1 + entry.n_min()
                    } else {
                        0
                    }
                })
                .collect::<Vec<_>>();
            let descriptor = FamilyDescriptor::new(&layout, 12, &families, &exponents)?;
            let hosting = Hosting::for_staged_descriptor(&descriptor)?;
            let table = PhaseTable::hosted(12, descriptor.layout(), None, &hosting)?;
            let mut events = Vec::new();
            visit_scheduled(&table, |event| events.push(event));
            let scheduled = events
                .iter()
                .flat_map(|event| {
                    event
                        .price
                        .iter()
                        .filter(|price| price.checked_bits != 0)
                        .flat_map(move |price| {
                            (0..event.executions).filter_map(move |index| {
                                let site = match event.site {
                                    EventSite::Phase(site) => FrontEndSite::Phase(site?),
                                    EventSite::Rounds {
                                        batch,
                                        first,
                                        degree,
                                    } => {
                                        assert_eq!(price.loss, degree as u64);
                                        FrontEndSite::Round {
                                            batch,
                                            index: first + index,
                                        }
                                    }
                                };
                                Some((site, price.checked_bits))
                            })
                        })
                })
                .collect::<Vec<_>>();
            assert_eq!(
                scheduled,
                table
                    .nonce_sites()
                    .map(|(site, bits)| (site, u32::from(bits.get())))
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                descriptor.keccak_ports().len(),
                slots.into_iter().filter(|&live| live).count()
            );
            assert_eq!(
                events
                    .iter()
                    .any(|event| event.site == EventSite::Phase(Some(PhaseSite::Link))),
                slots.into_iter().any(|live| live)
            );
            if slots == [false, false] {
                assert!(hosting.is_native());
                assert!(events.iter().any(|event| matches!(
                    event.site,
                    EventSite::Rounds {
                        batch: RoundBatch::Read,
                        ..
                    }
                ) && event
                    .price
                    .as_ref()
                    .is_some_and(|price| price.checked_bits > 0)));
            }
        }
        Ok(())
    }
}
