//! Fold class choices into a reusable frontier and bind the retained memory prefix.

use super::{
    fold_domain, placement::PlacementFronts, DomainSlice, EventInventory, EventSite, Front,
    HostSchedule, IntegerRecord, MemoryClass, MemoryProjection, Pointer, PointerCertificate,
    PortParameters, PricedEvent, ProjectionSink, ProjectionStats, ProofDecodeError, RecordRelation,
    StateId,
};
use crate::bitz::sparse::SparseRankCosts;
use std::{
    collections::{btree_map::Entry, BTreeMap},
    sync::Arc,
};

impl MemoryProjection {
    pub(in crate::test_utils::grind_audit::projection) fn project(
        &self,
        domain: &DomainSlice,
        classes: &[MemoryClass],
        sink: &mut impl ProjectionSink,
    ) -> Result<ProjectionStats, ProofDecodeError> {
        let (frontier, mut stats) = self.fold_classes(domain, classes)?;
        let mut run = Vec::new();
        for (index, (front, _)) in frontier.states.into_iter().enumerate() {
            let widths = frontier
                .widths
                .get(front.executed)
                .ok_or(ProofDecodeError::ProofShape)?;
            self.visit(front, widths, &mut run)?;
            stats.coordinates_max = stats.coordinates_max.max(self.members + front.members);
            sink.terminal(StateId(0), StateId(index + 1), &run);
        }
        Ok(stats)
    }

    /// Folds complete Bytecode bounds by price. The representative run of
    /// each group supplies its exact prices, and the separate tail inventory
    /// supplies maxima across all paths with those prices.
    pub fn project_envelope(
        &self,
        domain: &DomainSlice,
        classes: &[MemoryClass],
        visit: impl FnMut(&[PricedEvent], EventInventory),
    ) -> Result<ProjectionStats, ProofDecodeError> {
        let (envelope, stats) = self.compile_envelope(domain, classes)?;
        self.visit_envelope(&envelope, visit)?;
        Ok(stats)
    }

    pub fn compile_envelope(
        &self,
        domain: &DomainSlice,
        classes: &[MemoryClass],
    ) -> Result<(MemoryEnvelope, ProjectionStats), ProofDecodeError> {
        let frontier = self.compile_class_frontier(domain, classes)?;
        self.bind_class_frontier(&frontier)
    }

    /// Folds the class axes without the retained family's Bytecode prefix.
    pub fn compile_class_frontier(
        &self,
        domain: &DomainSlice,
        classes: &[MemoryClass],
    ) -> Result<MemoryFrontier, ProofDecodeError> {
        let (mut frontier, stats) = self.fold_classes_on(domain, classes, &[])?;
        frontier
            .states
            .sort_unstable_by_key(|(front, cycles)| (*cycles, *front));
        Ok(MemoryFrontier {
            frontier,
            stats,
            available: domain.available_cycles,
        })
    }

    /// Prices the class frontier's ordered suffix after a compatible retained
    /// prefix. Both use the same RAM lowering and placement guard.
    pub fn bind_class_frontier(
        &self,
        compiled: &MemoryFrontier,
    ) -> Result<(MemoryEnvelope, ProjectionStats), ProofDecodeError> {
        let mut stats = compiled.stats.clone();
        let mut groups = BTreeMap::<_, PriceGroup>::new();
        for &(front, cycles) in &compiled.frontier.states {
            let parameters = self.port_parameters(front)?;
            let loss = parameters.map(|phase| phase.loss);
            let fixed =
                EventInventory::of_phase(parameters.unwrap_or_default(), 1).then(EventInventory {
                    absorbed_blocks: front.fields,
                    ..EventInventory::default()
                });
            let inventory = [false, true].map(|integer| {
                let (mixing, _) = self.mixing(front, integer);
                fixed.then(EventInventory::of_phase(mixing, 1))
            });
            stats.coordinates_max = stats.coordinates_max.max(self.members + front.members);
            let group = groups
                .entry((front.executed, loss, front.bigint))
                .or_insert_with(|| PriceGroup {
                    first: front,
                    budgets: Vec::new(),
                });
            group.include(cycles, inventory);
        }
        stats.price_groups = groups.len();
        let groups = groups.into_values().collect();
        Ok((
            MemoryEnvelope {
                members: self.members,
                parameters: self.parameters,
                widths: Arc::clone(&compiled.frontier.widths),
                groups,
                available: compiled.available,
            },
            stats,
        ))
    }

    /// Apply a compiled class frontier to the native address rounds of a
    /// skeleton sharing its RAM lowering, placement guard and framing.
    pub fn visit_envelope(
        &self,
        envelope: &MemoryEnvelope,
        visit: impl FnMut(&[PricedEvent], EventInventory),
    ) -> Result<(), ProofDecodeError> {
        self.visit_choices(envelope, 0, [(None, 0)], visit)
    }

    pub fn visit_integer_envelope(
        &self,
        envelope: &MemoryEnvelope,
        ranks: &SparseRankCosts,
        (trace, retained_cycles): (usize, u64),
        visit: impl FnMut(&[PricedEvent], EventInventory),
    ) -> Result<(), ProofDecodeError> {
        let mut choices = Vec::new();
        for (&rank, &cycles) in ranks {
            if let Some(rounds) = rank {
                for digits in 1..=trace.min(RecordRelation::MAX_DIGITS) {
                    let Ok(pointer) = Pointer::balanced(trace as u32, digits as u32) else {
                        continue;
                    };
                    let relation =
                        RecordRelation::new(digits).map_err(|_| ProofDecodeError::ProofShape)?;
                    choices.push((
                        Some(IntegerRecord {
                            rounds,
                            degree: relation.masked_degree(),
                            fields: PointerCertificate::reads_for_pointer(&pointer),
                        }),
                        cycles,
                    ));
                }
            } else {
                choices.push((None, cycles));
            }
        }
        self.visit_choices(envelope, retained_cycles, choices, visit)
    }

    pub(super) fn visit_choices(
        &self,
        envelope: &MemoryEnvelope,
        retained_cycles: u64,
        choices: impl AsRef<[(Option<IntegerRecord>, u64)]>,
        mut visit: impl FnMut(&[PricedEvent], EventInventory),
    ) -> Result<(), ProofDecodeError> {
        if (self.members, self.parameters) != (envelope.members, envelope.parameters) {
            return Err(ProofDecodeError::ProofShape);
        }
        let Some(available_cycles) = envelope.available.checked_sub(retained_cycles) else {
            return Ok(());
        };
        let mut run = Vec::new();
        let mut native = Vec::new();
        let mut widths = Vec::new();
        let mut integer_widths = Vec::new();
        for group in &envelope.groups {
            let front = group.first;
            let class_widths = envelope
                .widths
                .get(front.executed)
                .ok_or(ProofDecodeError::ProofShape)?;
            native.clone_from(&self.widths);
            HostSchedule::merge_widths(&mut native, [class_widths.as_slice()])
                .map_err(|_| ProofDecodeError::ProofShape)?;
            let [mut absent, mut occupied] = [BTreeMap::new(), BTreeMap::new()];
            for &(integer, cycles) in choices.as_ref() {
                let Some(available) = available_cycles.checked_sub(cycles) else {
                    continue;
                };
                let end = group
                    .budgets
                    .partition_point(|(cycles, _)| *cycles <= available);
                let Some((_, [plain, mixed])) =
                    group.budgets.get(..end).and_then(|budgets| budgets.last())
                else {
                    continue;
                };
                let inventory =
                    (if integer.is_some() { *mixed } else { *plain }).then(EventInventory {
                        absorbed_blocks: self.fields + integer.map_or(0, |record| record.fields),
                        ..EventInventory::default()
                    });
                let mode = if integer.is_some() {
                    &mut occupied
                } else {
                    &mut absent
                };
                let effect = integer.and_then(|record| record.width_effect(&native));
                let _ = mode
                    .entry(effect)
                    .and_modify(|saved: &mut EventInventory| saved.enclose(inventory))
                    .or_insert(inventory);
            }
            for (occupied, mode) in [false, true].into_iter().zip([absent, occupied]) {
                let integer = occupied.then_some(IntegerRecord::default());
                for (effect, inventory) in mode {
                    widths.clone_from(&native);
                    if let Some((rounds, degree)) = effect {
                        integer_widths.clear();
                        integer_widths.resize(rounds, degree);
                        HostSchedule::merge_widths(&mut widths, [integer_widths.as_slice()])
                            .map_err(|_| ProofDecodeError::ProofShape)?;
                    }
                    self.visit_run(front, integer, &widths, &mut run)?;
                    for event in run.iter_mut().skip(self.ingress(front, occupied).len()) {
                        if matches!(event.site, EventSite::Phase(_)) {
                            event.inventory = EventInventory::default();
                        }
                    }
                    visit(&run, inventory);
                }
            }
        }
        Ok(())
    }

    fn fold_classes(
        &self,
        domain: &DomainSlice,
        classes: &[MemoryClass],
    ) -> Result<(ClassFrontier, ProjectionStats), ProofDecodeError> {
        self.fold_classes_on(domain, classes, &self.widths)
    }

    fn fold_classes_on(
        &self,
        domain: &DomainSlice,
        classes: &[MemoryClass],
        seed_widths: &[usize],
    ) -> Result<(ClassFrontier, ProjectionStats), ProofDecodeError> {
        let mut shape_ids = BTreeMap::new();
        let mut shapes = Vec::new();
        let mut intern = |degrees: Vec<usize>| match shape_ids.entry(degrees) {
            Entry::Occupied(entry) => *entry.get(),
            Entry::Vacant(entry) => {
                let id = shapes.len();
                shapes.push(entry.key().clone());
                let _ = entry.insert(id);
                id
            }
        };
        let mut axes = Vec::with_capacity(domain.axes.len());
        for (ordinal, choices) in domain.axes.iter().enumerate() {
            let mut axis = Vec::new();
            for choice in choices {
                if let Some(height) = choice.height {
                    for (index, class) in classes.iter().enumerate().filter(|(_, class)| {
                        class.ordinal == ordinal
                            && class.height == height
                            && choice.contains(class.live)
                    }) {
                        let record = Member {
                            shape: intern(class.degrees.clone()),
                            members: 1,
                            fields: class.fields,
                        };
                        let port = class.port.as_ref().map(|port| {
                            (
                                Member {
                                    shape: intern(port.widths.clone()),
                                    members: port.members,
                                    fields: port.fields,
                                },
                                PortParameters {
                                    coordinates: port.parameters,
                                    loss: port.loss,
                                },
                            )
                        });
                        axis.push((class.live, Some(index), Some((record, port))));
                    }
                } else {
                    axis.push((choice.cycles, None, None));
                }
            }
            axis.sort_unstable();
            axis.dedup();
            axes.push(axis);
        }
        let mut fronts = Fronts::new(seed_widths);
        let mut placement = PlacementFronts::new(
            self.ceiling.as_ref(),
            classes,
            axes.len(),
            domain.available_cycles,
        )?;
        let (states, stats) = fold_domain(
            &axes,
            domain.available_cycles,
            Front::default(),
            &mut placement,
            |_, mut front, member| {
                if let Some((record, port)) = member {
                    front.bigint = true;
                    fronts.extend(&mut front, record, &shapes)?;
                    if let Some((member, parameters)) = port {
                        fronts.extend(&mut front, member, &shapes)?;
                        front.parameters.coordinates += parameters.coordinates;
                        front.parameters.loss = front.parameters.loss.max(parameters.loss);
                    }
                }
                Ok(front)
            },
        )?;
        Ok((
            ClassFrontier {
                states,
                widths: fronts.execution.into(),
            },
            stats,
        ))
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Member {
    shape: usize,
    members: usize,
    fields: usize,
}

struct ClassFrontier {
    states: Vec<(Front, u64)>,
    widths: Arc<[Vec<usize>]>,
}

pub struct MemoryFrontier {
    frontier: ClassFrontier,
    stats: ProjectionStats,
    available: u64,
}

pub struct MemoryEnvelope {
    members: usize,
    parameters: PortParameters,
    widths: Arc<[Vec<usize>]>,
    groups: Vec<PriceGroup>,
    available: u64,
}

struct PriceGroup {
    first: Front,
    budgets: Vec<(u64, [EventInventory; 2])>,
}

impl PriceGroup {
    fn include(&mut self, cycles: u64, mut inventory: [EventInventory; 2]) {
        if let Some((last_cycles, last)) = self.budgets.last_mut() {
            for (next, previous) in inventory.iter_mut().zip(*last) {
                next.enclose(previous);
            }
            if inventory == *last {
                return;
            }
            if cycles == *last_cycles {
                *last = inventory;
                return;
            }
        }
        self.budgets.push((cycles, inventory));
    }
}

struct Fronts {
    execution: Vec<Vec<usize>>,
    execution_ids: BTreeMap<Vec<usize>, usize>,
    widths: BTreeMap<(usize, usize), usize>,
}

impl Fronts {
    fn new(base: &[usize]) -> Self {
        Self {
            execution: vec![base.to_vec()],
            execution_ids: BTreeMap::from([(base.to_vec(), 0)]),
            widths: BTreeMap::new(),
        }
    }

    fn extend(
        &mut self,
        front: &mut Front,
        member: Member,
        shapes: &[Vec<usize>],
    ) -> Result<(), ProofDecodeError> {
        front.executed = match self.widths.entry((front.executed, member.shape)) {
            Entry::Occupied(entry) => *entry.get(),
            Entry::Vacant(entry) => {
                let mut widths = self
                    .execution
                    .get(front.executed)
                    .ok_or(ProofDecodeError::ProofShape)?
                    .clone();
                let degrees = shapes
                    .get(member.shape)
                    .ok_or(ProofDecodeError::ProofShape)?;
                HostSchedule::merge_widths(&mut widths, [degrees.as_slice()])
                    .map_err(|_| ProofDecodeError::ProofShape)?;
                let id = match self.execution_ids.entry(widths) {
                    Entry::Occupied(entry) => *entry.get(),
                    Entry::Vacant(entry) => {
                        let index = self.execution.len();
                        self.execution.push(entry.key().clone());
                        let _ = entry.insert(index);
                        index
                    }
                };
                *entry.insert(id)
            }
        };
        front.members += member.members;
        front.fields += member.fields;
        Ok(())
    }
}
