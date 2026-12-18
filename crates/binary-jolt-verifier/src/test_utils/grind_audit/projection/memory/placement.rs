use std::{collections::BTreeMap, sync::Arc};

use binary_jolt_arith::family::segments::{segment_area, Site};

use super::MemoryClass;
use crate::admission::descriptor::RegistrationDescriptor;
use crate::error::{BinaryJoltVerifierError, ProofDecodeError};
use crate::statement::FamilyDescriptor;

pub(super) struct PlacementCeiling(Vec<(Measure, u64)>);

impl PlacementCeiling {
    pub(super) fn new(
        descriptor: &FamilyDescriptor,
        row: &RegistrationDescriptor,
    ) -> Result<Self, BinaryJoltVerifierError> {
        if descriptor.layout().configuration() != row.fields().configuration
            || descriptor.integer_placement().is_some()
            || descriptor.bigint_placement().is_some()
        {
            return Err(ProofDecodeError::ProofShape.into());
        }
        let fields = row.fields();
        let max_rows = fields
            .sizes
            .committed_row_bits
            .checked_ilog2()
            .ok_or(ProofDecodeError::ProofShape)? as usize;
        let limits = Site::new(descriptor.layout(), descriptor.log_T())
            .ok()
            .and_then(|site| site.packing_limits(max_rows))
            .ok_or(ProofDecodeError::ProofShape)?;
        let mut native = descriptor.native_prefix_exponents()?;
        native.sort_unstable();
        let remaining = limits
            .into_iter()
            .map(|(minimum, limit)| (Measure::Area(minimum), limit))
            .chain([(
                Measure::Tiles,
                fields.caps.tiles.min(u64::MAX.into()) as u64,
            )])
            .map(|(measure, limit)| {
                limit
                    .checked_sub(measure.count(&native))
                    .map(|remaining| (measure, remaining))
                    .ok_or(ProofDecodeError::ProofShape)
            })
            .collect::<Result<_, _>>()?;
        Ok(Self(remaining))
    }
}

#[derive(Clone, Copy)]
enum Measure {
    Area(u32),
    Tiles,
}

impl Measure {
    fn count(self, exponents: &[u32]) -> u64 {
        match self {
            Self::Area(minimum) => {
                let (_, relevant) = exponents.split_at(exponents.partition_point(|&n| n < minimum));
                segment_area(relevant)
            }
            Self::Tiles => exponents.len() as u64,
        }
    }
}

#[derive(Clone, Copy)]
struct Cost {
    cycles: u64,
    pressure: usize,
}

#[derive(Default)]
pub(in crate::test_utils::grind_audit::projection) struct Costs {
    first: Option<Cost>,
    others: Vec<Cost>,
}

impl Costs {
    pub(in crate::test_utils::grind_audit::projection) fn root() -> Self {
        Self {
            first: Some(Cost {
                cycles: 0,
                pressure: 0,
            }),
            others: Vec::new(),
        }
    }

    pub(in crate::test_utils::grind_audit::projection) fn least(&self) -> u64 {
        self.first.map_or(u64::MAX, |cost| cost.cycles)
    }

    pub(in crate::test_utils::grind_audit::projection) fn len(&self) -> usize {
        usize::from(self.first.is_some()) + self.others.len()
    }

    pub(in crate::test_utils::grind_audit::projection) fn is_empty(&self) -> bool {
        self.first.is_none()
    }

    fn iter(&self) -> impl Iterator<Item = Cost> + '_ {
        self.first.into_iter().chain(self.others.iter().copied())
    }

    fn push(&mut self, cost: Cost) {
        if cost.cycles <= self.least() {
            self.others.extend(self.first.replace(cost));
        } else {
            self.others.push(cost);
        }
    }
}

#[derive(Default)]
pub(in crate::test_utils::grind_audit::projection) struct PlacementFronts {
    limits: Vec<u64>,
    charges: Vec<Vec<u64>>,
    suffix_maxima: Vec<Vec<u64>>,
    active: Vec<Arc<[u64]>>,
    incoming: Pressures,
    scratch: Vec<u64>,
}

impl PlacementFronts {
    pub(super) fn new(
        ceiling: Option<&PlacementCeiling>,
        classes: &[MemoryClass],
        axis_count: usize,
        cycles: u64,
    ) -> Result<Self, ProofDecodeError> {
        let Some(ceiling) = ceiling else {
            return Ok(Self::default());
        };
        let mut limits = Vec::new();
        let mut charges = vec![Vec::new(); classes.len()];
        let mut maximum = vec![0; axis_count];
        let mut amounts = Vec::new();
        let mut suffix_maxima = vec![Vec::new(); axis_count];
        for &(measure, limit) in &ceiling.0 {
            maximum.fill(0);
            amounts.clear();
            let (mut used, mut weight) = (1u128, 0u128);
            for class in classes {
                let charge = measure.count(&class.exponents);
                amounts.push(charge);
                let bound = maximum
                    .get_mut(class.ordinal)
                    .ok_or(ProofDecodeError::ProofShape)?;
                *bound = (*bound).max(charge);
                if u128::from(charge) * used > weight * u128::from(class.live) {
                    (used, weight) = (u128::from(class.live), u128::from(charge));
                }
            }
            let fits_by_cycles = u128::from(cycles) * weight <= u128::from(limit) * used;
            if !fits_by_cycles && maximum.iter().copied().fold(0u64, u64::saturating_add) > limit {
                limits.push(limit);
                let mut suffix = 0u64;
                for (bounds, &largest) in suffix_maxima.iter_mut().zip(&maximum).rev() {
                    bounds.push(suffix);
                    suffix = suffix.saturating_add(largest);
                }
                for (class, &charge) in charges.iter_mut().zip(&amounts) {
                    class.push(charge);
                }
            }
        }
        Ok(Self {
            active: vec![Arc::from(vec![0; limits.len()])],
            limits,
            charges,
            suffix_maxima,
            incoming: Pressures::default(),
            scratch: Vec::new(),
        })
    }

    pub(in crate::test_utils::grind_audit::projection) fn coordinates(&self) -> usize {
        self.limits.len()
    }

    pub(in crate::test_utils::grind_audit::projection) fn advance_layer(&mut self) {
        std::mem::swap(&mut self.active, &mut self.incoming.values);
        self.incoming.values.clear();
        self.incoming.ids.clear();
    }

    pub(in crate::test_utils::grind_audit::projection) fn transfer(
        &mut self,
        source: &Costs,
        dest: &mut Costs,
        axis: usize,
        (cycles, class): (u64, Option<usize>),
        before: u64,
    ) -> Result<(), ProofDecodeError> {
        if self.limits.is_empty() {
            let cost = source.least() + cycles;
            if dest.is_empty() || cost < dest.least() {
                dest.first = Some(Cost {
                    cycles: cost,
                    pressure: 0,
                });
            }
            return Ok(());
        }
        let charges = class
            .map(|index| self.charges.get(index).ok_or(ProofDecodeError::ProofShape))
            .transpose()?;
        let suffix = self
            .suffix_maxima
            .get(axis)
            .ok_or(ProofDecodeError::ProofShape)?;
        for prefix in source.iter().filter(|cost| cost.cycles <= before) {
            let sum = self
                .active
                .get(prefix.pressure)
                .ok_or(ProofDecodeError::ProofShape)?;
            let charges = charges
                .into_iter()
                .flatten()
                .copied()
                .chain(std::iter::repeat(0));
            self.scratch.clear();
            for (((&used, charge), &limit), &future) in
                sum.iter().zip(charges).zip(&self.limits).zip(suffix)
            {
                let next = used.saturating_add(charge);
                if next > limit {
                    break;
                }
                // Every remaining class choice fits once this coordinate has slack.
                self.scratch
                    .push(if limit - next >= future { 0 } else { next });
            }
            if self.scratch.len() == self.limits.len() {
                self.incoming
                    .insert(dest, prefix.cycles + cycles, &self.scratch);
            }
        }
        Ok(())
    }
}

#[derive(Default)]
struct Pressures {
    values: Vec<Arc<[u64]>>,
    ids: BTreeMap<Arc<[u64]>, usize>,
}

impl Pressures {
    fn insert(&mut self, dest: &mut Costs, cycles: u64, next: &[u64]) {
        let values = &self.values;
        #[expect(
            clippy::indexing_slicing,
            reason = "costs refer to the current layer's interner"
        )]
        let pressure = |cost: Cost| &values[cost.pressure];
        let at_most = |a: &[u64], b: &[u64]| a.iter().zip(b).all(|(a, b)| a <= b);
        if dest
            .iter()
            .any(|cost| cost.cycles <= cycles && at_most(pressure(cost), next))
        {
            return;
        }
        // Identical host geometry has identical future prices. Only
        // incomparable placement costs can yield different feasible futures.
        let dominated = |cost: Cost| cycles <= cost.cycles && at_most(next, pressure(cost));
        if dest.first.is_some_and(dominated) {
            dest.first = None;
        }
        dest.others.retain(|&cost| !dominated(cost));
        let pressure = if let Some(&id) = self.ids.get(next) {
            id
        } else {
            let id = self.values.len();
            let values = Arc::<[u64]>::from(next);
            self.values.push(Arc::clone(&values));
            let _ = self.ids.insert(values, id);
            id
        };
        dest.push(Cost { cycles, pressure });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::grind_audit::projection::fold_domain;

    // keep: (c) alternatives sharing a host shape keep incomparable cycle and tile costs
    #[test]
    #[expect(
        clippy::panic_in_result_fn,
        reason = "the fixture compares complete feasible sets"
    )]
    fn placement_costs_preserve_exact_feasible_schedules() -> Result<(), ProofDecodeError> {
        let class = |ordinal, live, size| MemoryClass {
            ordinal,
            live,
            height: 0,
            degrees: Vec::new(),
            fields: 0,
            port: None,
            exponents: vec![size],
        };
        let classes = [
            class(0, 1, 2),
            class(0, 2, 0),
            class(1, 1, 2),
            class(1, 2, 0),
        ];
        let cap = PlacementCeiling(vec![(Measure::Area(0), 5)]);
        let axes = [
            vec![(0, None, 0), (1, Some(0), 1), (2, Some(1), 1)],
            vec![(0, None, 0), (1, Some(2), 2), (2, Some(3), 4)],
        ];
        let mut budget = PlacementFronts::new(Some(&cap), &classes, axes.len(), 3)?;
        let (schedules, stats) =
            fold_domain(&axes, 3, 0, &mut budget, |_, key, choice| Ok(key | choice))?;
        assert_eq!(schedules, [(0, 0), (1, 1), (2, 1), (3, 3), (4, 2), (5, 3)]);
        assert_eq!(stats.budget_frontiers, [1, 3, 6]);
        Ok(())
    }
}
