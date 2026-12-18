use std::{
    collections::{btree_map::Entry, BTreeMap, BTreeSet},
    error::Error,
};

use binary_jolt_arith::{integer::MOpcode, Configuration, Layout};
use binary_jolt_transcript::LANE_RATE_BYTES;

use super::{planned_native_sources, SparseGeometry, PROLOGUE_TAG};
use crate::{
    bitz::{
        bridge::{
            claims::SourceComposition,
            classes::MEMBERSHIP_SOURCES,
            coverage::{membership_groups, pointer_groups},
            reads::ReadPlan,
        },
        leaves::original_native_sources,
        piop::{IntegerLayout, RecordCounts},
        plan::IntegerClass,
    },
    grinding::{PhaseGroups, PhaseTable, PlanEntry, RoundBatch},
    stages::{
        hosted::HostSchedule, reduce::cycles::columns::PARTIALS,
        spartan::lane::SpartanLaneBatchSumchecks,
    },
    test_utils::grind_audit::BinaryPhase,
};

#[derive(Default)]
struct Realization {
    least_capacity: u64,
    draws: usize,
    members: usize,
    exits: usize,
}

/// Equal merged widths have identical future extensions.
#[derive(Default)]
struct Widths {
    ids: BTreeMap<Vec<usize>, usize>,
    extensions: BTreeMap<(usize, usize), usize>,
    runs: Vec<Vec<usize>>,
}

impl Widths {
    fn intern(&mut self, widths: Vec<usize>) -> usize {
        match self.ids.entry(widths) {
            Entry::Occupied(entry) => *entry.get(),
            Entry::Vacant(entry) => {
                let id = self.runs.len();
                self.runs.push(entry.key().clone());
                let _ = entry.insert(id);
                id
            }
        }
    }

    fn get(&self, id: usize) -> Result<&[usize], Box<dyn Error>> {
        self.runs
            .get(id)
            .map(Vec::as_slice)
            .ok_or_else(|| "unresolved sparse width".into())
    }

    fn extend(&mut self, native: usize, added: usize) -> Result<usize, Box<dyn Error>> {
        if let Some(&id) = self.extensions.get(&(native, added)) {
            return Ok(id);
        }
        let mut widths = self.get(native)?.to_vec();
        HostSchedule::merge_widths(&mut widths, [self.get(added)?])?;
        let id = self.intern(widths);
        let _ = self.extensions.insert((native, added), id);
        Ok(id)
    }
}

fn merge_capacities(mut counts: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    counts.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::new();
    for (lo, hi) in counts {
        if let Some((_, previous_hi)) = merged.last_mut() {
            if lo <= previous_hi.saturating_add(1) {
                *previous_hi = (*previous_hi).max(hi);
                continue;
            }
        }
        merged.push((lo, hi));
    }
    merged
}

fn representative(counts: &RecordCounts) -> Result<IntegerLayout, Box<dyn Error>> {
    let blocks = IntegerLayout::live_blocks(counts)?;
    Ok(IntegerLayout::from_schedule(0, 0, 0, &blocks, &[]))
}

/// Minimum capacity of each reachable aggregate M rank.
pub type SparseRankCosts = BTreeMap<Option<usize>, u64>;

/// Visits each of the two independent windows without storing copies of Outer
/// for every possible M rank. Only rank and occupancy reach the slots window.
pub(crate) fn visit_domain_schedules(
    axes: &[Vec<Option<usize>>; MOpcode::ALL.len()],
    trace: usize,
    auxiliary: &[(usize, usize)],
    mut visit: impl FnMut(RoundBatch, &[BinaryPhase]),
) -> Result<(usize, SparseRankCosts), Box<dyn Error>> {
    let cap = 1u64
        .checked_shl(trace.try_into()?)
        .ok_or("M rank exceeds its count type")?;
    let native = SpartanLaneBatchSumchecks::for_geometry(trace)?.geometry()?;
    let mut widths = Widths::default();
    let base = widths.intern(native.degree_schedule().degrees().collect());
    let mut frontier = BTreeMap::from([((base, 0), Realization::default())]);
    let mut peak = frontier.len();
    let mut capacities = vec![(0u64, 0u64)];
    for (index, (opcode, heights)) in MOpcode::ALL.into_iter().zip(axes).enumerate() {
        let mut next = BTreeMap::new();
        let mut next_counts = Vec::new();
        for &height in heights {
            let count = match height {
                Some(height) => 1u64
                    .checked_shl(height.try_into()?)
                    .ok_or("M capacity exceeds its count type")?,
                None => 0,
            };
            let least = if count <= 1 { count } else { (count >> 1) + 1 };
            next_counts.extend(capacities.iter().filter_map(|&(low, high)| {
                let low = low.checked_add(least)?;
                (low <= cap).then_some((low, high.saturating_add(count).min(cap)))
            }));
            let mut counts = RecordCounts::default();
            *counts.get_mut(index).ok_or("invalid sparse opcode")? = count;
            let layout = representative(&counts)?;
            let decoder = count != 0 && IntegerClass::of_opcode(opcode).descriptor().decoder;
            for decoder_count in [0, 2].into_iter().take(1 + usize::from(decoder)) {
                let geometry = SparseGeometry::new(&layout, decoder_count, None)?;
                let mut local_widths = Vec::new();
                HostSchedule::merge_widths(&mut local_widths, geometry.degrees())?;
                let local = widths.intern(local_widths);
                let exits = geometry
                    .members
                    .iter()
                    .map(|member| member.endpoint.values().len())
                    .sum::<usize>();
                for (&(front, loss), prefix) in &frontier {
                    let used = prefix.least_capacity + least;
                    if used > cap {
                        continue;
                    }
                    let width = widths.extend(front, local)?;
                    let key = (width, loss.max(geometry.prologue_loss()));
                    let state = next.entry(key).or_insert_with(|| Realization {
                        least_capacity: used,
                        ..Realization::default()
                    });
                    // The least cost gives exact reachability for the algebraic
                    // schedule. Inventory maxima may come from different paths.
                    state.least_capacity = state.least_capacity.min(used);
                    state.draws = state
                        .draws
                        .max(prefix.draws + geometry.sparse_coordinates());
                    state.members = state.members.max(prefix.members + geometry.members.len());
                    state.exits = state.exits.max(prefix.exits + exits);
                }
            }
        }
        frontier = next;
        peak = peak.max(frontier.len());
        capacities = merge_capacities(next_counts);
    }

    let f2 = PhaseTable::for_outer(trace)?;
    let point = f2.entries().first().ok_or("missing Outer point")?;
    let empty_layout = representative(&RecordCounts::default())?;
    let mut aux_shapes = BTreeSet::from([(None, 0)]);
    for &(variables, claims) in auxiliary {
        let geometry = SparseGeometry::new(&empty_layout, 0, Some(variables))?;
        let _ = aux_shapes.insert((
            geometry.auxiliary.map(|degrees| widths.intern(degrees)),
            claims,
        ));
    }
    let mut outer = Vec::new();
    for ((front, loss), realization) in frontier {
        for &(aux, claims) in &aux_shapes {
            let host = if let Some(aux) = aux {
                widths.extend(front, aux)?
            } else {
                front
            };
            outer.clear();
            let draws = realization.draws + claims;
            if draws != 0 {
                let tag_blocks = PROLOGUE_TAG.len().div_ceil(LANE_RATE_BYTES);
                outer.push(BinaryPhase::new(
                    loss.max(usize::from(aux.is_some())) as u64,
                    draws,
                    tag_blocks,
                )?);
            }
            let mix = 1 + realization.members + usize::from(aux.is_some());
            let outputs = 3 + realization.exits + usize::from(aux.is_some()) * PARTIALS;
            // Price the mixing separately, but count its draws in the F2 run.
            let joined = BinaryPhase::from_entry(point, mix, 0).ok_or("missing Outer point")?;
            outer.extend([joined, BinaryPhase::new(1, 0, outputs)?]);
            for &degree in widths.get(host)? {
                outer.push(BinaryPhase::round(degree)?);
            }
            visit(RoundBatch::Outer, &outer);
        }
    }

    let mut ranks = BTreeMap::new();
    for (low, high) in capacities {
        if low == 0 {
            let _ = ranks.insert(None, 0);
        }
        if high != 0 {
            let rank = |count: u64| count.saturating_sub(1).bit_width() as usize;
            for rank in rank(low.max(1))..=rank(high) {
                let floor = rank.checked_sub(1).map_or(1, |shift| 1 + (1 << shift));
                let least = low.max(floor);
                let entry = ranks.entry(Some(rank)).or_insert(least);
                *entry = (*entry).min(least);
            }
        }
    }
    for &rank in ranks.keys() {
        let membership = rank
            .map(|rank| group_phase(membership_groups(rank), 0, 0))
            .transpose()?;
        visit(RoundBatch::Slots, membership.as_slice());
    }
    Ok((peak, ranks))
}

fn group_phase(
    phase: PhaseGroups,
    extra_draws: usize,
    absorbed: usize,
) -> Result<BinaryPhase, Box<dyn Error>> {
    let entry = PlanEntry::priced(Some(phase.site), phase.groups)?;
    BinaryPhase::from_entry(&entry, extra_draws, absorbed).ok_or_else(|| "expected phase".into())
}

/// The bridge reads the live opcode sources, M's rank and its pointer digits.
/// The original and sparse compilers each emit
/// the same source identities at every capacity of an occupied opcode.
pub(crate) fn bridge_schedules(
    occupied: [bool; MOpcode::ALL.len()],
    log_records: usize,
    widths: &[u32],
) -> Result<[BinaryPhase; 3], Box<dyn Error>> {
    let counts = occupied.map(u64::from);
    let layout = representative(&counts)?;
    let sparse = planned_native_sources(&layout)?;
    let original = MOpcode::ALL
        .into_iter()
        .zip(occupied)
        .filter(|&(_, live)| live)
        .flat_map(|(opcode, _)| original_native_sources(opcode));
    let sources = original
        .chain(sparse.into_iter().map(|(_, source)| source))
        .chain(MEMBERSHIP_SOURCES);
    let bridge = SourceComposition::of(sources);
    // Inc and position reads have fixed widths in the native layout.
    let native = Layout::new(1, Configuration::RV64I.min_log_ram(), 0)?;
    let reads = ReadPlan::new(bridge.sources().iter().copied(), &native)?.len();
    Ok([
        BinaryPhase::new(1, bridge.gather_draws(), 0)?,
        // Slot routing draws the native coefficient and one for the entire gather.
        BinaryPhase::new(1, 2, 0)?,
        // Column-read coefficients immediately follow the certificate draws.
        group_phase(
            pointer_groups(log_records, widths, bridge.sources().len()),
            reads,
            1 + bridge.sources().len() + reads,
        )?,
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    // keep: (b) the domain's rank-26 certificate checks the table's five bits
    #[test]
    #[expect(
        clippy::panic_in_result_fn,
        reason = "the test asserts the exact phase price"
    )]
    fn domain_pointer_certificate_uses_its_checked_price() -> Result<(), Box<dyn Error>> {
        let [_, _, certificate] = bridge_schedules([true; MOpcode::ALL.len()], 26, &[7, 7, 6, 6])?;
        assert_eq!((certificate.loss, certificate.bits), (29, 5));
        assert!(certificate.absorbed_blocks > 0 && certificate.squeezed_blocks > 0);
        Ok(())
    }
}
