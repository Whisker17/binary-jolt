//! Project one equality tensor per tile, shared across all words at its point.

use super::{failure, BitFolds, CycleScale, PushedRead, SharedPoints, SourceIndex};
use binary_jolt_verifier::bitz::bridge::claims::SourceGather;
use binary_jolt_verifier::bitz::bridge::classes::Membership;
use jolt_field::{Zero, F128};
use jolt_poly::{PointRef, TensorEqTable};
use jolt_verifier::VerifierError;
use std::collections::BTreeMap;
use std::sync::Arc;

pub(super) struct RankWindow {
    pub(super) start: usize,
    pub(super) rank: TensorEqTable<F128>,
    pub(super) coefficients: Vec<F128>,
}

pub(super) struct SharedRanks {
    pub(super) live: usize,
    pub(super) windows: Vec<RankWindow>,
    prefix: bool,
}

impl SharedRanks {
    fn window_index(&self, record: usize) -> usize {
        let end = if self.prefix {
            // The highest bit where record < live selects its prefix window.
            (self.live >> (record ^ self.live).ilog2()).count_ones() as usize
        } else {
            self.windows
                .partition_point(|window| window.start <= record)
        };
        end - 1
    }

    pub(super) fn window(&self, record: usize) -> &RankWindow {
        &self.windows[self.window_index(record)]
    }
}

pub(super) type RankGroup = (Vec<usize>, Arc<SharedRanks>);

/// The two membership columns use prefix windows at the membership point.
/// The other binary columns share one product point over instruction tiles.
pub(super) fn groups(
    shared: SharedPoints,
    gathers: &[SourceGather],
    wire: &SourceIndex,
    live: usize,
    bits: &[F128],
) -> Result<Vec<RankGroup>, VerifierError> {
    let Some(pair) = Membership::folded(gathers, wire, live, bits)? else {
        return Ok(Vec::new());
    };
    let windows = pair
        .windows
        .into_iter()
        .map(|window| RankWindow {
            start: window.start,
            rank: TensorEqTable::new(&PointRef::low_to_high(window.point)),
            coefficients: window.coefficients.to_vec(),
        })
        .collect();
    let membership = (
        pair.gathers.to_vec(),
        Arc::new(SharedRanks {
            live,
            windows,
            prefix: true,
        }),
    );
    if matches!(shared, SharedPoints::Membership) {
        return Ok(vec![membership]);
    }
    let slots = (0..gathers.len())
        .filter(|i| !pair.gathers.contains(i))
        .collect::<Vec<_>>();
    let mut tiles = BTreeMap::new();
    let mut folded = BitFolds::default();
    for (slot, &gather) in slots.iter().enumerate() {
        for tensor in gathers[gather].omega.table_tensors() {
            let (point, coefficients) = tiles
                .entry(tensor.start())
                .or_insert_with(|| (tensor.point(), vec![F128::default(); slots.len()]));
            if *point != tensor.point() || tensor.low_log() != 0 {
                return Err(failure("inconsistent binary product point"));
            }
            coefficients[slot] += folded.rank(tensor, bits)?;
        }
    }
    let mut next = 0;
    let mut windows = Vec::with_capacity(tiles.len());
    for (start, (point, coefficients)) in tiles {
        if start != next {
            return Err(failure("nonconsecutive binary tiles"));
        }
        let rank = TensorEqTable::new(&PointRef::low_to_high(point));
        next += rank.len();
        windows.push(RankWindow {
            start,
            rank,
            coefficients,
        });
    }
    if next != live {
        return Err(failure("binary tiles disagree with live count"));
    }
    let product = (
        slots,
        Arc::new(SharedRanks {
            live,
            windows,
            prefix: false,
        }),
    );
    Ok(vec![membership, product])
}

/// The scaled terms of one rank point, grouped by window and filtered
/// before the cycle walk. Endpoint reads still use the unscaled coefficients.
pub(super) struct ScaledRanks<'a> {
    shared: &'a SharedRanks,
    active: Vec<Vec<(usize, F128)>>,
}

impl<'a> ScaledRanks<'a> {
    pub(super) fn new(
        (slots, shared): &'a RankGroup,
        scales: &[Option<CycleScale>],
        columns: &[Option<usize>],
    ) -> Option<Self> {
        let terms = slots
            .iter()
            .enumerate()
            .filter_map(|(slot, &gather)| {
                let scale = scales[gather].as_ref()?;
                Some((slot, columns[scale.source]?, scale.alpha))
            })
            .collect::<Vec<_>>();
        if terms.is_empty() {
            return None;
        }
        let active = shared
            .windows
            .iter()
            .map(|window| {
                terms
                    .iter()
                    .filter_map(|&(slot, column, alpha)| {
                        let coefficient = window.coefficients[slot];
                        if coefficient.is_zero() || alpha.is_zero() {
                            return None;
                        }
                        Some((column, coefficient * alpha))
                    })
                    .collect()
            })
            .collect();
        Some(Self { shared, active })
    }

    pub(super) fn accumulate(&self, record: usize, sums: &mut [F128]) {
        let index = self.shared.window_index(record);
        let terms = &self.active[index];
        if terms.is_empty() {
            return;
        }
        let window = &self.shared.windows[index];
        let weight = window.rank.evaluate_index(record - window.start);
        for &(column, coefficient) in terms {
            sums[column] += coefficient * weight;
        }
    }
}

type RankedReads<'a> = (&'a SharedRanks, Vec<(usize, usize)>);

pub(super) fn reads_by_point(reads: &[PushedRead]) -> Vec<RankedReads<'_>> {
    let mut groups = Vec::<RankedReads<'_>>::new();
    for (i, read) in reads.iter().enumerate() {
        let Some(rank) = &read.factored else {
            continue;
        };
        let item = (i, rank.slot);
        if let Some((_, terms)) = groups
            .iter_mut()
            .find(|(r, _)| std::ptr::eq(*r, rank.ranks.as_ref()))
        {
            terms.push(item);
        } else {
            groups.push((&rank.ranks, vec![item]));
        }
    }
    groups
}
