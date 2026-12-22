use binary_jolt_verifier::program::ProgramMode;
use thiserror::Error;

use super::{h, milli_log2, solve, Bound, COMMITTED_KAPPA_MILLI, PUBLIC_KAPPA_MILLI};
use crate::{
    exact::Dyadic,
    phases::{Phase, Site},
};

const CEILING_PRECISION: u64 = 148;
const MAX_VERIFIER_QUERIES: u64 = 1 << 50;

/// Query and phase bounds from the same ordered schedule as the phase errors.
/// The duplex block counts must include partial boundary blocks. Other queries
/// cover work outside the duplex, including verification trials and digests.
#[derive(Clone, Copy, Debug, Default)]
pub struct CellInventory {
    pub absorbed_blocks: u64,
    pub squeezed_blocks: u64,
    pub max_phase_blocks: u64,
    pub other_queries: u64,
}

impl CellInventory {
    #[cfg(feature = "test-utils")]
    pub(crate) const LIMITS: Self = Self {
        absorbed_blocks: MAX_VERIFIER_QUERIES,
        squeezed_blocks: MAX_VERIFIER_QUERIES,
        max_phase_blocks: MAX_VERIFIER_QUERIES,
        other_queries: MAX_VERIFIER_QUERIES,
    };

    fn then(self, next: Self) -> Option<Self> {
        Some(Self {
            absorbed_blocks: self.absorbed_blocks.checked_add(next.absorbed_blocks)?,
            squeezed_blocks: self.squeezed_blocks.checked_add(next.squeezed_blocks)?,
            max_phase_blocks: self.max_phase_blocks.max(next.max_phase_blocks),
            other_queries: self.other_queries.checked_add(next.other_queries)?,
        })
    }

    fn widen(self, other: Self) -> Self {
        Self {
            absorbed_blocks: self.absorbed_blocks.max(other.absorbed_blocks),
            squeezed_blocks: self.squeezed_blocks.max(other.squeezed_blocks),
            max_phase_blocks: self.max_phase_blocks.max(other.max_phase_blocks),
            other_queries: self.other_queries.max(other.other_queries),
        }
    }

    // As in the continuation ledger, the total covers squeezes across merged windows.
    fn average_budget(self, bound: &Bound, queries: u64) -> Option<Dyadic> {
        solve(bound, queries, self.squeezed_blocks, true).map(|(q, _, _)| q)
    }

    fn query_bound(self, limits: Self) -> Option<u64> {
        if self.absorbed_blocks > limits.absorbed_blocks
            || self.squeezed_blocks > limits.squeezed_blocks
            || self.max_phase_blocks > limits.max_phase_blocks
            || self.other_queries > limits.other_queries
        {
            return None;
        }
        self.absorbed_blocks
            .checked_add(self.squeezed_blocks)?
            .checked_add(self.other_queries)
            .filter(|&v| v <= MAX_VERIFIER_QUERIES)
    }
}

#[derive(Clone, Debug)]
pub struct SegmentEnvelope {
    pub(crate) bound: Bound,
    pub(crate) inventory: CellInventory,
}

impl SegmentEnvelope {
    #[cfg(feature = "test-utils")]
    pub(crate) fn from_bound(bound: Bound, inventory: CellInventory) -> Result<Self, CellError> {
        if bound.eta > h() {
            return Err(CellError::H2(Site::Exported(0)));
        }
        Ok(Self { bound, inventory })
    }

    pub(crate) fn then(&self, next: &Self) -> Result<Self, CellError> {
        Ok(Self {
            bound: self.bound.then(&next.bound),
            inventory: self.inventory.then(next.inventory).ok_or(CellError::H4)?,
        })
    }

    /// Covers an ordered sequence of whole phases. H2 uses each phase's own
    /// grind, because subsequent phases can reduce only the H3 bound.
    pub fn from_phases(phases: &[Phase], inventory: CellInventory) -> Result<Self, CellError> {
        for phase in phases {
            if !phase.error.filtered_within_target(phase.bits) {
                return Err(CellError::H2(phase.site));
            }
        }
        Ok(Self {
            bound: Bound::of_phases(phases),
            inventory,
        })
    }

    /// Covers all realizations of one segment. Its minimum grind is the
    /// weakest suffix filter that the preceding segments can rely on.
    pub fn envelope(realizations: impl IntoIterator<Item = Self>) -> Result<Self, CellError> {
        let mut realizations = realizations.into_iter();
        let mut envelope = realizations.next().ok_or(CellError::MissingCoverage)?;
        for other in realizations {
            envelope.bound.enclose(&other.bound);
            envelope.inventory = envelope.inventory.widen(other.inventory);
        }
        Ok(envelope)
    }
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum CellError {
    #[error("no covered realization")]
    MissingCoverage,
    #[error("H2: {0} exceeds the per-phase error bound")]
    H2(Site),
    #[error("H4: the resource or verifier-query bound exceeds its ceiling")]
    H4,
    #[error("the cell is below the {required} milli-bit floor (measured {measured:?})")]
    Floor {
        required: u64,
        measured: Option<u64>,
    },
}

#[derive(Debug)]
pub struct CellBound {
    pub f_star: Dyadic,
    pub verifier_queries: u64,
    pub kappa_milli: u64,
}

/// Checks every supplied skeleton. Each skeleton must supply the envelopes
/// of its segments in transcript order, with boundaries between whole phases.
pub fn certify_cell(
    mode: ProgramMode,
    skeletons: &[Vec<SegmentEnvelope>],
    limits: CellInventory,
) -> Result<CellBound, CellError> {
    if skeletons.is_empty() {
        return Err(CellError::MissingCoverage);
    }
    let mut bound = Bound::empty();
    let mut inventory = CellInventory::default();
    for segments in skeletons {
        let (first, rest) = segments.split_first().ok_or(CellError::MissingCoverage)?;
        let composed = rest
            .iter()
            .try_fold(first.clone(), |prefix, segment| prefix.then(segment))?;
        bound.widen(&composed.bound);
        inventory = inventory.widen(composed.inventory);
    }
    let v = inventory.query_bound(limits).ok_or(CellError::H4)?;
    let f_star = bound.fv.ceil_at(CEILING_PRECISION);
    let required = floor(mode);
    bound.eta = h();
    bound.fv = f_star.clone();
    let measured = inventory.average_budget(&bound, v).as_ref().map(milli_log2);
    let kappa_milli = measured
        .filter(|&milli| milli >= required)
        .ok_or(CellError::Floor { required, measured })?;
    Ok(CellBound {
        f_star,
        verifier_queries: v,
        kappa_milli,
    })
}

pub(crate) fn floor(mode: ProgramMode) -> u64 {
    match mode {
        ProgramMode::Public => PUBLIC_KAPPA_MILLI,
        ProgramMode::Committed => COMMITTED_KAPPA_MILLI,
    }
}

#[cfg(test)]
mod tests;
