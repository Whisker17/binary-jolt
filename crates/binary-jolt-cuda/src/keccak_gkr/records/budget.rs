//! The Keccak record requests in the shared arena. The port replay declares the immutable
//! history once.
//! Only the planner for a prospective cut applies the population screen.

use super::Header;
use crate::device::schedule::ram::ports::history::{KeccakPartition, KeccakPartitionExt};
use crate::device::{ArenaPlan, PlanError, Shape, TableId};
use crate::keccak_gkr::early::bank_sizes;
use crate::keccak_gkr::{resident::ResidentPlan, LANES, MAX_ARENA_BYTES};

#[cfg(test)]
pub(super) mod tests;

const ALIGN: usize = 256;
const RESERVE: u64 = 256 << 20;

#[derive(Debug, Clone, Copy)]
pub struct Events {
    pub checkpoint: u32,
    pub seed: u32,
    pub first_bind: u32,
    pub last_bind: u32,
    pub opening: u32,
    pub split: u32,
    pub bytecode: u32,
    pub terminals: u32,
    pub last_placed_read: u32,
    pub drain: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct RecordBudget {
    pub(crate) padded: usize,
    pub(crate) native: [usize; 5],
    pub(crate) headers: usize,
    pub(crate) history: [usize; 2],
    pub(crate) banks: [[usize; 2]; 2],
    pub(crate) early: usize,
}

impl RecordBudget {
    /// Control and headers persist through the last read. The GKR peak
    /// already includes A, which holds S12 before seed and after split.
    pub fn peak(&self) -> u64 {
        (self.native.iter().sum::<usize>() + self.headers) as u64
    }

    /// This upper screen uses the full packed arena ends supplied by I for
    /// all phases and variants, including holes and simultaneous leases.
    /// C may restart an unbound candidate. This method never runs on a
    /// bound cut or on the standalone dense stress case.
    pub fn prospective(&self, packed_ends: &[u64], external: u64, available: u64) -> bool {
        let Some(&end) = packed_ends.iter().max() else {
            return false;
        };
        self.padded <= 1 << 23
            && end >= self.peak() + self.history.iter().sum::<usize>() as u64
            && end <= available
            && (MAX_ARENA_BYTES as u64 - RESERVE)
                .checked_sub(external)
                .is_some_and(|limit| end <= limit)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct RecordTables {
    native: [TableId<u8>; 5],
    headers: TableId<u8>,
    early: TableId<u8>,
    budget: RecordBudget,
}

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub struct RecordOffsets {
    // TableId includes both the arena identity and the declaration index.
    // Neither can be inferred from a set of reused native addresses.
    early: TableId<u8>,
    native: [u64; 5],
    native_bytes: [usize; 5],
    headers: u64,
    header_bytes: usize,
    pub(super) banks: [[u64; 2]; 2],
    pub(super) bank_bytes: [[usize; 2]; 2],
    packed_end: u64,
}

impl RecordOffsets {
    pub fn headers(&self) -> u64 {
        self.headers
    }

    pub fn packed_end(&self) -> u64 {
        self.packed_end
    }

    pub(in crate::keccak_gkr) fn regions(&self, base: u64) -> Option<[u64; 5]> {
        if base == 0 || !base.is_multiple_of(ALIGN as u64) {
            return None;
        }
        let _end = base.checked_add(self.packed_end)?;
        Some(self.native.map(|offset| base + offset))
    }

    pub(in crate::keccak_gkr) fn matches_ranges(
        &self,
        regions: [u64; 5],
        native_bytes: [usize; 5],
        header_bytes: usize,
        headers: u64,
    ) -> bool {
        native_bytes == self.native_bytes
            && header_bytes == self.header_bytes
            && self
                .base(regions, (header_bytes != 0).then_some(headers))
                .is_some()
    }

    pub(super) fn base(&self, regions: [u64; 5], headers: Option<u64>) -> Option<u64> {
        let base = regions[4].checked_sub(self.native[4])?;
        if self.regions(base)? != regions
            || headers.is_some_and(|address| base + self.headers != address)
        {
            return None;
        }
        Some(base)
    }
}

#[derive(Debug, Clone, Copy, Eq, PartialEq, thiserror::Error)]
pub enum PlacementError {
    #[error("joint GKR table does not belong to this arena plan")]
    Foreign,
    #[error("joint GKR table has a different length, invalid alignment or invalid end")]
    Range,
    #[error("joint GKR regions overlap before a final read")]
    Overlap,
}

impl RecordTables {
    /// Validate the actual placement, including each first-fit offset. The
    /// offsets are relative to the arena and remain bound to its generation.
    pub fn placement(&self, plan: &ArenaPlan) -> Result<RecordOffsets, PlacementError> {
        let locate = |id: TableId<u8>, len: usize| {
            let slot = plan
                .tables
                .get(id.index)
                .filter(|_| plan.id == id.plan)
                .ok_or(PlacementError::Foreign)?;
            let end = slot
                .offset
                .checked_add(len as u64)
                .ok_or(PlacementError::Range)?;
            if slot.len != len || !slot.offset.is_multiple_of(ALIGN as u64) || end > plan.bytes() {
                return Err(PlacementError::Range);
            }
            Ok(slot.offset..end)
        };
        let headers = locate(self.headers, self.budget.headers)?;
        let early = locate(self.early, self.budget.early)?;
        let mut native = [0; 5];
        let mut ranges = vec![headers.clone()];
        for (i, id) in self.native.iter().enumerate() {
            let region = locate(*id, self.budget.native[i])?;
            if ranges
                .iter()
                .any(|r| !r.is_empty() && r.start < region.end && region.start < r.end)
            {
                return Err(PlacementError::Overlap);
            }
            native[i] = region.start;
            ranges.push(region);
        }
        // First fit may reuse another retired peer instead of W. Only
        // headers, restored A and control remain live during Bytecode.
        if !early.is_empty()
            && [0, 2, 5].into_iter().any(|i| {
                let r = &ranges[i];
                !r.is_empty() && early.start < r.end && r.start < early.end
            })
        {
            return Err(PlacementError::Overlap);
        }
        let mut cursor = early.start;
        let banks = self.budget.banks.map(|pair| {
            pair.map(|bytes| {
                let offset = cursor;
                cursor += bytes as u64;
                offset
            })
        });
        Ok(RecordOffsets {
            early: self.early,
            native,
            native_bytes: self.budget.native,
            headers: headers.start,
            header_bytes: self.budget.headers,
            banks,
            bank_bytes: self.budget.banks,
            packed_end: plan.bytes(),
        })
    }
}

impl ResidentPlan {
    /// Supply the actual hosted wire widths when planning other cycle layouts.
    /// The two banks per partition have 16-byte-aligned inner offsets.
    pub fn record_budget_for(&self, outputs: [usize; 2]) -> Result<RecordBudget, PlanError> {
        let native = self.region_bytes();
        let live = self.corners.map(Option::unwrap_or_default);
        let count = live[0].checked_add(live[1]).ok_or(PlanError::Overflow)?;
        let headers = count
            .checked_mul(size_of::<Header>())
            .and_then(|b| b.checked_next_multiple_of(ALIGN))
            .ok_or(PlanError::Overflow)?;
        let _ = count
            .checked_mul(size_of::<[u64; LANES]>())
            .filter(|&b| b <= native[1])
            .ok_or(PlanError::Overflow)?;
        let mut banks = [[0; 2]; 2];
        let mut early = 0usize;
        let mut history = [0; 2];
        for i in 0..2 {
            if self.corners[i].is_none() {
                continue;
            }
            history[i] = live[i]
                .checked_mul(KeccakPartition::ALL[i].stride() * size_of::<u64>())
                .ok_or(PlanError::Overflow)?;
            banks[i] = bank_sizes(live[i], outputs[i]).ok_or(PlanError::Overflow)?;
            for bank in banks[i] {
                early = early.checked_add(bank).ok_or(PlanError::Overflow)?;
            }
        }
        Ok(RecordBudget {
            padded: self.geometry.shape.n(),
            native,
            headers,
            history,
            banks,
            early,
        })
    }

    /// Declare A continuously through the last placed read. B and the small
    /// tables retire separately. The first hosted bind must follow restoration.
    pub fn declare_records(
        &self,
        arena: &mut Shape,
        e: Events,
        outputs: [usize; 2],
    ) -> Result<RecordTables, PlanError> {
        let ordered = [
            e.checkpoint,
            e.seed,
            e.first_bind,
            e.last_bind,
            e.opening,
            e.split,
            e.bytecode,
            e.terminals,
            e.last_placed_read,
            e.drain,
        ];
        for pair in ordered.windows(2) {
            if pair[0] > pair[1] {
                return Err(PlanError::Lifetime {
                    first: pair[0],
                    last: pair[1],
                });
            }
        }
        if e.split == e.bytecode {
            return Err(PlanError::Lifetime {
                first: e.split.saturating_add(1),
                last: e.bytecode,
            });
        }
        let budget = self.record_budget_for(outputs)?;
        arena.declaring(|arena| {
            let native = self.declare(
                arena,
                [
                    e.seed..=e.split,
                    e.checkpoint..=e.last_placed_read,
                    e.first_bind..=e.last_bind,
                    e.seed..=e.opening,
                    e.checkpoint..=e.drain,
                ],
            )?;
            let headers = arena.table(budget.headers, e.checkpoint..=e.last_placed_read)?;
            let early = arena.table(budget.early, e.bytecode..=e.terminals)?;
            Ok(RecordTables {
                native,
                headers,
                early,
                budget,
            })
        })
    }
}
