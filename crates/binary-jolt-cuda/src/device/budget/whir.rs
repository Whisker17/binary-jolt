use std::mem::size_of;
use std::sync::Arc;

use binary_jolt_pcs::backend::CheckedCommitShape;
use binary_jolt_verifier::bitz::auxiliary::AuxSource;
use binary_jolt_verifier::statement::FamilyDescriptor;
use binary_jolt_verifier::whir::merkle::Digest;
use jolt_field::F128;

use super::{Refusal, Shape, EXPAND};
use crate::device::whir::{self, AuxiliaryWhir, OpeningPlan};

/// The device and pinned host extents of one checked WHIR commit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct WhirExtents {
    pub(super) statics: Option<StaticExtents>,
    pub(super) log_rows: usize,
    pub(super) codeword: u64,
    pub(super) tree: u64,
    /// Largest leaf output over the complete chain.
    pub(super) open: u64,
    /// The "WHIR open" region for queries and resident folds.
    pub(super) open_region: u64,
    pub(super) commit_samples: u64,
    pub(super) readback_bytes: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct StaticExtents {
    pub(super) rows: u64,
    pub(super) tree: u64,
    pub(super) codeword: u64,
    pub(super) open: u64,
    pub(super) groups: u64,
    pub(super) replies: usize,
}

impl StaticExtents {
    fn max(self, other: Self) -> Self {
        Self {
            rows: self.rows.max(other.rows),
            tree: self.tree.max(other.tree),
            codeword: self.codeword.max(other.codeword),
            open: self.open.max(other.open),
            groups: self.groups.max(other.groups),
            replies: self.replies.max(other.replies),
        }
    }
}

impl WhirExtents {
    pub(super) fn record(
        commit: &CheckedCommitShape,
        openings: &mut Vec<Arc<OpeningPlan>>,
    ) -> Result<Self, Refusal> {
        let bytes = |count: usize, width: usize| {
            count
                .checked_mul(width)
                .and_then(|bytes| u64::try_from(bytes).ok())
                .ok_or(Refusal::Overflow)
        };
        let plan = commit.plan();
        let opening = if let Some(opening) = openings.iter().find(|opening| opening.matches(commit))
        {
            Arc::clone(opening)
        } else {
            let opening = Arc::new(OpeningPlan::new(commit).map_err(|_| Refusal::Overflow)?);
            openings.push(Arc::clone(&opening));
            opening
        };
        let statics = opening
            .static_shape(commit)
            .map_err(|_| Refusal::Overflow)?
            .map(|shape| {
                let static_extents = Self::record(&shape, openings)?;
                Ok::<_, Refusal>(StaticExtents {
                    rows: 32_u64
                        .checked_shl(
                            static_extents
                                .log_rows
                                .try_into()
                                .map_err(|_| Refusal::Overflow)?,
                        )
                        .ok_or(Refusal::Overflow)?,
                    tree: static_extents.tree,
                    codeword: static_extents.codeword,
                    open: static_extents.open_region,
                    groups: static_extents.open,
                    replies: static_extents.readback_bytes,
                })
            })
            .transpose()?;
        Ok(Self {
            statics,
            log_rows: plan.geometry().log_rows,
            codeword: bytes(commit.codeword_len(), size_of::<F128>())?,
            tree: bytes(commit.node_count(), size_of::<Digest>())?,
            open: opening.groups(),
            open_region: opening.open_bytes(commit).map_err(|_| Refusal::Overflow)?,
            commit_samples: whir::commit_sample_bytes(commit).ok_or(Refusal::Overflow)?,
            readback_bytes: usize::try_from(opening.replies()).map_err(|_| Refusal::Overflow)?,
        })
    }

    pub(super) fn max(self, other: Self) -> Self {
        Self {
            statics: match (self.statics, other.statics) {
                (Some(a), Some(b)) => Some(a.max(b)),
                (a, b) => a.or(b),
            },
            log_rows: self.log_rows.max(other.log_rows),
            codeword: self.codeword.max(other.codeword),
            tree: self.tree.max(other.tree),
            open: self.open.max(other.open),
            open_region: self.open_region.max(other.open_region),
            commit_samples: self.commit_samples.max(other.commit_samples),
            readback_bytes: self.readback_bytes.max(other.readback_bytes),
        }
    }
}

impl Shape {
    /// Declares the shape's WHIR trace commit. The plan then reserves its
    /// codeword, level-0 Merkle tree and queries across the selected chain. Without
    /// a commit, [`fits`](super::fits) gives those three regions (the codeword, the level-0
    /// tree and the opening lane groups) zero bytes. It still places the
    /// estimated `WHIR open` region of `79 * 2^log_t` bytes at OPEN. A
    /// declared commit replaces that estimate with its checked opening layout.
    pub fn commit(&mut self, commit: &CheckedCommitShape) -> Result<(), Refusal> {
        let extents = WhirExtents::record(commit, &mut self.whir_openings)?;
        self.declare_whir_schedule()?;
        self.whir = Some(extents);
        self.trace_log_rows.clear();
        Ok(())
    }

    /// Reserves shared WHIR regions for sequential trace commits in one stream.
    /// The shape's sheet count must match the largest committed row count.
    pub fn commit_shapes(&mut self, commits: &[CheckedCommitShape]) -> Result<(), Refusal> {
        let (first, rest) = commits.split_first().ok_or(Refusal::CommitRows)?;
        let mut extents = WhirExtents::record(first, &mut self.whir_openings)?;
        let mut log_rows = vec![extents.log_rows];
        for commit in rest {
            let other = WhirExtents::record(commit, &mut self.whir_openings)?;
            if !log_rows.contains(&other.log_rows) {
                log_rows.push(other.log_rows);
            }
            extents = extents.max(other);
        }
        if log_rows.iter().any(|&rows| rows < self.log_t as usize) {
            return Err(Refusal::CommitRows);
        }
        self.declare_whir_schedule()?;
        self.whir = Some(extents);
        self.trace_log_rows = log_rows;
        Ok(())
    }

    pub(crate) fn declare_whir_schedule(&mut self) -> Result<(), Refusal> {
        if self.tables.whir_schedule.is_none() {
            self.tables.whir_schedule =
                Some(whir::declare_schedule(self).map_err(|_| Refusal::Overflow)?);
        }
        Ok(())
    }

    /// Declares one auxiliary slot sized for the source's canonical WHIR schedule.
    /// Its regions stay disjoint from every stage so either oracle can open first.
    #[cfg(test)]
    pub(crate) fn auxiliary_whir(&mut self, source: &AuxSource) -> Result<AuxiliaryWhir, Refusal> {
        if self.continuation_auxiliary.is_some() || !self.continuation_cuts.is_empty() {
            return Err(Refusal::AuxiliaryWhirDeclared);
        }
        self.declare_auxiliary_whir(source)
    }

    /// Declares one slot that each of the stream's auxiliary sources can use in turn.
    #[cfg(test)]
    pub(crate) fn auxiliary_whir_sources(&mut self, sources: &[AuxSource]) -> Result<(), Refusal> {
        if let Some((first, rest)) = sources.split_first() {
            if self.continuation_auxiliary.is_some() || !self.continuation_cuts.is_empty() {
                return Err(Refusal::AuxiliaryWhirDeclared);
            }
            let _ = self.declare_auxiliary_slots(first, rest)?;
        }
        Ok(())
    }

    pub(crate) fn declare_auxiliary_whir(
        &mut self,
        source: &AuxSource,
    ) -> Result<AuxiliaryWhir, Refusal> {
        if let Some((capacity, rows)) = self.continuation_auxiliary {
            let commit = whir::auxiliary_shape(source)?;
            let extents = WhirExtents::record(&commit, &mut self.whir_openings)?;
            if capacity.max(extents) != capacity {
                return Err(Refusal::AuxiliaryWhirShape);
            }
            return Ok(AuxiliaryWhir::new(source, commit, rows));
        }
        self.declare_auxiliary_slots(source, &[])
    }

    fn declare_auxiliary_slots(
        &mut self,
        source: &AuxSource,
        others: &[AuxSource],
    ) -> Result<AuxiliaryWhir, Refusal> {
        if self.auxiliary_whir.is_some() {
            return Err(Refusal::AuxiliaryWhirDeclared);
        }
        let commit = whir::auxiliary_shape(source)?;
        let mut extents = WhirExtents::record(&commit, &mut self.whir_openings)?;
        let mut commits = Vec::with_capacity(others.len());
        for source in others {
            let commit = whir::auxiliary_shape(source)?;
            extents = extents.max(WhirExtents::record(&commit, &mut self.whir_openings)?);
            commits.push((source, commit));
        }
        self.declare_whir_schedule()?;
        let rows = 1_usize
            .checked_shl(extents.log_rows.try_into().map_err(|_| Refusal::Overflow)?)
            .ok_or(Refusal::Overflow)?;
        let rows = self
            .table(rows, EXPAND..=u32::MAX)
            .map_err(|_| Refusal::Overflow)?;
        let auxiliary = AuxiliaryWhir::new(source, commit, rows);
        let slots = std::iter::once(auxiliary.clone())
            .chain(
                commits
                    .into_iter()
                    .map(|(source, commit)| AuxiliaryWhir::new(source, commit, rows)),
            )
            .collect();
        self.auxiliary_whir = Some((extents, slots));
        Ok(auxiliary)
    }

    pub(crate) fn auxiliary_slots(&self) -> Option<&[AuxiliaryWhir]> {
        self.auxiliary_whir
            .as_ref()
            .map(|(_, slots)| slots.as_slice())
    }

    /// Whether this shape reserves an auxiliary WHIR slot admitting `source`
    /// for `families` (either single-cut `auxiliary_whir`, per-cut `bitz`
    /// auxiliary slot, or `continuation_auxiliary` capacity).
    pub(crate) fn admits_auxiliary(&self, families: &FamilyDescriptor, source: &AuxSource) -> bool {
        if let Some(slots) = self.auxiliary_slots() {
            return slots.iter().any(|slot| slot.matches_source(source));
        }
        if let Some(slot) = self
            .bitz_layouts_for(families)
            .and_then(|layouts| layouts.auxiliary_whir())
        {
            return slot.matches_source(source);
        }
        if let Some((capacity, _)) = self.continuation_auxiliary {
            let Ok(commit) = whir::auxiliary_shape(source) else {
                return false;
            };
            let mut scratch = self.whir_openings.clone();
            return WhirExtents::record(&commit, &mut scratch)
                .is_ok_and(|extents| capacity.max(extents) == capacity);
        }
        false
    }

    /// Whether this shape declared auxiliary WHIR storage specifically for `families`.
    pub(crate) fn expects_auxiliary(&self, families: &FamilyDescriptor) -> bool {
        self.auxiliary_slots().is_some()
            || self
                .bitz_layouts_for(families)
                .and_then(|layouts| layouts.auxiliary_whir())
                .is_some()
    }

    pub(super) fn auxiliary_extents(&self) -> Option<WhirExtents> {
        self.continuation_auxiliary
            .map(|(extents, _)| extents)
            .or_else(|| self.auxiliary_whir.as_ref().map(|(extents, _)| *extents))
    }
}
