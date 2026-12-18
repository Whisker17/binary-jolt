//! Proof of work before front-end challenges, as specified in
//! `docs/book/src/07-soundness.md`: the grinding primitive, the front-end
//! sites and the phase table.
//! The layout owns aggregate wire order. Native round nonces belong to upstream
//! sumcheck proofs. This module owns the phase table: every squeeze phase
//! outside the rounds, with its challenge groups and its grind. The two native
//! sites and, with a present family, the positive family phases grind.

use crate::{
    continuation::Role,
    error::ProofDecodeError,
    hosting::Hosting,
    proof::{geometry_for_role, Schedule},
    stages::spartan::lane::LANE_ROW_VARIABLES,
};
use binary_jolt_arith::{Layout, LOG_SHEET_COLUMNS};
#[cfg(test)]
use binary_jolt_transcript::sumcheck::BinaryDegreeSchedule;
use core::fmt::{Debug, Formatter, Result as FmtResult};
use jolt_field::F128;
use jolt_sumcheck::BatchPrelude;
use jolt_transcript::{ChallengeSetSize, FieldTranscript, VerificationError};
use std::borrow::Cow;

mod coverage;
pub mod phase;
pub mod policy;
mod vector;
pub use binary_jolt_keccak::nonce::{GrindBits, MAX_GRINDING_BITS};
pub use binary_jolt_keccak::Phase as KeccakPhase;
pub use coverage::{BitzSite, Coordinates, PhasePrice, PricedRow, RealizedPrice, RowSite};
/// One coefficient per register port, and one more per high half with Xgf128.
pub(crate) const fn register_read_coefficients(pair: bool) -> usize {
    if pair {
        6
    } else {
        3
    }
}
pub use phase::{ChallengeGroup, GroupKind, PhaseGroups, PhaseSite, RelationSet};
#[cfg(any(test, feature = "prover"))]
pub use vector::VectorProver;
pub use vector::{
    GrindingError, PhaseDraws, PhaseNonces, PlannedPhase, Reading, StreamPhases, VectorChallenges,
    VectorVerifier,
};

/// Prices a sumcheck round of degree `loss` over F128 within the binary
/// proof's nonce cap. Phases use [`phase::price`], which agrees with it.
pub const fn phase_bits(loss: u64) -> Result<Option<GrindBits>, ProofDecodeError> {
    // F128 has 2^128 challenges and SECURITY_BITS is 128, so grind_bits_for_loss
    // requires 2^bits >= loss. The width of loss - 1 is ceil(log2(loss)).
    let bits = loss.saturating_sub(1).bit_width();
    if bits == 0 {
        return Ok(None);
    }
    match GrindBits::new(bits) {
        Some(bits) => Ok(Some(bits)),
        None => Err(ProofDecodeError::GrindingDifficulty { bits }),
    }
}

/// A WHIR site uses its admitted schedule difficulty and the native duplex check.
pub fn check<T: FieldTranscript<F128>>(
    transcript: &mut T,
    bits: GrindBits,
    nonce: u32,
) -> Result<(), VerificationError> {
    transcript.check_public_grind(u32::from(bits.get()), Some(u64::from(nonce)))
}

/// A phase is one transition; a round entry consumes one transition per round.
/// `first` is the batch nonce index of the entry's first round.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlanEntry {
    /// A squeeze phase outside the rounds. `site` is the [`VectorChallenges`]
    /// site that grinds for it; a phase whose stage meets no cursor yet has
    /// none and grinds nothing.
    Phase {
        site: Option<PhaseSite>,
        groups: Vec<ChallengeGroup>,
        bits: Option<GrindBits>,
        /// The next stage's draws within this same squeeze run.
        tail: Option<(PhaseSite, Vec<ChallengeGroup>)>,
    },
    Rounds {
        batch: RoundBatch,
        first: usize,
        count: usize,
        degree: usize,
        bits: Option<GrindBits>,
    },
}

pub type PhysicalPhase<'a> = (
    Option<PhaseSite>,
    Cow<'a, [ChallengeGroup]>,
    Option<GrindBits>,
);

impl PlanEntry {
    /// A phase priced by the loss rule over its groups.
    pub(crate) fn priced(
        site: Option<PhaseSite>,
        groups: Vec<ChallengeGroup>,
    ) -> Result<Self, ProofDecodeError> {
        // Even a singleton must separate its coefficients from a preceding gather.
        let minimum = if site == Some(PhaseSite::BinaryGather) {
            2
        } else {
            1
        };
        let bits = phase::price(
            phase::loss(&groups).max(minimum),
            ChallengeSetSize::power_of_two(128),
        )?;
        Ok(Self::Phase {
            site,
            groups,
            bits,
            tail: None,
        })
    }

    fn binary_gathers(
        rounds: impl Iterator<Item = usize>,
        straddle: bool,
    ) -> impl Iterator<Item = Result<Self, ProofDecodeError>> {
        let mut products = rounds.peekable();
        std::iter::from_fn(move || {
            let m = products.next()?;
            let phase = PhaseGroups::binary_gather(m, !straddle && products.peek().is_none());
            Some(Self::priced(Some(phase.site), phase.groups))
        })
    }

    fn append_tail(
        &mut self,
        next_phase: PhaseSite,
        next_groups: Vec<ChallengeGroup>,
    ) -> Result<(), ProofDecodeError> {
        let Self::Phase {
            groups, bits, tail, ..
        } = self
        else {
            return Err(ProofDecodeError::ProofShape);
        };
        let loss = phase::loss(groups).max(phase::loss(&next_groups));
        if phase::price(loss, ChallengeSetSize::power_of_two(128))? != *bits {
            return Err(ProofDecodeError::ProofShape);
        }
        *tail = Some((next_phase, next_groups));
        Ok(())
    }

    fn integer(hosting: &Hosting, site: PhaseSite) -> Result<Option<Self>, ProofDecodeError> {
        hosting
            .integer_phase(site)
            .map(|phase| Self::priced(Some(site), phase.groups.clone()))
            .transpose()
    }

    pub(crate) fn physical_phase(&self) -> Option<PhysicalPhase<'_>> {
        let Self::Phase {
            site,
            groups,
            bits,
            tail,
        } = self
        else {
            return None;
        };
        let groups = if let Some((_, continuation)) = tail {
            let mut joined = groups.clone();
            phase::append_disjoint(&mut joined, continuation.clone());
            Cow::Owned(joined)
        } else {
            Cow::Borrowed(groups.as_slice())
        };
        Some((*site, groups, *bits))
    }

    /// One group entering one relation.
    fn group(kind: GroupKind) -> Vec<ChallengeGroup> {
        vec![ChallengeGroup {
            kind,
            relations: RelationSet::of(0),
        }]
    }
}

/// Every squeeze phase and round of the front end, in transcript order.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct PhaseTable {
    entries: Vec<PlanEntry>,
    priced_rows: Vec<PricedRow>,
}

impl Debug for PhaseTable {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        let mut table = f.debug_struct("PhaseTable");
        let table = table.field("entries", &self.entries);
        if self.priced_rows.is_empty() {
            table.finish()
        } else {
            table.field("priced_rows", &self.priced_rows).finish()
        }
    }
}

impl PhaseTable {
    /// Prices a standalone stage's phase groups with the statement table's loss rule.
    pub fn for_phases(
        phases: impl IntoIterator<Item = PhaseGroups>,
    ) -> Result<Self, ProofDecodeError> {
        let entries = phases
            .into_iter()
            .map(|phase| PlanEntry::priced(Some(phase.site), phase.groups))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            entries,
            priced_rows: Vec::new(),
        })
    }

    /// The partial plan for a standalone outer batch at the supplied trace exponent.
    pub fn for_outer(log_T: usize) -> Result<Self, ProofDecodeError> {
        let mut phase = PhaseGroups::new(PhaseSite::F2);
        phase.push(
            GroupKind::Point {
                len: LANE_ROW_VARIABLES + log_T,
            },
            0,
        );
        Self::for_phases([phase])
    }

    /// Derives all difficulties from the generated batch geometry and the vector lengths.
    /// A public program (`m` absent) has no batch `memory.image` and no static column draws.
    pub fn new(t: usize, b: usize, a: usize, m: Option<usize>) -> Result<Self, ProofDecodeError> {
        let layout = Layout::new(b, a, 0).map_err(|_| ProofDecodeError::Dimensions)?;
        Self::for_layout(t, &layout, m)
    }

    pub(crate) fn for_layout(
        t: usize,
        layout: &Layout,
        m: Option<usize>,
    ) -> Result<Self, ProofDecodeError> {
        Self::for_role(t, layout, m, Role::Single)
    }

    /// The native table: `tau` of `spartan.outer`, `τ_out` unless the role
    /// has an output snapshot, the column points and every batch's per-round degrees.
    fn native(
        t: usize,
        layout: &Layout,
        committed: bool,
        role: Role,
        schedule: &Schedule,
    ) -> Result<Self, ProofDecodeError> {
        let point = |site: PhaseSite, len: usize| {
            PlanEntry::priced(Some(site), PlanEntry::group(GroupKind::Point { len }))
        };
        let rounds = Self::native_runs;
        let columns = PlanEntry::priced(
            None,
            PlanEntry::group(GroupKind::ColumnPoint {
                len: LOG_SHEET_COLUMNS,
            }),
        )?;
        let mut entries = vec![point(PhaseSite::F2, LANE_ROW_VARIABLES + t)?];
        entries.extend(rounds(RoundBatch::Outer, &schedule.spartan_outer)?);
        entries.extend(rounds(RoundBatch::Slots, &schedule.router_slots)?);
        entries.extend(rounds(RoundBatch::Cycles, &schedule.router_cycles)?);
        entries.extend(Self::output_phase(layout, role)?);
        entries.extend(rounds(RoundBatch::Read, &schedule.memory_read)?);
        if let Some(memory_image) = &schedule.memory_image {
            entries.extend(rounds(RoundBatch::Image, memory_image)?);
            entries.push(columns.clone());
        }
        entries.extend(rounds(RoundBatch::Value, &schedule.memory_value)?);
        entries.extend(rounds(RoundBatch::Bytecode, &schedule.memory_bytecode)?);
        if committed {
            entries.push(columns);
        }
        entries.extend(rounds(RoundBatch::Reduction, &schedule.reduce_cycles)?);
        Ok(Self {
            entries,
            priced_rows: Vec::new(),
        })
    }

    fn native_runs(
        batch: RoundBatch,
        prelude: &BatchPrelude<F128>,
    ) -> Result<Vec<PlanEntry>, ProofDecodeError> {
        let mut runs = Self::runs(batch, prelude.degree_schedule().degrees())?;
        if runs.is_empty() {
            runs.push(Self::round_anchor(batch));
        }
        Ok(runs)
    }

    fn round_anchor(batch: RoundBatch) -> PlanEntry {
        PlanEntry::Rounds {
            batch,
            first: 0,
            count: 0,
            degree: 0,
            bits: None,
        }
    }

    fn output_phase(layout: &Layout, role: Role) -> Result<Option<PlanEntry>, ProofDecodeError> {
        (!role.has_output())
            .then(|| {
                PlanEntry::priced(
                    Some(PhaseSite::Output),
                    PlanEntry::group(GroupKind::Point {
                        len: layout.log_K_ram(),
                    }),
                )
            })
            .transpose()
    }

    pub(crate) fn for_role(
        t: usize,
        layout: &Layout,
        m: Option<usize>,
        role: Role,
    ) -> Result<Self, ProofDecodeError> {
        let schedule = geometry_for_role(t, layout, m, role, false)?;
        let mut table = Self::native(t, layout, m.is_some(), role, &schedule)?;
        table.insert_read_phases(&Hosting::native())?;
        Ok(table)
    }
    /// The table of a proof whose families `hosting` describes: [`Self::for_layout`]
    /// with the hosted per-round degrees and family phases.
    /// Without a family it is the native table.
    pub fn hosted(
        t: usize,
        layout: &Layout,
        m: Option<usize>,
        hosting: &Hosting,
    ) -> Result<Self, ProofDecodeError> {
        Self::hosted_role(t, layout, m, Role::Single, hosting)
    }

    /// [`Self::hosted`] for a chunk of continuation role `role`.
    pub fn hosted_role(
        t: usize,
        layout: &Layout,
        m: Option<usize>,
        role: Role,
        hosting: &Hosting,
    ) -> Result<Self, ProofDecodeError> {
        Self::for_statement(t, layout, m, m.is_some(), role, hosting)
    }

    /// The table of a statement: the native table of the
    /// layout, mode and role, then `hosting`'s family phases before their
    /// batches, its hosted rounds, and the port core's phases with their
    /// challenge groups. The static-column draws of a committed program are
    /// stated separately: a later chunk has no image batch (`m` absent).
    pub(crate) fn for_statement(
        t: usize,
        layout: &Layout,
        m: Option<usize>,
        committed: bool,
        role: Role,
        hosting: &Hosting,
    ) -> Result<Self, ProofDecodeError> {
        let schedule = geometry_for_role(t, layout, m, role, hosting.has_pair_reads())?;
        Self::from_statement_schedule(t, layout, committed, role, hosting, &schedule)
    }

    pub(crate) fn from_statement_schedule(
        t: usize,
        layout: &Layout,
        committed: bool,
        role: Role,
        hosting: &Hosting,
        schedule: &Schedule,
    ) -> Result<Self, ProofDecodeError> {
        let mut table = Self::native(t, layout, committed, role, schedule)?;
        if !hosting.binary_records.is_empty() {
            let mut phase = PhaseGroups::new(PhaseSite::F2);
            phase.push(
                GroupKind::Point {
                    len: LANE_ROW_VARIABLES + t,
                },
                0,
            );
            for (index, len) in hosting.product_rounds().enumerate() {
                phase.push(GroupKind::Point { len }, index + 1);
            }
            *table
                .entries
                .first_mut()
                .ok_or(ProofDecodeError::ProofShape)? =
                PlanEntry::priced(Some(phase.site), phase.groups)?;
        }
        let mut at = 0;
        if let Some(entry) = PlanEntry::integer(hosting, PhaseSite::BigintRegistration)? {
            table.entries.insert(at, entry);
            at += 1;
        }
        for phase in &hosting.keccak_native {
            table.entries.insert(
                at,
                PlanEntry::priced(Some(phase.site), phase.groups.clone())?,
            );
            at += 1;
        }
        if let Some(entry) = PlanEntry::integer(hosting, PhaseSite::Membership)? {
            table.insert(RoundBatch::Slots, entry)?;
        }
        let last = hosting.straddle.iter().rposition(Option::is_some);
        for entry in PlanEntry::binary_gathers(hosting.product_rounds(), last.is_some()) {
            table.insert(RoundBatch::Slots, entry?)?;
        }
        for (slot, records) in hosting.straddle.into_iter().enumerate() {
            if let Some(records) = records {
                let len = crate::bitz::bridge::straddle::point_width(slot, records)?;
                table.insert(
                    RoundBatch::Slots,
                    PlanEntry::priced(
                        Some(PhaseSite::StraddleValue(slot)),
                        PlanEntry::group(GroupKind::Point { len }),
                    )?,
                )?;
                let gather = PhaseGroups::straddle_gather(slot, Some(slot) == last);
                table.insert(
                    RoundBatch::Slots,
                    PlanEntry::priced(Some(gather.site), gather.groups)?,
                )?;
            }
        }
        let link = hosting.link_groups();
        if !link.is_empty() {
            table.insert(
                RoundBatch::Cycles,
                PlanEntry::priced(Some(PhaseSite::Link), link)?,
            )?;
        }
        hosting.host_rounds(&mut table, schedule)?;
        let after_cycles = table
            .entries
            .iter()
            .rposition(|entry| {
                matches!(
                    entry,
                    PlanEntry::Rounds {
                        batch: RoundBatch::Cycles,
                        ..
                    }
                )
            })
            .ok_or(ProofDecodeError::ProofShape)?;
        let mut at = after_cycles + 1;
        for site in [PhaseSite::BigintRecord, PhaseSite::PointerCertificate] {
            if let Some(entry) = PlanEntry::integer(hosting, site)? {
                table.entries.insert(at, entry);
                at += 1;
            }
        }
        table.insert_memory_ingress(hosting)?;
        if hosting.port_mixing() != 0 {
            // The Bytecode host draws one batching coefficient per native
            // and hosted member in one run after the port parameters.
            let mixing = GroupKind::Linear {
                len: schedule.memory_bytecode.members.len()
                    + hosting.members(RoundBatch::Bytecode).count(),
            };
            table.insert(
                RoundBatch::Bytecode,
                PlanEntry::priced(None, PlanEntry::group(mixing))?,
            )?;
        }
        Ok(table)
    }

    fn insert_memory_ingress(&mut self, hosting: &Hosting) -> Result<(), ProofDecodeError> {
        self.insert_read_phases(hosting)?;
        for phase in &hosting.keccak_records {
            self.insert(
                RoundBatch::Bytecode,
                PlanEntry::priced(Some(phase.site), phase.groups.clone())?,
            )?;
        }
        for (_, phase) in &hosting.binary_records {
            self.insert(
                RoundBatch::Bytecode,
                PlanEntry::priced(Some(phase.site), phase.groups.clone())?,
            )?;
        }
        if hosting.port_mixing() != 0 {
            let parameters = hosting.port_groups(PhaseSite::Ports);
            self.insert(
                RoundBatch::Bytecode,
                PlanEntry::priced(Some(PhaseSite::Ports), parameters)?,
            )?;
        }
        Ok(())
    }

    #[cfg(feature = "test-utils")]
    pub(crate) fn memory_ingress(
        layout: &Layout,
        role: Role,
        hosting: &Hosting,
    ) -> Result<Self, ProofDecodeError> {
        let mut table = Self::default();
        table.entries.extend(Self::output_phase(layout, role)?);
        table.entries.extend(
            [RoundBatch::Read, RoundBatch::Value, RoundBatch::Bytecode].map(Self::round_anchor),
        );
        table.insert_memory_ingress(hosting)?;
        Ok(table)
    }

    /// Put the Keccak native draws before registration when the admitted chains share ticks.
    pub fn with_shared_ticks(mut self, shared: bool) -> Self {
        if shared {
            let keccak_point = |entry: &PlanEntry| {
                matches!(
                    entry,
                    PlanEntry::Phase {
                        site: Some(PhaseSite::KeccakLow | PhaseSite::KeccakTop),
                        ..
                    }
                )
            };
            if let Some(first) = self.entries.iter().position(keccak_point) {
                let end = self
                    .entries
                    .iter()
                    .enumerate()
                    .skip(first)
                    .find(|(_, entry)| !keccak_point(entry))
                    .map_or(self.entries.len(), |(index, _)| index);
                if let Some(prefix) = self.entries.get_mut(..end) {
                    prefix.rotate_left(first);
                }
            }
        }
        self
    }

    fn insert_read_phases(&mut self, hosting: &Hosting) -> Result<(), ProofDecodeError> {
        let registers = PlanEntry::group(GroupKind::Linear {
            len: register_read_coefficients(hosting.has_pair_reads()),
        });
        let output = self.entries.iter_mut().find(|entry| {
            matches!(
                entry,
                PlanEntry::Phase {
                    site: Some(PhaseSite::Output),
                    ..
                }
            )
        });
        if let Some(output) = output {
            output.append_tail(PhaseSite::RegisterRead, registers)?;
        } else {
            self.insert(
                RoundBatch::Read,
                PlanEntry::priced(Some(PhaseSite::RegisterRead), registers)?,
            )?;
        }
        let groups = hosting.port_groups(PhaseSite::RamProtect);
        if !groups.is_empty() {
            self.insert(
                RoundBatch::Read,
                PlanEntry::priced(Some(PhaseSite::RamProtect), groups)?,
            )?;
        }
        Ok(())
    }

    fn rounds_position(&self, batch: RoundBatch) -> Option<usize> {
        self.entries.iter().position(
            |entry| matches!(*entry, PlanEntry::Rounds { batch: owner, .. } if owner == batch),
        )
    }

    #[cfg(feature = "test-utils")]
    pub(crate) fn prefix_before(&self, batch: RoundBatch) -> Option<&[PlanEntry]> {
        let end = self.rounds_position(batch)?;
        let prefix = self.entries.get(..end)?;
        let start = prefix
            .iter()
            .rposition(|entry| matches!(entry, PlanEntry::Rounds { .. }))
            .map_or(0, |index| index + 1);
        prefix.get(start..)
    }

    /// Adjacent rounds with the same degree form one entry. Only checked
    /// rounds advance the nonce index.
    fn runs(
        batch: RoundBatch,
        degrees: impl IntoIterator<Item = usize>,
    ) -> Result<Vec<PlanEntry>, ProofDecodeError> {
        let mut runs = Vec::new();
        Self::visit_runs(batch, degrees, |entry| runs.push(entry))?;
        Ok(runs)
    }

    pub(crate) fn visit_runs(
        batch: RoundBatch,
        degrees: impl IntoIterator<Item = usize>,
        mut visit: impl FnMut(PlanEntry),
    ) -> Result<(), ProofDecodeError> {
        let mut degrees = degrees.into_iter().peekable();
        let mut first = 0;
        while let Some(degree) = degrees.next() {
            let mut count = 1;
            while degrees.next_if_eq(&degree).is_some() {
                count += 1;
            }
            let bits = phase_bits(degree as u64)?;
            visit(PlanEntry::Rounds {
                batch,
                first,
                count,
                degree,
                bits,
            });
            if bits.is_some() {
                first += count;
            }
        }
        Ok(())
    }

    /// Replaces `batch`'s rounds with a hosted schedule's per-round degrees:
    /// adjacent rounds with the same degree form one entry.
    pub fn host(&mut self, batch: RoundBatch, degrees: &[usize]) -> Result<(), ProofDecodeError> {
        let position = self
            .rounds_position(batch)
            .ok_or(ProofDecodeError::ProofShape)?;
        let count = self
            .entries
            .iter()
            .skip(position)
            .take_while(
                |entry| matches!(entry, PlanEntry::Rounds { batch: owner, .. } if *owner == batch),
            )
            .count();
        let runs = Self::runs(batch, degrees.iter().copied())?;
        drop(self.entries.splice(position..position + count, runs));
        Ok(())
    }

    /// Inserts `entry` before batch `before`'s rounds.
    fn insert(&mut self, before: RoundBatch, entry: PlanEntry) -> Result<(), ProofDecodeError> {
        let position = self
            .rounds_position(before)
            .ok_or(ProofDecodeError::ProofShape)?;
        self.entries.insert(position, entry);
        Ok(())
    }

    /// Inserts the rounds of `batch`, a batch with no native rounds, after
    /// batch `after`'s last round entry.
    pub fn append(
        &mut self,
        batch: RoundBatch,
        degrees: &[usize],
        after: RoundBatch,
    ) -> Result<(), ProofDecodeError> {
        let position = self
            .entries
            .iter()
            .rposition(
                |entry| matches!(*entry, PlanEntry::Rounds { batch: owner, .. } if owner == after),
            )
            .ok_or(ProofDecodeError::ProofShape)?;
        let mut runs = Self::runs(batch, degrees.iter().copied())?;
        if runs.is_empty() {
            runs.push(PlanEntry::Rounds {
                batch,
                first: 0,
                count: 0,
                degree: 0,
                bits: None,
            });
        }
        let at = position + 1;
        drop(self.entries.splice(at..at, runs));
        Ok(())
    }

    /// Structural phases and round runs in transcript order.
    pub fn entries(&self) -> &[PlanEntry] {
        &self.entries
    }

    /// Every phase in transcript order: its site, its challenge groups and its bits.
    pub fn phases(&self) -> impl Iterator<Item = PhysicalPhase<'_>> + '_ {
        self.entries.iter().filter_map(PlanEntry::physical_phase)
    }

    /// The phase sites in table order, zero-bit sites included: the order in
    /// which [`VectorChallenges`] meets them.
    pub fn phase_sites(&self) -> Vec<PhaseSite> {
        self.planned_phases()
            .into_iter()
            .map(|phase| phase.site)
            .collect()
    }

    pub fn planned_phases(&self) -> Vec<PlannedPhase> {
        let mut phases = Vec::new();
        for entry in &self.entries {
            if let PlanEntry::Phase {
                site: Some(site),
                groups,
                bits,
                tail,
            } = entry
            {
                phases.push(PlannedPhase {
                    site: *site,
                    groups: groups.iter().map(|group| group.kind).collect(),
                    bits: *bits,
                });
                if let Some((site, groups)) = tail {
                    phases.push(PlannedPhase {
                        site: *site,
                        groups: groups.iter().map(|group| group.kind).collect(),
                        bits: None,
                    });
                }
            }
        }
        phases
    }

    /// Typed ownership of every positive-difficulty value in the aggregate block.
    pub fn nonce_sites(&self) -> impl Iterator<Item = (FrontEndSite, GrindBits)> + '_ {
        self.entries.iter().flat_map(|entry| {
            let count = match *entry {
                PlanEntry::Phase { .. } => 1,
                PlanEntry::Rounds { count, .. } => count,
            };
            (0..count).filter_map(move |index| match *entry {
                PlanEntry::Phase {
                    site: Some(site),
                    bits: Some(bits),
                    ..
                } => Some((FrontEndSite::Phase(site), bits)),
                PlanEntry::Rounds {
                    batch,
                    first,
                    bits: Some(bits),
                    ..
                } => Some((
                    FrontEndSite::Round {
                        batch,
                        index: first + index,
                    },
                    bits,
                )),
                PlanEntry::Phase { .. } | PlanEntry::Rounds { bits: None, .. } => None,
            })
        })
    }
    /// Nonzero sites in wire order, with no encoded count or widths.
    pub fn nonce_bits(&self) -> impl Iterator<Item = GrindBits> + '_ {
        self.nonce_sites().map(|(_, bits)| bits)
    }
}

/// Canonical front-end batch owners, in protocol order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoundBatch {
    Outer,
    Slots,
    Cycles,
    Read,
    Image,
    Value,
    Bytecode,
    Reduction,
    /// `open.columns`: the growth continuation after `reduce.cycles`.
    Columns,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrontEndSite {
    Phase(PhaseSite),
    Round { batch: RoundBatch, index: usize },
}

// keep: (d) native lengths, difficulties and positive-site counts match the Python ledger
// scripts/binary_jolt_grinding_ledger.py uses
// front_end_plan_entries(..., chunk_rule=ra_layout.rust_chunk_widths, mirror=True)
// with ceil_log2(degree) for the difficulty.
#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "the ledger fixes valid phase tables")]
#[test]
fn plans_match_frozen_ledger_vectors() {
    const V: bool = true;
    const R: bool = false;
    #[rustfmt::skip]
    let rows = [
        ((22, 20, 20, 2), [(V, 28, 5), (R, 28, 2), (R, 17, 1), (R, 22, 3), (V, 20, 5), (R, 42, 2), (R, 2, 1), (V, 8, 0), (R, 22, 2), (R, 20, 1), (V, 8, 0), (R, 22, 3)], 177),
        ((22, 24, 32, 26), [(V, 28, 5), (R, 28, 2), (R, 17, 1), (R, 22, 3), (V, 32, 5), (R, 54, 2), (R, 26, 1), (V, 8, 0), (R, 22, 2), (R, 24, 1), (V, 8, 0), (R, 22, 4)], 217),
    ];
    for ((t, b, a, m), expected, nonce_count) in rows {
        let plan = PhaseTable::new(t, b, a, Some(m)).unwrap();
        let actual: Vec<_> = plan
            .entries
            .iter()
            .map(|entry| match entry {
                PlanEntry::Phase { groups, bits, .. } => (V, phase::elements(groups), *bits),
                PlanEntry::Rounds { count, bits, .. } => (R, *count, *bits),
            })
            .map(|(kind, size, bits)| (kind, size, bits.map_or(0, GrindBits::get)))
            .collect();
        assert_eq!(actual, expected, "t={t} b={b} a={a} m={m}");
        assert_eq!(plan.nonce_bits().count(), nonce_count);
    }
}

#[cfg(test)]
mod tests;
