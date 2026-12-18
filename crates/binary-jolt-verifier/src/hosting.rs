//! The hosting descriptor (`docs/book/src/05-layout.md`): every family member a
//! native batch hosts, as its per-round degrees, the protected family draws
//! and the port core's
//! challenge groups (`docs/book/src/07-soundness.md`).
//!
//! The verifier derives hosting from the admitted family descriptor, including
//! the family exponents and the RV64M and Xbigint class counts. Hosting sets
//! each batch's round widths in [`PhaseTable::hosted`] and in the proof codec.
//! Each round's width is the largest degree of its active members, the native
//! batch's own included (hosted batches never claim
//! common-eq compression). Without a family the descriptor
//! is empty and every batch keeps its native uniform width, so the plan and the
//! bytes are native.

use crate::bitz::bigint::BigintClassPlacement;
use crate::bitz::bridge::bigint_record::BigintRecordReduction;
use crate::bitz::bridge::records::RecordRelation;
use crate::bitz::bridge::{
    bigint::{record_phase, registration_phase},
    coverage::{gf_record_phase, membership_phase, pointer_phase},
};
use crate::bitz::prepared::{ArithmeticShape, PreparedInteger};
use crate::error::ProofDecodeError;
use crate::grinding::{ChallengeGroup, PhaseGroups, PhaseSite, PhaseTable, RoundBatch};
use crate::proof::{LinkPresence, Schedule};
use crate::stages::hosted::{gf, HostSchedule};
use crate::stages::link::binary::{self, BinaryRecordShape};
use crate::stages::link::keccak::Routing;
use crate::stages::link::keccak_port::KeccakPortShape;
use crate::stages::reduce::cycles::columns::{round_count as column_rounds, COLUMNS_DEGREE};
use crate::stages::reduce::cycles::family::FAMILY_DEGREE;
use crate::stages::reduce::ports::PortSchedule;
use crate::stages::router::cycles::straddle::StraddleDraws;
use crate::statement::FamilyDescriptor;
use binary_jolt_arith::integer::placement::RecordPlacement;
use binary_jolt_arith::keccak::{KeccakNative, KeccakPartition};
use jolt_field::F128;
use jolt_sumcheck::BatchPrelude;
use std::borrow::Cow;
use std::sync::Arc;

/// The batches, members and protected draws a family descriptor adds.
#[derive(Clone, Default, PartialEq, Eq)]
#[cfg_attr(not(test), derive(Debug))]
pub struct Hosting {
    outer: Vec<Arc<[usize]>>,
    bytecode: Vec<Arc<[usize]>>,
    // These windows count toward the admission limits even when native degrees dominate.
    cycles: Vec<Arc<[usize]>>,
    reduction: Vec<Arc<[usize]>>,
    /// The rounds of `open.columns`, after `reduce.cycles`.
    columns: Vec<usize>,
    pair: bool,
    integer_phases: Vec<PhaseGroups>,
    pub(crate) binary_records: Vec<(usize, PhaseGroups)>,
    pub(crate) keccak_native: Vec<PhaseGroups>,
    pub(crate) keccak_records: Vec<PhaseGroups>,
    /// The port core's phases in transcript order, with their challenge groups.
    port_phases: Vec<PhaseGroups>,
    /// The number of port members Bytecode hosts.
    port_mixing: usize,
    /// Each occupied straddle family's record bits, fixed by the statement.
    pub(crate) straddle: [Option<usize>; 2],
}

/// The hosted window and the grinding audit both use log H. Only the legacy
/// non-port placement still derives its domain from the live count.
pub(crate) fn bigint_record_bits(class: &BigintClassPlacement) -> Result<u32, ProofDecodeError> {
    if let Some(ports) = class.ports() {
        return Ok(ports.capacity_log());
    }
    class
        .live()
        .checked_next_power_of_two()
        .map(u64::ilog2)
        .ok_or(ProofDecodeError::ProofShape)
}

impl Hosting {
    fn place_memory_members(&mut self, degrees: impl IntoIterator<Item = Vec<usize>>) {
        self.bytecode.extend(degrees.into_iter().map(Arc::from));
    }

    /// The descriptor with no family: every batch keeps its native rounds.
    pub fn native() -> Self {
        Self::default()
    }

    pub(crate) fn add_straddle_member(&mut self, log_T: usize) {
        self.cycles.push(vec![2; log_T].into());
    }

    pub(crate) fn add_family_reduction(&mut self, log_T: usize) {
        self.reduction.push(vec![FAMILY_DEGREE; log_T].into());
    }

    /// Adds each occupied straddle family's link draws that `descriptor`
    /// fixes. They change no round, so the exported and pinned round geometry
    /// omits them and the statement adds them on every path.
    pub(crate) fn with_straddle_draws(mut self, descriptor: &FamilyDescriptor) -> Self {
        self.straddle = descriptor.straddle_records();
        self
    }

    pub(crate) fn with_pair_reads(mut self, pair: bool) -> Self {
        self.pair = pair;
        self
    }

    pub(crate) fn has_pair_reads(&self) -> bool {
        self.pair
    }

    /// Whether native round widths and protected draws remain unchanged.
    pub fn is_native(&self) -> bool {
        *self == Self::default()
    }

    /// Materializes the hosted rounds selected for an M-only capsule.
    pub fn from_integer_schedule(members: &[(RoundBatch, &[usize])], columns: &[usize]) -> Self {
        let profiles = |host| {
            members
                .iter()
                .filter(|&&(batch, _)| batch == host)
                .map(|&(_, degrees)| Arc::from(degrees))
                .collect()
        };
        Self {
            outer: profiles(RoundBatch::Outer),
            bytecode: profiles(RoundBatch::Bytecode),
            cycles: profiles(RoundBatch::Cycles),
            reduction: profiles(RoundBatch::Reduction),
            columns: columns.to_vec(),
            ..Self::default()
        }
    }

    /// Appends the port members after the other Bytecode members and retains
    /// their phase groups.
    pub fn with_port_schedule(mut self, schedule: &PortSchedule) -> Self {
        self.bytecode.extend_from_slice(&schedule.members);
        self.port_phases.clone_from(&schedule.groups);
        self.port_mixing = schedule.mixing;
        self
    }

    /// Hosted rounds and phases for an admitted descriptor without a program key.
    pub fn for_staged_descriptor(families: &FamilyDescriptor) -> Result<Self, ProofDecodeError> {
        let prepared = PreparedInteger::for_record_census(families)?;
        let hosting =
            Self::before_ports(families, prepared.as_ref().map(PreparedInteger::hosting))?;
        let (_, _, ports) = families
            .staged_ports()
            .map_err(|_| ProofDecodeError::ProofShape)?;
        Ok(hosting.into_owned().with_port_schedule(ports.schedule()))
    }

    pub(crate) fn before_ports<'a>(
        families: &FamilyDescriptor,
        prepared: Option<&'a Self>,
    ) -> Result<Cow<'a, Self>, ProofDecodeError> {
        match prepared {
            Some(hosting) => Ok(Cow::Borrowed(hosting)),
            None => Ok(Cow::Owned(
                Self::of_descriptor(families)?
                    .with_integer_phases(families, None)?
                    .with_sparse(families.record_arithmetic(None))?,
            )),
        }
    }

    pub(crate) fn with_integer_phases(
        mut self,
        families: &FamilyDescriptor,
        integer: Option<(&RecordPlacement, usize)>,
    ) -> Result<Self, ProofDecodeError> {
        self.integer_phases.clear();
        if let Some(placement) = families.occupied_bigint() {
            self.integer_phases.push(registration_phase(placement));
            self.integer_phases.push(record_phase(placement)?);
        }
        if let Some((placement, gathers)) = integer {
            self.integer_phases.extend(membership_phase(placement));
            self.integer_phases
                .extend(pointer_phase(placement, gathers));
        }
        Ok(self)
    }

    pub(crate) fn integer_phase(&self, site: PhaseSite) -> Option<&PhaseGroups> {
        self.integer_phases.iter().find(|phase| phase.site == site)
    }

    /// The port core's challenge groups at `site`, in draw order.
    pub(crate) fn port_groups(&self, site: PhaseSite) -> Vec<ChallengeGroup> {
        (self.port_phases.iter())
            .filter(|phase| phase.site == site)
            .flat_map(|phase| phase.groups.iter().copied())
            .collect()
    }

    /// Port and straddle challenges, in cycle-router order.
    pub fn link_groups(&self) -> Vec<ChallengeGroup> {
        let mut link = PhaseGroups {
            site: PhaseSite::Link,
            groups: self.port_groups(PhaseSite::Link),
        };
        StraddleDraws::push_groups(self.straddle, &mut link);
        link.groups
    }

    /// The number of port members Bytecode hosts.
    pub(crate) fn port_mixing(&self) -> usize {
        self.port_mixing
    }

    #[cfg(feature = "test-utils")]
    pub(crate) fn integer_image_source(&self) -> Result<String, ProofDecodeError> {
        let members: Vec<_> = [
            RoundBatch::Bytecode,
            RoundBatch::Reduction,
            RoundBatch::Cycles,
            RoundBatch::Outer,
        ]
        .into_iter()
        .flat_map(|batch| self.members(batch).map(move |degrees| (batch, degrees)))
        .collect();
        let recovered = Self::from_integer_schedule(&members, &self.columns);
        let structural = self.round_geometry();
        if recovered != structural {
            return Err(ProofDecodeError::ProofShape);
        }
        let members = members
            .iter()
            .map(|(batch, degrees)| format!("(RoundBatch::{batch:?}, &{degrees:?})"))
            .collect::<Vec<_>>()
            .join(", ");
        let columns = &self.columns;
        Ok(format!(
            "|| {{ use binary_jolt_verifier::{{grinding::RoundBatch, hosting::Hosting}}; \
             let members: &[(RoundBatch, &[usize])] = &[{members}]; \
             Hosting::from_integer_schedule(members, &{columns:?}) }}"
        ))
    }

    #[cfg(feature = "test-utils")]
    pub fn round_geometry(&self) -> Self {
        let mut geometry = self.clone();
        geometry.integer_phases.clear();
        geometry.binary_records.clear();
        geometry.keccak_native.clear();
        geometry.keccak_records.clear();
        geometry.straddle = [None; 2];
        geometry.pair = false;
        geometry
    }

    pub(crate) fn restore_family_phases(
        mut self,
        descriptor: &FamilyDescriptor,
    ) -> Result<Self, ProofDecodeError> {
        let binary = binary::shapes(descriptor).map_err(|_| ProofDecodeError::ProofShape)?;
        self.set_record_phases(descriptor, &binary);
        Ok(self
            .with_pair_reads(LinkPresence::of_families(descriptor).gf)
            .with_straddle_draws(descriptor))
    }

    fn set_record_phases(&mut self, descriptor: &FamilyDescriptor, binary: &[BinaryRecordShape]) {
        self.set_binary_phases(binary);
        self.set_keccak_phases(descriptor.keccak_ports().iter().map(|table| &table.shape));
    }

    fn set_binary_phases(&mut self, binary: &[BinaryRecordShape]) {
        self.binary_records = binary
            .iter()
            .map(|shape| (shape.rounds(), gf_record_phase(shape)))
            .collect();
    }

    pub(crate) fn set_keccak_phases<'a>(
        &mut self,
        shapes: impl Iterator<Item = &'a KeccakPortShape>,
    ) {
        self.keccak_records.clear();
        let mut logs = [None; 2];
        for shape in shapes {
            let [short, sponge] = &mut logs;
            let slot = match shape.partition() {
                KeccakPartition::Short => short,
                KeccakPartition::Sponge => sponge,
            };
            *slot = Some(shape.record_bits() as u8);
            self.keccak_records.push(shape.record_phase());
        }
        self.keccak_native =
            KeccakNative::from_local_logs(logs).map_or_else(Vec::new, Routing::native_phases);
    }

    pub(crate) fn place_keccak_members<'a>(
        &mut self,
        shapes: impl Iterator<Item = &'a KeccakPortShape>,
    ) -> Result<(), ProofDecodeError> {
        let mut degrees = Vec::new();
        for shape in shapes {
            degrees.extend(
                shape
                    .link_degrees()
                    .map_err(|_| ProofDecodeError::ProofShape)?,
            );
        }
        self.place_memory_members(degrees);
        Ok(())
    }

    pub(crate) fn place_binary_members(
        &mut self,
        binary: &[BinaryRecordShape],
    ) -> Result<(), ProofDecodeError> {
        for family in binary {
            self.outer.push(gf::degrees(family.rounds()).into());
            self.place_memory_members(family.degrees().map_err(|_| ProofDecodeError::ProofShape)?);
        }
        self.pair = binary.iter().any(BinaryRecordShape::is_gf);
        self.set_binary_phases(binary);
        Ok(())
    }

    /// Generates the family schedule from the admitted header and layout.
    /// The role and program mode specialize the native batches in the phase table.
    pub fn of_descriptor(descriptor: &FamilyDescriptor) -> Result<Self, ProofDecodeError> {
        let mut hosting = Self::before_bigint_records(descriptor)?;
        if let Some(placement) = descriptor.occupied_bigint() {
            hosting.place_bigint_records(placement.classes().iter())?;
        }
        Ok(hosting)
    }

    pub(crate) fn place_bigint_records<'a>(
        &mut self,
        classes: impl IntoIterator<Item = &'a BigintClassPlacement>,
    ) -> Result<(), ProofDecodeError> {
        for class in classes {
            let height = 1u64
                .checked_shl(bigint_record_bits(class)?)
                .filter(|&height| class.live() <= height)
                .ok_or(ProofDecodeError::ProofShape)?;
            let pointer = class.pointer().ok_or(ProofDecodeError::ProofShape)?;
            let degrees = BigintRecordReduction::degrees_for(height, pointer.pointer())
                .map_err(|_| ProofDecodeError::ProofShape)?;
            self.place_memory_members([degrees]);
        }
        Ok(())
    }

    pub(crate) fn before_bigint_records(
        descriptor: &FamilyDescriptor,
    ) -> Result<Self, ProofDecodeError> {
        let shape = |_| ProofDecodeError::ProofShape;
        let mut hosting = Self::native();
        let log_T = descriptor.log_T();
        let binary = binary::shapes(descriptor).map_err(shape)?;
        let keccak = descriptor.keccak_ports();
        if descriptor.grows() {
            let log_sheets = descriptor.placement().log_committed_sheets();
            hosting.columns = vec![COLUMNS_DEGREE; column_rounds(log_sheets)];
        }

        hosting.place_keccak_members(keccak.iter().map(|family| &family.shape))?;
        for _ in descriptor.straddle_records().into_iter().flatten() {
            hosting.add_straddle_member(log_T);
        }
        let integer = descriptor.integer_placement();
        if let Some((pointer, rounds)) = integer.and_then(|p| p.pointer().zip(p.log_records())) {
            let degree = RecordRelation::new(pointer.widths().len())
                .map_err(shape)?
                .masked_degree();
            hosting.bytecode.push(vec![degree; rounds as usize].into());
        }
        hosting.place_binary_members(&binary)?;
        if !hosting.cycles.is_empty()
            || !hosting.bytecode.is_empty()
            || descriptor.occupied_bigint().is_some()
        {
            hosting.add_family_reduction(log_T);
        }
        hosting.set_keccak_phases(keccak.iter().map(|table| &table.shape));
        Ok(hosting.with_straddle_draws(descriptor))
    }

    pub(crate) fn with_sparse(
        mut self,
        arithmetic: Option<&ArithmeticShape>,
    ) -> Result<Self, ProofDecodeError> {
        let required = arithmetic
            .into_iter()
            .flat_map(|shape| shape.sparse.degrees());
        let sparse = self
            .outer
            .len()
            .checked_sub(self.binary_records.len())
            .ok_or(ProofDecodeError::ProofShape)?;
        let products = self.outer.split_off(sparse);
        if self.outer.is_empty() {
            self.outer.extend(required.map(Arc::from));
        } else if !self.members(RoundBatch::Outer).eq(required) {
            return Err(ProofDecodeError::ProofShape);
        }
        self.outer.extend(products);
        Ok(self)
    }

    pub(crate) fn product_rounds(&self) -> impl Iterator<Item = usize> + '_ {
        self.binary_records.iter().map(|&(rounds, _)| rounds)
    }

    /// The hosted members of `batch`, as per-round degrees in member order.
    pub fn members(&self, batch: RoundBatch) -> impl Iterator<Item = &[usize]> + '_ {
        let profiles: &[Arc<[usize]>] = match batch {
            RoundBatch::Outer => &self.outer,
            RoundBatch::Cycles => &self.cycles,
            RoundBatch::Bytecode => &self.bytecode,
            RoundBatch::Reduction => &self.reduction,
            RoundBatch::Slots
            | RoundBatch::Read
            | RoundBatch::Image
            | RoundBatch::Value
            | RoundBatch::Columns => &[],
        };
        profiles.iter().map(AsRef::as_ref)
    }

    pub(crate) fn columns(&self) -> &[usize] {
        &self.columns
    }

    /// The round widths of `batch`, whose native schedule is `native`: the
    /// native degrees when nothing is hosted, otherwise the
    /// hosted schedule's degrees.
    pub fn widths(
        &self,
        batch: RoundBatch,
        native: &BatchPrelude<F128>,
    ) -> Result<Vec<usize>, ProofDecodeError> {
        let mut members = self.members(batch).peekable();
        if members.peek().is_none() {
            return Ok(native.degree_schedule().degrees().collect());
        }
        HostSchedule::native_widths(native.degree_schedule().degrees(), members)
            .map_err(|_| ProofDecodeError::ProofShape)
    }

    /// Writes the hosted rounds into `plan`, the native table of `schedule`
    /// with its family phases and growth's `open.columns` after `reduce.cycles`.
    /// [`PhaseTable::for_statement`] adds every phase.
    pub(crate) fn host_rounds(
        &self,
        plan: &mut PhaseTable,
        schedule: &Schedule,
    ) -> Result<(), ProofDecodeError> {
        for (batch, native) in schedule.hosts() {
            if self.members(batch).next().is_some() || (batch == RoundBatch::Read && self.pair) {
                plan.host(batch, &self.widths(batch, native)?)?;
            }
        }
        if !self.columns.is_empty() {
            plan.append(RoundBatch::Columns, &self.columns, RoundBatch::Reduction)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proof::geometry_for_layout;
    use crate::stages::link::keccak_port::link::LINK_MEMBER_COUNT;
    use crate::statement::LOG_T_MAX;
    use binary_jolt_arith::Layout;
    use std::fmt::{Debug, Formatter, Result as FmtResult};

    // The catalogue and header fixtures hash the descriptor in construction order.
    impl Debug for Hosting {
        fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
            let mut members = self
                .bytecode
                .iter()
                .map(|d| (RoundBatch::Bytecode, d))
                .collect::<Vec<_>>();
            let records = self.bytecode.len().saturating_sub(self.port_mixing);
            let keccak = (self.keccak_records.len() * LINK_MEMBER_COUNT).min(records);
            let reduction = if keccak != 0 || !self.binary_records.is_empty() {
                0
            } else if !self.cycles.is_empty()
                || self.integer_phase(PhaseSite::BigintRegistration).is_some()
            {
                self.cycles.len()
            } else {
                records.min(1)
            };
            for (pos, batch, group) in [
                (records, RoundBatch::Outer, &self.outer),
                (keccak, RoundBatch::Cycles, &self.cycles),
                (reduction, RoundBatch::Reduction, &self.reduction),
            ] {
                drop(members.splice(pos..pos, group.iter().map(|d| (batch, d))));
            }
            f.debug_struct("Hosting")
                .field("members", &members)
                .field("columns", &self.columns)
                .field("pair", &self.pair)
                .field("integer_phases", &self.integer_phases)
                .field("binary_records", &self.binary_records)
                .field("keccak_native", &self.keccak_native)
                .field("keccak_records", &self.keccak_records)
                .field("port_phases", &self.port_phases)
                .field("port_mixing", &self.port_mixing)
                .field("straddle", &self.straddle)
                .finish()
        }
    }

    // keep: (d) cycle and reduction members preserve native round widths and grinding sites
    #[test]
    #[expect(
        clippy::unwrap_used,
        reason = "the fixture covers admitted trace exponents"
    )]
    fn cycle_members_leave_native_rounds_unchanged() {
        let layout = Layout::new(20, 20, 0).unwrap();
        for log_T in 1..=usize::from(LOG_T_MAX) {
            let schedule = geometry_for_layout(log_T, &layout, None).unwrap();
            let mut hosting = Hosting::native();
            hosting.add_straddle_member(log_T);
            hosting.add_straddle_member(log_T);
            hosting.add_family_reduction(log_T);
            let native = PhaseTable::for_layout(log_T, &layout, None).unwrap();
            let mut hosted = native.clone();
            hosting.host_rounds(&mut hosted, &schedule).unwrap();
            assert_eq!(hosted, native);
        }
    }

    // keep: (d) members share Bytecode in insertion order and leave Read and Value native
    #[test]
    fn fixed_host_keeps_member_order() {
        let mut hosting = Hosting::native();
        hosting.place_memory_members([vec![4; 2], vec![6; 3]]);
        hosting.place_memory_members([vec![8; 4]]);
        assert!(hosting.members(RoundBatch::Read).next().is_none());
        assert!(hosting.members(RoundBatch::Value).next().is_none());
        assert!(hosting
            .members(RoundBatch::Bytecode)
            .eq([&[4; 2][..], &[6; 3][..], &[8; 4][..]]));
    }
}
