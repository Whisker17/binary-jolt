//! Places the committed BitZ records from the public opcode populations before the original commitment.

use super::straddle::segments as straddle_segments;
use super::*;
use crate::admission::descriptor::RegistrationDescriptor;
use crate::bitz::proof::IntegerContext;
use crate::bitz::sparse::SparseGeometry;
use crate::stages::link::binary::descriptor::RetainedFamily;
use crate::stages::reduce::ports::PortSchedule;
use binary_jolt_arith::integer::placement::{PrefixEntry, PrefixSegment};
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::straddle::{Family, Segment};
use std::borrow::Cow;

impl FamilyDescriptor {
    /// Original-root read coordinates for the integer records' digit, mirror and padding claims.
    pub fn integer_placement(&self) -> Option<&RecordPlacement> {
        self.integer.as_ref()
    }

    /// Whether the integer placement has an M record.
    pub fn has_integer_records(&self) -> bool {
        self.integer
            .as_ref()
            .is_some_and(|integer| integer.pointer().is_some())
    }

    pub fn with_integer_counts(
        self,
        counts: &[u64; MOpcode::ALL.len()],
    ) -> Result<Self, BinaryJoltVerifierError> {
        self.with_integer_capacities(counts, counts)
    }

    pub(super) fn bind_m_counts(
        &mut self,
        counts: &[u64; MOpcode::ALL.len()],
    ) -> Result<(), ProofDecodeError> {
        if let Some(integer) = self.integer.take() {
            self.integer = Some(
                integer
                    .with_live_counts(counts)
                    .map_err(|_| ProofDecodeError::RecordCountBucket)?,
            );
        } else if counts.iter().any(|&count| count != 0) {
            return Err(ProofDecodeError::RecordCountBucket);
        }
        Ok(())
    }

    /// Place the reserved records once and bind each opcode's live prefix.
    pub fn with_integer_capacities(
        mut self,
        capacities: &[u64; MOpcode::ALL.len()],
        counts: &[u64; MOpcode::ALL.len()],
    ) -> Result<Self, BinaryJoltVerifierError> {
        if self.integer.is_some()
            || !self.layout.configuration().m()
            || self.layout.configuration().xbigint()
        {
            return Err(ProofDecodeError::ProofShape.into());
        }
        let order = self.native_prefix_order()?;
        let prefix = self.prefix_entries(&order)?;
        let (layout, integer) = RecordPlacement::with_native_entries(
            &self.layout,
            self.log_T() as u32,
            capacities,
            &prefix,
        )
        .map_err(|_| BinaryJoltVerifierError::ProofShape(ProofDecodeError::ProofShape))?;
        let integer = if capacities == counts {
            integer
        } else {
            integer
                .with_live_counts(counts)
                .map_err(|_| ProofDecodeError::RecordCountBucket)?
        };
        let _ = self.place_native_prefix(&order, &layout, integer.geometry().rects())?;
        self.placement = integer.geometry().clone();
        self.layout = layout;
        self.integer = Some(integer);
        self.refresh_records()?;
        Ok(self)
    }

    /// The native families in their original placement order.
    pub(super) fn native_prefix_order(&self) -> Result<Vec<RetainedFamily>, ProofDecodeError> {
        let straddles = self.straddle_rectangles()?;
        let groups = self
            .binary
            .iter()
            .map(|family| (RetainedFamily::Native(family.kind), family.rects.as_slice()))
            .chain(self.keccak.iter().map(|keccak| {
                (
                    RetainedFamily::Keccak(keccak.shape.partition()),
                    keccak.rects(),
                )
            }))
            .chain(
                straddles
                    .iter()
                    .map(|placed| (RetainedFamily::Native(placed.family.kind()), placed.rects)),
            );
        let mut rects = self.placement.rects();
        let mut order = Vec::new();
        while !rects.is_empty() {
            let (kind, rest) = groups
                .clone()
                .filter(|(_, group)| !group.is_empty())
                .find_map(|(kind, group)| rects.strip_prefix(group).map(|rest| (kind, rest)))
                .ok_or(ProofDecodeError::ProofShape)?;
            order.push(kind);
            rects = rest;
        }
        Ok(order)
    }

    pub(super) fn prefix_entries(
        &self,
        order: &[RetainedFamily],
    ) -> Result<Vec<PrefixEntry>, ProofDecodeError> {
        let straddles = self.straddle_rectangles()?;
        let mut entries = Vec::new();
        for &entry in order {
            let kind = match entry {
                RetainedFamily::Keccak(partition) => {
                    self.keccak
                        .iter()
                        .find(|family| family.shape.partition() == partition)
                        .ok_or(ProofDecodeError::ProofShape)?
                        .append_prefix(&mut entries);
                    continue;
                }
                RetainedFamily::Native(kind) => kind,
            };
            if let Some(family) = self.binary.iter().find(|family| family.kind == kind) {
                let pieces = self
                    .partial_flags
                    .map_or(1, |flags| flags.capacity(kind, 0).count_ones() as usize);
                let aux = family
                    .rects
                    .len()
                    .checked_sub(pieces)
                    .ok_or(ProofDecodeError::ProofShape)?;
                entries.extend(family.rects.iter().enumerate().map(|(group, rect)| {
                    PrefixEntry::Segment(PrefixSegment {
                        exponent: rect.log_columns + rect.log_rows,
                        packed_read: group < aux,
                    })
                }));
            } else if let Some(placed) =
                straddles.iter().find(|placed| placed.family.kind() == kind)
            {
                let segments =
                    straddle_segments((self.log_T(), self.layout.log_K_ram()), placed.family)?;
                let segments = segments
                    .into_iter()
                    .flat_map(|segment| std::iter::repeat_n(segment, placed.table.piece_count(1)));
                entries.extend(placed.rects.iter().zip(segments).map(|(rect, segment)| {
                    PrefixEntry::Segment(PrefixSegment {
                        exponent: rect.log_columns + rect.log_rows,
                        packed_read: matches!(segment, Segment::Delta),
                    })
                }));
            }
        }
        Ok(entries)
    }

    #[cfg(test)]
    pub(super) fn prefix_segments(&self) -> Result<Vec<PrefixSegment>, ProofDecodeError> {
        use binary_jolt_arith::integer::placement::prefix_segments;

        let widths: Vec<_> = self
            .layout
            .ram_ra()
            .iter()
            .map(|chunk| chunk.bits())
            .collect();
        prefix_segments(&self.prefix_entries(&self.native_prefix_order()?)?, &widths)
            .ok_or(ProofDecodeError::ProofShape)
    }

    /// Assigns the selected prefix rectangles, leaving the arithmetic suffix.
    pub(super) fn place_native_prefix<'a>(
        &mut self,
        order: &[RetainedFamily],
        layout: &Layout,
        mut rects: &'a [Rect],
    ) -> Result<&'a [Rect], ProofDecodeError> {
        let log_T = self.log_T();
        for &entry in order {
            let kind = match entry {
                RetainedFamily::Keccak(partition) => {
                    rects = self
                        .keccak
                        .iter_mut()
                        .find(|family| family.shape.partition() == partition)
                        .ok_or(ProofDecodeError::ProofShape)?
                        .place_selected(log_T, layout, rects)?;
                    continue;
                }
                RetainedFamily::Native(kind) => kind,
            };
            if let Some(family) = self.binary.iter_mut().find(|family| family.kind == kind) {
                let (placed, rest) = rects
                    .split_at_checked(family.rects.len())
                    .ok_or(ProofDecodeError::ProofShape)?;
                family.rects.copy_from_slice(placed);
                rects = rest;
            } else if let Some(family) =
                Family::ALL.into_iter().find(|family| family.kind() == kind)
            {
                let table = self
                    .straddle_table(family)
                    .ok_or(ProofDecodeError::ProofShape)?;
                let count = straddle_segments((log_T, layout.log_K_ram()), family)?.len()
                    * table.piece_count(1);
                rects = rects.get(count..).ok_or(ProofDecodeError::ProofShape)?;
            }
        }
        Ok(rects)
    }
}

/// Kept out of line so every codegen copy of the generic `OnceLock` initializer only calls
/// it: the guest trap inventory refuses copies of one function whose trap sites differ.
#[inline(never)]
fn structural_hosting(
    prepared: Option<&Hosting>,
    families: &FamilyDescriptor,
    ports: Option<&PortSchedule>,
) -> Result<Hosting, ProofDecodeError> {
    let mut hosting = Hosting::before_ports(families, prepared)?
        .into_owned()
        .with_straddle_draws(families);
    if let Some(ports) = ports {
        hosting = hosting.with_port_schedule(ports);
    }
    Ok(hosting)
}

impl<S: BitsCommitmentScheme> CheckedInputs<'_, S> {
    /// Returns the admitted hosted rounds and draws for this statement, including its
    /// port and straddle schedules. Reuses prepared integer geometry when available.
    pub fn hosting(&self) -> Result<Cow<'_, Hosting>, ProofDecodeError> {
        let prepared = self.integer.as_deref().map(PreparedInteger::hosting);
        let ports = (!self.port_families.is_empty()).then(|| self.port_families.schedule());
        if let Some(hosting) =
            prepared.filter(|_| ports.is_none() && self.families.straddle_records() == [None, None])
        {
            return Ok(Cow::Borrowed(hosting));
        }
        self.structural_hosting
            .get_or_init(|| structural_hosting(prepared, &self.families, ports))
            .as_ref()
            .map(Cow::Borrowed)
            .map_err(Clone::clone)
    }

    pub fn sparse_geometry(&self) -> Option<&SparseGeometry> {
        self.families
            .record_arithmetic(self.integer.as_deref())
            .map(|shape| &shape.sparse)
    }

    pub fn prepared_integer(&self) -> Result<&PreparedInteger, BinaryJoltVerifierError> {
        self.integer
            .as_deref()
            .ok_or_else(|| ProofDecodeError::ProofShape.into())
    }

    pub fn integer_context(&self) -> Result<IntegerContext<'_>, BinaryJoltVerifierError> {
        IntegerContext::from_checked(self)
    }

    /// Derives P7 from the public opcode counts for this proof.
    /// The caller first checks a header with kinds 3 and 5 absent. K supplies
    /// these counts from the integer envelope; honest admission uses retained
    /// producer counts. `bitz::placement::commit_preamble` binds them before root.
    pub fn with_integer_counts(
        self,
        counts: &[u64; MOpcode::ALL.len()],
    ) -> Result<Self, BinaryJoltVerifierError> {
        let registration = self.check_registration(counts)?;
        self.with_admitted_integer_counts(counts, registration.as_ref(), IntegerPreparation::Plan)
    }

    /// Attaches admitted counts and checks the geometry produced by their placement.
    pub(super) fn with_admitted_integer_counts(
        self,
        counts: &[u64; MOpcode::ALL.len()],
        registration: Option<&RegistrationDescriptor>,
        preparation: IntegerPreparation,
    ) -> Result<Self, BinaryJoltVerifierError> {
        self.attach_admitted_integer_counts(counts, registration)?
            .prepare_admitted_integer(preparation)
    }

    pub(super) fn prepare_admitted_integer(
        mut self,
        preparation: IntegerPreparation,
    ) -> Result<Self, BinaryJoltVerifierError> {
        let _ = self.structural_hosting.take();
        self.integer = Some(Box::new(PreparedInteger::prepare(
            &self.families,
            preparation,
        )?));
        Ok(self)
    }

    pub(super) fn attach_admitted_integer_counts(
        mut self,
        counts: &[u64; MOpcode::ALL.len()],
        registration: Option<&RegistrationDescriptor>,
    ) -> Result<Self, BinaryJoltVerifierError> {
        let _ = self.structural_hosting.take();
        let _ = self.records.take();
        self.families = self.families.with_integer_counts(counts)?;
        self.layout = self.families.layout.clone();
        if let Some(row) = registration {
            self.bind_registration(row)?;
        }
        self.with_key_port_families()
    }
}

#[cfg(all(test, feature = "test-utils"))]
#[expect(clippy::unwrap_used, reason = "tests use valid public descriptors")]
mod tests {
    use super::*;
    use binary_jolt_arith::{Addon, Configuration};

    // keep: (e) rejects attaching integer counts more than once
    #[test]
    fn p7_statement_is_public_and_rejects_repeated_attachment() {
        let configuration = Configuration::RV64I.with(Addon::M);
        let layout = Layout::new_with_configuration(4, 5, 0, configuration).unwrap();
        let families = FamilyEntry::of(configuration);
        for log_t in [4, 12, 24, usize::from(LOG_T_MAX)] {
            for counts in std::iter::once([0; 13])
                .chain((0..13).map(|i| std::array::from_fn(|j| u64::from(i == j))))
                .chain(std::iter::once([1; 13]))
            {
                let base = FamilyDescriptor::new(&layout, log_t, &families, &[0]).unwrap();
                let public = base.with_integer_counts(&counts).unwrap();
                let independent =
                    RecordPlacement::new(public.layout(), log_t as u32, &counts, &[]).unwrap();
                assert_eq!(public.integer_placement(), Some(&independent));
                assert!(public.with_integer_counts(&counts).is_err());
            }
        }
    }
    // keep: (a) adding integer records preserves the retained family placement
    #[test]
    fn p7_statement_reallocates_non_m_rectangles_with_the_records() {
        let configuration = Configuration::RV64I.with(Addon::M).with(Addon::Zbc);
        let layout = Layout::new_with_configuration(4, 5, 0, configuration).unwrap();
        let families = FamilyEntry::of(configuration);
        let base = FamilyDescriptor::new(&layout, 12, &families, &[0, 2]).unwrap();
        let prefix = base.placement().rects().len();
        let counts = std::array::from_fn(|i| u64::from(i == 0));
        let staged = base.with_integer_counts(&counts).unwrap();
        let binary_rects: Vec<_> = staged
            .binary()
            .iter()
            .flat_map(|f| f.rects.iter().copied())
            .collect();
        assert_eq!(
            binary_rects,
            staged.placement().rects().get(..prefix).unwrap()
        );
        let integer = staged.integer_placement().unwrap();
        assert_eq!(integer.tiles().len(), 1);
        // One advice rectangle, and one pointer rectangle per set bit of its cells.
        let pointer_spans = integer.pointer().unwrap().committed_bits().count_ones() as usize;
        assert_eq!(staged.placement().rects().len(), prefix + 1 + pointer_spans);
    }

    // keep: (c) layout ranking counts the packed Keccak increment read
    #[test]
    fn keccak_increment_read_keeps_native_indicators_out_of_its_word() {
        let configuration = Configuration::RV64I.with(Addon::M).with(Addon::Xkeccak);
        let layout = Layout::new_with_configuration(5, 15, 0, configuration).unwrap();
        let entries = FamilyEntry::of(configuration);
        let exponents: Vec<_> = entries
            .iter()
            .flat_map(|e| {
                let size = if e.kind == 2 { 10 } else { 0 };
                std::iter::once(size).chain((e.kind == 2).then_some(0))
            })
            .collect();
        let counts = MOpcode::ALL.map(|opcode| if opcode == MOpcode::MUL { 2049 } else { 0 });
        let base = FamilyDescriptor::new(&layout, 12, &entries, &exponents).unwrap();
        let unplaced = base.keccak_ports().first().unwrap().rects.last().unwrap();
        let index = base.placement().rects().iter().position(|r| r == unplaced);
        assert!(base
            .prefix_segments()
            .unwrap()
            .get(index.unwrap())
            .is_some_and(|segment| segment.packed_read));
        let staged = base.with_integer_counts(&counts).unwrap();
        let group = *staged.keccak_ports().first().unwrap().rects.last().unwrap();
        let words = |start: usize, width: usize| start / 64..(start + width).div_ceil(64);
        let group_words = words(group.column, 1 << group.log_columns);
        let in_trace_rows = group.row < 1 << 12;
        for chunk in staged
            .layout()
            .bytecode_ra()
            .iter()
            .chain(staged.layout().ram_ra())
        {
            let native = words(usize::from(chunk.start()), chunk.indicators());
            assert!(
                !in_trace_rows
                    || native.end <= group_words.start
                    || group_words.end <= native.start,
                "{group:?} shares a word with native indicators at {native:?}"
            );
        }
    }
}

#[cfg(all(test, feature = "test-utils"))]
#[path = "../hosting/integer_tests.rs"]
mod hosting_tests;
