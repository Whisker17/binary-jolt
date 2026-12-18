//! Conversion at the boundary with placement engines that still take domain exponents.
use super::*;
use crate::{admission::descriptor::DomainError, bitz::bigint::BigintHeader};
use binary_jolt_arith::family::capacity::{RecordEntries, RecordEntry, RecordType};
use std::borrow::Cow;

/// The slot projection remains for schedules and pinned images. Only the
/// original entries distinguish different reservations of the same height.
#[derive(Clone, Copy)]
pub(crate) struct NativeRecords<'a> {
    pub exponents: &'a [u8],
    pub entries: Option<&'a RecordEntries>,
}

impl<'a> From<&'a [u8]> for NativeRecords<'a> {
    fn from(exponents: &'a [u8]) -> Self {
        Self {
            exponents,
            entries: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Flags([u32; RecordType::COUNT]);

impl Default for Flags {
    fn default() -> Self {
        Self([0; RecordType::COUNT])
    }
}

fn flag_id(kind: u16, slot: usize) -> Option<usize> {
    match FamilyKind::from_code(kind)? {
        FamilyKind::GfMultiply => Some(0),
        FamilyKind::Keccak => Some(1 + slot),
        FamilyKind::CarrylessMultiply => Some(3),
        FamilyKind::StraddleLoad => Some(4),
        FamilyKind::StraddleStore => Some(5),
        FamilyKind::IntegerM | FamilyKind::Bigint | FamilyKind::Trap | FamilyKind::Rmw => None,
    }
}

impl Flags {
    /// Heights alone cannot distinguish a split across multiple classes.
    pub(crate) fn is_partial(&self) -> bool {
        self.0
            .iter()
            .enumerate()
            .any(|(id, &b)| b != 0 && (id >= 6 || !b.is_power_of_two()))
    }

    pub(crate) fn from_slots(
        slots: impl Iterator<Item = (FamilyEntry, u8)>,
    ) -> Result<Self, ProofDecodeError> {
        let mut flags = Self::default();
        let mut previous = None;
        for (entry, exponent) in slots {
            let slot = usize::from(previous == Some(entry.kind));
            previous = Some(entry.kind);
            if let Some(n) = exponent.checked_sub(1) {
                let id = flag_id(entry.kind, slot).ok_or(DomainError::Declarations)?;
                *flags.0.get_mut(id).ok_or(DomainError::Declarations)? = 1u32
                    .checked_shl(u32::from(n))
                    .ok_or(DomainError::Declarations)?;
            }
        }
        Ok(flags)
    }

    pub(crate) fn from_records<'a>(records: impl IntoIterator<Item = &'a RecordEntry>) -> Self {
        let mut flags = Self::default();
        for entry in records.into_iter().filter(|entry| !entry.ty().is_integer()) {
            if let Some(slot) = flags.0.get_mut(usize::from(entry.ty().id())) {
                *slot = entry.capacity();
            }
        }
        flags
    }

    pub(super) fn capacity(&self, kind: u16, slot: usize) -> u64 {
        let Some(id) = flag_id(kind, slot) else {
            return 0;
        };
        if kind == FamilyKind::Keccak.code() {
            return self.0.get(id).copied().map_or(0, u64::from);
        }
        self.0
            .iter()
            .enumerate()
            .filter_map(|(i, &capacity)| {
                (capacity != 0 && RecordType::from_id(i as u8)?.family().code() == kind)
                    .then_some(u64::from(capacity))
            })
            .sum()
    }

    pub(super) fn dyadic_tables(&self) -> bool {
        (0..6).filter_map(RecordType::from_id).all(|ty| {
            let slot = if let RecordType::Keccak(partition) = ty {
                partition.index()
            } else {
                0
            };
            let cap = self.capacity(ty.family().code(), slot);
            cap == 0 || cap.is_power_of_two()
        })
    }

    pub(crate) fn exponent(&self, kind: u16, slot: usize) -> u8 {
        let capacity = self.capacity(kind, slot);
        if capacity == 0 {
            return 0;
        }
        (capacity - 1).bit_width() as u8 + 1
    }

    pub(crate) fn entries(
        self,
        counts: &BigintHeader,
        capacities: &BigintHeader,
    ) -> Result<RecordEntries, ProofDecodeError> {
        self.with_arithmetic(counts, capacities, None)
    }

    fn with_arithmetic(
        self,
        counts: &BigintHeader,
        capacities: &BigintHeader,
        original: Option<&RecordEntries>,
    ) -> Result<RecordEntries, ProofDecodeError> {
        let mut classes = capacities
            .integer_counts
            .iter()
            .chain(&capacities.counts)
            .zip(counts.integer_counts.iter().chain(&counts.counts));
        let mut entries = Vec::new();
        for (id, native) in self.0.into_iter().enumerate() {
            let ty = RecordType::from_id(id as u8).ok_or(DomainError::Declarations)?;
            let (capacity, live) = if ty.is_integer() {
                let (&capacity, &live) = classes.next().ok_or(DomainError::Declarations)?;
                (capacity, Some(live))
            } else {
                let count = original
                    .and_then(|records| records.get(ty))
                    .and_then(|entry| entry.count());
                (
                    u64::from(native),
                    ty.has_count().then_some(u64::from(count.unwrap_or(native))),
                )
            };
            if capacity != 0 || live.is_some_and(|count| count != 0) {
                entries.push(
                    RecordEntry::new(
                        ty,
                        capacity.try_into().map_err(|_| DomainError::Declarations)?,
                        live.map(u32::try_from)
                            .transpose()
                            .map_err(|_| DomainError::Declarations)?,
                    )
                    .map_err(|_| DomainError::Declarations)?,
                );
            }
        }
        RecordEntries::new(entries).map_err(|_| DomainError::Declarations.into())
    }
}

impl FamilyDescriptor {
    pub(crate) fn live_counts(&self) -> BigintHeader {
        BigintHeader {
            integer_counts: self
                .integer
                .as_ref()
                .map(|m| *m.counts())
                .unwrap_or_default(),
            counts: self
                .bigint
                .as_ref()
                .map(|b| *b.counts())
                .unwrap_or_default(),
        }
    }

    pub(crate) fn flags(&self) -> Result<Flags, ProofDecodeError> {
        if let Some(flags) = self.partial_flags {
            return Ok(flags);
        }
        self.declarations.as_deref().map_or_else(
            || Flags::from_slots(self.families.iter().copied()),
            |records| Ok(Flags::from_records(records)),
        )
    }

    fn placed_capacities(&self) -> Result<BigintHeader, ProofDecodeError> {
        if self.bigint.is_some() {
            return self.bigint_capacities();
        }
        Ok(BigintHeader {
            counts: Default::default(),
            integer_counts: self
                .integer
                .as_ref()
                .map(|m| *m.capacities())
                .unwrap_or_default(),
        })
    }

    fn placed_records(&self) -> Result<RecordEntries, ProofDecodeError> {
        self.flags()?.with_arithmetic(
            &self.live_counts(),
            &self.placed_capacities()?,
            self.declarations.as_deref(),
        )
    }

    /// Keep native capacities and counts when arithmetic placement changes.
    pub(crate) fn refresh_records(&mut self) -> Result<(), ProofDecodeError> {
        if self.declarations.is_some() {
            self.bind_records(Arc::new(self.placed_records()?));
        }
        Ok(())
    }

    fn bind_records(&mut self, records: Arc<RecordEntries>) {
        if let Some(registration) = &mut self.registration {
            registration.placement_digest = None;
        }
        self.declarations = Some(records);
    }

    /// Reconstruct a producer declaration when the caller only supplied geometry.
    pub fn records(&self) -> Result<Cow<'_, RecordEntries>, ProofDecodeError> {
        if let Some(records) = self.declarations.as_deref() {
            return Ok(Cow::Borrowed(records));
        }
        self.placed_records().map(Cow::Owned)
    }
}

impl<S: BitsCommitmentScheme> CheckedInputs<'_, S> {
    /// Bind a census to the geometry admitted for its capacities. Legacy
    /// callers that do not yet retain raw flag counts can omit this step.
    pub fn with_record_entries(
        mut self,
        entries: RecordEntries,
    ) -> Result<Self, BinaryJoltVerifierError> {
        let previous = self.families.declarations.as_deref();
        if let Some(bound) = previous {
            if bound == &entries {
                return Ok(self);
            }
            let geometry = |e: &RecordEntry| (e.ty(), e.capacity());
            if !bound.iter().map(geometry).eq(entries.iter().map(geometry)) {
                return Err(BinaryJoltVerifierError::InvalidHeader(
                    DomainError::Declarations,
                ));
            }
        }
        let row = self
            .admitted_registration()
            .ok_or(DomainError::NotAdmitted)?;
        row.check_capacities(self.trace_exponent().get(), &entries)
            .map_err(BinaryJoltVerifierError::InvalidHeader)?;
        if Flags::from_records(&entries) != self.families.flags()? {
            return Err(BinaryJoltVerifierError::InvalidHeader(
                DomainError::Declarations,
            ));
        }
        let placed = self.families.live_counts();
        let capacities = self.families.placed_capacities()?;
        let mut live = placed;
        let mut entries_by_id = entries.iter().filter(|e| e.ty().is_integer());
        for (index, (slot, &b)) in live
            .integer_counts
            .iter_mut()
            .chain(&mut live.counts)
            .zip(capacities.integer_counts.iter().chain(&capacities.counts))
            .enumerate()
        {
            if b == 0 {
                continue;
            }
            let entry = entries_by_id
                .next()
                .filter(|e| usize::from(e.ty().id()) == 6 + index && u64::from(e.capacity()) == b)
                .ok_or(BinaryJoltVerifierError::InvalidHeader(
                    DomainError::Declarations,
                ))?;
            *slot = u64::from(entry.count().ok_or(ProofDecodeError::ProofShape)?);
        }
        if entries_by_id.next().is_some() {
            return Err(BinaryJoltVerifierError::InvalidHeader(
                DomainError::Declarations,
            ));
        }
        if live != placed {
            self.preprocessing.check_bigint_single(
                row,
                self.statement,
                self.trace_exponent(),
                &live,
                true,
            )?;
            self = self.bind_shape_counts(&live, &capacities)?;
        }
        self.bind_records(Arc::new(entries))?;
        Ok(self)
    }

    pub fn records(&self) -> Result<&RecordEntries, ProofDecodeError> {
        if let Some(entries) = self.families.declarations.as_deref() {
            return Ok(entries);
        }
        self.records
            .get_or_init(|| self.families.placed_records())
            .as_ref()
            .map_err(Clone::clone)
    }

    pub(super) fn check_producer_capacities(
        &self,
        row: &RegistrationDescriptor,
        header: &BigintHeader,
    ) -> Result<(), BinaryJoltVerifierError> {
        let records = self
            .producer_records(header)
            .map_err(|_| DomainError::Declarations)?;
        row.check_capacities(self.trace_exponent().get(), &records)
            .map_err(BinaryJoltVerifierError::InvalidHeader)
    }

    pub(crate) fn producer_records(
        &self,
        counts: &BigintHeader,
    ) -> Result<RecordEntries, ProofDecodeError> {
        self.families.flags()?.with_arithmetic(
            counts,
            counts,
            self.families.declarations.as_deref(),
        )
    }

    pub(crate) fn bind_records(
        &mut self,
        records: Arc<RecordEntries>,
    ) -> Result<(), BinaryJoltVerifierError> {
        self.families.bind_records(records);
        if self.families.straddle_records().iter().any(Option::is_some) {
            self.refresh_straddle_tiles()?;
        }
        Ok(())
    }
}
