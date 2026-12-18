//! Registered header fields and schedule selection for streamed execution proofs.

mod stream;
#[cfg(feature = "test-utils")]
pub use stream::advised_record_counts;
pub(crate) use stream::{
    admit, admit_request, advised_payload, read_header, staged_stream, ExecutionStream,
    StreamAdmission,
};
pub use stream::{
    advised_single_header, check_registered_execution_prefix_for, inspect, write_header,
    write_staged_header, Header,
};

use super::{bigint, Cursor, PortWire};
use crate::{
    admission::descriptor::{
        admission::{Frame, Prefix},
        envelope, DescriptorDigest, DomainError, RegistrationDescriptor,
    },
    advice::{AdviceError, AdviceIdentity, AdvicePolicy, CheckedAdvisedExecution},
    bitz::{bigint::BigintHeader, prepared::IntegerPreparation, proof::IntegerProof},
    commitment::{BitsCommitmentScheme, BitsGeometry},
    continuation::Role,
    error::{BinaryJoltVerifierError, ProofDecodeError},
    format::{FormatError, PendingRecords, ProofKind, RecordBlock},
    key::FamilyEntry,
    preprocessing::VerifierPreprocessing,
    statement::records::Flags,
    statement::{BigintSchedule, CheckedInputs, IntegerHeader, Statement},
};
use binary_jolt_arith::{
    family::capacity::{RecordEntries, RecordEntry, RecordType},
    Configuration, TraceExponent, FAMILIES,
};
use common::jolt_device::MemoryLayout;
use std::sync::Arc;

pub(super) struct NativeExecutionHeader {
    pub(super) log_T: TraceExponent,
    pub(super) log_K_ram: u8,
    pub(super) final_pc: u64,
    pub(super) records: Arc<RecordEntries>,
    pub(super) exponents: FamilyExponents,
    counts: Option<BigintHeader>,
    capacities: BigintHeader,
}

pub(super) struct RegisteredHeaderLayout {
    configuration: Configuration,
    log_T: TraceExponent,
}

pub(super) struct RegisteredHeader<R = PendingRecords> {
    log_T: TraceExponent,
    pub(super) log_K_ram: u8,
    pub(super) records: R,
    pub(super) exponents: FamilyExponents,
    pub(super) counts: BigintHeader,
    pub(super) capacities: BigintHeader,
    pub(super) final_pc: u64,
}

pub(super) struct FamilyExponents {
    bytes: [u8; FAMILIES.len() + 1],
    len: usize,
}

impl AsRef<[u8]> for FamilyExponents {
    fn as_ref(&self) -> &[u8] {
        self.bytes.split_at(self.len).0
    }
}

impl RegisteredHeaderLayout {
    pub(super) fn new(row: &RegistrationDescriptor, log_T: TraceExponent) -> Self {
        Self::for_configuration(row.fields().configuration, log_T)
    }

    pub(super) fn for_configuration(configuration: Configuration, log_T: TraceExponent) -> Self {
        Self {
            configuration,
            log_T,
        }
    }

    // The legacy geometry interface still requires one byte per logical slot,
    // including class placeholders. These bytes are never read from the stream.
    fn exponent_bytes(&self) -> usize {
        self.configuration.family_slots().count()
    }

    fn read_exponents(&self, flags: &Flags) -> FamilyExponents {
        let mut bytes = [0; FAMILIES.len() + 1];
        let mut previous = None;
        for (kind, byte) in self.configuration.family_slots().zip(&mut bytes) {
            *byte = flags.exponent(kind, usize::from(previous == Some(kind)));
            previous = Some(kind);
        }
        FamilyExponents {
            bytes,
            len: self.exponent_bytes(),
        }
    }

    pub(super) fn read(
        &self,
        cursor: &mut Cursor<'_>,
    ) -> Result<RegisteredHeader, ProofDecodeError> {
        let log_K_ram = cursor.ram_exponent()?;
        let mut remaining = 1_u64 << self.log_T.get();
        let records = RecordBlock::All.read_checked(
            &mut cursor.bytes,
            |ty| {
                self.configuration
                    .families()
                    .any(|kind| kind == ty.family().code())
            },
            |entry| {
                remaining = remaining
                    .checked_sub(u64::from(entry.capacity()))
                    .ok_or(DomainError::Resource("live cycles"))?;
                Ok(())
            },
        )?;
        let final_pc = cursor.word()?;
        let flags = Flags::from_records(records.iter());
        let (counts, capacities) = Self::classes(records.iter())?;
        Ok(RegisteredHeader {
            log_T: self.log_T,
            log_K_ram,
            exponents: self.read_exponents(&flags),
            records,
            counts,
            capacities,
            final_pc,
        })
    }

    // Native tiles read their counts directly from the retained record block.
    // The arithmetic planners also need dense census and capacity vectors.
    fn classes<'e>(
        entries: impl Iterator<Item = &'e RecordEntry>,
    ) -> Result<(BigintHeader, BigintHeader), ProofDecodeError> {
        #[cfg(any(test, feature = "test-utils"))]
        super::header_probe::record_class_header();
        let mut counts = BigintHeader {
            counts: Default::default(),
            integer_counts: Default::default(),
        };
        let mut capacities = counts;
        for entry in entries {
            if let Some(count) = entry.count() {
                let count = u64::from(count);
                let slots = match entry.ty() {
                    RecordType::M(op) => counts
                        .integer_counts
                        .get_mut(op as usize)
                        .zip(capacities.integer_counts.get_mut(op as usize)),
                    RecordType::Bigint(f) => counts
                        .counts
                        .get_mut(usize::from(f.index()))
                        .zip(capacities.counts.get_mut(usize::from(f.index()))),
                    RecordType::GfMultiply(_)
                    | RecordType::Keccak(_)
                    | RecordType::CarrylessMultiply(_)
                    | RecordType::StraddleLoad(_)
                    | RecordType::StraddleStore(_) => continue,
                };
                let (live, capacity) = slots.ok_or(ProofDecodeError::ProofShape)?;
                *live = count;
                *capacity = u64::from(entry.capacity());
            }
        }
        Ok((counts, capacities))
    }

    #[cfg(test)]
    pub(super) fn write(
        &self,
        out: &mut Vec<u8>,
        ram: u8,
        exponents: &[u8],
        counts: &BigintHeader,
        pc: u64,
    ) -> Result<(), ProofDecodeError> {
        let families = FamilyEntry::of(self.configuration);
        let flags = Flags::from_slots(
            FamilyEntry::exponent_entries(&families).zip(exponents.iter().copied()),
        )?;
        out.push(ram);
        RecordBlock::All.write(&flags.entries(counts, counts)?, out);
        out.extend(pc.to_le_bytes());
        Ok(())
    }
}

pub(super) fn check_execution_route<S: BitsCommitmentScheme>(
    kind: ProofKind,
    preprocessing: &VerifierPreprocessing<S>,
) -> Result<(), FormatError> {
    if kind != expected_execution_kind(preprocessing) {
        return Err(FormatError::DisallowedKind(kind as u8));
    }
    Ok(())
}

pub(super) fn expected_execution_kind<S: BitsCommitmentScheme>(
    preprocessing: &VerifierPreprocessing<S>,
) -> ProofKind {
    execution_kind(preprocessing.program().metadata().profile.configuration())
}

fn execution_kind(configuration: Configuration) -> ProofKind {
    if configuration.xbigint() {
        ProofKind::Bigint
    } else if configuration.m() {
        ProofKind::Integer
    } else {
        ProofKind::RegisteredNative
    }
}

fn read_execution_kind(
    bytes: &[u8],
    native: ProofKind,
    policy: AdvicePolicy,
    bare_allowed: bool,
) -> Result<(ProofKind, &[u8]), FormatError> {
    let (kind, payload) = ProofKind::inspect(bytes)?;
    if (kind == native && policy != AdvicePolicy::Require && bare_allowed)
        || (kind == ProofKind::Advised && policy != AdvicePolicy::Forbid)
    {
        Ok((kind, payload))
    } else {
        Err(FormatError::DisallowedKind(kind as u8))
    }
}

fn read_registered_header<S: BitsCommitmentScheme>(
    cursor: &mut Cursor<'_>,
    preprocessing: &VerifierPreprocessing<S>,
    statement: &Statement,
    log_T: TraceExponent,
    row: &RegistrationDescriptor,
) -> Result<RegisteredHeader, BinaryJoltVerifierError> {
    if let Some(chunk) = &statement.continuation {
        // Joint rows select their profile when the first frame supplies its trace exponent.
        if !row.uses_joint_continuation_budget() {
            preprocessing.check_default_integer_continuation_with_registration(
                statement,
                log_T,
                Some(row),
            )?;
        }
        chunk.check_cycles(log_T)?;
    }
    let layout = RegisteredHeaderLayout::new(row, log_T);
    layout.read(cursor).map_err(|error| {
        let ProofDecodeError::Descriptor(domain) = error else {
            return error.into();
        };
        if domain == DomainError::Resource("live cycles")
            && row.fields().configuration.xbigint()
            && (statement.role() == Role::Single || !row.uses_joint_continuation_budget())
        {
            BinaryJoltVerifierError::Descriptor(DomainError::Declarations)
        } else {
            BinaryJoltVerifierError::InvalidHeader(domain)
        }
    })
}

pub(crate) fn check_kind<'a, S: BitsCommitmentScheme>(
    bytes: &'a [u8],
    preprocessing: &VerifierPreprocessing<S>,
    policy: AdvicePolicy,
) -> Result<(ProofKind, &'a [u8]), BinaryJoltVerifierError> {
    read_execution_kind(
        bytes,
        expected_execution_kind(preprocessing),
        policy,
        !preprocessing.requires_advice_envelope(),
    )
    .map_err(|error| stream::format_error(bytes.len(), error))
}

fn read_native_fields<'a, S: BitsCommitmentScheme>(
    preprocessing: &VerifierPreprocessing<S>,
    statement: &Statement,
    frame: &Frame<'a>,
    row: &RegistrationDescriptor,
    advised: bool,
    cursor: &mut Cursor<'a>,
) -> Result<NativeExecutionHeader, BinaryJoltVerifierError> {
    let header = read_registered_header(cursor, preprocessing, statement, frame.log_T, row)?;
    admit_fields(
        header,
        preprocessing,
        statement,
        row,
        advised,
        frame.kind(),
        PendingRecords::finish,
    )
}

fn admit_fields<S: BitsCommitmentScheme, R>(
    header: RegisteredHeader<R>,
    preprocessing: &VerifierPreprocessing<S>,
    statement: &Statement,
    row: &RegistrationDescriptor,
    advised: bool,
    kind: ProofKind,
    finish: impl FnOnce(R) -> Result<RecordEntries, ProofDecodeError>,
) -> Result<NativeExecutionHeader, BinaryJoltVerifierError> {
    let arithmetic = matches!(kind, ProofKind::Integer | ProofKind::Bigint);
    if arithmetic {
        CheckedInputs::check_header_continuation(
            preprocessing,
            statement,
            header.log_T,
            header.log_K_ram,
            header.exponents.as_ref(),
            Some(row),
        )?;
        // Reject a malformed PC before the pending stack block becomes an owned list.
        CheckedInputs::check_header(
            preprocessing,
            statement,
            header.log_T,
            header.log_K_ram,
            header.final_pc,
        )?;
    }
    let records = finish(header.records)?;
    row.check_capacities(header.log_T.get(), &records)
        .map_err(BinaryJoltVerifierError::InvalidHeader)?;
    let keys = &preprocessing.program().metadata().families;
    if !FamilyEntry::admit_records(keys, &records) {
        return Err(BinaryJoltVerifierError::InvalidHeader(
            DomainError::Declarations,
        ));
    }
    if arithmetic {
        preprocessing.check_bigint_single(row, statement, header.log_T, &header.counts, advised)?;
    }
    Ok(NativeExecutionHeader {
        log_T: header.log_T,
        log_K_ram: header.log_K_ram,
        final_pc: header.final_pc,
        exponents: header.exponents,
        records: Arc::new(records),
        counts: arithmetic.then_some(header.counts),
        capacities: header.capacities,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use binary_jolt_arith::Addon;

    // keep: (d) per-class counts share family geometry but leave omitted classes empty
    #[test]
    #[expect(clippy::unwrap_used, reason = "the class fixture fits the trace")]
    fn sparse_native_classes() {
        let configuration = Configuration::ALL_ON.with(Addon::Xbigint);
        let layout =
            RegisteredHeaderLayout::for_configuration(configuration, TraceExponent::literal::<5>());
        let entries = RecordEntries::new(
            [
                (RecordType::GfMultiply(0), 4, 1),
                (RecordType::GfMultiply(2), 3, 3),
                (RecordType::CarrylessMultiply(2), 5, 0),
                (RecordType::StraddleLoad(25), 1, 1),
                (RecordType::StraddleStore(10), 2, 1),
            ]
            .map(|(ty, cap, live)| RecordEntry::new(ty, cap, Some(live)).unwrap()),
        )
        .unwrap();
        let mut bytes = vec![5];
        RecordBlock::All.write(&entries, &mut bytes);
        bytes.extend(0_u64.to_le_bytes());
        let decoded = layout.read(&mut Cursor { bytes: &bytes }).unwrap();
        assert_eq!(decoded.exponents.as_ref(), [4, 0, 0, 0, 4, 0, 1, 2]);
        assert_eq!(decoded.records.finish().unwrap(), entries);
        let mut keys = FamilyEntry::of(configuration);
        keys.first_mut().unwrap().n_max = 2;
        assert!(!FamilyEntry::admit_records(&keys, &entries));
    }

    // keep: (d) the logical exponent order includes class zeroes on every configuration
    #[test]
    #[expect(clippy::unwrap_used, reason = "the header vectors use valid exponents")]
    fn sparse_records_project_to_fixed_keccak_slots() {
        let rv64i = Configuration::RV64I;
        let all = Configuration::ALL_ON.with(Addon::Xbigint);
        let keccak = rv64i.with(Addon::Xkeccak);
        let cases: [(Configuration, &[u8], &[u8]); 8] = [
            (rv64i, &[], &[]),
            (rv64i.with(Addon::M), &[], &[0]),
            (rv64i.with(Addon::Zicclsm), &[1, 2], &[1, 2]),
            (keccak, &[0, 0], &[0, 0]),
            (keccak, &[10, 0], &[10, 0]),
            (keccak, &[0, 11], &[0, 11]),
            (keccak, &[10, 11], &[10, 11]),
            (all, &[1, 10, 11, 2, 3, 4], &[1, 10, 11, 0, 2, 0, 3, 4]),
        ];
        let trace = TraceExponent::literal::<11>();
        for (configuration, wire, logical) in cases {
            let layout = RegisteredHeaderLayout::for_configuration(configuration, trace);
            let mut out = Vec::new();
            let counts = BigintHeader {
                counts: Default::default(),
                integer_counts: Default::default(),
            };
            layout.write(&mut out, 5, logical, &counts, 0).unwrap();
            let mut cursor = Cursor { bytes: &out };
            let decoded = layout.read(&mut cursor).unwrap();
            assert_eq!(
                (decoded.exponents.as_ref(), cursor.bytes),
                (logical, &[][..])
            );
            assert_eq!(
                decoded.records.iter().count(),
                wire.iter().filter(|&&e| e != 0).count()
            );
            for bytes in (0..out.len()).map(|end| out.split_at(end).0) {
                assert!(layout.read(&mut Cursor { bytes }).is_err());
            }
        }
    }
}
