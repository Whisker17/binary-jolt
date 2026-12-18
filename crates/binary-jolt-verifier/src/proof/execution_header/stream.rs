//! Packed statement fields end at an aligned boundary before any transcript message.

use super::*;
use crate::{
    admission::wire_bound::OpeningWireBound,
    advice::{reduction, AdviceRegion, AdvisedExecutionBinding},
    join::chunk_index_in_horizon,
    proof::{
        resources::{native_wire_bound, staged_frontend},
        stream::Stream,
    },
    statement::{records::NativeRecords, GeneratedSingleRoute, PinnedIntegerRecipe},
    transcript::BinaryJoltVerifierTranscript,
    verifier::ByteAdmission,
};

type ResultOf<T> = Result<T, BinaryJoltVerifierError>;

struct Advice {
    horizon: u32,
    digest: [u8; 32],
    identity: AdviceIdentity,
}

/// The inspected statement data does not authenticate the proof body.
pub struct Header<'a, Budget = u64> {
    native: NativeExecutionHeader,
    advice: Option<Advice>,
    offset: usize,
    body: &'a [u8],
    bound: Budget,
    parameter_set: u8,
}

impl<Budget> Header<'_, Budget> {
    pub fn log_T(&self) -> TraceExponent {
        self.native.log_T
    }

    pub fn log_K_ram(&self) -> u8 {
        self.native.log_K_ram
    }

    pub fn final_pc(&self) -> u64 {
        self.native.final_pc
    }

    pub fn records(&self) -> &RecordEntries {
        &self.native.records
    }

    pub fn into_records(self) -> RecordEntries {
        Arc::unwrap_or_clone(self.native.records)
    }

    pub fn exponents(&self) -> &[u8] {
        self.native.exponents.as_ref()
    }

    pub fn counts(&self) -> Option<&BigintHeader> {
        self.native.counts.as_ref()
    }

    pub fn advice(&self) -> Option<AdvisedExecutionBinding<'_>> {
        self.advice.as_ref().map(|a| AdvisedExecutionBinding {
            n_max: a.horizon,
            digest: &a.digest,
            identity: &a.identity,
        })
    }

    pub fn body_offset(&self) -> usize {
        self.offset
    }

    pub fn parameter_set(&self) -> u8 {
        self.parameter_set
    }
}

pub(crate) struct ExecutionStream<'a, 'wire> {
    pub(crate) stream: Stream<'wire>,
    pub(crate) parameter_set: u8,
    pub(crate) advice: Option<AdvisedExecutionBinding<'a>>,
}

impl<'a> Header<'a> {
    pub(crate) fn execution_stream(&self) -> ExecutionStream<'_, 'a> {
        ExecutionStream {
            stream: self.stream(),
            parameter_set: self.parameter_set,
            advice: self.advice(),
        }
    }

    pub fn byte_bound(&self) -> u64 {
        self.bound
    }

    pub fn stream(&self) -> Stream<'a> {
        Stream::new(self.body, self.offset)
    }
}

fn padded(bytes: &[u8], total: usize) -> ResultOf<&[u8]> {
    let at = total
        .checked_sub(bytes.len())
        .ok_or(ProofDecodeError::Length)?;
    let error = |error| BinaryJoltVerifierError::Wire { at, error };
    let (pad, body) = bytes
        .split_at_checked(at.wrapping_neg() & 7)
        .ok_or_else(|| error(ProofDecodeError::Truncated))?;
    if pad.iter().any(|&b| b != 0) {
        return Err(error(ProofDecodeError::ProofShape));
    }
    Ok(body)
}

fn truncated(at: usize) -> BinaryJoltVerifierError {
    BinaryJoltVerifierError::Wire {
        at,
        error: ProofDecodeError::Truncated,
    }
}

fn at_field(at: usize, error: ProofDecodeError) -> BinaryJoltVerifierError {
    if error == ProofDecodeError::Truncated {
        truncated(at)
    } else {
        error.into()
    }
}

struct AdvicePrefix<'a> {
    horizon: u32,
    digest: &'a [u8; 32],
    region: AdviceRegion,
    encoded: &'a [u8],
}

fn read_advice<'a>(
    payload: &'a [u8],
    total: usize,
    index: u32,
    layout: &MemoryLayout,
) -> ResultOf<(AdvicePrefix<'a>, &'a [u8])> {
    let (horizon, payload) = payload
        .split_first_chunk::<4>()
        .ok_or_else(|| truncated(total - payload.len()))?;
    let horizon = u32::from_le_bytes(*horizon);
    if !chunk_index_in_horizon(index, horizon) {
        return Err(AdviceError::Encoding.into());
    }
    let (digest, payload) = payload
        .split_first_chunk::<32>()
        .ok_or_else(|| truncated(total - payload.len()))?;
    let (region, encoded, rest) = AdviceIdentity::read_header_fields(payload, layout, |offset| {
        truncated(total - payload.len() + offset)
    })?;
    Ok((
        AdvicePrefix {
            horizon,
            digest,
            region,
            encoded,
        },
        padded(rest, total)?,
    ))
}

pub(super) fn format_error(total: usize, error: FormatError) -> BinaryJoltVerifierError {
    if error == FormatError::Truncated {
        truncated(match total {
            0..=3 => 0,
            4..=7 => 4,
            _ => 8,
        })
    } else {
        error.into()
    }
}

/// Checks the registration digest and trace exponent before replaying the program key.
/// The loader must first admit the descriptor locally.
pub fn check_registered_execution_prefix_for(
    bytes: &[u8],
    (_, index): (Role, u32),
    layout: &MemoryLayout,
    configuration: Configuration,
    descriptor: DescriptorDigest,
    policy: AdvicePolicy,
) -> ResultOf<TraceExponent> {
    let expected = execution_kind(configuration);
    let (kind, payload) = read_execution_kind(bytes, expected, policy, true)
        .map_err(|e| format_error(bytes.len(), e))?;
    let native = if kind == ProofKind::Advised {
        read_advice(payload, bytes.len(), index, layout)?.1
    } else {
        payload
    };
    let body = envelope::read_digest(native, descriptor)
        .map_err(|e| at_field(bytes.len() - native.len(), e))?;
    let (log_T, _) = crate::proof::read_trace_exponent(body, None)
        .map_err(|e| at_field(bytes.len() - body.len(), e))?;
    Ok(log_T)
}

pub(crate) fn advised_payload<'a>(bytes: &'a [u8], statement: &Statement) -> ResultOf<&'a [u8]> {
    let payload = ProofKind::Advised
        .read(bytes)
        .map_err(|e| format_error(bytes.len(), e))?;
    let index = statement
        .continuation
        .as_ref()
        .map_or(0, |chunk| chunk.index());
    let (_, native) = read_advice(payload, bytes.len(), index, &statement.device.memory_layout)?;
    Ok(native)
}

/// Reads the unauthenticated advice identity and dimensions of a single execution.
pub fn advised_single_header<S: BitsCommitmentScheme>(
    bytes: &[u8],
    preprocessing: &VerifierPreprocessing<S>,
    statement: &Statement,
) -> ResultOf<(AdviceIdentity, TraceExponent, u8, u64)> {
    let (header, _) = admit_request(
        bytes,
        preprocessing,
        statement,
        AdvicePolicy::Require,
        None,
        StreamAdmission::Single(ByteAdmission::Execution),
    )?;
    let native = header.native;
    Ok((
        header.advice.ok_or(AdviceError::Required)?.identity,
        native.log_T,
        native.log_K_ram,
        native.final_pc,
    ))
}

/// Live counts, ceilings, compiled placement and rebound counts of a proved block chunk.
#[cfg(feature = "test-utils")]
pub fn advised_record_counts<S: BitsCommitmentScheme>(
    bytes: &[u8],
    preprocessing: &VerifierPreprocessing<S>,
    statement: &Statement,
) -> ResultOf<[BigintHeader; 4]> {
    let (header, checked) = admit(bytes, preprocessing, statement, AdvicePolicy::Require, None)?;
    let [placed, bound] = checked
        .shape_record_counts()
        .ok_or(ProofDecodeError::ProofShape)?;
    Ok([
        header.native.counts.ok_or(ProofDecodeError::ProofShape)?,
        header.native.capacities,
        placed,
        bound,
    ])
}

/// Read the header and check the total byte budget without touching the body.
pub fn inspect<'a, S: BitsCommitmentScheme>(
    bytes: &'a [u8],
    preprocessing: &VerifierPreprocessing<S>,
    statement: &Statement,
) -> ResultOf<Header<'a>> {
    admit(bytes, preprocessing, statement, AdvicePolicy::Permit, None).map(|(header, _)| header)
}

pub(crate) fn admit<'a, 's, S: BitsCommitmentScheme>(
    bytes: &'a [u8],
    preprocessing: &'s VerifierPreprocessing<S>,
    statement: &'s Statement,
    policy: AdvicePolicy,
    common: Option<&CheckedAdvisedExecution>,
) -> ResultOf<(Header<'a>, CheckedInputs<'s, S>)> {
    admit_request(
        bytes,
        preprocessing,
        statement,
        policy,
        common,
        StreamAdmission::Inspect,
    )
}

pub(crate) enum StreamAdmission {
    Inspect,
    Single(ByteAdmission),
    Chunk(Option<PinnedIntegerRecipe>),
}

impl StreamAdmission {
    fn check<'a, S: BitsCommitmentScheme>(
        self,
        bytes: &'a [u8],
        preprocessing: &VerifierPreprocessing<S>,
        statement: &Statement,
        policy: AdvicePolicy,
    ) -> ResultOf<(ProofKind, &'a [u8], Option<PinnedIntegerRecipe>)> {
        let integer = matches!(
            self,
            Self::Single(ByteAdmission::Integer | ByteAdmission::PinnedInteger(_))
        );
        let (kind, payload) = if integer {
            ProofKind::inspect(bytes).map_err(|e| format_error(bytes.len(), e))?
        } else {
            check_kind(bytes, preprocessing, policy)?
        };
        if integer {
            if kind != ProofKind::Integer {
                return Err(FormatError::DisallowedKind(kind as u8).into());
            }
            check_execution_route(kind, preprocessing)?;
            preprocessing.check_advice_profile(false)?;
            policy.check(false)?;
        }
        let recipe = match self {
            Self::Single(ByteAdmission::Execution) if statement.continuation.is_some() => {
                return Err(BinaryJoltVerifierError::ContinuationRequiresJoin);
            }
            Self::Single(ByteAdmission::PinnedInteger(recipe)) => Some(recipe),
            Self::Chunk(Some(_)) if statement.continuation.is_none() => {
                return Err(DomainError::Context("advised continuation registration").into());
            }
            Self::Chunk(recipe) => recipe,
            Self::Inspect | Self::Single(ByteAdmission::Execution | ByteAdmission::Integer) => None,
        };
        Ok((kind, payload, recipe))
    }
}

pub(crate) fn admit_request<'a, 's, S: BitsCommitmentScheme>(
    bytes: &'a [u8],
    preprocessing: &'s VerifierPreprocessing<S>,
    statement: &'s Statement,
    policy: AdvicePolicy,
    common: Option<&CheckedAdvisedExecution>,
    admission: StreamAdmission,
) -> ResultOf<(Header<'a>, CheckedInputs<'s, S>)> {
    read_header(bytes, preprocessing, statement, policy, common, admission)?
        .admit(preprocessing, statement)
}

// A flat join checks every public endpoint and the package profile before
// preparing local plans. Only an admitted header can open a body stream.
pub(crate) struct Pending {
    row: RegistrationDescriptor,
    recipe: Option<PinnedIntegerRecipe>,
}

pub(crate) fn read_header<'a, 's, S: BitsCommitmentScheme>(
    bytes: &'a [u8],
    preprocessing: &'s VerifierPreprocessing<S>,
    statement: &'s Statement,
    policy: AdvicePolicy,
    common: Option<&CheckedAdvisedExecution>,
    admission: StreamAdmission,
) -> ResultOf<Header<'a, Pending>> {
    let single = matches!(admission, StreamAdmission::Single(_));
    let (kind, payload, recipe) = admission.check(bytes, preprocessing, statement, policy)?;
    let (advice, payload) = if kind == ProofKind::Advised {
        let index = statement
            .continuation
            .as_ref()
            .map_or(0, |chunk| chunk.index());
        let (fields, native) =
            read_advice(payload, bytes.len(), index, &statement.device.memory_layout)?;
        let advice = Advice {
            horizon: fields.horizon,
            digest: *fields.digest,
            identity: AdviceIdentity::from_header(fields.region, fields.encoded)?,
        };
        (Some(advice), native)
    } else {
        (None, payload)
    };
    let kind = expected_execution_kind(preprocessing);
    let mut row =
        CheckedInputs::package_row(preprocessing, statement, advice.is_some(), common, None)?
            .ok_or(DomainError::NotAdmitted)?;
    if let Some(fields) = &advice {
        row.validate_statement_caps(
            statement,
            Some(fields.identity.region().byte_length()),
            Some(fields.horizon),
        )
        .map_err(|_| AdviceError::Admission)?;
    }
    let at = bytes.len() - payload.len();
    let prefix = Prefix::read(kind, payload).map_err(|e| at_field(at, e))?;
    let frame = if let Some(recipe) = &recipe {
        let binding = (recipe, preprocessing.key().map(|key| key.digest()));
        *prefix
            .admit(Some(row.clone()), Some(binding))
            .map_err(|e| at_field(at + 32, e))?
            .frame()
    } else {
        prefix.check(Some(&row)).map_err(|e| at_field(at + 32, e))?
    };
    if statement.role() == Role::First && common.is_none() {
        row.select_profile(
            preprocessing.admission(),
            preprocessing.program().mode(),
            frame.log_T.get(),
        )?;
    }
    let mut cursor = Cursor {
        bytes: frame.body(),
    };
    let native = read_native_fields(
        preprocessing,
        statement,
        &frame,
        &row,
        advice.is_some(),
        &mut cursor,
    )
    .map_err(|error| {
        if let BinaryJoltVerifierError::ProofDecode(
            error @ (ProofDecodeError::Truncated | ProofDecodeError::ProofShape),
        ) = error
        {
            BinaryJoltVerifierError::Wire {
                at: bytes.len() - cursor.bytes.len(),
                error,
            }
        } else {
            error
        }
    })?;
    // Integer continuations must pass their registration and certification checks first.
    if single && statement.continuation.is_some() {
        return Err(BinaryJoltVerifierError::ContinuationRequiresJoin);
    }
    let body = padded(cursor.bytes, bytes.len())?;
    let offset = bytes.len() - body.len();
    let parameter_set =
        u8::try_from(row.fields().parameter_set).map_err(|_| ProofDecodeError::Scheme)?;
    Ok(Header {
        native,
        advice,
        offset,
        body,
        parameter_set,
        bound: Pending { row, recipe },
    })
}

impl<'a> Header<'a, Pending> {
    pub(crate) fn admit<'s, S: BitsCommitmentScheme>(
        self,
        preprocessing: &'s VerifierPreprocessing<S>,
        statement: &'s Statement,
    ) -> ResultOf<(Header<'a>, CheckedInputs<'s, S>)> {
        let Header {
            native,
            advice,
            offset,
            body,
            parameter_set,
            bound: Pending { row, recipe },
        } = self;
        let kind = expected_execution_kind(preprocessing);
        let mut checked = native.admit_stream(
            preprocessing,
            statement,
            &row,
            kind,
            advice.is_some(),
            recipe,
        )?;
        checked = native.bind_counts(checked)?;
        if checked.families().registration_parameter_set() != Some(u16::from(parameter_set)) {
            return Err(ProofDecodeError::Scheme.into());
        }
        if advice.is_some() {
            use crate::advice::check_trace_context_with_registration;
            check_trace_context_with_registration(&checked, parameter_set, &row)?;
        }
        let bound = budget(&checked, kind, offset, parameter_set, advice.as_ref())?;
        check_length(offset + body.len(), bound)?;
        Ok((
            Header {
                native,
                advice,
                offset,
                body,
                bound,
                parameter_set,
            },
            checked,
        ))
    }
}

fn check_length(length: usize, bound: u64) -> ResultOf<()> {
    if u64::try_from(length).is_ok_and(|length| length <= bound) {
        Ok(())
    } else {
        Err(BinaryJoltVerifierError::Wire {
            at: 0,
            error: ProofDecodeError::Length,
        })
    }
}

impl<'s, S: BitsCommitmentScheme> CheckedInputs<'s, S> {
    /// Admit the producer's complete declarations before selecting a layout.
    /// Reserved arithmetic classes keep their capacity even with zero live calls.
    pub fn of_record_header(
        preprocessing: &'s VerifierPreprocessing<S>,
        statement: &'s Statement,
        log_T: TraceExponent,
        log_K_ram: u8,
        records: RecordEntries,
        final_pc: u64,
        advised: bool,
    ) -> ResultOf<Self> {
        let row = Self::package_row(preprocessing, statement, advised, None, Some(log_T))?
            .ok_or(DomainError::NotAdmitted)?;
        let layout = RegisteredHeaderLayout::new(&row, log_T);
        let (counts, capacities) = RegisteredHeaderLayout::classes(records.iter())?;
        let header = RegisteredHeader {
            log_T,
            log_K_ram,
            final_pc,
            counts,
            capacities,
            exponents: layout.read_exponents(&Flags::from_records(&records)),
            records,
        };
        let kind = expected_execution_kind(preprocessing);
        let native = admit_fields(header, preprocessing, statement, &row, advised, kind, Ok)?;
        let checked = native.admit_stream(preprocessing, statement, &row, kind, advised, None)?;
        native.bind_counts(checked)
    }
}

impl NativeExecutionHeader {
    fn bind_counts<'s, S: BitsCommitmentScheme>(
        &self,
        mut checked: CheckedInputs<'s, S>,
    ) -> ResultOf<CheckedInputs<'s, S>> {
        if let Some(counts) = &self.counts {
            checked = checked.bind_shape_counts(counts, &self.capacities)?;
        }
        checked.bind_records(Arc::clone(&self.records))?;
        Ok(checked)
    }

    fn admit_stream<'s, S: BitsCommitmentScheme>(
        &self,
        preprocessing: &'s VerifierPreprocessing<S>,
        statement: &'s Statement,
        row: &RegistrationDescriptor,
        kind: ProofKind,
        advised: bool,
        recipe: Option<PinnedIntegerRecipe>,
    ) -> ResultOf<CheckedInputs<'s, S>> {
        let Some(counts) = self.counts.as_ref() else {
            if recipe.is_some() {
                return Err(ProofDecodeError::ProofShape.into());
            }
            let families = CheckedInputs::admit_native_records(
                preprocessing,
                statement,
                self.log_T,
                self.log_K_ram,
                NativeRecords {
                    exponents: self.exponents.as_ref(),
                    entries: Some(&self.records),
                },
                self.final_pc,
                Some(row),
            )?;
            return CheckedInputs::pack_admitted_header(
                preprocessing,
                statement,
                self.final_pc,
                families,
                Some(row),
            );
        };
        if recipe.is_some() && !PinnedIntegerRecipe::supports_records(self.records.iter()) {
            return Err(ProofDecodeError::ProofShape.into());
        }
        let integer = IntegerHeader {
            log_T: self.log_T,
            log_K_ram: self.log_K_ram,
            native: NativeRecords {
                exponents: self.exponents.as_ref(),
                entries: Some(&self.records),
            },
            final_pc: self.final_pc,
            counts: &self.capacities.integer_counts,
        };
        if let (ProofKind::Bigint, Some(pinned)) = (kind, recipe.as_ref()) {
            pinned.check_bigint(statement, counts, &integer, row)?;
        }
        #[cfg(any(test, feature = "test-utils"))]
        crate::proof::header_probe::record_count_geometry();
        if let Some(recipe) = recipe {
            if kind == ProofKind::Integer {
                return CheckedInputs::of_pinned_integer_header(
                    preprocessing,
                    statement,
                    integer,
                    row,
                    recipe,
                );
            }
            let schedule = BigintSchedule::Pinned(&recipe, &integer);
            let unported = CheckedInputs::of_unported_header_with_registration(
                preprocessing,
                statement,
                integer.log_T,
                integer.log_K_ram,
                integer.native,
                integer.final_pc,
                Some(row),
            )?;
            return unported.with_key_bigint_schedule(*counts, schedule, row);
        } else if kind == ProofKind::Integer
            && statement.continuation.is_none()
            && PinnedIntegerRecipe::supports_records(self.records.iter())
        {
            let route = if advised {
                GeneratedSingleRoute::Advised
            } else {
                GeneratedSingleRoute::Bare
            };
            if let Some(entry) =
                preprocessing.generated_integer_for_header(row, statement, &integer, route)?
            {
                let preparation = entry.prepare().map_err(|_| {
                    BinaryJoltVerifierError::ProofShape(ProofDecodeError::ProofShape)
                })?;
                return CheckedInputs::of_generated_integer_header(
                    preprocessing,
                    statement,
                    integer,
                    row,
                    entry,
                    preparation,
                );
            }
        }
        if kind == ProofKind::Integer {
            CheckedInputs::of_integer_header_with_registration(
                preprocessing,
                statement,
                integer,
                Some(row),
                IntegerPreparation::Plan,
            )
        } else {
            CheckedInputs::of_capacity_shape(
                preprocessing,
                statement,
                &integer,
                row,
                self.capacities,
            )
        }
    }
}

fn budget<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    kind: ProofKind,
    offset: usize,
    parameter_set: u8,
    advice: Option<&Advice>,
) -> ResultOf<u64> {
    let shape = checked.program_shape();
    let families = checked.families();
    let (front, keccak) = staged_frontend(
        shape,
        families,
        checked.role(),
        checked.hosting()?.as_ref(),
        PortWire::of_checked(checked),
    )?;
    let backend = S::trace_backend_bound(
        BitsGeometry {
            log_rows: families.placement().log_rows(),
        },
        shape.static_geometry(),
        checked.layout().configuration(),
        parameter_set,
    )?
    .ok_or(ProofDecodeError::Scheme)?;
    let arithmetic = match kind {
        ProofKind::Bigint => bigint::payload_bound(checked)?,
        ProofKind::Integer => IntegerProof::wire_bound(&checked.integer_context()?)?,
        ProofKind::RegisteredNative => 0,
        ProofKind::Advised | ProofKind::StagedNative | ProofKind::Arithmetic => {
            return Err(ProofDecodeError::ProofShape.into())
        }
    };
    let native = native_wire_bound(
        u64::try_from(offset).map_err(|_| ProofDecodeError::Length)?,
        &front,
        keccak.as_ref(),
        &backend,
        arithmetic,
    )?;
    let Some(fields) = advice.filter(|_| !checked.role().has_input()) else {
        return Ok(native);
    };
    let region = fields.identity.region();
    let reduction = reduction::wire_bound::<BinaryJoltVerifierTranscript<'static>>(&region)
        .map_err(AdviceError::from)?;
    let opening =
        OpeningWireBound::for_schedule(&region.schedule()?).map_err(|_| AdviceError::Encoding)?;
    native
        .checked_add(reduction)
        .and_then(|n| n.checked_add(opening.bytes))
        .ok_or_else(|| ProofDecodeError::Length.into())
}

fn staged_row<'a, S: BitsCommitmentScheme>(
    checked: &'a CheckedInputs<'_, S>,
) -> ResultOf<&'a RegistrationDescriptor> {
    if checked.continuation().is_some() {
        return Err(BinaryJoltVerifierError::ContinuationRequiresJoin);
    }
    checked.preprocessing().check_advice_profile(false)?;
    let row = checked
        .admitted_registration()
        .ok_or(DomainError::NotAdmitted)?;
    let families = checked.families();
    let config = checked.layout().configuration();
    if families.registration_digest() != Some(row.digest())
        || (config.m() && families.integer_placement().is_none())
        || (config.xbigint() && families.bigint_placement().is_none())
    {
        return Err(ProofDecodeError::ProofShape.into());
    }
    row.check_capacities(checked.trace_exponent().get(), checked.records()?)
        .map_err(BinaryJoltVerifierError::InvalidHeader)?;
    Ok(row)
}

/// A standalone staged proof carries the flag projection. The checked
/// context supplies the integer declarations and the WHIR policy.
pub fn write_staged_header<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    out: &mut Vec<u8>,
) -> ResultOf<()> {
    let row = staged_row(checked)?;
    let entries = checked.records()?;
    let ram = u8::try_from(checked.log_K_ram()).map_err(|_| ProofDecodeError::Dimensions)?;
    let start = out.len();
    envelope::write_prefix(out, Some(row.digest()), ProofKind::StagedNative)?;
    out.extend([checked.trace_exponent().get(), ram]);
    RecordBlock::Flags.write(entries, out);
    out.extend(checked.final_pc().to_le_bytes());
    out.resize(start + (out.len() - start).next_multiple_of(8), 0);
    Ok(())
}

pub(crate) fn staged_stream<'wire, S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    bytes: &'wire [u8],
) -> ResultOf<ExecutionStream<'static, 'wire>> {
    let preprocessing = checked.preprocessing();
    let row = staged_row(checked)?;
    let payload = envelope::read_prefix(bytes, Some(row.digest()), ProofKind::StagedNative)?;
    let (trace, fields) = crate::proof::read_trace_exponent(payload, Some(row))?;
    let mut cursor = Cursor { bytes: fields };
    if trace != checked.trace_exponent()
        || usize::from(cursor.ram_exponent()?) != checked.log_K_ram()
    {
        return Err(ProofDecodeError::Dimensions.into());
    }
    cursor.bytes = RecordBlock::Flags.read_bound(cursor.bytes, checked.records()?)?;
    if cursor.word()? != checked.final_pc() {
        return Err(ProofDecodeError::ProofShape.into());
    }
    let body = padded(cursor.bytes, bytes.len())?;
    let offset = bytes.len() - body.len();
    let parameter_set =
        u8::try_from(row.fields().parameter_set).map_err(|_| ProofDecodeError::Scheme)?;
    let kind = expected_execution_kind(preprocessing);
    let bound = budget(checked, kind, offset, parameter_set, None)?;
    check_length(bytes.len(), bound)?;
    Ok(ExecutionStream {
        stream: Stream::new(body, offset),
        parameter_set,
        advice: None,
    })
}

/// Write the padded headers before starting the proof transcript.
pub fn write_header<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    advice: Option<AdvisedExecutionBinding<'_>>,
    counts: &BigintHeader,
    mut send: impl FnMut(&'static str, &'static str, &[u8]),
) -> ResultOf<()> {
    let mut out = Vec::new();
    let mut padded_header = |label, bytes: &[u8]| {
        send(label, "header", bytes);
        let n = bytes.len().next_multiple_of(8) - bytes.len();
        if n != 0 {
            send(label, "padding", [0; 8].split_at(n).0);
        }
    };
    if let Some(fields) = advice {
        ProofKind::Advised.write(&mut out);
        out.extend(fields.n_max.to_le_bytes());
        out.extend_from_slice(fields.digest);
        fields.identity.write_header(&mut out);
        padded_header("proof.advice", &out);
        out.clear();
    } else {
        expected_execution_kind(checked.preprocessing()).write(&mut out);
    }
    let row = checked
        .admitted_registration()
        .ok_or(DomainError::NotAdmitted)?;
    out.extend(row.digest().0);
    let trace = checked.trace_exponent();
    out.push(trace.get());
    out.push(u8::try_from(checked.log_K_ram()).map_err(|_| ProofDecodeError::Dimensions)?);
    if *counts == checked.families().live_counts() {
        RecordBlock::All.write(checked.records()?, &mut out);
    } else {
        RecordBlock::All.write(&checked.producer_records(counts)?, &mut out);
    }
    out.extend(checked.final_pc().to_le_bytes());
    padded_header("proof.header", &out);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    // keep: (e) the admitted byte cap includes the packed header and permits equality
    #[test]
    fn admitted_length_rejects_one_extra_byte_at_the_start_of_the_proof() {
        let bound = 1_u64 << 30;
        assert!(check_length(1 << 30, bound).is_ok());
        assert!(matches!(
            check_length((1 << 30) + 1, bound),
            Err(BinaryJoltVerifierError::Wire {
                at: 0,
                error: ProofDecodeError::Length,
            })
        ));
    }

    // keep: (e) padding is relative to the outer base, including both packed headers
    #[test]
    fn every_header_alignment_checks_short_and_nonzero_padding() {
        for at in 33usize..=40 {
            let size = at.wrapping_neg() & 7;
            let bytes = [0; 8];
            assert_eq!(padded(&bytes, at + 8).ok(), Some(bytes.split_at(size).1));
            for cut in 0..size {
                assert!(matches!(padded(bytes.split_at(cut).0, at + cut),
                    Err(BinaryJoltVerifierError::Wire { at: offset, error: ProofDecodeError::Truncated }) if offset == at));
                let mut bad = bytes;
                bad.split_at_mut(cut).1.fill(1);
                assert!(matches!(padded(&bad, at + 8),
                    Err(BinaryJoltVerifierError::Wire { at: offset, error: ProofDecodeError::ProofShape }) if offset == at));
            }
        }
    }
}
