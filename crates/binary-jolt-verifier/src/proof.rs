//! Execution headers, transcript streams and admitted message dimensions.

#[cfg(test)]
#[path = "../tests/support/allocation_watch.rs"]
#[expect(
    unsafe_code,
    reason = "the test allocator forwards its pointers to System"
)]
pub(crate) mod allocation_watch;

/// Test-only counters for the early header boundary: entries to the first
/// count-dependent geometry and to the first commitment read.
#[cfg(any(test, feature = "test-utils"))]
pub mod header_probe {
    use std::cell::Cell;

    std::thread_local! {
        static COUNT_GEOMETRY: Cell<usize> = const { Cell::new(0) };
        static SCHEME: Cell<usize> = const { Cell::new(0) };
        static CLASS_HEADERS: Cell<usize> = const { Cell::new(0) };
    }

    /// Entries on this thread to count-dependent geometry and to the scheme decoder.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct Entries {
        pub count_geometry: usize,
        pub scheme: usize,
    }

    /// Runs `run` and returns the boundary entries it made on this thread.
    pub fn observe<T>(run: impl FnOnce() -> T) -> (T, Entries) {
        COUNT_GEOMETRY.set(0);
        SCHEME.set(0);
        let result = run();
        let entries = Entries {
            count_geometry: COUNT_GEOMETRY.get(),
            scheme: SCHEME.get(),
        };
        (result, entries)
    }

    /// Counts projections of the record block into class counts and capacities on this thread.
    pub fn observe_class_projections<T>(run: impl FnOnce() -> T) -> (T, usize) {
        CLASS_HEADERS.set(0);
        let result = run();
        (result, CLASS_HEADERS.get())
    }

    pub(crate) fn record_count_geometry() {
        COUNT_GEOMETRY.with(|calls| calls.set(calls.get() + 1));
    }

    pub(super) fn record_class_header() {
        CLASS_HEADERS.with(|calls| calls.set(calls.get() + 1));
    }

    pub(crate) fn record_scheme_read() {
        SCHEME.with(|calls| calls.set(calls.get() + 1));
    }
}

mod advice_envelope;
mod bigint;
#[cfg(test)]
pub(crate) mod class_header;
mod execution_header;
mod integer_envelope;

/// Inspect the admitted dimensions and placement without authenticating the proof body.
#[cfg(feature = "test-utils")]
pub fn inspect_checked<'a, S: BitsCommitmentScheme>(
    bytes: &[u8],
    preprocessing: &'a VerifierPreprocessing<S>,
    statement: &'a Statement,
) -> Result<CheckedInputs<'a, S>, BinaryJoltVerifierError> {
    use crate::advice::AdvicePolicy;
    admit(bytes, preprocessing, statement, AdvicePolicy::Permit, None).map(|(_, checked)| checked)
}
#[cfg(feature = "test-utils")]
pub use integer_envelope::{admit_advised_single, admit_integer_chunk};
pub use integer_envelope::{admit_integer, AdmittedInteger};
mod keccak_wire;
mod resources;
use ports::PortWire;
pub use resources::{check_frontend, check_staged_frontend, staged_integer_wire_bound};
mod router_cycle;
mod schedule;
pub mod stream;
mod values;
#[cfg(feature = "test-utils")]
pub use execution_header::advised_record_counts;
pub(crate) use execution_header::{
    admit, admit_request, check_kind, read_header, staged_stream, ExecutionStream, StreamAdmission,
};
pub use execution_header::{
    advised_single_header, check_registered_execution_prefix_for, inspect, write_header,
    write_staged_header, Header,
};
use keccak_wire::KeccakWire;
pub(crate) use router_cycle::CycleInputs;
pub use router_cycle::{LinkPresence, RouterCycleValues};
pub(crate) use schedule::geometry_for_role;
pub use schedule::{geometry, geometry_for_layout, Schedule};
pub use values::{
    BitsColumns, BytecodeAddressValues, ImageBatchProof, ReadCheckingValues, SnapshotValues,
    StaticColumns,
};

use crate::admission::bounds::FrontendWireBound;
use crate::admission::descriptor::{contains, DomainError, RegistrationDescriptor};
use crate::stages::{
    link::binary::{self as binary_link, BinaryRecordShape},
    memory::bytecode::MemoryBytecodeBatchSumchecks,
    memory::image::MemoryImageBatchSumchecks,
    memory::read::MemoryReadBatchSumchecks,
    memory::value::MemoryValueBatchSumchecks,
    reduce::cycles::columns::PARTIALS,
    reduce::cycles::ReduceCyclesBatchSumchecks,
    router::cycles::RouterCyclesBatchSumchecks,
    router::slots::RouterSlotsBatchSumchecks,
    spartan::lane::{verify::LaneValues, SpartanLaneBatchSumchecks},
};
use crate::{
    commitment::{BitsCommitmentScheme, BitsGeometry, StaticGeometry},
    continuation::Role,
    error::{BinaryJoltVerifierError, ProofDecodeError},
    grinding::{GrindBits, PhaseTable, RoundBatch},
    hosting::Hosting,
    program::ProgramShape,
    statement::{CheckedInputs, FamilyDescriptor, LOG_T_MAX},
};
#[cfg(any(test, feature = "test-utils"))]
use crate::{preprocessing::VerifierPreprocessing, statement::Statement};
use binary_jolt_arith::layout::{LOG_SHEET_COLUMNS, MAX_LOG_K_RAM, MIN_LOG_K_RAM};
use binary_jolt_arith::{Configuration, Layout, TraceExponent, SHEET_COLUMNS};
use binary_jolt_keccak::Shape as KeccakShape;
use binary_jolt_transcript::sumcheck::BinaryDegreeSchedule;

use jolt_field::{JoltField, F128};

use jolt_protocol_traits::expr::SymbolicSumcheck;
use jolt_sumcheck::{
    BatchMember, BatchPrelude, CompressedSumcheckProof, DegreeSchedule, MemberDegrees,
    SumcheckError,
};
use jolt_verifier::stages::relations::ConcreteSumcheck;
use jolt_verifier::VerifierError;

#[derive(Clone, Debug)]
pub struct BatchProof<V> {
    /// Ordinary rounds with the linear coefficient omitted and exactly D stored fields.
    pub rounds: CompressedSumcheckProof<F128>,
    /// Only the batch's transmitted evaluations, excluding derived values and aliased copies.
    pub values: V,
}

impl LaneValues {
    const ELEMENTS: usize = 3;
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RouterFoldValues {
    pub variant: F128,
    pub shift: F128,
    pub memory: F128,
    pub compare: F128,
    pub branch: F128,
}

impl RouterFoldValues {
    const ELEMENTS: usize = 5;
}
mod ports;
pub use ports::PortBatchProof;
#[cfg(any(test, feature = "test-utils"))]
pub use ports::StandalonePortProof;
pub use ports::{ReadPortValues, ValuePortValues};

/// Batch `memory.value`'s transmitted cells; its port section follows the hosted outputs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValEvaluationValues {
    pub rd_wa: F128,
    pub store: F128,
    pub inc: F128,
    pub ram_ra: F128,
    pub pair: Option<[F128; 2]>,
    pub ports: ValuePortValues,
}

pub(super) fn column_elements(hosting: &Hosting) -> usize {
    if hosting.columns().is_empty() {
        0
    } else {
        hosting.columns().iter().sum::<usize>() + PARTIALS
    }
}
struct BinaryWire {
    shapes: Vec<BinaryRecordShape>,
}
impl BinaryWire {
    fn of_descriptor(descriptor: &FamilyDescriptor) -> Result<Option<Self>, ProofDecodeError> {
        let shapes = binary_link::shapes(descriptor).map_err(|_| ProofDecodeError::ProofShape)?;
        Ok((!shapes.is_empty()).then_some(Self { shapes }))
    }
    fn elements(&self) -> usize {
        self.shapes
            .iter()
            .map(BinaryRecordShape::record_outputs)
            .sum()
    }
}

struct Cursor<'a> {
    pub(super) bytes: &'a [u8],
}
impl<'a> Cursor<'a> {
    pub(super) fn ram_exponent(&mut self) -> Result<u8, ProofDecodeError> {
        let log_K_ram = *self.take(1)?.first().ok_or(ProofDecodeError::Truncated)?;
        if !ram_exponent_admitted(usize::from(log_K_ram)) {
            return Err(ProofDecodeError::Dimensions);
        }
        Ok(log_K_ram)
    }

    pub(super) fn require(&self, length: usize) -> Result<(), ProofDecodeError> {
        if length <= self.bytes.len() {
            Ok(())
        } else {
            Err(ProofDecodeError::Truncated)
        }
    }
    pub(super) fn take(&mut self, length: usize) -> Result<&'a [u8], ProofDecodeError> {
        self.require(length)?;
        let (head, tail) = self.bytes.split_at(length);
        self.bytes = tail;
        Ok(head)
    }
    pub(super) fn word(&mut self) -> Result<u64, ProofDecodeError> {
        Ok(u64::from_le_bytes(
            self.take(8)?
                .try_into()
                .map_err(|_| ProofDecodeError::Truncated)?,
        ))
    }
}
pub(crate) trait DimensionedRelation<F: JoltField>: ConcreteSumcheck<F> {
    type Dimensions;

    fn symbolic_with(dimensions: Self::Dimensions) -> Self::Symbolic;
    fn dimensions(log_T: usize, layout: &Layout) -> Self::Dimensions;

    fn symbolic_for(log_T: usize, layout: &Layout) -> Self::Symbolic {
        Self::symbolic_with(Self::dimensions(log_T, layout))
    }

    /// Whether the layout's configuration has this member; optional members override it.
    fn present(_layout: &Layout) -> bool {
        true
    }

    fn point_offset(rounds: usize, batch_num_vars: usize) -> Result<usize, VerifierError> {
        batch_num_vars
            .checked_sub(rounds)
            .ok_or_else(|| VerifierError::StageClaimSumcheckFailed {
                stage: format!("{:?}", Self::Symbolic::id()),
                reason: format!("batch has {batch_num_vars} variables, fewer than {rounds} rounds"),
            })
    }
}

/// The schedule of a native batch from its member windows.
/// `windows` holds each present member's round count
/// and degree in member order; `offsets` returns their point offsets at the
/// batch width, by each relation's own offset rule. Every rule right-aligns its
/// window except `RamOutputCheck` in `memory.read`, whose short window takes
/// offset zero by design (`stages/memory/read/ram_output_check.rs`).
pub(crate) fn native_prelude<F: JoltField>(
    label: &str,
    windows: &[(usize, usize)],
    offsets: impl FnOnce(usize) -> Result<Vec<usize>, VerifierError>,
) -> Result<BatchPrelude<F>, VerifierError> {
    let max_num_vars = windows.iter().map(|&(rounds, _)| rounds).max().unwrap_or(0);
    let max_degree = windows.iter().map(|&(_, degree)| degree).max().unwrap_or(0);
    let offsets = offsets(max_num_vars)?;
    let members = windows
        .iter()
        .zip(&offsets)
        .map(|(&(rounds, _), &offset)| BatchMember {
            input_claim: F::zero(),
            coefficient: F::zero(),
            windows: vec![(offset, rounds)],
        })
        .collect();
    let error = |error: SumcheckError<F>| VerifierError::StageClaimSumcheckFailed {
        stage: label.to_owned(),
        reason: error.to_string(),
    };
    let schedule = if windows.contains(&(max_num_vars, max_degree)) {
        DegreeSchedule::binary_uniform(max_num_vars, max_degree)
    } else {
        DegreeSchedule::binary_batched::<F>(
            max_num_vars,
            windows
                .iter()
                .zip(offsets)
                .map(|(&(rounds, degree), offset)| MemberDegrees {
                    degree,
                    windows: vec![(offset, vec![degree; rounds])],
                }),
        )
        .map_err(error)?
    };
    BatchPrelude::try_new_scheduled(members, schedule).map_err(error)
}

/// Checks the proof's exponent against the selected registration before deriving dimensions.
pub fn check_trace_exponent(
    log_T: TraceExponent,
    row: Option<&RegistrationDescriptor>,
) -> Result<(), ProofDecodeError> {
    if log_T.get() == 0 {
        return Err(ProofDecodeError::Dimensions);
    }
    if row.is_some_and(|row| !contains(row.fields().sizes.trace_bits, usize::from(log_T.get()))) {
        return Err(DomainError::Dimension("trace").into());
    }
    Ok(())
}

/// Reads the trace byte after the format and registration prefix.
pub fn read_trace_exponent<'a>(
    bytes: &'a [u8],
    row: Option<&RegistrationDescriptor>,
) -> Result<(TraceExponent, &'a [u8]), ProofDecodeError> {
    let (&byte, body) = bytes.split_first().ok_or(ProofDecodeError::Truncated)?;
    let log_T = TraceExponent::try_from(u64::from(byte))?;
    check_trace_exponent(log_T, row)?;
    Ok((log_T, body))
}

fn ram_exponent_admitted(log_K_ram: usize) -> bool {
    (MIN_LOG_K_RAM..=MAX_LOG_K_RAM).contains(&log_K_ram)
}

// The derive callback supplies member order to the concrete and dimension-only schedules.
// An optional member joins the schedule when the instance holds it, or, from
// dimensions alone, when the layout admits it.
macro_rules! batch_geometry {
    (@member $self:ident . $member:ident required) => {
        Some(&$self.$member)
    };
    (@member $self:ident . $member:ident optional) => {
        $self.$member.as_ref()
    };
    (@input_claim required $self:ident . $member:ident, $inputs:ident, $challenges:ident, $label:literal) => {
        Some($self.$member.input_claim(&$inputs.$member, &$challenges.$member)?)
    };
    (@input_claim optional $self:ident . $member:ident, $inputs:ident, $challenges:ident, $label:literal) => {
        match ($self.$member.as_ref(), $inputs.$member.as_ref(), $challenges.$member.as_ref()) {
            (Some(member), Some(inputs), Some(challenges)) => Some(member.input_claim(inputs, challenges)?),
            (None, _, _) => None,
            (Some(_), _, _) => {
                return Err(::jolt_verifier::VerifierError::StageClaimSumcheckFailed {
                    stage: $label.to_owned(),
                    reason: "a present member is missing its input claims or challenges".to_owned(),
                }
                .into())
            }
        }
    };
    (@expected_output required $self:ident . $member:ident, $input_points:ident, $output_values:ident,
     $output_points:ident, $challenges:ident, $label:literal) => {
        Some($self.$member.expected_output(
            &$input_points.$member,
            &$output_values.$member,
            &$output_points.$member,
            &$challenges.$member,
        )?)
    };
    (@expected_output optional $self:ident . $member:ident, $input_points:ident, $output_values:ident,
     $output_points:ident, $challenges:ident, $label:literal) => {
        match (
            $self.$member.as_ref(),
            $input_points.$member.as_ref(),
            $output_values.$member.as_ref(),
            $output_points.$member.as_ref(),
            $challenges.$member.as_ref(),
        ) {
            (Some(member), Some(input_points), Some(output_values), Some(output_points), Some(challenges)) => {
                Some(member.expected_output(input_points, output_values, output_points, challenges)?)
            }
            (None, _, _, _, _) => None,
            (Some(_), _, _, _, _) => {
                return Err(::jolt_verifier::VerifierError::StageClaimSumcheckFailed {
                    stage: $label.to_owned(),
                    reason: "a present member is missing a claim, point or challenge for its final claim"
                        .to_owned(),
                }
                .into())
            }
        }
    };
    (batch = $batch:ident, label = $label:literal,
     aggregates = {
        input_claims = $input_claims:ident,
        input_points = $input_points:ident,
        output_claims = $output_claims:ident,
        output_points = $output_points:ident,
        challenges = $challenges:ident,
     },
     shape = $shape:ident, members = [ $({name: $member:ident, relation: $relation:ident, presence: $presence:ident},)+ ]) => {
        impl<F: ::jolt_field::JoltField> $batch<F> {
            /// Returns the generated member windows and maximum round count and degree without transcript operations.
            /// Concrete member dimensions determine the schedule; invalid windows return a typed verifier error.
            pub fn geometry(&self) -> Result<::jolt_sumcheck::BatchPrelude<F>, ::jolt_verifier::VerifierError> {
                use ::jolt_verifier::stages::relations::ConcreteSumcheck as _;
                let mut windows = Vec::new();
                $(
                    if let Some(member) = $crate::proof::batch_geometry!(@member self.$member $presence) {
                        windows.push((member.rounds(), member.degree()));
                    }
                )+
                $crate::proof::native_prelude($label, &windows, |max_num_vars| {
                    let mut offsets = Vec::new();
                    $(
                        if let Some(member) = $crate::proof::batch_geometry!(@member self.$member $presence) {
                            offsets.push(member.instance_point_offset(max_num_vars)?);
                        }
                    )+
                    Ok(offsets)
                })
            }

            /// Reads the symbolic members in generated order from dimensions alone.
            /// Allocates only the member list; invalid placement windows return a typed verifier error.
            pub(crate) fn geometry_for(log_T: usize, layout: &::binary_jolt_arith::Layout)
                -> Result<::jolt_sumcheck::BatchPrelude<F>, ::jolt_verifier::VerifierError> {
                use ::jolt_protocol_traits::expr::SymbolicSumcheck as _;
                use $crate::proof::DimensionedRelation as _;
                if !(1..=usize::from($crate::statement::LOG_T_MAX)).contains(&log_T) {
                    return Err(::jolt_verifier::VerifierError::StageClaimSumcheckFailed {
                        stage: $label.to_owned(),
                        reason: format!("trace width {log_T} is outside the admitted dimensions"),
                    });
                }
                $(let $member = $relation::<F>::present(layout)
                    .then(|| $relation::<F>::symbolic_for(log_T, layout));)+
                let mut windows = Vec::new();
                $(
                    if let Some(member) = &$member {
                        windows.push((member.rounds(), member.degree()));
                    }
                )+
                $crate::proof::native_prelude($label, &windows, |max_num_vars| {
                    let mut offsets = Vec::new();
                    $(
                        if let Some(member) = &$member {
                            offsets.push($relation::<F>::point_offset(member.rounds(), max_num_vars)?);
                        }
                    )+
                    Ok(offsets)
                })
            }
        }

        impl $batch<::jolt_field::F128> {
            /// Verifies the batch with `members` hosted in tail windows;
            /// with no member it is the native batch alone.
            /// `native_outputs` are the native output claims to absorb, in absorb order; the
            /// hosted output claims follow them. Returns the native output points and each
            /// hosted member's endpoint. A member that defers its final claim gets the
            /// residual on its endpoint. The caller must discharge it.
            /// A false terminal equation fails as
            /// [`BinaryJoltVerifierError::TerminalMismatch`](crate::error::BinaryJoltVerifierError::TerminalMismatch)
            /// under the batch's label; any other failure is a wrapped `VerifierError`.
            #[expect(clippy::too_many_arguments, reason = "the native aggregates plus the hosted members")]
            pub fn verify_hosted<T: ::jolt_transcript::FieldTranscript<::jolt_field::F128>>(
                &self,
                inputs: &$input_claims<::jolt_field::F128>,
                input_points: &$input_points<::jolt_field::F128>,
                challenges: &$challenges<::jolt_field::F128>,
                output_values: &$output_claims<::jolt_field::F128>,
                proof: &::jolt_sumcheck::CompressedSumcheckProof<::jolt_field::F128>,
                members: &[&dyn $crate::stages::hosted::HostedMember],
                transcript: &mut T,
                native_outputs: &[::jolt_field::F128],
            ) -> Result<
                ($output_points<::jolt_field::F128>, Vec<$crate::stages::hosted::HostedEndpoint>),
                $crate::error::BinaryJoltVerifierError,
            > {
                self.verify_hosted_with_rounds(
                    inputs,
                    input_points,
                    challenges,
                    output_values,
                    $crate::sumcheck::RoundEvidence::Owned(proof),
                    members,
                    transcript,
                    native_outputs,
                )
            }

            #[expect(clippy::too_many_arguments, reason = "the native aggregates plus the hosted members")]
            pub(crate) fn verify_hosted_with_rounds<'v, T: ::jolt_transcript::FieldTranscript<::jolt_field::F128>>(
                &self,
                inputs: &$input_claims<::jolt_field::F128>,
                input_points: &$input_points<::jolt_field::F128>,
                challenges: &$challenges<::jolt_field::F128>,
                output_values: &'v $output_claims<::jolt_field::F128>,
                evidence: $crate::sumcheck::RoundEvidence<'_>,
                members: &[&dyn $crate::stages::hosted::HostedMember],
                transcript: &mut T,
                native_outputs: &'v [::jolt_field::F128],
            ) -> Result<
                ($output_points<::jolt_field::F128>, Vec<$crate::stages::hosted::HostedEndpoint>),
                $crate::error::BinaryJoltVerifierError,
            > {
                self.verify_hosted_deriving_with_rounds(
                    inputs,
                    input_points,
                    challenges,
                    |_| Ok(output_values),
                    evidence,
                    members,
                    transcript,
                    |_| ::std::borrow::Cow::Borrowed(native_outputs),
                )
            }

            /// The batch driver. In order: admits the rounds against the enlarged
            /// schedule, absorbs the native then hosted input claims, draws one
            /// coefficient per member, reduces the rounds, derives the native
            /// output claims at their points, checks the terminal equation and
            /// absorbs the outputs by `hosted::append_outputs`. `native_outputs`
            /// borrows the values to absorb when the caller holds them and owns
            /// them only when it assembles them from the derived claims.
            #[expect(clippy::too_many_arguments, reason = "the native aggregates plus the hosted members")]
            pub(crate) fn verify_hosted_deriving_with_rounds<'v, T: ::jolt_transcript::FieldTranscript<::jolt_field::F128>>(
                &self,
                inputs: &$input_claims<::jolt_field::F128>,
                input_points: &$input_points<::jolt_field::F128>,
                challenges: &$challenges<::jolt_field::F128>,
                output_values: impl FnOnce(
                    &$output_points<::jolt_field::F128>,
                ) -> Result<&'v $output_claims<::jolt_field::F128>, ::jolt_verifier::VerifierError>,
                evidence: $crate::sumcheck::RoundEvidence<'_>,
                members: &[&dyn $crate::stages::hosted::HostedMember],
                transcript: &mut T,
                native_outputs: impl FnOnce(
                    &'v $output_claims<::jolt_field::F128>,
                ) -> ::std::borrow::Cow<'v, [::jolt_field::F128]>,
            ) -> Result<
                ($output_points<::jolt_field::F128>, Vec<$crate::stages::hosted::HostedEndpoint>),
                $crate::error::BinaryJoltVerifierError,
            > {
                let native = self.geometry()?;
                let native_claims = self.native_claims(inputs, challenges)?;
                let rounds = $crate::stages::hosted::reduce(
                    $label, &native, &native_claims, members, evidence, transcript,
                )?;
                let output_points = self.derive_opening_points(rounds.native_point(), input_points)?;
                let output_values = output_values(&output_points)?;
                let endpoints = self.check_outputs(input_points, output_values, &output_points, challenges, &rounds, members)?;
                $crate::stages::hosted::append_outputs(
                    transcript, &native_outputs(output_values), members,
                );
                Ok((output_points, endpoints))
            }

            pub(crate) fn native_claims(
                &self, inputs: &$input_claims<::jolt_field::F128>,
                challenges: &$challenges<::jolt_field::F128>,
            ) -> Result<Vec<::jolt_field::F128>, $crate::error::BinaryJoltVerifierError> {
                use ::jolt_verifier::stages::relations::ConcreteSumcheck as _;
                let mut native_claims = Vec::new();
                $(
                    if let Some(claim) = $crate::proof::batch_geometry!(
                        @input_claim $presence self.$member, inputs, challenges, $label
                    ) {
                        native_claims.push(claim);
                    }
                )+
                Ok(native_claims)
            }

            pub(crate) fn check_outputs(
                &self,
                input_points: &$input_points<::jolt_field::F128>,
                output_values: &$output_claims<::jolt_field::F128>,
                output_points: &$output_points<::jolt_field::F128>,
                challenges: &$challenges<::jolt_field::F128>,
                rounds: &$crate::stages::hosted::HostedRounds,
                members: &[&dyn $crate::stages::hosted::HostedMember],
            ) -> Result<Vec<$crate::stages::hosted::HostedEndpoint>, $crate::error::BinaryJoltVerifierError> {
                use ::jolt_verifier::stages::relations::ConcreteSumcheck as _;
                record!(openings(output_values, output_points));
                self.validate_aliases(output_values)?;
                let mut native_terms = Vec::new();
                $(
                    if let Some(term) = $crate::proof::batch_geometry!(
                        @expected_output $presence self.$member, input_points, output_values,
                        output_points, challenges, $label
                    ) {
                        record!(scalar("claim.output", term));
                        native_terms.push(term);
                    }
                )+
                let endpoints = rounds
                    .check_terminal($label, &native_terms, members)
                    .map_err(|error| error.into_batch_error($label))?;
                Ok(endpoints)
            }
        }
    };
}
pub(crate) use batch_geometry;

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "tests inspect a bounded proof encoding and malformed variants"
)]
mod tests;
