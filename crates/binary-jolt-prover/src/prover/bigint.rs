//! CPU proving for registered bigint arithmetic and its trace bridge.

mod advised;
#[cfg(not(target_os = "zkvm"))]
pub mod ports;
pub(super) mod schedule;
pub(super) use advised::prove_advised;

use super::advice::AdviceReplay;
use super::*;
use crate::bitz::bridge::committed::CoverageSlot;
use crate::bitz::front::shape;
use crate::bitz::piop::{BigintRows, ProverError};
use crate::family::scatter::{band_record_range, live_row_count, BandJob};
use crate::family::{BigintRecords, ResidentBigintSource};
use crate::prover::admission::{
    admit_typed_with_records, AdmissionRows, Admitted, IntegerAdmission,
};
use crate::state::ProofScope;
use binary_jolt_arith::family::capacity::ranges;
use binary_jolt_arith::family::pointer::Pointer;
use binary_jolt_arith::family::segments::Rect;
use binary_jolt_arith::records::BigintCallRecord;
use binary_jolt_isa::{PortCall, PortCycle};
#[cfg(feature = "test-utils")]
use binary_jolt_transcript::schedule::Output as Wire;
use binary_jolt_verifier::bitz::bigint::pointer::BigintPointer;
use binary_jolt_verifier::bitz::bigint::{BigintClassPlacement, BigintPlacement};
use binary_jolt_verifier::bitz::bridge::bigint::{
    BigintBridgeProof, BigintCycleValues, RegisteredBigint,
};
use binary_jolt_verifier::bitz::bridge::bigint_record::BigintRecordReduction;
use binary_jolt_verifier::bitz::bridge::claims::PendingCycleClaim;
use binary_jolt_verifier::bitz::leaves::NormalizedLeaves;
use binary_jolt_verifier::bitz::piop::{BigintCounts, BIGINT_CLASSES};
use binary_jolt_verifier::bitz::plan::IntegerClass;
use binary_jolt_verifier::grinding::VectorProver;
#[cfg(not(target_os = "zkvm"))]
use binary_jolt_verifier::stages::memory::read::ports::RamMemoryRead;
use binary_jolt_verifier::stages::reduce::cycles::{
    bits_reduction::BitsColumnClaim, family::TensorClaim,
};
#[cfg(not(target_os = "zkvm"))]
use binary_jolt_verifier::stages::router::cycles::ports::{ClassLink, ClassLinkDraw};
use binary_jolt_verifier::statement::FamilyDescriptor;
use binary_jolt_verifier::transcript::BinaryJoltTranscript;
#[cfg(not(target_os = "zkvm"))]
use rayon::prelude::ParallelSlice;
use rayon::prelude::{
    IndexedParallelIterator, IntoParallelRefIterator, IntoParallelRefMutIterator, ParallelIterator,
    ParallelSliceMut,
};
use std::fmt::Debug;
use std::ops::Range;
use std::sync::Arc;

use crate::bitz::front::IntegerRun;
use crate::stages::hosted::HostedProver;
#[cfg(not(target_os = "zkvm"))]
pub use crate::stages::link::keccak::framework::SharedKeccakDriver;

/// Finished resident bigint bridge state returned after `router.cycles`.
pub struct ResidentBigintFinished {
    pub proof: BigintBridgeProof,
    pub claims: Vec<TensorClaim>,
    pub columns: Option<BitsColumnClaim<F128>>,
    pub reductions: Vec<Arc<BigintRecordReduction>>,
    pub record_members: Vec<Box<dyn HostedProver>>,
    #[cfg(not(target_os = "zkvm"))]
    pub port_prefix: Option<(RegisteredBigint, PendingCycleClaim)>,
}

/// Observed provenance emitted by a resident registration state machine,
/// verified independently against the active proof binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BigintRegistrationProvenance {
    pub proof: ProofScope,
    pub generation: u64,
    pub vector_start: usize,
    pub proof_start: usize,
    pub proof_end: usize,
}

/// Per-proof resident Xbigint bridge run advancing through prefix, cycles, memory, and records.
pub trait ResidentBigintRun: Send {
    fn registered(&self) -> &RegisteredBigint;

    fn registration_provenance(&self) -> Option<BigintRegistrationProvenance> {
        None
    }

    fn prefix_members(&mut self) -> Result<Vec<Box<dyn HostedProver>>, BinaryJoltProverError>;

    fn finish_prefix(
        &mut self,
        r_bit: &[F128],
        alphas: &[F128],
        exit: F128,
        exit_fields: Vec<F128>,
        residual: F128,
    ) -> Result<(), BinaryJoltProverError>;

    fn cycle_member(
        &mut self,
        families: &FamilyDescriptor,
    ) -> Result<Box<dyn HostedProver>, BinaryJoltProverError>;

    #[cfg(not(target_os = "zkvm"))]
    fn memory(&self) -> Result<Option<RamMemoryRead<F128>>, BinaryJoltProverError>;

    /// Returns `c_mem` without materializing per-word host weights when a device
    /// backend projects the port prefix directly in `memory.read`.
    #[cfg(not(target_os = "zkvm"))]
    fn memory_target(&self) -> Result<Option<RamMemoryRead<F128>>, BinaryJoltProverError> {
        self.memory()
    }

    fn prepare_records(
        self: Box<Self>,
        families: &FamilyDescriptor,
        cycle: BigintCycleValues,
        r_3: &[F128],
        transcript: &mut BinaryJoltTranscript,
        vectors: &mut VectorProver,
    ) -> Result<ResidentBigintFinished, BinaryJoltProverError>;
}

/// Resident device Xbigint source (zero host witness and zero legacy context).
pub trait ResidentBigintBridge: Debug + Send + Sync {
    fn counts(&self) -> BigintCounts;

    fn prove_arithmetic(
        &self,
        families: &FamilyDescriptor,
        transcript: &mut BinaryJoltTranscript,
        vectors: &mut VectorProver,
    ) -> Result<IntegerRun, BinaryJoltProverError>;

    #[cfg(not(target_os = "zkvm"))]
    fn drive_shared_keccak(
        &self,
        _families: &FamilyDescriptor,
        keccak: &mut dyn SharedKeccakDriver,
        transcript: &mut BinaryJoltTranscript,
    ) -> Result<(), BinaryJoltProverError> {
        let ticked = keccak.plan().ticked_keccak();
        while keccak.layer() < keccak.depth() {
            if (ticked & (1u32 << keccak.layer())) != 0 {
                return Err(shape());
            }
            keccak.prove_layer(transcript)?;
        }
        Ok(())
    }

    fn register(
        &self,
        families: &FamilyDescriptor,
        leaves: &NormalizedLeaves,
        transcript: &mut BinaryJoltTranscript,
        vectors: &mut VectorProver,
    ) -> Result<Box<dyn ResidentBigintRun>, BinaryJoltProverError>;

    /// Evaluates the late `LinkAddr` target `z_{link,c}` for a resident Xbigint
    /// class link at `(draw, r_bit)` directly from device-resident port views.
    #[cfg(not(target_os = "zkvm"))]
    fn class_link_target(
        &self,
        link: &ClassLink,
        draw: &ClassLinkDraw,
        r_bit: &[F128],
    ) -> Result<F128, BinaryJoltProverError>;
}

/// Exercises the production `prepare_bigint_resident` -> `BigintSchedule::prepare`
/// -> `bind_placed_outer` dispatcher on a `FamilyWitness` for backend integration tests.
#[cfg(feature = "test-utils")]
pub fn prepare_bigint_for_test<S: BitsCommitmentProver, T: PreparedTranscript>(
    checked: &CheckedInputs<'_, S>,
    proof: ProofScope,
    active_cycles: usize,
    family: &FamilyWitness,
    proving: &impl ProvingBackend,
    transcript: &mut T,
    vectors: &mut VectorProver,
) -> Result<Option<IntegerRun>, BinaryJoltProverError> {
    use batches::FamilyInput;
    use schedule::Schedule;

    let empty: Arc<[BitsRow]> = Arc::from([]);
    let mut input = FamilyInput::witness_only(family, &empty);
    let mut wire = Wire::default();
    let (integer_run, _schedule) = Schedule::prepare(
        checked,
        proof,
        active_cycles,
        Some(&mut input),
        None,
        proving,
        (transcript, vectors, &mut wire),
        #[cfg(not(target_os = "zkvm"))]
        None,
    )?;
    integer_run
        .map(|run| proving.bind_placed_outer(checked, run, transcript))
        .transpose()
}

/// Exercises the production shared Keccak + `BigintSchedule::prepare` front
/// (`promote_bigint_resident` -> `prepare_bigint_resident` -> `prove_ticked_resident`
/// -> `prove_bigint_resident` -> `register_bigint_resident`) on an admitted
/// `BinaryJoltWitness`, returning `(integer_run, front_bytes, keccak_splits)`.
#[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
#[expect(
    clippy::type_complexity,
    reason = "test helper returns front run, shared ticks, and split values"
)]
pub fn prove_shared_front_for_test<S: BitsCommitmentProver, T: PreparedTranscript>(
    checked: &CheckedInputs<'_, S>,
    admission: &WitnessAdmission,
    witness: &BinaryJoltWitness,
    proof: ProofScope,
    proving: &impl ProvingBackend,
    transcript: &mut T,
    vectors: &mut VectorProver,
) -> Result<(Option<IntegerRun>, Vec<u8>, Vec<F128>), BinaryJoltProverError> {
    use crate::prover::backend::PortPartition;
    use crate::stages::link::keccak::framework::KeccakChain;
    use batches::FamilyInput;
    use schedule::Schedule;

    let trace = admission.trace(witness)?;
    let view = trace.plane_view();
    let (family, rows) = admission.family_for_test().ok_or_else(shape)?;
    let mut input = FamilyInput::witness_only(family, rows);
    let keccak_geometry = checked
        .keccak_link_geometry()
        .map_err(BinaryJoltVerifierError::from)?;
    let tables = checked.families().keccak_ports();
    let mut keccak_chain = if tables.is_empty() {
        None
    } else {
        let partitions = tables
            .iter()
            .zip(&keccak_geometry)
            .map(|(table, geometry)| {
                let shape_p = &table.shape;
                let records = input
                    .witness
                    .keccak_port_records(shape_p.partition())
                    .ok_or_else(shape)?;
                Ok::<_, BinaryJoltProverError>(PortPartition {
                    shape: shape_p,
                    geometry,
                    records,
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        Some(KeccakChain::new(
            partitions,
            view.ram_port_events(),
            checked.chains().map_err(BinaryJoltVerifierError::from)?,
        )?)
    };
    let mut wire = Wire::default();
    let (integer_run, _schedule) = Schedule::prepare(
        checked,
        proof,
        view.cycle_count(),
        Some(&mut input),
        None,
        proving,
        (transcript, vectors, &mut wire),
        keccak_chain
            .as_mut()
            .filter(|chain| chain.has_shared_ticks()),
    )?;
    let splits = keccak_chain
        .as_ref()
        .and_then(KeccakChain::test_splits)
        .unwrap_or_default();
    Ok((integer_run, wire.into_bytes(), splits))
}

#[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
pub fn admit_advised_for_test<'a, S: BitsCommitmentProver>(
    preprocessing: &'a ProverPreprocessing<S>,
    statement: &'a Statement,
    witness: &BinaryJoltWitness,
    advice_bytes: &[u8],
) -> Result<(CheckedInputs<'a, S>, WitnessAdmission), BinaryJoltProverError> {
    use advice::CommittedAdvice;

    let committed = CommittedAdvice::new::<BinaryJoltTranscript>(
        &statement.device.memory_layout,
        advice_bytes,
    )?;
    let replay = committed.replay().ok_or_else(shape)?;
    WitnessAdmission::new_with_advice(preprocessing, statement, witness, Some(&replay))
}

/// Supplies one class's arithmetic rows for its first calls, in call order,
/// for tests of bad witnesses.
#[cfg(feature = "test-utils")]
pub fn prove<S: BitsCommitmentProver>(
    preprocessing: &ProverPreprocessing<S>,
    statement: &Statement,
    witness: &BinaryJoltWitness,
    backend: &BinaryJoltBackend<F128>,
    rows: BigintRows,
) -> Result<Vec<u8>, BinaryJoltProverError> {
    prove_inner(
        preprocessing,
        statement,
        witness,
        backend,
        Some(RecordInput::Rows(rows)),
        None,
        |_, _| Ok(()),
    )
}

/// Supplies one class's first-lane pointers and arithmetic rows for bridge
/// witness tests and for rows that violate the class relation.
#[cfg(feature = "test-utils")]
pub fn prove_with_records<S: BitsCommitmentProver>(
    preprocessing: &ProverPreprocessing<S>,
    statement: &Statement,
    witness: &BinaryJoltWitness,
    backend: &BinaryJoltBackend<F128>,
    rows: BigintRows,
    pointers: Vec<usize>,
) -> Result<Vec<u8>, BinaryJoltProverError> {
    prove_inner(
        preprocessing,
        statement,
        witness,
        backend,
        Some(RecordInput::Records { rows, pointers }),
        None,
        |_, _| Ok(()),
    )
}

pub(super) enum RecordInput {
    Resident(ResidentBigintSource),
    #[cfg(feature = "test-utils")]
    Rows(BigintRows),
    #[cfg(feature = "test-utils")]
    Records {
        rows: BigintRows,
        pointers: Vec<usize>,
    },
}

impl RecordInput {
    pub(super) fn counts(&self) -> BigintCounts {
        match self {
            Self::Resident(resident) => resident.counts(),
            #[cfg(feature = "test-utils")]
            Self::Rows(rows) | Self::Records { rows, .. } => {
                let mut counts = BigintCounts::default();
                counts[usize::from(rows.flavour().index())] = rows.len() as u64;
                counts
            }
        }
    }
}

impl BigintRecords {
    pub(super) fn place(
        witness: &BinaryJoltWitness,
        input: Option<RecordInput>,
    ) -> Result<Self, BinaryJoltProverError> {
        let mut records = Self {
            rows: BigintRows::fixture_classes(),
            pointers: Default::default(),
            witness: Arc::new(witness.clone()),
        };
        match input {
            Some(RecordInput::Resident(_)) => return Err(shape()),
            #[cfg(feature = "test-utils")]
            Some(RecordInput::Records { rows, pointers }) => {
                let ordinal = usize::from(rows.flavour().index());
                *records.pointers.get_mut(ordinal).ok_or_else(shape)? = pointers;
                *records.rows.get_mut(ordinal).ok_or_else(shape)? = rows;
            }
            #[cfg(feature = "test-utils")]
            Some(RecordInput::Rows(rows)) => {
                let ordinal = usize::from(rows.flavour().index());
                let positions = witness.view().precompile_cycles().ok_or_else(shape)?;
                let calls = positions
                    .bigint_calls()
                    .get(..rows.len())
                    .ok_or_else(shape)?;
                *records.pointers.get_mut(ordinal).ok_or_else(shape)? =
                    calls.iter().map(|&call| call + 1).collect();
                *records.rows.get_mut(ordinal).ok_or_else(shape)? = rows;
            }
            None => records.place_calls()?,
        }
        Ok(records)
    }

    fn place_calls(&mut self) -> Result<(), BinaryJoltProverError> {
        let mut counts = [0_usize; BIGINT_CLASSES];
        for call in self.witness.port_calls() {
            if let PortCall::Bigint(flavour) = call.call {
                let slot = counts
                    .get_mut(usize::from(flavour.index()))
                    .ok_or_else(shape)?;
                *slot += 1;
            }
        }
        for (ordinal, count) in counts.into_iter().enumerate() {
            if count != 0 {
                self.pointers
                    .get_mut(ordinal)
                    .ok_or_else(shape)?
                    .reserve_exact(count);
            }
        }
        let supplied = self
            .witness
            .precompile_records
            .as_deref()
            .map_or(&[][..], |records| records.bigint.as_slice());
        let bigint_calls: Vec<_> = self
            .witness
            .port_calls()
            .iter()
            .filter_map(|call| match call.call {
                PortCall::Bigint(flavour) => Some((call, flavour)),
                PortCall::Keccak(_) => None,
            })
            .collect();
        let view = self.witness.view();
        let cycles = view.precompile_cycles().ok_or_else(shape)?.bigint_calls();
        if bigint_calls.len() != cycles.len() || supplied.len() != cycles.len() {
            return Err(shape());
        }
        let mut grouped: [Vec<(&PortCycle, &BigintCallRecord)>; BIGINT_CLASSES] =
            counts.map(Vec::with_capacity);
        for ((&cycle, (call, flavour)), record) in cycles.iter().zip(bigint_calls).zip(supplied) {
            if cycle != call.cycle || cycle != record.cycle || flavour != record.flavour {
                return Err(shape());
            }
            let ordinal = usize::from(flavour.index());
            grouped
                .get_mut(ordinal)
                .ok_or_else(shape)?
                .push((call, record));
            self.pointers
                .get_mut(ordinal)
                .ok_or_else(shape)?
                .push(cycle);
        }
        self.rows
            .par_iter_mut()
            .zip(grouped.par_iter())
            .enumerate()
            .try_for_each(|(ordinal, (rows_slot, items))| {
                if items.is_empty() {
                    return Ok(());
                }
                let class = IntegerClass::bigint_arithmetic(ordinal).ok_or_else(shape)?;
                let stride = rows_slot.stride();
                let excess = class.logical_bits() % u64::BITS;
                let total_words = items.len().checked_mul(stride).ok_or_else(shape)?;
                let mut words = vec![0_u64; total_words];
                let encode =
                    |(dst, &(call, record)): (&mut [u64], &(&PortCycle, &BigintCallRecord))| {
                        let input = BigintCallRecord::input(record.flavour, &call.ports)
                            .ok_or_else(shape)?;
                        let encoded = class
                            .encode_outputs(input, &record.outputs)
                            .map_err(crate::bitz::front::error)?;
                        let src = encoded.logical_words();
                        if src.len() != stride
                            || (excess != 0 && src.last().is_some_and(|&last| last >> excess != 0))
                        {
                            return Err(crate::bitz::front::error(ProverError::Shape));
                        }
                        dst.copy_from_slice(src);
                        Ok::<_, BinaryJoltProverError>(())
                    };
                if items.len() < 8 {
                    words
                        .chunks_exact_mut(stride)
                        .zip(items.iter())
                        .try_for_each(encode)?;
                } else {
                    words
                        .par_chunks_exact_mut(stride)
                        .zip(items.par_iter())
                        .with_min_len(4)
                        .try_for_each(encode)?;
                }
                *rows_slot = BigintRows::from_checked_words(class, items.len(), words)
                    .map_err(crate::bitz::front::error)?;
                Ok(())
            })
    }
}

#[cfg(feature = "test-utils")]
fn prove_inner<S: BitsCommitmentProver, A: ProverAdvice>(
    preprocessing: &ProverPreprocessing<S>,
    statement: &Statement,
    witness: &BinaryJoltWitness,
    backend: &BinaryJoltBackend<F128>,
    input: Option<RecordInput>,
    advice_replay: Option<&AdviceReplay>,
    make_advice: impl FnOnce(&CheckedInputs<'_, S>, u8) -> Result<A, BinaryJoltProverError>,
) -> Result<Vec<u8>, BinaryJoltProverError> {
    prove_with_input::<S, BinaryJoltTranscript, A>(
        preprocessing,
        statement,
        witness,
        backend,
        &CpuBackend,
        input,
        advice_replay,
        &preprocessing.registered_parameters()?,
        make_advice,
        |_| {},
    )
    .map(|(proof, _)| proof)
}

#[expect(
    clippy::too_many_arguments,
    reason = "proof input, record source, trace parameters and advice constructor"
)]
pub(super) fn prove_with_input<S: BitsCommitmentProver, T: PreparedTranscript, A: ProverAdvice>(
    preprocessing: &ProverPreprocessing<S>,
    statement: &Statement,
    witness: &BinaryJoltWitness,
    backend: &BinaryJoltBackend<F128>,
    proving: &impl ProvingBackend,
    input: Option<RecordInput>,
    advice_replay: Option<&AdviceReplay>,
    parameters: &S::TraceParameters,
    make_advice: impl FnOnce(&CheckedInputs<'_, S>, u8) -> Result<A, BinaryJoltProverError>,
    observe: impl FnMut(&'static str),
) -> Result<(Vec<u8>, T), BinaryJoltProverError> {
    let purpose = advice_replay.map_or(IntegerAdmission::Full, IntegerAdmission::Untrusted);
    match &witness.trace {
        WitnessTrace::Narrow(packed) => {
            let admitted = admit_typed_with_records(
                preprocessing,
                statement,
                witness,
                packed,
                purpose,
                AdmissionRows::Supplied,
                input,
            )?;
            prove_fresh::<S, T, A, _>(
                preprocessing,
                backend,
                proving,
                admitted,
                parameters,
                make_advice,
                observe,
            )
        }
        WitnessTrace::Wide(packed) => {
            let admitted = admit_typed_with_records(
                preprocessing,
                statement,
                witness,
                packed,
                purpose,
                AdmissionRows::Supplied,
                input,
            )?;
            prove_fresh::<S, T, A, _>(
                preprocessing,
                &BinaryJoltBackend::optimized(),
                proving,
                admitted,
                parameters,
                make_advice,
                observe,
            )
        }
    }
}

pub(super) fn prove_fresh<
    S: BitsCommitmentProver,
    T: PreparedTranscript,
    A: ProverAdvice,
    D: DigitWord,
>(
    preprocessing: &ProverPreprocessing<S>,
    backend: &BinaryJoltBackend<F128, D>,
    proving: &impl ProvingBackend,
    (checked, log_K_ram, trace, family): Admitted<'_, '_, S, D>,
    parameters: &S::TraceParameters,
    make_advice: impl FnOnce(&CheckedInputs<'_, S>, u8) -> Result<A, BinaryJoltProverError>,
    observe: impl FnMut(&'static str),
) -> Result<(Vec<u8>, T), BinaryJoltProverError> {
    let advice = make_advice(&checked, S::transcript_parameter_set(parameters))?;
    prove_checked(
        preprocessing,
        (
            checked,
            log_K_ram,
            trace,
            family.as_ref().map(|family| (family, None)),
        ),
        backend,
        proving,
        parameters,
        advice,
        observe,
    )
}

pub(super) fn prove_checked<S: BitsCommitmentProver, T: PreparedTranscript, D: DigitWord>(
    preprocessing: &ProverPreprocessing<S>,
    (checked, log_K_ram, trace, family): (
        CheckedInputs<'_, S>,
        u8,
        TraceRef<'_, D>,
        Option<AdmittedFamily<'_>>,
    ),
    backend: &BinaryJoltBackend<F128, D>,
    proving: &impl ProvingBackend,
    parameters: &S::TraceParameters,
    advice: impl ProverAdvice,
    observe: impl FnMut(&'static str),
) -> Result<(Vec<u8>, T), BinaryJoltProverError> {
    prove_checked_in(
        ProofExecution::new(SourcePreparation::Cpu),
        preprocessing,
        (checked, log_K_ram, trace, family),
        backend,
        proving,
        parameters,
        advice,
        observe,
    )
}

/// [`prove_checked`] in a caller's execution, which may bind device records.
#[expect(
    clippy::too_many_arguments,
    reason = "the CPU kernel registry and the proving backend are separate inputs"
)]
pub(super) fn prove_checked_in<S: BitsCommitmentProver, T: PreparedTranscript, D: DigitWord>(
    mut execution: ProofExecution,
    preprocessing: &ProverPreprocessing<S>,
    (checked, log_K_ram, trace, family): (
        CheckedInputs<'_, S>,
        u8,
        TraceRef<'_, D>,
        Option<AdmittedFamily<'_>>,
    ),
    backend: &BinaryJoltBackend<F128, D>,
    proving: &impl ProvingBackend,
    parameters: &S::TraceParameters,
    advice: impl ProverAdvice,
    observe: impl FnMut(&'static str),
) -> Result<(Vec<u8>, T), BinaryJoltProverError> {
    let integer = family.and_then(|(family, _)| family.integer_records());
    execution.coverage = integer.map(|records| CoverageSlot {
        records: Some(Arc::clone(records)),
        integer: None,
    });
    execution.run(|execution| {
        prove_in_execution_with::<S, T, D>(
            preprocessing,
            checked,
            log_K_ram,
            trace,
            family,
            backend,
            proving,
            parameters,
            execution,
            None,
            advice,
            observe,
        )
    })
}

/// Collects validated row-band scatter jobs for each class's advice and pointers.
/// A port placement takes the port writer with the traced port calls' records.
pub(crate) fn collect_jobs<'a>(
    total_rows: usize,
    placement: &'a BigintPlacement,
    records: &'a BigintRecords,
    jobs: &mut Vec<BandJob<'a>>,
) -> Result<(), BinaryJoltProverError> {
    if &records.counts() != placement.counts() {
        return Err(shape());
    }
    #[cfg(not(target_os = "zkvm"))]
    if placement
        .classes()
        .iter()
        .any(|class| class.ports().is_some())
    {
        return ports::collect_witness_jobs(total_rows, placement, records, jobs);
    }
    for class in placement.classes() {
        let rows = records.rows.get(class.ordinal()).ok_or_else(shape)?;
        let pointers = records.pointers.get(class.ordinal()).ok_or_else(shape)?;
        if pointers.len() != rows.len() {
            return Err(shape());
        }
        collect_advice_jobs(total_rows, class, rows, jobs)?;
        let pointer = class.pointer().ok_or_else(shape)?;
        collect_pointer_jobs(
            total_rows,
            pointer,
            pointers.len(),
            move |idx| {
                pointers
                    .get(idx)
                    .map(|&cycle| cycle as u64)
                    .ok_or_else(shape)
            },
            jobs,
        )?;
    }
    Ok(())
}

/// Chunk size in records for parallel rectangle scatters; a multiple of 256 so
/// every chunk aligns to whole `BitsRow`s for any `rect.log_columns <= 8`.
#[cfg(not(target_os = "zkvm"))]
const WRITE_CHUNK_RECORDS: usize = 256;

#[cfg(not(target_os = "zkvm"))]
fn write_rect_parallel<T, F>(
    committed: &mut [BitsRow],
    rect: Rect,
    stride: usize,
    items: &[T],
    write_chunk: F,
) -> Result<(), BinaryJoltProverError>
where
    T: Sync,
    F: Fn(&[T], &mut [BitsRow], Rect) -> Result<(), BinaryJoltProverError> + Sync,
{
    if items.is_empty() {
        return Ok(());
    }
    if rect.log_columns > 8 {
        return Err(shape());
    }
    let col_bits = rect.log_columns as usize;
    let start_row = usize::try_from(rect.row).map_err(|_| shape())?;
    let total_bits = items.len().checked_mul(stride).ok_or_else(shape)?;
    let needed_rows = total_bits.div_ceil(1_usize << col_bits);
    let end_row = start_row.checked_add(needed_rows).ok_or_else(shape)?;
    let rect_rows = committed.get_mut(start_row..end_row).ok_or_else(shape)?;
    let local = Rect { row: 0, ..rect };
    let rows_per_chunk = WRITE_CHUNK_RECORDS.checked_mul(stride).ok_or_else(shape)? >> col_bits;
    if items.len() <= WRITE_CHUNK_RECORDS || rows_per_chunk == 0 {
        return write_chunk(items, rect_rows, local);
    }
    items
        .par_chunks(WRITE_CHUNK_RECORDS)
        .zip(rect_rows.par_chunks_mut(rows_per_chunk))
        .try_for_each(|(chunk, rows_slice)| write_chunk(chunk, rows_slice, local))
}

fn set_word(
    committed: &mut [BitsRow],
    (column, row): (usize, u64),
    word: u64,
) -> Result<(), BinaryJoltProverError> {
    let target = committed
        .get_mut(row as usize)
        .and_then(|row| row.get_mut(column / 64))
        .ok_or_else(shape)?;
    *target |= word;
    Ok(())
}

fn write_advice_words(
    rows_slice: &mut [BitsRow],
    local: Rect,
    first: usize,
    width: usize,
    row_stride: usize,
    words_chunk: &[u64],
) -> Result<(), BinaryJoltProverError> {
    if width >= 64 && first.is_multiple_of(64) && local.log_columns >= 6 {
        for (record, words) in words_chunk.chunks_exact(row_stride).enumerate() {
            let offset = (record * width) as u64;
            for bit in (0..width).step_by(64) {
                let value = *words.get((first + bit) / 64).ok_or_else(shape)?;
                if value != 0 {
                    set_word(rows_slice, local.cell(offset + bit as u64), value)?;
                }
            }
        }
        return Ok(());
    }
    if width >= 64
        && first.is_multiple_of(64)
        && local.log_columns < 6
        && local.column % 64 + (1_usize << local.log_columns) <= 64
    {
        let cols = 1_usize << local.log_columns;
        let mask = (1_u64 << cols) - 1;
        let rows_per_word = 64 / cols;
        let word_col = local.column / 64;
        let bit_shift = local.column % 64;
        for (record, words) in words_chunk.chunks_exact(row_stride).enumerate() {
            let offset = (record * width) as u64;
            for bit in (0..width).step_by(64) {
                let mut rest = *words.get((first + bit) / 64).ok_or_else(shape)?;
                if rest == 0 {
                    continue;
                }
                let row_base = ((offset + bit as u64) >> local.log_columns) as usize;
                for r in 0..rows_per_word {
                    let chunk = rest & mask;
                    if chunk != 0 {
                        let target = rows_slice
                            .get_mut(row_base + r)
                            .and_then(|row| row.get_mut(word_col))
                            .ok_or_else(shape)?;
                        *target |= chunk << bit_shift;
                    }
                    rest >>= cols;
                }
            }
        }
        return Ok(());
    }
    for (record, words) in words_chunk.chunks_exact(row_stride).enumerate() {
        let offset = (record * width) as u64;
        for bit in 0..width {
            let value =
                (words.get((first + bit) / 64).ok_or_else(shape)? >> ((first + bit) % 64)) & 1;
            if value != 0 {
                let cell = local.cell(offset + bit as u64);
                set_word(rows_slice, cell, value << (cell.0 % 64))?;
            }
        }
    }
    Ok(())
}

pub(super) fn collect_advice_jobs<'a>(
    total_rows: usize,
    placement: &'a BigintClassPlacement,
    rows: &'a BigintRows,
    jobs: &mut Vec<BandJob<'a>>,
) -> Result<(), BinaryJoltProverError> {
    if rows.len() as u64 != placement.live() {
        return Err(shape());
    }
    let capacity = placement.capacity();
    let spans = capacity.count_ones() as usize;
    if rows.len() as u64 > capacity || spans == 0 || !placement.rects().len().is_multiple_of(spans)
    {
        return Err(shape());
    }
    let row_stride = rows.stride();
    let all_words = rows.words();
    for group in placement.rects().chunks_exact(spans) {
        for (&(first, rect), (start, log)) in group.iter().zip(ranges(capacity)) {
            let start_idx = start as usize;
            let span_len = (1_usize << log).min(rows.len().saturating_sub(start_idx));
            if span_len == 0 {
                continue;
            }
            if rect.log_columns > 8 {
                return Err(shape());
            }
            let log_width = (rect.log_columns + rect.log_rows)
                .checked_sub(log)
                .ok_or_else(shape)?;
            let width = 1_usize.checked_shl(log_width).ok_or_else(shape)?;
            let first = first as usize;
            let span_words = all_words
                .get(start_idx * row_stride..(start_idx + span_len) * row_stride)
                .ok_or_else(shape)?;
            let rows_per_record = 1_usize << log_width.saturating_sub(rect.log_columns);
            let live_rows =
                live_row_count(rect.log_columns, log_width, span_len).ok_or_else(shape)?;
            let local = Rect { row: 0, ..rect };
            let job = BandJob::new_live(
                total_rows,
                rect,
                rows_per_record,
                live_rows,
                move |rows_slice, first_row| {
                    let range = band_record_range(
                        local.log_columns,
                        log_width,
                        first_row,
                        rows_slice.len(),
                        span_len,
                    );
                    if range.is_empty() {
                        return Ok(());
                    }
                    let words_chunk = span_words
                        .get(range.start * row_stride..range.end * row_stride)
                        .ok_or_else(shape)?;
                    write_advice_words(rows_slice, local, first, width, row_stride, words_chunk)
                },
            )
            .ok_or_else(shape)?;
            jobs.push(job);
        }
    }
    Ok(())
}

/// ORs each live record's advice bits into the class's advice rectangles,
/// one 64-bit store per word when a rectangle has at least 64 columns.
#[cfg(not(target_os = "zkvm"))]
fn write_advice(
    committed: &mut [BitsRow],
    placement: &BigintClassPlacement,
    rows: &BigintRows,
) -> Result<(), BinaryJoltProverError> {
    if rows.len() as u64 != placement.live() {
        return Err(shape());
    }
    let capacity = placement.capacity();
    let spans = capacity.count_ones() as usize;
    if rows.len() as u64 > capacity || spans == 0 || !placement.rects().len().is_multiple_of(spans)
    {
        return Err(shape());
    }
    let row_stride = rows.stride();
    let all_words = rows.words();
    for group in placement.rects().chunks_exact(spans) {
        for (&(first, rect), (start, log)) in group.iter().zip(ranges(capacity)) {
            let start_idx = start as usize;
            let span_len = (1_usize << log).min(rows.len().saturating_sub(start_idx));
            if span_len == 0 {
                continue;
            }
            if rect.log_columns > 8 {
                return Err(shape());
            }
            let log_width = (rect.log_columns + rect.log_rows)
                .checked_sub(log)
                .ok_or_else(shape)?;
            let width = 1_usize.checked_shl(log_width).ok_or_else(shape)?;
            let first = first as usize;
            let col_bits = rect.log_columns as usize;
            let start_row = usize::try_from(rect.row).map_err(|_| shape())?;
            let total_bits = span_len.checked_mul(width).ok_or_else(shape)?;
            let needed_rows = total_bits.div_ceil(1_usize << col_bits);
            let end_row = start_row.checked_add(needed_rows).ok_or_else(shape)?;
            let rect_rows = committed.get_mut(start_row..end_row).ok_or_else(shape)?;
            let local = Rect { row: 0, ..rect };
            let span_words = all_words
                .get(start_idx * row_stride..(start_idx + span_len) * row_stride)
                .ok_or_else(shape)?;
            let rows_per_chunk =
                WRITE_CHUNK_RECORDS.checked_mul(width).ok_or_else(shape)? >> col_bits;
            if span_len <= WRITE_CHUNK_RECORDS || rows_per_chunk == 0 {
                write_advice_words(rect_rows, local, first, width, row_stride, span_words)?;
            } else {
                let words_per_chunk = WRITE_CHUNK_RECORDS
                    .checked_mul(row_stride)
                    .ok_or_else(shape)?;
                span_words
                    .par_chunks(words_per_chunk)
                    .zip(rect_rows.par_chunks_mut(rows_per_chunk))
                    .try_for_each(|(chunk, rows_slice)| {
                        write_advice_words(rows_slice, local, first, width, row_stride, chunk)
                    })?;
            }
        }
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "pointer indicator scatter shares geometry and prefiltered digit specs across bands"
)]
fn write_pointer_range(
    rows_slice: &mut [BitsRow],
    local: Rect,
    geometry: &Pointer,
    col_range: Range<usize>,
    check_bounds: bool,
    active_digits: &[(u32, u64, usize)],
    indices: Range<usize>,
    value_at: impl Fn(usize) -> Result<u64, BinaryJoltProverError>,
) -> Result<(), BinaryJoltProverError> {
    let col_first = col_range.start;
    let stride = col_range.end - col_first;
    let col_bits = local.log_columns;
    let col_mask = (1_u64 << col_bits) - 1;
    let col_base = local.column;
    for (j, idx) in indices.enumerate() {
        let value = value_at(idx)?;
        if check_bounds {
            geometry.check(value).map_err(crate::bitz::front::error)?;
        }
        let base_offset = (j * stride) as u64;
        for &(s, m, ind_start) in active_digits {
            let digit = (value >> s) & m;
            if digit == 0 {
                continue;
            }
            let indicator = ind_start + digit as usize - 1;
            if col_range.contains(&indicator) {
                let pos = base_offset + (indicator - col_first) as u64;
                let row = (pos >> col_bits) as usize;
                let col = col_base + (pos & col_mask) as usize;
                let target = rows_slice
                    .get_mut(row)
                    .and_then(|row| row.get_mut(col / 64))
                    .ok_or_else(shape)?;
                *target |= 1_u64 << (col % 64);
            }
        }
    }
    Ok(())
}

pub(super) fn collect_pointer_jobs<'a>(
    total_rows: usize,
    pointer: &'a BigintPointer,
    live_len: usize,
    value_at: impl Fn(usize) -> Result<u64, BinaryJoltProverError> + Send + Sync + 'a,
    jobs: &mut Vec<BandJob<'a>>,
) -> Result<(), BinaryJoltProverError> {
    if live_len == 0 {
        return Ok(());
    }
    if live_len as u64 > pointer.capacity() {
        return Err(shape());
    }
    let geometry = pointer.pointer();
    let widths = geometry.widths();
    let mut digit_specs = Vec::with_capacity(widths.len());
    let mut shift = 0_u32;
    let mut first_ind = 0_usize;
    for &width in widths {
        let mask = (1_u64 << width) - 1;
        let count = (1_usize << width) - 1;
        digit_specs.push((shift, mask, first_ind, first_ind + count));
        shift += width;
        first_ind += count;
    }
    let value_at = Arc::new(value_at);
    for block in pointer.blocks() {
        let rec_range = block.records();
        let start = usize::try_from(rec_range.start).map_err(|_| shape())?;
        let end = usize::try_from(rec_range.end)
            .map_err(|_| shape())?
            .min(live_len);
        if start >= end {
            continue;
        }
        let span_len = end - start;
        let col_range = block.columns();
        let col_first = col_range.start;
        let col_end = col_range.end;
        let stride = col_end - col_first;
        if stride == 0 || !stride.is_power_of_two() {
            return Err(shape());
        }
        let log_width = stride.ilog2();
        let rect = block.rect();
        if rect.log_columns > 8 {
            return Err(shape());
        }
        let active_digits: Vec<(u32, u64, usize)> = digit_specs
            .iter()
            .filter_map(|&(s, m, ind_start, ind_end)| {
                (ind_start < col_end && ind_end > col_first).then_some((s, m, ind_start))
            })
            .collect();
        let check_bounds = col_first == 0;
        let rows_per_record = 1_usize << log_width.saturating_sub(rect.log_columns);
        let live_rows = live_row_count(rect.log_columns, log_width, span_len).ok_or_else(shape)?;
        let local = Rect { row: 0, ..rect };
        let value_at = Arc::clone(&value_at);
        let job = BandJob::new_live(
            total_rows,
            rect,
            rows_per_record,
            live_rows,
            move |rows_slice, first_row| {
                let range = band_record_range(
                    local.log_columns,
                    log_width,
                    first_row,
                    rows_slice.len(),
                    span_len,
                );
                if range.is_empty() {
                    return Ok(());
                }
                write_pointer_range(
                    rows_slice,
                    local,
                    geometry,
                    col_first..col_end,
                    check_bounds,
                    &active_digits,
                    start + range.start..start + range.end,
                    |idx| value_at(idx),
                )
            },
        )
        .ok_or_else(shape)?;
        jobs.push(job);
    }
    Ok(())
}

/// ORs each live record's affine pointer indicators across every block of `pointer`.
#[cfg(not(target_os = "zkvm"))]
fn write_pointer<T, F>(
    committed: &mut [BitsRow],
    pointer: &BigintPointer,
    items: &[T],
    value_of: F,
) -> Result<(), BinaryJoltProverError>
where
    T: Sync,
    F: Fn(&T) -> Result<u64, BinaryJoltProverError> + Sync,
{
    if items.is_empty() {
        return Ok(());
    }
    if items.len() as u64 > pointer.capacity() {
        return Err(shape());
    }
    let geometry = pointer.pointer();
    let widths = geometry.widths();
    let mut digit_specs = Vec::with_capacity(widths.len());
    let mut shift = 0_u32;
    let mut first_ind = 0_usize;
    for &width in widths {
        let mask = (1_u64 << width) - 1;
        let count = (1_usize << width) - 1;
        digit_specs.push((shift, mask, first_ind, first_ind + count));
        shift += width;
        first_ind += count;
    }
    for block in pointer.blocks() {
        let rec_range = block.records();
        let start = usize::try_from(rec_range.start).map_err(|_| shape())?;
        let end = usize::try_from(rec_range.end)
            .map_err(|_| shape())?
            .min(items.len());
        if start >= end {
            continue;
        }
        let col_range = block.columns();
        let col_first = col_range.start;
        let col_end = col_range.end;
        let stride = col_end - col_first;
        let active_digits: Vec<(u32, u64, usize)> = digit_specs
            .iter()
            .filter_map(|&(s, m, ind_start, ind_end)| {
                (ind_start < col_end && ind_end > col_first).then_some((s, m, ind_start))
            })
            .collect();
        let check_bounds = col_first == 0;
        let span_items = items.get(start..end).ok_or_else(shape)?;
        write_rect_parallel(
            committed,
            block.rect(),
            stride,
            span_items,
            |chunk, rows_slice, local| {
                write_pointer_range(
                    rows_slice,
                    local,
                    geometry,
                    col_first..col_end,
                    check_bounds,
                    &active_digits,
                    0..chunk.len(),
                    |idx| value_of(&chunk[idx]),
                )
            },
        )?;
    }
    Ok(())
}
