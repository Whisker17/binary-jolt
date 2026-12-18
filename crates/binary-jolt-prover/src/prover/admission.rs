//! Admission: the checked statement, the trace recoded at the selected layout
//! and a present family's records, computed before the proof begins.

mod owned;

use super::{advice::AdviceReplay, bigint::RecordInput, ProverPreprocessing};
use crate::bitz::front::shape;
use crate::continuation::capacity::CapacityPolicy;
use crate::family::{
    self, BigintRecordSource, BigintRecords, FamilyCallCounts, PreparedBaseRows,
    ResidentBigintSource, TraceCalls,
};
use crate::integer::{IntegerRecords, IntegerWitnessError};
use crate::stages::link::ports::straddle::{straddle_counts, StraddleEvents};
use crate::stages::link::ports::straddle_records;
use crate::{
    commitment::BitsCommitmentProver,
    error::{BinaryJoltProverError, CapacityError as ProverCapacityError, PrecompileReplayError},
    family::FamilyWitness,
    plane::{
        BinaryJoltWitness, CycleReader, DigitWord, RelayoutTrace, TraceRef, Witness, WitnessId,
        WitnessTrace,
    },
};
use binary_jolt_arith::family::capacity::{CapacityError, RecordEntries, RecordType};
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::{Addon, BitsRow, Configuration, Layout, TraceExponent};
use binary_jolt_isa::PortCycle;
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_kernels::BinaryJoltKernelError;
use binary_jolt_verifier::advice::{
    AdviceError, AdviceIdentity, AdviceRegion, CheckedAdvisedExecution,
};
use binary_jolt_verifier::bitz::bigint::BigintHeader;
use binary_jolt_verifier::{
    admission::{
        descriptor::{rows, DescriptorDigest},
        DescriptorPolicy,
    },
    continuation::Continuation,
    error::{BinaryJoltVerifierError, ProofDecodeError},
    hosting::Hosting,
    proof::check_frontend,
    snapshot::SnapshotIdentity,
    statement::{CheckedInputs, FamilyDescriptor, Statement},
};
use rayon::{
    prelude::{IndexedParallelIterator, IntoParallelRefIterator, ParallelIterator, ParallelSlice},
    ThreadPool,
};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;

fn catch_worker_panic<T>(
    stage: &'static str,
    work: impl FnOnce() -> Result<T, BinaryJoltProverError>,
) -> Result<T, BinaryJoltProverError> {
    catch_unwind(AssertUnwindSafe(work))
        .unwrap_or(Err(BinaryJoltProverError::WorkerPanic { stage }))
}

pub(super) fn run_in_pool<T: Send>(
    pool: Option<&ThreadPool>,
    stage: &'static str,
    work: impl FnOnce() -> T + Send,
) -> Result<T, BinaryJoltProverError> {
    catch_unwind(AssertUnwindSafe(|| match pool {
        Some(pool) => pool.install(work),
        None => work(),
    }))
    .map_err(|_| BinaryJoltProverError::WorkerPanic { stage })
}

/// Stage B resident admission inputs validated against verifier owners without
/// constructing host `BinaryJoltWitness` or `FamilyWitness` buffers.
pub struct ResidentAdmissionSpec<'a> {
    pub statement: &'a Statement,
    pub log_T: TraceExponent,
    pub log_K_ram: u8,
    pub final_pc: u64,
    pub exponents: &'a [u8],
    pub integer_counts: Option<[u64; MOpcode::ALL.len()]>,
    pub bigint_header: Option<BigintHeader>,
    pub require_release_policy: bool,
}

/// Admits a device-resident statement directly through verifier-owned header,
/// release-policy, frontend-member-cap (`check_frontend`), and
/// chain checks without running any host witness scan.
pub fn admit_resident_statement<'a, S: BitsCommitmentProver>(
    preprocessing: &'a ProverPreprocessing<S>,
    spec: ResidentAdmissionSpec<'a>,
) -> Result<CheckedInputs<'a, S>, BinaryJoltProverError> {
    let _admit = tracing::info_span!("rv64i.admit.resident").entered();
    let verifier = preprocessing.verifier();
    let metadata = verifier.program().metadata();
    let configuration = metadata.profile.configuration();
    let _ = verifier
        .integer_registration()
        .map_err(BinaryJoltVerifierError::from)?;
    if spec.require_release_policy {
        if *verifier.admission().policy() != DescriptorPolicy::release() || verifier.key().is_none()
        {
            return Err(BinaryJoltVerifierError::ProofDecode(ProofDecodeError::ProofShape).into());
        }
        let release_full = Configuration::ALL_ON.with(Addon::Xbigint);
        if configuration == release_full {
            let expected = rows::scoped_eth_block_for(release_full, verifier.hash_suite())
                .map_err(|_| BinaryJoltVerifierError::ProofDecode(ProofDecodeError::ProofShape))?;
            let registered = verifier
                .registration()
                .map_err(BinaryJoltVerifierError::from)?;
            if registered != Some(&expected) {
                return Err(
                    BinaryJoltVerifierError::ProofDecode(ProofDecodeError::ProofShape).into(),
                );
            }
        }
    }
    let checked = if configuration.xbigint() {
        let header = spec.bigint_header.ok_or_else(shape)?;
        CheckedInputs::of_header(
            verifier,
            spec.statement,
            spec.log_T,
            spec.log_K_ram,
            spec.exponents,
            spec.final_pc,
        )?
        .with_key_bigint_counts(header)?
    } else if let Some(counts) = spec.integer_counts {
        CheckedInputs::of_integer_header(
            verifier,
            spec.statement,
            spec.log_T,
            spec.log_K_ram,
            spec.exponents,
            spec.final_pc,
            &counts,
        )?
    } else {
        CheckedInputs::of_header(
            verifier,
            spec.statement,
            spec.log_T,
            spec.log_K_ram,
            spec.exponents,
            spec.final_pc,
        )?
    };
    let hosting = checked.hosting().map_err(BinaryJoltVerifierError::from)?;
    let _ = check_frontend(&checked, &hosting)?;
    let _ = checked.chains().map_err(BinaryJoltVerifierError::from)?;
    Ok(checked)
}

/// A present family's records and any previously built committed table.
pub(super) type AdmittedFamily<'a> = (&'a FamilyWitness, Option<&'a Arc<[BitsRow]>>);

/// What admitting a narrow witness computed: the selected family plan, the
/// trace recoded at its layout, and a present family's records with their
/// committed table. [`Self::checked`] rebuilds the checked statement from the
/// plan without walking the trace, so a pipeline admits each chunk on its
/// producer thread and the proof starts at commitment.
///
/// A proof reuses an admission only for the witness it was computed for:
/// clones share the witness's [`WitnessId`], and every constructor and
/// transformation renews it. In-crate tests that assign witness fields
/// directly prove without a stored admission.
pub struct WitnessAdmission {
    statement: Statement,
    advice_digest: Option<[u8; 32]>,
    witness: WitnessId,
    basis: Basis,
    log_K_ram: u8,
    selection: Selection,
    relaid: Option<RelayoutTrace<u64>>,
    family: Option<(FamilyWitness, Arc<[BitsRow]>)>,
    #[cfg(feature = "test-utils")]
    recoded_from: Option<Layout>,
}

/// What admission reads besides the witness and statement: the commitment
/// scheme and the program its initial-RAM checks use.
#[derive(PartialEq, Eq)]
struct Basis {
    scheme: &'static str,
    program: [u8; 32],
    descriptor: Option<DescriptorDigest>,
}

impl Basis {
    fn of<S: BitsCommitmentProver>(
        preprocessing: &ProverPreprocessing<S>,
    ) -> Result<Self, BinaryJoltProverError> {
        Ok(Self {
            scheme: std::any::type_name::<S>(),
            descriptor: preprocessing.descriptor_digest(),
            program: *preprocessing.program().binding_digest(),
        })
    }
}

pub(super) struct Selection {
    declared: RecordEntries,
    calls: FamilyCallCounts,
    straddles: [u64; RecordType::STRADDLE_CLASSES],
    arithmetic: BigintHeader,
}

#[derive(Clone, Copy)]
pub(super) enum AdmissionRows {
    Supplied,
    PreflightedCommitted,
    PreflightedNative,
}

impl Selection {
    fn checked<'a, S: BitsCommitmentProver>(
        &self,
        preprocessing: &'a ProverPreprocessing<S>,
        statement: &'a Statement,
        log_T: TraceExponent,
        log_K_ram: u8,
        final_pc: u64,
        advised: bool,
    ) -> Result<CheckedInputs<'a, S>, BinaryJoltVerifierError> {
        CheckedInputs::of_record_header(
            preprocessing,
            statement,
            log_T,
            log_K_ram,
            self.declared.clone(),
            final_pc,
            advised,
        )
    }
}

impl WitnessAdmission {
    /// Rebind the original unpadded census without rescanning the trace.
    pub fn record_entries(&self, policy: &CapacityPolicy) -> Result<RecordEntries, CapacityError> {
        self.selection.calls.declare(
            &self.selection.arithmetic.integer_counts,
            &self.selection.arithmetic.counts,
            &self.selection.straddles,
            policy,
        )
    }

    /// The capacity vector admitted for this witness, including any run profile.
    pub fn declared_records(&self) -> Option<&RecordEntries> {
        Some(&self.selection.declared)
    }

    pub(crate) fn set_snapshot_out(&mut self, identity: SnapshotIdentity) {
        if let Some(
            Continuation::First { snapshot_out, .. } | Continuation::Middle { snapshot_out, .. },
        ) = self.statement.continuation.as_mut()
        {
            *snapshot_out = identity;
        }
    }

    pub(crate) fn new<'a, S: BitsCommitmentProver>(
        preprocessing: &'a ProverPreprocessing<S>,
        statement: &'a Statement,
        witness: &BinaryJoltWitness,
    ) -> Result<(CheckedInputs<'a, S>, Self), BinaryJoltProverError> {
        Self::new_with_advice(preprocessing, statement, witness, None)
    }

    /// Admits a narrow witness with a device-resident bigint source, keeping
    /// bigint records resident instead of placing host `BigintRecords`.
    pub fn new_with_resident_bigint<'a, S: BitsCommitmentProver>(
        preprocessing: &'a ProverPreprocessing<S>,
        statement: &'a Statement,
        witness: &BinaryJoltWitness,
        resident: ResidentBigintSource,
    ) -> Result<(CheckedInputs<'a, S>, Self), BinaryJoltProverError> {
        Self::with_rows_and_records(
            preprocessing,
            statement,
            witness,
            AdmissionRows::Supplied,
            IntegerAdmission::Full,
            Some(RecordInput::Resident(resident)),
        )
    }

    pub(super) fn new_with_advice<'a, S: BitsCommitmentProver>(
        preprocessing: &'a ProverPreprocessing<S>,
        statement: &'a Statement,
        witness: &BinaryJoltWitness,
        advice: Option<&AdviceReplay>,
    ) -> Result<(CheckedInputs<'a, S>, Self), BinaryJoltProverError> {
        Self::with_rows(
            preprocessing,
            statement,
            witness,
            AdmissionRows::Supplied,
            advice.map_or(IntegerAdmission::Full, IntegerAdmission::Untrusted),
        )
    }

    fn with_rows<'a, S: BitsCommitmentProver>(
        preprocessing: &'a ProverPreprocessing<S>,
        statement: &'a Statement,
        witness: &BinaryJoltWitness,
        storage: AdmissionRows,
        purpose: IntegerAdmission<'_>,
    ) -> Result<(CheckedInputs<'a, S>, Self), BinaryJoltProverError> {
        Self::with_rows_and_records(preprocessing, statement, witness, storage, purpose, None)
    }

    fn with_rows_and_records<'a, S: BitsCommitmentProver>(
        preprocessing: &'a ProverPreprocessing<S>,
        statement: &'a Statement,
        witness: &BinaryJoltWitness,
        storage: AdmissionRows,
        purpose: IntegerAdmission<'_>,
        records: Option<RecordInput>,
    ) -> Result<(CheckedInputs<'a, S>, Self), BinaryJoltProverError> {
        let ((checked, log_K_ram, trace, family), selection) =
            admit_with_purpose(preprocessing, statement, witness, purpose, storage, records)?;
        let configuration = checked.layout().configuration();
        let canonical = match storage {
            AdmissionRows::PreflightedNative if !configuration.xbigint() => {
                trace.relayout(checked.layout())?
            }
            _ => None,
        };
        let trace = canonical
            .as_ref()
            .map_or(trace, |relaid| relaid.trace_ref(trace));
        let family = family
            .map(|family| {
                let rows = match family.bigint_source() {
                    Some(BigintRecordSource::Resident(_)) => {
                        family.resident_native_trace(trace, checked.families())?
                    }
                    _ => family.committed_trace(trace, checked.families())?,
                };
                Ok::<_, BinaryJoltProverError>((family, rows))
            })
            .transpose()?;
        let relaid = match canonical {
            Some(canonical) => Some(canonical),
            None if trace.plane_view().layout() != checked.layout() => {
                if let Some((_, rows)) = &family {
                    trace.with_relayout_rows(checked.layout(), Arc::clone(rows))?
                } else {
                    let rows = trace.native_rows(checked.layout(), witness.cycle_count())?;
                    trace.with_relayout_rows(checked.layout(), rows)?
                }
            }
            None => None,
        };
        let admission = Self {
            statement: statement.clone(),
            advice_digest: None,
            witness: witness.id.clone(),
            basis: Basis::of(preprocessing)?,
            log_K_ram,
            selection,
            relaid,
            family,
            #[cfg(feature = "test-utils")]
            recoded_from: None,
        };
        Ok((checked, admission))
    }

    pub(super) fn new_genesis<'a, S: BitsCommitmentProver>(
        preprocessing: &'a ProverPreprocessing<S>,
        statement: &'a Statement,
        witness: &'a BinaryJoltWitness,
        source: &AdviceReplay,
        context: &CheckedAdvisedExecution,
        storage: AdmissionRows,
    ) -> Result<(CheckedInputs<'a, S>, Self), BinaryJoltProverError> {
        let (checked, mut admission) = Self::with_rows(
            preprocessing,
            statement,
            witness,
            storage,
            IntegerAdmission::Untrusted(source),
        )?;
        admission.bind_genesis(source, context)?;
        Ok((checked, admission))
    }

    pub(super) fn bind_genesis(
        &mut self,
        source: &AdviceReplay,
        context: &CheckedAdvisedExecution,
    ) -> Result<(), AdviceError> {
        if source.identity() != context.identity()
            || self
                .statement
                .continuation
                .as_ref()
                .is_some_and(Continuation::has_input)
        {
            return Err(AdviceError::Admission);
        }
        self.advice_digest = Some(*context.digest());
        Ok(())
    }

    pub(super) fn new_resident_genesis<'a, S: BitsCommitmentProver>(
        preprocessing: &'a ProverPreprocessing<S>,
        statement: &'a Statement,
        witness: &'a BinaryJoltWitness,
        context: &CheckedAdvisedExecution,
        storage: AdmissionRows,
    ) -> Result<(CheckedInputs<'a, S>, Self), BinaryJoltProverError> {
        if statement
            .continuation
            .as_ref()
            .is_some_and(Continuation::has_input)
        {
            return Err(AdviceError::Admission.into());
        }
        let (checked, mut admission) = Self::with_rows(
            preprocessing,
            statement,
            witness,
            storage,
            IntegerAdmission::ResidentGenesis(context.identity()),
        )?;
        admission.advice_digest = Some(*context.digest());
        Ok((checked, admission))
    }

    pub(super) fn admits_advised<S: BitsCommitmentProver>(
        &self,
        preprocessing: &ProverPreprocessing<S>,
        statement: &Statement,
        witness: &BinaryJoltWitness,
        context: &CheckedAdvisedExecution,
    ) -> Result<bool, BinaryJoltProverError> {
        Ok(self.advice_digest == Some(*context.digest())
            && self.witness.same(&witness.id)
            && self.statement == *statement
            && self.basis == Basis::of(preprocessing)?)
    }

    pub(super) fn new_imported<'a, S: BitsCommitmentProver>(
        preprocessing: &'a ProverPreprocessing<S>,
        statement: &'a Statement,
        witness: &'a BinaryJoltWitness,
        context: &CheckedAdvisedExecution,
        storage: AdmissionRows,
    ) -> Result<(CheckedInputs<'a, S>, Self), BinaryJoltProverError> {
        if !statement
            .continuation
            .as_ref()
            .is_some_and(Continuation::has_input)
        {
            return Err(AdviceError::Admission.into());
        }
        let (checked, mut admission) = Self::with_rows(
            preprocessing,
            statement,
            witness,
            storage,
            IntegerAdmission::Imported,
        )?;
        admission.advice_digest = Some(*context.digest());
        Ok((checked, admission))
    }

    /// Whether this admission was computed for `witness` under `statement` and `preprocessing`.
    pub(super) fn admits<S: BitsCommitmentProver>(
        &self,
        preprocessing: &ProverPreprocessing<S>,
        statement: &Statement,
        witness: &BinaryJoltWitness,
    ) -> Result<bool, BinaryJoltProverError> {
        Ok(self.advice_digest.is_none()
            && self.witness.same(&witness.id)
            && self.statement == *statement
            && self.basis == Basis::of(preprocessing)?)
    }

    /// The checked statement, rebuilt from the selected plan without walking
    /// the trace: the proving thread's part of `rv64i.admit`.
    pub(super) fn checked<'a, S: BitsCommitmentProver>(
        &self,
        preprocessing: &'a ProverPreprocessing<S>,
        statement: &'a Statement,
        witness: &BinaryJoltWitness,
    ) -> Result<CheckedInputs<'a, S>, BinaryJoltProverError> {
        self.checked_with_advice(preprocessing, statement, witness, false)
    }

    pub(super) fn checked_advised<'a, S: BitsCommitmentProver>(
        &self,
        preprocessing: &'a ProverPreprocessing<S>,
        statement: &'a Statement,
        witness: &BinaryJoltWitness,
    ) -> Result<CheckedInputs<'a, S>, BinaryJoltProverError> {
        self.checked_with_advice(preprocessing, statement, witness, true)
    }

    fn checked_with_advice<'a, S: BitsCommitmentProver>(
        &self,
        preprocessing: &'a ProverPreprocessing<S>,
        statement: &'a Statement,
        witness: &BinaryJoltWitness,
        advice: bool,
    ) -> Result<CheckedInputs<'a, S>, BinaryJoltProverError> {
        let _admit = tracing::info_span!("rv64i.admit").entered();
        let log_T = witness.trace_exponent()?;
        Ok(self.selection.checked(
            preprocessing,
            statement,
            log_T,
            self.log_K_ram,
            witness.final_pc,
            advice,
        )?)
    }

    /// The admitted trace, recoded at the selected layout when it differs.
    pub(super) fn trace<'a>(
        &'a self,
        witness: &'a BinaryJoltWitness,
    ) -> Result<TraceRef<'a, u64>, BinaryJoltProverError> {
        let WitnessTrace::Narrow(packed) = &witness.trace else {
            return Err(BinaryJoltProverError::OutputLayoutMismatch);
        };
        let trace = TraceRef::new(witness.view(), packed);
        Ok(self
            .relaid
            .as_ref()
            .map_or(trace, |relaid| relaid.trace_ref(trace)))
    }

    /// The layout the producer recoded the witness from, when it differed
    /// from the selected one.
    #[cfg(feature = "test-utils")]
    pub fn recoded_from(&self) -> Option<&Layout> {
        self.recoded_from.as_ref()
    }

    pub(super) fn log_K_ram(&self) -> u8 {
        self.log_K_ram
    }

    #[cfg(feature = "test-utils")]
    pub fn family_for_test(&self) -> Option<(&FamilyWitness, &Arc<[BitsRow]>)> {
        self.family.as_ref().map(|(family, rows)| (family, rows))
    }

    pub(super) fn family(&self) -> Option<AdmittedFamily<'_>> {
        self.family
            .as_ref()
            .map(|(family, rows)| (family, Some(rows)))
    }

    pub(super) fn has_owned_buffers(&self) -> bool {
        self.relaid.is_some() || self.family.is_some()
    }

    pub(crate) fn has_relaid(&self) -> bool {
        self.relaid.is_some()
    }

    pub(crate) fn family_rows(&self) -> Option<&Arc<[BitsRow]>> {
        self.family.as_ref().map(|(_, rows)| rows)
    }
}

/// A present family's records and the committed table holding them.
#[cfg(any(test, feature = "test-utils"))]
pub type CommittedFamily = (FamilyWitness, Arc<[BitsRow]>);

/// The admitted family exponents and any records and committed table.
#[cfg(any(test, feature = "test-utils"))]
pub fn family_commitment<S: BitsCommitmentProver>(
    preprocessing: &ProverPreprocessing<S>,
    statement: &Statement,
    witness: &BinaryJoltWitness,
) -> Result<(Vec<u8>, Option<CommittedFamily>), BinaryJoltProverError> {
    let (checked, _, trace, family) = admit(preprocessing, statement, witness)?;
    let exponents = checked.families().exponents();
    let Some(family) = family else {
        return Ok((exponents, None));
    };
    let rows = family.committed_trace(trace, checked.families())?;
    Ok((exponents, Some((family, rows))))
}

/// The checked statement, the RAM exponent, the admitted trace and, for a
/// present family, its witness.
pub(super) type Admitted<'a, 'w, S, D = u64> = (
    CheckedInputs<'a, S>,
    u8,
    TraceRef<'w, D>,
    Option<FamilyWitness>,
);

pub(super) type AdmittedOwned<'a, 'w, S> =
    (Admitted<'a, 'w, S>, Selection, Option<PreparedBaseRows>);

/// Checks the statement and witness geometry and prepares the family records.
#[cfg(any(test, feature = "test-utils"))]
pub(super) fn admit<'a, 'w, S: BitsCommitmentProver>(
    preprocessing: &'a ProverPreprocessing<S>,
    statement: &'a Statement,
    witness: &'w BinaryJoltWitness,
) -> Result<Admitted<'a, 'w, S>, BinaryJoltProverError> {
    admit_with_purpose(
        preprocessing,
        statement,
        witness,
        IntegerAdmission::Full,
        AdmissionRows::Supplied,
        None,
    )
    .map(|(admitted, _)| admitted)
}

#[derive(Clone, Copy)]
pub(super) enum IntegerAdmission<'a> {
    Full,
    Untrusted(&'a AdviceReplay),
    ResidentGenesis(&'a AdviceIdentity),
    Imported,
}

fn admit_with_purpose<'a, 'w, S: BitsCommitmentProver>(
    preprocessing: &'a ProverPreprocessing<S>,
    statement: &'a Statement,
    witness: &'w BinaryJoltWitness,
    purpose: IntegerAdmission<'_>,
    storage: AdmissionRows,
    records: Option<RecordInput>,
) -> Result<(Admitted<'a, 'w, S>, Selection), BinaryJoltProverError> {
    admit_with_purpose_in_pool(
        preprocessing,
        statement,
        witness,
        purpose,
        storage,
        records,
        None,
    )
}

pub(super) fn admit_with_purpose_in_pool<'a, 'w, S: BitsCommitmentProver>(
    preprocessing: &'a ProverPreprocessing<S>,
    statement: &'a Statement,
    witness: &'w BinaryJoltWitness,
    purpose: IntegerAdmission<'_>,
    storage: AdmissionRows,
    records: Option<RecordInput>,
    pool: Option<&ThreadPool>,
) -> Result<(Admitted<'a, 'w, S>, Selection), BinaryJoltProverError> {
    match &witness.trace {
        WitnessTrace::Narrow(packed) => admit_counted_in_pool(
            preprocessing,
            statement,
            witness,
            packed,
            purpose,
            storage,
            records,
            pool,
        ),
        WitnessTrace::Wide(_) => {
            let log_K_ram = u8::try_from(witness.layout.log_K_ram()).map_err(|_| {
                BinaryJoltProverError::RamDimension {
                    log_K_ram: witness.layout.log_K_ram(),
                }
            })?;
            let checked = CheckedInputs::of_statement(
                preprocessing,
                statement,
                witness.trace_exponent()?,
                log_K_ram,
                witness.final_pc,
            )?;
            if checked.layout().log_sheets() != 0 {
                return Err(BinaryJoltProverError::UnsupportedTraceWidth {
                    log_sheets: checked.layout().log_sheets(),
                });
            }
            let _ = TraceLayout::new(checked.layout())
                .fields()
                .packed::<u64>()
                .map_err(BinaryJoltKernelError::from)?;
            Err(BinaryJoltProverError::RowCount {
                expected: 1usize << checked.log_T(),
                bits: witness.bits.len(),
                words: witness.cycle_count(),
            })
        }
    }
}

pub(super) fn admit_owned_with_base_in_pool<'a, 'w, S: BitsCommitmentProver>(
    preprocessing: &'a ProverPreprocessing<S>,
    statement: &'a Statement,
    witness: &'w BinaryJoltWitness,
    purpose: IntegerAdmission<'_>,
    storage: AdmissionRows,
    pool: Option<&ThreadPool>,
    can_reuse_in_place: bool,
) -> Result<AdmittedOwned<'a, 'w, S>, BinaryJoltProverError> {
    let WitnessTrace::Narrow(packed) = &witness.trace else {
        let (admitted, selection) = admit_with_purpose_in_pool(
            preprocessing,
            statement,
            witness,
            purpose,
            storage,
            None,
            pool,
        )?;
        return Ok((admitted, selection, None));
    };
    let _admit = tracing::info_span!("rv64i.admit").entered();
    let log_K_ram = u8::try_from(witness.layout.log_K_ram()).map_err(|_| {
        BinaryJoltProverError::RamDimension {
            log_K_ram: witness.layout.log_K_ram(),
        }
    })?;
    let log_T = witness.trace_exponent()?;
    let configuration = preprocessing.program().metadata().profile.configuration();
    let _ = preprocessing
        .integer_registration()
        .map_err(BinaryJoltVerifierError::from)?;
    let inputs = run_in_pool(pool, "witness admission scan", || {
        FamilyInputs::scan(configuration, witness, packed, None)
    })??;
    let calls = inputs
        .calls
        .as_ref()
        .map(TraceCalls::counts)
        .unwrap_or_default();
    let straddles = if configuration.zicclsm() {
        straddle_counts(&inputs.straddles)
    } else {
        [0; RecordType::STRADDLE_CLASSES]
    };
    let counts = inputs.arithmetic_counts();
    let declared = calls
        .declare(
            &counts.integer_counts,
            &counts.counts,
            &straddles,
            witness.capacity_policy(),
        )
        .map_err(|_| ProverCapacityError::Resource("record profile"))?;
    let selection = Selection {
        declared,
        calls,
        straddles,
        arithmetic: counts,
    };
    let checked = tracing::info_span!("rv64i.admit.header_plan").in_scope(|| {
        selection.checked(
            preprocessing,
            statement,
            log_T,
            log_K_ram,
            witness.final_pc,
            !matches!(purpose, IntegerAdmission::Full),
        )
    })?;
    validate_witness_geometry(&checked, witness, packed)?;
    let resident_ram_check = if checked.role().has_input() {
        None
    } else if let IntegerAdmission::ResidentGenesis(identity) = purpose {
        Some((
            witness.initial_ram.as_slice(),
            checked.input_words(),
            preprocessing.image_slice(),
            identity.region(),
        ))
    } else {
        validate_witness_initial_ram(preprocessing, &checked, witness, purpose)?;
        None
    };
    let check_after_ram = || -> Result<(), BinaryJoltProverError> {
        validate_witness_state(&checked, witness)?;
        let hosting = match storage {
            AdmissionRows::Supplied => {
                Some(checked.hosting().map_err(BinaryJoltVerifierError::from)?)
            }
            AdmissionRows::PreflightedCommitted | AdmissionRows::PreflightedNative => None,
        };
        if let Some(hosting) = hosting.as_deref() {
            let _ = check_frontend(&checked, hosting)?;
        }
        if checked.layout().configuration().xbigint() {
            validate_trace_width::<u64>(checked.layout())?;
        }
        Ok(())
    };
    if let Err(error) = check_after_ram() {
        if let Some((initial_ram, input_words, image_slice, region)) = resident_ram_check {
            catch_worker_panic("witness admission validate", || {
                validate_witness_initial_ram_resident(initial_ram, input_words, image_slice, region)
            })?;
        }
        return Err(error);
    }
    let trace = TraceRef::new(witness.view(), packed);
    let families = checked.families();
    let bigint = checked.layout().configuration().xbigint();
    let has_family = bigint || families.has_live_records();
    let rows_needed = (1_usize << families.log_T()) << families.placement().log_committed_sheets();
    let layout_changed = witness.layout != *checked.layout();
    let preserve_native_bits =
        matches!(storage, AdmissionRows::PreflightedNative) && !bigint && !layout_changed;
    let owned_len = witness.bits().len();
    let preallocate_rows = has_family
        && !preserve_native_bits
        && (owned_len != rows_needed || (layout_changed && !can_reuse_in_place));
    let (ram_res, (family_res, base_rows_res)) =
        run_in_pool(pool, "witness admission build", || {
            rayon::join(
                || {
                    if let Some((initial_ram, input_words, image_slice, region)) =
                        resident_ram_check
                    {
                        validate_witness_initial_ram_resident(
                            initial_ram,
                            input_words,
                            image_slice,
                            region,
                        )
                    } else {
                        Ok(())
                    }
                },
                || {
                    rayon::join(
                        || {
                            if has_family {
                                inputs.build_checked(families, bigint)
                            } else {
                                Ok(None)
                            }
                        },
                        || {
                            if preallocate_rows {
                                family::prepare_base_rows(trace, families).map(Some)
                            } else {
                                Ok(None)
                            }
                        },
                    )
                },
            )
        })?;
    ram_res?;
    let family = family_res?;
    let base_rows = base_rows_res?;
    Ok(((checked, log_K_ram, trace, family), selection, base_rows))
}

pub(super) fn admit_typed_with_records<'a, 'w, S: BitsCommitmentProver, D: DigitWord>(
    preprocessing: &'a ProverPreprocessing<S>,
    statement: &'a Statement,
    witness: &'w BinaryJoltWitness,
    packed: &'w Witness<D>,
    purpose: IntegerAdmission<'_>,
    storage: AdmissionRows,
    records: Option<RecordInput>,
) -> Result<Admitted<'a, 'w, S, D>, BinaryJoltProverError> {
    admit_counted(
        preprocessing,
        statement,
        witness,
        packed,
        purpose,
        storage,
        records,
    )
    .map(|(admitted, _)| admitted)
}

pub(super) fn admit_counted<'a, 'w, S: BitsCommitmentProver, D: DigitWord>(
    preprocessing: &'a ProverPreprocessing<S>,
    statement: &'a Statement,
    witness: &'w BinaryJoltWitness,
    packed: &'w Witness<D>,
    purpose: IntegerAdmission<'_>,
    storage: AdmissionRows,
    records: Option<RecordInput>,
) -> Result<(Admitted<'a, 'w, S, D>, Selection), BinaryJoltProverError> {
    admit_counted_in_pool(
        preprocessing,
        statement,
        witness,
        packed,
        purpose,
        storage,
        records,
        None,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "optional pool bounds background chunk admission off the global Rayon pool"
)]
fn admit_counted_in_pool<'a, 'w, S: BitsCommitmentProver, D: DigitWord>(
    preprocessing: &'a ProverPreprocessing<S>,
    statement: &'a Statement,
    witness: &'w BinaryJoltWitness,
    packed: &'w Witness<D>,
    purpose: IntegerAdmission<'_>,
    storage: AdmissionRows,
    records: Option<RecordInput>,
    pool: Option<&ThreadPool>,
) -> Result<(Admitted<'a, 'w, S, D>, Selection), BinaryJoltProverError> {
    let _admit = tracing::info_span!("rv64i.admit").entered();
    let log_K_ram = u8::try_from(witness.layout.log_K_ram()).map_err(|_| {
        BinaryJoltProverError::RamDimension {
            log_K_ram: witness.layout.log_K_ram(),
        }
    })?;
    let log_T = witness.trace_exponent()?;
    let configuration = preprocessing.program().metadata().profile.configuration();
    let _ = preprocessing
        .integer_registration()
        .map_err(BinaryJoltVerifierError::from)?;
    let inputs = run_in_pool(pool, "witness admission scan", || {
        FamilyInputs::scan(configuration, witness, packed, records)
    })??;
    let calls = inputs
        .calls
        .as_ref()
        .map(TraceCalls::counts)
        .unwrap_or_default();
    let straddles = if configuration.zicclsm() {
        straddle_counts(&inputs.straddles)
    } else {
        [0; RecordType::STRADDLE_CLASSES]
    };
    let counts = inputs.arithmetic_counts();
    let declared = calls
        .declare(
            &counts.integer_counts,
            &counts.counts,
            &straddles,
            witness.capacity_policy(),
        )
        .map_err(|_| ProverCapacityError::Resource("record profile"))?;
    let selection = Selection {
        declared,
        calls,
        straddles,
        arithmetic: counts,
    };
    let checked = tracing::info_span!("rv64i.admit.header_plan").in_scope(|| {
        selection.checked(
            preprocessing,
            statement,
            log_T,
            log_K_ram,
            witness.final_pc,
            !matches!(purpose, IntegerAdmission::Full),
        )
    })?;
    catch_worker_panic("witness admission validate", || {
        validate_witness(preprocessing, &checked, witness, packed, purpose)
    })?;
    let trace = TraceRef::new(witness.view(), packed);
    let hosting = match storage {
        AdmissionRows::Supplied => Some(checked.hosting().map_err(BinaryJoltVerifierError::from)?),
        AdmissionRows::PreflightedCommitted | AdmissionRows::PreflightedNative => None,
    };
    let family = inputs.build(&checked, hosting.as_deref(), trace, pool)?;
    Ok(((checked, log_K_ram, trace, family), selection))
}

/// Live records needed to select the header, before any family is padded or encoded.
struct FamilyInputs<'w> {
    witness: &'w BinaryJoltWitness,
    calls: Option<TraceCalls>,
    straddles: StraddleEvents,
    integer: Option<&'w Arc<IntegerRecords>>,
    records: Option<RecordInput>,
}

impl<'w> FamilyInputs<'w> {
    fn scan<D: DigitWord>(
        configuration: Configuration,
        witness: &'w BinaryJoltWitness,
        packed: &Witness<D>,
        records: Option<RecordInput>,
    ) -> Result<Self, BinaryJoltProverError> {
        let integer = if configuration.m() {
            Some(
                witness
                    .integer_records()
                    .ok_or(IntegerWitnessError::MissingRecords)
                    .map_err(family::failure)?,
            )
        } else {
            None
        };
        let need_calls = configuration.zbc()
            || configuration.xgf128()
            || configuration.port_calls()
            || configuration.zicclsm();
        let need_straddles = configuration.zicclsm();
        let reader = CycleReader::new(witness.view(), &packed.trace);
        let (calls, straddles_res) = if need_calls && need_straddles {
            rayon::join(
                || witness_family_calls(&reader, witness).map(Some),
                || StraddleEvents::scan(&reader),
            )
        } else {
            let calls = if need_calls {
                witness_family_calls(&reader, witness).map(Some)
            } else {
                Ok(None)
            };
            let straddles = if need_straddles {
                StraddleEvents::scan(&reader)
            } else {
                Ok(StraddleEvents::default())
            };
            (calls, straddles)
        };
        let calls = calls?;
        let straddles = straddles_res?;
        Ok(Self {
            witness,
            calls,
            straddles,
            integer,
            records,
        })
    }

    fn arithmetic_counts(&self) -> BigintHeader {
        let counts = self
            .calls
            .as_ref()
            .map_or_else(Default::default, |calls| calls.bigint_counts);
        let counts = self.records.as_ref().map_or(counts, RecordInput::counts);
        BigintHeader {
            counts,
            integer_counts: self.integer.map_or_else(Default::default, |records| {
                records.counts().map(|count| count as u64)
            }),
        }
    }

    fn build<S: BitsCommitmentProver, D: DigitWord>(
        self,
        checked: &CheckedInputs<'_, S>,
        hosting: Option<&Hosting>,
        _trace: TraceRef<'_, D>,
        pool: Option<&ThreadPool>,
    ) -> Result<Option<FamilyWitness>, BinaryJoltProverError> {
        if let Some(hosting) = hosting {
            let _ = check_frontend(checked, hosting)?;
        }
        let families = checked.families();
        let bigint = checked.layout().configuration().xbigint();
        if bigint {
            validate_trace_width::<D>(checked.layout())?;
        } else if !families.has_live_records() {
            return Ok(None);
        }
        run_in_pool(pool, "witness admission build", || {
            self.build_checked(families, bigint)
        })?
    }

    fn build_checked(
        self,
        families: &FamilyDescriptor,
        bigint: bool,
    ) -> Result<Option<FamilyWitness>, BinaryJoltProverError> {
        let calls = self.calls.unwrap_or_else(TraceCalls::empty);
        let has_straddles = families.straddle_records().iter().any(Option::is_some);
        let witness_ref = self.witness;
        let records_input = self.records;
        let straddles = self.straddles;
        let ((family_res, bigint_res), straddle_res) = rayon::join(
            || {
                rayon::join(
                    || FamilyWitness::new(&calls, families),
                    || -> Result<Option<BigintRecordSource>, BinaryJoltProverError> {
                        if !bigint {
                            return Ok(None);
                        }
                        let live = families.has_bigint_records() || families.has_integer_records();
                        Ok(match records_input {
                            Some(RecordInput::Resident(resident)) => {
                                live.then_some(BigintRecordSource::Resident(resident))
                            }
                            other => {
                                let placed = BigintRecords::place(witness_ref, other)?;
                                live.then_some(BigintRecordSource::Host(Box::new(placed)))
                            }
                        })
                    },
                )
            },
            || {
                if has_straddles {
                    straddle_records(families, straddles).map(Some)
                } else {
                    Ok(None)
                }
            },
        );
        let family = family_res?;
        let bigint_source = bigint_res?;
        let placed_straddles = straddle_res?;
        let mut family = if bigint {
            FamilyWitness::with_bigint_source(family, bigint_source, self.integer.cloned())
        } else if let Some(integer) = self.integer {
            family.map(|f| f.with_integer_records(Arc::clone(integer)))
        } else {
            family
        };
        if let Some((straddle_rows, straddle_reads)) = placed_straddles {
            let family = family.as_mut().ok_or_else(shape)?;
            family.straddle_witness = Some(Arc::new(witness_ref.clone()));
            family.straddles = straddle_rows;
            family.straddle_reads = straddle_reads;
        }
        Ok(family)
    }
}

fn validate_trace_width<D: DigitWord>(layout: &Layout) -> Result<(), BinaryJoltProverError> {
    let _ = TraceLayout::new(layout)
        .fields()
        .packed::<D>()
        .map_err(BinaryJoltKernelError::from)?;
    Ok(())
}

fn validate_witness_geometry<S: BitsCommitmentProver, D: DigitWord>(
    checked: &CheckedInputs<'_, S>,
    witness: &BinaryJoltWitness,
    packed: &Witness<D>,
) -> Result<(), BinaryJoltProverError> {
    validate_trace_width::<D>(checked.layout())?;
    let expected = 1_usize << checked.log_T();
    // Validate the supplied table before recoding its address indicators at
    // the selected family layout, which may use fewer trace sheets.
    let log_rows = checked.log_T() + witness.layout.log_sheets();
    let bits = witness.view().bits.len();
    if bits != 1usize << log_rows || packed.trace.cycles() != expected {
        return Err(BinaryJoltProverError::RowCount {
            expected,
            bits,
            words: witness.cycle_count(),
        });
    }
    if witness.layout.log_K_bytecode() != checked.log_K_bytecode()
        || witness.layout.log_K_ram() != checked.log_K_ram()
        || witness.layout.lowest_address() != checked.layout().lowest_address()
    {
        return Err(BinaryJoltProverError::OutputLayoutMismatch);
    }
    Ok(())
}

fn validate_witness_state<S: BitsCommitmentProver>(
    checked: &CheckedInputs<'_, S>,
    witness: &BinaryJoltWitness,
) -> Result<(), BinaryJoltProverError> {
    if let Some(registers) = checked.continuation().and_then(Continuation::r_in) {
        if witness.initial_registers() != registers {
            return Err(BinaryJoltProverError::InitialRegisters);
        }
    } else if witness.initial_registers().iter().any(|&word| word != 0) {
        return Err(BinaryJoltProverError::InitialRegisters);
    }
    let expected = 1_usize << checked.log_K_ram();
    if witness.final_ram.len() != expected {
        return Err(BinaryJoltProverError::FinalRamLength {
            expected,
            found: witness.final_ram.len(),
        });
    }
    Ok(())
}

fn validate_witness_initial_ram_resident(
    initial_ram: &[(u64, u64)],
    input_words: &[(u64, u64)],
    image_slice: &[(u64, u64)],
    region: AdviceRegion,
) -> Result<(), BinaryJoltProverError> {
    const PAR_RAM_WORDS: usize = 16_384;
    let start = region.start_word();
    let word_count = region.byte_length().div_ceil(8);
    let end = start.checked_add(word_count).ok_or(AdviceError::Replay)?;
    let split = if initial_ram.len() >= PAR_RAM_WORDS {
        initial_ram
            .par_iter()
            .position_first(|&(addr, _)| addr < start || addr >= end)
            .unwrap_or(initial_ram.len())
    } else {
        initial_ram
            .iter()
            .position(|&(addr, _)| addr < start || addr >= end)
            .unwrap_or(initial_ram.len())
    };
    let (advice_words, program_words) = initial_ram.split_at(split);
    let rem_bits = (region.byte_length() % 8) * 8;
    let last_word_mask = if rem_bits == 0 {
        u64::MAX
    } else {
        (1_u64 << rem_bits) - 1
    };
    let valid_prefix = if advice_words.len() >= PAR_RAM_WORDS {
        advice_words
            .par_windows(2)
            .all(|pair| pair[0].0 < pair[1].0)
            && advice_words
                .par_iter()
                .all(|&(addr, word)| word != 0 && (addr + 1 < end || (word & !last_word_mask) == 0))
    } else {
        advice_words.windows(2).all(|pair| pair[0].0 < pair[1].0)
            && advice_words
                .iter()
                .all(|&(addr, word)| word != 0 && (addr + 1 < end || (word & !last_word_mask) == 0))
    };
    let program_matches = if program_words.len() >= PAR_RAM_WORDS {
        program_words.len() == input_words.len() + image_slice.len()
            && program_words[..input_words.len()] == *input_words
            && program_words[input_words.len()..]
                .par_chunks(PAR_RAM_WORDS)
                .zip(image_slice.par_chunks(PAR_RAM_WORDS))
                .all(|(left, right)| left == right)
    } else {
        program_words.iter().copied().eq(input_words
            .iter()
            .copied()
            .chain(image_slice.iter().copied()))
    };
    if !valid_prefix || !program_matches {
        return Err(AdviceError::Replay.into());
    }
    Ok(())
}

fn validate_witness_initial_ram<S: BitsCommitmentProver>(
    preprocessing: &ProverPreprocessing<S>,
    checked: &CheckedInputs<'_, S>,
    witness: &BinaryJoltWitness,
    purpose: IntegerAdmission<'_>,
) -> Result<(), BinaryJoltProverError> {
    if !checked.role().has_input() {
        match purpose {
            IntegerAdmission::Full | IntegerAdmission::Imported => {
                if !witness
                    .initial_ram
                    .iter()
                    .copied()
                    .eq(preprocessing.initial_ram_words(checked))
                {
                    return Err(BinaryJoltProverError::InitialRamMismatch);
                }
            }
            IntegerAdmission::Untrusted(advice) => {
                if !witness.initial_ram.iter().copied().eq(advice
                    .words()
                    .chain(preprocessing.initial_ram_words(checked)))
                {
                    return Err(AdviceError::Replay.into());
                }
            }
            IntegerAdmission::ResidentGenesis(identity) => {
                validate_witness_initial_ram_resident(
                    witness.initial_ram.as_slice(),
                    checked.input_words(),
                    preprocessing.image_slice(),
                    identity.region(),
                )?;
            }
        }
    }
    Ok(())
}

fn validate_witness<S: BitsCommitmentProver, D: DigitWord>(
    preprocessing: &ProverPreprocessing<S>,
    checked: &CheckedInputs<'_, S>,
    witness: &BinaryJoltWitness,
    packed: &Witness<D>,
    purpose: IntegerAdmission<'_>,
) -> Result<(), BinaryJoltProverError> {
    validate_witness_geometry(checked, witness, packed)?;
    validate_witness_initial_ram(preprocessing, checked, witness, purpose)?;
    validate_witness_state(checked, witness)
}

fn witness_family_calls<D: DigitWord>(
    reader: &CycleReader<'_, D>,
    witness: &BinaryJoltWitness,
) -> Result<TraceCalls, BinaryJoltProverError> {
    let calls = scan_family_calls(reader, witness.port_calls())?;
    let records = witness
        .precompile_records
        .as_ref()
        .ok_or(PrecompileReplayError::Missing)?;
    calls.check_keccak_records(&records.keccak)?;
    calls.with_records(reader, records)
}

fn scan_family_calls<D: DigitWord>(
    reader: &CycleReader<'_, D>,
    ports: &[PortCycle],
) -> Result<TraceCalls, BinaryJoltProverError> {
    let _scan = tracing::info_span!("rv64i.admit.family_scan").entered();
    let calls = family::scan_cycles(reader)?;
    if reader.common().layout().configuration().port_calls() {
        calls.with_ports(reader, ports)
    } else {
        Ok(calls)
    }
}

#[cfg(all(test, feature = "test-utils"))]
#[expect(
    clippy::unwrap_used,
    clippy::panic,
    clippy::indexing_slicing,
    reason = "invalid admission fixtures fail their tests"
)]
mod precompile_tests;

#[cfg(test)]
mod tests {
    use super::{run_in_pool, BinaryJoltProverError};
    use rayon::ThreadPoolBuilder;
    use std::sync::atomic::{AtomicBool, Ordering};

    struct DropFlag<'a>(&'a AtomicBool);

    impl Drop for DropFlag<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    // keep: (b) admission pool converts Rayon worker panics into errors after sibling cleanup
    #[test]
    #[expect(
        clippy::unwrap_used,
        reason = "regression test builds a local Rayon pool"
    )]
    fn run_in_pool_converts_rayon_join_panic_to_error() {
        let pool = ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let trigger = true;
        for selected in [None, Some(&pool)] {
            let sibling_cleaned = AtomicBool::new(false);
            let guard = DropFlag(&sibling_cleaned);
            let result = run_in_pool(selected, "witness admission scan", move || {
                rayon::join(
                    move || {
                        assert!(!trigger, "injected admission worker panic");
                    },
                    move || drop(guard),
                )
            });
            assert!(sibling_cleaned.load(Ordering::Acquire));
            assert!(matches!(
                result,
                Err(BinaryJoltProverError::WorkerPanic {
                    stage: "witness admission scan"
                })
            ));
        }
    }
}
