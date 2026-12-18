use std::cell::{Cell, RefCell};
use std::sync::Arc;

use crate::reducer::{declare_reducer, AuditFamily, REFERENCE_FAMILY_CAPACITY};
use binary_jolt_arith::integer::placement::RecordPlacement;
use binary_jolt_arith::{BitsRow, Bytecode, Configuration, Layout};
use binary_jolt_cuda::device::schedule::reduce_family::{FamilyCapacity, FamilyProgram};
use binary_jolt_cuda::device::schedule::router_cycles::HostedCyclesCapacity;
use binary_jolt_cuda::device::ExpandCapacity;
use binary_jolt_cuda::{proof_capability, CapabilityMiss, Shape};
use binary_jolt_pcs::backend::CheckedCommitShape;
use binary_jolt_prover::commitment::{BitsCommitmentProver, CommitExecution, PcsDispatchError};
use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_prover::plane::{BinaryWitnessView, DigitWord};
use binary_jolt_prover::prover::backend::{AuxiliaryCommitted, ReduceCyclesInputs};
use binary_jolt_prover::prover::{CpuBackend, CpuKernels, ProvingBackend, TraceCommit, TraceRows};
use binary_jolt_prover::stages::hosted::device::HostedDeviceSpec;
use binary_jolt_prover::stages::hosted::HostedProver;
use binary_jolt_prover::stages::router::cycles::LinkWitness;
use binary_jolt_prover::state::{Host, RestoreHosted, TakeHosted};
use binary_jolt_transcript::schedule::Output as WireOutput;
use binary_jolt_verifier::bitz::auxiliary::AuxSource;
use binary_jolt_verifier::commitment::{BitsCommitmentScheme, BitsGeometry};
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::grinding::VectorProver;
use binary_jolt_verifier::proof::{BatchProof, BitsColumns, RouterCycleValues, RouterFoldValues};
use binary_jolt_verifier::stages::reduce::cycles::family::TensorClaim;
use binary_jolt_verifier::stages::reduce::cycles::verify::Output as ReducedCycles;
use binary_jolt_verifier::stages::router::cycles::Output as Cycles;
use binary_jolt_verifier::stages::router::slots::Output as Slots;
use binary_jolt_verifier::stages::spartan::lane::verify::LaneValues;
use binary_jolt_verifier::stages::spartan::lane::Output;
use binary_jolt_verifier::statement::{CheckedInputs, FamilyDescriptor};
use binary_jolt_verifier::transcript::PreparedTranscript;
use binary_jolt_verifier::whir::params::{ParameterSet, TraceOpening};

use super::fixture::Fixture;
use super::stage_report::{level_zero_rounds, AuxiliaryRounds, OpeningRounds};
use super::workload::Case;
use super::workloads::Workload;
use super::{debug, Failure};

#[cfg(test)]
mod tests;

pub(super) struct ProofGeometry {
    log_t: usize,
    pub(super) layout: Layout,
    pub(super) family_domains: Vec<u32>,
    integer_record_domain: Option<u32>,
}

impl ProofGeometry {
    pub(super) fn of<S: BitsCommitmentScheme>(
        checked: &CheckedInputs<'_, S>,
        layout: &Layout,
    ) -> Self {
        let families = checked.families();
        Self {
            log_t: checked.log_T(),
            layout: layout.clone(),
            family_domains: families
                .exponents()
                .into_iter()
                .map(u32::from)
                .filter(|&exponent| exponent != 0)
                .collect(),
            integer_record_domain: families
                .integer_placement()
                .and_then(RecordPlacement::log_records),
        }
    }
}

/// The CPU backend, recording proof geometry, M record placement and the auxiliary root.
#[derive(Default)]
pub(super) struct Probe<'a> {
    pub(super) capability: Cell<Option<Result<(), CapabilityMiss>>>,
    commit: Cell<Option<(usize, BitsGeometry, TraceOpening)>>,
    geometry: Cell<Option<ProofGeometry>>,
    auxiliary: RefCell<Option<AuxSource>>,
    family_capacity: Cell<Option<FamilyCapacity>>,
    prefix: Cell<(usize, usize)>,
    cycles: RefCell<Option<(FamilyDescriptor, Vec<HostedCyclesCapacity>)>>,
    dense_m: Option<DenseMAdmission<'a>>,
}

struct DenseMAdmission<'a> {
    case: &'a Case,
    patches: usize,
    committed: RefCell<Option<Arc<[BitsRow]>>>,
}

impl DenseMAdmission<'_> {
    fn check<S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
        capacity: FamilyCapacity,
        member: &dyn HostedProver,
    ) -> Result<(), Failure> {
        let rows = self.committed.take().ok_or("no committed dense-M rows")?;
        let log_t = checked.log_T();
        let sheets = u32::try_from(rows.len() >> log_t)?;
        let (shape, selected) = session_cycle_shape(
            ProofGeometry::of(checked, checked.layout()),
            self.case,
            sheets,
            self.patches,
            Some(capacity),
        )?;
        if selected != Some(capacity) || !shape.admits_reduce_family(&rows, member) {
            return Err("the audit's measured plan refused the dense-M family".into());
        }
        if log_t == 26 {
            let (reference, reserved) = cycle_shape(
                ProofGeometry::of(checked, checked.layout()),
                sheets,
                self.patches,
                AuditFamily::Reference,
            )?;
            if reserved != Some(REFERENCE_FAMILY_CAPACITY)
                || capacity.job_fields <= REFERENCE_FAMILY_CAPACITY.job_fields
                || reference.admits_reduce_family(&rows, member)
            {
                return Err(format!(
                    "unexpected dense-M T26 admission with measured {capacity:?} and reference {reserved:?}"
                )
                .into());
            }
        }
        Ok(())
    }
}

impl<'a> Probe<'a> {
    pub(super) fn for_case(case: &'a Case, patches: usize) -> Self {
        Self {
            dense_m: (case.real == Some(Workload::DenseM)).then(|| DenseMAdmission {
                case,
                patches,
                committed: RefCell::default(),
            }),
            ..Self::default()
        }
    }

    pub(super) fn declare_routers(
        &self,
        shape: &mut Shape,
        layout: &Layout,
        bytecode: &Bytecode,
    ) -> Result<(), Failure> {
        let (prefix_members, prefix_pairs) = self.prefix.get();
        let cycles = self.cycles.borrow();
        let (families, hosted) = cycles
            .as_ref()
            .ok_or("the proof ran no router cycle batch")?;
        if self.capability.get() == Some(Ok(()))
            && layout.configuration().m()
            && families.has_live_records()
            && (prefix_members == 0 || hosted.is_empty())
        {
            return Err("RV64IM audit fixture registered no M router work".into());
        }
        shape
            .router_slots(layout, bytecode, prefix_members, prefix_pairs)
            .map_err(debug)?;
        shape
            .router_cycles(layout, bytecode, families, hosted)
            .map_err(debug)
    }

    fn record_outer<S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
        layout: &Layout,
    ) -> Result<(), BinaryJoltProverError> {
        let chains = checked
            .chains()
            .map_err(BinaryJoltVerifierError::ProofShape)?;
        let capability = proof_capability(checked, chains);
        self.capability.set(Some(capability));
        if capability.is_ok() && checked.families().has_integer_records() {
            let prepared = checked.prepared_integer()?;
            if prepared.plan().is_none() || prepared.auxiliary() != self.auxiliary.borrow().as_ref()
            {
                return Err(BinaryJoltProverError::Device(
                    "integer execution disagrees with the admitted plan".into(),
                ));
            }
        }
        self.geometry.set(Some(ProofGeometry::of(checked, layout)));
        Ok(())
    }

    fn record_slots<D: DigitWord>(
        &self,
        kernels: &mut CpuKernels<'_, D>,
    ) -> Result<(), BinaryJoltProverError> {
        let prefix = inspect_hosted(kernels, Host::Slots, |members, _| {
            let prefix = members.iter().try_fold((0, 0), |(count, pairs), member| {
                let Some(HostedDeviceSpec::BridgeGather(gather)) = member.device_spec() else {
                    return None;
                };
                Some((count + 1, pairs + gather.pairs.len()))
            });
            if self.capability.get() == Some(Ok(())) && prefix.is_none() {
                return Err(BinaryJoltProverError::Device(
                    "unsupported router prefix member".into(),
                ));
            }
            Ok(prefix.unwrap_or_default())
        })?;
        self.prefix.set(prefix);
        Ok(())
    }

    fn record_cycles<S: BitsCommitmentScheme, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        bytecode: &Bytecode,
    ) -> Result<(), BinaryJoltProverError> {
        let capacities = inspect_hosted(kernels, Host::Cycles, |members, kernels| {
            if self.capability.get() != Some(Ok(())) {
                return Ok(Vec::new());
            }
            members
                .iter()
                .map(|member| {
                    let Some(HostedDeviceSpec::NativeCycles(spec)) = member.device_spec() else {
                        return Err(BinaryJoltProverError::Device(
                            "unsupported router cycle member".into(),
                        ));
                    };
                    let terms = kernels.session().device_cycle_terms().ok_or_else(|| {
                        BinaryJoltProverError::Device("missing registered audit cycle terms".into())
                    })?;
                    HostedCyclesCapacity::from_member(spec, terms, checked.log_T(), bytecode.rows())
                        .map_err(|error| BinaryJoltProverError::Device(Box::new(error)))
                })
                .collect()
        })?;
        *self.cycles.borrow_mut() = Some((checked.families().clone(), capacities));
        Ok(())
    }

    fn record_reduction<S: BitsCommitmentScheme, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
    ) -> Result<(), BinaryJoltProverError> {
        if self.capability.get() != Some(Ok(())) || !checked.families().has_integer_records() {
            return Ok(());
        }
        let capacity = inspect_hosted(kernels, Host::Reduction, |members, _| {
            let [member] = members else {
                return Err(BinaryJoltProverError::Device(
                    "expected one family member in reduce.cycles".into(),
                ));
            };
            let Some(HostedDeviceSpec::FamilyReduction(spec)) = member.device_spec() else {
                return Err(BinaryJoltProverError::Device(
                    "missing device family reduction spec".into(),
                ));
            };
            let program = FamilyProgram::new(&spec, checked.log_T())
                .map_err(|error| BinaryJoltProverError::Device(Box::new(error)))?;
            let capacity = FamilyCapacity::for_program(&program);
            if let Some(dense_m) = &self.dense_m {
                dense_m
                    .check(checked, capacity, member.as_ref())
                    .map_err(|error| BinaryJoltProverError::Device(error.to_string().into()))?;
            }
            Ok(capacity)
        })?;
        self.family_capacity.set(Some(capacity));
        Ok(())
    }
}

fn inspect_hosted<D: DigitWord, R>(
    kernels: &mut CpuKernels<'_, D>,
    batch: Host,
    inspect: impl FnOnce(
        &[Box<dyn HostedProver>],
        &CpuKernels<'_, D>,
    ) -> Result<R, BinaryJoltProverError>,
) -> Result<R, BinaryJoltProverError> {
    let members = kernels
        .apply_state(TakeHosted(batch))
        .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
    let result = inspect(&members, kernels);
    kernels
        .apply_state(&mut RestoreHosted { batch, members })
        .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
    result
}

impl ProvingBackend for Probe<'_> {
    type Oracle<S: BitsCommitmentProver> = S::DispatchState;
    type Resident = ();

    fn from_host_state<S: BitsCommitmentProver>(state: S::DispatchState) -> S::DispatchState {
        state
    }

    fn host_state<S: BitsCommitmentProver>(
        state: S::DispatchState,
    ) -> Result<S::DispatchState, S::DispatchState> {
        Ok(state)
    }

    fn commit_trace<S: BitsCommitmentProver, T: PreparedTranscript>(
        &self,
        commit: TraceCommit<'_, S>,
        rows: TraceRows<'_>,
        transcript: &mut T,
        execution: CommitExecution,
    ) -> Result<(S::Commitment, S::DispatchState), PcsDispatchError> {
        if let Some(dense_m) = &self.dense_m {
            *dense_m.committed.borrow_mut() = Some(Arc::clone(rows.host()));
        }
        self.commit.set(Some((
            rows.host().len(),
            commit.geometry,
            commit.trace_opening,
        )));
        CpuBackend.commit_trace(commit, rows, transcript, execution)
    }

    fn commit_bitz_auxiliary<T: PreparedTranscript>(
        &self,
        source: &AuxSource,
        rows: Arc<[[u64; 4]]>,
        transcript: &mut T,
    ) -> Result<AuxiliaryCommitted, BinaryJoltProverError> {
        drop(self.auxiliary.replace(Some(source.clone())));
        CpuBackend.commit_bitz_auxiliary(source, rows, transcript)
    }

    fn outer<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        witness: BinaryWitnessView<'_>,
        transcript: &mut T,
        vectors: &mut VectorProver,
    ) -> Result<(BatchProof<LaneValues>, Output), BinaryJoltProverError> {
        self.record_outer(checked, witness.layout())?;
        CpuBackend.outer(checked, kernels, witness, transcript, vectors)
    }

    fn outer_stream<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        witness: BinaryWitnessView<'_>,
        transcript: &mut T,
        vectors: &mut VectorProver,
        wire: &mut WireOutput,
    ) -> Result<Output, BinaryJoltProverError> {
        self.record_outer(checked, witness.layout())?;
        CpuBackend.outer_stream(checked, kernels, witness, transcript, vectors, wire)
    }

    fn router_slots<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        witness: BinaryWitnessView<'_>,
        transcript: &mut T,
        outer: &Output,
    ) -> Result<(BatchProof<RouterFoldValues>, Slots), BinaryJoltProverError> {
        self.record_slots(kernels)?;
        CpuBackend.router_slots(checked, kernels, witness, transcript, outer)
    }

    fn router_slots_stream<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        witness: BinaryWitnessView<'_>,
        transcript: &mut T,
        outer: &Output,
        wire: &mut WireOutput,
    ) -> Result<Slots, BinaryJoltProverError> {
        self.record_slots(kernels)?;
        CpuBackend.router_slots_stream(checked, kernels, witness, transcript, outer, wire)
    }

    fn router_cycles<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        witness: LinkWitness<'_>,
        transcript: (&mut T, &mut VectorProver),
        outer: &Output,
        slots: &Slots,
    ) -> Result<(BatchProof<RouterCycleValues>, Cycles), BinaryJoltProverError> {
        self.record_cycles(checked, kernels, witness.witness.bytecode())?;
        CpuBackend.router_cycles(checked, kernels, witness, transcript, outer, slots)
    }

    fn router_cycles_stream<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        witness: LinkWitness<'_>,
        channels: (&mut T, &mut VectorProver, &mut WireOutput),
        outer: &Output,
        slots: &Slots,
    ) -> Result<(RouterCycleValues, Cycles), BinaryJoltProverError> {
        self.record_cycles(checked, kernels, witness.witness.bytecode())?;
        CpuBackend.router_cycles_stream(checked, kernels, witness, channels, outer, slots)
    }

    fn reduce_cycles<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        transcript: &mut T,
        inputs: ReduceCyclesInputs<'_>,
        families: impl FnOnce(&mut T) -> Result<Vec<TensorClaim>, BinaryJoltProverError>,
        host: impl FnOnce(
            Vec<TensorClaim>,
            &mut T,
            &mut CpuKernels<'_, D>,
        ) -> Result<(), BinaryJoltProverError>,
    ) -> Result<(BatchProof<BitsColumns>, ReducedCycles), BinaryJoltProverError> {
        CpuBackend.reduce_cycles(
            checked,
            kernels,
            transcript,
            inputs,
            families,
            |claims, transcript, kernels| {
                host(claims, transcript, kernels)?;
                self.record_reduction(checked, kernels)
            },
        )
    }

    fn reduce_cycles_stream<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        channels: (&mut T, &mut WireOutput),
        inputs: ReduceCyclesInputs<'_>,
        families: impl FnOnce(&mut T) -> Result<Vec<TensorClaim>, BinaryJoltProverError>,
        host: impl FnOnce(
            Vec<TensorClaim>,
            &mut T,
            &mut CpuKernels<'_, D>,
        ) -> Result<(), BinaryJoltProverError>,
    ) -> Result<(BitsColumns, ReducedCycles), BinaryJoltProverError> {
        CpuBackend.reduce_cycles_stream(
            checked,
            kernels,
            channels,
            inputs,
            families,
            |claims, transcript, kernels| {
                host(claims, transcript, kernels)?;
                self.record_reduction(checked, kernels)
            },
        )
    }
}

/// The session shape of the CPU proof, with `patches` outer row patches.
pub(super) struct SessionShape {
    pub(super) shape: Shape,
    pub(super) family_capacity: Option<FamilyCapacity>,
    pub(super) layout: Layout,
    pub(super) opening_rounds: OpeningRounds,
    pub(super) live_records: u64,
}

pub(super) fn session_shape(
    probe: &Probe<'_>,
    case: &Case,
    fixture: &Fixture,
    patches: usize,
    capacity: ExpandCapacity,
) -> Result<SessionShape, Failure> {
    let (rows, geometry, opening) = probe.commit.get().ok_or("the proof committed no trace")?;
    let proof = probe
        .geometry
        .take()
        .ok_or("the proof has no checked trace geometry")?;
    let layout = proof.layout.clone();
    let commit = CheckedCommitShape::trace(geometry, ParameterSet::default(), opening)
        .map_err(debug)?
        .with_hash_suite(fixture.preprocessing.hash_suite());
    let trace = level_zero_rounds(commit.plan().schedule())?;
    let cycles = probe.cycles.borrow();
    let (families, hosted) = cycles
        .as_ref()
        .ok_or("the proof ran no router cycle batch")?;
    let configuration = layout.configuration();
    if configuration != case.configuration || case.log_t as usize != proof.log_t {
        return Err("audit case disagrees with the checked proof".into());
    }
    let plan = if configuration == Configuration::RV64I {
        Shape::rv64i
    } else {
        Shape::rv64im
    };
    let shape =
        plan(&fixture.preprocessing, families, &commit, capacity, patches).map_err(debug)?;
    let family_capacity = probe.family_capacity.get();
    let live_records = families
        .integer_placement()
        .map_or(0, RecordPlacement::live);
    if (live_records > 0) != family_capacity.is_some()
        || (live_records > 0 && (probe.prefix.get().0 == 0 || hosted.is_empty()))
        || !shape.admits_bridge(probe.prefix.get(), hosted, family_capacity)
    {
        return Err(format!("CPU bridge disagrees with the device plan: prefix {:?}, cycles {hosted:?}, family {family_capacity:?}", probe.prefix.get()).into());
    }
    if families.layout() != &layout
        || shape.log_t() as usize != proof.log_t
        || rows != 1 << geometry.log_rows
    {
        return Err("device arena disagrees with the CPU trace geometry".into());
    }
    let auxiliary = match probe.auxiliary.take() {
        Some(source) => {
            let schedule = source.schedule().map_err(debug)?;
            let level_zero = level_zero_rounds(&schedule)?;
            let later = schedule.levels().len() - 1;
            if live_records != 0 && proof.log_t == 26 && later == 0 {
                return Err("RV64IM T26 must exercise later auxiliary WHIR levels".into());
            }
            Some(AuxiliaryRounds { level_zero, later })
        }
        None if live_records > 1 => {
            return Err("the BitZ workload produced no auxiliary root".into());
        }
        None => None,
    };
    Ok(SessionShape {
        shape,
        family_capacity,
        layout,
        opening_rounds: OpeningRounds { trace, auxiliary },
        live_records,
    })
}

fn session_cycle_shape(
    proof: ProofGeometry,
    case: &Case,
    sheets: u32,
    patches: usize,
    measured: Option<FamilyCapacity>,
) -> Result<(Shape, Option<FamilyCapacity>), Failure> {
    let family = if case.real.is_some() {
        AuditFamily::RealWorkload {
            has_records: case.device_records,
            measured,
        }
    } else {
        AuditFamily::Reference
    };
    cycle_shape(proof, sheets, patches, family)
}

pub(super) fn cycle_shape(
    proof_geometry: ProofGeometry,
    sheets: u32,
    patches: usize,
    family: AuditFamily,
) -> Result<(Shape, Option<FamilyCapacity>), Failure> {
    let ProofGeometry {
        log_t,
        layout,
        family_domains,
        integer_record_domain,
    } = proof_geometry;
    let mut shape = Shape::new(u32::try_from(log_t)?, sheets, family_domains);
    shape.estimate_integer_records(integer_record_domain);
    shape.outer(patches).map_err(debug)?;
    let family = declare_reducer(&mut shape, &layout, family).map_err(debug)?;
    Ok((shape, family))
}

pub(super) fn declare_memory(
    shape: &mut Shape,
    layout: &Layout,
    log_image_words: usize,
) -> Result<(), Failure> {
    let log_k_bytecode = layout.log_K_bytecode();
    shape.memory_read(layout).map_err(debug)?;
    shape.memory_value(layout).map_err(debug)?;
    shape.memory_bytecode(log_k_bytecode).map_err(debug)?;
    shape.memory_image(log_image_words).map_err(debug)?;
    Ok(())
}
