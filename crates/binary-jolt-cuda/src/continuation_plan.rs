//! Plan the device arena shared by the cuts of one continuation execution.

pub(crate) mod bridge;
mod host_control;
mod release_stream;
pub use crate::backend::advised_whir::AdvisedWhirSession;
pub use host_control::AdvisedWhirPlan;
pub use release_stream::{ReleaseOracles, ReleaseStream, StrictReleaseStreamPlan, WorkingCut};
#[cfg(test)]
mod queries;

use std::{
    error::Error,
    slice,
    sync::{Arc, Mutex, PoisonError},
};

use binary_jolt_arith::{Addon, Bytecode, Configuration};
use binary_jolt_pcs::backend::CheckedCommitShape;
use binary_jolt_prover::{plane::BinaryJoltWitness, prover::ProverPreprocessing};
use binary_jolt_verifier::{
    admission::descriptor::rows::RV64IM_ZICCLSM_XKECCAK,
    advice::AdviceRegion,
    bitz::prepared::PreparedInteger,
    commitment::{BitsGeometry, StaticGeometry},
    continuation::Role,
    hash_suite::HashSuite,
    statement::FamilyDescriptor,
    whir::{
        params::{ParameterSet, TraceOpening},
        WhirBits,
    },
};

use crate::device::{whir, ExpandCapacity, StreamInputs};
use crate::{
    device_configuration_capability, device_program_capability, fits, CapabilityMiss,
    ContinuationCapacity, ContinuationCut, ContinuationPlanError, CudaBackend, CudaSession,
    GpuError, Refusal, Shape, WarmPool,
};

use self::bridge::IntegerBridgeCapacity;

pub const SNAPSHOT_SLOTS: usize = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpansionCounts {
    pub tape_words: usize,
    pub patches: usize,
}

fn native_records(families: &FamilyDescriptor) -> bool {
    families.first_present().is_none() && !families.has_bigint_records()
}

impl ExpansionCounts {
    /// Bounds the input built by `ExpandInput` for canonical source-traced RV64IM rows.
    pub fn native_rv64im_bound(
        families: &FamilyDescriptor,
        admitted_rows: usize,
        terminal: bool,
    ) -> Result<Self, Box<dyn Error>> {
        let configuration = families.layout().configuration();
        let cycles = 1_usize << families.log_T();
        if configuration == RV64IM_ZICCLSM_XKECCAK && !native_records(families) {
            return Err(CapabilityMiss::ZicclsmControl { configuration }.into());
        }
        if !native_records(families)
            || (configuration != Configuration::RV64I.with(Addon::M)
                && configuration != RV64IM_ZICCLSM_XKECCAK)
            || admitted_rows > cycles
        {
            return Err("invalid native RV64IM expansion geometry".into());
        }
        Ok(Self::base_allowance(families, admitted_rows, terminal))
    }

    fn base_allowance(families: &FamilyDescriptor, admitted_rows: usize, terminal: bool) -> Self {
        let (tape_words, patches) =
            ExpandCapacity::canonical_counts(1_usize << families.log_T(), admitted_rows, terminal);
        Self {
            tape_words,
            patches,
        }
    }

    pub fn fits(self, capacity: Self) -> bool {
        self.tape_words <= capacity.tape_words && self.patches <= capacity.patches
    }
}

/// One cut's admitted retained rows and prepared integer geometry.
pub struct AdvisedCut {
    families: FamilyDescriptor,
    integer: Option<PreparedInteger>,
    snapshot: Option<u8>,
}

impl AdvisedCut {
    pub fn new(families: &FamilyDescriptor, snapshot: Option<u8>) -> Result<Self, Box<dyn Error>> {
        let use_integer =
            families.has_integer_records() && !families.layout().configuration().xbigint();
        Ok(Self {
            families: families.clone(),
            integer: use_integer
                .then(|| PreparedInteger::new(families))
                .transpose()?,
            snapshot,
        })
    }

    pub fn log_rows(&self) -> usize {
        self.families.placement().log_rows()
    }

    pub fn record_domain(&self) -> Option<u32> {
        self.families
            .integer_placement()
            .and_then(|placement| placement.log_records())
    }

    pub fn auxiliary_log_rows(&self) -> Option<usize> {
        self.integer
            .as_ref()?
            .auxiliary()
            .map(|source| source.geometry().log_rows)
    }
}

fn trace_commits(
    cuts: &[AdvisedCut],
    statics: StaticGeometry,
    parameters: ParameterSet,
    suite: HashSuite,
) -> Result<Vec<CheckedCommitShape>, Box<dyn Error>> {
    let opening = TraceOpening::Committed { statics };
    cuts.iter()
        .map(|cut| {
            Ok(CheckedCommitShape::trace(
                BitsGeometry {
                    log_rows: cut.log_rows(),
                },
                parameters,
                opening,
            )?
            .with_hash_suite(suite))
        })
        .collect::<Result<Vec<_>, Box<dyn Error>>>()
}

/// Full-device arena plan for a committed RV64I/RV64IM continuation stream.
pub struct NativeContinuationPlan {
    shape: Shape,
}

impl NativeContinuationPlan {
    /// Refuses unsupported configurations before any device setup.
    pub fn check_configuration(configuration: Configuration) -> Result<(), CapabilityMiss> {
        device_configuration_capability(configuration)?;
        if configuration != Configuration::RV64I
            && configuration != Configuration::RV64I.with(Addon::M)
        {
            return Err(CapabilityMiss::Configuration { configuration });
        }
        Ok(())
    }

    pub fn new(
        log_t: u8,
        preprocessing: &ProverPreprocessing<WhirBits>,
        advice: Option<AdviceRegion>,
        cuts: &[AdvisedCut],
    ) -> Result<Self, Box<dyn Error + Send + Sync>> {
        let bytecode = preprocessing.bytecode();
        let configuration = bytecode.configuration();
        Self::check_configuration(configuration)?;
        device_program_capability(bytecode)?;
        let verifier = preprocessing.verifier();
        let key = verifier.key().ok_or(CapabilityMiss::Continuation)?;
        let parameters = preprocessing.registered_parameters()?;
        let cut_families: Vec<&FamilyDescriptor> = cuts.iter().map(|cut| &cut.families).collect();
        let expand = ExpandCapacity::for_stream_descriptors(
            u32::from(log_t),
            configuration.zicclsm(),
            bytecode.rows().len(),
            &cut_families,
        )
        .covering(ExpandCapacity::for_trace(
            u32::from(log_t),
            configuration.zicclsm(),
            bytecode.rows().len(),
        ));
        let (shape, _) = plan_native_shape(
            log_t,
            key.metadata().geometry,
            parameters,
            verifier.hash_suite(),
            advice,
            bytecode,
            cuts,
            expand,
            None,
        )?;
        Ok(Self { shape })
    }

    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    pub fn session<'a>(&'a self, backend: &'a CudaBackend) -> Result<CudaSession<'a>, GpuError> {
        backend.session(&self.shape)
    }
}

/// Request-local seam snapshot storage for a native RV64I/RV64IM stream,
/// independent of the replannable working arena.
pub struct NativeOracles {
    shape: Shape,
    backend: CudaBackend,
    max_log_words: u8,
}

impl NativeOracles {
    /// Refuses unsupported configurations, programs, or registrations before
    /// any device call or tracing starts.
    pub fn check_program(
        preprocessing: &ProverPreprocessing<WhirBits>,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        let bytecode = preprocessing.bytecode();
        NativeContinuationPlan::check_configuration(bytecode.configuration())?;
        device_program_capability(bytecode)?;
        let verifier = preprocessing.verifier();
        let _ = verifier.key().ok_or(CapabilityMiss::Continuation)?;
        let _ = preprocessing.registered_parameters()?;
        Ok(())
    }

    pub fn new(
        preprocessing: &ProverPreprocessing<WhirBits>,
        max_log_words: u8,
    ) -> Result<Self, Box<dyn Error + Send + Sync>> {
        Self::check_program(preprocessing)?;
        let verifier = preprocessing.verifier();
        let key = verifier.key().ok_or(CapabilityMiss::Continuation)?;
        let shape = Shape::native_oracles(
            key.metadata().geometry,
            verifier.hash_suite(),
            *preprocessing.bytecode().grid(),
        )?;
        let backend = CudaBackend::new(0, &shape)?;
        Ok(Self {
            shape,
            backend,
            max_log_words,
        })
    }

    pub fn stream(&self, warm: WarmPool) -> Result<NativeStream<'_>, GpuError> {
        Ok(NativeStream {
            oracles: self.backend.session(&self.shape)?,
            oracle_bytes: self.backend.arena_bytes(),
            max_log_words: self.max_log_words,
            working: Mutex::new(NativeWorkingArena {
                warm,
                backend: None,
                max_arena_bytes: 0,
                replans: 0,
                arena_grows: 0,
            }),
        })
    }

    /// Releases the oracle backend and checks that no context survived teardown.
    pub fn finish(self) -> Result<(), GpuError> {
        self.backend.finish_idle()
    }
}

struct NativeWorkingArena {
    warm: WarmPool,
    backend: Option<CudaBackend>,
    max_arena_bytes: u64,
    replans: usize,
    arena_grows: usize,
}

/// One native continuation cut planned for execution on [`NativeStream`].
pub struct NativeWorkingCut {
    index: usize,
    role: Role,
    shape: Box<Shape>,
    arena_bytes: u64,
    oracle_bytes: u64,
    inputs: Option<Arc<StreamInputs>>,
}

impl NativeWorkingCut {
    pub fn arena_bytes(&self) -> u64 {
        self.arena_bytes
    }

    /// Starts building compact expansion inputs off the prover thread while the
    /// preceding cut still owns the device.
    pub fn prepare_expansion(&self, witness: &BinaryJoltWitness) {
        if self.index == 0 {
            return;
        }
        if let (Some(inputs), Some(layout)) = (&self.inputs, self.shape.expand_layout()) {
            inputs.start_prebuild(layout, witness, self.index, false);
        }
    }
}

/// Single-pass native continuation stream over [`NativeContinuationPlan`]
/// shapes, replanning one working arena as cuts arrive while keeping seam
/// snapshots alive on [`NativeOracles`].
pub struct NativeStream<'a> {
    oracles: CudaSession<'a>,
    oracle_bytes: u64,
    max_log_words: u8,
    working: Mutex<NativeWorkingArena>,
}

impl NativeStream<'_> {
    pub fn oracles(&self) -> &CudaSession<'_> {
        &self.oracles
    }

    pub fn max_arena_bytes(&self) -> u64 {
        self.working
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .max_arena_bytes
    }

    pub fn replans(&self) -> usize {
        self.working
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .replans
    }

    pub fn arena_grows(&self) -> usize {
        self.working
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .arena_grows
    }

    /// Drops any parked working arena and rotating snapshot devices, returning
    /// the [`WarmPool`] and the first teardown error, if any.
    pub fn finish(self) -> (WarmPool, Result<(), GpuError>) {
        let Self {
            oracles, working, ..
        } = self;
        let NativeWorkingArena { warm, backend, .. } =
            working.into_inner().unwrap_or_else(PoisonError::into_inner);
        let mut first_error = None;
        if let Some(backend) = backend {
            if let Err(error) = backend.finish_idle() {
                let _ = first_error.get_or_insert(error);
            }
        }
        let snapshots = oracles.snapshots();
        drop(oracles);
        if let Err(error) = snapshots.finish_checked() {
            let _ = first_error.get_or_insert(error);
        }
        drop(snapshots);
        let status = match first_error {
            None => Ok(()),
            Some(error) => Err(error),
        };
        (warm, status)
    }

    fn oracle_budget(&self, role: Role) -> Result<u64, Refusal> {
        let snapshots = self
            .oracles
            .stream_snapshot_budget(role, self.max_log_words)?;
        self.oracle_bytes
            .checked_add(snapshots)
            .ok_or(Refusal::Overflow)
    }

    fn checked_oracle_budget(
        &self,
        role: Role,
        cut: &AdvisedCut,
    ) -> Result<u64, Box<dyn Error + Send + Sync>> {
        if let Some(words) = cut.snapshot.filter(|&n| n > self.max_log_words) {
            return Err(format!(
                "snapshot exponent {words} exceeds the streaming limit {}",
                self.max_log_words
            )
            .into());
        }
        self.oracle_budget(role).map_err(Into::into)
    }

    /// Validates the cut's snapshot exponent and installs rotating snapshot
    /// slots before concurrent witness assembly reserves a slot.
    pub fn prepare_snapshot_slots(
        &self,
        role: Role,
        cut: &AdvisedCut,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        let _ = self.checked_oracle_budget(role, cut)?;
        Ok(())
    }

    pub fn plan_cut(
        &self,
        preprocessing: &ProverPreprocessing<WhirBits>,
        log_t: u8,
        index: usize,
        role: Role,
        cut: &AdvisedCut,
    ) -> Result<NativeWorkingCut, Box<dyn Error + Send + Sync>> {
        let oracle_bytes = self.checked_oracle_budget(role, cut)?;
        if role.has_input() != (index != 0) || cut.snapshot.is_some() != role.has_output() {
            return Err(ContinuationPlanError::CutGeometry { index }.into());
        }
        NativeOracles::check_program(preprocessing)?;
        let bytecode = preprocessing.bytecode();
        let configuration = bytecode.configuration();
        let verifier = preprocessing.verifier();
        let key = verifier.key().ok_or(CapabilityMiss::Continuation)?;
        let parameters = preprocessing.registered_parameters()?;
        let cut_families = [&cut.families];
        let expand = ExpandCapacity::for_stream_descriptors(
            u32::from(log_t),
            configuration.zicclsm(),
            bytecode.rows().len(),
            &cut_families,
        )
        .covering(ExpandCapacity::for_trace(
            u32::from(log_t),
            configuration.zicclsm(),
            bytecode.rows().len(),
        ));
        let (shape, arena_bytes) = plan_native_shape(
            log_t,
            key.metadata().geometry,
            parameters,
            verifier.hash_suite(),
            None,
            bytecode,
            slice::from_ref(cut),
            expand,
            Some((role, oracle_bytes)),
        )?;
        Ok(NativeWorkingCut {
            index,
            role,
            inputs: self.oracles.working_inputs(&shape),
            shape: Box::new(shape),
            arena_bytes,
            oracle_bytes,
        })
    }

    /// Runs `seal` on a device session sized for `cut`, reusing or growing the
    /// working arena via [`CudaBackend::replan`].
    pub fn with_cut<T, E>(
        &self,
        cut: NativeWorkingCut,
        preprocessing: &ProverPreprocessing<WhirBits>,
        seal: impl FnOnce(&CudaSession<'_>, u64) -> Result<T, E>,
    ) -> Result<Result<T, E>, Box<dyn Error + Send + Sync>> {
        let setup = tracing::info_span!("continuation.cut.setup", chunk = cut.index).entered();
        let mut working = self
            .working
            .try_lock()
            .map_err(|_| GpuError::Busy { ordinal: 0 })?;
        let oracle_budget = self.oracle_budget(cut.role)?;
        if cut.oracle_bytes != oracle_budget {
            return Err(CapabilityMiss::Continuation.into());
        }
        let parked = working.backend.take();
        let prior_capacity = working.max_arena_bytes;
        let backend = if let Some(backend) = parked {
            working.replans += 1;
            backend.replan(&cut.shape)?
        } else {
            working.warm.require_idle()?;
            CudaBackend::new_from_warm(&working.warm, &cut.shape)?
        };
        let session = backend.session_with_oracles(&cut.shape, Some(&self.oracles), cut.inputs)?;
        if !session.stage_image(preprocessing) {
            return Err(CapabilityMiss::Stage {
                stage: "memory.image",
            }
            .into());
        }
        let arena_bytes = backend.arena_bytes();
        let capacity = session.context().arena_capacity();
        if prior_capacity != 0 && capacity > prior_capacity {
            working.arena_grows += 1;
        }
        working.max_arena_bytes = working.max_arena_bytes.max(arena_bytes).max(capacity);
        drop(setup);
        let arenas = tracing::info_span!(
            "continuation.cut.arenas",
            chunk = cut.index,
            oracle_budget_bytes = cut.oracle_bytes,
            working_bytes = arena_bytes,
            working_capacity_bytes = capacity,
            admitted_peak_bytes = cut.oracle_bytes + capacity,
        )
        .entered();
        let result = seal(&session, arena_bytes);
        drop(arenas);
        let _teardown =
            tracing::info_span!("continuation.cut.teardown", chunk = cut.index).entered();
        let context = session.context().clone();
        drop(session);
        let finish = context.finish_cut();
        if cut.role.has_output() && result.is_ok() && finish.is_ok() {
            working.backend = Some(backend);
        } else {
            drop(backend);
        }
        finish?;
        Ok(result)
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared planner inputs for production and fixture shapes"
)]
fn plan_native_shape(
    log_t: u8,
    statics: StaticGeometry,
    parameters: ParameterSet,
    suite: HashSuite,
    advice: Option<AdviceRegion>,
    bytecode: &Bytecode,
    cuts: &[AdvisedCut],
    expand: ExpandCapacity,
    working: Option<(Role, u64)>,
) -> Result<(Shape, u64), Box<dyn Error + Send + Sync>> {
    let commits = trace_commits(cuts, statics, parameters, suite)
        .map_err(|error| -> Box<dyn Error + Send + Sync> { error.to_string().into() })?;
    let bridges = cuts
        .iter()
        .map(
            |cut| match (&cut.integer, cut.families.integer_placement()) {
                (Some(integer), Some(placement)) => IntegerBridgeCapacity::new(placement, integer),
                _ => Ok(IntegerBridgeCapacity::default()),
            },
        )
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| -> Box<dyn Error + Send + Sync> { error.to_string().into() })?;
    let declarations = cuts
        .iter()
        .zip(&commits)
        .zip(&bridges)
        .map(|((cut, commit), bridge)| ContinuationCut {
            commit,
            families: &cut.families,
            bytecode,
            integer: cut.integer.as_ref(),
            prefix_members: bridge.prefix_members,
            prefix_pairs: bridge.prefix_pairs,
            projection: bridge.projection,
            hosted_cycles: &bridge.hosted_cycles,
            reduce_family: bridge.reduce_family,
        })
        .collect::<Vec<_>>();
    let snapshot_log_words = if working.is_some() {
        None
    } else {
        cuts.iter().filter_map(|cut| cut.snapshot).max()
    };
    let capacity = ContinuationCapacity {
        log_t: u32::from(log_t),
        statics,
        advice,
        snapshot_log_words: snapshot_log_words.unwrap_or_default(),
        snapshot_slots: snapshot_log_words.map_or(0, |_| SNAPSHOT_SLOTS),
        expand,
        outer_patches: 1 << log_t.saturating_sub(12).max(6),
    };
    let mut shape = Shape::continuation(capacity, &declarations)?;
    if let Some((role, oracle_bytes)) = working {
        shape.set_working_cut(role, oracle_bytes);
    }
    let arena = fits(&shape)?;
    if commits.iter().any(|commit| !whir::admits(&arena, commit)) {
        return Err(CapabilityMiss::Continuation.into());
    }
    if shape
        .expand_layout()
        .ok_or("missing expansion layout")?
        .upload_bytes()
        > arena.upload_bytes()
    {
        return Err(CapabilityMiss::Continuation.into());
    }
    Ok((shape, arena.bytes()))
}

#[cfg(test)]
pub(crate) fn continuation_fixture(
    log_t: u8,
    statics: StaticGeometry,
    suite: HashSuite,
    advice: Option<AdviceRegion>,
    bytecode: &Bytecode,
    cuts: &[AdvisedCut],
    expand: ExpandCapacity,
) -> Result<Shape, Box<dyn Error>> {
    let (shape, _) = plan_native_shape(
        log_t,
        statics,
        ParameterSet::default(),
        suite,
        advice,
        bytecode,
        cuts,
        expand,
        None,
    )
    .map_err(|error| -> Box<dyn Error> { error })?;
    assert_eq!(
        shape.continuation_snapshot_slots().is_some(),
        cuts.iter().any(|cut| cut.snapshot.is_some())
    );
    for cut in cuts {
        let memory = shape.memory_layouts_for(&cut.families);
        let routers = shape.router_layouts_for(&cut.families);
        assert!(memory.declared_read() && memory.declared_value() && memory.declared_bytecode());
        assert!(routers.slots.is_some() && routers.cycles.is_some());
        assert!(shape.reduce_layouts_for(&cut.families).cycles.is_some());
        assert_eq!(
            shape.bitz_layouts_for(&cut.families).is_some(),
            cut.families.has_integer_records()
        );
    }
    Ok(shape)
}

#[cfg(test)]
mod tests {
    use binary_jolt_arith::{integer::MOpcode, Addon, Configuration, FamilyKind, Layout};
    use binary_jolt_verifier::hash_suite::SUB_PROTOCOL_SUITE;
    use binary_jolt_verifier::key::FamilyEntry;
    use common::jolt_device::{MemoryConfig, MemoryLayout};

    use super::*;
    use crate::DEVICE_BYTES;

    // keep: (b) occupied Keccak ports must not hide mask 19's unsupported straddle control.
    #[test]
    fn occupied_mask_19_refuses_zicclsm_before_keccak() -> Result<(), Box<dyn Error>> {
        let configuration = Configuration::from_mask(19).ok_or("invalid mask")?;
        let layout = Layout::new_with_configuration(4, 10, 0, configuration)?;
        let entries = FamilyEntry::of(configuration);
        let exponents = FamilyEntry::exponent_slots(&entries)
            .map(|(entry, slot)| {
                if entry.kind == FamilyKind::Keccak.code() && slot == 0 {
                    10
                } else {
                    0
                }
            })
            .collect::<Vec<_>>();
        let families = FamilyDescriptor::new(&layout, 12, &entries, &exponents)?
            .with_integer_counts(&MOpcode::ALL.map(|_| 0))?;
        assert_eq!(families.keccak_ports().len(), 1);
        let refused = ExpansionCounts::native_rv64im_bound(&families, 4000, false)
            .err()
            .ok_or("accepted non-native expansion")?;
        assert_eq!(
            refused.downcast_ref::<CapabilityMiss>(),
            Some(&CapabilityMiss::ZicclsmControl { configuration })
        );
        let bytecode = Bytecode::with_rows_for_test(Vec::new(), &layout);
        let statics = StaticGeometry::configured(configuration, 4, 10)?;
        let opening = TraceOpening::Committed { statics };
        let cut = AdvisedCut::new(&families, Some(10))?;
        let parameters = ParameterSet::default();
        let commit = CheckedCommitShape::trace(
            BitsGeometry {
                log_rows: cut.log_rows(),
            },
            parameters,
            opening,
        )?;
        let expected = CapabilityMiss::ZicclsmControl { configuration };
        let capacity = ContinuationCapacity {
            log_t: 12,
            statics,
            advice: None,
            snapshot_log_words: 10,
            snapshot_slots: SNAPSHOT_SLOTS,
            expand: ExpandCapacity::for_trace(12, true, bytecode.rows().len()),
            outer_patches: 64,
        };
        let declaration = ContinuationCut {
            commit: &commit,
            families: &families,
            bytecode: &bytecode,
            integer: None,
            prefix_members: 0,
            prefix_pairs: 0,
            projection: None,
            hosted_cycles: &[],
            reduce_family: None,
        };
        assert!(matches!(Shape::continuation(capacity, &[declaration]),
            Err(ContinuationPlanError::Capability(miss)) if miss == expected));
        Ok(())
    }

    // keep: (b) advised streams plan native BitZ only for the cuts with records.
    #[test]
    fn advised_continuation_plans_mixed_cuts() -> Result<(), Box<dyn Error>> {
        let memory = MemoryLayout::try_new(&MemoryConfig {
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 256,
            program_size: Some(32),
            ..MemoryConfig::default()
        })?;
        let advice = AdviceRegion::new(&memory, 256)?;
        let configuration = Configuration::RV64I.with(Addon::M);
        let advised = configuration.with(Addon::Zicclsm).with(Addon::Xkeccak);
        assert_eq!(advised.mask(), 19);
        let advised_layout = Layout::new_with_configuration(4, 10, 0, advised)?;
        let entries = FamilyEntry::of(advised);
        let exponents = vec![0; FamilyEntry::exponent_slots(&entries).count()];
        let native = FamilyDescriptor::new(&advised_layout, 12, &entries, &exponents)?
            .with_integer_counts(&MOpcode::ALL.map(|_| 0))?;
        assert_eq!(
            ExpansionCounts::native_rv64im_bound(&native, 4000, false)?,
            ExpansionCounts {
                tape_words: 4001,
                patches: 1
            }
        );
        assert!(ExpansionCounts::native_rv64im_bound(&native, 4097, false).is_err());
        let code = Bytecode::with_rows_for_test(Vec::new(), &advised_layout);
        let refused = continuation_fixture(
            12,
            StaticGeometry::configured(advised, 4, 10)?,
            SUB_PROTOCOL_SUITE,
            None,
            &code,
            &[AdvisedCut::new(&native, None)?],
            ExpandCapacity::for_trace(12, true, code.rows().len()),
        )
        .err()
        .ok_or("accepted advised device stream")?;
        assert!(matches!(refused.downcast_ref::<ContinuationPlanError>(),
            Some(ContinuationPlanError::Capability(CapabilityMiss::ZicclsmControl { configuration })) if *configuration==advised));
        let layout = Layout::new_with_configuration(4, 10, 0, configuration)?;
        let statics = StaticGeometry::configured(configuration, 4, 10)?;
        let bytecode = Bytecode::with_rows_for_test(Vec::new(), &layout);
        let cuts = [32, 0]
            .into_iter()
            .map(|records| {
                let counts = MOpcode::ALL.map(|op| if op == MOpcode::MUL { records } else { 0 });
                let families =
                    FamilyDescriptor::new(&layout, 12, &[], &[])?.with_integer_counts(&counts)?;
                AdvisedCut::new(&families, (records != 0).then_some(12))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let plan = |cuts| {
            continuation_fixture(
                12,
                statics,
                SUB_PROTOCOL_SUITE,
                Some(advice),
                &bytecode,
                cuts,
                ExpandCapacity::for_continuation_fixture(12, false, bytecode.rows().len()),
            )
        };
        let shape = plan(&cuts)?;
        assert_eq!(cuts[0].snapshot, Some(12));
        assert!(shape.continuation_snapshot_slots().is_some());
        let capacity = shape.expand_layout().ok_or("missing expansion")?.capacity();
        let limits = ExpansionCounts {
            tape_words: capacity.tape,
            patches: capacity.patches,
        };
        assert_eq!(limits.tape_words, 4096);
        let bound = ExpansionCounts::native_rv64im_bound(&cuts[0].families, 4095, false)?;
        assert_eq!(bound.patches, 1);
        assert!(bound.fits(limits));
        assert!(ExpansionCounts::native_rv64im_bound(&cuts[1].families, 511, true)?.fits(limits));
        assert!(!bound.fits(ExpansionCounts {
            tape_words: 4095,
            ..limits
        }));
        assert!(!bound.fits(ExpansionCounts {
            patches: 0,
            ..limits
        }));
        assert!(shape.bitz_layouts_for(&cuts[0].families).is_some());
        assert!(shape.bitz_layouts_for(&cuts[1].families).is_none());
        assert!(plan(&cuts[1..])?.continuation_snapshot_slots().is_none());
        Ok(())
    }

    // keep: (e) native continuation planning refuses unsupported extensions before device setup.
    #[test]
    fn native_continuation_plan_refuses_unsupported_extensions() {
        let rv64im = Configuration::RV64I.with(Addon::M);
        assert_eq!(
            NativeContinuationPlan::check_configuration(Configuration::RV64I),
            Ok(())
        );
        assert_eq!(NativeContinuationPlan::check_configuration(rv64im), Ok(()));
        for configuration in [
            Configuration::RV64I.with(Addon::Zicclsm),
            rv64im.with(Addon::Zicclsm),
        ] {
            assert_eq!(
                NativeContinuationPlan::check_configuration(configuration),
                Err(CapabilityMiss::ZicclsmControl { configuration })
            );
        }
        for addon in [Addon::Zbc, Addon::Xgf128, Addon::Xkeccak, Addon::Xbigint] {
            let configuration = rv64im.with(addon);
            assert_eq!(
                NativeContinuationPlan::check_configuration(configuration),
                Err(CapabilityMiss::Configuration { configuration })
            );
        }
    }

    // keep: (a) native working cuts keep snapshots external and enforce their byte budget.
    #[test]
    fn native_working_cut_places_snapshots_externally() -> Result<(), Box<dyn Error>> {
        let configuration = Configuration::RV64I.with(Addon::M);
        let layout = Layout::new_with_configuration(4, 10, 0, configuration)?;
        let statics = StaticGeometry::configured(configuration, 4, 10)?;
        let bytecode = Bytecode::with_rows_for_test(Vec::new(), &layout);
        let oracle_shape = Shape::native_oracles(statics, SUB_PROTOCOL_SUITE, *bytecode.grid())?;
        let oracle_bytes = fits(&oracle_shape)?.bytes();
        assert!(oracle_bytes > 0);
        assert!(oracle_shape.is_release_oracle());
        assert!(oracle_shape.is_stream());

        let counts = MOpcode::ALL.map(|op| if op == MOpcode::MUL { 32 } else { 0 });
        let families =
            FamilyDescriptor::new(&layout, 12, &[], &[])?.with_integer_counts(&counts)?;
        let cut = AdvisedCut::new(&families, Some(10))?;
        let expand = ExpandCapacity::for_continuation_fixture(12, false, bytecode.rows().len());
        let (working, bytes) = plan_native_shape(
            12,
            statics,
            ParameterSet::default(),
            SUB_PROTOCOL_SUITE,
            None,
            &bytecode,
            slice::from_ref(&cut),
            expand,
            Some((Role::First, oracle_bytes)),
        )
        .map_err(|error| -> Box<dyn Error> { error })?;
        assert!(bytes > 0);
        assert!(working.continuation_snapshot_slots().is_none());
        assert!(working.bitz_layouts_for(&families).is_some());
        assert!(plan_native_shape(
            12,
            statics,
            ParameterSet::default(),
            SUB_PROTOCOL_SUITE,
            None,
            &bytecode,
            slice::from_ref(&cut),
            expand,
            Some((Role::First, DEVICE_BYTES)),
        )
        .is_err());
        Ok(())
    }
}
