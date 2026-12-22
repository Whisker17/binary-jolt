//! Strict release continuation stream planning for mask-63
//! (`Configuration::ALL_ON.with(Addon::Xbigint)`) and the strict release ladder
//! (`17 -> 19 -> 51 -> 63`) under `DescriptorPolicy::release()`, returning a
//! direct device [`CudaSession`] with zero CPU fallback.

use std::{
    error::Error,
    slice,
    sync::{Arc, Mutex, PoisonError, Weak},
    thread,
};

#[cfg(feature = "cuda")]
use binary_jolt_arith::family::segments::Rect;
#[cfg(feature = "cuda")]
use binary_jolt_prover::continuation::CompactIngressSource;
use binary_jolt_prover::{
    continuation::AssembledChunk,
    plane::BinaryJoltWitness,
    prover::{enter_warm_teardown_lease, latch_warm_teardown, ProverPreprocessing},
};
use binary_jolt_verifier::{
    admission::{descriptor::rows, DescriptorPolicy},
    advice::AdviceRegion,
    continuation::Role,
    proof,
    statement::FamilyDescriptor,
    whir::{params::ParameterSet, WhirBits},
};

use super::{trace_commits, AdvisedCut, SNAPSHOT_SLOTS};
#[cfg(feature = "cuda")]
use crate::device::{
    whir::{PendingIngress, ReduceGate, StagedIngressTarget},
    DeviceInner,
};
use crate::{
    capability::{strict_release_configuration_capability, RELEASE_CONFIGURATION},
    device::{whir, EarlyPrebuildSlot, ExpandCapacity, StreamInputs},
    fits, virtual_operand_capability, CapabilityMiss, ContinuationPlanError, CudaBackend,
    CudaSession, GpuError, Refusal, Shape, WarmPool,
};

/// Device arena plan for a strict release continuation stream across masks
/// `0, 1, 4, 5` and `17 -> 19 -> 51 -> 63` in both `Sha3_256` and `Keccak256`.
pub struct StrictReleaseStreamPlan {
    shape: Shape,
    cuts: Vec<FamilyDescriptor>,
    pub arena_bytes: u64,
    pub snapshot_log_words: Option<u8>,
    #[cfg(feature = "cuda")]
    upload_bytes: usize,
}

#[derive(Clone, Copy)]
enum Layout {
    Whole(AdviceRegion),
    Working {
        index: usize,
        role: Role,
        oracle_bytes: u64,
    },
}

impl StrictReleaseStreamPlan {
    pub fn new(
        log_t: u8,
        preprocessing: &ProverPreprocessing<WhirBits>,
        advice: AdviceRegion,
        cuts: &[AdvisedCut],
    ) -> Result<Self, Box<dyn Error>> {
        Self::plan(log_t, preprocessing, cuts, Layout::Whole(advice))
    }

    fn check_program(preprocessing: &ProverPreprocessing<WhirBits>) -> Result<(), Box<dyn Error>> {
        let verifier = preprocessing.verifier();
        let configuration = preprocessing.bytecode().configuration();
        strict_release_configuration_capability(configuration)?;
        if *verifier.admission().policy() != DescriptorPolicy::release() {
            return Err(CapabilityMiss::Configuration { configuration }.into());
        }
        if configuration == RELEASE_CONFIGURATION {
            let expected =
                rows::scoped_eth_block_for(RELEASE_CONFIGURATION, verifier.hash_suite())?;
            if verifier.registration()? != Some(&expected) {
                return Err(CapabilityMiss::Configuration { configuration }.into());
            }
        }
        Ok(())
    }

    fn plan(
        log_t: u8,
        preprocessing: &ProverPreprocessing<WhirBits>,
        cuts: &[AdvisedCut],
        layout: Layout,
    ) -> Result<Self, Box<dyn Error>> {
        Self::check_program(preprocessing)?;
        let verifier = preprocessing.verifier();
        let configuration = preprocessing.bytecode().configuration();
        let key = verifier.key().ok_or(CapabilityMiss::Continuation)?;
        let max_rows = cuts
            .iter()
            .map(AdvisedCut::log_rows)
            .max()
            .ok_or(ContinuationPlanError::NoCuts)?;
        let program_shape = verifier.program().shape();
        for (index, cut) in cuts.iter().enumerate() {
            let (index, role) = match layout {
                Layout::Working { index, role, .. } => (index, role),
                Layout::Whole(_) => {
                    let role = match (index == 0, index + 1 == cuts.len()) {
                        (true, true) => Role::Single,
                        (true, false) => Role::First,
                        (false, false) => Role::Middle,
                        (false, true) => Role::Last,
                    };
                    (index, role)
                }
            };
            if cut.families.layout().configuration() != configuration
                || cut.families.log_T() != usize::from(log_t)
                || cut.families.registration_digest() != Some(key.descriptor_digest())
                || cut.families.layout().log_K_bytecode()
                    != key.metadata().geometry.log_K_bytecode()
                || role.has_input() != (index != 0)
                || cut.snapshot.is_some() != role.has_output()
            {
                return Err(ContinuationPlanError::CutGeometry { index }.into());
            }
            proof::check_staged_frontend(program_shape, &cut.families, role)?;
        }

        let commits = trace_commits(
            cuts,
            key.metadata().geometry,
            ParameterSet::default(),
            verifier.hash_suite(),
        )?;
        let sheet_bits = max_rows
            .checked_sub(usize::from(log_t))
            .ok_or(CapabilityMiss::Continuation)?;
        let sheets = 1_u32
            .checked_shl(u32::try_from(sheet_bits)?)
            .ok_or(CapabilityMiss::Continuation)?;
        let mut shape = Shape::new(u32::from(log_t), sheets, Vec::new());
        shape.commit_shapes(&commits)?;
        let snapshot_log_words = cuts.iter().filter_map(|cut| cut.snapshot).max();
        match layout {
            Layout::Whole(advice) => {
                shape.continuation_advice(advice)?;
                if let Some(words) = snapshot_log_words {
                    let seams = cuts.len().saturating_sub(1);
                    shape.declare_snapshots(words, seams.min(SNAPSHOT_SLOTS))?;
                }
            }
            Layout::Working { oracle_bytes, .. } => shape.external_oracles(oracle_bytes),
        }
        let cut_families: Vec<&FamilyDescriptor> = cuts.iter().map(|cut| &cut.families).collect();
        let capacity = ExpandCapacity::for_stream_descriptors(
            u32::from(log_t),
            configuration.zicclsm(),
            preprocessing.bytecode().rows().len(),
            &cut_families,
        );
        shape.outer(1 << log_t.saturating_sub(12).max(6))?;
        shape.declare_strict_release_stream(
            &cut_families,
            preprocessing.bytecode(),
            *verifier.program().binding_digest(),
            Some(key.descriptor_digest()),
            verifier.hash_suite(),
            configuration,
        )?;
        shape.expand(capacity)?;
        shape.memory_image(key.metadata().geometry.log_image_words())?;
        let arena = fits(&shape)?;
        if commits.iter().any(|commit| !whir::admits(&arena, commit)) {
            return Err(CapabilityMiss::Continuation.into());
        }
        Ok(Self {
            shape,
            cuts: cuts.iter().map(|cut| cut.families.clone()).collect(),
            arena_bytes: arena.bytes(),
            snapshot_log_words,
            #[cfg(feature = "cuda")]
            upload_bytes: arena.upload_bytes(),
        })
    }

    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    pub fn cuts(&self) -> &[FamilyDescriptor] {
        &self.cuts
    }

    pub fn session<'a>(&'a self, backend: &'a CudaBackend) -> Result<CudaSession<'a>, GpuError> {
        backend.session(&self.shape)
    }
}

/// Request-local advice and seam storage, independent of the working trace.
pub struct ReleaseOracles {
    shape: Shape,
    backend: CudaBackend,
    max_log_words: u8,
}

impl ReleaseOracles {
    pub fn new(
        preprocessing: &ProverPreprocessing<WhirBits>,
        advice: AdviceRegion,
        max_log_words: u8,
    ) -> Result<Self, Box<dyn Error>> {
        Self::new_with_policy(preprocessing, advice, max_log_words, false)
    }

    /// Allocates request-local oracle storage for a persistent warm runner with
    /// fail-closed teardown checks on the oracle and rotating snapshot devices.
    pub fn new_warm(
        preprocessing: &ProverPreprocessing<WhirBits>,
        advice: AdviceRegion,
        max_log_words: u8,
    ) -> Result<Self, Box<dyn Error>> {
        Self::new_with_policy(preprocessing, advice, max_log_words, true)
    }

    fn new_with_policy(
        preprocessing: &ProverPreprocessing<WhirBits>,
        advice: AdviceRegion,
        max_log_words: u8,
        strict_teardown: bool,
    ) -> Result<Self, Box<dyn Error>> {
        StrictReleaseStreamPlan::check_program(preprocessing)?;
        let shape = Shape::release_oracles(preprocessing, advice)?;
        let backend = if strict_teardown {
            CudaBackend::new_strict(0, &shape)?
        } else {
            CudaBackend::new(0, &shape)?
        };
        Ok(Self {
            shape,
            backend,
            max_log_words,
        })
    }

    pub fn stream(&self, warm: WarmPool) -> Result<ReleaseStream<'_>, GpuError> {
        Ok(ReleaseStream {
            oracles: self.backend.session(&self.shape)?,
            oracle_bytes: self.backend.arena_bytes(),
            max_log_words: self.max_log_words,
            #[cfg(feature = "cuda")]
            staging: IngressStagingSlot::default(),
            working: Mutex::new(WorkingArena {
                warm,
                backend: None,
            }),
        })
    }

    /// Consumes the oracle storage and verifies that no `ProofContext` clone
    /// survived past stream teardown and that the oracle device drained cleanly.
    pub fn finish(self) -> Result<(), GpuError> {
        self.backend.finish_idle()
    }
}

#[cfg(feature = "cuda")]
struct ActiveArena {
    chunk: usize,
    device: Arc<DeviceInner>,
    plan_bytes: u64,
    open_high_water: u64,
    gate: Arc<ReduceGate>,
    prior_expand: Option<Arc<ReduceGate>>,
}

#[cfg(feature = "cuda")]
#[derive(Default)]
struct StagingState {
    active: Option<ActiveArena>,
    pending: Option<PendingIngress>,
}

#[cfg(feature = "cuda")]
#[derive(Default)]
struct IngressStagingSlot(Mutex<StagingState>);

#[cfg(feature = "cuda")]
impl IngressStagingSlot {
    fn install_active(&self, active: ActiveArena) {
        let mut state = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(prev) = state.active.replace(active) {
            prev.gate.cancel();
            if let Some(expand) = prev.prior_expand {
                expand.cancel();
            }
        }
    }

    fn finish_active(&self, ok: bool) -> Option<PendingIngress> {
        let mut state = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(active) = state.active.take() {
            if ok {
                active.gate.mark_uncontended();
                active.gate.cancel_if_waiting();
                if let Some(expand) = active.prior_expand {
                    expand.cancel_if_waiting();
                }
            } else {
                active.gate.cancel();
                if let Some(expand) = active.prior_expand {
                    expand.cancel();
                }
            }
        }
        if ok {
            None
        } else {
            state.pending.take()
        }
    }

    fn take_pending(&self, cancel_active: bool) -> Option<PendingIngress> {
        let mut state = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if cancel_active {
            if let Some(active) = state.active.take() {
                active.gate.cancel();
                if let Some(expand) = active.prior_expand {
                    expand.cancel();
                }
            }
        }
        state.pending.take()
    }

    fn spawn_if_matching(&self, cut: &WorkingCut, source: CompactIngressSource) {
        let mut state = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if state.pending.is_some() {
            return;
        }
        let Some(active) = state.active.as_ref() else {
            return;
        };
        if active.chunk.checked_add(1) != Some(cut.index) {
            return;
        }
        let rects = if source.has_family() {
            cut.rects.clone()
        } else {
            Vec::new()
        };
        let target = StagedIngressTarget {
            chunk: cut.index,
            device: Arc::clone(&active.device),
            plan_bytes: active.plan_bytes,
            open_high_water: active.open_high_water,
            gate: Arc::clone(&active.gate),
            prior_expand: active.prior_expand.clone(),
        };
        state.pending = whir::spawn_staged_ingress(target, source, rects, cut.upload_bytes);
    }
}

#[cfg(feature = "cuda")]
impl Drop for IngressStagingSlot {
    fn drop(&mut self) {
        drop(self.take_pending(true));
    }
}

#[cfg(feature = "cuda")]
struct ActiveArenaGuard<'a> {
    slot: &'a IngressStagingSlot,
    ok: bool,
}

#[cfg(feature = "cuda")]
impl<'a> ActiveArenaGuard<'a> {
    fn new(slot: &'a IngressStagingSlot, active: ActiveArena) -> Self {
        slot.install_active(active);
        Self { slot, ok: false }
    }

    fn mark_ok(&mut self) {
        self.ok = true;
    }
}

#[cfg(feature = "cuda")]
impl Drop for ActiveArenaGuard<'_> {
    fn drop(&mut self) {
        drop(self.slot.finish_active(self.ok));
    }
}

pub struct ReleaseStream<'a> {
    oracles: CudaSession<'a>,
    oracle_bytes: u64,
    max_log_words: u8,
    // Declared before `working` so any staging worker is cancelled and joined
    // before `working` drops its parked `CudaBackend` and `WarmPool`.
    #[cfg(feature = "cuda")]
    staging: IngressStagingSlot,
    working: Mutex<WorkingArena>,
}

struct WorkingArena {
    warm: WarmPool,
    backend: Option<CudaBackend>,
}

pub struct WorkingCut {
    index: usize,
    role: Role,
    shape: Box<Shape>,
    oracle_bytes: u64,
    inputs: Option<Arc<StreamInputs>>,
    early: Weak<Mutex<Option<EarlyPrebuildSlot>>>,
    strict_teardown: bool,
    #[cfg(feature = "cuda")]
    rects: Vec<Rect>,
    #[cfg(feature = "cuda")]
    upload_bytes: usize,
}

impl WorkingCut {
    /// Prepare compact replay inputs while the preceding cut owns the device.
    pub fn prepare_expansion(&self, witness: &BinaryJoltWitness) {
        if self.index == 0 {
            return;
        }
        if let (Some(inputs), Some(layout)) = (&self.inputs, self.shape.expand_layout()) {
            if let Some(early) = self.early.upgrade() {
                if EarlyPrebuildSlot::adopt(&early, self.index, inputs, witness) {
                    return;
                }
            }
            inputs.start_prebuild(layout, witness, self.index, self.strict_teardown);
        }
    }
}

impl ReleaseStream<'_> {
    pub fn oracles(&self) -> &CudaSession<'_> {
        &self.oracles
    }

    pub fn is_strict_teardown(&self) -> bool {
        self.oracles.context().is_strict_teardown()
    }

    /// Drops any parked working arena and the request-local oracle session
    /// (including snapshot registries, host scratch, and crossing maps),
    /// returning the [`WarmPool`] and any device-teardown error so a persistent
    /// runner fails closed on any failed fence, graph destroy, or CUDA free.
    pub fn finish(self) -> (WarmPool, Result<(), GpuError>) {
        let Self {
            oracles,
            #[cfg(feature = "cuda")]
            staging,
            working,
            ..
        } = self;
        #[cfg(feature = "cuda")]
        drop(staging);
        oracles.clear_early_prebuild();
        let WorkingArena { warm, backend } =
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

    fn checked_oracle_budget(&self, role: Role, cut: &AdvisedCut) -> Result<u64, Box<dyn Error>> {
        virtual_operand_capability(&cut.families)?;
        if let Some(words) = cut.snapshot.filter(|&n| n > self.max_log_words) {
            return Err(format!(
                "snapshot exponent {words} exceeds the streaming limit {}",
                self.max_log_words
            )
            .into());
        }
        self.oracle_budget(role).map_err(Into::into)
    }

    /// Validates the cut's streaming limits and installs the stream's snapshot
    /// slot rotation before concurrent witness assembly can reserve a slot.
    pub fn prepare_snapshot_slots(
        &self,
        role: Role,
        cut: &AdvisedCut,
    ) -> Result<(), Box<dyn Error>> {
        self.checked_oracle_budget(role, cut).map(|_| ())
    }

    pub fn plan_cut(
        &self,
        preprocessing: &ProverPreprocessing<WhirBits>,
        log_t: u8,
        index: usize,
        role: Role,
        cut: &AdvisedCut,
    ) -> Result<WorkingCut, Box<dyn Error>> {
        let oracle_bytes = self.checked_oracle_budget(role, cut)?;
        let plan = StrictReleaseStreamPlan::plan(
            log_t,
            preprocessing,
            slice::from_ref(cut),
            Layout::Working {
                index,
                role,
                oracle_bytes,
            },
        )?;
        let inputs = self.oracles.working_inputs(&plan.shape);
        let early = self.oracles.early_prebuild_slot();
        let strict_teardown = self.is_strict_teardown();
        if index > 0 {
            if let (Some(inputs), Some(layout)) = (&inputs, plan.shape.expand_layout()) {
                if let Some(slot) = early.upgrade() {
                    EarlyPrebuildSlot::register(&slot, index, inputs, layout, strict_teardown);
                }
            }
        }
        Ok(WorkingCut {
            index,
            role,
            inputs,
            early,
            shape: Box::new(plan.shape),
            oracle_bytes,
            strict_teardown,
            #[cfg(feature = "cuda")]
            rects: cut.families.placement().rects().to_vec(),
            #[cfg(feature = "cuda")]
            upload_bytes: plan.upload_bytes,
        })
    }

    /// Packs and DMAs `chunk`'s compact ingress into the dead tail of the
    /// preceding cut's working arena while that cut finishes on the device.
    pub fn prepare_ingress(&self, cut: &WorkingCut, chunk: &AssembledChunk) {
        #[cfg(feature = "cuda")]
        {
            if cut.index == 0 {
                return;
            }
            if let Some(source) = chunk.compact_ingress_source() {
                self.staging.spawn_if_matching(cut, source);
            }
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (cut, chunk);
        }
    }

    /// Retain the working allocation only after a successful seal and session teardown.
    /// The inner result belongs to the sealer.
    pub fn with_cut<T, E>(
        &self,
        cut: WorkingCut,
        preprocessing: &ProverPreprocessing<WhirBits>,
        seal: impl FnOnce(&CudaSession<'_>) -> Result<T, E>,
    ) -> Result<Result<T, E>, Box<dyn Error + Send + Sync>> {
        let setup = tracing::info_span!("continuation.cut.setup", chunk = cut.index).entered();
        let mut working = self
            .working
            .try_lock()
            .map_err(|_| GpuError::Busy { ordinal: 0 })?;
        let strict_teardown = self.is_strict_teardown();
        struct CutUnwindGuard;
        impl Drop for CutUnwindGuard {
            fn drop(&mut self) {
                if thread::panicking() {
                    latch_warm_teardown(true);
                }
            }
        }
        #[cfg(feature = "cuda")]
        let staged = match self.staging.take_pending(false) {
            Some(pending) => pending.join().inspect_err(|_| {
                if strict_teardown {
                    latch_warm_teardown(true);
                }
            })?,
            None => None,
        };
        let parked = working.backend.take();
        let _parked_unwind = if strict_teardown {
            Some(CutUnwindGuard)
        } else {
            None
        };
        let oracle_budget = self.oracle_budget(cut.role).inspect_err(|_| {
            if strict_teardown {
                latch_warm_teardown(true);
            }
        })?;
        if cut.oracle_bytes != oracle_budget {
            if strict_teardown {
                latch_warm_teardown(true);
            }
            return Err(CapabilityMiss::Continuation.into());
        }
        let backend = if let Some(backend) = parked {
            backend.replan(&cut.shape).inspect_err(|_| {
                if strict_teardown {
                    latch_warm_teardown(true);
                }
            })?
        } else {
            working.warm.require_idle()?;
            CudaBackend::new_from_warm(&working.warm, &cut.shape)?
        };
        let _backend_unwind = if strict_teardown {
            Some(CutUnwindGuard)
        } else {
            None
        };
        let session = backend
            .session_with_oracles(&cut.shape, Some(&self.oracles), cut.inputs)
            .inspect_err(|_| {
                if strict_teardown {
                    latch_warm_teardown(true);
                }
            })?;
        let _unwind_guard = if strict_teardown {
            Some(CutUnwindGuard)
        } else {
            None
        };
        if !session.stage_image(preprocessing) {
            if strict_teardown {
                latch_warm_teardown(true);
            }
            return Err(CapabilityMiss::Stage {
                stage: "memory.image",
            }
            .into());
        }
        #[cfg(feature = "cuda")]
        let expand_gate =
            (staged.is_some() && cut.role.has_output()).then(|| Arc::new(ReduceGate::new()));
        #[cfg(feature = "cuda")]
        session.set_staged_ingress(staged, expand_gate.clone());
        #[cfg(feature = "cuda")]
        let active_guard = if cut.role.has_output() {
            let gate = Arc::new(ReduceGate::new());
            session.set_reduce_gate(Some(Arc::clone(&gate)));
            Some(ActiveArenaGuard::new(
                &self.staging,
                ActiveArena {
                    chunk: cut.index,
                    device: session.context().device_inner(),
                    plan_bytes: backend.arena_bytes(),
                    open_high_water: backend.open_high_water(),
                    gate,
                    prior_expand: expand_gate,
                },
            ))
        } else {
            None
        };
        #[cfg(feature = "cuda")]
        let _active_unwind = if strict_teardown {
            Some(CutUnwindGuard)
        } else {
            None
        };
        drop(setup);
        // All non-single roles reserve the same snapshot rotation, even on a smaller cut.
        let capacity = session.context().arena_capacity();
        let arenas = tracing::info_span!(
            "continuation.cut.arenas",
            chunk = cut.index,
            advice_bytes = self.oracle_bytes,
            oracle_budget_bytes = cut.oracle_bytes,
            working_bytes = backend.arena_bytes(),
            working_capacity_bytes = capacity,
            admitted_peak_bytes = cut.oracle_bytes + capacity,
        )
        .entered();
        let result = seal(&session);
        drop(arenas);
        if strict_teardown && result.is_err() {
            latch_warm_teardown(true);
        }
        #[cfg(feature = "cuda")]
        if let Some(mut guard) = active_guard {
            if result.is_ok() {
                guard.mark_ok();
            }
        }
        let _teardown =
            tracing::info_span!("continuation.cut.teardown", chunk = cut.index).entered();
        let _cut_lease = (strict_teardown && result.is_ok())
            .then(|| enter_warm_teardown_lease(false))
            .flatten();
        let context = session.context().clone();
        drop(session);
        let finish = context.finish_cut();
        if strict_teardown && finish.is_err() {
            latch_warm_teardown(true);
        }
        if cut.role.has_output() && result.is_ok() && finish.is_ok() {
            working.backend = Some(backend);
        } else {
            #[cfg(feature = "cuda")]
            drop(self.staging.take_pending(true));
            drop(backend);
        }
        finish?;
        Ok(result)
    }
}
