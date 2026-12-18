//! Capture-time pruning, T26 capacity enforcement, physical grid counting,
//! and cold/warm structural graph caching for the joint BitZ + Keccak driver.

use binary_jolt_verifier::bitz::exponent::batch::Batch;
use binary_jolt_verifier::bitz::plan::Levels;
use binary_jolt_verifier::chains::Chains;
use binary_jolt_verifier::hash_suite::HashSuite;

#[cfg(feature = "cuda")]
use super::device::CapturedGraph;
use crate::device::telemetry::DeviceTelemetry;

use super::super::ticks::{Command, Front, Op, Plan, Writer};
#[cfg(test)]
use super::abi::LaunchCounters;
use super::abi::{
    DeviceCommand, DeviceHeader, JointCaptureKey, JointError, JointInvocation, LeaseRange,
    ScheduleArenaLayout, TransferCounters, MAX_BITZ_LAYERS, MAX_BITZ_ROUNDS, MAX_COMMANDS,
    MAX_FORESTS, PLAN_REGION_BYTES,
};

const PRESENCE_BITZ: u64 = 1 << 0;
const PRESENCE_KECCAK: u64 = 1 << 1;
const PRESENCE_MIXED_KECCAK: u64 = 1 << 2;
const PRESENCE_REGISTRATION: u64 = 1 << 3;
const PRESENCE_SHARED_TICKS: u64 = 1 << 4;

/// Pruned, capacity-checked joint schedule ready for cold upload or warm reuse.
#[derive(Debug)]
pub(crate) struct JointPlan {
    plan: Plan,
    device_commands: Vec<DeviceCommand>,
    front: Front,
    has_bitz: bool,
    has_keccak: bool,
    has_shared: bool,
    ticked_mask: u32,
    forest_count: usize,
    bitz_layers: usize,
    #[cfg(test)]
    max_bitz_rounds: usize,
    column_log: usize,
    slot_log: usize,
    bitz_fields: u32,
    bitz_nonces: u32,
    shared_fields: u32,
    shared_nonces: u32,
    challenges: u32,
    vectors: u32,
    #[cfg(test)]
    launches: LaunchCounters,
    arena: ScheduleArenaLayout,
}

impl JointPlan {
    /// Lower `chains` and `levels` once per admitted shape, pruning absent
    /// sections and statically empty jobs before capture.
    pub(crate) fn lower(
        chains: Chains<'_>,
        levels: &Levels,
        front: Front,
        arena_base: u64,
        diagnostics: bool,
    ) -> Result<Self, JointError> {
        let plan = Plan::lower(chains, levels, front)?;
        let batch = Batch::new(levels);
        let has_bitz = !levels.is_empty();
        let has_keccak = chains.keccak_shape().is_some();
        let has_shared = chains.has_shared_ticks();
        let forest_count = batch.forest_count();
        let bitz_layers = batch.layers().count();
        let max_bitz_rounds = batch
            .layers()
            .map(|layer| layer.parent_vars())
            .max()
            .unwrap_or(0);
        if plan.commands().len() > MAX_COMMANDS
            || forest_count > MAX_FORESTS
            || bitz_layers > MAX_BITZ_LAYERS
            || max_bitz_rounds > MAX_BITZ_ROUNDS
        {
            return Err(JointError::Capacity);
        }
        let arena = ScheduleArenaLayout::pack(arena_base, diagnostics)?;
        let device_commands: Vec<DeviceCommand> = plan
            .commands()
            .iter()
            .map(DeviceCommand::from_command)
            .collect();
        if (size_of::<DeviceHeader>() + device_commands.len() * size_of::<DeviceCommand>()) as u64
            > PLAN_REGION_BYTES
        {
            return Err(JointError::Capacity);
        }
        let mut bitz_fields = 0u32;
        let mut bitz_nonces = 0u32;
        let mut shared_fields = 0u32;
        let mut shared_nonces = 0u32;
        let mut challenges = 0u32;
        let mut vectors = 0u32;
        #[cfg(test)]
        let mut pruned_jobs = 0usize;
        #[cfg(test)]
        let mut kernels = 0usize;
        for cmd in plan.commands() {
            match cmd.writer {
                Writer::Bitz => {
                    bitz_fields = bitz_fields.max(cmd.fields.end);
                    bitz_nonces = bitz_nonces.max(cmd.nonces.end);
                }
                Writer::Shared => {
                    shared_fields = shared_fields.max(cmd.fields.end);
                    shared_nonces = shared_nonces.max(cmd.nonces.end);
                }
            }
            challenges = challenges.max(cmd.challenges.end);
            vectors = vectors.max(cmd.vectors.end);
            #[cfg(test)]
            match cmd.op {
                Op::Columns { bits: 0 } | Op::Slots { bits: 0 } | Op::Selector { bits: 0 } => {
                    pruned_jobs += 1;
                    kernels += 1;
                }
                Op::Round(r) if r.bits == 0 => {
                    pruned_jobs += 1;
                    if cmd.keccak.is_none() {
                        kernels += 1;
                    }
                }
                Op::Round(_) if cmd.keccak.is_some() => {
                    // Lowered inside K's cooperative skip/table/position loops or B suffix.
                }
                Op::BeginLayer(_) | Op::Outer => {}
                Op::KeccakHead => kernels += 6,
                Op::KeccakLayer { .. } => kernels += 10,
                Op::Prologue => kernels += 4,
                Op::Terminals | Op::Beta => kernels += 1,
                Op::KeccakTail => kernels += 5,
                Op::Split | Op::RegisterRam => kernels += 1,
                _ => kernels += 1,
            }
        }
        #[cfg(test)]
        let launches = {
            let mut pruned_sections = 0usize;
            if !has_bitz {
                pruned_sections += 1;
            }
            if !has_keccak {
                pruned_sections += 1;
            }
            if !front.registration {
                pruned_sections += 1;
            }
            if has_bitz && batch.column_log() == 0 {
                pruned_jobs += 1;
            }
            if has_bitz && batch.slot_log() == 0 {
                pruned_jobs += 1;
            }
            let submissions = usize::from(has_bitz || has_keccak || front.registration);
            LaunchCounters {
                submissions,
                kernels,
                pruned_sections,
                pruned_jobs,
            }
        };
        Ok(Self {
            plan,
            device_commands,
            front,
            has_bitz,
            has_keccak,
            has_shared,
            ticked_mask: chains.ticked_keccak(),
            forest_count,
            bitz_layers,
            #[cfg(test)]
            max_bitz_rounds,
            column_log: batch.column_log(),
            slot_log: batch.slot_log(),
            bitz_fields,
            bitz_nonces,
            shared_fields,
            shared_nonces,
            challenges,
            vectors,
            #[cfg(test)]
            launches,
            arena,
        })
    }

    pub(crate) fn commands(&self) -> &[Command] {
        self.plan.commands()
    }

    pub(crate) fn device_commands(&self) -> &[DeviceCommand] {
        &self.device_commands
    }

    pub(crate) fn cold_plan_bytes(&self) -> u64 {
        (size_of::<DeviceHeader>() + self.device_commands.len() * size_of::<DeviceCommand>()) as u64
    }

    pub(crate) fn drain_bytes(&self, writer: Writer) -> u64 {
        u64::from(self.field_count(writer)) * 16 + u64::from(self.nonce_count(writer)) * 4
    }

    pub(crate) fn total_tick_and_bitz_drain_bytes(&self) -> u64 {
        self.drain_bytes(Writer::Bitz) + self.drain_bytes(Writer::Shared)
    }

    pub(crate) fn field_count(&self, writer: Writer) -> u32 {
        match writer {
            Writer::Bitz => self.bitz_fields,
            Writer::Shared => self.shared_fields,
        }
    }

    pub(crate) fn nonce_count(&self, writer: Writer) -> u32 {
        match writer {
            Writer::Bitz => self.bitz_nonces,
            Writer::Shared => self.shared_nonces,
        }
    }

    pub(crate) fn challenge_count(&self) -> u32 {
        self.challenges
    }

    pub(crate) fn vector_count(&self) -> u32 {
        self.vectors
    }

    #[cfg(test)]
    pub(crate) fn has_bitz(&self) -> bool {
        self.has_bitz
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn has_keccak_section(&self) -> bool {
        self.has_keccak
    }

    #[cfg(test)]
    pub(crate) fn has_keccak(&self) -> bool {
        self.has_keccak
    }

    pub(crate) fn has_shared(&self) -> bool {
        self.has_shared
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn is_keccak_ticked(&self, layer: u32) -> bool {
        layer < 32 && (self.ticked_mask & (1u32 << layer)) != 0
    }

    pub(crate) fn arena(&self) -> ScheduleArenaLayout {
        self.arena
    }

    #[cfg(test)]
    pub(crate) fn launches(&self) -> LaunchCounters {
        self.launches
    }

    #[cfg(test)]
    pub(crate) fn front(&self) -> Front {
        self.front
    }

    /// Encounter-order positive PoW difficulty widths for `writer`.
    pub(crate) fn nonce_bits(&self, writer: Writer) -> Vec<u32> {
        self.plan
            .commands()
            .iter()
            .filter(|cmd| cmd.writer == writer && !cmd.nonces.is_empty())
            .map(|cmd| match cmd.op {
                Op::Columns { bits } | Op::Slots { bits } | Op::Selector { bits } => bits,
                Op::Round(r) => r.bits,
                _ => 0,
            })
            .collect()
    }

    pub(crate) fn header(&self, invocation: JointInvocation) -> DeviceHeader {
        let mut flags = 0u32;
        if self.has_bitz {
            flags |= 1 << 0;
        }
        if self.has_keccak {
            flags |= 1 << 1;
        }
        if self.front.mixed {
            flags |= 1 << 2;
        }
        if self.front.registration {
            flags |= 1 << 3;
        }
        if self.arena.diagnostics.is_some() {
            flags |= 1 << 4;
        }
        DeviceHeader {
            proof_generation: invocation.proof_generation,
            layout_generation: invocation.layout_generation,
            cut_id: invocation.cut_id,
            invocation_id: invocation.invocation_id,
            expected_commands: self.device_commands.len() as u32,
            expected_bitz_fields: self.bitz_fields,
            expected_bitz_nonces: self.bitz_nonces,
            expected_shared_fields: self.shared_fields,
            expected_shared_nonces: self.shared_nonces,
            expected_challenges: self.challenges,
            expected_vectors: self.vectors,
            expected_layers: self.bitz_layers as u32,
            ticked_mask: self.ticked_mask,
            flags,
            reserved: [0; 2],
        }
    }

    /// Build the structural [`JointCaptureKey`] (omitting per-proof generation,
    /// cut ID, live counts, and dynamic scalars).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors I2 CaptureKey structural fields directly"
    )]
    pub(crate) fn capture_key(
        &self,
        device: u32,
        context: usize,
        program_digest: [u8; 32],
        key_digest: [u8; 32],
        suite: HashSuite,
        route: u32,
        layout_generation: u64,
        leases: &[LeaseRange],
    ) -> JointCaptureKey {
        let mut presence_mask = 0u64;
        if self.has_bitz {
            presence_mask |= PRESENCE_BITZ;
        }
        if self.has_keccak {
            presence_mask |= PRESENCE_KECCAK;
        }
        if self.front.mixed {
            presence_mask |= PRESENCE_MIXED_KECCAK;
        }
        if self.front.registration {
            presence_mask |= PRESENCE_REGISTRATION;
        }
        if self.has_shared {
            presence_mask |= PRESENCE_SHARED_TICKS;
        }
        let degrees = self
            .plan
            .commands()
            .iter()
            .filter_map(|cmd| match cmd.op {
                Op::Round(r) => Some(r.degree),
                _ => None,
            })
            .collect();
        let keccak_layer_rounds = self
            .plan
            .commands()
            .iter()
            .filter_map(|cmd| match cmd.op {
                Op::KeccakLayer { rounds } => Some(rounds),
                _ => None,
            })
            .collect();
        let op_codes = self.device_commands.iter().map(|cmd| cmd.op).collect();
        let active_grind_bits = self
            .device_commands
            .iter()
            .filter(|cmd| cmd.bits != 0)
            .map(|cmd| cmd.bits)
            .collect();
        let bindings = leases.iter().map(|l| (l.offset, l.bytes)).collect();
        JointCaptureKey {
            device,
            context,
            program_digest,
            key_digest,
            suite,
            route,
            version: 4,
            launch_abi: 1,
            layout_generation,
            bindings,
            device_bindings: Vec::new(),
            presence_mask,
            ticked_mask: self.ticked_mask,
            slot_log: self.slot_log as u8,
            column_log: self.column_log as u8,
            forest_count: self.forest_count as u8,
            degrees,
            keccak_layer_rounds,
            op_codes,
            active_grind_bits,
        }
    }

    /// Verify that a caller-supplied [`JointCaptureKey`] matches the lowered
    /// plan structure and active lease bindings.
    pub(crate) fn validate_capture_key(
        &self,
        key: &JointCaptureKey,
        leases: &[LeaseRange],
    ) -> Result<(), JointError> {
        let mut expected = self.capture_key(
            key.device,
            key.context,
            key.program_digest,
            key.key_digest,
            key.suite,
            key.route,
            key.layout_generation,
            leases,
        );
        expected.device_bindings.clone_from(&key.device_bindings);
        if key.bindings != expected.bindings {
            return Err(JointError::Lease);
        }
        if key != &expected {
            return Err(JointError::Geometry);
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn validate_device_bindings(
        key: &JointCaptureKey,
        device_bindings: &[u64],
    ) -> Result<(), JointError> {
        if device_bindings.is_empty()
            || device_bindings.contains(&0)
            || key.device_bindings != device_bindings
        {
            return Err(JointError::Lease);
        }
        Ok(())
    }

    /// Serialize the immutable cold plan image (header + command records) into
    /// exact little-endian device bytes for the `t.plan` arena subrange.
    pub(crate) fn encode_plan_image(&self, invocation: JointInvocation) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(self.cold_plan_bytes() as usize);
        bytes.extend_from_slice(&self.header(invocation).to_le_bytes());
        for &cmd in &self.device_commands {
            bytes.extend_from_slice(&cmd.to_le_bytes());
        }
        bytes
    }

    #[cfg(test)]
    pub(crate) fn max_bitz_rounds(&self) -> usize {
        self.max_bitz_rounds
    }
}

/// Cold/warm graph cache keyed strictly by [`JointCaptureKey`].
/// Reuses across invocations with distinct `proof_generation` / `cut_id` and
/// invalidates whenever `layout_generation` or any structural field changes.
#[derive(Debug, Default)]
pub(crate) struct GraphCache {
    cached_key: Option<JointCaptureKey>,
    #[cfg(feature = "cuda")]
    cached_exec: Option<CapturedGraph>,
    #[cfg(test)]
    captures: usize,
    #[cfg(test)]
    reuses: usize,
    last_generation: Option<u64>,
}

impl GraphCache {
    #[cfg(feature = "cuda")]
    pub(crate) fn cached_exec_mut(&mut self) -> Option<&mut CapturedGraph> {
        self.cached_exec.as_mut()
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn store_exec(&mut self, exec: CapturedGraph) {
        self.cached_exec = Some(exec);
    }
    /// Validate invocation, bindings, and structural capture key against `plan`,
    /// then run `upload` to stage the cold plan image only on cache misses and
    /// measure observed H2D/D2H transfers via [`DeviceTelemetry`].
    pub(crate) fn prepare_with_upload(
        &mut self,
        key: JointCaptureKey,
        plan: &JointPlan,
        invocation: JointInvocation,
        leases: &[LeaseRange],
        upload: impl FnOnce(bool, &[u8]) -> Result<u64, JointError>,
    ) -> Result<(bool, TransferCounters), JointError> {
        invocation.validate(key.layout_generation, leases)?;
        plan.validate_capture_key(&key, leases)?;
        if self
            .last_generation
            .is_some_and(|prev| invocation.proof_generation <= prev)
        {
            return Err(JointError::Generation);
        }
        let reused = self.cached_key.as_ref() == Some(&key);
        let before = DeviceTelemetry::local();
        let uploaded_bytes = if reused {
            upload(true, &[])?
        } else {
            let image = plan.encode_plan_image(invocation);
            upload(false, &image)?
        };
        let delta = DeviceTelemetry::local().since(before);
        let observed_h2d = delta.h2d_bytes.max(uploaded_bytes);
        let counters = if reused {
            TransferCounters {
                cold_h2d_bytes: 0,
                warm_h2d_bytes: observed_h2d,
                intermediate_d2h_bytes: delta.d2h_bytes,
                non_proof_d2h_bytes: delta.d2h_bytes,
                proof_drain_bytes: 0,
                receipt_drain_bytes: 0,
            }
        } else {
            TransferCounters {
                cold_h2d_bytes: observed_h2d,
                warm_h2d_bytes: 0,
                intermediate_d2h_bytes: delta.d2h_bytes,
                non_proof_d2h_bytes: delta.d2h_bytes,
                proof_drain_bytes: 0,
                receipt_drain_bytes: 0,
            }
        };
        if (reused && counters.warm_h2d_bytes != 0) || counters.intermediate_d2h_bytes != 0 {
            return Err(JointError::Order);
        }
        if reused {
            #[cfg(test)]
            {
                self.reuses += 1;
            }
        } else {
            #[cfg(feature = "cuda")]
            {
                self.cached_exec = None;
            }
            #[cfg(test)]
            {
                self.captures += 1;
            }
            self.cached_key = Some(key);
        }
        self.last_generation = Some(invocation.proof_generation);
        Ok((reused, counters))
    }

    #[cfg(test)]
    pub(crate) fn prepare(
        &mut self,
        key: JointCaptureKey,
        plan: &JointPlan,
        invocation: JointInvocation,
        leases: &[LeaseRange],
    ) -> Result<(bool, TransferCounters), JointError> {
        self.prepare_with_upload(key, plan, invocation, leases, |reused, image| {
            Ok(if reused { 0 } else { image.len() as u64 })
        })
    }

    #[cfg(test)]
    pub(crate) fn captures(&self) -> usize {
        self.captures
    }

    #[cfg(test)]
    pub(crate) fn reuses(&self) -> usize {
        self.reuses
    }
}
