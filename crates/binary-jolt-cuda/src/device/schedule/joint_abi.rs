//! Private joint-input ABI binding a checked cut plan, stable device views,
//! exclusive resident writer, failure latch, proof generation, and continuation
//! handles on one [`ProofContext`], reusing [`CaptureKey`] and [`Manifest`] for
//! structural graph identity.

use binary_jolt_arith::ROW_WORDS;
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_verifier::advice::AdviceRegion;
use binary_jolt_verifier::continuation::Role;
use binary_jolt_verifier::HashSuite;
use thiserror::Error;

use crate::device::budget::{
    advice_slot_bytes, snapshot_slot_bytes, CaptureKey, GraphBudget, Joint, Manifest, Submission,
    WORKER_AUTH_BYTES,
};
use crate::device::ProofContext;

/// Monotonic non-zero proof generation bound outside structural capture keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ProofGeneration(pub u64);

/// One arena-relative byte lease verified against the context's planned arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LeaseBounds {
    pub owner: &'static str,
    pub offset: u64,
    pub bytes: u64,
}

impl LeaseBounds {
    pub(crate) fn end(self) -> Option<u64> {
        self.offset.checked_add(self.bytes)
    }

    pub(crate) fn overlaps(self, other: Self) -> bool {
        let (Some(a_end), Some(b_end)) = (self.end(), other.end()) else {
            return true;
        };
        self.offset < b_end && other.offset < a_end
    }
}

/// Checked cut plan identity shared by replay and joint tick execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlanBinding {
    pub layout_generation: u64,
    pub suite: HashSuite,
    pub program_digest: [u8; 32],
    pub key_digest: [u8; 32],
    pub role: Role,
    pub log_t: u32,
    pub committed_sheets: u32,
    pub final_pc: u64,
    pub snapshot_in_log_words: Option<u8>,
    pub snapshot_out_log_words: Option<u8>,
}

impl PlanBinding {
    pub(crate) fn min_committed_row_bytes(self) -> Option<u64> {
        let rows = 1u64
            .checked_shl(self.log_t)?
            .checked_mul(u64::from(self.committed_sheets))?;
        rows.checked_mul((ROW_WORDS * size_of::<u64>()) as u64)
    }

    pub(crate) fn min_expanded_word_bytes(self) -> Option<u64> {
        1u64.checked_shl(self.log_t)?.checked_mul(8)
    }

    pub(crate) fn min_bytecode_index_bytes(self) -> Option<u64> {
        1u64.checked_shl(self.log_t)?.checked_mul(4)
    }
}

/// Stable device views exposed by Stage A preparation to downstream joint tick stages.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct StableViews {
    pub committed_rows: LeaseBounds,
    pub expanded_words: [LeaseBounds; TraceLayout::TRACE_WORDS],
    pub bytecode_indices: LeaseBounds,
    pub compact_m: Option<LeaseBounds>,
    pub raw_m: Option<LeaseBounds>,
    pub wide_x: Option<LeaseBounds>,
    pub x_ports: Option<LeaseBounds>,
}

/// Exclusive proof writer and device failure latch for one active generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ResidentWriter {
    pub generation: ProofGeneration,
    pub output: LeaseBounds,
    pub failure_latch: LeaseBounds,
    pub active: bool,
}

/// Continuation slot leases and verified slot shapes bound to the cut role.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContinuationHandles {
    pub role: Role,
    pub advice: Option<(AdviceRegion, LeaseBounds)>,
    pub snapshot_in: Option<(u8, LeaseBounds)>,
    pub snapshot_out: Option<(u8, LeaseBounds)>,
    pub worker_auth_bytes: u64,
}

/// Schedule-specific structural fields merged with [`JointInputAbi`] bindings to
/// build the existing [`CaptureKey`] / [`Manifest`] without a parallel key type.
#[derive(Clone, Debug)]
pub(crate) struct CaptureTopology {
    pub route: u32,
    pub parameters: [u8; 32],
    pub version: u32,
    pub launch_abi: u32,
    pub schedule_digest: [u8; 32],
    pub slots: Vec<u8>,
    pub levels: Vec<(u32, u32)>,
    pub presence: u64,
    pub slices: Vec<u64>,
    pub ticks: Vec<u64>,
    pub degrees: Vec<u32>,
    pub joint: Option<(Joint, Vec<u16>)>,
    pub budget: GraphBudget,
    pub api_calls: usize,
    pub submissions: Vec<Submission>,
}

#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum JointAbiError {
    #[error("invalid or stale proof generation {0}")]
    Generation(u64),
    #[error("resident writer is inactive or bound to another generation")]
    WriterOwnership,
    #[error("lease {owner} ({offset}..+{bytes}) is empty, unaligned, undersized, or exceeds arena {capacity}")]
    LeaseOutOfBounds {
        owner: &'static str,
        offset: u64,
        bytes: u64,
        capacity: u64,
    },
    #[error("leases {first} and {second} overlap in the proof arena")]
    LeaseOverlap {
        first: &'static str,
        second: &'static str,
    },
    #[error("continuation handles disagree with cut role, slot sizing, or worker auth width")]
    ContinuationMismatch,
    #[error("foreign proof context or invalid plan geometry")]
    ForeignContext,
    #[error("capture manifest failed canonical graph or Joint::windows validation")]
    InvalidManifest,
}

/// Checked private ABI handed from Stage A resident preparation to joint tick capture.
#[derive(Debug)]
pub(crate) struct JointInputAbi {
    context: ProofContext,
    plan: PlanBinding,
    generation: ProofGeneration,
    views: StableViews,
    writer: ResidentWriter,
    continuation: Option<ContinuationHandles>,
}

impl JointInputAbi {
    pub(crate) fn bind(
        context: ProofContext,
        plan: PlanBinding,
        generation: ProofGeneration,
        views: &StableViews,
        writer: ResidentWriter,
        continuation: Option<ContinuationHandles>,
    ) -> Result<Self, JointAbiError> {
        if generation.0 == 0 {
            return Err(JointAbiError::Generation(0));
        }
        if !writer.active || writer.generation != generation {
            return Err(JointAbiError::WriterOwnership);
        }
        if plan.committed_sheets == 0
            || !plan.committed_sheets.is_power_of_two()
            || plan.log_t == 0
            || plan.log_t > 26
        {
            return Err(JointAbiError::ForeignContext);
        }
        let min_rows = plan
            .min_committed_row_bytes()
            .ok_or(JointAbiError::ForeignContext)?;
        let min_expanded = plan
            .min_expanded_word_bytes()
            .ok_or(JointAbiError::ForeignContext)?;
        let min_indices = plan
            .min_bytecode_index_bytes()
            .ok_or(JointAbiError::ForeignContext)?;

        let capacity = context.device().plan.bytes();
        let check_lease = |lease: LeaseBounds, min_bytes: u64| -> Result<(), JointAbiError> {
            let end = lease.end().ok_or(JointAbiError::LeaseOutOfBounds {
                owner: lease.owner,
                offset: lease.offset,
                bytes: lease.bytes,
                capacity,
            })?;
            if lease.bytes == 0
                || lease.bytes < min_bytes
                || !lease.offset.is_multiple_of(8)
                || end > capacity
            {
                return Err(JointAbiError::LeaseOutOfBounds {
                    owner: lease.owner,
                    offset: lease.offset,
                    bytes: lease.bytes,
                    capacity,
                });
            }
            Ok(())
        };

        let mut live = vec![
            (views.committed_rows, min_rows),
            (views.bytecode_indices, min_indices),
            (writer.output, 8),
            (writer.failure_latch, 4),
        ];
        for word_lease in views.expanded_words {
            live.push((word_lease, min_expanded));
        }
        for optional in [views.compact_m, views.raw_m, views.wide_x, views.x_ports]
            .into_iter()
            .flatten()
        {
            live.push((optional, 8));
        }
        if plan.role != Role::Single && continuation.is_none() {
            return Err(JointAbiError::ContinuationMismatch);
        }
        if plan.role.has_input() != plan.snapshot_in_log_words.is_some()
            || plan.role.has_output() != plan.snapshot_out_log_words.is_some()
        {
            return Err(JointAbiError::ContinuationMismatch);
        }
        if let Some(cont) = continuation {
            if cont.role != plan.role
                || cont.role.has_input() != cont.snapshot_in.is_some()
                || cont.role.has_output() != cont.snapshot_out.is_some()
                || cont.snapshot_in.map(|(n, _)| n) != plan.snapshot_in_log_words
                || cont.snapshot_out.map(|(n, _)| n) != plan.snapshot_out_log_words
                || (cont.role.has_input() && cont.advice.is_some())
                || (cont.role.has_input() && cont.worker_auth_bytes != WORKER_AUTH_BYTES)
                || (!cont.role.has_input() && cont.worker_auth_bytes != 0)
            {
                return Err(JointAbiError::ContinuationMismatch);
            }
            if let Some((region, lease)) = cont.advice {
                let min_advice =
                    advice_slot_bytes(region).map_err(|_| JointAbiError::ContinuationMismatch)?;
                live.push((lease, min_advice));
            }
            if let Some((expected_log_words, (_, lease))) =
                plan.snapshot_in_log_words.zip(cont.snapshot_in)
            {
                let min_snap = snapshot_slot_bytes(expected_log_words)
                    .map_err(|_| JointAbiError::ContinuationMismatch)?;
                live.push((lease, min_snap));
            }
            if let Some((expected_log_words, (_, lease))) =
                plan.snapshot_out_log_words.zip(cont.snapshot_out)
            {
                let min_snap = snapshot_slot_bytes(expected_log_words)
                    .map_err(|_| JointAbiError::ContinuationMismatch)?;
                live.push((lease, min_snap));
            }
        }
        for &(lease, min_bytes) in &live {
            check_lease(lease, min_bytes)?;
        }
        for (i, &(a, _)) in live.iter().enumerate() {
            for &(b, _) in &live[i + 1..] {
                if a.overlaps(b) {
                    return Err(JointAbiError::LeaseOverlap {
                        first: a.owner,
                        second: b.owner,
                    });
                }
            }
        }
        Ok(Self {
            context,
            plan,
            generation,
            views: *views,
            writer,
            continuation,
        })
    }

    pub(crate) fn verify_context(&self, other: &ProofContext) -> Result<(), JointAbiError> {
        if !self.context.same_context(other) {
            return Err(JointAbiError::ForeignContext);
        }
        Ok(())
    }

    pub(crate) fn generation(&self) -> ProofGeneration {
        self.generation
    }

    pub(crate) fn plan(&self) -> PlanBinding {
        self.plan
    }

    #[cfg(all(test, feature = "test-utils", not(feature = "cuda")))]
    pub(crate) fn views(&self) -> StableViews {
        self.views
    }

    pub(crate) fn writer(&self) -> ResidentWriter {
        self.writer
    }

    pub(crate) fn continuation(&self) -> Option<ContinuationHandles> {
        self.continuation
    }

    /// Builds the expected [`Manifest`] from `self` and `topology`, deriving
    /// [`CaptureKey::windows`] canonically from [`Joint::windows`] and excluding
    /// [`ProofGeneration`] so joint graph capture reuses across compatible generations.
    pub(crate) fn expected_manifest(
        &self,
        topology: &CaptureTopology,
    ) -> Result<Manifest, JointAbiError> {
        let windows = match &topology.joint {
            Some((joint, hosted)) => {
                if joint.role != self.plan.role {
                    return Err(JointAbiError::InvalidManifest);
                }
                Some(
                    joint
                        .windows(hosted)
                        .map_err(|_| JointAbiError::InvalidManifest)?,
                )
            }
            None => None,
        };
        let base_addr = self.context.device().arena.addr() as u64;
        let mut bindings = vec![
            (
                base_addr.saturating_add(self.views.committed_rows.offset),
                self.views.committed_rows.bytes,
            ),
            (
                base_addr.saturating_add(self.views.bytecode_indices.offset),
                self.views.bytecode_indices.bytes,
            ),
            (
                base_addr.saturating_add(self.writer.output.offset),
                self.writer.output.bytes,
            ),
            (
                base_addr.saturating_add(self.writer.failure_latch.offset),
                self.writer.failure_latch.bytes,
            ),
        ];
        for word_lease in self.views.expanded_words {
            bindings.push((
                base_addr.saturating_add(word_lease.offset),
                word_lease.bytes,
            ));
        }
        for lease in [
            self.views.compact_m,
            self.views.raw_m,
            self.views.wide_x,
            self.views.x_ports,
        ]
        .into_iter()
        .flatten()
        {
            bindings.push((base_addr.saturating_add(lease.offset), lease.bytes));
        }
        if let Some(cont) = self.continuation {
            for lease in [
                cont.advice.map(|(_, l)| l),
                cont.snapshot_in.map(|(_, l)| l),
                cont.snapshot_out.map(|(_, l)| l),
            ]
            .into_iter()
            .flatten()
            {
                bindings.push((base_addr.saturating_add(lease.offset), lease.bytes));
            }
        }
        let key = CaptureKey {
            device: self.context.device().ordinal as u32,
            context: self.context.device().compute.addr(),
            program: self.plan.program_digest,
            key: self.plan.key_digest,
            suite: self.plan.suite,
            route: topology.route,
            parameters: topology.parameters,
            version: topology.version,
            launch_abi: topology.launch_abi,
            layout_generation: self.plan.layout_generation,
            schedule: topology.schedule_digest,
            bindings,
            slots: topology.slots.clone(),
            levels: topology.levels.clone(),
            presence: topology.presence,
            slices: topology.slices.clone(),
            ticks: topology.ticks.clone(),
            degrees: topology.degrees.clone(),
            windows,
        };
        Ok(Manifest {
            key,
            submissions: topology.submissions.clone(),
        })
    }

    /// Builds the expected [`Manifest`] and verifies an observed `actual`
    /// [`Manifest`] against it via [`Manifest::verify`], detecting any
    /// divergence in bindings, `Joint::windows`, submissions, edges, or budget.
    pub(crate) fn verify_manifest(
        &self,
        expected_topology: &CaptureTopology,
        actual: &Manifest,
    ) -> Result<Manifest, JointAbiError> {
        let expected = self.expected_manifest(expected_topology)?;
        let joint_ref = expected_topology
            .joint
            .as_ref()
            .map(|(joint, hosted)| (*joint, hosted.as_slice()));
        let _totals = expected
            .verify(
                actual,
                expected_topology.budget,
                expected_topology.api_calls,
                joint_ref,
            )
            .map_err(|_| JointAbiError::InvalidManifest)?;
        Ok(expected)
    }
}
