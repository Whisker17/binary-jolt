//! Stage A reservation, frozen replay input adapter, and scoped resident row
//! leases on [`CudaSession`](crate::CudaSession) without host witness fallback.

use std::ffi::c_void;
use std::ptr;
use std::sync::Arc;

use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::ROW_WORDS;
use binary_jolt_isa::{BigintOperation, PortCall};
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_prover::prover::{BoundSourcePayload, SourceTicket, SourceTicketBinding};
use binary_jolt_prover::state::ProofScope;
use binary_jolt_verifier::advice::AdviceRegion;
use binary_jolt_verifier::bitz::piop::BIGINT_CLASSES;
use binary_jolt_verifier::continuation::Role;
use binary_jolt_verifier::preprocessing::VerifierPreprocessing;
use binary_jolt_verifier::program::Program;
use binary_jolt_verifier::statement::check_final_pc;
use binary_jolt_verifier::whir::WhirBits;
use jolt_field::F128;
use thiserror::Error;

use super::m_records::{MScatterPlan, RawReaderMask, EMPTY_M_REPLAY_MODE, M_STATUS_WORDS};
use super::merge::{MergePlanError, NativeSuffix, PlacementMergePlan, WordSegment};
use super::x_ingress::{
    PackReplayArgs, ReplayBigintStream, XIngressPlan, X_EVENT_WORDS, X_FAILURE_BIT,
    X_PORT_SIDE_WORDS,
};
use super::ReplayError;
use crate::device::budget::{
    admit_mixed_stream_cut, advice_slot_bytes, check_rule49_fit, snapshot_slot_bytes,
    ContinuationPlanError, Manifest, MixedCut, Refusal, Rule49Bounds, MAX_CHECKPOINTS_PER_CUT,
    MAX_SOURCE_COPY_NODES, WARM_CONTROL_CAP_BYTES, X_WARM_CONTROL_SHARE_BYTES,
};
use crate::device::ffi::{
    binary_jolt_device_trace_expand, binary_jolt_merge_words_launch, binary_jolt_x_ingress_launch,
    binary_jolt_x_pack_replay_launch, binary_jolt_z_replay_scatter, cuda_stream_wait_event, Handle,
    Status, SUCCESS,
};
use crate::device::schedule::joint_abi::{
    CaptureTopology, ContinuationHandles, JointAbiError, JointInputAbi, LeaseBounds, PlanBinding,
    ProofGeneration, ResidentWriter, StableViews,
};
use crate::device::schedule::ram::ports::history::HistoryIdentity;
use crate::device::schedule::ram::ports::indexed::replay::{ReplayLayout, ReplayTargets, Replayed};
use crate::device::schedule::ram::ports::indexed::source::{
    Fragments, PatchTables, ReplayChecks, ReplayTrace, Slab, SourceRanges, SourceTables,
};
use crate::device::schedule::ram::ports::indexed::{FamilyHistory, IncomingImage};
use crate::device::schedule::ram::RamTrace;
use crate::device::schedule::{PreparedSchedule, ScheduleError};
use crate::device::whir::{rows_offset, ClaimedRows, FoldedWhirError, RowsClaim};
use crate::device::{DeviceTable, GpuError, ProofContext, TableId};

/// Frozen boundary stride (`34` u64 words per checkpoint in `expand.cu`,
/// `40` u64 words per `binary_fragment::Boundary`).
pub const FROZEN_BOUNDARY_WORDS: usize = 34;
pub const FRAGMENT_BOUNDARY_WORDS: usize = 40;
const DEVICE_TRACE_M_MODE: u64 = 1 << 16;
const DEVICE_TRACE_Z_MODE: u64 = 1 << 17;

/// Control packet matching `z_history::ReplayScatterControl` in `replay_scatter.cuh`.
#[repr(C)]
struct ReplayScatterControl {
    lowest_address: u64,
    address_bits: u64,
    mode: u64,
    words: [u64; 6],
}

const _: () = assert!(size_of::<ReplayScatterControl>() == 72);

#[derive(Debug, Error)]
pub enum PreparationError {
    #[error(transparent)]
    Fit(#[from] Refusal),
    #[error(transparent)]
    Continuation(#[from] ContinuationPlanError),
    #[error(transparent)]
    Whir(#[from] FoldedWhirError),
    #[error(transparent)]
    Abi(#[from] JointAbiError),
    #[error(transparent)]
    Replay(#[from] ReplayError),
    #[error(transparent)]
    Merge(#[from] MergePlanError),
    #[error(transparent)]
    Schedule(#[from] ScheduleError),
    #[error(transparent)]
    Gpu(#[from] GpuError),
    #[error("control or source envelope exceeded: {reason}")]
    Envelope { reason: &'static str },
    #[error("Stage A finished without completing indexed replay on device")]
    UnpreparedRows,
    #[error("resident source ticket or replay identity did not match this CUDA session")]
    ForeignTicket,
}

/// Frozen device replay input adapter carrying boundary words, producer ready
/// events, absolute cursors, and device source leases wired into the RAM replay's indexed
/// [`SourceTables`] / [`Scatter`] / [`ReplayCompletion`] interfaces.
pub struct ReplayInputAdapter {
    pub source_copy_nodes: usize,
    pub warm_control_bytes: u64,
    pub x_control_bytes: u64,
    pub ranges: SourceRanges,
    pub boundaries: DeviceTable<u64>,
    pub producer_events: Vec<usize>,
    pub tape: (u64, Option<DeviceTable<u64>>),
    pub overflow: (u64, Option<DeviceTable<u64>>),
    pub ports: (u64, Option<DeviceTable<u64>>),
    pub posts: (u64, Option<DeviceTable<u64>>),
    pub prefixes: DeviceTable<u32>,
    pub incoming: IncomingImage,
    pub common_replay_mode: u64,
    pub m_plan: Option<MScatterPlan>,
    pub x_plan: Option<XIngressPlan>,
    pub merge_plan: Option<PlacementMergePlan>,
}

impl ReplayInputAdapter {
    pub fn validate(&self, ctx: &ProofContext, log_t: u32) -> Result<Fragments, PreparationError> {
        let fragments = Fragments::new(self.ranges.rows.clone(), log_t)?;
        let checkpoints = fragments.checkpoints();
        if checkpoints == 0 || checkpoints > MAX_CHECKPOINTS_PER_CUT {
            return Err(PreparationError::Envelope {
                reason: "checkpoint count outside 1..=65,539",
            });
        }
        if !ctx.same_context(&self.boundaries.ctx)
            || self.boundaries.len() < checkpoints * FROZEN_BOUNDARY_WORDS
        {
            return Err(PreparationError::Envelope {
                reason: "frozen boundary slab missing, foreign, or undersized",
            });
        }
        if self.producer_events.contains(&0) {
            return Err(PreparationError::Envelope {
                reason: "producer ready event handle must be non-null",
            });
        }
        if self.source_copy_nodes > MAX_SOURCE_COPY_NODES {
            return Err(PreparationError::Envelope {
                reason: "source copy graph exceeds 6-node ceiling",
            });
        }
        if self.warm_control_bytes > WARM_CONTROL_CAP_BYTES {
            return Err(PreparationError::Envelope {
                reason: "warm control exceeds 65,536 B cap",
            });
        }
        let x_bytes = self
            .x_plan
            .as_ref()
            .map_or(self.x_control_bytes, XIngressPlan::warm_control_bytes);
        if x_bytes > X_WARM_CONTROL_SHARE_BYTES || x_bytes > self.warm_control_bytes {
            return Err(PreparationError::Envelope {
                reason: "X warm control exceeds 4,096 B share or total warm control",
            });
        }
        if let Some(m) = &self.m_plan {
            if m.raw_bytes() > 0 && !m.raw_readers().emits_raw() {
                return Err(PreparationError::Envelope {
                    reason: "Raw M bytes allocated without an active Raw reader",
                });
            }
            if m.grid_count() == 0 && (self.common_replay_mode & EMPTY_M_REPLAY_MODE) == 0 {
                return Err(PreparationError::Envelope {
                    reason: "empty-M cut must arm EMPTY_M_REPLAY_MODE in common replay",
                });
            }
        }
        Ok(fragments)
    }

    pub fn as_source_tables(&self) -> SourceTables<'_> {
        SourceTables {
            tape: Slab {
                first: self.tape.0,
                words: self.tape.1.as_ref(),
            },
            overflow: Slab {
                first: self.overflow.0,
                words: self.overflow.1.as_ref(),
            },
            ports: Slab {
                first: self.ports.0,
                words: self.ports.1.as_ref(),
            },
            posts: Slab {
                first: self.posts.0,
                words: self.posts.1.as_ref(),
            },
            prefixes: &self.prefixes,
        }
    }

    pub fn raw_m_bytes(&self) -> u64 {
        self.m_plan.as_ref().map_or(0, MScatterPlan::raw_bytes)
    }
}

/// Device buffers for the three-phase compact M scatter with separate Raw M overflow
/// alias; operands (`indices`, `rs1`, `rs2`, `rd_pre`, `inc`) are derived
/// directly from the retained replay tables via [`TraceLayout`], and errors
/// propagate to Stage A's shared replay-receipt failure latch.
pub struct MStageBuffers {
    pub class_table: DeviceTable<u8>,
    pub slab: DeviceTable<u8>,
    pub raw_alias: Option<DeviceTable<u64>>,
    pub tiles: DeviceTable<u64>,
    pub status: DeviceTable<u64>,
}

/// Device scratch and destination buffers for `cuda.x.ingress`; X events and
/// live counts are derived directly from `Replayed`'s `FamilyHistory::Bigint`
/// tables on device with `cycle < active_rows` enforcement.
pub struct XStageBuffers {
    pub events_scratch: DeviceTable<u64>,
    pub wide_slab: DeviceTable<u8>,
    pub port_side: DeviceTable<u64>,
    pub tile_counts: DeviceTable<u32>,
}

/// Reserved exclusive device tables for continuation slots retained until
/// [`ResidentRowLease`] drops.
pub struct ContinuationTables {
    pub role: Role,
    pub advice: Option<(AdviceRegion, DeviceTable<u8>)>,
    pub snapshot_in: Option<(u8, DeviceTable<u8>)>,
    pub snapshot_out: Option<(u8, DeviceTable<u8>)>,
    pub worker_auth_bytes: u64,
}

/// Device buffers for the unified single-store destination word merge. The
/// destination is bound directly to WHIR's claimed `"committed rows"` region,
/// and descriptor contents are uploaded from the validated [`PlacementMergePlan`].
pub struct MergeStageBuffers {
    pub segments: DeviceTable<WordSegment>,
    pub group_offsets: DeviceTable<u32>,
    pub native_rows: Option<DeviceTable<[u64; 4]>>,
    pub family_words: Option<DeviceTable<u64>>,
}

/// Mandatory mixed-stream device fit admission context naming the exact cut being
/// prepared so Stage A validates the full stream peak and matches the cut to
/// this reservation's plan and counts.
pub struct MixedStreamAdmission {
    pub preprocessing: Arc<VerifierPreprocessing<WhirBits>>,
    pub cuts: Vec<MixedCut>,
    pub cut_index: usize,
}

/// Production device-resident replay inputs executed directly by Stage A
/// (`ReplayTrace::resident` -> `StageAReservation::run_indexed_replay`) without
/// host witness rows or a conflicting pre-existing `ExpandedTrace` WHIR claim.
pub struct ResidentReplayInputs {
    pub layout: Arc<ReplayLayout>,
    pub proof: ProofScope,
    pub cut: u64,
    pub statement_digest: [u8; 32],
    pub descriptor_digest: [u8; 32],
    pub incoming_digest: [u8; 32],
    pub lowest_address: u64,
    pub address_bits: u32,
    pub ram: RamTrace,
    pub index: DeviceTable<u32>,
    pub words: Vec<DeviceTable<u64>>,
    pub original: DeviceTable<u64>,
    pub text: DeviceTable<u64>,
    pub pad_index: u64,
    pub pad_fall: u64,
    pub pos_start: u32,
    pub patches: Option<(DeviceTable<u64>, DeviceTable<u64>)>,
}

/// Resident arena table specification for [`ReplayInputAdapter`].
pub struct ResidentAdapterSpec {
    pub source_copy_nodes: usize,
    pub warm_control_bytes: u64,
    pub x_control_bytes: u64,
    pub ranges: SourceRanges,
    pub boundaries: TableId<u64>,
    pub boundary_words: usize,
    pub producer_events: Vec<usize>,
    pub tape: (u64, Option<(TableId<u64>, usize)>),
    pub overflow: (u64, Option<(TableId<u64>, usize)>),
    pub ports: (u64, Option<(TableId<u64>, usize)>),
    pub posts: (u64, Option<(TableId<u64>, usize)>),
    pub prefixes: TableId<u32>,
    pub prefix_entries: usize,
    pub incoming_table: TableId<F128>,
    pub incoming_len: usize,
    pub incoming_words: usize,
    pub common_replay_mode: u64,
    pub m_plan: Option<MScatterPlan>,
    pub x_plan: Option<XIngressPlan>,
    pub merge_plan: Option<PlacementMergePlan>,
}

/// Resident arena table specification for [`ResidentReplayInputs`] without host
/// witness arrays (constructs [`RamTrace`] directly from a device arena table).
pub struct ResidentReplaySpec {
    pub layout: Arc<ReplayLayout>,
    pub proof: ProofScope,
    pub cut: u64,
    pub statement_digest: [u8; 32],
    pub descriptor_digest: [u8; 32],
    pub incoming_digest: [u8; 32],
    pub lowest_address: u64,
    pub address_bits: u32,
    pub ram: TableId<F128>,
    pub index: TableId<u32>,
    pub words: Vec<TableId<u64>>,
    pub original: TableId<u64>,
    pub text: TableId<u64>,
    pub text_words: usize,
    pub pad_index: u64,
    pub pad_fall: u64,
    pub pos_start: u32,
    pub patches: Option<(TableId<u64>, usize, TableId<u64>, usize)>,
}

/// Resident arena table specification for [`MStageBuffers`].
pub struct ResidentMSpec {
    pub class_table: TableId<u8>,
    pub class_table_len: usize,
    pub slab: TableId<u8>,
    pub raw_alias: Option<(TableId<u64>, usize)>,
    pub tiles: TableId<u64>,
    pub status: TableId<u64>,
}

/// Resident arena table specification for [`XStageBuffers`].
pub struct ResidentXSpec {
    pub events_scratch: TableId<u64>,
    pub wide_slab: TableId<u8>,
    pub port_side: TableId<u64>,
    pub tile_counts: TableId<u32>,
}

/// Resident arena table specification for [`MergeStageBuffers`].
pub struct ResidentMergeSpec {
    pub segments: TableId<WordSegment>,
    pub group_offsets: TableId<u32>,
    pub native_rows: Option<(TableId<[u64; 4]>, usize)>,
    pub family_words: Option<(TableId<u64>, usize)>,
}

/// Resident arena table specification for [`ContinuationHandles`].
pub struct ResidentContinuationSpec {
    pub role: Role,
    pub advice: Option<(AdviceRegion, TableId<u8>)>,
    pub snapshot_in: Option<(u8, TableId<u8>)>,
    pub snapshot_out: Option<(u8, TableId<u8>)>,
    pub worker_auth_bytes: u64,
}

/// Complete public specification to construct a [`ResidentSourceTicket`]
/// directly from resident device arena tables without host witness arrays or
/// crate-private reservation APIs.
pub struct ResidentSourceSpec {
    pub plan: PlanBinding,
    pub bounds: Rule49Bounds,
    pub mixed_stream: MixedStreamAdmission,
    pub adapter: ResidentAdapterSpec,
    pub writer_output: TableId<u64>,
    pub writer_output_bytes: u64,
    pub continuation: Option<ResidentContinuationSpec>,
    pub raw_readers: RawReaderMask,
    pub replay: ResidentReplaySpec,
    pub m: Option<ResidentMSpec>,
    pub x: Option<ResidentXSpec>,
    pub merge: Option<ResidentMergeSpec>,
}

/// Non-cloneable ticket payload carried inside `binary_jolt_prover::prover::SourceTicket`.
/// Manifest storage bindings (`committed_rows`, `expanded_words`, `bytecode_indices`,
/// M/X outputs, `writer_output`, `continuation`, and `failure_latch`) are all
/// exclusively reserved and retained through [`ResidentRowLease`] drop.
pub struct ResidentSourceTicket {
    pub plan: PlanBinding,
    pub bounds: Rule49Bounds,
    pub mixed_stream: MixedStreamAdmission,
    pub adapter: ReplayInputAdapter,
    pub writer_output: DeviceTable<u64>,
    pub continuation: Option<ContinuationTables>,
    pub raw_readers: RawReaderMask,
    pub replay: ResidentReplayInputs,
    pub m_buffers: Option<MStageBuffers>,
    pub x_buffers: Option<XStageBuffers>,
    pub merge_buffers: Option<MergeStageBuffers>,
}

impl ResidentSourceTicket {
    /// Constructs a production [`ResidentSourceTicket`] directly on `ctx` from
    /// resident arena [`TableId`]s, exclusively reserving all replay, writer,
    /// continuation, M, X, and merge tables without host witness arrays.
    pub fn from_resident(
        ctx: &ProofContext,
        spec: ResidentSourceSpec,
    ) -> Result<Self, PreparationError> {
        let cycles = 1usize
            .checked_shl(spec.plan.log_t)
            .ok_or(Refusal::Overflow)?;
        if spec.writer_output_bytes < 8 || !spec.writer_output_bytes.is_multiple_of(8) {
            return Err(PreparationError::Envelope {
                reason: "writer_output_bytes must be a positive multiple of 8",
            });
        }
        let writer_words =
            usize::try_from(spec.writer_output_bytes / 8).map_err(|_| Refusal::Overflow)?;
        let reserve_opt = |pair: (u64, Option<(TableId<u64>, usize)>)| -> Result<(u64, Option<DeviceTable<u64>>), PreparationError> {
            let tbl = match pair.1 {
                Some((id, len)) => Some(ctx.reserve(id, len)?),
                None => None,
            };
            Ok((pair.0, tbl))
        };
        let incoming_tbl = ctx.reserve(spec.adapter.incoming_table, spec.adapter.incoming_len)?;
        let incoming = IncomingImage::new(incoming_tbl, spec.adapter.incoming_words)?;
        let adapter = ReplayInputAdapter {
            source_copy_nodes: spec.adapter.source_copy_nodes,
            warm_control_bytes: spec.adapter.warm_control_bytes,
            x_control_bytes: spec.adapter.x_control_bytes,
            ranges: spec.adapter.ranges,
            boundaries: ctx.reserve(spec.adapter.boundaries, spec.adapter.boundary_words)?,
            producer_events: spec.adapter.producer_events,
            tape: reserve_opt(spec.adapter.tape)?,
            overflow: reserve_opt(spec.adapter.overflow)?,
            ports: reserve_opt(spec.adapter.ports)?,
            posts: reserve_opt(spec.adapter.posts)?,
            prefixes: ctx.reserve(spec.adapter.prefixes, spec.adapter.prefix_entries)?,
            incoming,
            common_replay_mode: spec.adapter.common_replay_mode,
            m_plan: spec.adapter.m_plan,
            x_plan: spec.adapter.x_plan,
            merge_plan: spec.adapter.merge_plan,
        };
        let writer_output = ctx.reserve(spec.writer_output, writer_words)?;
        let continuation = match spec.continuation {
            Some(c) => {
                if c.snapshot_in.map(|(n, _)| n) != spec.plan.snapshot_in_log_words
                    || c.snapshot_out.map(|(n, _)| n) != spec.plan.snapshot_out_log_words
                {
                    return Err(PreparationError::Abi(JointAbiError::ContinuationMismatch));
                }
                let advice = match c.advice {
                    Some((region, id)) => {
                        let bytes = usize::try_from(advice_slot_bytes(region)?)
                            .map_err(|_| Refusal::Overflow)?;
                        Some((region, ctx.reserve(id, bytes)?))
                    }
                    None => None,
                };
                let snapshot_in = match c.snapshot_in {
                    Some((log_words, id)) => {
                        let bytes = usize::try_from(snapshot_slot_bytes(log_words)?)
                            .map_err(|_| Refusal::Overflow)?;
                        Some((log_words, ctx.reserve(id, bytes)?))
                    }
                    None => None,
                };
                let snapshot_out = match c.snapshot_out {
                    Some((log_words, id)) => {
                        let bytes = usize::try_from(snapshot_slot_bytes(log_words)?)
                            .map_err(|_| Refusal::Overflow)?;
                        Some((log_words, ctx.reserve(id, bytes)?))
                    }
                    None => None,
                };
                Some(ContinuationTables {
                    role: c.role,
                    advice,
                    snapshot_in,
                    snapshot_out,
                    worker_auth_bytes: c.worker_auth_bytes,
                })
            }
            None => None,
        };
        let ram = RamTrace::from_expansion(
            ctx.reserve(spec.replay.ram, cycles / 2)?,
            spec.replay.address_bits as usize,
            spec.plan.log_t as usize,
        );
        let index = ctx.reserve(spec.replay.index, cycles)?;
        let mut words = Vec::with_capacity(spec.replay.words.len());
        for id in spec.replay.words {
            words.push(ctx.reserve(id, cycles)?);
        }
        let patches = match spec.replay.patches {
            Some((pairs_id, pairs_len, count_id, count_len)) => Some((
                ctx.reserve(pairs_id, pairs_len)?,
                ctx.reserve(count_id, count_len)?,
            )),
            None => None,
        };
        let replay = ResidentReplayInputs {
            layout: spec.replay.layout,
            proof: spec.replay.proof,
            cut: spec.replay.cut,
            statement_digest: spec.replay.statement_digest,
            descriptor_digest: spec.replay.descriptor_digest,
            incoming_digest: spec.replay.incoming_digest,
            lowest_address: spec.replay.lowest_address,
            address_bits: spec.replay.address_bits,
            ram,
            index,
            words,
            original: ctx.reserve(spec.replay.original, 4 * cycles)?,
            text: ctx.reserve(spec.replay.text, spec.replay.text_words)?,
            pad_index: spec.replay.pad_index,
            pad_fall: spec.replay.pad_fall,
            pos_start: spec.replay.pos_start,
            patches,
        };
        let m_buffers = match spec.m {
            Some(m) => {
                let m_plan = adapter.m_plan.as_ref().ok_or(PreparationError::Envelope {
                    reason: "ResidentMSpec requires MScatterPlan",
                })?;
                let tile_words = MScatterPlan::required_tile_words(m_plan.active_rows())
                    .ok_or(ReplayError::LaunchGeometry)?;
                let raw_alias = match m.raw_alias {
                    Some((id, len)) => Some(ctx.reserve(id, len)?),
                    None => None,
                };
                Some(MStageBuffers {
                    class_table: ctx.reserve(m.class_table, m.class_table_len)?,
                    slab: ctx.reserve(m.slab, m_plan.slab_bytes())?,
                    raw_alias,
                    tiles: ctx.reserve(m.tiles, tile_words)?,
                    status: ctx.reserve(m.status, M_STATUS_WORDS)?,
                })
            }
            None => None,
        };
        let x_buffers = match spec.x {
            Some(x) => {
                let x_plan = adapter.x_plan.as_ref().ok_or(PreparationError::Envelope {
                    reason: "ResidentXSpec requires XIngressPlan",
                })?;
                let live = usize::try_from(x_plan.live()).map_err(|_| Refusal::Overflow)?;
                let events_len = live
                    .checked_mul(X_EVENT_WORDS)
                    .ok_or(ReplayError::LaunchGeometry)?;
                let port_side_len = live
                    .checked_mul(X_PORT_SIDE_WORDS)
                    .ok_or(ReplayError::LaunchGeometry)?;
                Some(XStageBuffers {
                    events_scratch: ctx.reserve(x.events_scratch, events_len.max(1))?,
                    wide_slab: ctx.reserve(x.wide_slab, x_plan.wide_bytes().max(1))?,
                    port_side: ctx.reserve(x.port_side, port_side_len.max(1))?,
                    tile_counts: ctx.reserve(x.tile_counts, x_plan.tile_count_words().max(1))?,
                })
            }
            None => None,
        };
        let merge_buffers = match spec.merge {
            Some(m) => {
                let merge_plan = adapter
                    .merge_plan
                    .as_ref()
                    .ok_or(PreparationError::Envelope {
                        reason: "ResidentMergeSpec requires PlacementMergePlan",
                    })?;
                let native_rows = match m.native_rows {
                    Some((id, len)) => Some(ctx.reserve(id, len)?),
                    None => None,
                };
                let family_words = match m.family_words {
                    Some((id, len)) => Some(ctx.reserve(id, len)?),
                    None => None,
                };
                Some(MergeStageBuffers {
                    segments: ctx.reserve(m.segments, merge_plan.segments().len())?,
                    group_offsets: ctx
                        .reserve(m.group_offsets, merge_plan.group_offsets().len())?,
                    native_rows,
                    family_words,
                })
            }
            None => None,
        };
        Ok(Self {
            plan: spec.plan,
            bounds: spec.bounds,
            mixed_stream: spec.mixed_stream,
            adapter,
            writer_output,
            continuation,
            raw_readers: spec.raw_readers,
            replay,
            m_buffers,
            x_buffers,
            merge_buffers,
        })
    }

    /// Verifies that this resident ticket's plan, mixed-stream preprocessing,
    /// selected cut, RAM base, live M/X counts, and snapshot geometry match
    /// `binding` before executing Stage A.
    pub fn verify_binding(&self, binding: SourceTicketBinding) -> Result<(), PreparationError> {
        if self.ticket_binding() != binding {
            return Err(PreparationError::ForeignTicket);
        }
        let pp = &self.mixed_stream.preprocessing;
        let (program_digest, key_digest) = match pp.program() {
            Program::Public(program) => (*program.digest(), *program.digest()),
            Program::Committed(key) => (*key.program_digest(), *key.digest()),
        };
        let descriptor_digest = pp.descriptor_digest().map_or([0; 32], |d| d.0);
        let lowest_address = pp.program().metadata().lowest_address;
        let cut = self
            .mixed_stream
            .cuts
            .get(self.mixed_stream.cut_index)
            .ok_or(PreparationError::ForeignTicket)?;
        let active_rows = cut
            .interval
            .end
            .checked_sub(cut.interval.start)
            .ok_or(PreparationError::ForeignTicket)?;
        let expected_t_c = cut.role.has_output().then_some(active_rows);
        if pp.hash_suite() != binding.suite
            || program_digest != binding.program_digest
            || key_digest != binding.key_digest
            || descriptor_digest != binding.descriptor_digest
            || lowest_address != binding.lowest_address
            || self.replay.lowest_address != lowest_address
            || cut.role != binding.role
            || binding.continuation_t_c != expected_t_c
            || cut.records.integer_counts != binding.m_counts
            || cut.records.counts != binding.x_counts
        {
            return Err(PreparationError::ForeignTicket);
        }
        let snap_in = self
            .continuation
            .as_ref()
            .and_then(|c| c.snapshot_in.as_ref());
        let snap_out = self
            .continuation
            .as_ref()
            .and_then(|c| c.snapshot_out.as_ref());
        if snap_in.map(|(n, _)| *n) != binding.snapshot_in_log_words
            || snap_out.map(|(n, _)| *n) != binding.snapshot_out_log_words
        {
            return Err(PreparationError::Abi(JointAbiError::ContinuationMismatch));
        }
        for (expected, actual) in [
            (binding.snapshot_in_log_words, snap_in),
            (binding.snapshot_out_log_words, snap_out),
        ] {
            if let Some((log_words, (_, tbl))) = expected.zip(actual) {
                let min_bytes = snapshot_slot_bytes(log_words)
                    .map_err(|_| PreparationError::Abi(JointAbiError::ContinuationMismatch))?;
                if (tbl.len() as u64) < min_bytes {
                    return Err(PreparationError::Abi(JointAbiError::ContinuationMismatch));
                }
            }
        }
        Ok(())
    }

    /// Wraps this production ticket in an opaque [`SourceTicket`] whose
    /// [`SourceTicketBinding`] is derived directly from this payload and
    /// checked on downcast.
    pub fn into_source_ticket(self) -> SourceTicket {
        SourceTicket::new(self)
    }
}

impl BoundSourcePayload for ResidentSourceTicket {
    fn ticket_binding(&self) -> SourceTicketBinding {
        let cut = self.mixed_stream.cuts.get(self.mixed_stream.cut_index);
        let active_rows = cut.and_then(|c| c.interval.end.checked_sub(c.interval.start));
        let continuation_t_c = if self.plan.role.has_output() {
            active_rows
        } else {
            None
        };
        let (m_counts, x_counts) = cut
            .map_or(([0; MOpcode::ALL.len()], [0; BIGINT_CLASSES]), |c| {
                (c.records.integer_counts, c.records.counts)
            });
        SourceTicketBinding {
            suite: self.plan.suite,
            program_digest: self.plan.program_digest,
            key_digest: self.plan.key_digest,
            descriptor_digest: self.replay.descriptor_digest,
            statement_digest: self.replay.statement_digest,
            role: self.plan.role,
            log_t: self.plan.log_t,
            address_bits: self.replay.address_bits,
            lowest_address: self.replay.lowest_address,
            committed_sheets: self.plan.committed_sheets,
            final_pc: self.plan.final_pc,
            continuation_t_c,
            snapshot_in_log_words: self.plan.snapshot_in_log_words,
            snapshot_out_log_words: self.plan.snapshot_out_log_words,
            m_counts,
            x_counts,
        }
    }
}

/// Issues a production [`SourceTicket`] directly on `ctx` from a resident
/// [`ResidentSourceSpec`] without host witness arrays or crate-private APIs.
pub fn issue_resident_source_ticket(
    ctx: &ProofContext,
    spec: ResidentSourceSpec,
) -> Result<SourceTicket, PreparationError> {
    Ok(ResidentSourceTicket::from_resident(ctx, spec)?.into_source_ticket())
}

/// Checked Stage A reservation holding the sole WHIR workspace claim while
/// replay, ranking, M/X ingress, and placement merge run on device.
pub struct StageAReservation {
    context: ProofContext,
    claimed: ClaimedRows,
    generation: ProofGeneration,
    plan: PlanBinding,
    adapter: ReplayInputAdapter,
    raw_readers: RawReaderMask,
    m_empty: bool,
    admitted_active_rows: usize,
    admitted_lowest_address: u64,
    expected_pad_index: Option<u64>,
    expected_pad_fall: Option<u64>,
    admitted_x_counts: [u32; BIGINT_CLASSES],
    admitted_port_groups: u64,
    admitted_port_occurrences: u64,
    admitted_port_writes: u64,
    replayed: Option<Replayed>,
    replay_bigint_slots: Vec<(usize, u32, u32)>,
    replay_index: Option<DeviceTable<u32>>,
    replay_words: Option<[DeviceTable<u64>; TraceLayout::TRACE_WORDS]>,
    failure_latch: Option<DeviceTable<u32>>,
    compact_m_bound: Option<(u64, u64)>,
    raw_m_bound: Option<(u64, u64)>,
    wide_x_bound: Option<(u64, u64)>,
    x_ports_bound: Option<(u64, u64)>,
    m_done: bool,
    x_done: bool,
    merge_done: bool,
    retained: Vec<DeviceTable<F128>>,
}

fn table_addr<T: Copy>(table: &DeviceTable<T>) -> u64 {
    table.device().addr() as u64
}

fn table_arena_bounds<T>(
    ctx: &ProofContext,
    table: &DeviceTable<T>,
) -> Result<(u64, u64), PreparationError> {
    if !ctx.same_context(&table.ctx) {
        return Err(PreparationError::ForeignTicket);
    }
    let base = ctx.device().arena.addr();
    let offset = table
        .device()
        .addr()
        .checked_sub(base)
        .ok_or(PreparationError::ForeignTicket)? as u64;
    let bytes = (table.len() as u64)
        .checked_mul(size_of::<T>() as u64)
        .ok_or(Refusal::Overflow)?;
    Ok((offset, bytes))
}

fn lease_from_table<T>(
    ctx: &ProofContext,
    owner: &'static str,
    table: &DeviceTable<T>,
) -> Result<LeaseBounds, PreparationError> {
    let (offset, bytes) = table_arena_bounds(ctx, table)?;
    Ok(LeaseBounds {
        owner,
        offset,
        bytes,
    })
}

impl StageAReservation {
    /// Validates control caps, runs mandatory mixed-stream admission via
    /// [`admit_mixed_stream_cut`] matching the selected cut to `plan` and
    /// `adapter`, checks the device fit, and claims the sole WHIR workspace.
    pub fn reserve(
        context: &ProofContext,
        plan: PlanBinding,
        bounds: Rule49Bounds,
        mixed_stream: &MixedStreamAdmission,
        adapter: ReplayInputAdapter,
        raw_readers: RawReaderMask,
    ) -> Result<Self, PreparationError> {
        let _fragments = adapter.validate(context, plan.log_t)?;
        if let Some(m) = &adapter.m_plan {
            if m.raw_readers() != raw_readers {
                return Err(PreparationError::Envelope {
                    reason: "RawReaderMask disagrees with MScatterPlan",
                });
            }
        }
        let (receipt, cut_plan) = admit_mixed_stream_cut(
            &mixed_stream.preprocessing,
            &mixed_stream.cuts,
            mixed_stream.cut_index,
            bounds,
        )?;
        let cut = &mixed_stream.cuts[mixed_stream.cut_index];
        let cut_log_t = cut_plan.joint.families.placement().log_rows() as u32;
        let cut_sheets = 1u32 << cut_plan.joint.families.layout().log_sheets();
        if cut_plan.suite != plan.suite
            || cut_plan.program != plan.program_digest
            || cut_plan.key != plan.key_digest
            || cut.role != plan.role
            || cut_log_t != plan.log_t
            || cut_sheets != plan.committed_sheets
            || adapter.ranges.rows != cut.interval
        {
            return Err(PreparationError::Envelope {
                reason:
                    "mixed-stream admission cut disagrees with reservation plan or row interval",
            });
        }
        let m_live = cut.records.integer_counts.iter().any(|&c| c != 0);
        let empty_m_armed = (adapter.common_replay_mode & EMPTY_M_REPLAY_MODE) != 0;
        if m_live == empty_m_armed {
            return Err(PreparationError::Envelope {
                reason:
                    "common_replay_mode EMPTY_M_REPLAY_MODE disagrees with admitted cut M occupancy",
            });
        }
        let expected_m: [u32; 13] = std::array::from_fn(|i| {
            u32::try_from(cut.records.integer_counts[i]).unwrap_or(u32::MAX)
        });
        let active_rows = cut.interval.end - cut.interval.start;
        let active_rows_usize = usize::try_from(active_rows).map_err(|_| Refusal::Overflow)?;
        let cycles = 1usize.checked_shl(plan.log_t).ok_or(Refusal::Overflow)?;
        let sheet_rows = 1u64.checked_shl(plan.log_t).ok_or(Refusal::Overflow)?;
        match &adapter.m_plan {
            Some(m)
                if *m.counts() != expected_m
                    || m.trace_rows() != cycles
                    || m.active_rows() != active_rows_usize
                    || cut
                        .records
                        .integer_counts
                        .iter()
                        .any(|&c| u32::try_from(c).is_err()) =>
            {
                return Err(PreparationError::Envelope {
                    reason: "MScatterPlan counts or row dimensions disagree with admitted cut",
                });
            }
            None if m_live => {
                return Err(PreparationError::Envelope {
                    reason: "admitted cut has live M records without an MScatterPlan",
                });
            }
            _ => {}
        }
        let x_live = cut.records.counts.iter().any(|&c| c != 0);
        if cut
            .records
            .counts
            .iter()
            .any(|&c| u32::try_from(c).is_err())
        {
            return Err(PreparationError::Envelope {
                reason: "admitted cut X record count overflows u32",
            });
        }
        let expected_x: [u32; BIGINT_CLASSES] =
            std::array::from_fn(|i| cut.records.counts[i] as u32);
        match &adapter.x_plan {
            Some(x)
                if *x.counts() != expected_x
                    || x.trace_rows() != sheet_rows
                    || x.active_rows() != active_rows =>
            {
                return Err(PreparationError::Envelope {
                    reason: "XIngressPlan counts or active_rows disagree with admitted cut",
                });
            }
            None if x_live => {
                return Err(PreparationError::Envelope {
                    reason: "admitted cut has live X records without an XIngressPlan",
                });
            }
            _ => {}
        }
        let (expected_pad_index, expected_pad_fall) = if active_rows < sheet_rows {
            let metadata = mixed_stream.preprocessing.program().metadata();
            if cut.role.has_output() {
                let pad_index = metadata.pad_index.ok_or(PreparationError::Envelope {
                    reason: "short nonterminal cut requires program pad_index",
                })?;
                let pad_pc = metadata.pad_pc().ok_or(PreparationError::Envelope {
                    reason: "short nonterminal cut requires program pad_pc",
                })?;
                if plan.final_pc != pad_pc {
                    return Err(PreparationError::Envelope {
                        reason: "short nonterminal cut final_pc disagrees with program pad_pc",
                    });
                }
                (Some(pad_index), Some(pad_pc))
            } else {
                let stall_index = check_final_pc(
                    &metadata.grid(),
                    metadata.geometry.log_K_bytecode(),
                    plan.final_pc,
                )
                .map_err(|_| PreparationError::Envelope {
                    reason: "terminal cut final_pc does not map to a valid bytecode row",
                })? as u64;
                (Some(stall_index), Some(plan.final_pc))
            }
        } else {
            (None, None)
        };
        let suffix = match expected_pad_index {
            Some(pad_index) => NativeSuffix::CanonicalPad { pad_index },
            None => NativeSuffix::FullNative,
        };
        if let Some(merge) = &adapter.merge_plan {
            merge.validate_admitted_placement(
                cut_plan.joint.families.layout(),
                cut_plan.joint.families.placement(),
                active_rows,
                suffix,
            )?;
        }
        let installed_bytes = context.device().plan.bytes();
        let _fit = check_rule49_fit(installed_bytes.max(receipt.peak_bytes), bounds)?;
        let rows = cycles
            .checked_mul(plan.committed_sheets as usize)
            .ok_or(Refusal::Overflow)?;
        let claimed = ClaimedRows::claim(context.whir_workspace(), rows)?;
        let generation = ProofGeneration(claimed.generation() + 1);
        Ok(Self {
            context: context.clone(),
            claimed,
            generation,
            plan,
            adapter,
            raw_readers,
            m_empty: !m_live,
            admitted_active_rows: active_rows_usize,
            admitted_lowest_address: mixed_stream
                .preprocessing
                .program()
                .metadata()
                .lowest_address,
            expected_pad_index,
            expected_pad_fall,
            admitted_x_counts: expected_x,
            admitted_port_groups: cut_plan.ports.groups,
            admitted_port_occurrences: cut_plan.ports.occurrences,
            admitted_port_writes: cut_plan.ports.writes,
            replayed: None,
            replay_bigint_slots: Vec::new(),
            replay_index: None,
            replay_words: None,
            failure_latch: None,
            compact_m_bound: None,
            raw_m_bound: None,
            wide_x_bound: None,
            x_ports_bound: None,
            m_done: false,
            x_done: false,
            merge_done: false,
            retained: Vec::new(),
        })
    }

    pub fn has_live_m_plan(&self) -> bool {
        self.adapter
            .m_plan
            .as_ref()
            .is_some_and(|m| m.grid_count() > 0)
    }

    pub fn has_x_plan(&self) -> bool {
        self.adapter.x_plan.is_some()
    }

    pub fn has_merge_plan(&self) -> bool {
        self.adapter.merge_plan.is_some()
    }

    pub fn verify_empty_m(&mut self) -> Result<(), PreparationError> {
        if !self.m_empty {
            return Err(PreparationError::Envelope {
                reason: "populated MScatterPlan requires MStageBuffers",
            });
        }
        if let Some(plan) = &self.adapter.m_plan {
            if plan.grid_count() != 0 {
                return Err(PreparationError::Envelope {
                    reason: "populated MScatterPlan requires MStageBuffers",
                });
            }
        }
        if (self.adapter.common_replay_mode & EMPTY_M_REPLAY_MODE) == 0 {
            return Err(PreparationError::Envelope {
                reason: "empty-M cut missing EMPTY_M_REPLAY_MODE in common replay",
            });
        }
        self.m_done = true;
        Ok(())
    }

    /// Orders compute-stream replay after every external producer ready event.
    pub fn wait_producer_events(&self) -> Result<(), PreparationError> {
        if self.adapter.producer_events.is_empty() {
            return Ok(());
        }
        let events = &self.adapter.producer_events;
        self.context.launch(
            "cuda.stage_a.wait_producers",
            std::iter::empty(),
            |stream| {
                for &raw_event in events {
                    let event: Handle = ptr::with_exposed_provenance_mut(raw_event);
                    // SAFETY: caller registered a valid non-null CUDA event handle on this device.
                    let status = unsafe { cuda_stream_wait_event(stream, event, 0) };
                    if status != SUCCESS {
                        return status;
                    }
                }
                SUCCESS
            },
        )?;
        Ok(())
    }

    /// Production Stage A resident replay entry: binds `HistoryIdentity` to this
    /// reservation's plan/generation, constructs `ReplayTrace::resident` without
    /// host witness rows or a conflicting WHIR claim, validates replay populations
    /// against the admitted cut, and launches the complete `z_history` scatter
    /// cursor protocol with device-side empty-M enforcement.
    pub fn run_resident_replay(
        &mut self,
        inputs: &ResidentReplayInputs,
    ) -> Result<(), PreparationError> {
        if inputs.lowest_address != self.admitted_lowest_address {
            return Err(PreparationError::Envelope {
                reason: "replay lowest_address disagrees with admitted program metadata",
            });
        }
        if let Some(expected_pad) = self.expected_pad_index {
            if inputs.pad_index != expected_pad {
                return Err(PreparationError::Envelope {
                    reason: "replay pad_index disagrees with admitted cut padding index",
                });
            }
        }
        if let Some(expected_fall) = self.expected_pad_fall {
            if inputs.pad_fall != expected_fall {
                return Err(PreparationError::Envelope {
                    reason: "replay pad_fall disagrees with admitted cut padding PC",
                });
            }
        }
        let identity = HistoryIdentity {
            proof: inputs.proof,
            cut: inputs.cut,
            generation: self.generation.0,
            statement: inputs.statement_digest,
            program: self.plan.program_digest,
            descriptor: inputs.descriptor_digest,
            suite: self.plan.suite,
            incoming: inputs.incoming_digest,
            lowest_address: inputs.lowest_address,
            address_bits: inputs.address_bits,
            log_t: self.plan.log_t,
        };
        let targets = inputs.layout.reserve(&self.context, identity)?;
        let trace =
            ReplayTrace::resident(&self.context, &inputs.ram, &inputs.index, &inputs.words)?;
        let patches = inputs
            .patches
            .as_ref()
            .map(|(pairs, count)| PatchTables { pairs, count });
        let checks = ReplayChecks {
            original: &inputs.original,
            text: &inputs.text,
            pad_index: inputs.pad_index,
            pad_fall: inputs.pad_fall,
            pos_start: inputs.pos_start,
            patches,
        };
        self.run_indexed_replay(
            targets,
            identity,
            trace,
            checks,
            &inputs.index,
            &inputs.words,
            std::iter::empty(),
        )
    }

    /// Runs the RAM replay's indexed `ReplayTargets::scatter` -> `Scatter::enqueue`
    /// (`binary_jolt_z_replay_scatter`) -> `ReplayCompletion::finish` directly on
    /// `self.context`, validating replay populations against the admitted cut,
    /// passing device-side `EMPTY_M_REPLAY_MODE`, capturing the canonical
    /// replay-receipt failure latch, and retaining the replay index and 6 word
    /// tables for downstream M scatter and manifest binding.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors Z2 indexed scatter targets, trace, checks, and retained replay tables"
    )]
    pub fn run_indexed_replay<'a>(
        &mut self,
        targets: ReplayTargets<'_>,
        expected: HistoryIdentity,
        trace: ReplayTrace<'_>,
        checks: ReplayChecks<'_>,
        index: &DeviceTable<u32>,
        word_tables: &[DeviceTable<u64>],
        extra: impl IntoIterator<Item = &'a DeviceTable<F128>>,
    ) -> Result<(), PreparationError> {
        if expected.log_t != self.plan.log_t
            || expected.suite != self.plan.suite
            || expected.program != self.plan.program_digest
            || expected.generation != self.generation.0
            || expected.lowest_address != self.admitted_lowest_address
        {
            return Err(PreparationError::ForeignTicket);
        }
        let cycles = 1usize
            .checked_shl(self.plan.log_t)
            .ok_or(Refusal::Overflow)?;
        if !self.context.same_context(&index.ctx)
            || index.len() != cycles
            || word_tables.len() < TraceLayout::TRACE_WORDS
            || word_tables
                .iter()
                .take(TraceLayout::TRACE_WORDS)
                .any(|t| !self.context.same_context(&t.ctx) || t.len() != cycles)
        {
            return Err(PreparationError::Envelope {
                reason: "replay index or expanded word tables foreign or wrong cycle length",
            });
        }
        let mut replay_x_counts = [0u32; BIGINT_CLASSES];
        let mut replay_bigint_slots = Vec::new();
        for pop in targets.plan().population() {
            if let Ok(PortCall::Bigint(flavour)) = targets.plan().call(pop.family, pop.flag) {
                let cls = usize::from(flavour.index());
                let live = u32::try_from(pop.live).map_err(|_| Refusal::Overflow)?;
                replay_x_counts[cls] = replay_x_counts[cls]
                    .checked_add(live)
                    .ok_or(Refusal::Overflow)?;
                if pop.live > 0 {
                    let stride = if flavour.operation() == BigintOperation::InvMod {
                        8
                    } else {
                        12
                    };
                    if !replay_bigint_slots.iter().any(|&(s, _, _)| s == pop.family) {
                        replay_bigint_slots.push((pop.family, cls as u32, stride));
                    }
                }
            }
        }
        if replay_x_counts != self.admitted_x_counts {
            return Err(PreparationError::Envelope {
                reason: "ReplayPlan Bigint class counts disagree with admitted cut",
            });
        }
        let counts = targets.plan().counts();
        if counts.groups as u64 != self.admitted_port_groups
            || counts.occurrences as u64 != self.admitted_port_occurrences
            || counts.writers as u64 != self.admitted_port_writes
        {
            return Err(PreparationError::Envelope {
                reason: "ReplayPlan port populations disagree with admitted cut",
            });
        }
        if ((self.adapter.common_replay_mode & EMPTY_M_REPLAY_MODE) != 0) != self.m_empty {
            return Err(PreparationError::Envelope {
                reason: "common_replay_mode EMPTY_M_REPLAY_MODE disagrees with admitted cut",
            });
        }
        let fragments = Fragments::new(self.adapter.ranges.rows.clone(), self.plan.log_t)?;
        let needed_boundaries = fragments
            .checkpoints()
            .checked_mul(FRAGMENT_BOUNDARY_WORDS)
            .ok_or(Refusal::Overflow)?;
        if self.adapter.boundaries.len() < needed_boundaries {
            return Err(PreparationError::Envelope {
                reason: "boundaries buffer undersized for binary_fragment::Boundary checkpoints",
            });
        }
        let mut word_addrs = [0u64; 6];
        for (dst, tbl) in word_addrs.iter_mut().zip(word_tables.iter().take(6)) {
            *dst = table_addr(tbl);
        }
        let ctrl = ReplayScatterControl {
            lowest_address: expected.lowest_address,
            address_bits: u64::from(expected.address_bits),
            mode: DEVICE_TRACE_M_MODE
                | DEVICE_TRACE_Z_MODE
                | if self.m_empty { EMPTY_M_REPLAY_MODE } else { 0 },
            words: word_addrs,
        };
        let latch = targets.failure_latch();
        let boundaries_ptr = self.adapter.boundaries.device().cast::<c_void>();
        let boundaries_lease = self.adapter.boundaries.ordered_fields();
        let sources = self.adapter.as_source_tables();
        let scatter = targets.scatter(
            &self.context,
            expected,
            &self.adapter.ranges,
            sources,
            &self.adapter.incoming,
        )?;
        let extra_tables: Vec<DeviceTable<F128>> = extra
            .into_iter()
            .cloned()
            .chain(std::iter::once(boundaries_lease))
            .collect();
        let completion = scatter.enqueue(
            &self.context,
            trace,
            checks,
            extra_tables.iter(),
            |args, stream| {
                // SAFETY: `args`, `ctrl`, `boundaries_ptr`, and all tables belong to
                // `self.context` and are stream-ordered by `Scatter::enqueue`.
                unsafe {
                    binary_jolt_z_replay_scatter(
                        (&raw const *args).cast::<c_void>(),
                        (&raw const ctrl).cast::<c_void>(),
                        boundaries_ptr,
                        stream,
                    )
                }
            },
        )?;
        self.replayed = Some(completion.finish()?);
        self.replay_bigint_slots = replay_bigint_slots;
        self.failure_latch = Some(latch);
        self.replay_index = Some(index.clone());
        self.replay_words = Some(std::array::from_fn(|k| word_tables[k].clone()));
        self.retained.push(index.ordered_fields());
        for table in word_tables.iter().take(TraceLayout::TRACE_WORDS) {
            self.retained.push(table.ordered_fields());
        }
        Ok(())
    }

    /// Submits the three-phase compact M scatter deriving `indices`, `rs1`, `rs2`,
    /// `rd_pre`, and `inc` directly from the retained replay tables according to
    /// [`TraceLayout`], validating both row dimensions against replay, writing
    /// Raw M into the separate overflow alias only when active, and propagating
    /// errors to the shared replay-receipt failure latch.
    pub fn run_m_records(&mut self, buffers: &MStageBuffers) -> Result<(), PreparationError> {
        let Some(plan) = &self.adapter.m_plan else {
            return Ok(());
        };
        if plan.grid_count() == 0 {
            return self.verify_empty_m();
        }
        let latch = self
            .failure_latch
            .as_ref()
            .ok_or(PreparationError::UnpreparedRows)?;
        let indices = self
            .replay_index
            .as_ref()
            .ok_or(PreparationError::UnpreparedRows)?;
        let words = self
            .replay_words
            .as_ref()
            .ok_or(PreparationError::UnpreparedRows)?;
        let rs1 = &words[TraceLayout::rs1_value()];
        let rs2 = &words[TraceLayout::rs2_value()];
        let rd_pre = &words[TraceLayout::rd_pre_value()];
        let inc = &words[TraceLayout::inc_word()];
        let cycles = 1usize
            .checked_shl(self.plan.log_t)
            .ok_or(Refusal::Overflow)?;
        let min_tile_words = MScatterPlan::required_tile_words(plan.active_rows())
            .ok_or(ReplayError::LaunchGeometry)?;
        if plan.trace_rows() != cycles
            || plan.active_rows() != self.admitted_active_rows
            || plan.active_rows() > plan.trace_rows()
            || indices.len() != plan.trace_rows()
            || rs1.len() != plan.trace_rows()
            || rs2.len() != plan.trace_rows()
            || rd_pre.len() != plan.trace_rows()
            || inc.len() != plan.trace_rows()
            || buffers.class_table.is_empty()
            || buffers.slab.len() < plan.slab_bytes()
            || buffers.tiles.len() < min_tile_words
            || buffers.status.len() < M_STATUS_WORDS
            || latch.is_empty()
        {
            return Err(PreparationError::Envelope {
                reason: "M scatter replay dimensions, class table, slab, tile, 14-word status, or failure latch invalid",
            });
        }
        let raw_addr = match (&buffers.raw_alias, plan.raw_bytes()) {
            (Some(raw), bytes) if bytes > 0 && (raw.len() as u64) * 8 >= bytes => table_addr(raw),
            (None, 0) => 0,
            _ => {
                return Err(PreparationError::Envelope {
                    reason: "Raw M overflow alias presence or size disagrees with plan",
                });
            }
        };
        let mut phases = Vec::with_capacity(3);
        for phase in 0..3u64 {
            phases.push(plan.build_launch(
                phase,
                table_addr(&buffers.class_table),
                buffers.class_table.len(),
                table_addr(indices),
                table_addr(rs1),
                table_addr(rs2),
                table_addr(rd_pre),
                table_addr(inc),
                table_addr(&buffers.slab),
                raw_addr,
                table_addr(&buffers.tiles),
                buffers.tiles.len(),
                table_addr(&buffers.status),
                table_addr(latch),
            )?);
        }
        let mut tables = vec![
            buffers.class_table.ordered_fields(),
            indices.ordered_fields(),
            rs1.ordered_fields(),
            rs2.ordered_fields(),
            rd_pre.ordered_fields(),
            inc.ordered_fields(),
            buffers.slab.ordered_fields(),
            buffers.tiles.ordered_fields(),
            buffers.status.ordered_fields(),
            latch.ordered_fields(),
        ];
        if let Some(raw) = &buffers.raw_alias {
            tables.push(raw.ordered_fields());
        }
        let ordinal = self.context.device().ordinal as u32;
        self.context
            .launch("cuda.m.records", tables.iter(), |stream| {
                for launch in &phases {
                    // SAFETY: all tables belong to `self.context` and are ordered via `tables`.
                    let status = unsafe {
                        binary_jolt_device_trace_expand(
                            ordinal,
                            stream.addr() as u64,
                            (&raw const *launch).cast::<c_void>(),
                            0,
                        )
                    };
                    if status != SUCCESS {
                        return status;
                    }
                }
                SUCCESS
            })?;
        // Record exact bound arena views and retain M leases until ResidentRowLease drops.
        self.compact_m_bound = Some(table_arena_bounds(&self.context, &buffers.slab)?);
        self.raw_m_bound = buffers
            .raw_alias
            .as_ref()
            .map(|raw| table_arena_bounds(&self.context, raw))
            .transpose()?;
        self.retained.push(buffers.slab.ordered_fields());
        self.retained.push(buffers.status.ordered_fields());
        if let Some(raw) = &buffers.raw_alias {
            self.retained.push(raw.ordered_fields());
        }
        self.m_done = true;
        Ok(())
    }

    /// Packs canonical 21-word X events directly from `Replayed`'s
    /// `FamilyHistory::Bigint` tables (enforcing `cycle < active_rows` and exact
    /// per-class counts) and submits `cuda.x.ingress` on the same stream.
    pub fn run_x_ingress(&mut self, buffers: &XStageBuffers) -> Result<(), PreparationError> {
        let Some(plan) = &self.adapter.x_plan else {
            return Ok(());
        };
        let replayed = self
            .replayed
            .as_ref()
            .ok_or(PreparationError::UnpreparedRows)?;
        let latch = self
            .failure_latch
            .as_ref()
            .ok_or(PreparationError::UnpreparedRows)?;
        if plan.active_rows() != self.admitted_active_rows as u64 {
            return Err(PreparationError::Envelope {
                reason: "XIngressPlan active_rows disagrees with admitted cut",
            });
        }
        let mut streams = [ReplayBigintStream::default(); BIGINT_CLASSES];
        let mut stream_count = 0usize;
        let mut actual_live = 0u64;
        let mut seen_counts = [0u32; BIGINT_CLASSES];
        let mut tables = vec![
            buffers.events_scratch.ordered_fields(),
            buffers.wide_slab.ordered_fields(),
            buffers.port_side.ordered_fields(),
            buffers.tile_counts.ordered_fields(),
            latch.ordered_fields(),
        ];
        for &(slot, cls, old_stride) in &self.replay_bigint_slots {
            if stream_count >= BIGINT_CLASSES || (cls as usize) >= BIGINT_CLASSES {
                return Err(PreparationError::Envelope {
                    reason: "replayed Bigint stream class out of range",
                });
            }
            let FamilyHistory::Bigint {
                headers,
                old,
                deltas,
            } = replayed.family(slot)?
            else {
                return Err(PreparationError::Envelope {
                    reason: "replayed slot expected FamilyHistory::Bigint",
                });
            };
            if !headers.len().is_multiple_of(4) {
                return Err(PreparationError::Envelope {
                    reason: "replayed Bigint headers length not divisible by 4",
                });
            }
            let count = headers.len() / 4;
            if deltas.len() != 4 * count || old.len() != (old_stride as usize) * count {
                return Err(PreparationError::Envelope {
                    reason: "replayed Bigint old/deltas length disagrees with headers",
                });
            }
            let count_u32 = u32::try_from(count).map_err(|_| Refusal::Overflow)?;
            seen_counts[cls as usize] = seen_counts[cls as usize]
                .checked_add(count_u32)
                .ok_or(Refusal::Overflow)?;
            streams[stream_count] = ReplayBigintStream {
                headers: table_addr(headers),
                old_words: table_addr(old),
                deltas: table_addr(deltas),
                offset: actual_live,
                count: count_u32,
                cls,
                old_stride,
                pad: 0,
            };
            stream_count += 1;
            actual_live = actual_live
                .checked_add(u64::from(count_u32))
                .ok_or(Refusal::Overflow)?;
            tables.push(headers.ordered_fields());
            tables.push(old.ordered_fields());
            tables.push(deltas.ordered_fields());
        }
        if seen_counts != *plan.counts() || actual_live != plan.live() {
            return Err(PreparationError::Envelope {
                reason: "replayed Bigint family counts disagree with admitted XIngressPlan",
            });
        }
        let needed_events = actual_live
            .checked_mul(X_EVENT_WORDS as u64)
            .ok_or(ReplayError::LaunchGeometry)?;
        let needed_tiles = XIngressPlan::required_tile_words(actual_live)?;
        let needed_ports = usize::try_from(actual_live)
            .ok()
            .and_then(|n| n.checked_mul(X_PORT_SIDE_WORDS))
            .ok_or(ReplayError::LaunchGeometry)?;
        if (buffers.events_scratch.len() as u64) < needed_events
            || buffers.wide_slab.len() < plan.wide_bytes()
            || buffers.port_side.len() < needed_ports
            || buffers.tile_counts.len() < needed_tiles
            || latch.is_empty()
        {
            return Err(PreparationError::Envelope {
                reason: "X ingress event scratch, output, tile, or failure latch buffer undersized",
            });
        }
        let pack_args = PackReplayArgs {
            streams,
            events: table_addr(&buffers.events_scratch),
            events_words: buffers.events_scratch.len() as u64,
            active_rows: self.admitted_active_rows as u64,
            failure_latch: table_addr(latch),
            stream_count: stream_count as u32,
            failure_bit: X_FAILURE_BIT,
        };
        let launch = plan.build_launch(
            actual_live,
            table_addr(&buffers.events_scratch),
            buffers.events_scratch.len() as u64,
            table_addr(&buffers.wide_slab),
            table_addr(&buffers.port_side),
            table_addr(&buffers.tile_counts),
            buffers.tile_counts.len() as u64,
            table_addr(latch),
        )?;
        let _span = tracing::info_span!("cuda.x.ingress").entered();
        self.context
            .launch("cuda.x.ingress", tables.iter(), |stream| {
                // SAFETY: all replay Bigint tables, scratch, and outputs belong to
                // `self.context` and are ordered on `stream` via `tables`.
                let status = unsafe {
                    binary_jolt_x_pack_replay_launch(
                        (&raw const pack_args).cast::<c_void>(),
                        stream,
                    )
                };
                if status != SUCCESS {
                    return status;
                }
                // SAFETY: `events_scratch` was just populated on `stream` by pack_replay.
                unsafe {
                    binary_jolt_x_ingress_launch((&raw const launch).cast::<c_void>(), stream)
                }
            })?;
        self.wide_x_bound = Some(table_arena_bounds(&self.context, &buffers.wide_slab)?);
        self.x_ports_bound = Some(table_arena_bounds(&self.context, &buffers.port_side)?);
        self.retained.push(buffers.wide_slab.ordered_fields());
        self.retained.push(buffers.port_side.ordered_fields());
        self.x_done = true;
        Ok(())
    }

    /// Uploads the validated [`PlacementMergePlan`] descriptors and submits the
    /// unified single-store destination word merge directly into WHIR's claimed
    /// `"committed rows"` region, requiring exact full-destination coverage.
    pub fn run_placement_merge(
        &mut self,
        buffers: &MergeStageBuffers,
    ) -> Result<(), PreparationError> {
        let Some(plan) = &self.adapter.merge_plan else {
            return Err(PreparationError::UnpreparedRows);
        };
        let latch = self
            .failure_latch
            .as_ref()
            .ok_or(PreparationError::UnpreparedRows)?;
        if !plan.covers_full_destination() || plan.total_rows() != self.claimed.rows() as u64 {
            return Err(PreparationError::Merge(MergePlanError::OutOfBounds {
                owner: "dest",
            }));
        }
        if buffers.segments.len() < plan.segments().len()
            || buffers.group_offsets.len() < plan.group_offsets().len()
            || latch.is_empty()
        {
            return Err(PreparationError::Envelope {
                reason: "placement merge descriptor or failure latch buffers undersized",
            });
        }
        let rows_off = rows_offset(&self.context.device().plan, self.claimed.rows())
            .ok_or(FoldedWhirError::Binding)?;
        let dest_addr = self
            .context
            .device()
            .arena
            .wrapping_byte_add(rows_off as usize)
            .addr() as u64;
        // Upload validated descriptor slices so device contents match the compiled plan.
        self.context
            .write_host(&buffers.segments, plan.segments())?;
        self.context
            .write_host(&buffers.group_offsets, plan.group_offsets())?;
        let (native_addr, native_len) = buffers
            .native_rows
            .as_ref()
            .map_or((0, 0), |t| (table_addr(t), t.len() as u64));
        let (family_addr, family_len) = buffers
            .family_words
            .as_ref()
            .map_or((0, 0), |t| (table_addr(t), t.len() as u64));
        let launch = plan.build_launch(
            table_addr(&buffers.segments),
            table_addr(&buffers.group_offsets),
            dest_addr,
            self.claimed.rows() as u64,
            native_addr,
            native_len,
            family_addr,
            family_len,
            table_addr(latch),
        )?;
        let mut tables = vec![
            buffers.segments.ordered_fields(),
            buffers.group_offsets.ordered_fields(),
            latch.ordered_fields(),
        ];
        if let Some(native) = &buffers.native_rows {
            tables.push(native.ordered_fields());
        }
        if let Some(family) = &buffers.family_words {
            tables.push(family.ordered_fields());
        }
        let max_rows = plan.max_group_rows();
        self.context
            .launch("cuda.placement.merge", tables.iter(), |stream| {
                // SAFETY: `dest_addr` is WHIR's claimed `"committed rows"` region owned by
                // `self.claimed`, and all other tables are ordered on `self.context`.
                unsafe {
                    binary_jolt_merge_words_launch(
                        (&raw const launch).cast::<c_void>(),
                        max_rows,
                        stream,
                    )
                }
            })?;
        self.merge_done = true;
        Ok(())
    }

    /// Completes Stage A into a scoped, non-cloneable [`ResidentRowLease`] only
    /// after mandatory replay, every populated M/X/merge stage, and full
    /// placement merge coverage have succeeded, deriving every [`StableViews`],
    /// writer, continuation, and failure-latch manifest binding directly from
    /// exclusively reserved and retained claims.
    pub fn finish(
        mut self,
        writer_output: DeviceTable<u64>,
        continuation: Option<ContinuationTables>,
    ) -> Result<ResidentRowLease, PreparationError> {
        let replayed = self.replayed.ok_or(PreparationError::UnpreparedRows)?;
        let latch = self.failure_latch.ok_or(PreparationError::UnpreparedRows)?;
        let replay_index = self.replay_index.ok_or(PreparationError::UnpreparedRows)?;
        let replay_words = self.replay_words.ok_or(PreparationError::UnpreparedRows)?;
        if !replayed.history().failure().lease.same_claim(&latch.lease) {
            return Err(PreparationError::ForeignTicket);
        }
        if !self.m_done || (self.adapter.x_plan.is_some() && !self.x_done) || !self.merge_done {
            return Err(PreparationError::UnpreparedRows);
        }
        let merge = self
            .adapter
            .merge_plan
            .as_ref()
            .ok_or(PreparationError::UnpreparedRows)?;
        if !merge.covers_full_destination() || merge.total_rows() != self.claimed.rows() as u64 {
            return Err(PreparationError::Merge(MergePlanError::OutOfBounds {
                owner: "dest",
            }));
        }
        let rows_off = rows_offset(&self.context.device().plan, self.claimed.rows())
            .ok_or(FoldedWhirError::Binding)?;
        let rows_bytes = (self.claimed.rows() as u64)
            .checked_mul((ROW_WORDS * size_of::<u64>()) as u64)
            .ok_or(Refusal::Overflow)?;
        if self.raw_readers.emits_raw()
            && self.adapter.raw_m_bytes() > 0
            && self.raw_m_bound.is_none()
        {
            return Err(PreparationError::Envelope {
                reason: "live Raw M reader requires a raw_m lease",
            });
        }
        if !self.raw_readers.emits_raw() && self.raw_m_bound.is_some() {
            return Err(PreparationError::Envelope {
                reason: "absent Raw M readers must not reserve a raw_m lease",
            });
        }
        const WORD_OWNERS: [&str; TraceLayout::TRACE_WORDS] = [
            "expanded_rs1",
            "expanded_rs2",
            "expanded_rd_pre",
            "expanded_ram_read",
            "expanded_next_pc",
            "expanded_inc",
        ];
        let mut expanded_words = [LeaseBounds {
            owner: "",
            offset: 0,
            bytes: 0,
        }; TraceLayout::TRACE_WORDS];
        for (k, slot) in expanded_words.iter_mut().enumerate() {
            *slot = lease_from_table(&self.context, WORD_OWNERS[k], &replay_words[k])?;
        }
        let bytecode_indices = lease_from_table(&self.context, "bytecode_indices", &replay_index)?;
        let opt_lease = |owner: &'static str, bound: Option<(u64, u64)>| {
            bound.map(|(offset, bytes)| LeaseBounds {
                owner,
                offset,
                bytes,
            })
        };
        let views = StableViews {
            committed_rows: LeaseBounds {
                owner: "rows",
                offset: rows_off,
                bytes: rows_bytes,
            },
            expanded_words,
            bytecode_indices,
            compact_m: opt_lease("compact_m", self.compact_m_bound),
            raw_m: opt_lease("raw_m", self.raw_m_bound),
            wide_x: opt_lease("wide_x", self.wide_x_bound),
            x_ports: opt_lease("x_ports", self.x_ports_bound),
        };
        let writer_lease = lease_from_table(&self.context, "writer", &writer_output)?;
        self.retained.push(writer_output.ordered_fields());
        let continuation_handles = match continuation {
            Some(c) => {
                let advice = match c.advice {
                    Some((region, tbl)) => {
                        let lease = lease_from_table(&self.context, "advice", &tbl)?;
                        self.retained.push(tbl.ordered_fields());
                        Some((region, lease))
                    }
                    None => None,
                };
                let snapshot_in = match c.snapshot_in {
                    Some((log_words, tbl)) => {
                        let lease = lease_from_table(&self.context, "snap_in", &tbl)?;
                        self.retained.push(tbl.ordered_fields());
                        Some((log_words, lease))
                    }
                    None => None,
                };
                let snapshot_out = match c.snapshot_out {
                    Some((log_words, tbl)) => {
                        let lease = lease_from_table(&self.context, "snap_out", &tbl)?;
                        self.retained.push(tbl.ordered_fields());
                        Some((log_words, lease))
                    }
                    None => None,
                };
                Some(ContinuationHandles {
                    role: c.role,
                    advice,
                    snapshot_in,
                    snapshot_out,
                    worker_auth_bytes: c.worker_auth_bytes,
                })
            }
            None => None,
        };
        let failure_latch = lease_from_table(&self.context, "failure_latch", &latch)?;
        let writer = ResidentWriter {
            generation: self.generation,
            output: writer_lease,
            failure_latch,
            active: true,
        };
        let abi = JointInputAbi::bind(
            self.context,
            self.plan,
            self.generation,
            &views,
            writer,
            continuation_handles,
        )?;
        Ok(ResidentRowLease {
            claimed: self.claimed,
            replayed,
            failure_latch: latch,
            retained: self.retained,
            abi,
            raw_m_bytes: self.adapter.raw_m_bytes(),
        })
    }
}

/// Scoped, non-cloneable handle to device-resident prepared rows, retained
/// destination and replay leases, shared replay/kernel failure latch, RAM replay
/// [`Replayed`] history, and joint tick ABI bindings. Holds the sole
/// `WhirWorkspace` claim until dropped or consumed.
pub struct ResidentRowLease {
    claimed: ClaimedRows,
    replayed: Replayed,
    failure_latch: DeviceTable<u32>,
    retained: Vec<DeviceTable<F128>>,
    abi: JointInputAbi,
    raw_m_bytes: u64,
}

/// Scoped device-resident replay state retained across WHIR commitment after
/// moving [`ClaimedRows`] into [`ResidentTraceLease`](crate::backend::front::commit::ResidentTraceLease).
pub(crate) struct ResidentRowRetention {
    _replayed: Replayed,
    _failure_latch: DeviceTable<u32>,
    _retained: Vec<DeviceTable<F128>>,
    _abi: JointInputAbi,
    _raw_m_bytes: u64,
}

impl ResidentRowLease {
    pub fn generation(&self) -> ProofGeneration {
        self.abi.generation()
    }

    pub fn raw_m_bytes(&self) -> u64 {
        self.raw_m_bytes
    }

    pub fn replayed(&self) -> &Replayed {
        &self.replayed
    }

    pub fn failure_latch(&self) -> &DeviceTable<u32> {
        &self.failure_latch
    }

    pub fn retained_count(&self) -> usize {
        self.retained.len()
    }

    pub(crate) fn share_rows(&self) -> RowsClaim {
        self.claimed.share()
    }

    pub(crate) fn claimed_rows(&self) -> usize {
        self.claimed.rows()
    }

    pub(crate) fn into_trace_parts(self) -> (ClaimedRows, ResidentRowRetention) {
        (
            self.claimed,
            ResidentRowRetention {
                _replayed: self.replayed,
                _failure_latch: self.failure_latch,
                _retained: self.retained,
                _abi: self.abi,
                _raw_m_bytes: self.raw_m_bytes,
            },
        )
    }

    #[cfg_attr(
        any(not(test), feature = "cuda", not(feature = "test-utils")),
        expect(dead_code, reason = "consumed by I3/T2")
    )]
    pub(crate) fn abi(&self) -> &JointInputAbi {
        &self.abi
    }

    pub fn verify_context(&self, ctx: &ProofContext) -> Result<(), FoldedWhirError> {
        if !self.claimed.belongs_to(ctx.whir_workspace()) || self.abi.verify_context(ctx).is_err() {
            return Err(FoldedWhirError::Binding);
        }
        Ok(())
    }

    /// Submits a keyed joint graph capture bound to this lease's expected
    /// [`Manifest`] verified against the observed `actual` [`Manifest`] via
    /// [`Manifest::verify`] (including canonical [`Joint::windows`]) and active
    /// grind difficulties.
    #[cfg_attr(
        any(not(test), feature = "cuda", not(feature = "test-utils")),
        expect(dead_code, reason = "consumed by T2 joint capture")
    )]
    pub(crate) fn submit_joint_graph(
        &self,
        schedule: &PreparedSchedule<'_>,
        expected_topology: &CaptureTopology,
        actual: &Manifest,
        extra_grind_bits: &[u32],
        stream: Handle,
        enqueue: impl FnOnce() -> Result<Status, ScheduleError>,
    ) -> Result<Status, PreparationError> {
        self.verify_context(schedule.context())?;
        let manifest = self.abi.verify_manifest(expected_topology, actual)?;
        Ok(schedule.submit_keyed_graph(&manifest, extra_grind_bits, stream, enqueue)?)
    }

    /// Submits a bounded cooperative least-nonce search (pruning `bits == 0`),
    /// requiring nonzero grinds to target this lease's retained failure latch.
    #[cfg_attr(
        any(not(test), feature = "cuda", not(feature = "test-utils")),
        expect(dead_code, reason = "consumed by T2/C2 grind hooks")
    )]
    pub(crate) fn submit_joint_grind(
        &self,
        schedule: &PreparedSchedule<'_>,
        bits: u32,
        out_nonce: Handle,
        failure_latch: Handle,
        failure_bit: u32,
        stream: Handle,
    ) -> Result<Status, PreparationError> {
        self.verify_context(schedule.context())?;
        if bits != 0 && failure_latch != self.failure_latch.device_mut() {
            return Err(PreparationError::Envelope {
                reason: "grind failure_latch does not match lease's retained failure latch",
            });
        }
        Ok(schedule.submit_bounded_grind(bits, out_nonce, failure_latch, failure_bit, stream)?)
    }
}
