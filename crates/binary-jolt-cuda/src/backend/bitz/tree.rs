pub(crate) mod batch;
mod joint;
pub(crate) use self::joint::abi::{AbsenceReceipt, BridgeExit, RegistrationReceipt};
pub(crate) use self::joint::plan::JointPlan;
#[cfg(all(test, feature = "test-utils"))]
#[path = "tree/ticks/tests.rs"]
mod tick_tests;
mod ticks;
pub(crate) use self::ticks::Front;

use binary_jolt_prover::bitz::exponent::BitzProof;
use binary_jolt_transcript::schedule::{
    replay_stream, Channel, EndState, Failure, FieldSource, Op, Output, Schedule, ValueRange,
    Values,
};
use binary_jolt_verifier::bitz::exponent::batch::{Batch, BatchLayer, ARITY, ARITY_LOG};
use binary_jolt_verifier::bitz::exponent::gkr::{child_point, combine_children, product};
use binary_jolt_verifier::bitz::exponent::proof::ProofWriter;
use binary_jolt_verifier::bitz::exponent::{bind_terminal_partials, terminal_root, PublicInput};
use binary_jolt_verifier::bitz::generator::{partial_bases, RowBases};
use binary_jolt_verifier::bitz::plan::{Levels, TreeShape};
#[cfg(feature = "cuda")]
use binary_jolt_verifier::chains::Chains;
use binary_jolt_verifier::points::{eq_index, equality_table};
use binary_jolt_verifier::transcript::bind_derived_clear_hook;
use binary_jolt_verifier::transcript::{BinaryJoltTranscript, PreparedTranscript};
use jolt_field::F128;
use jolt_poly::{eval_round_wire, WireFormat};
use std::ffi::c_void;

use crate::bitz::launch::BitzBitViewArgs;
use crate::bitz::tree::folded::{self, FoldedForestLayout, NativeLayer, PendingRoot};
use crate::bitz::tree::launch::{TreeArgs, TreeStep};
use crate::device::schedule::{submit_graph, Producer, ProducerStep, SchedulePlan, TailMode};
use crate::device::{DeviceTable, ProofContext, Shape, TableId};

use self::batch::{
    interpolation, BatchPhase, BatchRound, ForestPhase, ForestRound, PreviousRound,
    FOREST_STATE_FIELDS, GLOBAL_STATE_FIELDS, MATRIX_FIELDS, NATIVE_CHILDREN_FIRST,
};
use self::joint::abi::{ScheduleArenaLayout, PLAN_REGION_BYTES};
#[cfg(feature = "cuda")]
use self::joint::{
    abi::{JointCaptureKey, JointError, JointInvocation, LeaseRange, TransferCounters},
    device::{
        JointCaptureTargets, ResidentBitzBatch, ResidentJointDispatch, ResidentKeccakBinding,
        TickContextBinding,
    },
    drain::{drain_and_encode, ResidentDrain},
    plan::GraphCache,
};
use super::{device_error, BitzError};
use crate::device::BITZ_FRONT;

/// Single-owner BitZ row-base derivation shared by resident tree execution and
/// host qualification tests.
pub(super) fn row_bases(input: &PublicInput<'_, '_>) -> Result<Vec<RowBases>, BitzError> {
    if input.levels.is_empty() {
        return Ok(Vec::new());
    }
    Ok(input
        .levels
        .as_slice()
        .iter()
        .zip(input.level_tensors()?)
        .zip(input.row_sources())
        .map(|((level, tensor), source)| {
            RowBases::new(&input.prime, &tensor, usize::from(level.r()), source)
        })
        .collect())
}

const ZERO: F128 = F128::from_raw(0);
const ONE: F128 = F128::from_raw(1);
type FieldTable = DeviceTable<F128>;

#[derive(Debug)]
pub(super) struct TreeLayout {
    forests: Vec<ForestLayout>,
    layers: Vec<LayerLayout>,
    batch: [TableId<F128>; 7],
    ticks_plan: TableId<u8>,
    ticks_arena: TableId<u8>,
}

#[cfg(feature = "cuda")]
#[expect(
    dead_code,
    reason = "CUDA T2 resident joint tick arguments for control-plane forests"
)]
pub(in crate::backend) struct ResidentJointArgs<'a> {
    pub(super) chains: Chains<'a>,
    pub(super) front: Front,
    pub(super) cache: &'a mut GraphCache,
    pub(super) key: JointCaptureKey,
    pub(super) invocation: JointInvocation,
    pub(super) leases: &'a [LeaseRange],
    pub(super) keccak: ResidentKeccakBinding<'a>,
    pub(super) bitz_batch: ResidentBitzBatch,
    pub(super) bitz_global: &'a FieldTable,
    pub(super) bitz_slots: &'a FieldTable,
    pub(super) bitz_point_addr: u64,
    pub(super) bitz_roots_addr: u64,
    pub(super) bitz_leaves_addr: u64,
    pub(super) bitz_point_len: u32,
    pub(super) k_y_vars: u32,
    pub(super) k_rounds: u32,
    pub(super) active_bitz_layer: u32,
    pub(super) active_keccak_layer: u32,
    pub(super) tick_bytes_out: Option<&'a mut Vec<u8>>,
    pub(super) transfers_out: Option<&'a mut TransferCounters>,
}

#[derive(Debug)]
struct ForestLayout {
    table: usize,
    shape: TreeShape,
    bases: Bases,
    layout: FoldedForestLayout,
}

#[derive(Clone, Copy, Debug)]
enum Bases {
    Rows,
    Partials,
}

#[derive(Debug)]
struct LayerLayout {
    schedule: Schedule,
    commands: SchedulePlan,
    values: u32,
    producers: Vec<usize>,
    bits: Vec<u32>,
}

impl LayerLayout {
    fn declare(shape: &mut Shape, layer: BatchLayer) -> Result<Self, BitzError> {
        let rounds = layer.parent_vars();
        let values = u32::try_from(rounds + ARITY).map_err(device_error)?;
        let mut schedule = Schedule::builder(values, 0, rounds as u32);
        let mut producers = Vec::with_capacity(rounds + 1);
        let mut bits = Vec::with_capacity(rounds);
        for round in 0..=rounds {
            let last = round == rounds;
            producers.push(3 * round);
            schedule
                .push(Op::Absorb {
                    channel: if last {
                        Channel::Public
                    } else {
                        Channel::Private
                    },
                    values: ValueRange {
                        start: rounds as u32,
                        len: ARITY as u32,
                    },
                    source: FieldSource::Computed,
                })
                .map_err(|_| BitzError::Shape)?;
            if !last {
                let difficulty = layer
                    .round_grind_bits::<BinaryJoltTranscript>(round)
                    .map_err(device_error)?;
                bits.push(difficulty);
                schedule
                    .push(Op::Grind {
                        bits: difficulty,
                        nonce: round as u32,
                    })
                    .map_err(|_| BitzError::Shape)?;
                schedule
                    .push(Op::Squeeze {
                        into: ValueRange {
                            start: round as u32,
                            len: 1,
                        },
                    })
                    .map_err(|_| BitzError::Shape)?;
            }
        }
        let schedule = schedule.build(None).map_err(|_| BitzError::Shape)?;
        let commands = SchedulePlan::new(shape, schedule.clone())?;
        Ok(Self {
            schedule,
            commands,
            values,
            producers,
            bits,
        })
    }
}

impl TreeLayout {
    pub(super) fn declare(shape: &mut Shape, levels: &Levels) -> Result<Self, BitzError> {
        let batch = Batch::new(levels);
        let mut forests = Vec::new();
        for (index, level) in levels.as_slice().iter().enumerate() {
            for (table, tree, bases) in std::iter::once((index, level.left(), Bases::Rows)).chain(
                level
                    .right()
                    .map(|right| (index + 1, right, Bases::Partials)),
            ) {
                let layout = FoldedForestLayout::declare(shape, tree, BITZ_FRONT)
                    .map_err(BitzError::Device)?;
                forests.push(ForestLayout {
                    table,
                    shape: tree,
                    bases,
                    layout,
                });
            }
        }
        let layers = batch
            .layers()
            .map(|layer| LayerLayout::declare(shape, layer))
            .collect::<Result<Vec<_>, _>>()?;
        let (batch, _) = folded::declare_batch(shape, BITZ_FRONT, batch)?;
        let arena_layout = ScheduleArenaLayout::pack(0, false).map_err(device_error)?;
        // Immutable joint tick command image lives across all stages so later scratch writes never
        // overwrite commands reused by warm graph replay.
        let ticks_plan = shape.table(PLAN_REGION_BYTES as usize, 0..=u32::MAX)?;
        let ticks_arena =
            shape.table(arena_layout.total_bytes as usize, BITZ_FRONT..=BITZ_FRONT)?;
        Ok(Self {
            forests,
            layers,
            batch,
            ticks_plan,
            ticks_arena,
        })
    }

    #[cfg(all(test, feature = "test-utils"))]
    pub(super) fn tick_tables(&self) -> (TableId<u8>, TableId<u8>) {
        (self.ticks_plan, self.ticks_arena)
    }

    #[cfg(feature = "cuda")]
    #[expect(
        dead_code,
        unsafe_code,
        reason = "resident joint tick entry point launching checked ticks_device.cuh kernels for control-plane forests"
    )]
    pub(super) fn prove_with_ticks(
        &self,
        ctx: &ProofContext,
        levels: &Levels,
        mut args: ResidentJointArgs<'_>,
    ) -> Result<BitzProof, BitzError> {
        ResidentJointDispatch::preload(ctx)?;
        let plan =
            JointPlan::lower(args.chains, levels, args.front, 0, false).map_err(device_error)?;
        let key_snapshot = args.key.clone();
        let (plan_table, arena_table, reused, prep_transfers) = ResidentJointDispatch::stage_arena(
            ctx,
            self.ticks_plan,
            self.ticks_arena,
            args.cache,
            args.key,
            &plan,
            args.invocation,
            args.leases,
        )
        .map_err(device_error)?;
        if args.bitz_batch.layers.len() != self.layers.len()
            || args.bitz_global.len() < GLOBAL_STATE_FIELDS
            || args.bitz_slots.len() < self.forests.len().max(1) * ARITY
        {
            return Err(BitzError::Shape);
        }
        let global_addr = args.bitz_global.lease.address() as u64;
        let slots_addr = args.bitz_slots.lease.address() as u64;
        let device_bindings = [
            plan_table.lease.address() as u64,
            arena_table.lease.address() as u64,
            global_addr,
            slots_addr,
            args.bitz_batch.metadata_addr,
            args.bitz_batch.matrices_addr,
            args.bitz_batch.states_addr,
            args.bitz_batch.replies_addrs[0],
            args.bitz_batch.replies_addrs[1],
            args.bitz_point_addr,
            args.bitz_roots_addr,
            args.bitz_leaves_addr,
            args.keccak.common_addr,
            args.keccak.duplex_addr,
            args.keccak.k_status_addr,
            args.keccak.k_old_eq_addr,
            args.keccak.k_weight_addr,
            args.keccak.k_kappa_addr,
        ];
        JointPlan::validate_device_bindings(&key_snapshot, &device_bindings)
            .map_err(device_error)?;
        let (dev_ctx, arena_addrs) = ResidentJointDispatch::bind_arena(
            &plan_table,
            &arena_table,
            &plan,
            TickContextBinding {
                bitz_point_addr: args.bitz_point_addr,
                bitz_global_addr: global_addr,
                bitz_point_len: args.bitz_point_len,
                k_y_vars: args.k_y_vars,
                k_rounds: args.k_rounds,
                active_bitz_layer: args.active_bitz_layer,
                active_keccak_layer: args.active_keccak_layer,
            },
        )
        .map_err(device_error)?;
        let header = plan.header(args.invocation);
        let plan_fields = plan_table.ordered_fields();
        let arena_fields = arena_table.ordered_fields();
        let mut outcome: Option<Result<(TransferCounters, ResidentDrain), JointError>> = None;
        let launch_res = ctx.launch(
            "BitZ joint tick execution",
            [
                &plan_fields,
                &arena_fields,
                args.bitz_global,
                args.bitz_slots,
            ]
            .into_iter(),
            |stream| {
                let result: Result<(TransferCounters, ResidentDrain), JointError> = (|| {
                    // SAFETY: `stream` is live and all leased tables stay live through sync.
                    unsafe {
                        ResidentJointDispatch::init_invocation(
                            stream,
                            &dev_ctx,
                            &arena_addrs,
                            &header,
                            args.keccak.common_addr,
                        )?;
                    }
                    let targets = JointCaptureTargets {
                        plan: &plan,
                        ctx: &dev_ctx,
                        challenges_addr: arena_addrs.challenges,
                        bitz_roots_addr: args.bitz_roots_addr,
                        bitz_leaves_addr: args.bitz_leaves_addr,
                        bitz_claim_addr: global_addr,
                        children_addr: slots_addr,
                        bitz_batch: &args.bitz_batch,
                        keccak: &mut args.keccak,
                    };
                    // SAFETY: `stream` is non-capturing and all leases stay live through drain.
                    let (mut counters, drain) = unsafe {
                        ResidentJointDispatch::execute_and_drain(
                            stream,
                            args.cache,
                            targets,
                            &arena_addrs,
                            args.invocation.proof_generation,
                            reused,
                        )?
                    };
                    counters.cold_h2d_bytes = counters
                        .cold_h2d_bytes
                        .saturating_add(prep_transfers.cold_h2d_bytes);
                    Ok((counters, drain))
                })(
                );
                let code = i32::from(result.is_err());
                outcome = Some(result);
                code
            },
        );
        let (transfers, drain) = if let Some(res) = outcome {
            let pair = res.map_err(device_error)?;
            launch_res?;
            pair
        } else {
            launch_res?;
            return Err(BitzError::ScheduleReceipt);
        };
        let encoded = drain_and_encode(
            &plan,
            &drain,
            args.invocation.proof_generation,
            reused,
            transfers,
        )
        .map_err(device_error)?;
        if encoded.transfers.proof_drain_bytes != plan.total_tick_and_bitz_drain_bytes()
            || encoded.transfers.receipt_drain_bytes != arena_addrs.receipt_drain_bytes()
            || (plan.has_shared() && encoded.tick_bytes.is_empty())
        {
            return Err(BitzError::ScheduleReceipt);
        }
        if let Some(out) = args.tick_bytes_out {
            *out = encoded.tick_bytes;
        }
        if let Some(out) = args.transfers_out {
            *out = encoded.transfers;
        }
        Ok(BitzProof {
            bytes: encoded.bitz_bytes,
            claims: Vec::new(),
        })
    }

    pub(super) fn prove<'a, T: PreparedTranscript>(
        &self,
        ctx: &'a ProofContext,
        input: &PublicInput<'_, '_>,
        partials: &[u128],
        tables: impl Fn(usize) -> Result<(BitzBitViewArgs, Vec<&'a FieldTable>), BitzError>,
        transcript: &mut T,
        out: &mut Output,
    ) -> Result<BitzProof, BitzError> {
        let Some(terminal) = input.levels.terminal() else {
            return Ok(BitzProof {
                bytes: Vec::new(),
                claims: Vec::new(),
            });
        };
        let batch = Batch::new(input.levels);
        let row_bases = row_bases(input)?;
        for value in partials {
            out.append("bitz.partial", "u128", &value.to_le_bytes());
        }
        bind_terminal_partials(transcript, partials).map_err(device_error)?;
        let mut writer = ProofWriter::default();
        let columns = draw(
            batch.column_log(),
            batch.root_grind_bits::<T>()?,
            &mut writer,
            transcript,
            out,
        )?;
        let (forests, mut native) = tracing::info_span!("bitz.exponent_forest").in_scope(|| {
            let [_, _, _, _, slots, _, _] = self.batch;
            let roots = ctx.reserve(slots, self.forests.len())?;
            let staged = self
                .forests
                .iter()
                .enumerate()
                .map(
                    |(
                        index,
                        &ForestLayout {
                            table,
                            shape,
                            bases,
                            ref layout,
                        },
                    )| {
                        let (bits, inputs) = tables(table)?;
                        let bases: &[F128] = match bases {
                            Bases::Rows => &row_bases[table].bases,
                            Bases::Partials => partial_bases(),
                        };
                        layout
                            .stage(
                                ctx,
                                bits,
                                &inputs,
                                bases,
                                &columns[..shape.column_log() as usize],
                                (&roots, index),
                            )
                            .map_err(BitzError::Device)
                    },
                )
                .collect::<Result<Vec<_>, _>>()?;
            let tables = staged.iter().flat_map(PendingRoot::inputs);
            ctx.launch("BitZ forest roots", tables.chain([&roots]), |stream| {
                submit_graph(stream, || {
                    folded::enqueue_setup(stream, staged.iter().flat_map(|root| &root.setup))
                })
            })?;
            let native = roots.to_host()?;
            let forests = staged
                .into_iter()
                .map(|root| root.forest)
                .collect::<Vec<_>>();
            Ok::<_, BitzError>((forests, native))
        })?;
        if native
            .as_chunks::<2>()
            .0
            .iter()
            .any(|[left, right]| left != right)
        {
            return Err(BitzError::Shape);
        }
        let roots = native
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| pair[0])
            .collect::<Vec<_>>();
        let target = terminal_root(
            &equality_table(&columns[..terminal.left().column_log() as usize])
                .map_err(device_error)?,
            partials,
        );
        if native.last() != Some(&target) {
            return Err(BitzError::Shape);
        }
        writer.values(&roots);
        out.fields("bitz.roots", &roots);
        batch.bind_roots(transcript, &roots)?;
        let slots = draw(
            batch.slot_log(),
            batch.slot_grind_bits::<T>()?,
            &mut writer,
            transcript,
            out,
        )?;
        let mut claim = batch.root_claim(&slots, &roots, target)?;
        let mut point = columns;
        point.extend(slots);
        let native_columns = self
            .forests
            .iter()
            .map(|forest| forest.shape.column_log() as usize)
            .collect::<Vec<_>>();
        for (layer, schedule) in batch.layers().zip(&self.layers) {
            let _span = tracing::info_span!("bitz.exponent_layer").entered();
            let (columns, rest) = point.split_at(batch.column_log());
            let (rows, slots) = rest.split_at(layer.parent_rows());
            let mut natives = forests
                .iter()
                .zip(&self.forests)
                .map(|(forest, ForestLayout { shape, .. })| {
                    let local_layers = usize::from(shape.row_log()).div_ceil(ARITY_LOG);
                    let local_layer = layer
                        .index()
                        .checked_sub(batch.row_log() / ARITY_LOG - local_layers);
                    forest
                        .layer(local_layer, &columns[..shape.column_log() as usize], rows)
                        .map_err(BitzError::Device)
                })
                .collect::<Result<Vec<_>, _>>()?;
            let LayerResult {
                bound,
                combined,
                children,
            } = self.run_layer(
                ctx,
                schedule,
                &mut natives,
                LayerInput {
                    native_columns: &native_columns,
                    coordinates: [columns, rows, slots],
                    roots: &native,
                    claim,
                },
                transcript,
                (&mut writer, out),
            )?;
            let _span = tracing::info_span!("bitz.grind_child").entered();
            let selector = draw(
                ARITY_LOG,
                layer.child_grind_bits::<T>()?,
                &mut writer,
                transcript,
                out,
            )?;
            for ((value, layer), children) in native.iter_mut().zip(natives).zip(children) {
                let arity = layer.arity();
                *value = combine_children(&children[..arity], &selector[..arity.ilog2() as usize]);
            }
            claim = combine_children(&combined, &selector);
            point = child_point(&bound, batch.column_log(), &selector);
        }
        batch.check_leaf_claim(&point, &native, claim)?;
        writer.values(&native);
        out.fields("bitz.leaves", &native);
        batch.bind_leaves(transcript, &native)?;
        let claims = batch.bit_claims(&point, &native, partials, &row_bases)?;
        Ok(BitzProof {
            bytes: writer.finish(),
            claims,
        })
    }
}

fn draw<T: PreparedTranscript>(
    count: usize,
    bits: u32,
    writer: &mut ProofWriter,
    transcript: &mut T,
    out: &mut Output,
) -> Result<Vec<F128>, BitzError> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let nonce = transcript.public_grind(bits).map_err(device_error)?;
    writer.nonce(bits, nonce)?;
    if let Some(word) = nonce {
        out.append("bitz", "nonce", &word.to_le_bytes());
    }
    transcript.challenge_vector(count).map_err(device_error)
}

struct RoundJob {
    native: Vec<(TreeStep, Option<usize>)>,
    challenge: Option<usize>,
    records: usize,
    matrix: usize,
    slot_eq: usize,
    active_slots: usize,
    phase: BatchPhase,
    at_one: bool,
}

struct LayerProducer<'a> {
    tables: Vec<&'a FieldTable>,
    setup: Vec<TreeArgs>,
    jobs: &'a [RoundJob],
    indices: &'a [usize],
    metadata: &'a FieldTable,
    matrices: &'a FieldTable,
    states: &'a FieldTable,
    global: &'a FieldTable,
    slots: &'a FieldTable,
    replies: [&'a FieldTable; 2],
    forest_count: usize,
}

#[expect(
    unsafe_code,
    reason = "clears a leased round reply table on the captured stream"
)]
unsafe extern "C" {
    #[link_name = "cudaMemsetAsync"]
    pub(super) fn clear_on(data: *mut c_void, value: i32, bytes: usize, stream: *mut c_void)
        -> i32;
}

impl Producer for LayerProducer<'_> {
    fn inputs(&self) -> &[&FieldTable] {
        &self.tables
    }

    #[expect(
        unsafe_code,
        reason = "all graph pointers are derived from checked table and draw leases"
    )]
    fn enqueue(&self, step: ProducerStep<'_>) -> Result<(i32, u8), Failure> {
        let round = self
            .indices
            .binary_search(&step.index())
            .map_err(|_| Failure::Sink)?;
        let job = &self.jobs[round];
        let (output, stream) = step.destination();
        if round == 0 {
            let status = folded::enqueue_setup(stream, self.setup.iter());
            if status != 0 {
                return Ok((status, 0));
            }
        }
        let challenge = |round: Option<usize>| -> Result<u64, Failure> {
            round
                .map(|round| {
                    let scalar = step.challenge(round).ok_or(Failure::Challenge)?;
                    Ok(step.scalar(scalar)?.0.addr() as u64)
                })
                .transpose()
                .map(|slot| slot.unwrap_or(0))
        };
        let pointer = |table, offset| step.input(table).map(|p| (p.addr() + offset * 16) as u64);
        let replies = self.replies[round % 2];
        let raw = pointer(replies, 0)?;
        let clear = pointer(self.replies[1 - round % 2], 0)?;
        let native = job
            .native
            .iter()
            .map(|&(mut native, draw)| {
                native.rho_slot = challenge(draw)?;
                Ok(native)
            })
            .collect::<Result<Vec<_>, Failure>>()?;
        if !native.is_empty() {
            // SAFETY: `replies` spans the entire destination and the stream orders its consumers.
            let status = unsafe { clear_on(replies.device_mut(), 0, replies.len() * 16, stream) };
            if status != 0 {
                return Ok((status, 0));
            }
            let status = folded::enqueue(stream, &native, raw, clear, replies.len() as u32);
            if status != 0 {
                return Ok((status, 0));
            }
        }
        let args = BatchRound {
            metadata: pointer(self.metadata, job.records)?,
            states: pointer(self.states, 0)?,
            replies: raw,
            slots: pointer(self.slots, 0)?,
            global: pointer(self.global, 0)?,
            forest_matrices: pointer(self.matrices, job.matrix)?,
            matrix: pointer(
                self.matrices,
                job.matrix + self.forest_count * MATRIX_FIELDS,
            )?,
            challenge: challenge(job.challenge)?,
            equality: pointer(self.matrices, job.slot_eq)?,
            output: output.addr() as u64,
            forests: self.forest_count as u32,
            active_slots: job.active_slots as u32,
            phase: job.phase,
            endpoint_one: u32::from(job.at_one),
        };
        // SAFETY: all inputs and their exact extents belong to this graph.
        Ok((unsafe { batch::launch(stream, &args) }, 0))
    }
}

struct LayerInput<'a> {
    native_columns: &'a [usize],
    coordinates: [&'a [F128]; 3],
    roots: &'a [F128],
    claim: F128,
}

struct LayerResult {
    bound: Vec<F128>,
    combined: [F128; ARITY],
    children: Vec<[F128; ARITY]>,
}

impl TreeLayout {
    fn run_layer<T: PreparedTranscript>(
        &self,
        ctx: &ProofContext,
        schedule: &LayerLayout,
        forests: &mut [NativeLayer<'_>],
        LayerInput {
            native_columns,
            coordinates: [columns, rows, slots],
            roots,
            mut claim,
        }: LayerInput<'_>,
        transcript: &mut T,
        (writer, out): (&mut ProofWriter, &mut Output),
    ) -> Result<LayerResult, BitzError> {
        let prepare = tracing::info_span!("bitz.exponent_layer.prepare").entered();
        let count = forests.len();
        let axes = columns.len() + rows.len();
        let point = columns
            .iter()
            .chain(rows)
            .chain(slots)
            .copied()
            .collect::<Vec<_>>();
        let rounds = point.len() + 1;
        let mut metadata = Vec::with_capacity(2 * count * rounds);
        let mut matrices =
            Vec::with_capacity(MATRIX_FIELDS * (count + 1) * rounds + count.next_power_of_two());
        let mut jobs = Vec::with_capacity(rounds);
        let weights = (0..count)
            .map(|index| eq_index(slots, index).map_err(device_error))
            .collect::<Result<Vec<_>, _>>()?;
        let mut last_native = vec![None; count];
        let mut captured = vec![false; count];
        let mut active_slots = 0usize;
        for round in 0..=point.len() {
            let coordinate = point.get(round).copied().unwrap_or(ZERO);
            let phase = if round == point.len() {
                BatchPhase::Finish
            } else if round < axes {
                BatchPhase::Forest
            } else {
                BatchPhase::Slot
            };
            let mut job = RoundJob {
                native: Vec::with_capacity(count),
                challenge: round.checked_sub(1),
                records: metadata.len(),
                matrix: matrices.len(),
                slot_eq: 0,
                active_slots,
                phase,
                at_one: coordinate == ZERO,
            };
            // Interpolation depends only on the round coordinate and arity.
            let batch_matrix = interpolation(ARITY, coordinate).map_err(device_error)?;
            for (index, forest) in forests.iter_mut().enumerate() {
                let cols = native_columns[index];
                let rs = forest.point.len() - cols;
                let arity = forest.arity();
                let native =
                    |round| round < cols || (columns.len()..columns.len() + rs).contains(&round);
                let is_native = native(round);
                let children = round >= columns.len() + rs;
                let capture = children && !captured[index];
                let previous = match round.checked_sub(1) {
                    Some(prev) if native(prev) => PreviousRound::Native,
                    Some(prev) if prev >= columns.len() + rs => PreviousRound::Padding,
                    _ => PreviousRound::None,
                };
                let mask_start = if children {
                    (round + 1).saturating_sub(columns.len())
                } else {
                    rs
                };
                let padding = rows.get(mask_start..).unwrap_or(&[]);
                let weight = weights[index] * padding.iter().map(|&x| ONE + x).product::<F128>();
                metadata.extend(
                    ForestRound {
                        weight,
                        phase: if is_native {
                            ForestPhase::Native
                        } else if children {
                            ForestPhase::Children
                        } else {
                            ForestPhase::Claim
                        },
                        previous,
                        arity: arity as u32,
                        capture_children: capture,
                    }
                    .encode(),
                );
                if is_native || capture {
                    let draw = last_native[index];
                    let step = forest
                        .step(draw.is_some(), capture, (index * ARITY) as u32)
                        .map_err(device_error)?;
                    job.native.push((step, draw));
                    last_native[index] = Some(round);
                    captured[index] |= capture;
                }
                matrices.extend(if !is_native {
                    [ZERO; MATRIX_FIELDS]
                } else if arity == ARITY {
                    batch_matrix
                } else {
                    interpolation(arity, coordinate).map_err(device_error)?
                });
            }
            matrices.extend(batch_matrix);
            job.slot_eq = matrices.len();
            if (axes..point.len()).contains(&round) {
                active_slots = if active_slots == 0 {
                    count
                } else {
                    active_slots.div_ceil(2)
                };
                for i in 0..active_slots.div_ceil(2) {
                    matrices.push(eq_index(&slots[round - axes + 1..], i).map_err(device_error)?);
                }
            }
            jobs.push(job);
        }
        drop(prepare);
        let [meta, matrix, state, globals, slot, first, second] = self.batch;
        let metadata = DeviceTable::from_host(ctx, meta, &metadata)?;
        let matrices = DeviceTable::from_host(ctx, matrix, &matrices)?;
        let mut states = vec![ZERO; roots.len() * FOREST_STATE_FIELDS];
        for (row, &root) in states
            .as_chunks_mut::<FOREST_STATE_FIELDS>()
            .0
            .iter_mut()
            .zip(roots)
        {
            row[0] = root;
            row[NATIVE_CHILDREN_FIRST - 1] = ONE;
        }
        let states = DeviceTable::from_host(ctx, state, &states)?;
        let mut global = [ZERO; GLOBAL_STATE_FIELDS];
        global[0] = claim;
        let global = DeviceTable::from_host(ctx, globals, &global)?;
        let slot_table = ctx.reserve(slot, count * ARITY)?;
        let replies = [
            ctx.reserve(first, count * ARITY)?,
            ctx.reserve(second, count * ARITY)?,
        ];
        let producer = LayerProducer {
            tables: forests
                .iter()
                .flat_map(NativeLayer::inputs)
                .chain([
                    &metadata,
                    &matrices,
                    &states,
                    &global,
                    &slot_table,
                    &replies[0],
                    &replies[1],
                ])
                .collect(),
            setup: forests
                .iter()
                .flat_map(|forest| forest.setup.iter().copied())
                .collect(),
            indices: &schedule.producers,
            jobs: &jobs,
            metadata: &metadata,
            matrices: &matrices,
            states: &states,
            global: &global,
            slots: &slot_table,
            replies: replies.each_ref(),
            forest_count: count,
        };
        if !point.is_empty() {
            bind_derived_clear_hook(transcript, &claim);
        }
        let transcript = transcript.integer_prover_transcript();
        let start = EndState::capture(transcript).map_err(|_| BitzError::ScheduleReceipt)?;
        let mut values = Values::new(vec![None; schedule.values as usize], Vec::new());
        let run = tracing::info_span!("bitz.exponent_layer.graph").in_scope(|| {
            schedule
                .commands
                .prepare(ctx)?
                .run(&start, &values, &producer, TailMode::Graph)
        })?;
        let replay_span = tracing::info_span!("bitz.exponent_layer.replay").entered();
        let mut computed = run.records.computed.iter().copied();
        let reduced = replay_stream(
            &schedule.schedule,
            transcript,
            &mut values,
            &run,
            &[],
            |_, _| computed.next().ok_or(Failure::MissingRecord),
            out,
        )
        .map_err(|_| BitzError::ScheduleReceipt)?;
        let (records, leftover) = run.records.computed.as_chunks::<ARITY>();
        if reduced.is_some() || records.len() != point.len() + 1 || !leftover.is_empty() {
            return Err(BitzError::ScheduleReceipt);
        }
        let (combined, rounds) = records.split_last().ok_or(BitzError::ScheduleReceipt)?;
        let challenges = run.records.squeezed;
        for (((wire, &tau), &rho), (&bits, &nonce)) in rounds
            .iter()
            .zip(&point)
            .zip(&challenges)
            .zip(schedule.bits.iter().zip(&run.records.nonces))
        {
            claim = eval_round_wire(WireFormat::EqFactored { tau }, wire, claim, rho);
            writer.values(wire);
            writer.nonce(bits, nonce)?;
        }
        if claim != product(combined) {
            return Err(BitzError::Shape);
        }
        writer.values(combined);
        drop(replay_span);
        let children = states
            .to_host()?
            .as_chunks::<FOREST_STATE_FIELDS>()
            .0
            .iter()
            .map(|state| std::array::from_fn(|i| state[NATIVE_CHILDREN_FIRST + i]))
            .collect();
        Ok(LayerResult {
            bound: challenges,
            combined: *combined,
            children,
        })
    }
}
