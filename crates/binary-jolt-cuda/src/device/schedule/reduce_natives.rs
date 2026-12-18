//! The standalone `reduce.cycles` producer for the four native members
//! (`bytecode_read_cycle`, `ram_ra_product`, `bits_reduction` and
//! `chunk_mirror`) over `cuda/device/reduce_natives.cu`, and the final
//! 256-column `BitsRow` evaluation at the batch point `r_6`.
//!
//! Each round sums the batched round polynomial over its cycle pairs. A pair
//! reads every factor as a linear form `v0 + X (v0 + v1)` and multiplies the
//! forms straight into coefficients, so a round needs no interpolation. The
//! first four or five rounds read the committed rows. The last of these
//! writes bank `a` at an eighth or a sixteenth of the cycles. Later rounds bind the previous
//! challenge as they read one bank and write the other. Every challenge is a
//! device read of the schedule's own draw, so a run enqueues the whole batch
//! without a host wait and reads back only at the batch boundary.
//!
//! The batching coefficients scale the member constants once, at round 0:
//! `β_bc` the bytecode folds, `β_ram` the RAM coefficients, `β_bits` the column
//! weights and `β_mirror` the mirror coefficients. The capture term of
//! `bytecode_read_cycle` is absent at this protocol version
//! ([`BytecodeReadCycle::capture_terms`]); a relation that carries one is refused.
//!
//! [`NativesDeclaration`] runs the standalone batch. It checks
//! the schedule op for op against the one the prover's `ClaimRecorder`
//! records for the layout, declares every table the run uses, and lowers
//! [`NativesPlan::lowered`]: the same transcript with the 256 column absorbs
//! coalesced into one message over the same slots, so the device copies the
//! columns once. That lowering also runs each round's wire absorb inside its
//! grind launch. At `log T = 26` one run is 96 graph nodes
//! ([`NativesDeclaration::graph_nodes`]).
//! A single preparation kernel builds the weighted lookup tables and the
//! split equality factors for each decoded round after round zero.
//!
//! Preparation uploads relation constants and takes either host rows or the
//! trace's committed device row lease. The caller supplies the rows and the
//! matching upstream relations and challenges, then replays the receipt on
//! the recorder's schedule and checks each relation output before using it.

use std::ffi::c_void;
use std::ops::RangeInclusive;
use std::ptr;

mod composite;
#[cfg(any(test, feature = "test-utils"))]
mod host;
mod inputs;
mod launch;
#[cfg(any(test, feature = "test-utils"))]
mod model;
#[cfg(feature = "cuda")]
pub(crate) use composite::PrelaunchedRound0;
pub use composite::{
    CompositeDeclaration, CompositeFamily, CompositeMembers, PreparedComposite, ReduceComposite,
};
#[cfg(any(test, feature = "test-utils"))]
pub use host::NativesHost;
pub(crate) use inputs::constants;
pub use inputs::NativesInputs;
pub(crate) use launch::{Cuda, NativesCore, NativesRegions};
pub use launch::{Kernels, Launch, NativesArgs};
#[cfg(any(test, feature = "test-utils"))]
pub use model::{Emulator, Memory};

use binary_jolt_arith::{BitsRow, Chunk, Layout, MAX_CHUNKS, SHEET_COLUMNS};
use binary_jolt_transcript::schedule::{
    BatchClaim, Channel, EndState, Error, ExtractionTranscript, Failure, FieldSource, Op,
    RoundEncoding, RoundForm, Run, Schedule, ValueRange, Values,
};
use binary_jolt_verifier::stages::reduce::cycles::bits_reduction::BitsReductionInputClaims;
use binary_jolt_verifier::stages::reduce::cycles::{
    BitsReduction, BytecodeReadCycle, ChunkMirror, RamRaProduct,
};
use jolt_field::F128;
use jolt_sumcheck::round_pow_bits;

use super::compile::Step;
use super::outer::{Region, Slots};
use super::{PreparedSchedule, Producer, ProducerStep, ScheduleError, SchedulePlan, TailMode};
use crate::device::ffi::{Handle, SUCCESS};
use crate::device::{DeviceTable, ProofContext, Shape, TableId};

/// Batch members, in declaration order: bytecode, RAM, Bits, mirror. Draws
/// `0..MEMBERS` are their batching coefficients.
pub const MEMBERS: usize = 4;
/// Maximum rounds that decode their factors from the committed rows.
pub const DECODED: usize = 5;
/// Rounds that reconstruct the equality factors from split tables.
const ANALYTIC_ROUNDS: usize = 12;
/// Chunks of one product side.
pub const SIDE_CHUNKS: usize = MAX_CHUNKS;
/// Mirror chunks: both product sides and the two `Pos` chunks.
pub const MIRROR_CHUNKS: usize = 2 * MAX_CHUNKS + 2;
/// The largest round degree: a full product side times its weight.
pub const MAX_DEGREE: usize = MAX_CHUNKS + 1;
/// Coefficients a round reduces, `c0..=c_MAX_DEGREE`.
pub const COEFFICIENTS: usize = MAX_DEGREE + 1;
/// Block partials a round kernel may write, as in `cuda/device/launch.cuh`.
pub const MAX_BLOCKS: usize = 4096;
/// Entries of one chunk table: the zero digit's weight, then one difference per
/// stored indicator.
pub const CHUNK_TABLE: usize = 64;
/// Four-column groups of one sheet, each with a 16-entry weight table.
pub const NIBBLES: usize = SHEET_COLUMNS / 4;
/// Entries of one nibble weight table.
pub const NIBBLE_TABLE: usize = NIBBLES * 16;
/// Factors before the chunk pairs: `E3, A3, E5, A5, Wb, Wr`.
pub const LEADING_FACTORS: usize = 6;
/// Round-challenge pointers a launch carries: `r_0..r_{log T - 1}`.
pub const MAX_ROUNDS: usize = 32;

/// Scratch offsets, in fields, as in `cuda/device/reduce_natives.cu`: block
/// partials, the grid counter, the scaled constants, the 256 column sums, then
/// the split equality table of `r_6`.
pub const SCRATCH_COUNTER: usize = MAX_BLOCKS * COEFFICIENTS;
/// The scaled constants: mirror coefficients, bytecode folds, RAM coefficients,
/// then the two nibble tables.
pub const SCRATCH_SCALED: usize = SCRATCH_COUNTER + 1;
/// Fields of the scaled constants.
pub const SCALED_FIELDS: usize = MIRROR_CHUNKS + 5 + 2 + 2 * NIBBLE_TABLE;
/// Contiguous chunk decode slots, stored separately from the nibble tables so
/// decoded rounds keep chunk weights compact in L1.
const CHUNK_DECODE_FIELDS: usize = (1 << (DECODED - 1)) * 2 * (SHEET_COLUMNS + MIRROR_CHUNKS);
/// Compact live-word nibble decode slots for the two legs.
const NIBBLE_DECODE_FIELDS: usize = (1 << (DECODED - 1)) * 2 * NIBBLE_TABLE;
/// The unweighted and weighted decode tables, source map, and mirror endpoints.
const DECODE_FIELDS: usize = CHUNK_DECODE_FIELDS + NIBBLE_DECODE_FIELDS + 14 + MIRROR_CHUNKS + 1;
/// The 256 column sums.
pub const SCRATCH_COLUMNS: usize = SCRATCH_SCALED + SCALED_FIELDS + DECODE_FIELDS;
/// The split equality table of the batch point.
pub const SCRATCH_POINT: usize = SCRATCH_COLUMNS + SHEET_COLUMNS;

/// Standalone bank budget in bytes per cycle. The original factor limit also
/// bounds the work per pair for standalone callers.
pub const BANK_BYTES_PER_CYCLE: usize = 224;
const MAX_STANDALONE_FACTORS: usize = BANK_BYTES_PER_CYCLE / 6;
/// Cycle variables from which the bank size is linear in the cycle count.
/// Below them each factor stride has a floor of two fields.
pub const BANK_FLOOR_BITS: usize = DECODED + 1;

const THREADS: u64 = 256;

/// Scratch fields a run at `log_t` owns. `log_t` is a checked
/// [`NativesLayout::log_t`], below [`MAX_ROUNDS`].
fn scratch_fields(log_t: usize) -> usize {
    let (lo, hi) = split(log_t);
    // Two carry terms, seven pairs of low factors, and three high equality tables.
    let equality = 2 + 14 * (1 << lo.saturating_sub(1)) + 3 * (1 << hi.saturating_sub(1));
    SCRATCH_POINT + (1 << lo) + (1 << hi) + equality
}

/// Low and high variable counts of a split equality table over `log_t` variables.
fn split(log_t: usize) -> (usize, usize) {
    (log_t / 2, log_t - log_t / 2)
}

/// The committed rows as fields: row `t` holds words 0 and 1 in field `2t`
/// and words 2 and 3 in field `2t + 1`, low word first.
fn row_fields(rows: &[BitsRow]) -> Vec<F128> {
    rows.iter()
        .flat_map(|row| {
            let pair = |lo: u64, hi: u64| F128::from_raw(u128::from(lo) | u128::from(hi) << 64);
            [pair(row[0], row[1]), pair(row[2], row[3])]
        })
        .collect()
}

/// What the producer does at one scheduled op.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativesStep {
    /// Round `round`, whose wire has `degree` coefficients.
    Round { round: usize, degree: usize },
    /// Columns `first..first + len` at slots from `slot`.
    Terminal { first: usize, len: usize, slot: u32 },
}

/// The native batch over `layout`, with private input claims and public
/// columns, that absorbs the 256 columns `per_absorb` at a time. Slots
/// `0..MEMBERS` hold the input claims, each absorbed alone, and
/// `MEMBERS..2 MEMBERS` the batching coefficients, each squeezed alone, in
/// declaration order. Round `k` absorbs a private plain wire of exactly the
/// layout's degree (the verifier's `binary_uniform` width), grinds nonce `k`
/// at that degree's difficulty and squeezes slot `2 MEMBERS + k`. The columns
/// follow on the public channel. At `per_absorb` 1 this is the schedule the
/// prover's `ClaimRecorder` records, whose final empty absorb records no op.
fn batch_schedule(layout: &NativesLayout, per_absorb: u32) -> Result<Schedule, ScheduleError> {
    let failed = |error: Error| ScheduleError::at(error.op_index, error.kind);
    let degree = layout.degree();
    let bits = round_pow_bits::<F128, ExtractionTranscript>(degree)
        .map_err(|_| ScheduleError::at(0, Failure::Difficulty))?;
    let single = |start: u32| ValueRange { start, len: 1 };
    let (members, log_t, columns) = (MEMBERS as u32, layout.log_t as u32, SHEET_COLUMNS as u32);
    let first = 2 * members + log_t;
    let inputs = (0..members).map(|k| Op::Absorb {
        channel: Channel::Private,
        values: single(k),
        source: FieldSource::Slots,
    });
    let coefficients = (members..2 * members).map(|k| Op::Squeeze { into: single(k) });
    let rounds = (0..log_t).flat_map(|round| {
        [
            Op::AbsorbRound {
                round,
                form: RoundForm::Plain { degree },
                encoding: RoundEncoding::Private,
            },
            Op::Grind { bits, nonce: round },
            Op::Squeeze {
                into: single(2 * members + round),
            },
        ]
    });
    let terminals = (0..columns)
        .step_by(per_absorb as usize)
        .map(|k| Op::Absorb {
            channel: Channel::Public,
            values: ValueRange {
                start: first + k,
                len: per_absorb.min(columns - k),
            },
            source: FieldSource::Computed,
        });
    let mut builder = Schedule::builder(first + columns, 0, log_t);
    for op in inputs.chain(coefficients).chain(rounds).chain(terminals) {
        builder.push(op).map_err(failed)?;
    }
    let claim = BatchClaim {
        inputs: ValueRange {
            start: 0,
            len: members,
        },
        coefficients: ValueRange {
            start: members,
            len: members,
        },
    };
    builder.build(Some(claim)).map_err(failed)
}

/// One producer op of [`NativesPlan::lowered`] and the step it runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlannedStep {
    /// The op's index in the lowered schedule.
    pub index: usize,
    /// The op a step must present to run.
    pub op: Op,
    /// What the producer does there.
    pub step: NativesStep,
}

/// The value-independent map from the native batch's schedule to producer
/// steps. It admits the recorder's schedule, whose 256 column absorbs each
/// carry one field, and runs [`Self::lowered`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativesPlan {
    layout: NativesLayout,
    lowered: Schedule,
    steps: Vec<PlannedStep>,
}

impl NativesPlan {
    /// Checks that `schedule` is exactly the recorder's native batch over
    /// `layout`, op for op, slot count for slot count and with the same batch
    /// claim (see [`batch_schedule`]). A schedule that differs anywhere,
    /// including at an op no step runs, is refused at the first differing op.
    pub fn new(schedule: &Schedule, layout: NativesLayout) -> Result<Self, ScheduleError> {
        let canonical = batch_schedule(&layout, 1)?;
        let (ops, expected) = (schedule.ops(), canonical.ops());
        let len = ops.len().max(expected.len());
        if let Some(index) = (0..len).find(|&k| ops.get(k) != expected.get(k)) {
            return Err(ScheduleError::at(index, Failure::TableShape));
        }
        if schedule.slot_counts() != canonical.slot_counts()
            || schedule.batch_claim() != canonical.batch_claim()
        {
            return Err(ScheduleError::at(ops.len(), Failure::ClaimShape));
        }
        Self::for_layout(layout)
    }

    fn for_layout(layout: NativesLayout) -> Result<Self, ScheduleError> {
        let lowered = batch_schedule(&layout, SHEET_COLUMNS as u32)?;
        let degree = layout.degree();
        let mut outputs = 0;
        let steps = (lowered.ops().iter().copied().enumerate())
            .filter_map(|(index, op)| {
                let step = match op {
                    Op::AbsorbRound { round, .. } => NativesStep::Round {
                        round: round as usize,
                        degree,
                    },
                    Op::Absorb {
                        values,
                        source: FieldSource::Computed,
                        ..
                    } if values.len != 0 => {
                        let len = values.len as usize;
                        outputs += len;
                        NativesStep::Terminal {
                            first: outputs - len,
                            len,
                            slot: values.start,
                        }
                    }
                    _ => return None,
                };
                Some(PlannedStep { index, op, step })
            })
            .collect();
        Ok(Self {
            layout,
            lowered,
            steps,
        })
    }

    /// The schedule a run executes: the recorder's, with the 256 column
    /// absorbs coalesced into one message over the same slots. The sponge
    /// absorbs the same bytes, so a receipt of it replays on the recorder's
    /// schedule.
    pub fn lowered(&self) -> &Schedule {
        &self.lowered
    }

    /// The step at op `index` of [`Self::lowered`], provided that op is `op`.
    /// The executor sizes a computed destination from that op's field count,
    /// so the check bounds every terminal write.
    pub fn step_for(&self, index: usize, op: Op) -> Result<NativesStep, Failure> {
        let at = (self.steps)
            .binary_search_by_key(&index, |planned| planned.index)
            .map_err(|_| Failure::Sink)?;
        (self.steps.get(at))
            .filter(|planned| planned.op == op)
            .map(|planned| planned.step)
            .ok_or(Failure::TableShape)
    }

    /// Each producer op of [`Self::lowered`] with its step, in op order.
    pub fn steps(&self) -> &[PlannedStep] {
        &self.steps
    }

    /// The number of cycle variables.
    pub fn log_t(&self) -> usize {
        self.layout.log_t
    }

    /// The layout the schedule was checked against.
    pub fn layout(&self) -> &NativesLayout {
        &self.layout
    }

    /// Kernels the step launches: round 0 also scales the constants, and the
    /// first terminal also evaluates the columns before its copy.
    fn kernels(&self, step: NativesStep) -> &'static [Launch] {
        match step {
            NativesStep::Round { round: 0, .. } => {
                &[Launch::Setup, Launch::Equality, Launch::Round]
            }
            NativesStep::Round { round, .. } if round < self.layout.decoded_rounds() => {
                &[Launch::Decode, Launch::Round]
            }
            NativesStep::Round { round, .. } if round < ANALYTIC_ROUNDS => {
                &[Launch::Equality, Launch::Round]
            }
            NativesStep::Round { .. } => &[Launch::Round],
            NativesStep::Terminal { first: 0, .. } => {
                &[Launch::Point, Launch::Columns, Launch::Copy]
            }
            NativesStep::Terminal { .. } => &[Launch::Copy],
        }
    }

    #[cfg(test)]
    fn degrees(&self) -> impl Iterator<Item = usize> + '_ {
        self.steps.iter().filter_map(|planned| match planned.step {
            NativesStep::Round { degree, .. } => Some(degree),
            NativesStep::Terminal { .. } => None,
        })
    }
}

/// Offsets into the constant table, as `NativesOffsets` in the CUDA source.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Offsets {
    /// Split equality tables of `r_3`, `r_4` and `r_5`, low half then high half.
    pub eq: [u32; 3],
    /// The mirror coefficients `μ_c`, in mirror chunk order.
    pub mu: u32,
    /// The five bytecode folds `[Router, Read, Val, Entry, Next]`.
    pub folds: u32,
    /// The RAM coefficients `[read, val]`.
    pub ram: u32,
    /// The `r_3` and `r_5` nibble weight tables.
    pub nibbles: [u32; 2],
    /// Direct tables followed by certified flips, [`CHUNK_TABLE`] entries per table.
    pub chunks: u32,
}

/// The value-independent geometry of the native members at `log_t`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativesLayout {
    log_t: usize,
    bytecode: usize,
    ram: usize,
    chunks: Vec<Chunk>,
    certified: u32,
    offsets: Offsets,
    fields: usize,
}

impl NativesLayout {
    /// Checks one sheet, at most [`SIDE_CHUNKS`] chunks per product side, a
    /// cycle count the launches index, and the standalone limit on factors.
    /// A refused layout keeps the CPU stage.
    pub fn new(layout: &Layout, log_t: usize) -> Result<Self, ScheduleError> {
        let layout = Self::for_arena(layout, log_t)?;
        if layout.factors() > MAX_STANDALONE_FACTORS {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        Ok(layout)
    }

    // The composite schedule declares both banks in the proof arena. Its
    // total allocation is checked by `fits` before the device allocates it.
    fn for_arena(layout: &Layout, log_t: usize) -> Result<Self, ScheduleError> {
        let chunks: Vec<_> = layout.chunks().collect();
        if chunks.len() > u32::BITS as usize {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        let certified = chunks.iter().enumerate().fold(0u32, |mask, (i, chunk)| {
            mask | (u32::from(chunk.needs_mirror()) << i)
        });
        let mirrors = certified.count_ones() as usize;
        let (bytecode, ram) = (layout.bytecode_ra().len(), layout.ram_ra().len());
        let valid = layout.columns() == SHEET_COLUMNS
            && (1..=SIDE_CHUNKS).contains(&bytecode)
            && (1..=SIDE_CHUNKS).contains(&ram)
            && chunks.len() == bytecode + ram + 2
            && chunks.iter().map(|chunk| chunk.indicators()).sum::<usize>() <= SHEET_COLUMNS
            && (1..MAX_ROUNDS).contains(&log_t);
        if !valid {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        let (lo, hi) = split(log_t);
        let mut at = 0;
        let mut take = |len: usize| {
            let start = at;
            at += len;
            start as u32
        };
        let eq = [(); 3].map(|()| take((1 << lo) + (1 << hi)));
        let mu = take(mirrors);
        let folds = take(5);
        let ram_at = take(2);
        let nibbles = [(); 2].map(|()| take(NIBBLE_TABLE));
        let tables = take((chunks.len() + mirrors) * CHUNK_TABLE);
        let offsets = Offsets {
            eq,
            mu,
            folds,
            ram: ram_at,
            nibbles,
            chunks: tables,
        };
        Ok(Self {
            log_t,
            bytecode,
            ram,
            chunks,
            certified,
            offsets,
            fields: at + 3 * log_t,
        })
    }

    /// The number of cycle variables.
    pub fn log_t(&self) -> usize {
        self.log_t
    }

    /// Factors a pair reads: `E3, A3, E5, A5, Wb, Wr`, then all direct
    /// chunk tables and the certified flips.
    pub fn factors(&self) -> usize {
        LEADING_FACTORS + self.chunks.len() + self.certified.count_ones() as usize
    }

    /// The batched round degree: the larger product side times its weight, and
    /// at least the mirror's three.
    pub fn degree(&self) -> usize {
        (self.bytecode.max(self.ram) + 1).max(3)
    }

    /// Fields of the constant table.
    pub fn fields(&self) -> usize {
        self.fields
    }

    fn rows_fit(&self, fields: usize) -> bool {
        let sheet = 2 << self.log_t;
        fields >= sheet && fields.is_multiple_of(sheet)
    }

    // Wider products bind into the factor banks a round earlier.
    fn decoded_rounds(&self) -> usize {
        DECODED - usize::from(self.bytecode.max(self.ram) > 3)
    }

    // The first folded round binds one more variable than the last decode.
    fn bank_columns(&self, log_t: usize) -> [usize; 2] {
        let cycles = 1usize << log_t;
        let decoded = self.decoded_rounds();
        [(cycles >> (decoded - 1)).max(2), (cycles >> decoded).max(2)]
    }

    fn bank_fields_at(&self, log_t: usize) -> [usize; 2] {
        let [a, b] = self
            .bank_columns(log_t)
            .map(|column| column * self.factors());
        // Bank B holds up to one complete 32-byte row per cycle during decoding.
        [a, b.max(2 << log_t)]
    }

    /// Fields of banks `a` and `b`.
    pub fn bank_fields(&self) -> [usize; 2] {
        self.bank_fields_at(self.log_t)
    }

    /// Bytes per cycle of banks `a` and `b` together from
    /// `2^BANK_FLOOR_BITS` cycles on.
    /// Shorter traces allocate the fixed floor that [`Self::bank_bytes`]
    /// reports.
    #[cfg(test)]
    pub(crate) fn bank_bytes_per_cycle(&self) -> usize {
        let fields = self.bank_fields_at(BANK_FLOOR_BITS);
        (fields.iter().sum::<usize>() * size_of::<F128>()) >> BANK_FLOOR_BITS
    }

    /// Bytes banks `a` and `b` allocate at this `log T`: the rate times `T`
    /// from `2^BANK_FLOOR_BITS` cycles on, and below that two fields per
    /// factor per bank, which stays under the rate times `2^BANK_FLOOR_BITS`.
    pub fn bank_bytes(&self) -> usize {
        self.bank_fields().iter().sum::<usize>() * size_of::<F128>()
    }

    /// Fields of the run's scratch.
    pub fn scratch_fields(&self) -> usize {
        scratch_fields(self.log_t)
    }

    /// Direct chunks in layout order, including those exempt from the mirror.
    pub fn chunks(&self) -> &[Chunk] {
        &self.chunks
    }

    /// Bytecode and RAM chunk counts.
    pub fn sides(&self) -> (usize, usize) {
        (self.bytecode, self.ram)
    }

    /// Offsets into the constant table.
    pub fn offsets(&self) -> Offsets {
        self.offsets
    }
}

/// The folded native producer over the tables of one [`PreparedNatives`].
struct FoldedNatives<'a> {
    core: NativesCore<'a, &'a DeviceTable<F128>>,
    inputs: [&'a DeviceTable<F128>; 5],
}

impl Producer for FoldedNatives<'_> {
    fn inputs(&self) -> &[&DeviceTable<F128>] {
        &self.inputs
    }

    fn enqueue(&self, step: ProducerStep<'_>) -> Result<(i32, u8), Failure> {
        self.core.enqueue(&step, &Cuda)
    }
}

/// Kernel nodes of one run of [`NativesPlan::lowered`]. [`TailMode::Auto`]
/// captures the whole schedule as one graph, so the host submits one launch
/// and the graph holds all of these nodes. At `log T = 26` the graph has
/// 96 nodes when all rounds grind.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GraphNodes {
    /// Interpreter launches: the prologue, each round's challenge draw, and
    /// the epilogue, which absorbs the columns.
    pub interpreter: usize,
    /// Cooperative grind launches, one per round with a positive difficulty,
    /// each of which absorbs its round's wire first.
    pub grind: usize,
    /// Native kernels: setup, round preparation, round reduction, point, columns
    /// and the copy of the one computed absorb.
    pub native: usize,
}

impl GraphNodes {
    /// All kernel nodes.
    pub fn total(&self) -> usize {
        self.interpreter + self.grind + self.native
    }
}

/// The native batch of one shape: the plan, which holds the layout its
/// schedule was checked against, the lowered schedule, and the table regions.
pub struct NativesDeclaration {
    plan: NativesPlan,
    lowered: SchedulePlan,
    row_id: Option<TableId<F128>>,
    ids: NativesBufferIds,
}

#[derive(Debug)]
struct NativesBuffers<T = DeviceTable<F128>> {
    consts: T,
    a: T,
    b: T,
    scratch: T,
}

type NativesBufferIds = NativesBuffers<TableId<F128>>;

impl NativesBufferIds {
    fn declare(
        shape: &mut Shape,
        layout: &NativesLayout,
        live: RangeInclusive<u32>,
    ) -> Result<Self, ScheduleError> {
        let [a, b] = layout.bank_fields();
        Ok(Self {
            consts: shape.table(layout.fields(), live.clone())?,
            a: shape.table(a, live.clone())?,
            b: shape.table(b, live.clone())?,
            scratch: shape.table(layout.scratch_fields(), live)?,
        })
    }

    fn prepare(
        &self,
        ctx: &ProofContext,
        layout: &NativesLayout,
        inputs: &NativesInputs<'_>,
        rows: &DeviceTable<F128>,
    ) -> Result<NativesBuffers, ScheduleError> {
        if !ctx.same_context(&rows.ctx) || !layout.rows_fit(rows.len()) {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        self.upload_constants(ctx, layout, &constants(layout, inputs)?)
    }

    fn upload_constants(
        &self,
        ctx: &ProofContext,
        layout: &NativesLayout,
        consts: &[F128],
    ) -> Result<NativesBuffers, ScheduleError> {
        let [a, b] = layout.bank_fields();
        Ok(NativesBuffers {
            consts: DeviceTable::from_host(ctx, self.consts, consts)?.into_read_only(),
            a: ctx.reserve(self.a, a)?,
            b: ctx.reserve(self.b, b)?,
            scratch: ctx.reserve(self.scratch, layout.scratch_fields())?,
        })
    }
}

impl NativesBuffers {
    fn regions<'a>(&'a self, rows: &'a DeviceTable<F128>) -> NativesRegions<&'a DeviceTable<F128>> {
        NativesRegions {
            rows,
            consts: &self.consts,
            a: &self.a,
            b: &self.b,
            scratch: &self.scratch,
        }
    }
}

impl NativesDeclaration {
    /// Checks `schedule` against the native batch over `layout` at the
    /// shape's `log T` ([`NativesPlan::new`]), then declares its five tables,
    /// live over `live`, and lowers [`NativesPlan::lowered`] into `shape`,
    /// each round's wire absorb inside its grind launch. A layout
    /// [`NativesLayout::new`] refuses, including one over the bank budget,
    /// declares nothing, and its caller keeps the CPU stage.
    pub fn new(
        shape: &mut Shape,
        schedule: Schedule,
        layout: &Layout,
        live: RangeInclusive<u32>,
    ) -> Result<Self, ScheduleError> {
        Self::declare(shape, schedule, layout, live, true)
    }

    /// Declares the standalone batch for [`Self::prepare_with_resident_rows`].
    /// The caller declares the committed row table with a lifetime spanning
    /// this batch.
    pub fn new_with_resident_rows(
        shape: &mut Shape,
        schedule: Schedule,
        layout: &Layout,
        live: RangeInclusive<u32>,
    ) -> Result<Self, ScheduleError> {
        Self::declare(shape, schedule, layout, live, false)
    }

    fn declare(
        shape: &mut Shape,
        schedule: Schedule,
        layout: &Layout,
        live: RangeInclusive<u32>,
        upload_rows: bool,
    ) -> Result<Self, ScheduleError> {
        let log_t = shape.log_t() as usize;
        let plan = NativesPlan::new(&schedule, NativesLayout::new(layout, log_t)?)?;
        let row_id = upload_rows
            .then(|| shape.table(2 << log_t, live.clone()))
            .transpose()?;
        let ids = NativesBufferIds::declare(shape, &plan.layout, live)?;
        let lowered = SchedulePlan::with_fused_grinds(shape, plan.lowered.clone())?;
        Ok(Self {
            plan,
            lowered,
            row_id,
            ids,
        })
    }

    /// The checked plan.
    pub fn plan(&self) -> &NativesPlan {
        &self.plan
    }

    /// The kernel nodes of one run of the lowered schedule.
    pub fn graph_nodes(&self) -> GraphNodes {
        let mut nodes = GraphNodes::default();
        for span in &self.lowered.spans {
            match span.step {
                Step::Interpret(_) => nodes.interpreter += 1,
                Step::Grind(_) => nodes.grind += 1,
                Step::Produce { op, .. } => {
                    let step = self.plan.step_for(span.ops.start as usize, op);
                    nodes.native += step.map_or(0, |step| self.plan.kernels(step).len());
                }
            }
        }
        nodes
    }

    /// The row fields and the constants a run uploads: `2^log_t` rows, and
    /// the [`constants`] of `inputs` over the declared layout. Only the row
    /// count is checked; the rows' provenance is the caller's
    /// ([`Self::prepare`]).
    fn contents(
        &self,
        inputs: &NativesInputs<'_>,
        rows: &[BitsRow],
    ) -> Result<[Vec<F128>; 2], ScheduleError> {
        let layout = &self.plan.layout;
        if rows.len() != 1 << layout.log_t {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        Ok([row_fields(rows), constants(layout, inputs)?])
    }

    /// Uploads `rows` and the constants of `inputs` into the declared
    /// regions, reserves both banks and the scratch, and uploads the lowered
    /// schedule, all in `ctx`. The rows and the constants are read-only and
    /// stay under the prepared batch's private lease.
    ///
    /// `rows` must be this trace's committed rows, and `inputs` the relations
    /// and challenges upstream stages derived from them. Preparation checks
    /// the row count and that the relations fit the declared layout, but
    /// accepts any rows of the right length: a same-length trace's rows run
    /// and produce a receipt. A backend that wires this in takes the rows
    /// from the committed row lease, and replays and checks each receipt
    /// ([`PreparedNatives::run`]).
    pub fn prepare(
        &self,
        ctx: &ProofContext,
        inputs: &NativesInputs<'_>,
        rows: &[BitsRow],
    ) -> Result<PreparedNatives<'_>, ScheduleError> {
        let row_id = self
            .row_id
            .ok_or(ScheduleError::at(0, Failure::TableShape))?;
        let [row_values, consts] = self.contents(inputs, rows)?;
        let rows = DeviceTable::from_host(ctx, row_id, &row_values)?.into_read_only();
        let buffers = self.ids.upload_constants(ctx, &self.plan.layout, &consts)?;
        self.finish_preparation(ctx, PreparedRows::Uploaded(rows), buffers)
    }

    /// Borrows the committed rows in `ctx` and uploads only the constants and
    /// schedule. The table holds whole sheets of packed rows, with the native
    /// sheet's `2^log_t` rows first and two fields per row. The caller supplies
    /// the rows and the matching upstream relations, as in [`Self::prepare`].
    pub fn prepare_with_resident_rows<'a>(
        &'a self,
        ctx: &ProofContext,
        inputs: &NativesInputs<'_>,
        rows: &'a DeviceTable<F128>,
    ) -> Result<PreparedNatives<'a>, ScheduleError> {
        let buffers = self.ids.prepare(ctx, &self.plan.layout, inputs, rows)?;
        self.finish_preparation(ctx, PreparedRows::Resident(rows), buffers)
    }

    fn finish_preparation<'a>(
        &'a self,
        ctx: &ProofContext,
        rows: PreparedRows<'a>,
        buffers: NativesBuffers,
    ) -> Result<PreparedNatives<'a>, ScheduleError> {
        let _ = NativesCore::new(&self.plan, buffers.regions(rows.table()))?;
        Ok(PreparedNatives {
            plan: &self.plan,
            schedule: self.lowered.prepare(ctx)?,
            rows,
            buffers,
        })
    }
}

enum PreparedRows<'a> {
    Uploaded(DeviceTable<F128>),
    Resident(&'a DeviceTable<F128>),
}

impl PreparedRows<'_> {
    fn table(&self) -> &DeviceTable<F128> {
        match self {
            Self::Uploaded(rows) => rows,
            Self::Resident(rows) => rows,
        }
    }
}

/// A prepared native batch with an uploaded schedule and resident inputs.
pub struct PreparedNatives<'a> {
    plan: &'a NativesPlan,
    schedule: PreparedSchedule<'a>,
    rows: PreparedRows<'a>,
    buffers: NativesBuffers,
}

impl PreparedNatives<'_> {
    fn producer(&self) -> Result<FoldedNatives<'_>, ScheduleError> {
        let handles = self.buffers.regions(self.rows.table());
        Ok(FoldedNatives {
            core: NativesCore::new(self.plan, handles)?,
            inputs: handles.all(),
        })
    }

    /// Compute launches the host submits for one run in `mode`.
    pub fn launches(&self, mode: TailMode) -> Result<usize, ScheduleError> {
        self.schedule.launches(&self.producer()?, mode)
    }

    /// Runs [`NativesPlan::lowered`] from `start` with the input claims in
    /// `values`. Only the batch boundary reads back. Before using the
    /// receipt the caller must replay it on the recorder's schedule, against
    /// the columns the committed rows give at the run's point, and check each
    /// relation output.
    pub fn run(
        &self,
        start: &EndState,
        values: &Values,
        mode: TailMode,
    ) -> Result<Run, ScheduleError> {
        self.schedule.run(start, values, &self.producer()?, mode)
    }
}

#[cfg(test)]
pub(in crate::device::schedule) mod tests;
