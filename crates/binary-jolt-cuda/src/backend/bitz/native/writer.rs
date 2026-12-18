//! One device transcript, interrupted only to commit the WHIR rows.
#[cfg(feature = "cuda")]
use self::submit::Launch;
use super::messages::ForestWriter;
use super::*;
use crate::backend::bitz::shared::Shared;
use crate::backend::memory::replay_verifier;
#[cfg(feature = "cuda")]
use crate::backend::outer::sparse::JointOuter;
use crate::bitz::aux_reduce::records_projection::PlacedM;
use crate::bitz::tree::folded::{writer_basis, BatchPlan, ForestLease};
use crate::bitz::{compact::Geometry, query::QueryGeometry};
use crate::device::encoding::{from_limbs, limbs};
use crate::device::telemetry::{self, Producer, Stage};
use binary_jolt_integer::SMALL_PRIMES;
#[cfg(feature = "cuda")]
use binary_jolt_prover::bitz::front::PlacedGeometry;
use binary_jolt_prover::bitz::front::{AuxiliaryCommitted, IntegerRun};
use binary_jolt_prover::prover::bigint::SharedKeccakDriver;
use binary_jolt_transcript::schedule::{EndState, Output};
use binary_jolt_verifier::grinding::VectorProver;
use binary_jolt_verifier::{
    bitz::{
        exponent::{
            batch::{Batch, ARITY, ARITY_LOG},
            gkr::{child_point, combine_children},
        },
        plan::{BitzVersion, Schedule, WorkWeights},
        prime::PrimeError,
    },
    transcript::{absorb, bind_derived_clear_hook, BinaryJoltTranscript, Fields128},
};
use jolt_field::One;
use jolt_poly::{gruen_mul_linear, UnivariatePoly};
use jolt_sumcheck::{
    prover::{prove_batch, SequentialRounds},
    ClearSumcheckRecorder, ProveRounds, SumcheckError, SumcheckRecorder,
};
use jolt_transcript::{FieldTranscript, ProverTranscript};
#[cfg(not(feature = "cuda"))]
use std::ffi::c_void;
#[cfg(not(feature = "cuda"))]
use std::sync::Arc;
#[cfg(feature = "cuda")]
pub(in crate::backend) mod submit;
#[cfg(all(test, feature = "test-utils"))]
mod tests;

include!(concat!(env!("OUT_DIR"), "/prime_meter.rs"));

#[derive(Default)]
#[repr(C)]
struct FrontPlan {
    ticket: u64,
    generation: u64,
    source: u64,
    scatter: ScatterReceipt,
    tape: u64,
    retired: u64,
    bits: BitzBitViewArgs,
    placed: PlacedM,
    catalogue: u64,
    windows: u64,
    classes: u64,
    jobs: [u64; 7],
    fq: u64,
    fq_fields: u64,
    subsets: u64,
    subset_fields: u64,
    terminal: u64,
    terminal_fields: u64,
    auxiliary: u64,
    auxiliary_words: u64,
    slots: u64,
    bits_log: u64,
    equation_slots: u64,
    levels: u64,
    native_count: u64,
    wide_count: u64,
    wide_words: u64,
    dimensions: [u32; 8],
    row_log: [u32; 8],
    prices: [[u64; 2]; 4],
    absorb_pos: u64,
    squeeze_pos: u64,
    tiles: u64,
    outer_pairs: u64,
}
const _: () = assert!(size_of::<FrontPlan>() == 592);
#[repr(C)]
struct ForestArgs {
    batch: [u64; 7],
    split: [u64; 4],
    split_fields: [u64; 4],
    tape: u64,
    basis: u64,
    bytes: u64,
}
#[expect(
    unsafe_code,
    reason = "native storage sizes and host numerical fixture"
)]
unsafe extern "C" {
    #[cfg_attr(not(feature = "cuda"), link_name = "binary_jolt_bitz_front_size_host")]
    fn binary_jolt_bitz_front_size() -> u64;
    #[cfg_attr(not(feature = "cuda"), link_name = "binary_jolt_bitz_forest_size_host")]
    fn binary_jolt_bitz_forest_size(pieces: u32) -> u64;
    #[cfg(not(feature = "cuda"))]
    fn binary_jolt_bitz_front_host(
        node: *mut c_void,
        front: *mut c_void,
        fault: *mut u32,
        prime: &PrimeParameters,
        plan: &FrontPlan,
        batch: &BatchPlan,
        leases: *const ForestLease,
        args: &ForestArgs,
    ) -> u32;
    #[cfg(not(feature = "cuda"))]
    fn binary_jolt_bitz_replay_forest_host(node: *mut c_void, fault: *mut u32) -> u32;
    #[cfg(not(feature = "cuda"))]
    fn binary_jolt_bitz_forest_step_host(
        node: *mut c_void,
        fault: *mut u32,
        op: u32,
        index: u64,
    ) -> u32;
    #[cfg(not(feature = "cuda"))]
    fn binary_jolt_bitz_forest_bind_round_host(
        node: *mut c_void,
        fault: *mut u32,
        round: u32,
        rho_lo: u64,
        rho_hi: u64,
    ) -> u32;
    #[cfg(not(feature = "cuda"))]
    fn binary_jolt_bitz_forest_apply_selector_host(
        node: *mut c_void,
        fault: *mut u32,
        s0_lo: u64,
        s0_hi: u64,
        s1_lo: u64,
        s1_hi: u64,
    ) -> u32;
    #[cfg(not(feature = "cuda"))]
    fn binary_jolt_bitz_complete_host(node: *mut c_void, fault: *mut u32) -> u32;
}
const OP_ROOTS: u32 = 2;
#[cfg(not(feature = "cuda"))]
const OP_ROUND: u32 = 3;
#[cfg(not(feature = "cuda"))]
const OP_COMPILE: u32 = 4;
#[cfg(not(feature = "cuda"))]
const OP_PROJECT: u32 = 5;
#[cfg(not(feature = "cuda"))]
const OP_NORMALIZE: u32 = 6;
const SHARED_TICK_BIT: u64 = 1u64 << 63;
type Table = DeviceTable<F128>;
fn address(t: &Table) -> u64 {
    t.device().addr() as u64
}
fn len(t: &Table) -> u64 {
    t.len() as u64
}
fn checkpoint(t: &BinaryJoltTranscript) -> Result<[F128; 13], BitzError> {
    let state = EndState::capture(t).map_err(|_| BitzError::ScheduleReceipt)?;
    let mut lanes = [0; 26];
    lanes[..25].copy_from_slice(&state.lanes);
    lanes[25] = state.absorb_pos as u64 | ((state.squeeze_pos as u64) << 32);
    Ok(std::array::from_fn(|i| {
        from_limbs([lanes[2 * i], lanes[2 * i + 1]])
    }))
}

#[derive(Debug)]
pub(super) struct Layout {
    storage: [(TableId<F128>, usize); 6],
    sites: Vec<F128>,
    basis: Vec<F128>,
    pieces: usize,
}
const TAPE: usize = 31;
impl Layout {
    #[expect(unsafe_code, reason = "query the compiled CUDA storage layout")]
    pub(super) fn declare(
        shape: &mut Shape,
        integer: &IntegerLayout,
        plan: &BitzPlan,
        pieces: usize,
    ) -> Result<Self, BitzError> {
        let sites = messages::sites(plan)?;
        let basis = writer_basis().map_err(BitzError::Device)?;
        let pieces32 = u32::try_from(pieces).map_err(|_| BitzError::Shape)?;
        // SAFETY: both functions return byte extents without accessing memory.
        let (front, node) = unsafe {
            (
                binary_jolt_bitz_front_size(),
                binary_jolt_bitz_forest_size(pieces32),
            )
        };
        let messages = 5
            + 3 * (integer.log_slots() + integer.log_bits() + integer.equation_slots())
            + Batch::new(&plan.schedule.levels).sent_values() as usize
            + sites.len()
            + pieces;
        let mut slot = |n: usize| Ok::<_, BitzError>((shape.table(n, BITZ_FRONT..=BITZ_FRONT)?, n));
        let storage = [
            slot(front.div_ceil(16) as usize)?,
            slot(node.div_ceil(16) as usize)?,
            slot(TAPE)?,
            slot(messages)?,
            slot(sites.len().max(1))?,
            slot(basis.len())?,
        ];
        Ok(Self {
            storage,
            sites,
            basis,
            pieces,
        })
    }
}
pub(super) type Scatter<'a> =
    dyn FnMut(PayloadWriter<'_>, Option<PayloadWriter<'_>>) -> Result<(), BitzError> + 'a;

pub(super) struct ArithmeticWriter<'a, 'k> {
    pub(super) layouts: &'a BitzLayouts,
    pub(super) ctx: &'a ProofContext,
    pub(super) source: CompactSource,
    pub(super) transcript: &'a mut BinaryJoltTranscript,
    pub(super) wire: &'a mut Output,
    pub(super) scatter: &'a mut Scatter<'a>,
    pub(super) keccak: Option<Shared<'a, 'k>>,
    pub(super) vectors: Option<&'a mut VectorProver>,
}
impl ArithmeticReplay<IntegerRun> for ArithmeticWriter<'_, '_> {
    fn scatter(
        &mut self,
        payloads: (PayloadWriter<'_>, Option<PayloadWriter<'_>>),
        _templates: &[Vec<F128>; 5],
        (catalogue, windows): (PayloadWriter<'_>, &[[u64; 10]]),
        _jobs: usize,
    ) -> Result<(), BitzError> {
        let fields = windows
            .as_flattened()
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(from_limbs)
            .collect::<Vec<_>>();
        catalogue.write_payload(self.ctx, self.source, &fields)?;
        telemetry::child(Stage::Bitz, Producer::WitnessPayload, || {
            (self.scatter)(payloads.0, payloads.1)
        })
    }

    fn bind(
        &mut self,
        _plan: &BitzPlan,
        records: (RecordTables<'_>, BitzBitViewArgs),
        native: Option<&PlacedRows>,
        banks: &PlacedBanks,
        workspace: ArithmeticWorkspace<'_>,
    ) -> Result<IntegerRun, BitzError> {
        // The verifier registers X and draws the Keccak RAM gathers before the
        // sparse prologue, so `bind_placed_outer` binds it after both.
        self.run(
            records,
            native.map(|p| (*p.reader(), p.fault())),
            banks,
            workspace,
            native.into_iter().flat_map(PlacedRows::leases).collect(),
        )
    }
}

struct PreparedFront {
    config: FrontPlan,
    args: ForestArgs,
    tape_header: [F128; TAPE],
    prime: PrimeParameters,
    auxiliary: Option<Table>,
}

impl ArithmeticWriter<'_, '_> {
    fn prepare_front(
        &self,
        (records, bits): (RecordTables<'_>, BitzBitViewArgs),
        placed: PlacedM,
        banks: &PlacedBanks,
        workspace: &ArithmeticWorkspace<'_>,
        [node, tape, output, sites, basis]: [&Table; 5],
    ) -> Result<PreparedFront, BitzError> {
        let integer = &self.layouts.integer;
        let plan = &self.layouts.plan;
        let layout = self.layouts.writer.as_ref().ok_or(BitzError::Shape)?;
        let meter = Meter::new(&plan.schedule, &BitzVersion::XBIGINT).map_err(device_error)?;
        if meter.spent().1 == 0 {
            return Err(BitzError::Shape);
        }
        let mut tape_header = [F128::default(); TAPE];
        tape_header[..13].copy_from_slice(&checkpoint(self.transcript)?);
        tape_header[13] = from_limbs([address(output), len(output)]);
        tape_header[15] = from_limbs([address(sites), layout.sites.len() as u64]);
        let levels = plan.schedule.levels.as_slice();
        if !(1..=8).contains(&levels.len()) || layout.pieces > workspace.split[3].len() {
            return Err(BitzError::Shape);
        }
        let mut split_fields = workspace.split.each_ref().map(len);
        split_fields[3] = layout.pieces as u64;
        let args = ForestArgs {
            batch: banks.batch.each_ref().map(address),
            split: workspace.split.each_ref().map(address),
            split_fields,
            tape: address(tape),
            basis: address(basis),
            bytes: 16 * len(node),
        };
        let [payload, _, equations, terms, _] = records.primary();
        let (recipe, jobs) = workspace.recipe;
        let [_, subsets, terminal] = &workspace.partials;
        let auxiliary = workspace
            .auxiliary
            .as_ref()
            .map(|(_, _, r)| r.table().ordered_fields());
        let positions = limbs(tape_header[12])[1];
        let config = FrontPlan {
            ticket: workspace.ticket,
            generation: self.source.epoch,
            source: self.source.source_id,
            scatter: workspace.scatter,
            tape: address(tape),
            retired: 0,
            bits,
            placed,
            catalogue: address(&workspace.catalogue),
            windows: len(&workspace.catalogue) / 5,
            classes: integer.blocks().len() as u64,
            jobs: [
                address(equations),
                address(terms),
                address(recipe),
                2 * len(equations),
                2 * len(terms),
                2 * len(recipe),
                jobs as u64,
            ],
            fq: address(&workspace.fq),
            fq_fields: len(&workspace.fq),
            subsets: address(subsets),
            subset_fields: len(subsets),
            terminal: address(terminal),
            terminal_fields: len(terminal),
            auxiliary: auxiliary.as_ref().map_or(0, address),
            auxiliary_words: 2 * auxiliary.as_ref().map_or(0, len),
            slots: integer.log_slots() as u64,
            bits_log: integer.log_bits() as u64,
            equation_slots: integer.equation_slots() as u64,
            levels: levels.len() as u64,
            native_count: integer.m_blocks().map(|(_, b)| b.records).sum(),
            wide_count: integer.bigint_blocks().map(|(_, b)| b.records).sum(),
            wide_words: 2 * len(records.secondary().unwrap_or(payload)),
            dimensions: std::array::from_fn(|i| levels.get(i).map_or(0, |l| l.n().into())),
            row_log: std::array::from_fn(|i| levels.get(i).map_or(0, |l| l.r().into())),
            prices: [
                meter.remaining,
                meter.sieve,
                meter.product,
                meter.permutation,
            ]
            .map(|n| [n as u64, (n >> 64) as u64]),
            absorb_pos: positions & u64::from(u32::MAX),
            squeeze_pos: positions >> 32,
            tiles: QueryGeometry::plan(integer, self.layouts.piop.compact())
                .map_err(device_error)?
                .tiles as u64,
            outer_pairs: Geometry::new(integer, self.layouts.piop.compact(), 0)
                .map_err(device_error)?
                .partial_blocks()
                .max(1),
        };
        let prime = PrimeParameters::new(plan)?;
        Ok(PreparedFront {
            config,
            args,
            tape_header,
            prime,
            auxiliary,
        })
    }

    #[cfg_attr(
        not(feature = "cuda"),
        expect(
            unsafe_code,
            reason = "host replay pins the same checked leases as the device"
        )
    )]
    fn run(
        &mut self,
        (records, bits): (RecordTables<'_>, BitzBitViewArgs),
        native: Option<(PlacedM, &Table)>,
        banks: &PlacedBanks,
        workspace: ArithmeticWorkspace<'_>,
        inputs: Vec<&Table>,
    ) -> Result<IntegerRun, BitzError> {
        let ctx = self.ctx;
        let integer = &self.layouts.integer;
        let plan = &self.layouts.plan;
        let layout = self.layouts.writer.as_ref().ok_or(BitzError::Shape)?;
        let [front, node, tape, output, sites, basis] =
            layout.storage.map(|(slot, n)| ctx.reserve(slot, n));
        let (front, node, tape, output, sites, basis) =
            (front?, node?, tape?, output?, sites?, basis?);
        let (placed, fault) = if let Some(binding) = native {
            binding
        } else {
            ctx.write_host(&workspace.grind, &[F128::default()])?;
            (PlacedM::default(), &workspace.grind)
        };
        if fault.is_read_only()
            || fault.is_empty()
            || !ctx.same_context(&fault.ctx)
            || native.is_some() != integer.has_m_blocks()
        {
            return Err(BitzError::Shape);
        }
        for (tables, descriptors) in banks.forests.iter().zip(&banks.descriptors) {
            for (dst, src) in tables[12..14].iter().zip(descriptors) {
                ctx.write_host(dst, src)?;
            }
        }
        ctx.write_host(&basis, &layout.basis)?;
        ctx.write_host(&sites, &layout.sites)?;
        let version = &BitzVersion::XBIGINT;
        let prepared = self.prepare_front(
            (records, bits),
            placed,
            banks,
            &workspace,
            [&node, &tape, &output, &sites, &basis],
        )?;
        ctx.write_host(&tape, &prepared.tape_header)?;
        let (recipe, _) = workspace.recipe;
        let [_, _, terminal] = &workspace.partials;
        let tables = inputs
            .into_iter()
            .chain(records.primary())
            .chain(records.secondary())
            .chain([
                &front,
                &node,
                &tape,
                &output,
                &sites,
                &basis,
                fault,
                &workspace.catalogue,
                &workspace.fq,
                recipe,
            ])
            .chain(&workspace.partials)
            .chain(&workspace.split)
            .chain(&banks.batch)
            .chain(banks.forests.iter().flatten())
            .chain(&prepared.auxiliary)
            .collect::<Vec<_>>();
        if tables.iter().any(|t| !ctx.same_context(&t.ctx)) {
            return Err(BitzError::Shape);
        }
        #[cfg(feature = "cuda")]
        let launch = Launch {
            ctx,
            tables,
            config: &prepared.config,
            args: &prepared.args,
            banks,
            front: &front,
            node: &node,
            fault,
            completion: &workspace.partials[0],
        };
        #[cfg(feature = "cuda")]
        let status = launch.front(&prepared.prime)?;
        #[cfg(not(feature = "cuda"))]
        let status = {
            telemetry::called("binary_jolt_launch_bitz_resident");
            // SAFETY: the backed test arena retains every table in this call through normalization.
            unsafe {
                binary_jolt_bitz_front_host(
                    node.device_mut(),
                    front.device_mut(),
                    fault.device_mut().cast(),
                    &prepared.prime,
                    &prepared.config,
                    &banks.schedule,
                    banks.leases.as_ptr(),
                    &prepared.args,
                )
            }
        };
        if status != 0 {
            return Err(crate::backend::bitz::resident_fault(status));
        }
        let read = || -> Result<_, BitzError> {
            let state = tape.read_prefix(15)?;
            let written = limbs(state[14])[0] as usize;
            Ok((state, output.read_prefix(written)?))
        };
        let (head, values) = read()?;
        let first = messages::front(self.transcript, integer, plan, version, &values)?;
        if head[..13] != checkpoint(self.transcript)? {
            return Err(BitzError::ScheduleReceipt);
        }
        let partials: Vec<u128> = terminal
            .to_host()?
            .into_iter()
            .map(|x| x.to_raw())
            .collect();
        let committed = if let Some((source, reduction, rows)) = workspace.auxiliary {
            let result = commit(source, reduction, rows, self.transcript)?;
            ctx.write_host(&tape, &checkpoint(self.transcript)?)?;
            Some(result)
        } else {
            None
        };
        IntegerRun::send_prefix(
            self.wire,
            first.nonce,
            &first.piop,
            committed
                .as_ref()
                .zip(self.layouts.auxiliary.as_ref().map(|a| &a.source)),
            &partials,
        )
        .map_err(device_error)?;
        if let Some(shared) = self.keccak.take() {
            let mut stepper = ForestStepper {
                #[cfg(feature = "cuda")]
                launch: &launch,
                #[cfg(not(feature = "cuda"))]
                node: &node,
                #[cfg(not(feature = "cuda"))]
                fault,
            };
            let mut cursor = values.len();
            let read_delta = |cursor: &mut usize| -> Result<Vec<F128>, BitzError> {
                let (_, all) = read()?;
                let delta = all
                    .get(*cursor..)
                    .ok_or(BitzError::ScheduleReceipt)?
                    .to_vec();
                *cursor = all.len();
                Ok(delta)
            };
            let sync_tape = |transcript: &BinaryJoltTranscript,
                             skipped_sites: usize|
             -> Result<(), BitzError> {
                let mut header = tape.read_prefix(17)?;
                header[..13].copy_from_slice(&checkpoint(transcript)?);
                if skipped_sites != 0 {
                    let [next, nonce] = limbs(header[16]);
                    header[16] = from_limbs([next + skipped_sites as u64, nonce]);
                }
                ctx.write_host(&tape, &header)?;
                Ok(())
            };
            let batch = Batch::new(&plan.schedule.levels);
            stepper.step(OP_ROOTS, 0)?;
            let roots_delta = read_delta(&mut cursor)?;
            let (bitz_writer, point, claim) =
                messages::forest_head(self.transcript, plan, &roots_delta, &partials, self.wire)?;
            let vectors = self.vectors.take().ok_or(BitzError::ScheduleReceipt)?;
            let mut state = Some((bitz_writer, point, claim, partials, first));
            let mut finished = None;
            let mut bitz_err: Option<BitzError> = None;
            let envelope_res =
                shared.prove(self.transcript, vectors, self.wire, |transcript, driver| {
                    let Some((mut bitz_writer, mut point, mut claim, partials, first)) =
                        state.take()
                    else {
                        bitz_err = Some(BitzError::ScheduleReceipt);
                        return Err(BinaryJoltProverError::Device(Box::new(
                            BitzError::ScheduleReceipt,
                        )));
                    };
                    let run_body = || -> Result<_, BitzError> {
                        let ticks: Vec<_> = driver.plan().ticks().collect();
                        for tick in ticks {
                            if tick.bitz.is_none() && tick.keccak.is_some() {
                                driver.prove_layer(transcript).map_err(device_error)?;
                                continue;
                            }
                            let layer = tick.bitz.ok_or(BitzError::Shape)?;
                            let parent_vars = layer.parent_vars();
                            if tick.keccak.is_none() {
                                sync_tape(transcript, 0)?;
                                for (round, count) in round_groups(batch, parent_vars) {
                                    stepper.round(
                                        ((layer.index() as u64) << 32) | round as u64,
                                        count,
                                        None,
                                    )?;
                                }
                                let layer_delta = read_delta(&mut cursor)?;
                                (point, claim) = messages::forest_unshared_layer(
                                    transcript,
                                    batch,
                                    layer,
                                    claim,
                                    &layer_delta,
                                    ForestWriter::new(&mut bitz_writer, driver.wire()),
                                )?;
                                continue;
                            }
                            bind_derived_clear_hook(transcript, &claim);
                            let (product_value, coeffs) =
                                driver.tick_prologue(transcript).map_err(device_error)?;
                            let prelude = tick.prelude([claim, product_value], coeffs)?;
                            let mut bitz_rounds = PlacedBitzTickRounds {
                                stepper: &mut stepper,
                                global: &banks.batch[3],
                                layer_idx: layer.index() as u64,
                                point: &point,
                                prefix: F128::one(),
                            };
                            let mut keccak_rounds = SharedKeccakTickRounds {
                                driver,
                                rounds: tick.keccak_rounds(),
                            };
                            let mut recorder = ClearSumcheckRecorder::new();
                            let proved = prove_batch(
                                &prelude,
                                &mut [&mut bitz_rounds, &mut keccak_rounds],
                                &mut SequentialRounds,
                                &mut recorder,
                                transcript,
                            )
                            .map_err(device_error)?;
                            let sumcheck_proof = recorder
                                .finish(&[], transcript)
                                .map_err(device_error)?
                                .proof;
                            let mut nonces = sumcheck_proof.pow_nonces.into_iter();
                            for (poly, round) in sumcheck_proof
                                .round_polynomials
                                .iter()
                                .zip(tick.shared_rounds::<BinaryJoltTranscript>())
                            {
                                let (_, bits) = round.map_err(device_error)?;
                                driver.write_tick_values(poly.coeffs_except_linear_term());
                                driver
                                    .write_tick_nonce(
                                        bits,
                                        (bits != 0).then(|| nonces.next()).flatten(),
                                    )
                                    .map_err(device_error)?;
                            }
                            let children = banks.batch[4].read_prefix(ARITY)?;
                            ForestWriter::new(&mut bitz_writer, driver.wire())
                                .fields("bitz.children", &children);
                            absorb(
                                transcript,
                                &Fields128::new(&children, ARITY).map_err(device_error)?,
                            );
                            driver.tick_terminals(transcript).map_err(device_error)?;
                            let child_bits = layer.child_grind_bits::<BinaryJoltTranscript>()?;
                            let child_nonce = if child_bits != 0 {
                                transcript
                                    .public_grind(child_bits)
                                    .map_err(|_| BitzError::ScheduleReceipt)?
                            } else {
                                None
                            };
                            ForestWriter::new(&mut bitz_writer, driver.wire())
                                .nonce(child_bits, child_nonce)?;
                            let selector = transcript
                                .challenge_vector(ARITY_LOG)
                                .map_err(|_| BitzError::ScheduleReceipt)?;
                            stepper.apply_selector(selector[0], selector[1])?;
                            driver.tick_beta(transcript).map_err(device_error)?;
                            sync_tape(transcript, parent_vars + 1)?;
                            let mut bitz_bound = proved.challenges;
                            bitz_bound.truncate(parent_vars);
                            claim = combine_children(&children, &selector);
                            point = child_point(&bitz_bound, batch.column_log(), &selector);
                        }
                        sync_tape(transcript, 0)?;
                        stepper.finish_tail(prepared.args.split_fields[3])?;
                        let tail_delta = read_delta(&mut cursor)?;
                        let (tail, _) = read()?;
                        let (proof, bound) = messages::forest_tail(
                            transcript,
                            integer,
                            plan,
                            &point,
                            claim,
                            &tail_delta,
                            partials,
                            first,
                            bitz_writer,
                            driver.wire(),
                        )?;
                        if tail[..13] != checkpoint(transcript)? {
                            return Err(BitzError::ScheduleReceipt);
                        }
                        Ok((proof, bound))
                    };
                    match run_body() {
                        Ok(result) => {
                            finished = Some(result);
                            Ok(())
                        }
                        Err(err) => {
                            bitz_err = Some(err);
                            Err(BinaryJoltProverError::Device(Box::new(
                                BitzError::ScheduleReceipt,
                            )))
                        }
                    }
                });
            if let Some(err) = bitz_err {
                return Err(err);
            }
            envelope_res.map_err(device_error)?;
            let (proof, bound) = finished.ok_or(BitzError::ScheduleReceipt)?;
            return IntegerRun::from_bound_arithmetic(
                proof,
                bound,
                committed,
                self.layouts.auxiliary.as_ref().map(|a| &a.source),
            )
            .map_err(device_error);
        }
        #[cfg(feature = "cuda")]
        let status = launch.forest(plan)?;
        #[cfg(not(feature = "cuda"))]
        // SAFETY: the same forest and all its inputs remain leased, including the committed rows.
        let status = unsafe {
            binary_jolt_bitz_replay_forest_host(node.device_mut(), fault.device_mut().cast())
        };
        if status != 0 {
            return Err(crate::backend::bitz::resident_fault(status));
        }
        let (tail, all) = read()?;
        let suffix = all
            .strip_prefix(values.as_slice())
            .ok_or(BitzError::ScheduleReceipt)?;
        let (proof, bound) =
            messages::forest(self.transcript, integer, plan, suffix, partials, first)?;
        if tail[..13] != checkpoint(self.transcript)? {
            return Err(BitzError::ScheduleReceipt);
        }
        self.wire.send("bitz.exponent", &proof.exponent);
        self.wire.fields("bitz.splits", &proof.splits);
        IntegerRun::from_bound_arithmetic(
            proof,
            bound,
            committed,
            self.layouts.auxiliary.as_ref().map(|a| &a.source),
        )
        .map_err(device_error)
    }
}

fn round_groups(batch: Batch<'_>, parent_vars: usize) -> impl Iterator<Item = (usize, u32)> {
    let slots = batch.slot_log();
    let axes = parent_vars - slots;
    let columns = batch.column_log();
    let rows = (columns + 1..=axes).step_by(2).map(move |round| {
        let count = if round < axes { 2 } else { 1 };
        (round, count)
    });
    (0..=columns)
        .map(|round| (round, 1))
        .chain(rows)
        .chain((slots != 0).then_some((axes + 1, slots as u32)))
}

struct ForestStepper<'a> {
    #[cfg(feature = "cuda")]
    launch: &'a Launch<'a>,
    #[cfg(not(feature = "cuda"))]
    node: &'a Table,
    #[cfg(not(feature = "cuda"))]
    fault: &'a Table,
}

impl ForestStepper<'_> {
    #[cfg_attr(
        not(feature = "cuda"),
        expect(
            unsafe_code,
            reason = "host replay pins the same checked leases as the device"
        )
    )]
    fn step(&mut self, op: u32, index: u64) -> Result<(), BitzError> {
        #[cfg(feature = "cuda")]
        let status = self.launch.step_op(op, index)?;
        #[cfg(not(feature = "cuda"))]
        // SAFETY: `node` and `fault` remain exclusively leased on the backed host arena.
        let status = unsafe {
            binary_jolt_bitz_forest_step_host(
                self.node.device_mut(),
                self.fault.device_mut().cast(),
                op,
                index,
            )
        };
        if status != 0 {
            return Err(crate::backend::bitz::resident_fault(status));
        }
        Ok(())
    }

    #[cfg_attr(
        not(feature = "cuda"),
        expect(
            unsafe_code,
            reason = "host replay pins the same checked leases as the device"
        )
    )]
    fn round(&mut self, index: u64, count: u32, bind: Option<F128>) -> Result<(), BitzError> {
        if bind.is_some() != (index & SHARED_TICK_BIT != 0 && index as u32 != 0) {
            return Err(BitzError::ScheduleReceipt);
        }
        #[cfg(feature = "cuda")]
        {
            let status = self.launch.round(index, count, bind)?;
            if status != 0 {
                return Err(crate::backend::bitz::resident_fault(status));
            }
        }
        #[cfg(not(feature = "cuda"))]
        {
            if let Some(rho) = bind {
                let [lo, hi] = limbs(rho);
                let prev = (index as u32).checked_sub(1).ok_or(BitzError::Shape)?;
                // SAFETY: the node and fault remain exclusively leased on the host arena.
                let status = unsafe {
                    binary_jolt_bitz_forest_bind_round_host(
                        self.node.device_mut(),
                        self.fault.device_mut().cast(),
                        prev,
                        lo,
                        hi,
                    )
                };
                if status != 0 {
                    return Err(crate::backend::bitz::resident_fault(status));
                }
            }
            for offset in 0..count {
                self.step(OP_ROUND, index + u64::from(offset))?;
            }
        }
        Ok(())
    }

    #[cfg_attr(
        not(feature = "cuda"),
        expect(
            unsafe_code,
            reason = "host replay pins the same checked leases as the device"
        )
    )]
    fn apply_selector(&mut self, s0: F128, s1: F128) -> Result<(), BitzError> {
        #[cfg(feature = "cuda")]
        let status = self.launch.apply_selector(s0, s1)?;
        #[cfg(not(feature = "cuda"))]
        let status = {
            let [s0_lo, s0_hi] = limbs(s0);
            let [s1_lo, s1_hi] = limbs(s1);
            // SAFETY: `node` and `fault` remain exclusively leased on the backed host arena.
            unsafe {
                binary_jolt_bitz_forest_apply_selector_host(
                    self.node.device_mut(),
                    self.fault.device_mut().cast(),
                    s0_lo,
                    s0_hi,
                    s1_lo,
                    s1_hi,
                )
            }
        };
        if status != 0 {
            return Err(crate::backend::bitz::resident_fault(status));
        }
        Ok(())
    }

    #[cfg_attr(
        not(feature = "cuda"),
        expect(
            unsafe_code,
            reason = "host replay pins the same checked leases as the device"
        )
    )]
    fn finish_tail(&mut self, pieces: u64) -> Result<(), BitzError> {
        #[cfg(feature = "cuda")]
        let status = self.launch.finish_shared_forest(pieces)?;
        #[cfg(not(feature = "cuda"))]
        let status = {
            self.step(OP_COMPILE, 0)?;
            for i in 0..pieces {
                self.step(OP_PROJECT, i)?;
            }
            self.step(OP_NORMALIZE, 0)?;
            // SAFETY: `node` and `fault` remain exclusively leased on the backed host arena.
            unsafe {
                binary_jolt_bitz_complete_host(
                    self.node.device_mut(),
                    self.fault.device_mut().cast(),
                )
            }
        };
        if status != 0 {
            return Err(crate::backend::bitz::resident_fault(status));
        }
        Ok(())
    }
}

struct PlacedBitzTickRounds<'a, 'b> {
    stepper: &'a mut ForestStepper<'b>,
    global: &'a Table,
    layer_idx: u64,
    point: &'a [F128],
    prefix: F128,
}

impl ProveRounds<F128> for PlacedBitzTickRounds<'_, '_> {
    fn num_rounds(&self) -> usize {
        self.point.len()
    }

    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        _claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        if let Some(rho) = bind {
            let prev = round
                .checked_sub(1)
                .ok_or(SumcheckError::InvalidEqRoundState { round })?;
            let tau_prev = *self
                .point
                .get(prev)
                .ok_or(SumcheckError::InvalidEqRoundState { round })?;
            self.prefix *= F128::one() + tau_prev + rho;
        }
        let tau = *self
            .point
            .get(round)
            .ok_or(SumcheckError::InvalidEqRoundState { round })?;
        self.stepper
            .round(
                SHARED_TICK_BIT | (self.layer_idx << 32) | round as u64,
                1,
                bind,
            )
            .map_err(SumcheckError::backend)?;
        let global = self
            .global
            .read_prefix(6)
            .map_err(|e| SumcheckError::backend(BitzError::from(e)))?;
        let coeffs = global
            .get(1..6)
            .ok_or(SumcheckError::InvalidEqRoundState { round })?;
        Ok(gruen_mul_linear(
            (self.prefix * (F128::one() + tau), self.prefix * tau),
            coeffs,
        ))
    }

    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        if self.point.is_empty() {
            return Err(SumcheckError::InvalidEqRoundState { round: 0 });
        }
        self.stepper
            .round(
                SHARED_TICK_BIT | (self.layer_idx << 32) | self.point.len() as u64,
                1,
                Some(bind),
            )
            .map_err(SumcheckError::backend)
    }
}

struct SharedKeccakTickRounds<'a> {
    driver: &'a mut dyn SharedKeccakDriver,
    rounds: usize,
}

impl ProveRounds<F128> for SharedKeccakTickRounds<'_> {
    fn num_rounds(&self) -> usize {
        self.rounds
    }

    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        _claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        let (coeffs, equality) = self
            .driver
            .tick_round(bind, round)
            .map_err(SumcheckError::backend)?;
        if let Some(eq) = equality {
            Ok(gruen_mul_linear(eq, &coeffs[..3]))
        } else {
            Ok(UnivariatePoly::new(coeffs.to_vec()))
        }
    }

    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        self.driver
            .bind_tick_terminal(bind)
            .map_err(SumcheckError::backend)
    }
}
#[cfg(feature = "cuda")]
fn commit(
    source: &AuxSource,
    reduction: &FoldedReduction,
    rows: AuxiliaryRows,
    t: &mut BinaryJoltTranscript,
) -> Result<AuxiliaryCommitted, BitzError> {
    let (commitment, state) = execution::commit(source, rows, t, None).map_err(device_error)?;
    let reduction = reduction.clone();
    let rows = state.oracle.rows().clone();
    Ok(AuxiliaryCommitted::Resident {
        commitment,
        state: Box::new(state),
        member: Box::new(move |source, claims, gammas, input| {
            reduction
                .member(&rows, source, claims, gammas, input, None)
                .map_err(|e| BinaryJoltProverError::Device(Box::new(e)))
        }),
    })
}
#[cfg(not(feature = "cuda"))]
fn commit(
    source: &AuxSource,
    _: &FoldedReduction,
    rows: AuxiliaryRows,
    t: &mut BinaryJoltTranscript,
) -> Result<AuxiliaryCommitted, BitzError> {
    use binary_jolt_prover::bitz::auxiliary;
    let data: Arc<[[u64; 4]]> = rows.table().to_host()?.into();
    let (root, state) = auxiliary::commit(source.clone(), data.clone(), t).map_err(device_error)?;
    Ok(AuxiliaryCommitted::Device {
        commitment: root,
        state: Box::new(state),
        rows: data,
    })
}
