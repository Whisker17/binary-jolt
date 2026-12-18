#[cfg(all(test, not(feature = "cuda")))]
mod audit;
mod events;
mod fold;
mod ingress;

use std::ops::{Range, RangeInclusive};

use binary_jolt_arith::Layout;
use binary_jolt_kernels::round::eq::eq_table;
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_prover::commitment::BitsCommitmentProver;
use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_prover::plane::{BinaryWitnessView, DigitWord, InitialRam};
use binary_jolt_prover::prover::backend::MemoryReadInputs;
use binary_jolt_prover::prover::{CpuBackend, CpuKernels, ProvingBackend};
use binary_jolt_prover::recorder::{ClaimRecorder, StreamRecorder};
use binary_jolt_prover::stages::memory::read::{prepare_memory_read, PreparedMemoryRead};
use binary_jolt_prover::stages::StageProver;
use binary_jolt_prover::state::ProofScope;
use binary_jolt_transcript::schedule::Output as WireOutput;
use binary_jolt_transcript::schedule::{EndState, Schedule, Values};
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::grinding::VectorProver;
use binary_jolt_verifier::points::WordLift;
use binary_jolt_verifier::proof::ReadCheckingValues;
use binary_jolt_verifier::public::io::word_at;
use binary_jolt_verifier::stages::append_output_values;
use binary_jolt_verifier::stages::memory::read::verify::{
    MemoryReadBatchChallenges, MemoryReadBatchInputClaims, MemoryReadBatchOutputClaims,
    MemoryReadBatchSumchecks as VerifierBatch, Output,
};
use binary_jolt_verifier::stages::memory::read::RamOutputCheck;
use binary_jolt_verifier::stages::reduce::ports::PortFamilies;
use binary_jolt_verifier::statement::{CheckedInputs, FamilyDescriptor};
use binary_jolt_verifier::sumcheck::degree_schedule;
use binary_jolt_verifier::transcript::{BinaryJoltTranscript, PreparedTranscript};
use jolt_field::{Zero, F128};
use jolt_sumcheck::{BatchPrelude, SequentialRounds};
use jolt_transcript::ProverState;

pub(in crate::backend) use self::events::ReadPorts;
#[cfg(all(test, feature = "test-utils", not(feature = "cuda")))]
pub(super) use self::ingress::emit_compact_for_audit;
use self::ingress::Ingress;
use super::composite::{
    bank_ids, capture, device_error, reserve_banks, run_batch, shape_error, upload, SourceLayout,
    SourceTables,
};
use super::registers::{gf_capacity, BankLayout, Banks};
use super::CudaSession;
use crate::device::schedule::ram::address::{AddressLayout, AddressTables, MAX_RANGES};
use crate::device::schedule::ram::batch::{Batch, BoundMember, LocalStep, Member};
use crate::device::schedule::ram::cycle::{chunk_fields, cycle_member, CycleTables};
use crate::device::schedule::ram::joint::{Program, Provider as ReadMember};
use crate::device::schedule::ram::output::{
    output_member, pack_words, reconstruct_words, OutputTables,
};
use crate::device::schedule::ram::ports::{
    history::HistoryIdentity, indexed::IncomingImage, Built, IndexedPorts, Layout as PortLayout,
    LiveSource, PortBinding, PreparedBuild, RamPortCounts, ResidentPorts,
};
use crate::device::schedule::ram::{
    self, FoldedCycle, FoldedOutput, Kind, RamInitial, RamPlan, RamRanges, RamStep, RamTrace,
    SCRATCH_FIELDS,
};
use crate::device::schedule::registers::{
    paired_read_constants, read_constants, read_equality, Member as RegisterMember, MemberPlan,
    PairedReadSizes, PairedReadTables, PairedRegistersRead, ReadSizes, ReadTables, RegistersRead,
};
use crate::device::schedule::ScheduleError;
use crate::device::telemetry::{self, Phase, Producer, Stage};
use crate::device::{
    DeviceTable, ExpandedTrace, ProofContext, Shape, StaticInput, StreamInputs, TableId,
    MEMORY_READ,
};
use crate::CapabilityMiss;

const BATCH: &str = "memory.read";

impl ReadMember {
    fn for_name(name: &str) -> Option<Self> {
        match name {
            "registers_read_checking" => Some(Self::Registers),
            "ram_read_checking" => Some(Self::Ram),
            "ram_output_check" => Some(Self::Output),
            _ => None,
        }
    }

    fn outputs(self, registers: RegisterMember) -> usize {
        match self {
            Self::Registers => registers.outputs(),
            Self::Ram => Kind::Cycle.outputs(),
            Self::Output => Kind::Output.outputs(),
        }
    }
}

macro_rules! read_members {
    (@present $batch:ident $member:ident required) => { true };
    (@present $batch:ident $member:ident optional) => { $batch.$member.is_some() };
    (@claims $batch:ident $member:ident required) => { Default::default() };
    (@claims $batch:ident $member:ident optional) => {
        $batch.$member.as_ref().map(|_| Default::default())
    };
    (
        batch = $batch:ident, label = $label:literal,
        aggregates = {
            input_claims = $claims:ident,
            input_points = $points:ident,
            output_claims = $output:ident,
            output_points = $output_points:ident,
            challenges = $challenges:ident,
        },
        shape = $shape:ident,
        members = [$({ name: $member:ident, relation: $relation:path, presence: $presence:ident },)+]
    ) => {
        fn native_routes(_batch: &VerifierBatch<F128>) -> Option<Vec<ReadMember>> {
            [$(read_members!(@present _batch $member $presence).then_some(stringify!($member)),)+]
                .into_iter()
                .flatten()
                .map(ReadMember::for_name)
                .collect()
        }

        fn geometry_claims(_batch: &VerifierBatch<F128>) -> MemoryReadBatchInputClaims<F128> {
            MemoryReadBatchInputClaims {
                $($member: read_members!(@claims _batch $member $presence),)+
            }
        }
    };
}
binary_jolt_verifier::memory_read_batch_sumchecks_members!(read_members);

struct ReadSchedule {
    schedule: Schedule,
    values: Values,
    members: Vec<Member>,
    routes: Vec<ReadMember>,
}

#[derive(Debug)]
struct PairLayout {
    a: [TableId<F128>; 2],
    b: [TableId<F128>; 2],
    banks: [usize; 2],
    point: TableId<F128>,
    eq: TableId<F128>,
    scratch: TableId<F128>,
    weights: TableId<F128>,
}

struct PairTables {
    a: [DeviceTable<F128>; 2],
    b: [DeviceTable<F128>; 2],
    point: DeviceTable<F128>,
    eq: DeviceTable<F128>,
    scratch: DeviceTable<F128>,
    weights: DeviceTable<F128>,
    windows: Vec<[usize; 4]>,
}

impl PairLayout {
    fn declare(
        shape: &mut Shape,
        rounds: usize,
        address_bits: usize,
        live: RangeInclusive<u32>,
    ) -> Result<Self, ScheduleError> {
        let banks = ram::bank_fields(rounds).ok_or_else(shape_error)?;
        Ok(Self {
            a: bank_ids(shape, banks[0], live.clone())?,
            b: bank_ids(shape, banks[1], live.clone())?,
            banks,
            point: shape.table(rounds, live.clone())?,
            eq: shape.table(ram::suffix_fields(rounds)?, live.clone())?,
            scratch: shape.table(SCRATCH_FIELDS, live.clone())?,
            weights: shape.table(ram::point_fields(address_bits), live)?,
        })
    }

    fn prepare(
        &self,
        ctx: &ProofContext,
        point: &[F128],
        address_bits: usize,
    ) -> Result<PairTables, BinaryJoltProverError> {
        let (eq, windows) = ram::suffix_equality(point);
        Ok(PairTables {
            a: reserve_banks(ctx, self.a, self.banks[0]).map_err(device_error)?,
            b: reserve_banks(ctx, self.b, self.banks[1]).map_err(device_error)?,
            point: upload(ctx, self.point, point).map_err(device_error)?,
            eq: upload(ctx, self.eq, &eq).map_err(device_error)?,
            scratch: ctx
                .reserve(self.scratch, SCRATCH_FIELDS)
                .map_err(device_error)?,
            weights: ctx
                .reserve(self.weights, ram::point_fields(address_bits))
                .map_err(device_error)?,
            windows,
        })
    }
}

#[derive(Debug)]
pub(super) struct ReadLayout {
    batches: [Batch; 2],
    programs: [Option<Program>; 2],
    pub(super) source: SourceLayout,
    registers: MemberPlan,
    banks: BankLayout<2, 4>,
    checkpoint_fields: usize,
    scratch_fields: usize,
    constants: TableId<F128>,
    eq: TableId<F128>,
    checkpoints: TableId<F128>,
    scratch: TableId<F128>,
    address: AddressLayout,
    pub(super) ports: Option<PortLayout>,
    ingress: Option<Ingress>,
    cycle: RamPlan,
    cycle_tables: PairLayout,
    output: RamPlan,
    output_tables: PairLayout,
    initial: TableId<F128>,
    ranges: TableId<F128>,
    gamma: TableId<F128>,
    lift: TableId<F128>,
    chunks: TableId<F128>,
    final_words: TableId<F128>,
    io: TableId<F128>,
    log_t: usize,
    ram_bits: usize,
}

impl Shape {
    /// Declares the occupied scan for this cut. Prefix capacity counts contracted
    /// fields, independent of the number of live calls.
    pub fn memory_read_with_ports<S: BitsCommitmentProver>(
        &mut self,
        checked: &CheckedInputs<'_, S>,
        counts: RamPortCounts,
        prefix_capacity: usize,
    ) -> Result<(), ScheduleError> {
        if self.log_t() as usize != checked.log_T() {
            return Err(shape_error());
        }
        if checked.port_plan().is_empty() {
            if counts != RamPortCounts::default() {
                return Err(shape_error());
            }
            return self.memory_read_for_families(
                checked.families(),
                checked.port_plan(),
                checked.port_families(),
                prefix_capacity,
            );
        }
        self.declare_memory(
            BATCH,
            |slots| &mut slots.read,
            |shape| {
                let ports = PortLayout::declare(
                    shape,
                    checked.log_K_ram(),
                    checked.port_plan(),
                    checked.port_families(),
                    counts,
                    prefix_capacity,
                )?;
                ReadLayout::configured(
                    shape,
                    checked.layout(),
                    gf_capacity(checked.families()),
                    Some((ports, counts)),
                )
            },
        )
    }
}

impl CudaSession<'_> {
    /// The caller selects Output from the admitted statement before graph capture.
    pub fn memory_programs<S: BitsCommitmentProver>(
        &self,
        checked: &CheckedInputs<'_, S>,
        output: bool,
    ) -> Result<(&Program, &Program), ScheduleError> {
        let layouts = self.shape.memory_layouts_for(checked.families());
        let read = layouts
            .read
            .as_ref()
            .filter(|r| r.holds(checked))
            .ok_or_else(shape_error)?;
        let value = layouts
            .value
            .as_ref()
            .filter(|v| v.holds(checked))
            .ok_or_else(shape_error)?;
        Ok((
            read.programs[usize::from(output)]
                .as_ref()
                .ok_or_else(shape_error)?,
            value.program.as_ref().ok_or_else(shape_error)?,
        ))
    }

    /// Borrows one replay invocation through the last memory consumer.
    pub fn bind_indexed_ports<S: BitsCommitmentProver>(
        &self,
        checked: &CheckedInputs<'_, S>,
        expected: HistoryIdentity,
        invocation: u64,
        incoming: &IncomingImage,
        source: IndexedPorts,
    ) -> Result<PortBinding<'_>, ScheduleError> {
        let output = !checked.continuation().is_some_and(|c| c.has_output());
        let (read, value) = self.memory_programs(checked, output)?;
        let id = source.identity();
        let prep = checked.preprocessing();
        if id.suite != prep.hash_suite()
            || id.program != *prep.program().binding_digest()
            || id.lowest_address != prep.program().metadata().lowest_address
            || prep.descriptor_digest().map(|d| d.0) != Some(id.descriptor)
        {
            return Err(shape_error());
        }
        let layouts = self.shape.memory_layouts_for(checked.families());
        layouts
            .read
            .as_ref()
            .and_then(|r| r.ports.as_ref())
            .ok_or_else(shape_error)?
            .bind_indexed(expected, invocation, incoming, source, [read, value])
    }
}

#[cfg(all(test, feature = "test-utils"))]
impl Batch {
    pub(crate) fn read_fixture(
        shape: &mut Shape,
        layout: &Layout,
        ports: PortLayout,
        counts: RamPortCounts,
        output: bool,
    ) -> Result<(Self, Program), ScheduleError> {
        let read = ReadLayout::configured(shape, layout, None, Some((ports, counts)))?;
        let (batch, program) = read
            .batches
            .into_iter()
            .zip(read.programs)
            .nth(usize::from(output))
            .ok_or_else(shape_error)?;
        Ok((batch, program.ok_or_else(shape_error)?))
    }
}

impl ReadLayout {
    pub(super) fn declare(shape: &mut Shape, layout: &Layout) -> Result<Self, ScheduleError> {
        Self::configured(shape, layout, None, None)
    }

    fn configured(
        shape: &mut Shape,
        layout: &Layout,
        capacity: Option<usize>,
        ports: Option<(PortLayout, RamPortCounts)>,
    ) -> Result<Self, ScheduleError> {
        let log_t = shape.log_t() as usize;
        let ram_bits = layout.log_K_ram();
        let register_bits = layout.configuration().log_register_count();
        let live = MEMORY_READ..=MEMORY_READ;
        let kind = if capacity.is_some() {
            RegisterMember::ReadPaired
        } else {
            RegisterMember::Read
        };
        let registers = MemberPlan::for_batch(kind, log_t, register_bits)?;
        let mut relation = VerifierBatch::for_geometry(log_t, layout).map_err(|_| shape_error())?;
        if let Some((ports, _)) = &ports {
            let output = relation.ram_output_check.as_ref().ok_or_else(shape_error)?;
            relation = VerifierBatch::new_with_output(
                layout,
                vec![F128::zero(); 6],
                vec![F128::zero(); log_t],
                output.io().clone(),
                Some(output.tau().to_vec()),
                ports.plan.clone(),
            )
            .map_err(|_| shape_error())?;
            relation.ram_read_checking = relation
                .ram_read_checking
                .with_protection(Vec::new().into(), F128::zero());
        }
        let mut declare_batch = |relation: &VerifierBatch<F128>| {
            let claims = geometry_claims(relation);
            let challenges = relation
                .draw_challenges(&mut blank_transcript())
                .map_err(|_| shape_error())?;
            let candidate =
                schedule(relation, &claims, &challenges, kind)?.ok_or_else(shape_error)?;
            let batch = Batch::declare(shape, candidate.schedule, candidate.members, live.clone())?;
            let program = if (register_bits..=25).contains(&ram_bits) && log_t <= 26 {
                Some(Program::compile(
                    ram_bits,
                    log_t,
                    &candidate.routes,
                    &batch,
                )?)
            } else {
                None
            };
            Ok::<_, ScheduleError>((batch, program))
        };
        let (with_output, with_program) = declare_batch(&relation)?;
        relation.ram_output_check = None;
        let (without_output, without_program) = declare_batch(&relation)?;
        let source = SourceLayout::declare(shape, layout, capacity, live.clone())?;
        let (a, b, constants, eq, checkpoint_fields, scratch_fields) = if let Some(cap) = capacity {
            let s = PairedReadSizes::new(log_t, register_bits, cap);
            (s.a, s.b, s.constants, s.eq, s.checkpoints, s.scratch)
        } else {
            let s = ReadSizes::new(log_t, register_bits);
            (s.a, s.b, s.constants, s.eq, s.checkpoints, s.scratch)
        };
        let words = 1 << ram_bits;
        Ok(Self {
            batches: [without_output, with_output],
            programs: [without_program, with_program],
            source,
            registers,
            banks: BankLayout::declare(shape, capacity.is_some(), a, b, live.clone())?,
            constants: shape.table(constants, live.clone())?,
            eq: shape.table(eq, live.clone())?,
            checkpoints: shape.table(checkpoint_fields, live.clone())?,
            scratch: shape.table(scratch_fields, live.clone())?,
            checkpoint_fields,
            scratch_fields,
            address: match &ports {
                Some((_, counts)) => AddressLayout::declare_with_ports(
                    shape,
                    log_t,
                    ram_bits,
                    live.clone(),
                    *counts,
                )?,
                None => AddressLayout::declare(shape, log_t, ram_bits, live.clone())?,
            },
            ingress: None,
            ports: ports.map(|(p, _)| p),
            cycle: RamPlan::for_batch(cycle_member(ram_bits, log_t))?,
            cycle_tables: PairLayout::declare(shape, log_t, ram_bits, live.clone())?,
            output: RamPlan::for_batch(output_member(ram_bits))?,
            output_tables: PairLayout::declare(shape, ram_bits, ram_bits, live.clone())?,
            initial: shape.static_input(StaticInput::RamInitial, words, live.clone())?,
            ranges: shape.table(MAX_RANGES, live.clone())?,
            gamma: shape.table(1, live.clone())?,
            lift: shape.table(64, live.clone())?,
            chunks: shape.table(chunk_fields(log_t).ok_or_else(shape_error)?, live.clone())?,
            final_words: shape.table(words / 2, live.clone())?,
            io: shape.table(words / 2, live)?,
            log_t,
            ram_bits,
        })
    }

    pub(super) fn has_pair_reads(&self) -> bool {
        self.registers.member() == RegisterMember::ReadPaired
    }

    pub(super) fn holds<S: BitsCommitmentScheme>(&self, checked: &CheckedInputs<'_, S>) -> bool {
        self.ports.as_ref().map_or_else(
            || checked.port_plan().is_empty(),
            |p| p.matches(checked.port_plan(), checked.port_families()),
        ) && self.log_t == checked.log_T()
            && self.source.holds(checked.families())
            && self.registers.bits() == checked.layout().configuration().log_register_count()
    }

    pub(super) fn covers_compact_ports<S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
    ) -> bool {
        self.holds(checked)
            && self.ingress.is_some()
            && self.ports.as_ref().is_some_and(PortLayout::has_compact)
    }

    pub(super) fn covers_compact_ports_descriptor(
        &self,
        descriptor: &FamilyDescriptor,
        ports: &PortFamilies,
    ) -> bool {
        self.ports
            .as_ref()
            .is_some_and(|p| p.has_compact() && p.matches_families(ports))
            && self.ingress.is_some()
            && self.log_t == descriptor.log_T()
            && self.source.holds(descriptor)
            && self.registers.bits() == descriptor.layout().configuration().log_register_count()
    }

    fn prepare_initial<S: BitsCommitmentScheme>(
        &self,
        session: &CudaSession<'_>,
        checked: &CheckedInputs<'_, S>,
        initial: InitialRam<'_>,
    ) -> Result<RamInitial, BinaryJoltProverError> {
        let ctx = session.context();
        let _prepare = tracing::info_span!("cuda.memory.read.ram_initial").entered();
        let resident_snapshot = if cfg!(feature = "cuda") && !initial.is_empty() {
            checked.continuation().and_then(|cont| {
                let &snapshot_in = cont.snapshot_in()?;
                let snapshot_rows = session.incoming_snapshot_rows(cont.index(), snapshot_in)?;
                let expected_len = initial.len();
                let word_count = (snapshot_rows.len() as u64).checked_mul(4)?;
                if !(1..=32).contains(&self.ram_bits) {
                    return None;
                }
                let limit = 1_u64 << self.ram_bits;
                (ctx.same_ordinal(&snapshot_rows.ctx)
                    && word_count > 0
                    && word_count <= limit
                    && (expected_len as u64) <= word_count)
                    .then_some((snapshot_rows, expected_len))
            })
        } else {
            None
        };
        if let Some((snapshot_rows, expected_len)) = resident_snapshot {
            return RamInitial::compact_from_snapshot(
                ctx,
                self.initial,
                self.ram_bits,
                snapshot_rows,
                expected_len,
            )
            .map_err(device_error);
        }
        let cache = if checked.continuation().is_none() {
            session.stream.as_deref()
        } else {
            None
        };
        telemetry::child(
            Stage::Read,
            Producer::HostPreparation("ram.initial"),
            || match cache {
                Some(cache) => cache
                    .ram_initial(
                        ctx,
                        self.initial,
                        self.ram_bits,
                        initial,
                        session
                            .binding
                            .as_ref()
                            .and_then(|binding| binding.ram_ports.lock().ok()?.digest.take()),
                    )
                    .map_err(device_error),
                None => StreamInputs::stage_ram_initial(ctx, self.initial, self.ram_bits, initial)
                    .map_err(device_error),
            },
        )
    }

    fn prepare_output(
        &self,
        ctx: &ProofContext,
        witness: BinaryWitnessView<'_>,
        output: &RamOutputCheck<F128>,
        (trace, initial): (&RamTrace, &RamInitial),
        expanded: Option<&ExpandedTrace>,
        ports: Option<&Built>,
    ) -> Result<ReadOutputTables, BinaryJoltProverError> {
        let io = output.io();
        let window = io.io_mask_start as u64..io.io_mask_end as u64;
        let words = window
            .clone()
            .map(|index| word_at(io, index as usize))
            .collect::<Vec<_>>();
        let io = upload(ctx, self.io, &pack_words(&words)).map_err(device_error)?;
        let tables = self
            .output_tables
            .prepare(ctx, output.tau(), self.ram_bits)?;
        let words = if let Some(expanded) = expanded {
            let inc = expanded
                .words()
                .get(TraceLayout::inc_word())
                .ok_or_else(|| device_error(shape_error()))?;
            tracing::info_span!("cuda.memory.read.upload.final_ram").in_scope(|| {
                reconstruct_words(ctx, self.final_words, trace, initial, inc, ports)
                    .map_err(device_error)
            })?
        } else {
            let mut dense = pack_words(witness.final_ram());
            dense.resize(1 << (self.ram_bits - 1), F128::zero());
            upload(ctx, self.final_words, &dense).map_err(device_error)?
        };
        Ok(ReadOutputTables {
            tables,
            words,
            io,
            window,
        })
    }
}

struct ReadOutputTables {
    tables: PairTables,
    words: DeviceTable<F128>,
    io: DeviceTable<F128>,
    window: Range<u64>,
}

fn blank_transcript() -> BinaryJoltTranscript {
    ProverState::new_with_seed(&[0; 32].into(), &0_u64, [0; 32])
}

fn wire_values(
    routes: &[ReadMember],
    kind: RegisterMember,
    mut cells: &[F128],
) -> Option<ReadCheckingValues> {
    let (mut registers, mut ram, mut ram_final) = (None, None, None);
    for &route in routes {
        let (member, rest) = cells.split_at_checked(route.outputs(kind))?;
        match route {
            ReadMember::Registers => registers = Some(member),
            ReadMember::Ram => ram = Some(member),
            ReadMember::Output => ram_final = member.first().copied(),
        }
        cells = rest;
    }
    let [rs1_ra, rs2_ra, rd_wa, registers_val, pair @ ..] = registers? else {
        return None;
    };
    let [ram_ra, ram_val] = ram? else {
        return None;
    };
    cells.is_empty().then_some(ReadCheckingValues {
        rs1_ra: *rs1_ra,
        rs2_ra: *rs2_ra,
        rd_wa: *rd_wa,
        registers_val: *registers_val,
        ram_ra: *ram_ra,
        ram_val: *ram_val,
        ram_final,
        pair: if pair.is_empty() {
            None
        } else {
            Some(pair.try_into().ok()?)
        },
        ports: Default::default(),
    })
}

fn schedule(
    batch: &VerifierBatch<F128>,
    claims: &MemoryReadBatchInputClaims<F128>,
    challenges: &MemoryReadBatchChallenges<F128>,
    kind: RegisterMember,
) -> Result<Option<ReadSchedule>, ScheduleError> {
    let ram = &batch.ram_read_checking;
    if ram
        .protection()
        .is_some_and(|(ranges, _)| ranges.len() > MAX_RANGES)
    {
        return Ok(None);
    }
    let (head, _) = batch
        .begin_batch(
            claims,
            challenges,
            &mut ClaimRecorder::default(),
            &mut blank_transcript(),
        )
        .map_err(|_| shape_error())?;
    let Some(routes) = native_routes(batch) else {
        return Ok(None);
    };
    if routes.len() != head.members.len() {
        return Ok(None);
    }
    let register_bits = batch
        .registers_read_checking
        .configuration()
        .log_register_count();
    let log_t = ram.r_3().len();
    let Some(members) = head
        .members
        .iter()
        .zip(&routes)
        .map(|(member, &route)| {
            let degrees = match route {
                ReadMember::Registers => (0..register_bits + log_t)
                    .map(|r| kind.degree(r, register_bits))
                    .collect(),
                ReadMember::Ram => [
                    vec![if ram.ports().plan().is_empty() { 2 } else { 3 }; ram.a()],
                    vec![3; log_t],
                ]
                .concat(),
                ReadMember::Output => vec![3; batch.ram_output_check.as_ref()?.tau().len()],
            };
            let &[(offset, rounds)] = member.windows.as_slice() else {
                return None;
            };
            (rounds == degrees.len()).then_some(Member {
                offset,
                degrees,
                outputs: route.outputs(kind),
            })
        })
        .collect::<Option<Vec<_>>>()
    else {
        return Ok(None);
    };
    let outputs = members.iter().map(|member| member.outputs).sum();
    // for_geometry constructs scalar registers. The verifier schedules the
    // whole register window at its maximum degree, including address rounds.
    let mut degrees = batch.degree_schedule().map_err(|_| shape_error())?;
    let paired_geometry =
        kind == RegisterMember::ReadPaired && !batch.registers_read_checking.has_pair_reads();
    if paired_geometry {
        let register = routes
            .iter()
            .position(|&r| r == ReadMember::Registers)
            .ok_or_else(shape_error)?;
        let member = &members[register];
        let mut widths = degrees.degrees().collect::<Vec<_>>();
        widths
            .get_mut(member.offset..member.offset + member.degrees.len())
            .ok_or_else(shape_error)?
            .fill(usize::from(kind.degree(register_bits, register_bits)));
        degrees = degree_schedule(&widths).map_err(|_| shape_error())?;
    }
    let (schedule, values) = capture(
        &degrees,
        outputs,
        |recorder, transcript| {
            let (head, _) = batch
                .begin_batch(claims, challenges, recorder, transcript)
                .map_err(|_| shape_error())?;
            if paired_geometry {
                BatchPrelude::try_new_scheduled(head.members, degrees.clone())
                    .map_err(|_| shape_error())
            } else {
                Ok(head)
            }
        },
        &head,
    )?;
    Ok(Some(ReadSchedule {
        schedule,
        values,
        members,
        routes,
    }))
}

struct ReadRoute<'a> {
    layout: &'a ReadLayout,
    ports: Option<(&'a PortLayout, PreparedBuild<'a>)>,
}

fn paired_source<S: BitsCommitmentProver>(
    session: &CudaSession<'_>,
    ports: &PortLayout,
    checked: &CheckedInputs<'_, S>,
    proof: ProofScope,
) -> Result<Option<LiveSource>, BinaryJoltProverError> {
    let layouts = session.shape.memory_layouts_for(checked.families());
    if layouts
        .value
        .as_ref()
        .is_some_and(|value| value.holds(checked))
    {
        ports.source(proof).map_err(device_error)
    } else {
        Ok(None)
    }
}

// Only an occupied Read needs a matching Value. Its lift is already fixed by
// router.slots, so the resident scan can start before the first memory draw.
fn admit<'a, S: BitsCommitmentProver>(
    session: &'a CudaSession<'_>,
    layout: &'a ReadLayout,
    checked: &CheckedInputs<'_, S>,
    proof: ProofScope,
    transcript: &impl PreparedTranscript,
    inputs: &MemoryReadInputs<'_>,
) -> Result<Option<ReadRoute<'a>>, BinaryJoltProverError> {
    if transcript.device_duplex().map_err(device_error)?.is_none() {
        return Ok(None);
    }
    if inputs.router_cycles.reflected.is_some() != layout.has_pair_reads() {
        return Err(device_error(ScheduleError::ForeignSchedule));
    }
    let Some(ports) = &layout.ports else {
        return Ok(Some(ReadRoute {
            layout,
            ports: None,
        }));
    };
    if ports.is_indexed(proof).map_err(device_error)? {
        return Err(device_error(ScheduleError::Unsupported {
            op_index: 0,
            op: "indexed RAM requires the resident interpreter and register providers",
        }));
    }
    let Some(source) = paired_source(session, ports, checked, proof)? else {
        return Ok(None);
    };
    if inputs.witness.cycle_count() != 1 << layout.log_t {
        return Ok(None);
    }
    session.with_proof_expansion(proof, |expanded| {
        let (Some(expanded), Some(bit)) = (expanded, inputs.router_slots.x.get(..6)) else {
            return Ok(None);
        };
        let built = ports
            .prepare_build(session.context(), source, expanded, bit, layout.lift)
            .map_err(device_error)?;
        Ok(built.map(|built| ReadRoute {
            layout,
            ports: Some((ports, built)),
        }))
    })
}

pub(super) fn prove_read<S, T, D>(
    session: &CudaSession<'_>,
    layout: Option<&ReadLayout>,
    checked: &CheckedInputs<'_, S>,
    kernels: &mut CpuKernels<'_, D>,
    (transcript, vectors, out): (&mut T, &mut VectorProver, &mut WireOutput),
    inputs: MemoryReadInputs<'_>,
) -> Result<(Output, bool), BinaryJoltProverError>
where
    S: BitsCommitmentProver,
    T: PreparedTranscript,
    D: DigitWord,
{
    kernels.session().ensure_native(BATCH)?;
    let admit_span = tracing::info_span!("cuda.memory.read.admit").entered();
    let matching = layout.filter(|layout| layout.holds(checked));
    let (lease, compact_lease) = match matching
        .map(|layout| layout.stage_ports(session, kernels, &inputs))
        .transpose()?
        .flatten()
    {
        Some((lease, compact)) => (Some(lease), compact),
        None => (None, None),
    };
    let route = match matching {
        Some(layout) => admit(
            session,
            layout,
            checked,
            kernels.session().proof_scope(),
            transcript,
            &inputs,
        )?,
        None => None,
    };
    let Some(ReadRoute { layout, ports }) = route else {
        if let Some(p) = layout.and_then(|l| l.ports.as_ref()) {
            if p.is_indexed(kernels.session().proof_scope())
                .map_err(device_error)?
            {
                return Err(device_error(shape_error()));
            }
        }
        drop(compact_lease);
        drop(admit_span);
        if session
            .shape
            .memory_layouts_for(checked.families())
            .covers_hosted_ports(checked)
        {
            return Err(device_error(CapabilityMiss::Stage { stage: BATCH }));
        }
        session.allow_host(BATCH)?;
        let _cpu = tracing::info_span!("cuda.memory.read.cpu").entered();
        return CpuBackend
            .memory_read_stream(checked, kernels, (transcript, vectors, out), inputs)
            .map(|proved| (proved, false));
    };
    let built = ports
        .map(|(_, build)| build.launch())
        .transpose()
        .map_err(device_error)?;
    let prepared = prepare_memory_read(
        checked,
        transcript,
        &mut vectors.writing(|word| {
            out.append("memory.read.phase", "nonce", &word.to_le_bytes());
        }),
        inputs.router_slots,
        inputs.memory,
        inputs.router_cycles,
    )?;
    drop(admit_span);
    telemetry::phase(Phase::Drawn);
    let candidate = tracing::info_span!("cuda.memory.read.schedule").in_scope(|| {
        schedule(
            &prepared.batch,
            &prepared.claims,
            &prepared.challenges,
            layout.registers.member(),
        )
    });
    if let Some(candidate) = candidate.map_err(device_error)? {
        let batch = &layout.batches[usize::from(prepared.batch.ram_output_check.is_some())];
        if batch.fits(&candidate.schedule, &candidate.members) {
            return session.with_proof_expansion(kernels.session().proof_scope(), |expanded| {
                if expanded.is_none() {
                    if layout.has_pair_reads() || built.is_some() {
                        return Err(device_error(shape_error()));
                    }
                    session.allow_host(BATCH)?;
                }
                let proved = layout.fold(
                    session,
                    checked,
                    kernels,
                    inputs.witness,
                    prepared,
                    built,
                    candidate,
                    (transcript.integer_prover_transcript(), out),
                    expanded,
                )?;
                if lease.is_some() || compact_lease.is_some() {
                    let proof = session
                        .binding
                        .as_ref()
                        .ok_or_else(|| device_error(shape_error()))?;
                    if let Some(lease) = lease {
                        proof
                            .ram_ports
                            .lock()
                            .map_err(|_| device_error(shape_error()))?
                            .lease = Some(lease);
                    }
                    if let Some(compact_lease) = compact_lease {
                        *proof
                            .compact_ports
                            .lock()
                            .map_err(|_| device_error(shape_error()))? = Some(compact_lease);
                    }
                }
                Ok((proved, true))
            });
        }
    }
    if built.is_some() || layout.has_pair_reads() {
        return Err(device_error(ScheduleError::ForeignSchedule));
    }
    session.allow_host(BATCH)?;
    let _cpu = tracing::info_span!("cuda.memory.read.cpu").entered();
    let proved = prepared.batch.prove(
        kernels,
        &mut SequentialRounds,
        &prepared.claims,
        &prepared.points,
        &prepared.challenges,
        StreamRecorder::new(out, BATCH).derived_inputs(),
        transcript,
    )?;
    let ram = &proved.output_claims.ram_read_checking;
    out.fields("memory.read.ra", &ram.port_ra);
    out.fields("memory.read.wa", &ram.port_wa);
    append_output_values(transcript, &ram.port_ra);
    append_output_values(transcript, &ram.port_wa);
    let relation = &prepared.batch.ram_read_checking;
    let values = proved.output_claims.into_wire();
    let output = prepared.protection.output(
        relation,
        MemoryReadBatchOutputClaims::from_wire(&values),
        proved.output_points,
    )?;
    Ok((output, false))
}

#[cfg(all(test, feature = "test-utils"))]
pub(super) mod tests;
