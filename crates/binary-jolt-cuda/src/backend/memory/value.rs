use binary_jolt_arith::Layout;
use binary_jolt_prover::commitment::BitsCommitmentProver;
use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_prover::plane::{BinaryWitnessView, DigitWord};
use binary_jolt_prover::prover::backend::MemoryValueInputs;
use binary_jolt_prover::prover::{CpuBackend, CpuKernels, ProvingBackend};
use binary_jolt_prover::recorder::{ClaimRecorder, StreamRecorder};
use binary_jolt_prover::stages::memory::value::evaluate_words;
use binary_jolt_prover::stages::StageProver;
use binary_jolt_transcript::schedule::Output as WireOutput;
use binary_jolt_transcript::schedule::{EndState, Schedule, Values};
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::proof::ValEvaluationValues;
use binary_jolt_verifier::stages::append_output_values;
use binary_jolt_verifier::stages::memory::value::verify::{self, Inputs, Output};
use binary_jolt_verifier::stages::memory::value::{
    MemoryValueBatchChallenges, MemoryValueBatchInputClaims,
    MemoryValueBatchSumchecks as VerifierBatch, RamValEvaluationChallenges,
};
use binary_jolt_verifier::statement::{CheckedInputs, FamilyDescriptor};
use binary_jolt_verifier::transcript::{BinaryJoltTranscript, PreparedTranscript};
use jolt_field::{Zero, F128};
use jolt_sumcheck::{BatchPrelude, SequentialRounds};
use jolt_transcript::ProverState;

use super::composite::{
    bank_ids, capture, device_error, reserve_banks, run_batch, shape_error, upload, SourceLayout,
    SourceTables,
};
use super::registers::{BankLayout, Banks};
use super::CudaSession;
use crate::device::schedule::ram::batch::{Batch, BoundMember, LocalStep, Member};
use crate::device::schedule::ram::joint::{Program, Provider};
use crate::device::schedule::ram::ports::Layout as PortLayout;
use crate::device::schedule::ram::value::{suffix_fields, value_member, value_params, ValueSetup};
use crate::device::schedule::ram::{
    self, FoldedValue, Kind, RamPlan, RamStep, ValueTables as RamValueTables, SCRATCH_FIELDS,
};
use crate::device::schedule::registers::{
    value_constants, Member as RegisterMember, MemberPlan, PairedRegistersValue, PairedValueSizes,
    PairedValueTables, RegistersValue, ValueSizes, ValueTables as RegisterValueTables,
};
use crate::device::schedule::ScheduleError;
use crate::device::telemetry::{self, Phase};
use crate::device::{DeviceTable, ExpandedTrace, ProofContext, Shape, TableId, MEMORY_VALUE};

const BATCH: &str = "memory.value";
const VALUE_DEGREE: u8 = Kind::Value.degree() as u8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ValueMember {
    Registers,
    Ram,
}

impl ValueMember {
    fn for_name(name: &str) -> Option<Self> {
        match name {
            "registers_val_evaluation" => Some(Self::Registers),
            "ram_val_evaluation" => Some(Self::Ram),
            _ => None,
        }
    }

    fn outputs(self, kind: RegisterMember) -> usize {
        match self {
            Self::Registers => kind.outputs(),
            // RAM Store and Inc alias the register openings and are absorbed once.
            Self::Ram => 1,
        }
    }
}

macro_rules! value_members {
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
        fn native_routes(_batch: &VerifierBatch<F128>) -> Option<Vec<ValueMember>> {
            [$(value_members!(@present _batch $member $presence).then_some(stringify!($member)),)+]
                .into_iter()
                .flatten()
                .map(ValueMember::for_name)
                .collect()
        }

        fn geometry_claims(_batch: &VerifierBatch<F128>) -> MemoryValueBatchInputClaims<F128> {
            MemoryValueBatchInputClaims {
                $($member: value_members!(@claims _batch $member $presence),)+
            }
        }
    };
}
binary_jolt_verifier::memory_value_batch_sumchecks_members!(value_members);

struct ValueSchedule {
    schedule: Schedule,
    values: Values,
    members: Vec<Member>,
    routes: Vec<ValueMember>,
}

#[derive(Debug)]
pub(super) struct ValueLayout {
    batch: Batch,
    pub(super) program: Option<Program>,
    routes: Vec<ValueMember>,
    pub(super) source: SourceLayout,
    registers: MemberPlan,
    ram: RamPlan,
    register_constants: TableId<F128>,
    register_lt: TableId<F128>,
    register_scratch: TableId<F128>,
    banks: BankLayout<3, 5>,
    scratch_fields: usize,
    suffix_fields: usize,
    ram_a: [TableId<F128>; 3],
    ram_b: [TableId<F128>; 3],
    ram_sizes: [usize; 2],
    ram_cycle: TableId<F128>,
    ram_suffix: TableId<F128>,
    ram_params: TableId<F128>,
    ram_address: TableId<F128>,
    ram_weights: TableId<F128>,
    ram_scratch: TableId<F128>,
    log_t: usize,
}

#[cfg(all(test, feature = "test-utils"))]
impl Batch {
    pub(crate) fn value_fixture(
        shape: &mut Shape,
        layout: &Layout,
    ) -> Result<(Self, Program), ScheduleError> {
        let value = ValueLayout::declare(shape, layout)?;
        Ok((value.batch, value.program.ok_or_else(shape_error)?))
    }
}

struct ValueRegisters {
    banks: Banks<DeviceTable<F128>, 3, 5>,
    constants: DeviceTable<F128>,
    lt: DeviceTable<F128>,
    scratch: DeviceTable<F128>,
}

impl ValueRegisters {
    fn bind<'a>(
        &'a self,
        plan: &'a MemberPlan,
        source: &'a SourceTables,
    ) -> Result<BoundMember<'a>, BinaryJoltProverError> {
        let Self {
            banks,
            constants,
            lt,
            scratch,
        } = self;
        Ok(match (banks, &source.pair) {
            (Banks::Single(a, b), None) => RegistersValue::new(
                plan,
                RegisterValueTables {
                    operands: &source.operands,
                    inc: &source.inc,
                    constants,
                    lt,
                    scratch,
                    a: a.each_ref(),
                    b: b.each_ref(),
                },
            )
            .map_err(device_error)?
            .into(),
            (Banks::Paired(a, b), Some(pair)) => PairedRegistersValue::from_upload(
                plan,
                PairedValueTables {
                    operands: &source.operands,
                    inc: &source.inc,
                    constants,
                    directory: &pair.directory,
                    inc_hi: &pair.inc_hi,
                    inc_map: &pair.inc_map,
                    lt,
                    scratch,
                    a: a.each_ref(),
                    b: b.each_ref(),
                },
                &pair.packed,
                pair.live,
            )
            .map_err(device_error)?
            .into(),
            _ => return Err(device_error(shape_error())),
        })
    }
}

impl ValueLayout {
    fn prepare_registers(
        &self,
        ctx: &ProofContext,
        admitted: &Inputs,
        challenges: &MemoryValueBatchChallenges<F128>,
    ) -> Result<ValueRegisters, BinaryJoltProverError> {
        let register_relation = &admitted.batch.registers_val_evaluation;
        let register_coefficients = &challenges.registers_val_evaluation;
        let register_constants = value_constants(
            [
                register_coefficients.val_coefficient,
                register_coefficients.final_coefficient,
            ],
            register_relation.a_reg(),
            register_relation.r_4(),
        );
        let register_constants =
            upload(ctx, self.register_constants, &register_constants).map_err(device_error)?;
        let register_lt = ctx
            .reserve(self.register_lt, self.suffix_fields)
            .map_err(device_error)?;
        let register_scratch = ctx
            .reserve(self.register_scratch, self.scratch_fields)
            .map_err(device_error)?;
        let banks = self.banks.reserve(ctx).map_err(device_error)?;

        Ok(ValueRegisters {
            banks,
            constants: register_constants,
            lt: register_lt,
            scratch: register_scratch,
        })
    }

    pub(super) fn declare(shape: &mut Shape, layout: &Layout) -> Result<Self, ScheduleError> {
        let log_t = shape.log_t() as usize;
        let register_bits = layout.configuration().log_register_count();
        let ram_bits = layout.log_K_ram();
        let capacity = shape
            .memory_layouts()
            .read
            .as_ref()
            .and_then(|read| read.source.capacity());
        let kind = if capacity.is_some() {
            RegisterMember::ValuePaired
        } else {
            RegisterMember::Value
        };
        let registers = MemberPlan::for_batch(kind, log_t, register_bits)?;
        let ram = RamPlan::for_batch(value_member(log_t))?;
        let relation = VerifierBatch::for_geometry(log_t, layout).map_err(|_| shape_error())?;
        let claims = geometry_claims(&relation);
        let challenges = relation
            .draw_ordered_challenges(&mut blank_transcript())
            .map_err(|_| shape_error())?;
        let ValueSchedule {
            schedule,
            members,
            routes,
            ..
        } = schedule(&relation, &claims, &challenges, log_t, kind)?.ok_or_else(shape_error)?;

        let live = MEMORY_VALUE..=MEMORY_VALUE;
        let batch = Batch::declare(shape, schedule, members, live.clone())?;
        let program = if log_t <= 26 {
            let order = routes
                .iter()
                .map(|r| match r {
                    ValueMember::Registers => Provider::Registers,
                    ValueMember::Ram => Provider::Ram,
                })
                .collect::<Vec<_>>();
            Some(Program::compile(0, log_t, &order, &batch)?)
        } else {
            None
        };
        let source = SourceLayout::declare(shape, layout, capacity, live.clone())?;
        let (a, b, constants, lt, scratch_fields) = if let Some(cap) = capacity {
            let s = PairedValueSizes::new(log_t, register_bits, cap);
            (s.a, s.b, s.constants, s.lt, s.scratch)
        } else {
            let s = ValueSizes::new(log_t, register_bits);
            (s.a, s.b, s.constants, s.lt, s.scratch)
        };
        let ram_sizes = ram::bank_fields(log_t).ok_or_else(shape_error)?;
        let suffix_fields = suffix_fields(log_t)?;
        if lt != suffix_fields {
            return Err(shape_error());
        }
        Ok(Self {
            batch,
            program,
            routes,
            source,
            registers,
            ram,
            register_constants: shape.table(constants, live.clone())?,
            register_lt: shape.table(lt, live.clone())?,
            register_scratch: shape.table(scratch_fields, live.clone())?,
            banks: BankLayout::declare(shape, capacity.is_some(), a, b, live.clone())?,
            scratch_fields,
            suffix_fields,
            ram_a: bank_ids(shape, ram_sizes[0], live.clone())?,
            ram_b: bank_ids(shape, ram_sizes[1], live.clone())?,
            ram_sizes,
            ram_cycle: shape.table(log_t, live.clone())?,
            ram_suffix: shape.table(suffix_fields, live.clone())?,
            ram_params: shape.table(3, live.clone())?,
            ram_address: shape.table(ram_bits, live.clone())?,
            ram_weights: shape.table(ram::point_fields(ram_bits), live.clone())?,
            ram_scratch: shape.table(SCRATCH_FIELDS, live)?,
            log_t,
        })
    }

    pub(super) fn has_pair_writes(&self) -> bool {
        self.registers.member() == RegisterMember::ValuePaired
    }

    pub(super) fn holds_descriptor(&self, descriptor: &FamilyDescriptor) -> bool {
        self.log_t == descriptor.log_T()
            && self.source.holds(descriptor)
            && self.registers.bits() == descriptor.layout().configuration().log_register_count()
    }

    pub(super) fn holds<S: BitsCommitmentScheme>(&self, checked: &CheckedInputs<'_, S>) -> bool {
        self.holds_descriptor(checked.families())
    }

    #[cfg(test)]
    pub(super) fn device_schedule(&self) -> &Schedule {
        self.batch.schedule()
    }

    pub(super) fn wire_values(&self, mut cells: &[F128]) -> Option<ValEvaluationValues> {
        let (mut registers, mut ram) = (None, None);
        for &route in &self.routes {
            let (member, rest) = cells.split_at_checked(route.outputs(self.registers.member()))?;
            match route {
                ValueMember::Registers => registers = Some(member),
                ValueMember::Ram => ram = Some(member),
            }
            cells = rest;
        }
        let [rd_wa, store, inc, pair @ ..] = registers? else {
            return None;
        };
        let [ram_ra] = ram? else {
            return None;
        };
        cells.is_empty().then_some(ValEvaluationValues {
            rd_wa: *rd_wa,
            store: *store,
            inc: *inc,
            ram_ra: *ram_ra,
            pair: if pair.is_empty() {
                None
            } else {
                Some(pair.try_into().ok()?)
            },
            ports: Default::default(),
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the device batch and its canonical inputs"
    )]
    fn fold<D: DigitWord>(
        &self,
        session: &CudaSession<'_>,
        kernels: &CpuKernels<'_, D>,
        witness: BinaryWitnessView<'_>,
        ports: Option<&PortLayout>,
        admitted: &Inputs,
        challenges: &MemoryValueBatchChallenges<F128>,
        mut values: Values,
        (transcript, out): (&mut BinaryJoltTranscript, &mut WireOutput),
        expanded: Option<&ExpandedTrace>,
    ) -> Result<Output, BinaryJoltProverError> {
        let ctx = session.context();
        let register_relation = &admitted.batch.registers_val_evaluation;
        let ram_relation = &admitted.batch.ram_val_evaluation;
        let RamValEvaluationChallenges {
            val_coefficient,
            final_coefficient,
        } = challenges.ram_val_evaluation;

        let upload_span = tracing::info_span!("cuda.memory.value.upload").entered();
        let source = self.source.prepare(
            session,
            kernels,
            witness,
            register_relation.r_bit(),
            expanded,
        )?;
        let registers = self.prepare_registers(ctx, admitted, challenges)?;
        let plan = ram_relation.ports();
        let value_inputs = if !plan.is_empty() {
            let ports = ports
                .filter(|p| &p.plan == plan)
                .ok_or_else(|| device_error(shape_error()))?;
            ports
                .take_value(
                    kernels.session().proof_scope(),
                    ram_relation.a_ram(),
                    ram_relation.r_bit(),
                )
                .map_err(device_error)?
        } else {
            None
        };
        if ram_relation.r_4() != register_relation.r_4() || ram_relation.r_4().len() != self.log_t {
            return Err(device_error(shape_error()));
        }
        let ram_cycle = upload(ctx, self.ram_cycle, ram_relation.r_4()).map_err(device_error)?;
        let ram_bits = ram_relation.a_ram().len();
        let address = upload(ctx, self.ram_address, ram_relation.a_ram()).map_err(device_error)?;
        let projected = value_inputs.as_ref();
        let ram_suffix = ctx
            .reserve(self.ram_suffix, self.suffix_fields)
            .map_err(device_error)?;
        let ram_weights = ctx
            .reserve(self.ram_weights, ram::point_fields(ram_bits))
            .map_err(device_error)?;
        let windows = ValueSetup {
            cycle: &ram_cycle,
            address: &address,
            suffix: &ram_suffix,
            register_lt: &registers.lt,
            weights: &ram_weights,
        }
        .launch(ctx, ram_bits)
        .map_err(device_error)?;
        let params = value_params(
            val_coefficient,
            final_coefficient,
            ram_relation.protection_weight().unwrap_or_else(F128::zero),
        );
        let ram_params = upload(ctx, self.ram_params, &params).map_err(device_error)?;
        let ram_a = reserve_banks(ctx, self.ram_a, self.ram_sizes[0]).map_err(device_error)?;
        let ram_b = reserve_banks(ctx, self.ram_b, self.ram_sizes[1]).map_err(device_error)?;
        let ram_scratch = ctx
            .reserve(self.ram_scratch, SCRATCH_FIELDS)
            .map_err(device_error)?;
        let ram_tables = RamValueTables {
            a: ram_a.each_ref(),
            b: ram_b.each_ref(),
            r_cycle: &ram_cycle,
            suffix: &ram_suffix,
            params: &ram_params,
            trace: &source.trace,
            inc: &source.inc,
            weights: &ram_weights,
            scratch: &ram_scratch,
        };
        let ram = match (&registers.banks, self.routes.as_slice()) {
            (Banks::Single(reg_a, reg_b), [ValueMember::Registers, ValueMember::Ram])
                if self.log_t > 3 =>
            {
                FoldedValue::with_shared_su(
                    &self.ram,
                    ram_tables,
                    windows,
                    ([&reg_a[1], &reg_a[2]], [&reg_b[1], &reg_b[2]]),
                )
            }
            _ => FoldedValue::new(&self.ram, ram_tables, windows),
        }
        .map_err(device_error)?;
        drop(upload_span);

        let members: Vec<BoundMember<'_>> = self
            .routes
            .iter()
            .map(|route| {
                Ok(match route {
                    ValueMember::Registers => registers.bind(&self.registers, &source)?,
                    ValueMember::Ram => BoundMember {
                        inputs: ram
                            .batch_inputs()
                            .iter()
                            .copied()
                            .chain(projected.iter().flat_map(|p| p.inputs()))
                            .collect(),
                        emit: Box::new(|projection, step| {
                            let step = match step {
                                LocalStep::Round(round) => RamStep::Round {
                                    round,
                                    bind: (round != 0).then_some(round),
                                },
                                LocalStep::Outputs { first, len } => RamStep::Terminal {
                                    first,
                                    len,
                                    slot: 0,
                                    bind: self.log_t,
                                },
                            };
                            if let Some(p) = projected {
                                ram.emit_ports(projection, step, p)
                            } else {
                                ram.emit_batch(projection, step)
                            }
                        }),
                    },
                })
            })
            .collect::<Result<_, BinaryJoltProverError>>()?;
        let mut verifier = blank_transcript();
        verifier.duplex_sponge_state = transcript.duplex_sponge_state.clone();
        let (rounds, _, computed) = run_batch(
            &self.batch,
            ctx,
            (transcript, out, 0..0),
            &mut values,
            &members,
            tracing::info_span!("cuda.memory.value.run"),
            tracing::info_span!("cuda.memory.value.replay"),
        )?;
        let _span = tracing::info_span!("cuda.memory.value.finish").entered();
        let mut values = self
            .wire_values(&computed)
            .ok_or_else(|| device_error(shape_error()))?;
        if let Some(p) = projected {
            let fields = p.outputs().map_err(device_error)?;
            let (_, wa) = fields.split_at(plan.families().len());
            values.ports.wa = plan
                .families()
                .iter()
                .zip(wa)
                .filter_map(|(f, &v)| f.writes.then_some(v))
                .collect();
        }
        let claims = values.expand();
        if claims.native_values() != computed {
            return Err(BinaryJoltVerifierError::TerminalMismatch { batch: BATCH }.into());
        }
        let (points, _) = admitted.batch.verify_hosted(
            &admitted.claims,
            &admitted.points,
            challenges,
            &claims,
            &rounds,
            &[],
            &mut verifier,
            &computed,
        )?;
        out.fields("memory.value.wa", &values.ports.wa);
        append_output_values(transcript, &values.ports.wa);
        append_output_values(&mut verifier, &values.ports.wa);
        let end = |transcript: &BinaryJoltTranscript| {
            EndState::capture(transcript).map_err(|_| device_error(shape_error()))
        };
        if end(transcript)? != end(&verifier)? {
            return Err(device_error(shape_error()));
        }
        Ok(Output { claims, points })
    }
}

fn blank_transcript() -> BinaryJoltTranscript {
    ProverState::new_with_seed(&[0; 32].into(), &0_u64, [0; 32])
}

fn native_members(
    head: &BatchPrelude<F128>,
    routes: &[ValueMember],
    log_t: usize,
    kind: RegisterMember,
) -> Option<Vec<Member>> {
    if head.members.len() != routes.len() || head.max_degree != usize::from(VALUE_DEGREE) {
        return None;
    }
    head.members
        .iter()
        .zip(routes)
        .map(|(member, route)| {
            let &[(offset, rounds)] = member.windows.as_slice() else {
                return None;
            };
            (rounds == log_t).then(|| Member {
                offset,
                degrees: vec![VALUE_DEGREE; rounds],
                outputs: route.outputs(kind),
            })
        })
        .collect()
}

fn schedule(
    batch: &VerifierBatch<F128>,
    claims: &MemoryValueBatchInputClaims<F128>,
    challenges: &MemoryValueBatchChallenges<F128>,
    log_t: usize,
    kind: RegisterMember,
) -> Result<Option<ValueSchedule>, ScheduleError> {
    let Some(routes) = native_routes(batch) else {
        return Ok(None);
    };
    let (head, _) = batch
        .begin_batch(
            claims,
            challenges,
            &mut ClaimRecorder::default(),
            &mut blank_transcript(),
        )
        .map_err(|_| shape_error())?;
    let Some(members) = native_members(&head, &routes, log_t, kind) else {
        return Ok(None);
    };
    let degrees = batch.degree_schedule().map_err(|_| shape_error())?;
    let outputs = members.iter().map(|member| member.outputs).sum();
    let (schedule, values) = capture(
        &degrees,
        outputs,
        |recorder, transcript| {
            batch
                .begin_batch(claims, challenges, recorder, transcript)
                .map(|(head, _)| head)
        },
        &head,
    )?;
    Ok(Some(ValueSchedule {
        schedule,
        values,
        members,
        routes,
    }))
}

#[cfg(all(test, not(feature = "cuda")))]
impl CudaSession<'_> {
    pub(in crate::backend) fn check_value_admission<
        S: BitsCommitmentProver,
        T: PreparedTranscript,
        D: DigitWord,
    >(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        channels: (&mut T, &mut WireOutput),
        inputs: MemoryValueInputs<'_>,
    ) -> Result<Output, BinaryJoltProverError> {
        let layout = self
            .shape
            .memory_layouts_for(checked.families())
            .value
            .as_ref()
            .filter(|layout| layout.holds(checked))
            .ok_or_else(|| device_error(shape_error()))?;
        let admitted = verify::from_upstream(
            checked,
            inputs.router_slots,
            inputs.memory_read,
            inputs.memory_image,
            inputs.snapshots,
            inputs.advice,
            evaluate_words,
        )
        .map_err(BinaryJoltVerifierError::from)?;
        assert!(admitted.batch.registers_val_evaluation.has_pair_writes());
        let mut replay = super::replay_verifier(channels.0.integer_prover_transcript());
        let challenges = admitted
            .batch
            .draw_ordered_challenges(&mut replay)
            .map_err(BinaryJoltVerifierError::from)?;
        let candidate = schedule(
            &admitted.batch,
            &admitted.claims,
            &challenges,
            layout.log_t,
            layout.registers.member(),
        )
        .map_err(device_error)?
        .ok_or_else(|| device_error(shape_error()))?;
        assert!(layout.batch.fits(&candidate.schedule, &candidate.members));
        {
            let source = layout.source.audit_registers(
                self,
                kernels,
                inputs.witness,
                admitted.batch.registers_val_evaluation.r_bit(),
            )?;
            let registers = layout.prepare_registers(self.context(), &admitted, &challenges)?;
            let _member = registers.bind(&layout.registers, &source)?;
        }
        let output = CpuBackend.memory_value_stream(checked, kernels, channels, inputs)?;
        let native = output.claims.native_values();
        let values = layout
            .wire_values(&native)
            .ok_or_else(|| device_error(shape_error()))?;
        assert!(values.pair.is_some());
        assert_eq!(values.expand().native_values(), native);
        Ok(output)
    }
}

pub(super) fn prove_value<S, T, D>(
    session: &CudaSession<'_>,
    layout: Option<&ValueLayout>,
    checked: &CheckedInputs<'_, S>,
    kernels: &mut CpuKernels<'_, D>,
    (transcript, out): (&mut T, &mut WireOutput),
    inputs: MemoryValueInputs<'_>,
) -> Result<(Output, bool), BinaryJoltProverError>
where
    S: BitsCommitmentProver,
    T: PreparedTranscript,
    D: DigitWord,
{
    kernels.session().ensure_native(BATCH)?;
    let admit_span = tracing::info_span!("cuda.memory.value.admit").entered();
    // Ready is the decision made by this proof's Read, including for load-only
    // plans. A bound source alone does not mean Read ran on the device.
    let ports = session
        .shape
        .memory_layouts_for(checked.families())
        .read
        .as_ref()
        .and_then(|read| read.ports.as_ref());
    let device = if checked.port_plan().is_empty() {
        layout.is_some_and(|layout| layout.holds(checked))
            && transcript.device_duplex().map_err(device_error)?.is_some()
    } else if let Some(ports) = ports {
        ports
            .ready(kernels.session().proof_scope())
            .map_err(device_error)?
    } else {
        false
    };
    let Some(layout) = layout.filter(|_| device) else {
        if device && ports.is_some_and(|p| p.is_indexed(kernels.session().proof_scope()).is_err()) {
            return Err(device_error(shape_error()));
        }
        drop(admit_span);
        session.allow_host(BATCH)?;
        let _span = tracing::info_span!("cuda.memory.value.cpu").entered();
        return CpuBackend
            .memory_value_stream(checked, kernels, (transcript, out), inputs)
            .map(|proof| (proof, false));
    };
    let admitted = verify::from_upstream(
        checked,
        inputs.router_slots,
        inputs.memory_read,
        inputs.memory_image,
        inputs.snapshots,
        inputs.advice,
        evaluate_words,
    )
    .map_err(BinaryJoltVerifierError::from)?;
    if layout.has_pair_writes() != admitted.batch.registers_val_evaluation.has_pair_writes() {
        return Err(device_error(ScheduleError::ForeignSchedule));
    }
    let challenges = admitted
        .batch
        .draw_ordered_challenges(transcript)
        .map_err(BinaryJoltVerifierError::from)?;
    drop(admit_span);
    telemetry::phase(Phase::Drawn);
    let candidate = {
        let _span = tracing::info_span!("cuda.memory.value.schedule").entered();
        schedule(
            &admitted.batch,
            &admitted.claims,
            &challenges,
            layout.log_t,
            layout.registers.member(),
        )
        .map_err(device_error)?
    };
    if let Some(ValueSchedule {
        schedule,
        values,
        members,
        routes,
    }) = candidate
    {
        if layout.routes == routes && layout.batch.fits(&schedule, &members) {
            return session.with_proof_expansion(kernels.session().proof_scope(), |expanded| {
                if expanded.is_none() {
                    if layout.has_pair_writes() || !checked.port_plan().is_empty() {
                        return Err(device_error(shape_error()));
                    }
                    session.allow_host(BATCH)?;
                }
                layout
                    .fold(
                        session,
                        kernels,
                        inputs.witness,
                        ports,
                        &admitted,
                        &challenges,
                        values,
                        (transcript.integer_prover_transcript(), out),
                        expanded,
                    )
                    .map(|proof| (proof, true))
            });
        }
    }

    if layout.has_pair_writes() || !checked.port_plan().is_empty() {
        return Err(device_error(ScheduleError::ForeignSchedule));
    }
    session.allow_host(BATCH)?;
    let _span = tracing::info_span!("cuda.memory.value.cpu").entered();
    let after_ra = 4 + 2 * usize::from(admitted.batch.registers_val_evaluation.has_pair_writes());
    let proved = admitted.batch.prove(
        kernels,
        &mut SequentialRounds,
        &admitted.claims,
        &admitted.points,
        &challenges,
        StreamRecorder::new(out, BATCH)
            .derived_inputs()
            .derived_outputs(after_ra..after_ra + 2),
        transcript,
    )?;
    out.fields(
        "memory.value.wa",
        &proved.output_claims.ram_val_evaluation.port_wa,
    );
    append_output_values(transcript, &proved.output_claims.ram_val_evaluation.port_wa);
    let values = proved.output_claims.into_wire();
    let output = Output {
        claims: values.expand(),
        points: proved.output_points,
    };
    Ok((output, false))
}

// keep: (c) a repeated store contributes a zero increment at its own cycle in the Value opening
#[cfg(all(test, feature = "test-utils"))]
#[test]
fn straddle_value_includes_zero_increments() {
    super::read::tests::check(false, false);
}
