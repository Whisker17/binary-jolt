#[cfg(all(test, not(feature = "cuda")))]
mod audit;
mod prove;
mod terminals;
#[cfg(test)]
mod tests;

use crate::device::telemetry::Phase;
use binary_jolt_transcript::schedule::Output as WireOutput;
use std::ffi::c_int;
use std::fmt::{Debug, Formatter, Result as FmtResult};
use std::sync::{Arc, OnceLock};

use binary_jolt_arith::{Bytecode, BytecodeRow, Layout};
use binary_jolt_kernels::router::{
    cycle::RouterRoundPlan,
    lift::{lift_plan_dimensions, LiftPlan},
    shape::RouterShape,
};
use binary_jolt_kernels::source::{layout::TraceLayout, trace::TraceShape, SourceDimensions};
use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_prover::optimized::routers::router_shapes;
use binary_jolt_prover::plane::DigitWord;
use binary_jolt_prover::prover::{CpuBackend, CpuKernels, ProvingBackend};
use binary_jolt_prover::recorder::{ClaimBinding, ClaimLayout, ClaimRecorder};
use binary_jolt_prover::stages::hosted::device::{
    AttachedLinkSpec, CycleLinkSpec, CycleTermsSpec, DeviceMemberTerminal, HostedDeviceSpec,
    NativeCyclesSpec, ResidentJoinPosition,
};
use binary_jolt_prover::stages::hosted::HostedProver;
use binary_jolt_prover::stages::router::cycles::{
    prepare_router_cycles_device, LinkWitness, PortLinkRecords,
};
use binary_jolt_prover::state::{Host, PublishHosted, RestoreHosted, TakeHosted};
use binary_jolt_transcript::schedule::{
    extract, Channel, ClaimChannels, EndState, Failure, Op, Schedule, ValueRange, Values,
};
use binary_jolt_verifier::bitz::bridge::bigint::BigintCycleValues;
use binary_jolt_verifier::bitz::bridge::gather::CYCLE_DEGREE;
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::grinding::VectorProver;
use binary_jolt_verifier::ids::Router;
use binary_jolt_verifier::proof::{RouterCycleValues, RouterFoldValues};
use binary_jolt_verifier::public::routes::{
    variant_count_weights, RouteTensors, ROUTERS, SHORT_VARIABLES,
};
use binary_jolt_verifier::stages::router::{
    cycles::{ports::PortLinks, verify, Output, RouterCyclesBatchSumchecks},
    slots::Output as Slots,
};
use binary_jolt_verifier::stages::spartan::lane::Output as Outer;
use binary_jolt_verifier::statement::{CheckedInputs, FamilyDescriptor};
use binary_jolt_verifier::transcript::PreparedTranscript;
use jolt_field::{One, Zero, F128};
use jolt_sumcheck::GroupMemberInput;

use super::schedule::{error, hosted_schedule, HostedWindow};
use super::{device, finish_and_replay, prover, seed, shape_error, values, FieldSource, CYCLES};
use crate::device::schedule::{
    router_cycles::{
        bridge::{BridgeError, ProjectedCycleWeights},
        hosted::{HostedCycles, HostedCyclesCapacity, HostedCyclesLayout, HostedCyclesProgram},
        CycleAttachmentProducer, HostedCycleMember, ResidentProgram, RouterCyclesImage,
        RouterCyclesInputs, RouterCyclesLayout, RouterCyclesOpening, RouterCyclesResident, DEGREE,
        ROUTER_CYCLES,
    },
    router_slots::TraceOrigin,
    ProducerStep, ScheduleError, TailMode,
};
use crate::device::DeviceTable;
use crate::{CudaSession, Shape};

use terminals::NativeTerminals;

const BATCH: &str = "router.cycles";

/// Resident descriptor identity matched against a staged `router.cycles` producer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResidentCycleKind {
    BigintCycle {
        log_t: usize,
        ported_classes: usize,
        sends_scalar_cells: bool,
    },
    PortLink {
        family_id: usize,
        rounds: usize,
        output_slots: usize,
    },
}

/// Device-resident producer for a `ResidentBigintCycle` or `ResidentPortLink`
/// hosted member in `router.cycles`.
pub trait ResidentCycleProducer: Send + Sync {
    fn wire_fields(&self) -> usize;

    fn bind_coefficient_draw(&self, _draw_slot: usize) -> Result<(), Failure> {
        Ok(())
    }

    fn check_fault(&self) -> Result<(), ScheduleError> {
        Ok(())
    }

    fn collect_inputs<'a>(&'a self, inputs: &mut Vec<&'a DeviceTable<F128>>);

    fn enqueue_round(
        &self,
        step: &ProducerStep<'_>,
        resident: RouterCyclesResident,
        round: usize,
        first_round_draw: usize,
        coefficient_draw: usize,
        degree: u8,
    ) -> Result<c_int, Failure>;

    fn enqueue_terminal(
        &self,
        step: &ProducerStep<'_>,
        resident: RouterCyclesResident,
        first_round_draw: usize,
        first: usize,
        len: usize,
        offset: usize,
    ) -> Result<c_int, Failure>;

    fn terminal(
        &self,
        coefficient: F128,
        wire: &[F128],
        native_wire: Option<&RouterCycleValues>,
    ) -> Result<DeviceMemberTerminal, ScheduleError>;
}

/// One staged resident producer bound to its validated descriptor kind.
pub struct ResidentCycleAttachment {
    pub kind: ResidentCycleKind,
    pub producer: Arc<dyn ResidentCycleProducer>,
}

impl Debug for ResidentCycleAttachment {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("ResidentCycleAttachment")
            .field("kind", &self.kind)
            .field("wire_fields", &self.producer.wire_fields())
            .finish()
    }
}

enum CycleProducer {
    Hosted(Box<HostedCycles>),
    Resident(Arc<dyn ResidentCycleProducer>),
    Joined {
        hosted: Box<HostedCycles>,
        producer: Arc<dyn ResidentCycleProducer>,
        hosted_before: usize,
    },
}

impl CycleProducer {
    fn wire_fields(&self) -> usize {
        match self {
            Self::Hosted(hosted) => hosted.wire_fields(),
            Self::Resident(resident) => resident.wire_fields(),
            Self::Joined {
                hosted, producer, ..
            } => hosted.wire_fields() + producer.wire_fields(),
        }
    }

    fn is_straddle_load(&self) -> bool {
        match self {
            Self::Hosted(hosted) | Self::Joined { hosted, .. } => hosted.is_straddle_load(),
            Self::Resident(_) => false,
        }
    }

    fn bind_coefficient_draw(&self, draw_slot: usize) -> Result<(), Failure> {
        match self {
            Self::Hosted(_) => Ok(()),
            Self::Resident(resident)
            | Self::Joined {
                producer: resident, ..
            } => resident.bind_coefficient_draw(draw_slot),
        }
    }

    fn check_fault(&self) -> Result<(), ScheduleError> {
        match self {
            Self::Hosted(_) => Ok(()),
            Self::Resident(resident)
            | Self::Joined {
                producer: resident, ..
            } => resident.check_fault(),
        }
    }

    fn terminal(
        &self,
        coefficient: F128,
        wire: &[F128],
        native_wire: Option<&RouterCycleValues>,
    ) -> Result<DeviceMemberTerminal, ScheduleError> {
        match self {
            Self::Hosted(hosted) => hosted.terminal(coefficient, wire),
            Self::Resident(resident) => resident.terminal(coefficient, wire, native_wire),
            Self::Joined {
                hosted,
                producer,
                hosted_before,
            } => {
                let res_len = producer.wire_fields();
                let (before, rest) = wire
                    .split_at_checked(*hosted_before)
                    .ok_or_else(shape_error)?;
                let (mid, after) = rest.split_at_checked(res_len).ok_or_else(shape_error)?;
                let mut combined = if after.is_empty() {
                    hosted.terminal(coefficient, before)?
                } else if before.is_empty() {
                    hosted.terminal(coefficient, after)?
                } else {
                    let mut hosted_wire = Vec::with_capacity(before.len() + after.len());
                    hosted_wire.extend_from_slice(before);
                    hosted_wire.extend_from_slice(after);
                    hosted.terminal(coefficient, &hosted_wire)?
                };
                let mid_terminal = producer.terminal(coefficient, mid, native_wire)?;
                combined.final_claim += mid_terminal.final_claim;
                if combined.output_claims.len() != before.len() + after.len() {
                    return Err(shape_error());
                }
                let tail = combined.output_claims.split_off(*hosted_before);
                combined.output_claims.extend(mid_terminal.output_claims);
                combined.output_claims.extend(tail);
                Ok(combined)
            }
        }
    }
}

impl CycleAttachmentProducer for CycleProducer {
    fn collect_inputs<'a>(&'a self, inputs: &mut Vec<&'a DeviceTable<F128>>) {
        match self {
            Self::Hosted(hosted) => hosted.collect_inputs(inputs),
            Self::Resident(resident) => resident.collect_inputs(inputs),
            Self::Joined {
                hosted, producer, ..
            } => {
                hosted.collect_inputs(inputs);
                producer.collect_inputs(inputs);
            }
        }
    }

    fn enqueue_round(
        &self,
        step: &ProducerStep<'_>,
        resident: RouterCyclesResident,
        round: usize,
        first_round_draw: usize,
        coefficient_draw: usize,
        degree: u8,
    ) -> Result<c_int, Failure> {
        match self {
            Self::Hosted(hosted) => hosted.enqueue_round(
                step,
                resident,
                round,
                first_round_draw,
                coefficient_draw,
                degree,
            ),
            Self::Resident(producer) => producer.enqueue_round(
                step,
                resident,
                round,
                first_round_draw,
                coefficient_draw,
                degree,
            ),
            Self::Joined {
                hosted, producer, ..
            } => {
                let status = hosted.enqueue_round(
                    step,
                    resident,
                    round,
                    first_round_draw,
                    coefficient_draw,
                    degree,
                )?;
                if status != 0 {
                    return Ok(status);
                }
                producer.enqueue_round(
                    step,
                    resident,
                    round,
                    first_round_draw,
                    coefficient_draw,
                    degree,
                )
            }
        }
    }

    fn enqueue_terminal(
        &self,
        step: &ProducerStep<'_>,
        resident: RouterCyclesResident,
        first_round_draw: usize,
        first: usize,
        len: usize,
        offset: usize,
    ) -> Result<c_int, Failure> {
        match self {
            Self::Hosted(hosted) => {
                hosted.enqueue_terminal(step, resident, first_round_draw, first, len, offset)
            }
            Self::Resident(producer) => {
                producer.enqueue_terminal(step, resident, first_round_draw, first, len, offset)
            }
            Self::Joined {
                hosted,
                producer,
                hosted_before,
            } => {
                let before_end = *hosted_before;
                let mid_end = before_end
                    .checked_add(producer.wire_fields())
                    .ok_or(Failure::TableShape)?;
                let end = first.checked_add(len).ok_or(Failure::TableShape)?;
                if first < before_end {
                    let before_len = end.min(before_end) - first;
                    let status = hosted.enqueue_terminal(
                        step,
                        resident,
                        first_round_draw,
                        first,
                        before_len,
                        offset,
                    )?;
                    if status != 0 {
                        return Ok(status);
                    }
                }
                if first < mid_end && end > before_end {
                    let mid_start = first.max(before_end);
                    let mid_first = mid_start - before_end;
                    let mid_offset = offset + (mid_start - first);
                    let mid_len = end.min(mid_end) - mid_start;
                    let status = producer.enqueue_terminal(
                        step,
                        resident,
                        first_round_draw,
                        mid_first,
                        mid_len,
                        mid_offset,
                    )?;
                    if status != 0 {
                        return Ok(status);
                    }
                }
                if end > mid_end {
                    let after_start = first.max(mid_end);
                    let after_first = before_end + (after_start - mid_end);
                    let after_offset = offset + (after_start - first);
                    let after_len = end - after_start;
                    return hosted.enqueue_terminal(
                        step,
                        resident,
                        first_round_draw,
                        after_first,
                        after_len,
                        after_offset,
                    );
                }
                Ok(0)
            }
        }
    }
}

enum AdmittedCycleMember<'a> {
    Native(HostedCyclesProgram<'a>, &'a HostedCyclesLayout),
    Resident(ResidentCycleKind, usize),
    Joined(
        HostedCyclesProgram<'a>,
        &'a HostedCyclesLayout,
        ResidentCycleKind,
        usize,
        usize,
    ),
}

fn has_resident_cycle(members: &[Box<dyn HostedProver>]) -> bool {
    members.iter().any(|member| {
        matches!(
            member.device_spec(),
            Some(
                HostedDeviceSpec::ResidentBigintCycle(_)
                    | HostedDeviceSpec::JoinedResidentBigintCycle(..)
                    | HostedDeviceSpec::ResidentPortLink(_)
            )
        )
    })
}

fn has_resident_port_links(records: &[PortLinkRecords]) -> bool {
    records
        .iter()
        .any(|record| matches!(record, PortLinkRecords::Resident { .. }))
}

fn all_port_links_resident(port_links: &PortLinks, records: &[PortLinkRecords]) -> bool {
    let flags = port_links.flags.len();
    !port_links.is_empty()
        && records.len() == flags + port_links.classes.len()
        && records[..flags]
            .iter()
            .all(|record| matches!(record, PortLinkRecords::Host(_)))
        && port_links
            .classes
            .iter()
            .zip(&records[flags..])
            .all(|(link, record)| {
                matches!(
                    record,
                    PortLinkRecords::Resident { family_id, .. } if *family_id == link.family
                )
            })
}

macro_rules! router_member_order {
    (@router variant, required) => { Some(Router::Variant) };
    (@router shift, required) => { Some(Router::Shift) };
    (@router memory, required) => { Some(Router::Memory) };
    (@router compare, required) => { Some(Router::Compare) };
    (@router branch, required) => { Some(Router::Branch) };
    (@router $member:ident, optional) => { None };
    (batch = $batch:ident, label = $label:literal, aggregates = { $($aggregates:tt)* },
     shape = $shape:ident,
     members = [ $({name: $member:ident, relation: $relation:ident, presence: $presence:ident},)+ ]) => {
        fn router_member_order() -> impl Iterator<Item = Router> {
            [$(router_member_order!(@router $member, $presence)),+].into_iter().flatten()
        }
    };
}
binary_jolt_verifier::router_cycles_batch_sumchecks_members!(router_member_order);

#[derive(Debug)]
pub(crate) struct CyclesLayout {
    pub(super) origin: TraceOrigin,
    columns: Arc<TraceLayout>,
    shapes: Vec<RouterShape>,
    terminals: NativeTerminals,
    native_members: [usize; ROUTERS.len()],
    job: RouterCyclesLayout,
    pub(crate) program: Arc<ResidentProgram>,
    straddle_codes: OnceLock<Vec<F128>>,
    pub(super) binary: bool,
    hosted: Vec<(HostedCyclesCapacity, Option<HostedCyclesLayout>)>,
}

impl CyclesLayout {
    pub(super) fn prepare_codes(&self) {
        if self.terminals.has_straddle() {
            let _ = self.straddle_codes.get_or_init(|| {
                let _span = tracing::info_span!("cuda.router_cycles.straddle_codes").entered();
                HostedCyclesProgram::straddle_codes(
                    self.origin.layout.configuration(),
                    self.program.rows(),
                )
            });
        }
    }

    pub(crate) fn declare(
        shape: &mut Shape,
        layout: &Layout,
        bytecode: &Bytecode,
        families: &FamilyDescriptor,
        hosted_capacity: &[HostedCyclesCapacity],
    ) -> Result<Self, ScheduleError> {
        let log_t = shape.log_t() as usize;
        let cycles = 1usize.checked_shl(shape.log_t()).ok_or_else(shape_error)?;
        let columns = Arc::new(TraceLayout::new(layout));
        let routes =
            RouteTensors::lane(layout, families.has_straddle_load()).map_err(|_| shape_error())?;
        let shapes = router_shapes(&columns, layout, &routes).map_err(|_| shape_error())?;
        let x = vec![F128::zero(); SHORT_VARIABLES];
        let batch = RouterCyclesBatchSumchecks::with_families(
            layout,
            vec![F128::zero(); log_t],
            x.clone(),
            families,
        )
        .map_err(|_| shape_error())?;
        let terminals = NativeTerminals::new(
            layout,
            batch.variant.sends_advice(),
            batch.memory.sends_inc(),
            families.straddle_records().map(|record| record.is_some()),
        );
        let (lift, round) = plans(&shapes, &columns, cycles, bytecode.rows().len(), &x)?;
        let program = ResidentProgram::declare(shape, &lift, &round, &columns, bytecode.rows())?;
        let count_weights = terminals
            .has_straddle()
            .then(|| variant_count_weights(&x))
            .transpose()
            .map_err(|_| shape_error())?;
        let image = RouterCyclesImage::compile_resident_with_counts(
            &lift,
            &round,
            terminals.additive(),
            &columns,
            &program,
            count_weights,
        )
        .map_err(|_| shape_error())?;
        let mut openings = terminals.openings();
        let live = ROUTER_CYCLES..=ROUTER_CYCLES;
        let mut schedule = schedule(&batch, terminals, openings.len())?;
        let order = router_member_order().collect::<Vec<_>>();
        if schedule
            .batch_claim()
            .map(|claim| claim.inputs.len as usize)
            != Some(order.len())
        {
            return Err(shape_error());
        }
        let native_members = ROUTERS
            .iter()
            .map(|router| order.iter().position(|member| member == router))
            .collect::<Option<Vec<_>>>()
            .and_then(|indices| indices.try_into().ok())
            .ok_or_else(shape_error)?;
        let mut hosted = Vec::new();
        let count = hosted_capacity.len();
        if count != 0 {
            let fields = hosted_capacity
                .iter()
                .try_fold(0u32, |fields, capacity| {
                    fields.checked_add(u32::try_from(capacity.total_wire_fields()).ok()?)
                })
                .ok_or_else(shape_error)?;
            let members = u32::try_from(count).map_err(|_| shape_error())?;
            schedule = hosted_schedule(&schedule, HostedWindow::Full { members, fields })?;
            openings.resize(
                openings.len() + fields as usize,
                RouterCyclesOpening::Hosted,
            );
            for &capacity in hosted_capacity {
                let layout = (!capacity.is_resident_only())
                    .then(|| {
                        HostedCyclesLayout::declare(
                            shape,
                            log_t,
                            live.clone(),
                            capacity,
                            program.rows().len(),
                        )
                    })
                    .transpose()?;
                hosted.push((capacity, layout));
            }
        }
        let job = RouterCyclesLayout::declare(
            shape,
            schedule,
            &openings,
            image.device_fields(),
            native_members,
            terminals.additive(),
            live,
        )?;
        Ok(Self {
            origin: program.origin().clone(),
            columns,
            shapes,
            terminals,
            native_members,
            job,
            program,
            straddle_codes: OnceLock::new(),
            binary: !families.binary().is_empty(),
            hosted,
        })
    }
}

/// The bit lift and the unit-coefficient round plan at `x`.
fn plans(
    shapes: &[RouterShape],
    columns: &Arc<TraceLayout>,
    cycles: usize,
    rows: usize,
    x: &[F128],
) -> Result<(LiftPlan, RouterRoundPlan), ScheduleError> {
    let trace =
        TraceShape::<u64>::new(Arc::clone(columns), cycles, rows).map_err(|_| shape_error())?;
    let dims = SourceDimensions::from_geometry(&trace);
    let lift = lift_plan_dimensions(&dims, shapes, x).map_err(|_| shape_error())?;
    let members = (0..shapes.len())
        .map(|slot| GroupMemberInput {
            slot,
            coefficient: F128::one(),
            input_claim: F128::zero(),
        })
        .collect::<Vec<_>>();
    let round = RouterRoundPlan::new(shapes, x, &members).map_err(|_| shape_error())?;
    Ok((lift, round))
}

// Hosted schedules relocate inputs after the native terminals. Resolve claims
// in transcript order, then coalesce omissions in physical slot order.
fn cycle_slots(
    schedule: &Schedule,
    layout: &ClaimLayout,
    values: &mut Values,
) -> Result<Vec<ClaimBinding>, ScheduleError> {
    let mut slots = vec![ClaimBinding::Absorb; schedule.slot_counts().0 as usize];
    let inputs = schedule.batch_claim().ok_or_else(shape_error)?.inputs;
    for i in 0..inputs.len {
        slots[(inputs.start + i) as usize] = layout.input(i as usize);
    }
    let mut terminal = 0;
    for op in schedule.ops() {
        if let Op::Absorb {
            source: FieldSource::Computed,
            values: range,
            ..
        } = op
        {
            for slot in range.start..range.start + range.len {
                slots[slot as usize] = layout.output(terminal);
                terminal += 1;
            }
        }
    }
    let mut start = 0;
    for group in slots.chunk_by(|a, b| a == b) {
        let len = group.len() as u32;
        if group.first() == Some(&ClaimBinding::Skip) {
            values
                .mark_derived(ValueRange { start, len })
                .map_err(|_| shape_error())?;
        }
        start += len;
    }
    Ok(slots)
}

fn schedule(
    batch: &RouterCyclesBatchSumchecks<F128>,
    terminals: NativeTerminals,
    device_openings: usize,
) -> Result<Schedule, ScheduleError> {
    let wire = terminals.zero_wire()?;
    let claims = verify::input_values(&RouterFoldValues {
        variant: F128::zero(),
        shift: F128::zero(),
        memory: F128::zero(),
        compare: F128::zero(),
        branch: F128::zero(),
    });
    let challenges = batch
        .draw_challenges(&mut seed())
        .map_err(|_| shape_error())?;
    let degrees = batch.degree_schedule().map_err(|_| shape_error())?;
    let outputs = batch.opening_values(&verify::expand(&wire));
    if outputs.len() != batch.output_claim_count() || outputs.len() != device_openings {
        return Err(shape_error());
    }
    extract(
        ClaimRecorder::default(),
        ClaimChannels {
            inputs: Channel::Private,
            outputs: Channel::Public,
        },
        &degrees,
        &outputs,
        |recorder, tape| {
            batch
                .begin_batch(&claims, &challenges, recorder, tape)
                .map(|(prelude, _)| prelude)
        },
    )
    .map_err(error)
}

fn admit_hosted_program<'a>(
    spec: NativeCyclesSpec<'a>,
    terms: Option<CycleTermsSpec<'a>>,
    log_t: usize,
    rows: &'a [BytecodeRow],
    target: Option<&(HostedCyclesCapacity, Option<HostedCyclesLayout>)>,
    projected: Option<&ProjectedCycleWeights>,
) -> Result<Option<HostedCyclesProgram<'a>>, ScheduleError> {
    let terms = terms.ok_or_else(shape_error)?;
    let program =
        match HostedCyclesProgram::compile_with_projected(spec, terms, log_t, rows, projected) {
            Ok(program) => program,
            Err(ScheduleError::Unsupported { .. }) => return Ok(None),
            Err(error) => return Err(error),
        };
    Ok(target
        .is_some_and(|(capacity, arena)| {
            capacity.resident_wire_fields == 0
                && arena.as_ref().is_some_and(|a| a.accepts(&program))
                && program.wire_fields() == capacity.wire_fields
        })
        .then_some(program))
}

fn admit_attached_link<'a>(
    spec: AttachedLinkSpec,
    links: Option<&'a CycleLinkSpec<'a>>,
    log_t: usize,
    layout: &Layout,
    rows: &'a [BytecodeRow],
    target: Option<&(HostedCyclesCapacity, Option<HostedCyclesLayout>)>,
    codes: Option<&'a [F128]>,
) -> Result<Option<HostedCyclesProgram<'a>>, ScheduleError> {
    let links = links.ok_or_else(shape_error)?;
    let (_, group) = links
        .groups()
        .find(|&(key, _)| key == spec.group_key)
        .ok_or_else(shape_error)?;
    let program =
        HostedCyclesProgram::from_link_group(log_t, (layout, rows), links.r_bit(), group, codes)?;
    Ok(target
        .is_some_and(|(capacity, arena)| {
            capacity.resident_wire_fields == 0
                && arena.as_ref().is_some_and(|a| a.accepts(&program))
                && program.wire_fields() == capacity.wire_fields
        })
        .then_some(program))
}

impl CyclesLayout {
    fn image(&self, x: &[F128]) -> Result<RouterCyclesImage, ScheduleError> {
        let rows = self.program.rows().len();
        let cycles = 1 << self.job.plan().log_t();
        let (lift, round) = plans(&self.shapes, &self.columns, cycles, rows, x)?;
        let additive = self.terminals.additive();
        let count_weights = self
            .terminals
            .has_straddle()
            .then(|| variant_count_weights(x))
            .transpose()
            .map_err(|_| shape_error())?;
        RouterCyclesImage::compile_resident_with_counts(
            &lift,
            &round,
            additive,
            &self.columns,
            &self.program,
            count_weights,
        )
        .map_err(|_| shape_error())
    }

    fn prepare_hosted(
        session: &CudaSession<'_>,
        programs: &[AdmittedCycleMember<'_>],
        projected: Option<&ProjectedCycleWeights>,
        resident: Option<Vec<ResidentCycleAttachment>>,
    ) -> Result<Vec<CycleProducer>, ScheduleError> {
        let stream = session.stream.as_deref();
        let needs_resident = programs.iter().any(|member| {
            matches!(
                member,
                AdmittedCycleMember::Resident(..) | AdmittedCycleMember::Joined(..)
            )
        });
        let mut staged = if needs_resident {
            resident
                .ok_or(ScheduleError::Unsupported {
                    op_index: 0,
                    op: "resident router.cycles producers not staged",
                })?
                .into_iter()
        } else {
            Vec::new().into_iter()
        };
        let mut out = Vec::with_capacity(programs.len());
        for member in programs {
            match member {
                AdmittedCycleMember::Native(program, arena) => {
                    let hosted = arena.prepare_with_weights(
                        session.context(),
                        program,
                        stream,
                        projected,
                    )?;
                    out.push(CycleProducer::Hosted(Box::new(hosted)));
                }
                AdmittedCycleMember::Resident(expected_kind, expected_fields) => {
                    let attachment = staged.next().ok_or(ScheduleError::Unsupported {
                        op_index: 0,
                        op: "missing staged resident router.cycles producer",
                    })?;
                    if attachment.kind != *expected_kind
                        || attachment.producer.wire_fields() != *expected_fields
                    {
                        return Err(shape_error());
                    }
                    out.push(CycleProducer::Resident(attachment.producer));
                }
                AdmittedCycleMember::Joined(
                    program,
                    arena,
                    expected_kind,
                    expected_fields,
                    hosted_before,
                ) => {
                    let hosted = arena.prepare_with_weights(
                        session.context(),
                        program,
                        stream,
                        projected,
                    )?;
                    let attachment = staged.next().ok_or(ScheduleError::Unsupported {
                        op_index: 0,
                        op: "missing staged resident router.cycles producer",
                    })?;
                    if attachment.kind != *expected_kind
                        || attachment.producer.wire_fields() != *expected_fields
                    {
                        return Err(shape_error());
                    }
                    out.push(CycleProducer::Joined {
                        hosted: Box::new(hosted),
                        producer: attachment.producer,
                        hosted_before: *hosted_before,
                    });
                }
            }
        }
        if staged.next().is_some() {
            return Err(shape_error());
        }
        Ok(out)
    }

    /// The programs of the batch's hosted `members`, or `None` when one of
    /// them must run on the CPU. Resident bigint cycle and port-link
    /// descriptors never select CPU fallback.
    #[expect(
        clippy::too_many_arguments,
        reason = "validates hosted cycle specs against family descriptors, port links, and projected weights"
    )]
    fn hosted_programs<'a>(
        &'a self,
        members: &'a [Box<dyn HostedProver>],
        terms: Option<CycleTermsSpec<'a>>,
        links: Option<&'a CycleLinkSpec<'a>>,
        log_t: usize,
        projected: Option<&ProjectedCycleWeights>,
        families: &FamilyDescriptor,
        port_links: &PortLinks,
    ) -> Result<Option<Vec<AdmittedCycleMember<'a>>>, ScheduleError> {
        let has_resident = has_resident_cycle(members);
        if members.len() != self.hosted.len() {
            if has_resident {
                return Err(ScheduleError::Unsupported {
                    op_index: 0,
                    op: "resident router.cycles member count disagrees with declared layout",
                });
            }
            return Ok(None);
        }
        let mut admitted = Vec::with_capacity(members.len());
        for (index, member) in members.iter().enumerate() {
            let target = self.hosted.get(index);
            match (member.device_spec(), target) {
                (Some(HostedDeviceSpec::ResidentBigintCycle(spec)), Some((capacity, None))) => {
                    let placement = families.bigint_placement().ok_or_else(shape_error)?;
                    let expected_fields =
                        BigintCycleValues::field_count(families).map_err(|_| shape_error())?;
                    if member.exits()
                        || spec.log_t != log_t
                        || member.degrees().len() != log_t
                        || !member
                            .degrees()
                            .iter()
                            .all(|&degree| degree == CYCLE_DEGREE)
                        || spec.ported_classes != placement.ported().count()
                        || spec.sends_scalar_cells
                            != BigintCycleValues::sends_scalar_cells(families)
                        || !capacity.is_resident_only()
                        || capacity.resident_wire_fields != expected_fields
                    {
                        return Err(shape_error());
                    }
                    admitted.push(AdmittedCycleMember::Resident(
                        ResidentCycleKind::BigintCycle {
                            log_t: spec.log_t,
                            ported_classes: spec.ported_classes,
                            sends_scalar_cells: spec.sends_scalar_cells,
                        },
                        capacity.resident_wire_fields,
                    ));
                }
                (
                    Some(HostedDeviceSpec::JoinedResidentBigintCycle(native_spec, spec, position)),
                    Some((capacity, Some(arena))),
                ) => {
                    let placement = families.bigint_placement().ok_or_else(shape_error)?;
                    let resident_wire_fields =
                        BigintCycleValues::field_count(families).map_err(|_| shape_error())?;
                    if member.exits()
                        || spec.log_t != log_t
                        || member.degrees().len() != log_t
                        || !member
                            .degrees()
                            .iter()
                            .all(|&degree| degree == CYCLE_DEGREE)
                        || spec.ported_classes != placement.ported().count()
                        || spec.sends_scalar_cells
                            != BigintCycleValues::sends_scalar_cells(families)
                    {
                        return Err(shape_error());
                    }
                    let native_terms = terms.ok_or_else(shape_error)?;
                    let has_joined = !native_spec.joined.is_empty();
                    let program = HostedCyclesProgram::compile_with_projected(
                        native_spec,
                        native_terms,
                        log_t,
                        self.program.rows(),
                        projected,
                    )?;
                    let hosted_before = match position {
                        ResidentJoinPosition::BeforeResident => program.wire_fields(),
                        ResidentJoinPosition::AfterResident if !has_joined => 0,
                        ResidentJoinPosition::AroundResident
                            if has_joined
                                && program.before_last() > 0
                                && program.before_last() < program.wire_fields() =>
                        {
                            program.before_last()
                        }
                        _ => return Err(shape_error()),
                    };
                    if !arena.accepts(&program)
                        || program.wire_fields() != capacity.wire_fields
                        || resident_wire_fields != capacity.resident_wire_fields
                    {
                        return Err(shape_error());
                    }
                    admitted.push(AdmittedCycleMember::Joined(
                        program,
                        arena,
                        ResidentCycleKind::BigintCycle {
                            log_t: spec.log_t,
                            ported_classes: spec.ported_classes,
                            sends_scalar_cells: spec.sends_scalar_cells,
                        },
                        resident_wire_fields,
                        hosted_before,
                    ));
                }
                (Some(HostedDeviceSpec::ResidentPortLink(spec)), Some((capacity, None))) => {
                    let link = port_links
                        .classes
                        .iter()
                        .find(|link| link.family == spec.family_id)
                        .ok_or_else(shape_error)?;
                    if member.exits()
                        || spec.rounds != log_t
                        || member.degrees().len() != log_t
                        || !member
                            .degrees()
                            .iter()
                            .all(|&degree| degree == CYCLE_DEGREE)
                        || spec.output_slots == 0
                        || spec.output_slots != link.output_slots().len()
                        || spec.r_link.len() != link.record_bits
                        || spec.reg_alphas.len() != link.registers.len()
                        || !capacity.is_resident_only()
                        || capacity.resident_wire_fields != spec.output_slots
                    {
                        return Err(shape_error());
                    }
                    admitted.push(AdmittedCycleMember::Resident(
                        ResidentCycleKind::PortLink {
                            family_id: spec.family_id,
                            rounds: spec.rounds,
                            output_slots: spec.output_slots,
                        },
                        capacity.resident_wire_fields,
                    ));
                }
                (Some(HostedDeviceSpec::NativeCycles(spec)), Some((_, Some(arena))))
                    if !member.exits()
                        && member.degrees().len() == log_t
                        && member.degrees().iter().all(|degree| *degree <= DEGREE) =>
                {
                    match admit_hosted_program(
                        spec,
                        terms,
                        log_t,
                        self.program.rows(),
                        target,
                        projected,
                    )? {
                        Some(program) => admitted.push(AdmittedCycleMember::Native(program, arena)),
                        None if has_resident => {
                            return Err(ScheduleError::Unsupported {
                                op_index: 0,
                                op: "resident router.cycles batch contains unsupported native member",
                            });
                        }
                        None => return Ok(None),
                    }
                }
                (Some(HostedDeviceSpec::AttachedLink(spec)), Some((_, Some(arena))))
                    if !member.exits()
                        && member.degrees().len() == log_t
                        && member.degrees().iter().all(|degree| *degree <= DEGREE) =>
                {
                    match admit_attached_link(
                        spec,
                        links,
                        log_t,
                        &self.origin.layout,
                        self.program.rows(),
                        target,
                        self.straddle_codes.get().map(Vec::as_slice),
                    )? {
                        Some(program) => admitted.push(AdmittedCycleMember::Native(program, arena)),
                        None if has_resident => {
                            return Err(ScheduleError::Unsupported {
                                op_index: 0,
                                op: "resident router.cycles batch contains unsupported attached link",
                            });
                        }
                        None => return Ok(None),
                    }
                }
                (
                    Some(
                        HostedDeviceSpec::ResidentBigintCycle(_)
                        | HostedDeviceSpec::JoinedResidentBigintCycle(..)
                        | HostedDeviceSpec::ResidentPortLink(_),
                    ),
                    _,
                ) => return Err(shape_error()),
                _ => {
                    if has_resident {
                        return Err(ScheduleError::Unsupported {
                            op_index: 0,
                            op: "resident router.cycles batch contains unsupported member",
                        });
                    }
                    return Ok(None);
                }
            }
        }
        Ok(Some(admitted))
    }
}
