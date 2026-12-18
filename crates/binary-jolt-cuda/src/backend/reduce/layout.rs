use binary_jolt_arith::Layout;
use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_prover::recorder::ClaimRecorder;
use binary_jolt_prover::stages::hosted::device::{DeviceCompletion, DeviceMemberTerminal};
use binary_jolt_transcript::schedule::{
    extract, replay_stream, Channel, ClaimChannels, Failure, Output as WireOutput, Run, Schedule,
    Values,
};
use binary_jolt_transcript::LaneKeccak;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::proof::BitsColumns;
use binary_jolt_verifier::stages::hosted::{boolean_rounds, HostSchedule};
use binary_jolt_verifier::stages::reduce::cycles::family::FamilyMember;
use binary_jolt_verifier::stages::reduce::cycles::verify::{Inputs, Output};
use binary_jolt_verifier::stages::reduce::cycles::{
    BytecodeReadCycleInputClaims, RamRaProductInputClaims, ReduceCyclesBatchBatchingCoefficients,
    ReduceCyclesBatchChallenges, ReduceCyclesBatchInputClaims, ReduceCyclesBatchSumchecks,
};
use binary_jolt_verifier::transcript::BinaryJoltTranscript;
use jolt_field::{Field, Zero, F128};
use jolt_sumcheck::{BatchMember, BatchPrelude, SumcheckRecorder};
use jolt_transcript::{protocol_tag, ProverState};

use super::{device_error, relation_error, Proved};
use crate::device::schedule::reduce_family::{
    FamilyCapacity, FamilyDeclaration, DEGREE as FAMILY_DEGREE,
};
use crate::device::schedule::reduce_natives::{
    CompositeDeclaration, CompositeFamily, CompositeMembers, NativesInputs, MEMBERS,
};
use crate::device::schedule::ScheduleError;
use crate::device::Shape;

#[derive(Debug, Default)]
pub(crate) struct ReduceLayouts {
    pub(crate) cycles: Option<CyclesLayout>,
}

#[derive(Debug)]
pub(crate) struct CyclesLayout {
    log_t: usize,
    layout: Layout,
    pub(super) native: CyclesSchedule,
    pub(super) family: Option<CyclesFamily>,
}

#[derive(Debug)]
pub(super) struct CyclesFamily {
    pub(super) schedule: CyclesSchedule,
    pub(super) tables: FamilyDeclaration,
}

#[derive(Debug)]
pub(super) struct CyclesSchedule {
    columns: usize,
    members: CompositeMembers,
    pub(super) composite: CompositeDeclaration,
}

macro_rules! registered_member_names {
    (
        batch = $batch:ident,
        label = $label:literal,
        aggregates = $aggregates:tt,
        shape = $shape:ident,
        members = [ $( { name: $name:ident, relation: $relation:path, presence: required }, )* ]
    ) => {
        const REGISTERED_NATIVES: &[&str] = &[$(stringify!($name)),*];
    };
}

binary_jolt_verifier::reduce_cycles_batch_sumchecks_members!(registered_member_names);

fn shape_error() -> ScheduleError {
    ScheduleError::Op {
        op_index: 0,
        kind: Failure::ClaimShape,
    }
}

impl ReduceLayouts {
    pub(crate) fn declare_cycles(
        shape: &mut Shape,
        layout: &Layout,
        family: Option<FamilyCapacity>,
        stage: u32,
    ) -> Result<CyclesLayout, ScheduleError> {
        let log_t = shape.log_t() as usize;
        let batch =
            ReduceCyclesBatchSumchecks::for_geometry(log_t, layout).map_err(|_| shape_error())?;
        let claims = ReduceCyclesBatchInputClaims {
            bytecode_read_cycle: BytecodeReadCycleInputClaims {
                address_claim: F128::zero(),
            },
            ram_ra_product: RamRaProductInputClaims {
                ram_ra_read: F128::zero(),
                ram_ra_val: F128::zero(),
            },
            bits_reduction: Default::default(),
            chunk_mirror: Default::default(),
        };
        let (head, _) = batch
            .begin_batch(
                &claims,
                &batch
                    .draw_challenges(&mut scratch_transcript(None))
                    .map_err(|_| shape_error())?,
                &mut ClaimRecorder::default(),
                &mut scratch_transcript(None),
            )
            .map_err(|_| shape_error())?;
        let columns = layout.columns();
        let members = native_members(&head)?;
        let schedule = extract_schedule(&head, columns, &members)?;
        let live = stage..=stage;
        let composite = CompositeDeclaration::new(
            shape,
            schedule,
            layout,
            members.clone(),
            Vec::new(),
            live.clone(),
        )?;
        let family = family
            .map(|capacity| {
                let mut members = members.clone();
                members.family = Some(CompositeFamily {
                    claim: head.members.len(),
                    rounds: head.max_num_vars,
                });
                let schedule = extract_schedule(&head, columns, &members)?;
                let composite = composite.with_family_schedule(shape, schedule, members.clone())?;
                let tables = FamilyDeclaration::new(shape, capacity, live)?;
                Ok::<_, ScheduleError>(CyclesFamily {
                    schedule: CyclesSchedule {
                        columns,
                        members,
                        composite,
                    },
                    tables,
                })
            })
            .transpose()?;
        Ok(CyclesLayout {
            log_t,
            layout: layout.clone(),
            native: CyclesSchedule {
                columns,
                members,
                composite,
            },
            family,
        })
    }
}

fn native_members(head: &BatchPrelude<F128>) -> Result<CompositeMembers, ScheduleError> {
    if head.members.len() != MEMBERS || REGISTERED_NATIVES.len() != head.members.len() {
        return Err(shape_error());
    }
    // The kernel interface names its relations in this order. Their claim and
    // draw indices come from the verifier's registered batch order.
    let index = |name| {
        REGISTERED_NATIVES
            .iter()
            .position(|&registered| registered == name)
            .ok_or_else(shape_error)
    };
    Ok(CompositeMembers {
        natives: [
            index("bytecode_read_cycle")?,
            index("ram_ra_product")?,
            index("bits_reduction")?,
            index("chunk_mirror")?,
        ],
        family: None,
        hosted: Vec::new(),
    })
}

fn extract_schedule(
    head: &BatchPrelude<F128>,
    columns: usize,
    members: &CompositeMembers,
) -> Result<Schedule, ScheduleError> {
    let degrees = match members.family {
        Some(family) => HostSchedule::new(
            &boolean_rounds(head.degree_schedule()),
            &[&vec![FAMILY_DEGREE; family.rounds]],
        )
        .map_err(|_| shape_error())?
        .into_schedule(),
        None => head.degree_schedule().clone(),
    };
    extract(
        ClaimRecorder::default(),
        ClaimChannels {
            inputs: Channel::Private,
            outputs: Channel::Public,
        },
        &degrees,
        &vec![F128::zero(); columns],
        |recorder, transcript| {
            let mut batch = head.members.clone();
            if let Some(family) = members.family {
                batch.push(BatchMember {
                    input_claim: F128::zero(),
                    coefficient: F128::zero(),
                    windows: vec![(0, family.rounds)],
                });
            }
            let inputs = batch
                .iter()
                .map(|member| member.input_claim)
                .collect::<Vec<_>>();
            recorder.absorb_input_claims(&inputs, transcript);
            for member in &mut batch {
                member.coefficient = recorder.draw_batching_coefficient(transcript)?;
            }
            BatchPrelude::try_new_scheduled(batch, degrees.clone())
        },
    )
    .map_err(|error| ScheduleError::Op {
        op_index: error.op_index,
        kind: error.kind,
    })
}

pub(super) fn scratch_transcript(source: Option<&BinaryJoltTranscript>) -> BinaryJoltTranscript {
    let tag = protocol_tag(b"reduce.cycles geometry");
    let mut transcript = ProverState::<LaneKeccak>::new_with_seed(&tag.into(), &0_u64, [0; 32]);
    if let Some(source) = source {
        transcript.duplex_sponge_state = source.duplex_sponge_state.clone();
    }
    transcript
}

impl CyclesLayout {
    pub(in crate::backend) fn admits(
        &self,
        layout: &Layout,
        log_t: usize,
        has_live_records: bool,
    ) -> bool {
        self.log_t == log_t
            && &self.layout == layout
            && (!has_live_records || self.family.is_some())
    }

    pub(super) fn admit_inputs<'a>(
        &self,
        inputs: &'a Inputs,
        challenges: &'a ReduceCyclesBatchChallenges<F128>,
    ) -> Option<NativesInputs<'a>> {
        let native = NativesInputs {
            bytecode: &inputs.batch.bytecode_read_cycle,
            ram: &inputs.batch.ram_ra_product,
            ram_challenges: &challenges.ram_ra_product,
            bits: &inputs.batch.bits_reduction,
            bits_claims: &inputs.claims.bits_reduction,
            bits_challenges: &challenges.bits_reduction,
            mirror: &inputs.batch.chunk_mirror,
            mirror_challenges: &challenges.chunk_mirror,
        };
        self.native
            .composite
            .admits_inputs(&native)
            .then_some(native)
    }

    pub(super) fn head(
        inputs: &Inputs,
        challenges: &ReduceCyclesBatchChallenges<F128>,
    ) -> Result<BatchPrelude<F128>, BinaryJoltProverError> {
        let (head, _) = inputs
            .batch
            .begin_batch(
                &inputs.claims,
                challenges,
                &mut ClaimRecorder::default(),
                &mut scratch_transcript(None),
            )
            .map_err(BinaryJoltVerifierError::from)?;
        Ok(head)
    }
}

impl CyclesSchedule {
    pub(super) fn values(
        &self,
        head: &BatchPrelude<F128>,
        family_claim: Option<F128>,
    ) -> Result<Values, BinaryJoltProverError> {
        let schedule = self.composite.lowered();
        let batch = schedule.batch_claim().ok_or_else(relation_error)?;
        let mut fields = vec![None; schedule.slot_counts().0 as usize];
        let start = batch.inputs.start as usize;
        let claims = fields
            .get_mut(start..start + batch.inputs.len as usize)
            .ok_or_else(relation_error)?;
        if self.members.family.is_some() != family_claim.is_some()
            || claims.len() != head.members.len() + usize::from(family_claim.is_some())
        {
            return Err(relation_error());
        }
        for (slot, member) in claims.iter_mut().zip(&head.members) {
            *slot = Some(member.input_claim);
        }
        if let Some((family, claim)) = self.members.family.zip(family_claim) {
            *claims.get_mut(family.claim).ok_or_else(relation_error)? = Some(claim);
        }
        let mut values = Values::new(fields, Vec::new());
        values
            .mark_derived(batch.inputs)
            .map_err(|_| relation_error())?;
        Ok(values)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the replay checks the native and hosted outputs against their upstream batch"
    )]
    pub(super) fn finish(
        &self,
        run: Run,
        inputs: &Inputs,
        challenges: &ReduceCyclesBatchChallenges<F128>,
        head: &BatchPrelude<F128>,
        family: Option<&FamilyMember>,
        mut values: Values,
        transcript: &mut BinaryJoltTranscript,
        out: &mut WireOutput,
    ) -> Result<(Proved, Option<DeviceMemberTerminal>), BinaryJoltProverError> {
        let _span = tracing::info_span!("cuda.reduce_cycles.replay").entered();
        let schedule = self.composite.lowered();
        let claim = schedule.batch_claim().ok_or_else(relation_error)?;
        let columns = &run.records.computed;
        if columns.len() != self.columns {
            return Err(relation_error());
        }
        let mut outputs = columns.iter().copied();
        let wire = run
            .records
            .rounds
            .iter()
            .flat_map(|round| round.compressed.iter().copied())
            .collect::<Vec<_>>();
        let reduced = replay_stream(
            schedule,
            transcript,
            &mut values,
            &run,
            &wire,
            |_, _| outputs.next().ok_or(Failure::UnsetValue),
            out,
        )
        .map_err(|error| {
            device_error(ScheduleError::Op {
                op_index: error.0.op_index,
                kind: error.0.kind,
            })
        })?
        .ok_or_else(relation_error)?;
        let coefficient = |index| {
            values
                .read_field(claim.coefficients.start + index as u32)
                .map_err(|kind| device_error(ScheduleError::Op { op_index: 0, kind }))
        };
        let [bytecode, ram, bits, mirror] = self.members.natives;
        let coefficients = ReduceCyclesBatchBatchingCoefficients {
            bytecode_read_cycle: coefficient(bytecode)?,
            ram_ra_product: coefficient(ram)?,
            bits_reduction: coefficient(bits)?,
            chunk_mirror: coefficient(mirror)?,
        };
        let point = reduced.point;
        let points = inputs
            .batch
            .derive_opening_points(&point, &inputs.points)
            .map_err(BinaryJoltVerifierError::from)?;
        let output_claims = inputs
            .batch
            .expand(columns)
            .map_err(BinaryJoltVerifierError::from)?;
        let native = inputs
            .batch
            .expected_final_claim(
                head,
                &point,
                &coefficients,
                &inputs.points,
                &output_claims,
                &points,
                challenges,
            )
            .map_err(BinaryJoltVerifierError::from)?;
        let residual = reduced.value + native;
        let terminal = match (self.members.family, family) {
            (Some(family), Some(member)) => {
                let coefficient = coefficient(family.claim)?;
                let value = if member.defers_columns() {
                    match coefficient.inverse() {
                        Some(inverse) => residual * inverse,
                        None if residual.is_zero() => F128::zero(),
                        None => return Err(relation_error()),
                    }
                } else {
                    let value = member.trace_terminal(&point, columns)?;
                    if coefficient * value != residual {
                        return Err(relation_error());
                    }
                    value
                };
                Some(DeviceMemberTerminal {
                    coefficient,
                    final_claim: value,
                    output_claims: Vec::new(),
                    completion: DeviceCompletion::Wire,
                })
            }
            (None, None) if residual.is_zero() => None,
            _ => return Err(relation_error()),
        };
        let proof = BitsColumns(run.records.computed);
        Ok(((proof, Output { point }), terminal))
    }
}
