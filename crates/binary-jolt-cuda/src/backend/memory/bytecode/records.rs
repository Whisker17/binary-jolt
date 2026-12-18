use std::ops::Range;
#[cfg(any(feature = "cuda", feature = "test-utils"))]
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use binary_jolt_arith::integer::placement::RecordPlacement;
use binary_jolt_arith::{BitsRow, MemoryFamily, SHEET_COLUMNS};
use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_prover::prover::backend::MemoryBytecodeInputs;
use binary_jolt_prover::stages::hosted::device::{
    DeviceMemberTerminal, HostedDeviceSpec, RecordCheckSpec,
};
use binary_jolt_prover::stages::hosted::HostedProver;
use binary_jolt_prover::state::{PortReplayState, ProofScope};
use binary_jolt_transcript::schedule::EndState;
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::grinding::RoundBatch;
use binary_jolt_verifier::hosting::Hosting;
use binary_jolt_verifier::proof::BatchProof;
use binary_jolt_verifier::stages::hosted::HostedMember;
use binary_jolt_verifier::stages::memory::bytecode::verify::Inputs;
use binary_jolt_verifier::stages::memory::bytecode::MemoryBytecodeBatchChallenges;
use binary_jolt_verifier::stages::reduce::ports::PortFamilies;
use binary_jolt_verifier::stages::router::cycles::ports::PortLinks;
use binary_jolt_verifier::statement::{CheckedInputs, FamilyDescriptor};
use binary_jolt_verifier::transcript::BinaryJoltTranscript;
use jolt_field::F128;

use super::super::composite::{run_batch, shape_error};
use super::{device, replay_verifier, CudaSession, Folded, ReceiptError, WireOutput};
use crate::device::schedule::bigint::{BigintBytecodePlans, BigintRecordProjectionPlan};
use crate::device::schedule::bytecode::hosted::{RecordSchedule, Source};
use crate::device::schedule::bytecode::projection::{
    bind, CheckVisitor, Family, Group, ProjectionPlan, ResidentProjection, Sources,
};
use crate::device::schedule::bytecode::{receipt_values, BytecodeJob, BytecodeLayout};
use crate::device::schedule::hosted_records::ports::{
    interpolation_table, PortProjectionPlan, PortSourceBinding,
};
use crate::device::schedule::hosted_records::projection::HostedRecordProjectionPlan;
use crate::device::schedule::ram::batch::Batch;
use crate::device::schedule::record_check::{RecordLayout, RecordTables};
use crate::device::schedule::ScheduleError;
use crate::device::{DeviceTable, ExpandedTrace, Shape, TableId, MEMORY_BYTECODE};
use crate::CapabilityMiss;

mod peers;
#[cfg(any(feature = "cuda", feature = "test-utils"))]
use peers::K2PeerPlan;

#[derive(Debug)]
pub(in crate::backend::memory) struct RecordBytecodeLayout {
    batch: Batch,
    schedule: RecordSchedule,
    descriptor: Option<Box<FamilyDescriptor>>,
    groups: Vec<Planned>,
    scratch: Option<(TableId<F128>, usize)>,
    port_interpolation: Option<(TableId<F128>, Vec<F128>)>,
    port_fault: Option<TableId<u32>>,
    #[cfg(any(feature = "cuda", feature = "test-utils"))]
    k2: Option<K2PeerPlan>,
    #[cfg(any(feature = "cuda", feature = "test-utils"))]
    k2_generation: AtomicU64,
}

#[derive(Debug)]
struct Planned {
    group: Group,
    range: Range<usize>,
    producer: Producer,
}

#[derive(Debug)]
enum Producer {
    Integer(RecordLayout),
    Port(Arc<PortProjectionPlan>),
    Projection(Box<dyn ProjectionPlan>),
}

struct BoundPortSourcesGuard(Vec<Arc<PortProjectionPlan>>);

impl Drop for BoundPortSourcesGuard {
    fn drop(&mut self) {
        for plan in &self.0 {
            plan.clear_source();
        }
    }
}

enum Prepared<'a> {
    Integer(RecordTables<'a>, RecordCheckSpec<'a>),
    Projection(Box<dyn ResidentProjection + 'a>),
}

#[cfg(test)]
mod tests;

fn malformed() -> BinaryJoltProverError {
    device(ReceiptError::Shape)
}

impl RecordBytecodeLayout {
    // Placement-only callers have no statement until proving. Check the
    // resulting schedule against the checked hosting before any device work.
    pub(in crate::backend::memory) fn declare(
        shape: &mut Shape,
        placement: &RecordPlacement,
        log_k: usize,
    ) -> Result<Self, ScheduleError> {
        let record = RecordLayout::declare(shape, placement, MEMORY_BYTECODE..=MEMORY_BYTECODE)?;
        let degrees = vec![usize::from(record.degree()); record.rounds()];
        let hosting = Hosting::from_integer_schedule(&[(RoundBatch::Bytecode, &degrees)], &[]);
        let group = Group {
            family: Family::IntegerM,
            degrees: vec![degrees],
            sender: 0,
            fields: record.outputs(),
        };
        Self::build(
            shape,
            log_k,
            &hosting,
            None,
            vec![(group, Producer::Integer(record))],
            #[cfg(any(feature = "cuda", feature = "test-utils"))]
            None,
        )
    }

    fn build(
        shape: &mut Shape,
        log_k: usize,
        hosting: &Hosting,
        descriptor: Option<Box<FamilyDescriptor>>,
        plans: Vec<(Group, Producer)>,
        #[cfg(any(feature = "cuda", feature = "test-utils"))] k2: Option<K2PeerPlan>,
    ) -> Result<Self, ScheduleError> {
        let mut widths = Vec::new();
        let mut scratch = 0;
        let mut groups = Vec::new();
        for (group, producer) in plans {
            let first = widths.len();
            widths.extend(group.widths());
            match &producer {
                Producer::Integer(_) => {}
                Producer::Port(plan) => scratch = scratch.max(plan.scratch_fields()),
                Producer::Projection(plan) => scratch = scratch.max(plan.scratch_fields()),
            }
            groups.push(Planned {
                group,
                range: first..widths.len(),
                producer,
            });
        }
        let schedule = RecordSchedule::from_hosting(log_k, hosting, &widths)?;
        let members = schedule
            .members()
            .map(|(_, member)| member.clone())
            .collect();
        let scratch = (scratch != 0)
            .then(|| {
                shape
                    .table(scratch, MEMORY_BYTECODE..=MEMORY_BYTECODE)
                    .map(|id| (id, scratch))
            })
            .transpose()?;
        let has_ports = groups
            .iter()
            .any(|plan| matches!(plan.group.family, Family::Port { .. }));
        let port_interpolation = has_ports
            .then(|| {
                let data = interpolation_table().map_err(|_| shape_error())?;
                let id = shape.table(data.len(), MEMORY_BYTECODE..=MEMORY_BYTECODE)?;
                Ok::<_, ScheduleError>((id, data))
            })
            .transpose()?;
        // Allocate four u32 words (256-B arena aligned) so `ordered_fields()` has length 1.
        let port_fault = has_ports
            .then(|| shape.table::<u32>(4, MEMORY_BYTECODE..=MEMORY_BYTECODE))
            .transpose()?;
        let batch = Batch::declare(
            shape,
            schedule.schedule().clone(),
            members,
            MEMORY_BYTECODE..=MEMORY_BYTECODE,
        )?;
        Ok(Self {
            batch,
            schedule,
            descriptor,
            groups,
            scratch,
            port_interpolation,
            port_fault,
            #[cfg(any(feature = "cuda", feature = "test-utils"))]
            k2,
            #[cfg(any(feature = "cuda", feature = "test-utils"))]
            k2_generation: AtomicU64::new(1),
        })
    }

    #[cfg(any(feature = "cuda", feature = "test-utils"))]
    fn k2(&self) -> Option<&K2PeerPlan> {
        self.k2.as_ref()
    }

    pub(in crate::backend) fn has_hosted_ports(&self) -> bool {
        self.groups
            .iter()
            .any(|plan| matches!(plan.group.family, Family::Port { .. }))
    }

    pub(in crate::backend) fn covers_hosted_ports<S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
    ) -> bool {
        self.has_hosted_ports()
            && checked.ports_present()
            && self.descriptor.as_deref() == Some(checked.families())
            && Group::for_statement(checked)
                .is_ok_and(|groups| self.groups.iter().map(|p| &p.group).eq(&groups))
    }

    pub(in crate::backend::memory) fn validate<S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
        members: &[Box<dyn HostedProver>],
    ) -> Result<(), BinaryJoltProverError> {
        let groups = Group::for_statement(checked).map_err(device)?;
        if self
            .descriptor
            .as_deref()
            .is_some_and(|d| d != checked.families())
            || !self.groups.iter().map(|p| &p.group).eq(&groups)
            || self.schedule.members().count() != members.len() + 1
        {
            return Err(malformed());
        }
        for plan in &self.groups {
            let group = &plan.group;
            let queued = members.get(plan.range.clone()).ok_or_else(malformed)?;
            if matches!(group.family, Family::Binary { .. } | Family::Port { .. }) {
                let key = queued
                    .first()
                    .and_then(|m| m.serial_group())
                    .ok_or_else(malformed)?;
                if queued.iter().any(|m| m.serial_group() != Some(key)) {
                    return Err(malformed());
                }
            }
            for (i, (member, degrees)) in queued.iter().zip(&group.degrees).enumerate() {
                let sends = i == group.sender;
                let matches = match (group.family, member.device_spec()) {
                    (Family::IntegerM, Some(HostedDeviceSpec::RecordCheck(spec))) => {
                        member.input_claim() == spec.reduction.input_claim()
                    }
                    #[cfg(any(feature = "cuda", feature = "test-utils"))]
                    (Family::Keccak(_), None) => self.k2().is_some(),
                    (Family::Keccak(partition), Some(HostedDeviceSpec::KeccakLink(spec))) => {
                        spec.partition == Some(partition)
                            && spec.outputs.len() == if sends { group.fields } else { 0 }
                    }
                    (Family::Binary { .. }, Some(HostedDeviceSpec::BinaryRecord(spec))) => spec
                        .kernel
                        .inspect_device(|k| {
                            k.columns.len().checked_sub(spec.first_output) == Some(group.fields)
                        })
                        .unwrap_or(false),
                    (Family::BigintRecord { .. }, Some(HostedDeviceSpec::BigintRecord(spec))) => {
                        spec.indicator_count == group.fields
                    }
                    (
                        Family::BigintRecord { .. },
                        Some(HostedDeviceSpec::ResidentBigintRecord(spec)),
                    ) => spec.indicator_count == group.fields,
                    (Family::Port { id }, Some(HostedDeviceSpec::PortCarrier(spec))) => {
                        (spec.symbolic.is_some() || spec.kernel.is_some())
                            && spec.send.is_some() == sends
                            && spec.send.is_none_or(|send| {
                                checked
                                    .port_families()
                                    .families()
                                    .iter()
                                    .any(|g| g.id == id && &g.family == send.family)
                            })
                    }
                    _ => false,
                };
                if !matches
                    || member.exits()
                    || member.num_rounds() != degrees.len()
                    || member.degrees() != degrees
                {
                    return Err(malformed());
                }
            }
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "resident tables and the canonical batch inputs"
    )]
    pub(super) fn fold<S: BitsCommitmentScheme>(
        &self,
        session: &CudaSession<'_>,
        layout: &BytecodeLayout,
        job: &BytecodeJob,
        (trace, bytecode_rows): (&ExpandedTrace, &[BitsRow]),
        (proof, upstream, before_host, port_replay): (
            ProofScope,
            &MemoryBytecodeInputs<'_>,
            &BinaryJoltTranscript,
            Option<&PortReplayState>,
        ),
        queued: &[Box<dyn HostedProver>],
        admitted: &Inputs,
        challenges: &MemoryBytecodeBatchChallenges<F128>,
        (transcript, out): (&mut BinaryJoltTranscript, &mut WireOutput),
        checked: &CheckedInputs<'_, S>,
    ) -> Result<(Folded, Vec<F128>, Vec<DeviceMemberTerminal>), BinaryJoltProverError> {
        let ctx = session.context();
        let scratch = self
            .scratch
            .map(|(id, len)| ctx.reserve(id, len))
            .transpose()
            .map_err(device)?;
        let integer_rows = queued.iter().find_map(|member| match member.device_spec() {
            Some(HostedDeviceSpec::RecordCheck(spec)) => Some(spec.rows),
            _ => None,
        });
        // Expansion can consume staging, but it shares the oracle's rows claim.
        // Port-only projections read Z2 views and do not require committed rows.
        let record_rows = match trace.rows() {
            Some(rows) => session.committed_record_rows(&rows.claim, integer_rows)?,
            None => None,
        };
        let port_interpolation = self
            .port_interpolation
            .as_ref()
            .map(|(id, data)| {
                DeviceTable::from_host(ctx, *id, data).map(DeviceTable::into_read_only)
            })
            .transpose()
            .map_err(device)?;
        let port_fault = self
            .port_fault
            .map(|id| DeviceTable::from_host(ctx, id, &[0u32; 4]))
            .transpose()
            .map_err(device)?;
        let validated_compact = if self.has_hosted_ports() {
            session
                .compact_port_reservation(checked.families(), proof)
                .map(|(expected_id, invocation)| {
                    let ingress = session
                        .take_compact_port_ingress(checked.families(), expected_id, invocation)
                        .map_err(device)?;
                    ingress
                        .validate(expected_id, invocation, checked.port_families())
                        .map_err(device)
                })
                .transpose()?
        } else {
            None
        };
        let port_prefix = validated_compact.as_ref().and_then(|v| v.prefix().cloned());
        let mut bound_ports_guard = BoundPortSourcesGuard(Vec::new());
        if self.has_hosted_ports() {
            for plan in &self.groups {
                let Producer::Port(port_plan) = &plan.producer else {
                    continue;
                };
                if port_plan.geometry().kind() == Ok(MemoryFamily::Bigint) {
                    continue;
                }
                if let Some(valid) = &validated_compact {
                    let slot = valid
                        .slot_for_family(port_plan.family_id())
                        .ok_or_else(malformed)?;
                    port_plan
                        .bind_source(PortSourceBinding::CompactScatter {
                            slot: slot.clone(),
                            identity: valid.identity(),
                            prefix: None,
                        })
                        .map_err(device)?;
                    bound_ports_guard.0.push(Arc::clone(port_plan));
                } else if !port_plan.has_bound_source_for_proof(proof) {
                    return Err(device(CapabilityMiss::HostedPortReadLayout));
                }
            }
        }
        let sources = Sources {
            context: ctx,
            proof,
            trace,
            committed: record_rows.as_ref(),
            upstream,
            before_host,
            ports: checked,
            port_replay,
            port_interpolation: port_interpolation.as_ref(),
            port_fault: port_fault.as_ref(),
            port_prefix: port_prefix.as_ref(),
        };
        #[cfg(any(feature = "cuda", feature = "test-utils"))]
        let primary = if !checked.families().keccak_ports().is_empty()
            && (session.is_resident_proof() || session.has_resident_k2_source(proof))
        {
            let generation = self.k2_generation.fetch_add(1, Ordering::Relaxed);
            Some(self.k2().ok_or_else(malformed)?.prepare_for_fold(
                session,
                proof,
                upstream,
                port_replay,
                generation,
            )?)
        } else {
            None
        };
        let (native_tables, prepared) = {
            let _span = tracing::info_span!("cuda.memory.bytecode.record_check.upload").entered();
            let mut prepared = Vec::with_capacity(self.groups.len());
            for plan in &self.groups {
                let group = queued.get(plan.range.clone()).ok_or_else(malformed)?;
                #[cfg(any(feature = "cuda", feature = "test-utils"))]
                if let (Some(ready), Family::Keccak(partition)) = (&primary, plan.group.family) {
                    prepared.push(Prepared::Projection(ready.projection(
                        checked.families(),
                        partition,
                        sources,
                        group,
                    )?));
                    continue;
                }
                prepared.push(match &plan.producer {
                    Producer::Integer(layout) => {
                        let Some(HostedDeviceSpec::RecordCheck(spec)) =
                            group.first().and_then(|m| m.device_spec())
                        else {
                            return Err(malformed());
                        };
                        let rows = record_rows.as_ref().ok_or_else(malformed)?;
                        let tables = layout.prepare(ctx, &spec, rows).map_err(device)?;
                        Prepared::Integer(tables, spec)
                    }
                    Producer::Port(plan) => Prepared::Projection(plan.prepare(sources, group)?),
                    Producer::Projection(plan) => {
                        Prepared::Projection(plan.prepare(sources, group)?)
                    }
                });
            }
            let native = layout
                .upload_resident(job, ctx, trace, bytecode_rows, true)
                .map_err(device)?;
            (native, prepared)
        };
        let inputs = queued.iter().map(|m| m.input_claim()).collect::<Vec<_>>();
        let mut slots = self
            .schedule
            .values(job.input_claim(), &inputs)
            .map_err(device)?;
        let mut verifier = replay_verifier(transcript);
        let mut members = vec![native_tables.member().map_err(device)?];
        for (plan, producer) in self.groups.iter().zip(&prepared) {
            match producer {
                Prepared::Integer(record, _) => members.push(record.member()),
                Prepared::Projection(projection) => {
                    members.extend(bind(projection.as_ref(), &plan.group, scratch.as_ref()));
                }
            }
        }
        let committed = checked.preprocessing().key().is_some();
        let derived = if committed {
            0..0
        } else {
            self.schedule.public_columns(&mut slots).map_err(device)?;
            let first = 1 + self
                .schedule
                .members()
                .take_while(|(source, _)| *source != Source::Native)
                .map(|(_, member)| member.outputs)
                .sum::<usize>();
            first..first + SHEET_COLUMNS
        };
        let (rounds, reduced, _) = run_batch(
            &self.batch,
            ctx,
            (transcript, out, derived),
            &mut slots,
            &members,
            tracing::info_span!("cuda.memory.bytecode.record_check"),
            tracing::info_span!("cuda.memory.bytecode.record_check.replay"),
        )?;
        drop(members);
        drop(native_tables);
        drop(scratch);
        if let Some(fault) = &port_fault {
            let words = fault.to_host().map_err(device)?;
            if words.first().copied() != Some(0) {
                return Err(malformed());
            }
        }
        #[cfg(any(feature = "cuda", feature = "test-utils"))]
        if let Some(ready) = &primary {
            ready.check_status()?;
        }

        let native = self
            .schedule
            .outputs(Source::Native, &slots)
            .map_err(device)?;
        let (values, claims) = receipt_values(native, committed).ok_or_else(malformed)?;
        let wires = self
            .groups
            .iter()
            .map(|plan| {
                let sender = plan.range.start + plan.group.sender;
                self.schedule
                    .outputs(Source::Record(sender), &slots)
                    .map_err(device)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut verified = None;
        with_checks(&self.groups, &prepared, &wires, &mut |checks| {
            if verified.is_some() || checks.len() != queued.len() {
                return Err(malformed());
            }
            let (points, endpoints) = admitted.batch.verify_hosted(
                &admitted.claims,
                &admitted.points,
                challenges,
                &claims,
                &rounds,
                checks,
                &mut verifier,
                if committed { native } else { &native[..1] },
            )?;
            let capture =
                |t: &BinaryJoltTranscript| EndState::capture(t).map_err(ReceiptError::Capture);
            if capture(transcript).map_err(device)? != capture(&verifier).map_err(device)? {
                return Err(device(ReceiptError::State));
            }
            let terminals =
                self.schedule
                    .terminals(queued, checks, endpoints, &reduced.point, &slots)?;
            verified = Some((points, terminals));
            Ok(())
        })?;
        let (points, terminals) = verified.ok_or_else(malformed)?;
        drop(prepared);
        drop(bound_ports_guard);
        drop(validated_compact);
        Ok((
            (BatchProof { rounds, values }, claims, points),
            reduced.point,
            terminals,
        ))
    }
}

// Keep each group's borrowed checks alive through the one batch verification.
// The verifier prepares the whole port suffix under a single callback.
fn with_checks(
    plans: &[Planned],
    prepared: &[Prepared<'_>],
    wires: &[&[F128]],
    visit: &mut CheckVisitor<'_>,
) -> Result<(), BinaryJoltProverError> {
    let Some((first, rest)) = plans.split_first() else {
        return visit(&[]);
    };
    let (producer, tail) = prepared.split_first().ok_or_else(malformed)?;
    let (wire, remaining) = wires.split_first().ok_or_else(malformed)?;
    if matches!(first.group.family, Family::Port { .. }) {
        let Prepared::Projection(ports) = producer else {
            return Err(malformed());
        };
        return ports.with_checks(wires, visit);
    }
    let mut append = |prefix: &[&dyn HostedMember]| {
        if prefix.len() != first.range.len() {
            return Err(malformed());
        }
        with_checks(rest, tail, remaining, &mut |suffix| {
            let mut checks = prefix.to_vec();
            checks.extend_from_slice(suffix);
            visit(&checks)
        })
    };
    match producer {
        Prepared::Integer(_, spec) => {
            let check = spec
                .reduction
                .member(wire.to_vec())
                .map_err(BinaryJoltVerifierError::from)?;
            append(&[&check])
        }
        Prepared::Projection(projection) => {
            projection.with_checks(std::slice::from_ref(wire), &mut append)
        }
    }
}

impl Shape {
    /// After `memory_bytecode`, declares a projection per occupied family in the
    /// checked statement. `IntegerM` uses its committed pointer certificate.
    pub fn hosted_bytecode<S: BitsCommitmentScheme>(
        &mut self,
        checked: &CheckedInputs<'_, S>,
        mut plan: impl FnMut(&mut Shape, &Group, u32) -> Result<Box<dyn ProjectionPlan>, ScheduleError>,
    ) -> Result<(), ScheduleError> {
        let log_k = checked.log_K_bytecode();
        if self.log_t() as usize != checked.log_T()
            || self
                .memory_layouts()
                .bytecode
                .as_ref()
                .map(BytecodeLayout::log_k)
                != Some(log_k)
        {
            return Err(shape_error());
        }
        let groups = Group::for_statement(checked)?;
        if groups.is_empty() {
            return Ok(());
        }
        self.declare_memory(
            "memory.bytecode:hosted",
            |slots| &mut slots.record_bytecode,
            |shape| {
                let descriptor = checked.families();
                let hosting = checked.hosting().map_err(|_| shape_error())?;
                let plans = groups
                    .into_iter()
                    .map(|group| {
                        let producer = if group.family == Family::IntegerM {
                            Producer::Integer(RecordLayout::declare(
                                shape,
                                descriptor.integer_placement().ok_or_else(shape_error)?,
                                MEMORY_BYTECODE..=MEMORY_BYTECODE,
                            )?)
                        } else {
                            Producer::Projection(plan(shape, &group, MEMORY_BYTECODE)?)
                        };
                        Ok((group, producer))
                    })
                    .collect::<Result<Vec<_>, ScheduleError>>()?;
                RecordBytecodeLayout::build(
                    shape,
                    log_k,
                    &hosting,
                    Some(Box::new(descriptor.clone())),
                    plans,
                    #[cfg(any(feature = "cuda", feature = "test-utils"))]
                    None,
                )
            },
        )
    }

    /// Declares hosted Bytecode execution for statements whose non-integer hosted
    /// families are late ports (`Family::Port`), using [`PortProjectionPlan`].
    /// Compact `memory.read` and `memory.value` covering `checked` must be declared first.
    pub fn hosted_bytecode_ports<S: BitsCommitmentScheme>(
        &mut self,
        checked: &CheckedInputs<'_, S>,
    ) -> Result<(), ScheduleError> {
        let log_k = checked.log_K_bytecode();
        if self.log_t() as usize != checked.log_T()
            || self
                .memory_layouts()
                .bytecode
                .as_ref()
                .map(BytecodeLayout::log_k)
                != Some(log_k)
        {
            return Err(shape_error());
        }
        let groups = Group::for_statement(checked)?;
        if groups.is_empty() {
            return Ok(());
        }
        if groups
            .iter()
            .any(|group| matches!(group.family, Family::Port { .. }))
            && !self.memory_layouts().covers_compact_port_read(checked)
        {
            return Err(CapabilityMiss::HostedPortReadLayout.into());
        }
        self.declare_port_groups(checked, &groups)
    }

    pub(in crate::backend::memory) fn declare_port_groups<S: BitsCommitmentScheme>(
        &mut self,
        checked: &CheckedInputs<'_, S>,
        groups: &[Group],
    ) -> Result<(), ScheduleError> {
        let log_k = checked.log_K_bytecode();
        let ports = checked.port_families();
        self.declare_memory(
            "memory.bytecode:hosted",
            |slots| &mut slots.record_bytecode,
            |shape| {
                let descriptor = checked.families();
                let hosting = checked.hosting().map_err(|_| shape_error())?;
                let mut plans = Vec::with_capacity(groups.len());
                let mut saw_port = false;
                for group in groups {
                    if group.family == Family::IntegerM {
                        if saw_port {
                            return Err(shape_error());
                        }
                        let layout = RecordLayout::declare(
                            shape,
                            descriptor.integer_placement().ok_or_else(shape_error)?,
                            MEMORY_BYTECODE..=MEMORY_BYTECODE,
                        )?;
                        plans.push((group.clone(), Producer::Integer(layout)));
                        continue;
                    }
                    let Family::Port { id } = group.family else {
                        return Err(shape_error());
                    };
                    saw_port = true;
                    let (prefix_slot, geometry) = ports
                        .families()
                        .iter()
                        .enumerate()
                        .find(|(_, g)| g.id == id)
                        .ok_or_else(shape_error)?;
                    let projection = Arc::new(PortProjectionPlan::declare(
                        shape,
                        geometry,
                        group,
                        MEMORY_BYTECODE,
                        prefix_slot,
                    )?);
                    plans.push((group.clone(), Producer::Port(projection)));
                }
                RecordBytecodeLayout::build(
                    shape,
                    log_k,
                    &hosting,
                    Some(Box::new(descriptor.clone())),
                    plans,
                    #[cfg(any(feature = "cuda", feature = "test-utils"))]
                    None,
                )
            },
        )
    }

    /// Declares hosted Bytecode projections across all five family classes
    /// (`Keccak`, `IntegerM`, `Binary`, `BigintRecord`, `Port`). Uses resident
    /// `BigintRecordProjectionPlan` for Xbigint record checks and unified
    /// `PortProjectionPlan` for every `Family::Port` group (returning proof-time
    /// `BigintBytecodePlans` binding handles when Xbigint classes are present).
    pub fn hosted_bytecode_for_descriptor(
        &mut self,
        descriptor: &FamilyDescriptor,
        hosting: &Hosting,
        ports: &PortFamilies,
        links: &PortLinks,
    ) -> Result<Option<BigintBytecodePlans>, ScheduleError> {
        let log_k = descriptor.layout().log_K_bytecode();
        if self.log_t() as usize != descriptor.log_T()
            || self
                .memory_layouts()
                .bytecode
                .as_ref()
                .map(BytecodeLayout::log_k)
                != Some(log_k)
        {
            return Err(shape_error());
        }
        let groups = Group::for_descriptor(descriptor, hosting, ports, links)?;
        if groups.is_empty() {
            return Ok(None);
        }
        if groups
            .iter()
            .any(|group| matches!(group.family, Family::Port { .. }))
            && !self
                .memory_layouts()
                .covers_compact_port_read_descriptor(descriptor, ports)
        {
            return Err(CapabilityMiss::HostedPortReadLayout.into());
        }
        let mut bigint_record_plans = Vec::new();
        let mut bigint_port_plans = Vec::new();
        self.declare_memory(
            "memory.bytecode:hosted",
            |slots| &mut slots.record_bytecode,
            |shape| {
                let mut plans = Vec::with_capacity(groups.len());
                let mut saw_port = false;
                for group in &groups {
                    match group.family {
                        Family::IntegerM => {
                            if saw_port {
                                return Err(shape_error());
                            }
                            let layout = RecordLayout::declare(
                                shape,
                                descriptor.integer_placement().ok_or_else(shape_error)?,
                                MEMORY_BYTECODE..=MEMORY_BYTECODE,
                            )?;
                            plans.push((group.clone(), Producer::Integer(layout)));
                        }
                        Family::Keccak(_) | Family::Binary { .. } => {
                            if saw_port {
                                return Err(shape_error());
                            }
                            let projection = HostedRecordProjectionPlan::declare(
                                shape,
                                group,
                                descriptor,
                                MEMORY_BYTECODE,
                            )?;
                            plans.push((group.clone(), Producer::Projection(Box::new(projection))));
                        }
                        Family::BigintRecord { class } => {
                            if saw_port {
                                return Err(shape_error());
                            }
                            let placement =
                                descriptor.bigint_placement().ok_or_else(shape_error)?;
                            let class_placement = placement
                                .classes()
                                .iter()
                                .find(|c| c.ordinal() == class)
                                .ok_or_else(shape_error)?;
                            let plan = Arc::new(BigintRecordProjectionPlan::declare(
                                shape,
                                group,
                                MEMORY_BYTECODE,
                                class_placement,
                            )?);
                            bigint_record_plans.push(Arc::clone(&plan));
                            plans.push((group.clone(), Producer::Projection(Box::new(plan))));
                        }
                        Family::Port { id } => {
                            saw_port = true;
                            let (prefix_slot, geometry) = ports
                                .families()
                                .iter()
                                .enumerate()
                                .find(|(_, g)| g.id == id)
                                .ok_or_else(shape_error)?;
                            let plan = Arc::new(PortProjectionPlan::declare(
                                shape,
                                geometry,
                                group,
                                MEMORY_BYTECODE,
                                prefix_slot,
                            )?);
                            if geometry.kind() == Ok(MemoryFamily::Bigint)
                                && descriptor.bigint_placement().is_some()
                            {
                                bigint_port_plans.push(Arc::clone(&plan));
                            }
                            plans.push((group.clone(), Producer::Port(plan)));
                        }
                    }
                }
                #[cfg(any(feature = "cuda", feature = "test-utils"))]
                let k2 = {
                    let batch_rounds = groups
                        .iter()
                        .flat_map(|g| g.degrees.iter().map(Vec::len))
                        .max()
                        .unwrap_or(0)
                        .max(log_k);
                    K2PeerPlan::declare(shape, descriptor, ports, &groups, batch_rounds)?
                };
                RecordBytecodeLayout::build(
                    shape,
                    log_k,
                    hosting,
                    Some(Box::new(descriptor.clone())),
                    plans,
                    #[cfg(any(feature = "cuda", feature = "test-utils"))]
                    k2,
                )
            },
        )?;
        Ok(
            if bigint_record_plans.is_empty() && bigint_port_plans.is_empty() {
                None
            } else {
                Some(BigintBytecodePlans::new(
                    bigint_record_plans,
                    bigint_port_plans,
                ))
            },
        )
    }

    /// Declares hosted Bytecode projections across all occupied families in `checked`.
    pub fn hosted_bytecode_mixed<S: BitsCommitmentScheme>(
        &mut self,
        checked: &CheckedInputs<'_, S>,
    ) -> Result<(), ScheduleError> {
        let hosting = checked.hosting().map_err(|_| shape_error())?;
        self.hosted_bytecode_for_descriptor(
            checked.families(),
            &hosting,
            checked.port_families(),
            checked.port_links(),
        )
        .map(|_| ())
    }
}
