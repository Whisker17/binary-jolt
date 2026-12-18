use std::iter;

use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_prover::recorder::ClaimRecorder;
use binary_jolt_prover::stages::hosted::device::{DeviceCompletion, DeviceMemberTerminal};
use binary_jolt_prover::stages::hosted::HostedProver;
use binary_jolt_transcript::schedule::{
    extract, Channel, ClaimChannels, Failure, FieldSource, Op, Schedule, ValueRange, Values,
};
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::grinding::RoundBatch;
use binary_jolt_verifier::hosting::Hosting;
use binary_jolt_verifier::stages::hosted::{
    in_member_order, HostSchedule, HostedEndpoint, HostedMember,
};
use jolt_field::{Zero, F128};
use jolt_sumcheck::{BatchMember, BatchPrelude, SumcheckError, SumcheckRecorder};

use super::{DEGREE, OUTPUTS};
use crate::device::schedule::ram::batch::Member;
use crate::device::schedule::{coalesce_outputs, ScheduleError};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Source {
    Native,
    Record(usize),
}

#[derive(Debug)]
pub(crate) struct RecordSchedule {
    schedule: Schedule,
    members: Vec<ClaimSlots>,
}

#[derive(Debug)]
struct ClaimSlots {
    source: Source,
    geometry: Member,
    input: u32,
    outputs: ValueRange,
}

impl RecordSchedule {
    pub(crate) fn from_hosting(
        log_k: usize,
        hosting: &Hosting,
        widths: &[usize],
    ) -> Result<Self, ScheduleError> {
        let hosted = hosting.members(RoundBatch::Bytecode).collect::<Vec<_>>();
        Self::from_windows(
            &vec![(usize::from(DEGREE), 2); log_k],
            OUTPUTS,
            &hosted,
            widths,
        )
    }

    pub(crate) fn from_windows(
        native: &[(usize, usize)],
        native_outputs: usize,
        hosted: &[&[usize]],
        widths: &[usize],
    ) -> Result<Self, ScheduleError> {
        let malformed = || ScheduleError::at(0, Failure::ClaimShape);
        if hosted.len() != widths.len() {
            return Err(malformed());
        }
        let host = HostSchedule::new(native, hosted).map_err(|_| malformed())?;
        let records = hosted
            .iter()
            .zip(widths)
            .zip(host.member_offsets())
            .enumerate()
            .map(|(index, ((degrees, &outputs), offset))| {
                let degrees = degrees
                    .iter()
                    .map(|&d| u8::try_from(d).map_err(|_| malformed()))
                    .collect::<Result<_, _>>()?;
                Ok((
                    Source::Record(index),
                    Member {
                        offset,
                        degrees,
                        outputs,
                    },
                ))
            })
            .collect::<Result<Vec<_>, ScheduleError>>()?;
        let ordered = in_member_order(
            iter::once((
                Source::Native,
                Member {
                    offset: host.native_offset(),
                    degrees: native
                        .iter()
                        .map(|&(degree, _)| u8::try_from(degree).map_err(|_| malformed()))
                        .collect::<Result<_, _>>()?,
                    outputs: native_outputs,
                },
            )),
            records,
        )
        .collect::<Vec<_>>();
        let outputs = ordered.iter().try_fold(0_usize, |total, (_, member)| {
            total.checked_add(member.outputs).ok_or_else(malformed)
        })?;
        let _ = u32::try_from(outputs).map_err(|_| malformed())?;
        let degrees = host.into_schedule();
        let zero_claims = vec![F128::zero(); ordered.len()];
        let canonical = extract(
            ClaimRecorder::default(),
            ClaimChannels {
                inputs: Channel::Private,
                outputs: Channel::Public,
            },
            &degrees,
            &vec![F128::zero(); outputs],
            |recorder, transcript| {
                recorder.absorb_input_claims(&zero_claims, transcript);
                let members = ordered
                    .iter()
                    .zip(&zero_claims)
                    .map(|((_, member), &input_claim)| {
                        Ok(BatchMember {
                            input_claim,
                            coefficient: recorder.draw_batching_coefficient(transcript)?,
                            windows: vec![(member.offset, member.degrees.len())],
                        })
                    })
                    .collect::<Result<Vec<_>, SumcheckError<F128>>>()?;
                BatchPrelude::try_new_scheduled(members, degrees.clone())
            },
        )
        .map_err(|error| ScheduleError::at(error.op_index, error.kind))?;
        let schedule = coalesce_outputs(canonical)?;
        let inputs = schedule.batch_claim().ok_or_else(malformed)?.inputs;
        let mut computed = schedule.ops().iter().filter_map(|op| match op {
            Op::Absorb {
                values,
                source: FieldSource::Computed,
                ..
            } => Some(*values),
            _ => None,
        });
        let output_slots = computed.next().ok_or_else(malformed)?;
        if computed.next().is_some()
            || inputs.len as usize != ordered.len()
            || output_slots.len as usize != outputs
        {
            return Err(malformed());
        }
        let mut output_start = output_slots.start;
        let members = ordered
            .into_iter()
            .zip(inputs.start..inputs.start + inputs.len)
            .map(|((source, geometry), input)| {
                let outputs = ValueRange {
                    start: output_start,
                    len: geometry.outputs as u32,
                };
                output_start += outputs.len;
                ClaimSlots {
                    source,
                    geometry,
                    input,
                    outputs,
                }
            })
            .collect();
        Ok(Self { schedule, members })
    }

    pub(crate) fn schedule(&self) -> &Schedule {
        &self.schedule
    }

    pub(crate) fn members(&self) -> impl Iterator<Item = (Source, &Member)> {
        self.members
            .iter()
            .map(|entry| (entry.source, &entry.geometry))
    }

    pub(crate) fn values(
        &self,
        native: F128,
        record_claims: &[F128],
    ) -> Result<Values, ScheduleError> {
        let malformed = || ScheduleError::at(0, Failure::ClaimShape);
        if self.members.len().checked_sub(1) != Some(record_claims.len()) {
            return Err(malformed());
        }
        let mut fields = vec![None; self.schedule.slot_counts().0 as usize];
        for member in &self.members {
            let claim = match member.source {
                Source::Native => native,
                Source::Record(index) => *record_claims.get(index).ok_or_else(malformed)?,
            };
            *fields
                .get_mut(member.input as usize)
                .ok_or_else(malformed)? = Some(claim);
        }
        let mut values = Values::new(fields, Vec::new());
        let inputs = self.schedule.batch_claim().ok_or_else(malformed)?.inputs;
        values.mark_derived(inputs).map_err(|_| malformed())?;
        Ok(values)
    }

    pub(crate) fn public_columns(&self, values: &mut Values) -> Result<(), ScheduleError> {
        let native = self
            .members
            .iter()
            .find(|member| member.source == Source::Native)
            .filter(|member| member.outputs.len as usize == OUTPUTS)
            .ok_or(ScheduleError::at(0, Failure::ClaimShape))?;
        // Preserve the native address claim at the head of the output range.
        values
            .mark_derived(ValueRange {
                start: native.outputs.start + 1,
                len: native.outputs.len - 1,
            })
            .map_err(|kind| ScheduleError::at(0, kind))
    }

    pub(crate) fn terminals(
        &self,
        queued: &[Box<dyn HostedProver>],
        checks: &[&dyn HostedMember],
        endpoints: Vec<HostedEndpoint>,
        point: &[F128],
        slots: &Values,
    ) -> Result<Vec<DeviceMemberTerminal>, BinaryJoltProverError> {
        let malformed =
            || BinaryJoltProverError::Device(Box::new(ScheduleError::at(0, Failure::ClaimShape)));
        if checks.len() != queued.len()
            || checks.len() != endpoints.len()
            || queued.len() + 1 != self.members.len()
        {
            return Err(malformed());
        }
        checks
            .iter()
            .zip(queued)
            .zip(endpoints)
            .enumerate()
            .map(|(i, ((check, member), endpoint))| {
                let wire = self
                    .outputs(Source::Record(i), slots)
                    .map_err(|_| malformed())?;
                if check.input_claim() != member.input_claim()
                    || check.degrees() != member.degrees()
                    || check.defers()
                    || check.output_claims() != wire
                    || !point.ends_with(&endpoint.point)
                    || endpoint.point.len() != check.degrees().len()
                {
                    return Err(malformed());
                }
                Ok(DeviceMemberTerminal {
                    coefficient: endpoint.coefficient,
                    final_claim: check
                        .expected_final_claim(&endpoint.point)
                        .map_err(BinaryJoltVerifierError::from)?,
                    output_claims: wire.to_vec(),
                    completion: DeviceCompletion::Wire,
                })
            })
            .collect()
    }

    pub(crate) fn outputs<'a>(
        &self,
        source: Source,
        values: &'a Values,
    ) -> Result<&'a [F128], ScheduleError> {
        let slot = match source {
            Source::Native => 0,
            Source::Record(index) => index.saturating_add(1),
        };
        let member = self
            .members
            .get(slot)
            .filter(|m| m.source == source)
            .ok_or(ScheduleError::at(0, Failure::ClaimShape))?;
        if member.outputs.len == 0 {
            return Ok(&[]);
        }
        values
            .read(member.outputs)
            .map_err(|kind| ScheduleError::at(0, kind))
    }
}
