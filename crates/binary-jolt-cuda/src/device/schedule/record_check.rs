use std::ffi::c_void;
use std::ops::RangeInclusive;
use std::ptr;

use binary_jolt_arith::family::pointer::packed::RecordSpan;
use binary_jolt_arith::integer::placement::RecordPlacement;
use binary_jolt_prover::stages::hosted::device::RecordCheckSpec;
use binary_jolt_transcript::schedule::Failure;
use binary_jolt_verifier::bitz::bridge::certificate::PointerCertificate;
use binary_jolt_verifier::bitz::bridge::coverage::RecordReduction;
use binary_jolt_verifier::bitz::bridge::records::RecordRelation;
use jolt_field::F128;

use super::outer::Slots;
use super::ram::batch::{BoundMember, LocalStep, Projection};
use super::ScheduleError;
use crate::backend::front::registration::MRegistrationPlan;
use crate::bitz::certificate::launch::{CertificateArgs, Operation};
use crate::bitz::certificate::ScheduledPacket;
#[cfg(not(feature = "cuda"))]
use crate::device::ffi::ERROR_NO_DEVICE;
use crate::device::ffi::{Handle, Status, SUCCESS};
use crate::device::{DeviceTable, ProofContext, Shape, TableId};

#[cfg(all(test, feature = "test-utils"))]
mod tests;

const THREADS: usize = 256;
const BLOCKS: usize = 1024;
const COEFFICIENTS: usize = RecordRelation::MAX_DEGREE + 1;
const PACKET_FIELDS: usize = 1 << 20;

#[derive(Debug)]
pub(crate) struct RecordLayout {
    rounds: usize,
    live: usize,
    columns: usize,
    degree: u8,
    spans: Vec<RecordSpan>,
    packet: TableId<F128>,
    banks: [Option<TableId<F128>>; 2],
    partials: Option<TableId<F128>>,
}

fn shape_error() -> ScheduleError {
    ScheduleError::at(0, Failure::TableShape)
}

impl RecordLayout {
    pub(crate) fn declare(
        shape: &mut Shape,
        placement: &RecordPlacement,
        live: RangeInclusive<u32>,
    ) -> Result<Self, ScheduleError> {
        let rounds = placement.log_records().ok_or_else(shape_error)? as usize;
        let digits = placement.pointer().ok_or_else(shape_error)?.widths().len();
        let relation = RecordRelation::new(digits).map_err(|_| shape_error())?;
        let (_, rects) = placement.record_rects().ok_or_else(shape_error)?;
        let rows = 1_usize.checked_shl(rounds as u32).ok_or_else(shape_error)?;
        let columns = PointerCertificate::planned_read_count(placement) + 3;
        let bank = |shape: &mut Shape, shift| -> Result<_, ScheduleError> {
            if rounds > shift {
                let len = columns.checked_mul(rows >> shift).ok_or_else(shape_error)?;
                return Ok(Some(shape.table(len, live.clone())?));
            }
            Ok(None)
        };
        Ok(Self {
            rounds,
            live: placement.live() as usize,
            columns,
            degree: relation.masked_degree() as u8,
            spans: rects.spans().to_vec(),
            packet: shape.table(PACKET_FIELDS, live.clone())?,
            banks: [bank(shape, 1)?, bank(shape, 2)?],
            partials: (rounds != 0)
                .then(|| shape.table(blocks(rows / 2) * COEFFICIENTS, live))
                .transpose()?,
        })
    }

    pub(crate) fn rounds(&self) -> usize {
        self.rounds
    }

    pub(crate) fn degree(&self) -> u8 {
        self.degree
    }

    pub(crate) fn outputs(&self) -> usize {
        self.columns - 3
    }

    pub(crate) fn holds(&self, spec: &RecordCheckSpec<'_>) -> bool {
        self.holds_reduction(spec.reduction)
    }

    /// Checks whether a [`RecordReduction`] matches this planned record layout
    /// without requiring host `Arc<[BitsRow]>` storage.
    pub(crate) fn holds_reduction(&self, reduction: &RecordReduction) -> bool {
        let certificate = reduction.certificate();
        certificate.live() == self.live
            && certificate.tau().len() == self.rounds
            && certificate.read_count() == self.outputs()
            && certificate.spans() == self.spans
            && reduction
                .degrees()
                .iter()
                .copied()
                .eq(std::iter::repeat_n(self.degree as usize, self.rounds))
    }

    /// Verifies that a sealed `[344, 408)` MiB [`MRegistrationPlan`]
    /// agrees with this planned record layout and exact active proof generation
    /// before binding resident tables.
    #[cfg_attr(
        not(all(test, feature = "test-utils")),
        expect(
            dead_code,
            reason = "I3 resident record-check registration binding is activated by I4"
        )
    )]
    pub(crate) fn matches_registration(
        &self,
        plan: &MRegistrationPlan,
        expected_generation: u64,
    ) -> bool {
        expected_generation != 0
            && plan.cursors_sealed
            && plan.generation == expected_generation
            && plan.live as usize == self.live
            && plan.log_records as usize == self.rounds
            && plan.term_count() > 0
            && plan
                .terms
                .iter()
                .all(|term| term.handle_and_generation == expected_generation)
    }

    pub(crate) fn prepare<'a>(
        &'a self,
        ctx: &ProofContext,
        spec: &RecordCheckSpec<'_>,
        committed_rows: &'a DeviceTable<F128>,
    ) -> Result<RecordTables<'a>, ScheduleError> {
        if !self.holds(spec) {
            return Err(shape_error());
        }
        self.prepare_resident(ctx, spec.reduction, committed_rows, spec.rows.len())
    }

    /// Prepares resident M record-check tables from a checked [`RecordReduction`]
    /// and committed device row table, without touching host `Arc<[BitsRow]>`.
    pub(crate) fn prepare_resident<'a>(
        &'a self,
        ctx: &ProofContext,
        reduction: &RecordReduction,
        committed_rows: &'a DeviceTable<F128>,
        committed_row_count: usize,
    ) -> Result<RecordTables<'a>, ScheduleError> {
        if !self.holds_reduction(reduction)
            || committed_row_count.checked_mul(2) != Some(committed_rows.len())
        {
            return Err(shape_error());
        }
        let packet =
            ScheduledPacket::new(reduction, committed_row_count).map_err(|_| shape_error())?;
        if packet.fields.len() > PACKET_FIELDS {
            return Err(shape_error());
        }
        let original_rows = 1 << self.rounds;
        let reserve =
            |bank: Option<TableId<F128>>, len| bank.map(|id| ctx.reserve(id, len)).transpose();
        let [a, b] = self.banks;
        Ok(RecordTables {
            layout: self,
            committed_rows,
            packet: DeviceTable::from_host(ctx, self.packet, &packet.fields)?.into_read_only(),
            offsets: packet.offsets,
            banks: [
                reserve(a, self.columns * (original_rows >> 1))?,
                reserve(b, self.columns * (original_rows >> 2))?,
            ],
            partials: reserve(self.partials, blocks(original_rows / 2) * COEFFICIENTS)?,
        })
    }

    /// Prepares resident M record-check tables only after validating the sealed
    /// `[344, 408)` MiB [`MRegistrationPlan`] binding for `expected_generation`.
    #[expect(
        dead_code,
        reason = "I3 resident record-check registration entry is activated by I4"
    )]
    pub(crate) fn prepare_registered<'a>(
        &'a self,
        ctx: &ProofContext,
        plan: &MRegistrationPlan,
        expected_generation: u64,
        reduction: &RecordReduction,
        committed_rows: &'a DeviceTable<F128>,
        committed_row_count: usize,
    ) -> Result<RecordTables<'a>, ScheduleError> {
        if !self.matches_registration(plan, expected_generation) {
            return Err(shape_error());
        }
        self.prepare_resident(ctx, reduction, committed_rows, committed_row_count)
    }
}

fn blocks(pairs: usize) -> usize {
    pairs.div_ceil(THREADS).clamp(1, BLOCKS)
}

pub(crate) struct RecordTables<'a> {
    layout: &'a RecordLayout,
    committed_rows: &'a DeviceTable<F128>,
    packet: DeviceTable<F128>,
    offsets: [usize; 4],
    banks: [Option<DeviceTable<F128>>; 2],
    partials: Option<DeviceTable<F128>>,
}

#[derive(Clone, Copy)]
#[repr(C)]
struct ScheduledCertificate {
    projection: CertificateArgs,
    expression: CertificateArgs,
    source: *const c_void,
    target: *mut c_void,
    challenge: *const c_void,
    coefficient: *const c_void,
    out: *mut c_void,
    partials: *mut c_void,
    blocks: u32,
    degree: u32,
    first: u32,
    count: u32,
}

const _: () = assert!(size_of::<ScheduledCertificate>() == 240);

impl ScheduledCertificate {
    fn new(
        committed: u64,
        [p_index, p_values, e_index, e_values]: [u64; 4],
        [original, rows]: [usize; 2],
        columns: u32,
        degree: u8,
        source: *const c_void,
    ) -> Self {
        Self {
            projection: CertificateArgs {
                p: [committed, p_index, p_values, 0],
                n: [original as u64, 0, 0, 0],
                challenge: [0; 2],
                operation: Operation::Project,
                columns,
            },
            expression: CertificateArgs {
                p: [source.addr() as u64, e_index, e_values, 0],
                n: [rows as u64, 0, 0, 0],
                challenge: [0; 2],
                operation: Operation::Round,
                columns,
            },
            source,
            target: ptr::null_mut(),
            challenge: ptr::null(),
            coefficient: ptr::null(),
            out: ptr::null_mut(),
            partials: ptr::null_mut(),
            blocks: blocks(rows / 2) as u32,
            degree: u32::from(degree),
            first: 0,
            count: 0,
        }
    }
}

#[derive(Clone, Copy)]
#[repr(u32)]
enum ScheduledOp {
    Bind,
    Round,
    Outputs,
}

impl RecordTables<'_> {
    pub(crate) fn member(&self) -> BoundMember<'_> {
        let mut inputs = vec![self.committed_rows, &self.packet];
        inputs.extend(self.banks.iter().flatten());
        inputs.extend(self.partials.as_ref());
        BoundMember {
            inputs,
            emit: Box::new(|slots, step| self.emit(slots, step)),
        }
    }

    fn emit(&self, slots: &Projection<'_, '_>, step: LocalStep) -> Result<(Status, u8), Failure> {
        let original = 1 << self.layout.rounds;
        let (out, stream) = slots.destination();
        let packet = slots.input(&self.packet)?;
        let committed = slots.input(self.committed_rows)?.addr() as u64;
        let [p_index, p_values, e_index, e_values] = self
            .offsets
            .map(|offset| packet.wrapping_byte_add(offset * size_of::<F128>()).addr() as u64);
        let columns = self.layout.columns as u32;
        let coefficient = slots.draw(0)?;
        let bank = |round: usize| {
            round.checked_sub(1).map_or(Ok(ptr::null()), |index| {
                slots.input(self.banks[index % 2].as_ref().ok_or(Failure::TableShape)?)
            })
        };
        let args = |rows, source| {
            let mut args = ScheduledCertificate::new(
                committed,
                [p_index, p_values, e_index, e_values],
                [original, rows],
                columns,
                self.layout.degree,
                source,
            );
            args.coefficient = coefficient;
            args.out = out;
            args
        };
        match step {
            LocalStep::Round(round) => {
                if round >= self.layout.rounds {
                    return Err(Failure::TableShape);
                }
                let rows = original >> round;
                let source = bank(round)?;
                if let Some(previous) = round.checked_sub(1) {
                    let mut bind = args(rows * 2, bank(previous)?);
                    bind.target = source.cast_mut();
                    bind.challenge = slots.draw(round)?;
                    let status = launch(&bind, ScheduledOp::Bind, stream);
                    if status != SUCCESS {
                        return Ok((status, self.layout.degree));
                    }
                }
                let mut round = args(rows, source);
                let partials = self.partials.as_ref().ok_or(Failure::TableShape)?;
                round.partials = slots.input(partials)?.cast_mut();
                Ok((
                    launch(&round, ScheduledOp::Round, stream),
                    self.layout.degree,
                ))
            }
            LocalStep::Outputs { first, len } => {
                if first
                    .checked_add(len)
                    .is_none_or(|end| end > self.layout.outputs())
                {
                    return Err(Failure::TableShape);
                }
                let mut reply = if let Some(last) = self.layout.rounds.checked_sub(1) {
                    let mut reply = args(2, bank(last)?);
                    reply.challenge = slots.draw(last + 1)?;
                    reply
                } else {
                    args(1, ptr::null())
                };
                reply.first = first as u32;
                reply.count = len as u32;
                Ok((launch(&reply, ScheduledOp::Outputs, stream), 0))
            }
        }
    }
}

fn launch(args: &ScheduledCertificate, op: ScheduledOp, stream: Handle) -> Status {
    #[cfg(feature = "cuda")]
    {
        extern "C" {
            fn bjg_record_check(
                args: *const ScheduledCertificate,
                op: ScheduledOp,
                stream: Handle,
            ) -> Status;
        }
        crate::device::telemetry::called("bjg_record_check");
        // SAFETY: the producer resolves its inputs through graph leases and
        // checks the round and output ranges against the record geometry.
        unsafe { bjg_record_check(args, op, stream) }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (args, op, stream);
        ERROR_NO_DEVICE
    }
}
