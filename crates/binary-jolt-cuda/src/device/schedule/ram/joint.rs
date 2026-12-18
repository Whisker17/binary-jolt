//! Verifier-ordered memory members and cooperative driver boundaries.
//! All indices in this program are independent of trace contents.
use super::allocation::RadixSort;
use super::batch::{Batch, Step};
use super::ScheduleError;
use binary_jolt_kernels::ram::RamOptions;
use binary_jolt_transcript::schedule::{Failure, Op, Schedule};
use std::mem::size_of;
use std::ops::Range;

const MAX_ROUNDS: usize = 51;
const MEMBERS: usize = 3;
fn invalid() -> ScheduleError {
    ScheduleError::at(0, Failure::ClaimShape)
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Provider {
    Ram = 1,
    Registers,
    Output,
}

const MAX_PASSES: usize = RadixSort::new(25, 0).passes() as usize;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
struct MemberArgs {
    provider: u32,
    first: u32,
    end: u32,
    coefficient: u32,
    output_start: u32,
    output_count: u32,
}

/// Op intervals are half open. The first driver alone enters the batch.
/// Every subsequent driver resumes after the preceding challenge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct Driver {
    members: [MemberArgs; MEMBERS],
    degrees: [[u8; MAX_ROUNDS]; MEMBERS],
    joint: [u8; MAX_ROUNDS],
    absorbs: [u32; MAX_ROUNDS],
    squeezes: [u32; MAX_ROUNDS],
    draws: [u32; MAX_ROUNDS],
    count: u32,
    rounds: u32,
    first: u32,
    end: u32,
    address_end: u32,
    cursor: u32,
    next: u32,
    passes: u8,
    widths: [u8; MAX_PASSES],
}
const _: () = assert!(size_of::<Driver>() == 920);

impl Driver {
    pub fn rounds(&self) -> Range<usize> {
        self.first as usize..self.end as usize
    }
    pub fn ops(&self) -> Range<usize> {
        self.cursor as usize..self.next as usize
    }
    pub fn challenge(&self, round: usize) -> Option<usize> {
        self.rounds()
            .contains(&round)
            .then(|| self.draws[round] as usize)
    }
}

/// Complete verifier script and its native phase boundaries. A binding
/// compares both, including operations which need no producer callback.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Program {
    schedule: Schedule,
    drivers: Vec<Driver>,
}

impl Program {
    pub(super) fn drivers(&self) -> &[Driver] {
        &self.drivers
    }

    #[cfg(all(test, feature = "test-utils"))]
    pub(super) fn ops(&self) -> &[Op] {
        self.schedule.ops()
    }

    #[cfg(all(test, feature = "test-utils"))]
    pub(super) fn swap_phases(&mut self) {
        self.drivers.swap(0, 1);
    }

    pub(crate) fn compile(
        bits: usize,
        log_t: usize,
        order: &[Provider],
        batch: &Batch,
    ) -> Result<Self, ScheduleError> {
        if bits > 25
            || !(1..=26).contains(&log_t)
            || !(2..=MEMBERS).contains(&order.len())
            || order.len() != batch.members.len()
            || !order.contains(&Provider::Ram)
            || !order.contains(&Provider::Registers)
            || (bits == 0 && order.contains(&Provider::Output))
            || batch.challenges.len() != bits + log_t
        {
            return Err(invalid());
        }
        let rounds = bits + log_t;
        let narrow = |v| u32::try_from(v).map_err(|_| invalid());
        let schedule = batch.schedule();
        let mut args = Driver {
            members: [MemberArgs::default(); MEMBERS],
            degrees: [[1; MAX_ROUNDS]; MEMBERS],
            joint: [0; MAX_ROUNDS],
            absorbs: [0; MAX_ROUNDS],
            squeezes: [0; MAX_ROUNDS],
            draws: [0; MAX_ROUNDS],
            count: order.len() as u32,
            rounds: rounds as u32,
            first: 0,
            end: 0,
            address_end: 0,
            cursor: 0,
            next: 0,
            passes: 0,
            widths: [0; MAX_PASSES],
        };
        let mut outputs = 0u32;
        for (slot, (&provider, m)) in order.iter().zip(&batch.members).enumerate() {
            if order[..slot].contains(&provider) || m.degrees.is_empty() {
                return Err(invalid());
            }
            let end = m.offset + m.degrees.len();
            args.degrees[slot][m.offset..end].copy_from_slice(&m.degrees);
            args.members[slot] = MemberArgs {
                provider: provider as u32,
                first: m.offset as u32,
                end: end as u32,
                coefficient: narrow(batch.coefficients[slot])?,
                output_start: outputs,
                output_count: narrow(m.outputs)?,
            };
            outputs = outputs
                .checked_add(args.members[slot].output_count)
                .ok_or_else(invalid)?;
        }
        for (index, step) in batch.steps.iter().enumerate() {
            if let Some(Step::Round { round, degree }) = *step {
                let squeeze = batch.squeezes[round];
                if degree > 4
                    || !matches!(schedule.ops()[squeeze], Op::Squeeze {into} if into.len == 1)
                {
                    return Err(ScheduleError::at(index, Failure::ClaimShape));
                }
                args.joint[round] = degree;
                args.absorbs[round] = narrow(index)?;
                args.squeezes[round] = narrow(squeeze)?;
                args.draws[round] = narrow(batch.challenges[round])?;
            }
        }
        let width = RamOptions::default().phase_bits;
        let mut drivers = Vec::new();
        for start in (0..bits.max(1)).step_by(width) {
            let end = bits.min(start + width);
            let passes = RadixSort::new(bits as u32, end as u32).steps();
            args.passes = passes.len() as u8;
            args.widths.fill(0);
            for (slot, (_, width)) in args.widths.iter_mut().zip(passes) {
                *slot = width as u8;
            }
            args.first = start as u32;
            args.address_end = end as u32;
            args.end = if end == bits { rounds } else { end } as u32;
            args.cursor = args.next;
            args.next = if end == bits {
                narrow(schedule.ops().len())?
            } else {
                args.squeezes[end - 1].checked_add(1).ok_or_else(invalid)?
            };
            drivers.push(args);
        }
        Ok(Self {
            schedule: schedule.clone(),
            drivers,
        })
    }
}
