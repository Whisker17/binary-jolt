//! The hosted recorder applies the coefficient itself. For a joint device
//! batch, draw zero supplies the lane coefficient to the kernels.

use super::{
    Cuda, Failure, FoldedOuter, FoldedOuterRows, Handle, Op, OuterStep, Slots, DEGREE, OUTPUTS,
};
use crate::device::schedule::hosted_records::{
    standalone_schedule, Cuda as RecordCuda, RecordBuffers, RecordCore, RecordImage, RecordPlan,
    RecordStep,
};
use crate::device::schedule::ram::batch::{BoundMember, LocalStep};
use crate::device::schedule::ScheduleError;
use crate::device::{DeviceTable, ProofContext};
use binary_jolt_prover::stages::hosted::HostedProver;
use jolt_field::{One, F128};
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{ProveRounds, SumcheckError};
use std::ffi::c_void;

struct Step<'a> {
    index: usize,
    op: Op,
    draws: &'a DeviceTable<F128>,
    bound: usize,
    destination: *mut c_void,
    stream: Handle,
}

impl Slots<&DeviceTable<F128>> for Step<'_> {
    fn index(&self) -> usize {
        self.index
    }
    fn op(&self) -> Op {
        self.op
    }
    fn draw(&self, index: usize) -> Result<*const c_void, Failure> {
        if index >= self.bound || index >= self.draws.len() {
            return Err(Failure::UnsetValue);
        }
        Ok(self
            .draws
            .device()
            .wrapping_byte_add(index * size_of::<F128>()))
    }
    fn input(&self, table: &DeviceTable<F128>) -> Result<*const c_void, Failure> {
        Ok(table.device())
    }
    fn destination(&self) -> (*mut c_void, Handle) {
        (self.destination, self.stream)
    }
}

pub(crate) struct NativeRounds<'a> {
    ctx: &'a ProofContext,
    producer: &'a FoldedOuter<'a, FoldedOuterRows<'a>>,
    draws: DeviceTable<F128>,
    reply: DeviceTable<F128>,
    bound: usize,
}

impl<'a> NativeRounds<'a> {
    pub(crate) fn new(
        ctx: &'a ProofContext,
        producer: &'a FoldedOuter<'a, FoldedOuterRows<'a>>,
        draws: DeviceTable<F128>,
        reply: DeviceTable<F128>,
    ) -> Result<Self, ScheduleError> {
        let rounds = producer.core.tables.tau.len();
        if draws.len() != rounds + 1 || reply.len() != DEGREE + 1 {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        Ok(Self {
            ctx,
            producer,
            draws,
            reply,
            bound: 0,
        })
    }

    fn submit(&self, step: usize) -> Result<(), ScheduleError> {
        let plan = self.producer.core.plan;
        let invalid = || ScheduleError::at(step, Failure::TableShape);
        let &(index, kind) = plan.steps().get(step).ok_or_else(invalid)?;
        let op = *plan.ops.get(step).ok_or_else(invalid)?;
        let offset = match kind {
            OuterStep::Terminal { first, len, .. } if first + len <= OUTPUTS => first,
            OuterStep::Row { .. } | OuterStep::Cycle { .. } => 0,
            OuterStep::Terminal { .. } => return Err(invalid()),
        };
        let inputs = self
            .producer
            .inputs
            .iter()
            .copied()
            .chain([&self.draws, &self.reply]);
        let mut failure = None;
        self.ctx.launch("bj_outer_hosted", inputs, |stream| {
            let step = Step {
                index,
                op,
                stream,
                draws: &self.draws,
                bound: self.bound,
                destination: self
                    .reply
                    .device_mut()
                    .wrapping_byte_add(offset * size_of::<F128>()),
            };
            match self.producer.core.enqueue(step, &Cuda, |step| {
                self.producer.rows.core.enqueue(&step, &Cuda)
            }) {
                Ok((status, _)) => status,
                Err(kind) => {
                    failure = Some(ScheduleError::at(index, kind));
                    0
                }
            }
        })?;
        failure.map_or(Ok(()), Err)
    }

    pub(crate) fn outputs(&self) -> Result<[F128; OUTPUTS], ScheduleError> {
        let reply = tracing::info_span!("cuda.outer.native.reply")
            .in_scope(|| self.reply.read_prefix(OUTPUTS))?;
        reply
            .first_chunk()
            .copied()
            .ok_or_else(|| ScheduleError::at(0, Failure::TableShape))
    }
}

pub(super) fn polynomial([c0, c2, c3, c1]: [F128; DEGREE + 1]) -> UnivariatePoly<F128> {
    UnivariatePoly::new(vec![c0, c1, c2, c3])
}

impl ProveRounds<F128> for NativeRounds<'_> {
    fn num_rounds(&self) -> usize {
        self.draws.len() - 1
    }

    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        _: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        if self.bound != round || bind.is_some() != (round != 0) || round >= self.num_rounds() {
            return Err(SumcheckError::backend(ScheduleError::at(
                round,
                Failure::TableShape,
            )));
        }
        self.ctx
            .write_host_at(&self.draws, round, &[bind.unwrap_or_else(F128::one)])
            .map_err(SumcheckError::backend)?;
        self.bound += 1;
        self.submit(round).map_err(SumcheckError::backend)?;
        let reply = tracing::info_span!("cuda.outer.native.reply")
            .in_scope(|| self.reply.to_host())
            .map_err(SumcheckError::backend)?;
        let coefficients = reply
            .try_into()
            .map_err(|_| SumcheckError::backend(ScheduleError::at(round, Failure::TableShape)))?;
        Ok(polynomial(coefficients))
    }

    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        if self.bound != self.num_rounds() {
            return Err(SumcheckError::backend(ScheduleError::at(
                self.num_rounds(),
                Failure::TableShape,
            )));
        }
        self.ctx
            .write_host_at(&self.draws, self.bound, &[bind])
            .map_err(SumcheckError::backend)?;
        self.bound += 1;
        for step in self.num_rounds()..self.producer.core.plan.steps().len() {
            self.submit(step).map_err(SumcheckError::backend)?;
        }
        Ok(())
    }
}

/// Control-backed M and auxiliary members use the hosted recorder's draw stream.
pub(crate) struct ProductRounds {
    image: RecordImage,
    buffers: RecordBuffers,
    draws: DeviceTable<F128>,
    reply: DeviceTable<F128>,
    steps: Vec<(usize, Op, RecordStep)>,
    bound: usize,
}

impl ProductRounds {
    pub(crate) fn new(
        image: RecordImage,
        buffers: RecordBuffers,
        draws: DeviceTable<F128>,
        reply: DeviceTable<F128>,
    ) -> Result<Self, ScheduleError> {
        let invalid = || ScheduleError::at(0, Failure::TableShape);
        if draws.len() != image.rounds() + 1
            || reply.len() != DEGREE + 1
            || image.outputs().len() != reply.len()
            || image.degrees().iter().any(|&d| d != DEGREE)
        {
            return Err(invalid());
        }
        let schedule = standalone_schedule(image.degrees(), reply.len())?;
        let plan = RecordPlan::new(&schedule, &image)?;
        let steps = plan
            .steps()
            .iter()
            .map(|&(index, step)| {
                let op = *schedule.ops().get(index).ok_or_else(invalid)?;
                Ok((index, op, step))
            })
            .collect::<Result<_, ScheduleError>>()?;
        let mut product = Self {
            image,
            buffers,
            draws,
            reply,
            steps,
            bound: 0,
        };
        if product.num_rounds() == 0 {
            product.submit(None)?;
        }
        Ok(product)
    }

    fn submit(&mut self, bind: Option<F128>) -> Result<(), ScheduleError> {
        let round = self.bound;
        if round > self.num_rounds() || bind.is_some() != (round != 0) {
            return Err(ScheduleError::at(round, Failure::TableShape));
        }
        let ctx = &self.draws.ctx;
        ctx.write_host_at(&self.draws, round, &[bind.unwrap_or_else(F128::one)])?;
        self.bound += 1;
        let regions = self.buffers.regions();
        let core = RecordCore::for_batch(&self.image, regions)?;
        let inputs = regions.all().into_iter().chain([&self.draws, &self.reply]);
        let end = if round == self.num_rounds() {
            self.steps.len()
        } else {
            round + 1
        };
        for &(index, op, local) in &self.steps[round..end] {
            let offset = match local {
                RecordStep::Round { .. } => 0,
                RecordStep::Terminal { first, .. } => first,
            };
            let mut failure = None;
            ctx.launch("cuda.outer.product", inputs.clone(), |stream| {
                let step = Step {
                    index,
                    op,
                    draws: &self.draws,
                    bound: self.bound,
                    destination: self
                        .reply
                        .device_mut()
                        .wrapping_byte_add(offset * size_of::<F128>()),
                    stream,
                };
                match core.emit(&step, &RecordCuda, local) {
                    Ok((status, _)) => status,
                    Err(kind) => {
                        failure = Some(ScheduleError::at(index, kind));
                        0
                    }
                }
            })?;
            if let Some(error) = failure {
                return Err(error);
            }
        }
        Ok(())
    }
}

impl ProveRounds<F128> for ProductRounds {
    fn num_rounds(&self) -> usize {
        self.image.rounds()
    }

    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        _: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        if round != self.bound || round >= self.num_rounds() {
            return Err(SumcheckError::backend(ScheduleError::at(
                round,
                Failure::TableShape,
            )));
        }
        self.submit(bind).map_err(SumcheckError::backend)?;
        let values = self.reply.to_host().map_err(SumcheckError::backend)?;
        let coefficients = values
            .try_into()
            .map_err(|_| SumcheckError::backend(ScheduleError::at(round, Failure::TableShape)))?;
        Ok(polynomial(coefficients))
    }

    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        if self.bound != self.num_rounds() {
            return Err(SumcheckError::backend(ScheduleError::at(
                self.bound,
                Failure::TableShape,
            )));
        }
        self.submit(Some(bind)).map_err(SumcheckError::backend)
    }
}

impl HostedProver for ProductRounds {
    fn degrees(&self) -> &[usize] {
        self.image.degrees()
    }

    fn input_claim(&self) -> F128 {
        F128::default()
    }

    fn absorbs_input(&self) -> bool {
        false
    }

    fn output_claims(&self) -> Result<Vec<F128>, SumcheckError<F128>> {
        if self.bound != self.draws.len() {
            return Err(SumcheckError::backend(ScheduleError::at(
                self.bound,
                Failure::TableShape,
            )));
        }
        self.reply.to_host().map_err(SumcheckError::backend)
    }
}

struct LaneStep<'a, S> {
    index: usize,
    op: Op,
    projection: &'a S,
}

impl<T, S: Slots<T>> Slots<T> for LaneStep<'_, S> {
    fn index(&self) -> usize {
        self.index
    }
    fn op(&self) -> Op {
        self.op
    }
    fn draw(&self, index: usize) -> Result<*const c_void, Failure> {
        self.projection.draw(index)
    }
    fn input(&self, table: T) -> Result<*const c_void, Failure> {
        self.projection.input(table)
    }
    fn destination(&self) -> (*mut c_void, Handle) {
        self.projection.destination()
    }
}

impl FoldedOuter<'_, FoldedOuterRows<'_>> {
    pub(crate) fn member(&self) -> BoundMember<'_> {
        let plan = self.core.plan;
        BoundMember {
            inputs: self.inputs.clone(),
            emit: Box::new(move |projection, local| match local {
                LocalStep::Round(round) => {
                    let (index, _) = *plan.steps().get(round).ok_or(Failure::TableShape)?;
                    let op = *plan.ops.get(round).ok_or(Failure::TableShape)?;
                    self.core.enqueue(
                        LaneStep {
                            index,
                            op,
                            projection,
                        },
                        &Cuda,
                        |step| self.rows.core.enqueue(&step, &Cuda),
                    )
                }
                LocalStep::Outputs { first, len } if first + len <= OUTPUTS => {
                    self.core
                        .terminal(projection, &Cuda, first, len, self.core.tables.tau.len())
                }
                LocalStep::Outputs { .. } => Err(Failure::TableShape),
            }),
        }
    }
}
