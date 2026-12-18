use std::{error::Error, vec::IntoIter};

use binary_jolt_cuda::schedule::{Dense, SchedulePlan};
use binary_jolt_cuda::{Device, DeviceTable, ProofContext, Shape, TableId};
use binary_jolt_transcript::schedule::{
    run_host, BatchClaim, EndState, Error as ScheduleError, Failure, Op, OpSink, ProducerInputs,
    RoundEncoding, RoundForm, RoundMessage, Schedule, ValueRange, Values,
};
use binary_jolt_transcript::LaneKeccak;
use jolt_field::F128;
use jolt_transcript::ProverState;

pub const INPUT: ValueRange = ValueRange { start: 0, len: 1 };

pub const CLAIM: BatchClaim = BatchClaim {
    inputs: INPUT,
    coefficients: ValueRange { start: 1, len: 1 },
};

pub fn draw(start: u32, len: u32) -> Op {
    Op::Squeeze {
        into: ValueRange { start, len },
    }
}

pub fn batch_values(claim: F128, slots: u32) -> Values {
    Values::new(
        [Some(claim), Some(F128::from_raw(1))]
            .into_iter()
            .chain((0..slots).map(|_| None)),
        vec![],
    )
}

pub fn schedule(
    (fields, digests, nonces): (u32, u32, u32),
    claim: Option<BatchClaim>,
    ops: impl IntoIterator<Item = Op>,
) -> Result<Schedule, ScheduleError> {
    let mut builder = Schedule::builder(fields, digests, nonces);
    for op in ops {
        builder.push(op)?;
    }
    builder.build(claim)
}

pub fn plain_round(round: u32, degree: usize) -> Op {
    Op::AbsorbRound {
        round,
        form: RoundForm::Plain { degree },
        encoding: RoundEncoding::Private,
    }
}

pub fn dense_ops(rounds: u32, tail: impl Fn(u32) -> [Option<Op>; 2]) -> impl Iterator<Item = Op> {
    (0..rounds).flat_map(move |round| {
        let [first, second] = tail(round);
        [Some(plain_round(round, 2)), first, second]
            .into_iter()
            .flatten()
    })
}

pub fn dense_schedule(
    rounds: u32,
    prefix: Option<Op>,
    grind: Option<u32>,
) -> Result<Schedule, ScheduleError> {
    schedule(
        (rounds + 2, 0, rounds * u32::from(grind.is_some())),
        Some(CLAIM),
        prefix.into_iter().chain(dense_ops(rounds, |round| {
            [
                grind.map(|bits| Op::Grind { bits, nonce: round }),
                Some(draw(round + 2, 1)),
            ]
        })),
    )
}

pub struct DenseFixture {
    pub plan: SchedulePlan,
    pub ctx: ProofContext,
    left: DeviceTable<F128>,
    right: DeviceTable<F128>,
    halves: [TableId<F128>; 4],
}

impl DenseFixture {
    pub fn new(
        schedule: Schedule,
        rounds: u32,
        left: &[F128],
        right: &[F128],
    ) -> Result<Self, Box<dyn Error>> {
        let mut shape = Shape::new(rounds, 1, Vec::new());
        let entries = left.len();
        let half = entries.div_ceil(2);
        let quarter = entries.div_ceil(4);
        let [left_id, right_id, a, b, c, d] =
            [entries, entries, half, half, quarter, quarter].map(|len| shape.table(len, 0..=0));
        let halves = [a?, b?, c?, d?];
        let plan = SchedulePlan::new(&mut shape, schedule)?;
        let ctx = Device::new(0, &shape)?.begin()?;
        let left = DeviceTable::from_host(&ctx, left_id?, left)?;
        let right = DeviceTable::from_host(&ctx, right_id?, right)?;
        Ok(Self {
            plan,
            ctx,
            left,
            right,
            halves,
        })
    }

    pub fn producer(&self) -> Dense<'_> {
        Dense {
            left: &self.left,
            right: &self.right,
            halves: self.halves,
        }
    }
}

#[derive(Default)]
pub struct Messages(pub IntoIter<RoundMessage>);

impl OpSink for Messages {
    fn round_message(&mut self, _: u32, _: ProducerInputs<'_>) -> Result<RoundMessage, Failure> {
        self.0.next().ok_or(Failure::Sink)
    }
}

#[expect(
    clippy::unwrap_used,
    reason = "the empty schedule must accept the test transcript"
)]
pub fn snapshot(transcript: &mut ProverState<LaneKeccak>) -> EndState {
    let schedule = schedule((0, 0, 0), None, []).unwrap();
    run_host(
        &schedule,
        transcript,
        &mut Values::new([], vec![]),
        &mut Messages::default(),
    )
    .unwrap()
    .end_state
}
