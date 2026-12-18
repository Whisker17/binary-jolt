#![expect(
    clippy::panic,
    clippy::unwrap_used,
    reason = "test helpers assert transcript grammar"
)]

use binary_jolt_transcript::ScriptedLaneInspection;
use binary_jolt_transcript::StockKeccakInspection;
use binary_jolt_verifier::commitment::{BitsGeometry, BitsOpening, FaceClaim};
use binary_jolt_verifier::grinding::GrindBits;
use binary_jolt_verifier::points::equality_table;
use binary_jolt_verifier::transcript::{recorded_fixture, RecordedTranscript};
use binary_jolt_verifier::whir::fold::{FoldForm, RoundRecord};
use binary_jolt_verifier::whir::merkle::Leaves;
use binary_jolt_verifier::whir::params::{LevelKind, Queries, Schedule};
use jolt_field::{One, Zero, F128};
use jolt_transcript::{protocol_tag, session_id, FieldTranscript, TranscriptEvent};
use rayon::ThreadPoolBuilder;
use std::ops::Range;
use std::sync::Arc;

pub(crate) fn assert_stock_replay(label: &[u8], transcript: &Recorded) {
    let mut stock = StockKeccakInspection::new(session_id().as_bytes());
    stock.absorb(&protocol_tag(label));
    for event in transcript.events() {
        match event {
            Call::Absorb(bytes) => stock.absorb(bytes),
            Call::Squeeze(len) => stock.squeeze(&mut vec![0; *len]),
            Call::Challenges(values) => {
                let mut bytes = vec![0; values.len() * 16];
                stock.squeeze(&mut bytes);
                let expected: Vec<_> = values
                    .iter()
                    .flat_map(|value| value.to_raw().to_le_bytes())
                    .collect();
                assert_eq!(bytes, expected);
            }
        }
    }
    assert_eq!(stock.inspect(), transcript.state());
}

pub(crate) type Recorded = RecordedTranscript;
pub(crate) type Call = TranscriptEvent<F128>;

pub(crate) trait RecordedExt: Sized {
    fn new(label: &'static [u8]) -> Self;
    fn replay(label: &'static [u8], calls: &[Call]) -> Self;
    fn element(&self, at: usize) -> F128;
    fn round_events(&self, schedule: &Schedule, bridge_draws: usize) -> Vec<RoundEvents>;
    fn round_points(&self, schedule: &Schedule, bridge_draws: usize) -> Vec<F128>;
}
impl RecordedExt for Recorded {
    fn new(label: &'static [u8]) -> Self {
        recorded_fixture(label)
    }
    fn replay(label: &'static [u8], calls: &[Call]) -> Self {
        let mut out = Self::new(label);
        replay_calls(&mut out, calls);
        out
    }
    fn element(&self, at: usize) -> F128 {
        let Call::Challenges(values) = &self.events()[at] else {
            panic!("element requires a challenge")
        };
        assert_eq!(values.len(), 1);
        values[0]
    }
    fn round_events(&self, schedule: &Schedule, bridge_draws: usize) -> Vec<RoundEvents> {
        let mut at = 2 * usize::from(schedule.parameters().bridge_grind_bits.is_some())
            + bridge_draws
            + usize::from(schedule.commit_samples() != 0);
        let mut rounds = Vec::new();
        for (index, level) in schedule.levels().iter().enumerate() {
            let johnson = level.kind == LevelKind::Johnson;
            if index != 0 {
                at += 2 * usize::from(schedule.levels()[index - 1].next_batch_grind_bits.is_some())
                    + 1
                    + usize::from(johnson);
            }
            for &bits in &level.fold_grind_bits {
                let round = RoundEvents::read(self.events(), at, level.kind.fold_form(), bits);
                at = round.challenges.end;
                rounds.push(round);
            }
            at += 1 + usize::from(johnson && level.k != 0);
            if index + 1 < schedule.levels().len() {
                let samples = schedule.samples_after(index);
                at += samples + usize::from(samples != 0);
            }
            at += 2 * usize::from(level.grind_bits.is_some());
            if let Queries::Count(count) = level.queries {
                at += count.div_ceil(4) as usize;
            }
        }
        for &bits in &schedule.parameters().closing_grind_bits {
            let round = RoundEvents::read(self.events(), at, FoldForm::Scalar, bits);
            at = round.challenges.end;
            rounds.push(round);
        }
        assert_eq!(at, self.events().len());
        rounds
    }
    fn round_points(&self, schedule: &Schedule, bridge_draws: usize) -> Vec<F128> {
        self.round_events(schedule, bridge_draws)
            .into_iter()
            .map(|round| self.element(round.challenges.start))
            .collect()
    }
}

pub(crate) struct RoundEvents {
    pub(crate) record: usize,
    pub(crate) challenges: Range<usize>,
}

impl RoundEvents {
    fn read(events: &[Call], record: usize, form: FoldForm, bits: Option<GrindBits>) -> Self {
        assert!(matches!(&events[record], Call::Absorb(bytes) if bytes.len() == 16 * form.slots()));
        let mut next = record + 1;
        if bits.is_some() {
            assert!(matches!(&events[next], Call::Absorb(bytes) if bytes.len() == 8));
            assert_eq!(events[next + 1], Call::Squeeze(8));
            next += 2;
        }
        let draws = if form == FoldForm::Affine { 2 } else { 1 };
        let challenges = next..next + draws;
        for index in challenges.clone() {
            assert!(matches!(&events[index], Call::Challenges(values) if values.len() == 1));
        }
        Self { record, challenges }
    }
}

/// Repeats recorded calls, drawing the challenges `transcript` itself produces.
pub(crate) fn replay_calls<T: FieldTranscript<F128>>(transcript: &mut T, calls: &[Call]) {
    for call in calls {
        match call {
            Call::Absorb(bytes) => {
                let words = bytes.as_chunks::<8>().0.iter();
                let words: Vec<_> = words.map(|word| u64::from_le_bytes(*word)).collect();
                transcript.append_values(&words);
            }
            Call::Squeeze(len) => {
                let () = transcript.squeeze(*len, |_| ());
            }
            Call::Challenges(values) => {
                let _ = transcript.challenge_vector(values.len()).unwrap();
            }
        }
    }
}

/// The challenges recorded in `calls`, in draw order.
pub(crate) fn challenge_tape<T: FromIterator<F128>>(calls: &[Call]) -> T {
    calls
        .iter()
        .filter_map(|call| match call {
            Call::Challenges(values) => Some(values.iter().copied()),
            Call::Absorb(_) | Call::Squeeze(_) => None,
        })
        .flatten()
        .collect()
}

/// Runs `work` on a pool of `threads` workers.
pub(crate) fn on_threads<R: Send>(threads: usize, work: impl FnOnce() -> R + Send) -> R {
    ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
        .install(work)
}

pub(crate) struct Words(pub(crate) u64);
impl Words {
    pub(crate) fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    pub(crate) fn element(&mut self) -> F128 {
        packed([self.next(), self.next()])
    }
    pub(crate) fn elements(&mut self, len: usize) -> Vec<F128> {
        (0..len).map(|_| self.element()).collect()
    }
    pub(crate) fn rows(&mut self, log_rows: usize) -> Arc<[[u64; 4]]> {
        (0..1usize << log_rows)
            .map(|_| std::array::from_fn(|_| self.next()))
            .collect()
    }
}

/// The 256 column values of `rows` at one row and column point.
pub(crate) struct Claim {
    pub(crate) row: Vec<F128>,
    pub(crate) column: Vec<F128>,
    pub(crate) values: Vec<F128>,
}
impl Claim {
    /// The honest claim over the first `2^row.len()` rows.
    pub(crate) fn new(rows: &[[u64; 4]], row: Vec<F128>, column: Vec<F128>) -> Self {
        let mut values = vec![F128::zero(); 256];
        for (weight, words) in equality_table(&row).unwrap().into_iter().zip(rows) {
            for (bit, value) in values.iter_mut().enumerate() {
                if words[bit / 64] >> (bit % 64) & 1 != 0 {
                    *value += weight;
                }
            }
        }
        Self {
            row,
            column,
            values,
        }
    }
    pub(crate) fn opening(&self) -> BitsOpening<'_> {
        BitsOpening {
            geometry: BitsGeometry {
                log_rows: self.row.len(),
            },
            column_point: &self.column,
            row_point: &self.row,
            columns: &self.values,
        }
    }
    pub(crate) fn face(&self) -> FaceClaim<'_> {
        FaceClaim {
            row_point: &self.row,
            column_point: &self.column,
            columns: &self.values,
        }
    }
}

/// The packed message: two field elements per row, low words first.
pub(crate) fn packed_rows(rows: &[[u64; 4]]) -> Vec<F128> {
    rows.iter()
        .flat_map(|row| [packed([row[0], row[1]]), packed([row[2], row[3]])])
        .collect()
}

pub(crate) fn packed(words: [u64; 2]) -> F128 {
    F128::from_raw(u128::from(words[0]) | (u128::from(words[1]) << 64))
}
pub(crate) fn eq_e(point: &[F128], index: usize) -> F128 {
    point
        .iter()
        .enumerate()
        .map(|(i, &q)| {
            if index >> i & 1 == 0 {
                F128::one() + q
            } else {
                q
            }
        })
        .product()
}
pub(crate) fn phi(value: F128, alpha: F128) -> F128 {
    let mut power = F128::one();
    let mut value_out = F128::zero();
    for h in 0..128 {
        if value.to_raw() >> h & 1 != 0 {
            value_out += power;
        }
        power *= alpha;
    }
    value_out
}

/// The same leaves with bit 0 of the first lane flipped.
pub(crate) fn flip_first_lane(leaves: &Leaves) -> Leaves {
    let mut lanes = leaves.lanes().to_vec();
    if let Some(lane) = lanes.first_mut() {
        *lane ^= 1;
    }
    Leaves::new(lanes, leaves.width()).unwrap_or_else(|| panic!("width is unchanged"))
}

/// Every copy of `rounds` with exactly one record field passed through `change`.
pub(crate) fn changed_records(
    rounds: &[RoundRecord],
    change: fn(F128) -> F128,
) -> Vec<Vec<RoundRecord>> {
    let mut copies = Vec::new();
    for (round, record) in rounds.iter().enumerate() {
        for field in 0..record.values().len() {
            let mut copy = rounds.to_vec();
            match &mut copy[round] {
                RoundRecord::Scalar(values) => values[field] = change(values[field]),
                RoundRecord::Affine(values) => values[field] = change(values[field]),
            }
            copies.push(copy);
        }
    }
    copies
}
