use super::{
    flag_bit, flag_value, key_word, linear_trials, record_flags, DIVISOR_SIGN_BIT, KEYS_DIFFER_BIT,
    ZERO_DIVISOR_BIT,
};
use crate::bitz::witness::source::{RecordReader, RECORD_TILE};
use binary_jolt_arith::integer::{Comparison, MOpcode, Record};
use binary_jolt_arith::BitLinearMap;
use binary_jolt_kernels::round::bind_pair;
use binary_jolt_verifier::bitz::sparse::{ComparisonCoefficients, SparseError};
use binary_jolt_verifier::points::equality_table;
use jolt_field::{Accumulator, F128Accumulator, One, Zero, F128};
use rayon::prelude::*;

type Endpoint = [F128; 8];
type Trials = [[F128; 5]; 8];
type Sums = [F128Accumulator; 5];

#[derive(Clone, Copy, Default)]
struct PackedEndpoint {
    keys: [F128; 3],
    position: u8,
    flags: u8,
}

struct EndpointLifts {
    bit: BitLinearMap<F128>,
    position: BitLinearMap<F128>,
    digits: [[F128; 8]; 2],
    flag_trials: [[F128; 5]; 4],
}

impl EndpointLifts {
    fn new(bit: &[F128], position: &[F128]) -> Result<Self, SparseError> {
        let table = |point: &[F128]| equality_table(point).map_err(|_| SparseError::Shape);
        let bit = table(bit)?.try_into().map_err(|_| SparseError::Shape)?;
        let lo = table(&position[..3])?
            .try_into()
            .map_err(|_| SparseError::Shape)?;
        let hi = table(&position[3..])?
            .try_into()
            .map_err(|_| SparseError::Shape)?;
        let position = table(position)?
            .try_into()
            .map_err(|_| SparseError::Shape)?;
        Ok(Self {
            bit: BitLinearMap::new(&bit),
            position: BitLinearMap::new(&position),
            digits: [lo, hi],
            flag_trials: std::array::from_fn(|pattern| {
                linear_trials([flag_value(pattern as u8, 0), flag_value(pattern as u8, 1)])
            }),
        })
    }

    #[inline]
    fn lift(&self, opcode: MOpcode, comparison: Comparison, record: Record) -> PackedEndpoint {
        let left = key_word(opcode, record, comparison.left);
        let right = key_word(opcode, record, comparison.right);
        PackedEndpoint {
            keys: [
                self.bit.evaluate(left),
                self.bit.evaluate(right),
                self.position.evaluate(right),
            ],
            position: record.position,
            flags: record_flags(opcode, record),
        }
    }

    #[inline]
    fn expand(&self, row: PackedEndpoint) -> Endpoint {
        let [left, right, right_k] = row.keys;
        let [lo, hi] = self.digit_values(row.position);
        [
            left,
            right,
            right_k,
            lo,
            hi,
            flag_value(row.flags, KEYS_DIFFER_BIT),
            flag_value(row.flags, ZERO_DIVISOR_BIT),
            flag_value(row.flags, DIVISOR_SIGN_BIT),
        ]
    }

    #[inline]
    fn digit_values(&self, position: u8) -> [F128; 2] {
        let position = usize::from(position);
        [self.digits[0][position & 7], self.digits[1][position >> 3]]
    }

    #[inline]
    fn trials(&self, low: PackedEndpoint, high: PackedEndpoint) -> Trials {
        let [lo0, lo1] = self.digit_values(low.position);
        let [hi0, hi1] = self.digit_values(high.position);
        let trial = |bit| {
            let pattern = flag_bit(low.flags, bit) | (flag_bit(high.flags, bit) << 1);
            self.flag_trials[usize::from(pattern)]
        };
        [
            linear_trials([low.keys[0], high.keys[0]]),
            linear_trials([low.keys[1], high.keys[1]]),
            linear_trials([low.keys[2], high.keys[2]]),
            linear_trials([lo0, hi0]),
            linear_trials([lo1, hi1]),
            trial(KEYS_DIFFER_BIT),
            trial(ZERO_DIVISOR_BIT),
            trial(DIVISOR_SIGN_BIT),
        ]
    }
}

#[inline]
fn bind_rows(low: Endpoint, high: Endpoint, point: F128) -> Endpoint {
    std::array::from_fn(|i| bind_pair(low[i], high[i], point))
}

#[derive(Clone, Copy)]
pub(super) struct Message<'a> {
    public: &'a ComparisonCoefficients,
    inner: &'a [F128],
    outer: &'a [F128],
}

impl<'a> Message<'a> {
    pub(super) fn new(
        public: &'a ComparisonCoefficients,
        (inner, outer): (&'a [F128], &'a [F128]),
    ) -> Self {
        Self {
            public,
            inner,
            outer,
        }
    }

    fn rows(&self) -> usize {
        2 * self.inner.len() * self.outer.len()
    }

    #[inline]
    fn add(&self, sums: &mut Sums, pair: usize, trials: &Trials) {
        let weight = if self.inner.len() == 1 {
            self.outer[pair]
        } else {
            self.inner[pair & (self.inner.len() - 1)]
                * self.outer[pair >> self.inner.len().trailing_zeros()]
        };
        for (trial, sum) in sums.iter_mut().enumerate() {
            let values = std::array::from_fn(|i| trials[i][trial]);
            sum.fmadd(weight, self.public.evaluate(F128::one(), &values));
        }
    }

    #[inline]
    fn add_dense(&self, sums: &mut Sums, pair: usize, low: Endpoint, high: Endpoint) {
        self.add(
            sums,
            pair,
            &std::array::from_fn(|i| linear_trials([low[i], high[i]])),
        );
    }
}

fn combine(a: [F128; 5], b: [F128; 5]) -> [F128; 5] {
    std::array::from_fn(|i| a[i] + b[i])
}

enum Bank {
    Unprepared,
    Packed(Vec<PackedEndpoint>),
    Dense(DenseRecords),
    Finished(Endpoint),
}

pub(super) struct RecordTail {
    opcode: MOpcode,
    log_capacity: usize,
    comparison: Comparison,
    lifts: EndpointLifts,
    dummy: PackedEndpoint,
    bank: Bank,
}

impl RecordTail {
    pub(super) fn new(
        opcode: MOpcode,
        log_capacity: usize,
        comparison: Comparison,
        bit: &[F128],
        position: &[F128],
    ) -> Result<Self, SparseError> {
        let lifts = EndpointLifts::new(bit, position)?;
        let dummy = lifts.lift(opcode, comparison, opcode.dummy());
        Ok(Self {
            opcode,
            log_capacity,
            comparison,
            lifts,
            dummy,
            bank: Bank::Unprepared,
        })
    }

    pub(super) fn dummy(&self) -> Endpoint {
        self.lifts.expand(self.dummy)
    }

    pub(super) fn run(
        &mut self,
        source: &RecordReader<'_>,
        message: Message<'_>,
        bind: Option<F128>,
    ) -> Result<([F128; 5], usize), SparseError> {
        let dummy = self.dummy();
        match (&mut self.bank, bind) {
            (Bank::Unprepared, None) => self.first(source, message),
            (Bank::Packed(packed), None) => {
                let sums = packed
                    .par_chunks(RECORD_TILE)
                    .enumerate()
                    .map(|(tile, rows)| {
                        let mut sums = Sums::default();
                        for (pair, row) in rows.chunks(2).enumerate() {
                            let high = row.get(1).copied().unwrap_or(self.dummy);
                            message.add(
                                &mut sums,
                                tile * (RECORD_TILE / 2) + pair,
                                &self.lifts.trials(row[0], high),
                            );
                        }
                        sums.map(Accumulator::reduce)
                    })
                    .reduce(|| [F128::zero(); 5], combine);
                Ok((sums, packed.len().div_ceil(2)))
            }
            (Bank::Packed(packed), Some(point)) => {
                let packed = std::mem::take(packed);
                let width = RECORD_TILE.min(message.rows());
                let live = packed.len().div_ceil(2);
                let mut rows = vec![[F128::zero(); 8]; live];
                let sums = rows
                    .par_chunks_mut(width)
                    .enumerate()
                    .map(|(tile, rows)| {
                        let mut sums = Sums::default();
                        let mut input = packed[tile * width * 2..].chunks(2);
                        for (pair, output) in rows.chunks_mut(2).enumerate() {
                            let mut folded = [dummy; 2];
                            for (value, out) in folded.iter_mut().zip(output) {
                                if let Some(children) = input.next() {
                                    let lo = self.lifts.expand(children[0]);
                                    let hi = self
                                        .lifts
                                        .expand(children.get(1).copied().unwrap_or(self.dummy));
                                    *value = bind_rows(lo, hi, point);
                                    *out = *value;
                                }
                            }
                            message.add_dense(
                                &mut sums,
                                tile * width / 2 + pair,
                                folded[0],
                                folded[1],
                            );
                        }
                        sums.map(Accumulator::reduce)
                    })
                    .reduce(|| [F128::zero(); 5], combine);
                self.bank = Bank::Dense(DenseRecords {
                    rows,
                    stride: width,
                    width,
                    live,
                });
                Ok((sums, live.div_ceil(2)))
            }
            (Bank::Dense(dense), None) => Ok(dense.evaluate(message, dummy)),
            (Bank::Dense(dense), Some(point)) => Ok(dense.advance(message, point, dummy)),
            _ => Err(SparseError::Shape),
        }
    }

    fn first(
        &mut self,
        source: &RecordReader<'_>,
        message: Message<'_>,
    ) -> Result<([F128; 5], usize), SparseError> {
        let _span = tracing::info_span!("bitz.sparse.comparison.endpoints", opcode = ?self.opcode)
            .entered();
        let mut packed = vec![PackedEndpoint::default(); source.live()];
        let sums = packed
            .par_chunks_mut(RECORD_TILE)
            .enumerate()
            .map(|(tile, packed)| {
                let start = tile * RECORD_TILE;
                let source = source
                    .tile(start, packed.len())
                    .map_err(|_| SparseError::Shape)?;
                let mut input = source.iter();
                let mut sums = Sums::default();
                for (pair, output) in packed.chunks_mut(2).enumerate() {
                    let mut lifted = [self.dummy; 2];
                    for ((value, out), (_, record)) in lifted.iter_mut().zip(output).zip(&mut input)
                    {
                        *value = self.lifts.lift(self.opcode, self.comparison, record);
                        *out = *value;
                    }
                    message.add(
                        &mut sums,
                        start / 2 + pair,
                        &self.lifts.trials(lifted[0], lifted[1]),
                    );
                }
                Ok::<_, SparseError>(sums.map(Accumulator::reduce))
            })
            .try_reduce(|| [F128::zero(); 5], |a, b| Ok(combine(a, b)))?;
        self.bank = Bank::Packed(packed);
        Ok((sums, source.live().div_ceil(2)))
    }

    pub(super) fn finish(&mut self, point: F128) -> Result<(), SparseError> {
        let dummy = self.dummy();
        let pair: [Endpoint; 2] = match &self.bank {
            Bank::Packed(rows) => std::array::from_fn(|i| {
                self.lifts
                    .expand(rows.get(i).copied().unwrap_or(self.dummy))
            }),
            Bank::Dense(DenseRecords { rows, live, .. }) => {
                std::array::from_fn(|i| if i < *live { rows[i] } else { dummy })
            }
            _ => return Err(SparseError::Shape),
        };
        self.bank = Bank::Finished(bind_rows(pair[0], pair[1], point));
        Ok(())
    }

    pub(super) fn endpoints(&self, source: &RecordReader<'_>) -> Result<Endpoint, SparseError> {
        match &self.bank {
            Bank::Finished(values) => Ok(*values),
            Bank::Unprepared if self.log_capacity == 0 => {
                let mut record = [self.opcode.dummy(); 1];
                if source.live() != 0 {
                    source
                        .fill(0, &mut record)
                        .map_err(|_| SparseError::Shape)?;
                }
                Ok(self
                    .lifts
                    .expand(self.lifts.lift(self.opcode, self.comparison, record[0])))
            }
            _ => Err(SparseError::Shape),
        }
    }
}

struct DenseRecords {
    rows: Vec<Endpoint>,
    // Each tile folds into its own prefix. When one row remains per tile, the
    // compacted prefixes become the contiguous input of the next tile level.
    stride: usize,
    width: usize,
    live: usize,
}

impl DenseRecords {
    fn evaluate(&self, message: Message<'_>, dummy: Endpoint) -> ([F128; 5], usize) {
        let sums = self
            .rows
            .par_chunks(self.stride)
            .enumerate()
            .map(|(tile, rows)| {
                let count = self.live.saturating_sub(tile * self.width).min(self.width);
                let mut sums = Sums::default();
                for (pair, row) in rows[..count].chunks(2).enumerate() {
                    message.add_dense(
                        &mut sums,
                        tile * self.width / 2 + pair,
                        row[0],
                        row.get(1).copied().unwrap_or(dummy),
                    );
                }
                sums.map(Accumulator::reduce)
            })
            .reduce(|| [F128::zero(); 5], combine);
        (sums, self.live.div_ceil(2))
    }

    fn advance(
        &mut self,
        message: Message<'_>,
        point: F128,
        dummy: Endpoint,
    ) -> ([F128; 5], usize) {
        let width = self.width;
        let live = self.live;
        if width == 2 {
            for tile in 0..live.div_ceil(2) {
                let start = tile * self.stride;
                let hi = if 2 * tile + 1 < live {
                    self.rows[start + 1]
                } else {
                    dummy
                };
                self.rows[tile] = bind_rows(self.rows[start], hi, point);
            }
            self.live = live.div_ceil(2);
            self.rows.truncate(self.live);
            self.width = message.rows().min(RECORD_TILE);
            self.stride = self.width;
            return self.evaluate(message, dummy);
        }
        self.width /= 2;
        self.live = live.div_ceil(2);
        let sums = self
            .rows
            .par_chunks_mut(self.stride)
            .enumerate()
            .map(|(tile, rows)| {
                let mut sums = Sums::default();
                let count = live.saturating_sub(tile * width).min(width);
                for pair in 0..count.div_ceil(4) {
                    let mut folded = [dummy; 2];
                    for (half, value) in folded.iter_mut().enumerate() {
                        let input = pair * 4 + half * 2;
                        if input < count {
                            let hi = if input + 1 < count {
                                rows[input + 1]
                            } else {
                                dummy
                            };
                            *value = bind_rows(rows[input], hi, point);
                            rows[pair * 2 + half] = *value;
                        }
                    }
                    message.add_dense(
                        &mut sums,
                        tile * self.width / 2 + pair,
                        folded[0],
                        folded[1],
                    );
                }
                sums.map(Accumulator::reduce)
            })
            .reduce(|| [F128::zero(); 5], combine);
        (sums, self.live.div_ceil(2))
    }
}
