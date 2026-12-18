use super::{failure, KeccakProverError};
use binary_jolt_arith::{keccak::KeccakPartition, records::KeccakRecord, BitLinearMap};
use binary_jolt_keccak::{Error as ReductionError, ProveError};
use binary_jolt_kernels::memory::ports::{RamPortEvents, RamPortId, RamPortWord};
use binary_jolt_verifier::points::{eq_index, equality_table};
use binary_jolt_verifier::stages::link::binary::descriptor::KeccakRecordShape;
use binary_jolt_verifier::stages::link::keccak_port::KeccakPortRecord;
use binary_jolt_verifier::stages::memory::read::RamPortPlan;
use jolt_field::{Accumulator, F128Accumulator, One, Zero, F128};
use rayon::prelude::*;
use std::borrow::Cow;

fn read_words(
    partition: KeccakPartition,
    index: usize,
    record: &KeccakPortRecord,
    events: &[RamPortWord],
    writer: usize,
    output: &mut [u64],
) -> Result<[u64; 25], KeccakProverError> {
    let family = RamPortPlan::keccak_family(partition);
    let [first, second] = partition.flavours();
    let call = match record.flags {
        [true, false] => first,
        [false, true] => second,
        _ => return Err(failure("Keccak live record must select one flavour").into()),
    };
    let mut words = [[None; 25]; 3];
    for event in events
        .iter()
        .filter(|event| (event.id.family, event.id.record) == (family, index))
    {
        let entry = words
            .get_mut(event.id.port)
            .and_then(|port| port.get_mut(event.id.lane))
            .ok_or_else(|| failure("Keccak RAM occurrence outside the ABI"))?;
        *entry = Some(event.access);
    }
    let get = |port, lane| {
        words
            .get(port)
            .and_then(|words: &[_; 25]| words.get(lane))
            .copied()
            .flatten()
            .ok_or_else(|| {
                failure(format!(
                    "missing Keccak RAM occurrence {:?}",
                    RamPortId {
                        family,
                        record: index,
                        port,
                        lane,
                    }
                ))
            })
    };
    let input = KeccakRecord::input(call, |port, lane| {
        get(port, lane)?
            .old()
            .ok_or_else(|| failure("Keccak RamPre word missing"))
    })?;
    for (lane, (word, &committed)) in output.iter_mut().zip(&record.increment).enumerate() {
        let access = get(writer, lane)?;
        let pre = access
            .old()
            .ok_or_else(|| failure("Keccak write is missing RamPre"))?;
        let delta = access
            .delta()
            .filter(|&delta| delta == committed)
            .ok_or_else(|| failure("Keccak RAM delta differs from the committed delta"))?;
        *word = pre ^ delta;
    }
    Ok(std::array::from_fn(|lane| input[lane]))
}

pub(crate) struct RecordEvaluations<'a> {
    records: &'a [KeccakPortRecord],
    pub(super) inputs: Vec<[u64; 25]>,
    ram_output: Vec<F128>,
    point: &'a [F128],
    weights: Vec<F128>,
}

impl<'a> RecordEvaluations<'a> {
    pub(super) fn new(
        records: &'a [KeccakPortRecord],
        inputs: Vec<[u64; 25]>,
        point: &'a [F128],
    ) -> Result<Self, KeccakProverError> {
        if inputs.len() > records.len()
            || records.len() > 1usize.checked_shl(point.len() as u32).unwrap_or(0)
        {
            return Err(failure("Keccak record table and point dimensions").into());
        }
        let weights = if inputs.is_empty() {
            Vec::new()
        } else {
            equality_table(point)?
        };
        Ok(Self {
            records: &records[..inputs.len()],
            inputs,
            ram_output: Vec::new(),
            point,
            weights,
        })
    }

    pub(super) fn read(
        partition: KeccakPartition,
        records: &'a [KeccakPortRecord],
        events: &RamPortEvents,
        point: &'a [F128],
    ) -> Result<Self, KeccakProverError> {
        let live = records
            .iter()
            .rposition(|record| record.flags.iter().any(|&flag| flag))
            .map_or(0, |last| last + 1);
        let (writer, abi) = partition
            .writer()
            .ok_or_else(|| failure("Keccak writer missing"))?;
        let mut inputs = Vec::new();
        inputs
            .try_reserve_exact(live)
            .map_err(|_| ReductionError::Prove(ProveError::Memory))?;
        inputs.resize(live, [0; 25]);
        let mut table = Self::new(records, inputs, point)?;
        let zero = || [F128Accumulator::default(); 25];
        let ram_output = table
            .inputs
            .par_iter_mut()
            .zip(&records[..live])
            .zip(&table.weights[..live])
            .with_min_len(256)
            .enumerate()
            .try_fold(zero, |mut lanes, (index, ((input, record), &weight))| {
                let mut output = [0; 25];
                *input = read_words(
                    partition,
                    index,
                    record,
                    events.at(record.cycle),
                    writer,
                    &mut output[..abi.words],
                )?;
                for (value, word) in lanes[..abi.words].iter_mut().zip(output) {
                    value.fmadd_word(weight, word);
                }
                Ok::<_, KeccakProverError>(lanes)
            })
            .try_reduce(zero, |left, right| Ok(merge_output(left, &right)))?;
        table.ram_output = ram_output
            .into_iter()
            .take(abi.words)
            .map(Accumulator::reduce)
            .collect();
        Ok(table)
    }

    pub(super) fn extension(&self, point: &[F128]) -> Result<F128, KeccakProverError> {
        Ok(eq_index(&point[self.point.len()..], 0)?)
    }

    /// RAM supplies the written prefix even when the device evaluates all 25 lanes.
    pub(super) fn bind_ram_output(&self, lanes: &mut [F128; 25], extension: F128) {
        let missing = dead_weight(&self.weights, self.inputs.len());
        for ((lane, &value), word) in lanes
            .iter_mut()
            .zip(&self.ram_output)
            .zip(KeccakRecord::DEAD_OUTPUT)
        {
            let pad = F128::from_raw(u128::from(word));
            *lane = pad + extension * (value + missing * pad + pad);
        }
    }

    pub(super) fn output_lanes<'s>(
        &self,
        final_state: impl Fn(usize) -> Option<&'s [u64; 25]> + Sync,
    ) -> Result<[F128; 25], KeccakProverError> {
        let weights = &self.weights[..self.inputs.len()];
        let mut sum = [F128::zero(); 25];
        let written = self.ram_output.len();
        sum[..written].copy_from_slice(&self.ram_output);
        if written < sum.len() {
            let zero = || [F128Accumulator::default(); 25];
            let computed = weights
                .par_iter()
                .with_min_len(256)
                .enumerate()
                .try_fold(zero, |mut lanes, (i, &weight)| {
                    let state =
                        final_state(i).ok_or_else(|| failure("Keccak final state missing"))?;
                    for (lane, &word) in lanes.iter_mut().zip(state).skip(written) {
                        lane.fmadd_word(weight, word);
                    }
                    Ok::<_, KeccakProverError>(lanes)
                })
                .try_reduce(zero, |left, right| Ok(merge_output(left, &right)))?;
            sum = add(sum, computed.map(Accumulator::reduce));
        }
        let dead_weight = dead_weight(&self.weights, weights.len());
        for (lane, word) in sum.iter_mut().zip(KeccakRecord::DEAD_OUTPUT) {
            *lane += dead_weight.mul_word(word);
        }
        Ok(sum)
    }

    pub(super) fn flags(&self, point: &[F128]) -> Result<[F128; 2], KeccakProverError> {
        if self.inputs.is_empty() {
            return Ok([F128::zero(); 2]);
        }
        let weights = self.weights(point)?;
        let zero = || [F128::zero(); 2];
        Ok(self
            .records
            .par_iter()
            .zip(weights.as_ref())
            .with_min_len(256)
            .fold(zero, |mut flags, (record, &weight)| {
                for (value, flag) in flags.iter_mut().zip(record.flags) {
                    if flag {
                        *value += weight;
                    }
                }
                flags
            })
            .reduce(zero, add))
    }

    pub(super) fn boundary(
        &self,
        shape: &KeccakRecordShape,
        native_point: &[F128],
    ) -> Result<[F128; 2], KeccakProverError> {
        let (point, _) = shape.permute_boundary(native_point).map_err(failure)?;
        let bit_weights: [F128; 64] = equality_table(&point[..6])?
            .try_into()
            .map_err(|_| failure("boundary bit point must have 6 coordinates"))?;
        let lift = BitLinearMap::new(&bit_weights);
        let lanes = equality_table(&point[6..11])?;
        let weights = self.weights(&point[11..])?;
        let zero = || [[F128Accumulator::default(); 25]; 2];
        let records = &self.records[..self.inputs.len()];
        let lane_sums = records
            .par_iter()
            .zip(&self.inputs)
            .zip(&weights[..self.inputs.len()])
            .with_min_len(256)
            .fold(zero, |mut acc, ((record, native), &weight)| {
                let [input, checkpoint] = &mut acc;
                for lane in 0..25 {
                    let first = native[lane];
                    if first != 0 {
                        input[lane].fmadd(weight, lift.evaluate(first));
                    }
                    let second = record.s12[lane];
                    if second != 0 {
                        checkpoint[lane].fmadd(weight, lift.evaluate(second));
                    }
                }
                acc
            })
            .reduce(zero, |[mut l0, mut l1], [r0, r1]| {
                for i in 0..25 {
                    l0[i].merge(r0[i]);
                    l1[i].merge(r1[i]);
                }
                [l0, l1]
            });
        let mut sum = [F128::zero(); 2];
        for lane in 0..25 {
            let lw = lanes[lane];
            sum[0] += lw * lane_sums[0][lane].reduce();
            sum[1] += lw * lane_sums[1][lane].reduce();
        }
        let dead_weight = dead_weight(&weights, self.inputs.len());
        if !dead_weight.is_zero() {
            let dead: F128 = lanes
                .iter()
                .zip(KeccakRecord::DEAD.s12)
                .map(|(&lane, word)| lane * lift.evaluate(word))
                .sum();
            sum[1] += dead_weight * dead;
        }
        Ok(sum)
    }

    fn weights(&self, point: &[F128]) -> Result<Cow<'_, [F128]>, KeccakProverError> {
        if self.inputs.is_empty() || point == self.point {
            Ok(Cow::Borrowed(&self.weights))
        } else {
            Ok(Cow::Owned(equality_table(point)?))
        }
    }
}

fn dead_weight(weights: &[F128], live: usize) -> F128 {
    if live == 0 {
        F128::one()
    } else if live == weights.len() {
        F128::zero()
    } else {
        F128::one() + weights[..live].iter().copied().sum::<F128>()
    }
}

fn merge_output(
    mut left: [F128Accumulator; 25],
    right: &[F128Accumulator; 25],
) -> [F128Accumulator; 25] {
    for (left, &right) in left.iter_mut().zip(right) {
        left.merge(right);
    }
    left
}

fn add<const N: usize>(mut left: [F128; N], right: [F128; N]) -> [F128; N] {
    for (left, right) in left.iter_mut().zip(right) {
        *left += right;
    }
    left
}
