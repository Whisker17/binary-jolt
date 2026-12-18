//! The BitZ M witness producer for the uniform record layout of
//! `docs/book/src/protocol/bitz.md`.
//!
//! [`IntegerRecords::new`] turns the RV64M calls of a replayed trace into
//! retained advice, grouped by opcode class: per record only the cycle and
//! the committed advice word `W`. The virtual source words A, B and O are never
//! stored. [`IntegerRecords::gather_records`] and
//! [`IntegerRecords::gather_views`] read them from the trace on demand, and
//! return every index past a class's live count as its public dummy (section
//! 3.4) without materializing the padded block.
//!
//! The constructor stably groups the producer's retained advice by opcode.
//! The cycle producer is the only encoder; every virtual word and flag is
//! read from the native trace when a consumer gathers a record.

use std::mem;
use std::ops::Range;
use std::sync::Arc;

use binary_jolt_arith::family::pointer::{Pointer, PointerError};
use binary_jolt_arith::integer::{MOpcode, Record};
use binary_jolt_verifier::statement::LOG_T_MAX;
use rayon::prelude::*;
use thiserror::Error;

use crate::plane::{BinaryJoltWitness, CycleReader, DigitWord};

/// Number of M opcode classes; bucket `c` holds `MOpcode::ALL[c]`.
pub const OPCODES: usize = MOpcode::ALL.len();

/// Records per parallel task.
const CHUNK_RECORDS: usize = 1 << 10;

/// A call list or trace from which no integer record can be produced.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum IntegerWitnessError {
    #[error("the witness has no unconsumed BitZ integer records")]
    MissingRecords,
    #[error("producer cycles must be strictly increasing")]
    Order,
    #[error("cycle {cycle} is not below 2^{LOG_T_MAX}")]
    Cycle { cycle: u64 },
    #[error(transparent)]
    Pointer(#[from] PointerError),
    #[error("the trace has no source words at cycle {cycle}")]
    Trace { cycle: usize },
    #[error("a view buffer of {len} values does not hold whole records of {views} views")]
    ViewBuffer { len: usize, views: usize },
}

/// The live M records of one trace, grouped by opcode class, each class laid
/// out as an aligned block. Within a class, records are in cycle order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IntegerRecords {
    /// Bucket `c` is `starts[c]..starts[c + 1]`.
    starts: [usize; OPCODES + 1],
    /// Each record's cycle `σ_i`: the map back to the trace that the pointer
    /// and the bridge's pushed weights read.
    cycles: Vec<u32>,
    advice: Vec<u64>,
}

impl IntegerRecords {
    /// Transfers the shared canonical buckets out of the witness without
    /// regrouping. Other witness clones retain the same allocation.
    pub fn from_witness(witness: &mut BinaryJoltWitness) -> Result<Arc<Self>, IntegerWitnessError> {
        witness
            .take_integer_records()
            .ok_or(IntegerWitnessError::MissingRecords)
    }

    /// Groups the retained `(cycle, opcode, W)` output of the BitZ producer.
    /// Input cycles must be strictly increasing; no instruction is encoded here.
    #[tracing::instrument(skip_all, name = "bitz.record_classification", fields(records = produced.len()))]
    pub fn new(produced: &[(u64, MOpcode, u64)]) -> Result<Self, IntegerWitnessError> {
        let chunk_counts = produced
            .par_chunks(CHUNK_RECORDS)
            .enumerate()
            .map(|(index, chunk)| {
                let mut counts = [0; OPCODES];
                let mut previous = (index * CHUNK_RECORDS)
                    .checked_sub(1)
                    .and_then(|last| produced.get(last))
                    .map(|entry| entry.0);
                for &(cycle, op, _) in chunk {
                    if previous.is_some_and(|previous| previous >= cycle) {
                        return Err(IntegerWitnessError::Order);
                    }
                    previous = Some(cycle);
                    if cycle >> LOG_T_MAX != 0 {
                        return Err(IntegerWitnessError::Cycle { cycle });
                    }
                    counts[op as usize] += 1;
                }
                Ok(counts)
            })
            .collect::<Result<Vec<[usize; OPCODES]>, _>>()?;
        let mut starts = [0; OPCODES + 1];
        for c in 0..OPCODES {
            starts[c + 1] = starts[c] + chunk_counts.iter().map(|counts| counts[c]).sum::<usize>();
        }
        let mut cycles = vec![0; produced.len()];
        let mut advice = vec![0; produced.len()];
        let destinations = runs(&mut cycles, &chunk_counts)
            .into_par_iter()
            .zip(runs(&mut advice, &chunk_counts));
        produced
            .par_chunks(CHUNK_RECORDS)
            .zip(destinations)
            .for_each(|(chunk, (cycles, advice))| {
                let mut next = [0; OPCODES];
                for &(cycle, op, word) in chunk {
                    let c = op as usize;
                    cycles[c][next[c]] = cycle as u32;
                    advice[c][next[c]] = word;
                    next[c] += 1;
                }
            });
        Ok(Self::from_bucketed(starts, cycles, advice))
    }

    pub(crate) fn from_bucketed(
        starts: [usize; OPCODES + 1],
        cycles: Vec<u32>,
        advice: Vec<u64>,
    ) -> Self {
        Self {
            starts,
            cycles,
            advice,
        }
    }

    /// Live records of every class.
    pub fn len(&self) -> usize {
        self.cycles.len()
    }

    /// Whether the trace has no M record, so the record layout has no class.
    pub fn is_empty(&self) -> bool {
        self.cycles.is_empty()
    }

    /// Live records per class in catalog order: the `k_c` that rule P1
    /// takes, with `cap_c = 2^ceil(log2 k_c)`.
    pub fn counts(&self) -> [usize; OPCODES] {
        std::array::from_fn(|c| self.starts[c + 1] - self.starts[c])
    }

    fn bucket(&self, op: MOpcode) -> Range<usize> {
        let c = op as usize;
        self.starts[c]..self.starts[c + 1]
    }

    /// The cycles of class `op`'s live records, increasing.
    pub fn cycles(&self, op: MOpcode) -> &[u32] {
        &self.cycles[self.bucket(op)]
    }

    /// The advice words of class `op`'s live records, in the order of
    /// [`Self::cycles`].
    pub fn advice(&self, op: MOpcode) -> &[u64] {
        &self.advice[self.bucket(op)]
    }

    /// The cycles of all records, grouped by class in catalog order; record
    /// `i` of class `c` is entry `sum_(c' < c) k_c' + i`.
    pub fn all_cycles(&self) -> &[u32] {
        &self.cycles
    }

    /// The catalog records at indices `start..start + out.len()` of class
    /// `op`'s block: a live record reads A, B and O at its cycle
    /// from the trace and W from retained producer output; every index at or past
    /// the live count is the class's public dummy.
    pub fn gather_records<D: DigitWord>(
        &self,
        op: MOpcode,
        start: usize,
        reader: &CycleReader<'_, D>,
        out: &mut [Record],
    ) -> Result<(), IntegerWitnessError> {
        let gather = Gather::new(self, op, reader);
        for (index, record) in (start..).zip(out) {
            *record = gather.record(index)?;
        }
        Ok(())
    }

    /// The logical view values of class `op`'s records
    /// `start..start + records`, written record-major with
    /// `op.class().views().len()` values per record in view order. Each
    /// value packs the view's bit `b` at weight `2^b`, as
    /// [`binary_jolt_arith::integer::ViewKind::value`] defines it.
    pub fn gather_views<D: DigitWord>(
        &self,
        op: MOpcode,
        start: usize,
        reader: &CycleReader<'_, D>,
        out: &mut [u64],
    ) -> Result<(), IntegerWitnessError> {
        let class = op.class();
        let (views, width) = (class.views(), class.width());
        if !out.len().is_multiple_of(views.len()) {
            return Err(IntegerWitnessError::ViewBuffer {
                len: out.len(),
                views: views.len(),
            });
        }
        let gather = Gather::new(self, op, reader);
        for (index, values) in (start..).zip(out.chunks_exact_mut(views.len())) {
            let record = gather.record(index)?;
            for (value, view) in values.iter_mut().zip(views) {
                *value = view.kind.value(width, &record);
            }
        }
        Ok(())
    }

    /// The cycle pointer digits `σ_u` of every record,
    /// record-major in [`Self::all_cycles`] order with `d =
    /// pointer.widths().len()` digits per record, chunk 0 first. `pointer`
    /// carries rule P7's chunk count, which the planner chooses.
    pub fn pointer_digits(&self, pointer: &Pointer) -> Result<Vec<u16>, IntegerWitnessError> {
        let widths = pointer.widths();
        let chunks = widths.len();
        let mut digits = vec![0u16; self.len() * chunks];
        digits
            .par_chunks_mut(CHUNK_RECORDS * chunks)
            .zip(self.cycles.par_chunks(CHUNK_RECORDS))
            .try_for_each(|(digits, cycles)| {
                for (digits, &cycle) in digits.chunks_exact_mut(chunks).zip(cycles) {
                    for (slot, digit) in digits.iter_mut().zip(pointer.digit_iter(cycle.into())?) {
                        *slot = digit as u16;
                    }
                }
                Ok::<_, IntegerWitnessError>(())
            })?;
        Ok(digits)
    }
}

/// Splits a grouped buffer into each chunk's run of each bucket, bucket-major
/// and chunk-minor: the order in which the counting pass assigned positions.
fn runs<'a, T>(
    mut rest: &'a mut [T],
    chunk_counts: &[[usize; OPCODES]],
) -> Vec<[&'a mut [T]; OPCODES]> {
    let mut out: Vec<[&mut [T]; OPCODES]> = chunk_counts
        .iter()
        .map(|_| std::array::from_fn(|_| <&mut [T]>::default()))
        .collect();
    for c in 0..OPCODES {
        for (runs, counts) in out.iter_mut().zip(chunk_counts) {
            let (run, tail) = mem::take(&mut rest).split_at_mut(counts[c]);
            runs[c] = run;
            rest = tail;
        }
    }
    out
}

/// One class's on-demand source reads.
struct Gather<'a, 'r, D: DigitWord> {
    cycles: &'a [u32],
    advice: &'a [u64],
    dummy: Record,
    reader: &'a CycleReader<'r, D>,
}

impl<'a, 'r, D: DigitWord> Gather<'a, 'r, D> {
    fn new(records: &'a IntegerRecords, op: MOpcode, reader: &'a CycleReader<'r, D>) -> Self {
        Self {
            cycles: records.cycles(op),
            advice: records.advice(op),
            dummy: op.dummy(),
            reader,
        }
    }

    #[inline]
    fn record(&self, index: usize) -> Result<Record, IntegerWitnessError> {
        let (Some(&cycle), Some(&advice)) = (self.cycles.get(index), self.advice.get(index)) else {
            return Ok(self.dummy);
        };
        let cycle = cycle as usize;
        let parts = self
            .reader
            .parts(cycle)
            .map_err(|_| IntegerWitnessError::Trace { cycle })?;
        let base = parts.base;
        Ok(Record {
            rs1: base.rs1_value,
            rs2: base.rs2_value,
            rd: base.rd_write_value,
            advice,
            position: parts.sources.pos,
            zero_divisor: parts.sources.should_branch,
            overflow: parts.sources.jalr_low_bit,
            keys_differ: parts.sources.keys_differ,
        })
    }
}

#[cfg(all(test, feature = "test-utils"))]
mod tests;
