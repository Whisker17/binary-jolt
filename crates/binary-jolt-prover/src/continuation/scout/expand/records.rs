use std::mem;
use std::sync::mpsc::SyncSender;

use binary_jolt_arith::{integer::MOpcode, records::ExecutionRecords};
use binary_jolt_kernels::memory::ports::RamPortWord;
use binary_jolt_tracer::segment::{ColumnBuffers, SegmentData};

use crate::{
    continuation::{budget::RecordOffsets, ChunkingError},
    integer::{IntegerRecords, OPCODES},
};

const MAX_RECYCLE_SLAB_BYTES: usize = 512 << 20;

pub(super) struct SpareExpansion<D> {
    pub(super) columns: Option<ColumnBuffers<D>>,
    pub(super) port_starts: Vec<(usize, usize)>,
    pub(super) port_words: Vec<RamPortWord>,
    pub(super) precompile_records: Option<ExecutionRecords>,
}

pub(super) fn recycle_slab(mut slab: SegmentData, recycle: Option<&SyncSender<SegmentData>>) {
    if let Some(tx) = recycle {
        if slab.heap_bytes() <= MAX_RECYCLE_SLAB_BYTES {
            slab.clear_retaining_capacity();
            let _ = tx.try_send(slab);
        }
    }
}

pub(super) struct IntegerBuffers {
    integer_starts: [usize; OPCODES + 1],
    integer_cycles: Vec<u32>,
    integer_advice: Vec<u64>,
    m: [usize; OPCODES],
}

fn try_vec<T>(capacity: usize) -> Result<Vec<T>, ChunkingError> {
    let mut vec = Vec::new();
    vec.try_reserve_exact(capacity)
        .map_err(|_| ChunkingError::Dimension)?;
    Ok(vec)
}

fn try_zeroed_vec<T: Copy + Default>(len: usize) -> Result<Vec<T>, ChunkingError> {
    let mut vec = try_vec(len)?;
    vec.resize(len, T::default());
    Ok(vec)
}

impl IntegerBuffers {
    pub(super) fn new(lengths: &RecordOffsets) -> Result<Self, ChunkingError> {
        let mut integer_starts = [0_usize; OPCODES + 1];
        for (class, count) in lengths.m.into_iter().enumerate() {
            integer_starts[class + 1] = integer_starts[class]
                .checked_add(count)
                .ok_or(ChunkingError::Dimension)?;
        }
        let integer_count = integer_starts[OPCODES];
        Ok(Self {
            integer_starts,
            integer_cycles: try_zeroed_vec(integer_count)?,
            integer_advice: try_zeroed_vec(integer_count)?,
            m: lengths.m,
        })
    }

    pub(super) fn destinations(&mut self) -> IntegerDestinations<'_> {
        let mut cycles = self.integer_cycles.as_mut_slice();
        let mut advice = self.integer_advice.as_mut_slice();
        IntegerDestinations {
            m: self.m.map(|count| {
                let (cycle, rest) = mem::take(&mut cycles).split_at_mut(count);
                cycles = rest;
                let (words, rest) = mem::take(&mut advice).split_at_mut(count);
                advice = rest;
                IntegerSlots {
                    cycles: cycle,
                    advice: words,
                }
            }),
        }
    }

    pub(super) fn finish(self) -> IntegerRecords {
        IntegerRecords::from_bucketed(
            self.integer_starts,
            self.integer_cycles,
            self.integer_advice,
        )
    }

    pub(super) fn merge(
        totals: &RecordOffsets,
        parts: Vec<Self>,
    ) -> Result<IntegerRecords, ChunkingError> {
        let mut integer_starts = [0_usize; OPCODES + 1];
        for (class, count) in totals.m.into_iter().enumerate() {
            integer_starts[class + 1] = integer_starts[class]
                .checked_add(count)
                .ok_or(ChunkingError::Dimension)?;
        }
        let total = integer_starts[OPCODES];
        let mut integer_cycles = try_zeroed_vec(total)?;
        let mut integer_advice = try_zeroed_vec(total)?;
        for class in 0..OPCODES {
            let mut cursor = integer_starts[class];
            let end = integer_starts[class + 1];
            for part in &parts {
                let s = part.integer_starts[class];
                let e = part.integer_starts[class + 1];
                let len = e.checked_sub(s).ok_or(ChunkingError::Dimension)?;
                let next = cursor.checked_add(len).ok_or(ChunkingError::Dimension)?;
                if next > end {
                    return Err(ChunkingError::Dimension);
                }
                integer_cycles[cursor..next].copy_from_slice(&part.integer_cycles[s..e]);
                integer_advice[cursor..next].copy_from_slice(&part.integer_advice[s..e]);
                cursor = next;
            }
            if cursor != end {
                return Err(ChunkingError::Dimension);
            }
        }
        Ok(IntegerRecords::from_bucketed(
            integer_starts,
            integer_cycles,
            integer_advice,
        ))
    }
}

#[derive(Default)]
struct IntegerSlots<'a> {
    cycles: &'a mut [u32],
    advice: &'a mut [u64],
}

pub(super) struct IntegerDestinations<'a> {
    m: [IntegerSlots<'a>; OPCODES],
}

impl IntegerDestinations<'_> {
    pub(super) fn take(
        &mut self,
        start: &RecordOffsets,
        end: &RecordOffsets,
    ) -> Result<Self, ChunkingError> {
        let mut m: [IntegerSlots<'_>; OPCODES] = Default::default();
        for (((out, slots), start), end) in m.iter_mut().zip(&mut self.m).zip(start.m).zip(end.m) {
            let count = end.checked_sub(start).ok_or(ChunkingError::Dimension)?;
            out.cycles = take_slots(&mut slots.cycles, count)?;
            out.advice = take_slots(&mut slots.advice, count)?;
        }
        Ok(Self { m })
    }

    #[inline]
    pub(super) fn advice(
        &mut self,
        cycle: usize,
        opcode: MOpcode,
        word: u64,
    ) -> Result<(), ChunkingError> {
        let cycle = u32::try_from(cycle).map_err(|_| ChunkingError::Dimension)?;
        let slots = &mut self.m[opcode as usize];
        let (cycle_slot, cycles) = mem::take(&mut slots.cycles)
            .split_first_mut()
            .ok_or(ChunkingError::Dimension)?;
        let (advice_slot, advice) = mem::take(&mut slots.advice)
            .split_first_mut()
            .ok_or(ChunkingError::Dimension)?;
        *cycle_slot = cycle;
        *advice_slot = word;
        slots.cycles = cycles;
        slots.advice = advice;
        Ok(())
    }

    pub(super) fn finish(self) -> Result<(), ChunkingError> {
        if self
            .m
            .iter()
            .all(|slots| slots.cycles.is_empty() && slots.advice.is_empty())
        {
            Ok(())
        } else {
            Err(ChunkingError::Dimension)
        }
    }
}

pub(super) fn preallocate_task_records(
    start: &RecordOffsets,
    end: &RecordOffsets,
) -> Result<ExecutionRecords, ChunkingError> {
    let diff = |a: usize, b: usize| b.checked_sub(a).ok_or(ChunkingError::Dimension);
    Ok(ExecutionRecords {
        bigint: try_vec(diff(start.bigint, end.bigint)?)?,
        keccak: try_vec(diff(start.keccak, end.keccak)?)?,
        gf: try_vec(diff(start.gf, end.gf)?)?,
        carryless: try_vec(diff(start.carryless, end.carryless)?)?,
    })
}

pub(super) fn check_and_rebase_fragment(
    records: &mut ExecutionRecords,
    before: [usize; 4],
    start: &RecordOffsets,
    end: &RecordOffsets,
    first: usize,
) -> Result<(), ChunkingError> {
    fn rebase<T>(
        items: &mut [T],
        expected: Option<usize>,
        fix: impl Fn(&mut T) -> Option<()>,
    ) -> Result<(), ChunkingError> {
        if Some(items.len()) != expected {
            return Err(ChunkingError::Dimension);
        }
        for item in items {
            fix(item).ok_or(ChunkingError::Dimension)?;
        }
        Ok(())
    }

    rebase(
        &mut records.bigint[before[0]..],
        end.bigint.checked_sub(start.bigint),
        |record| {
            record.cycle = record.cycle.checked_sub(first)?;
            Some(())
        },
    )?;
    rebase(
        &mut records.keccak[before[1]..],
        end.keccak.checked_sub(start.keccak),
        |record| {
            record.cycle = record.cycle.checked_sub(first)?;
            Some(())
        },
    )?;
    rebase(
        &mut records.gf[before[2]..],
        end.gf.checked_sub(start.gf),
        |record| {
            record.cycle = record.cycle.checked_sub(first as u64)?;
            Some(())
        },
    )?;
    rebase(
        &mut records.carryless[before[3]..],
        end.carryless.checked_sub(start.carryless),
        |record| {
            record.cycle = record.cycle.checked_sub(first as u64)?;
            Some(())
        },
    )
}

fn merge_vec_reusing<T>(
    expected: usize,
    parts: &mut [ExecutionRecords],
    spare: Vec<T>,
    mut get: impl FnMut(&mut ExecutionRecords) -> &mut Vec<T>,
) -> Result<Vec<T>, ChunkingError> {
    let mut non_empty = None;
    let mut count = 0_usize;
    for (idx, part) in parts.iter_mut().enumerate() {
        if !get(part).is_empty() {
            non_empty = Some(idx);
            count += 1;
        }
    }
    let merged = match (count, non_empty) {
        (0, _) => {
            let mut out = spare;
            out.clear();
            out
        }
        (1, Some(idx)) => mem::take(get(&mut parts[idx])),
        _ => {
            let mut out = spare;
            out.clear();
            if out.capacity() < expected {
                out.try_reserve_exact(expected)
                    .map_err(|_| ChunkingError::Dimension)?;
            }
            for part in parts {
                out.append(get(part));
            }
            out
        }
    };
    if merged.len() != expected {
        return Err(ChunkingError::Dimension);
    }
    Ok(merged)
}

pub(super) fn merge_execution_records(
    totals: &RecordOffsets,
    parts: Vec<ExecutionRecords>,
) -> Result<ExecutionRecords, ChunkingError> {
    merge_execution_records_reusing(totals, parts, None)
}

pub(super) fn merge_execution_records_reusing(
    totals: &RecordOffsets,
    mut parts: Vec<ExecutionRecords>,
    spare: Option<ExecutionRecords>,
) -> Result<ExecutionRecords, ChunkingError> {
    let spare = spare.unwrap_or_default();
    Ok(ExecutionRecords {
        bigint: merge_vec_reusing(totals.bigint, &mut parts, spare.bigint, |p| &mut p.bigint)?,
        keccak: merge_vec_reusing(totals.keccak, &mut parts, spare.keccak, |p| &mut p.keccak)?,
        gf: merge_vec_reusing(totals.gf, &mut parts, spare.gf, |p| &mut p.gf)?,
        carryless: merge_vec_reusing(totals.carryless, &mut parts, spare.carryless, |p| {
            &mut p.carryless
        })?,
    })
}

type Slots<'a, T> = &'a mut [T];

fn take_slots<'a, T>(slots: &mut Slots<'a, T>, count: usize) -> Result<&'a mut [T], ChunkingError> {
    let (prefix, suffix) = mem::take(slots)
        .split_at_mut_checked(count)
        .ok_or(ChunkingError::Dimension)?;
    *slots = suffix;
    Ok(prefix)
}
