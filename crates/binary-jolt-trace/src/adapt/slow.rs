use binary_jolt_arith::{Bytecode, BytecodeRow, CycleFacts, Variant};
use binary_jolt_isa::{SecondWord, SourceTraceRow};
use common::jolt_device::MemoryLayout;
use rayon::iter::{
    plumbing::{Consumer, Folder, Reducer, UnindexedConsumer},
    ParallelExtend, ParallelIterator,
};
use std::ops::Range;

use super::{is_call_row, Adapter, Execution, Pass, Reduction, TraceSizing};
use crate::AdapterError;

pub(crate) mod fused;

const CHUNK_ROWS: usize = 1 << 14;

/// Converts retained source rows into facts and records one event per fused
/// straddle. Second words must be in cycle order and present exactly on
/// straddling accesses.
pub fn adapt_with_second_words(
    bytecode: &Bytecode,
    image: &[(u64, u64)],
    memory_layout: &MemoryLayout,
    entry_pc: u64,
    rows: &[SourceTraceRow],
    second_words: &[SecondWord],
) -> Result<Execution, AdapterError> {
    let _ = TraceSizing::Single.padded_len(rows.len())?;
    if bytecode.configuration().port_calls() {
        super::reject_unrecorded_calls(bytecode, rows, 0)?;
    }
    validate_second_words(0..rows.len(), second_words)?;
    let mut adapter = SlowAdapter::new(
        bytecode,
        image,
        memory_layout.clone(),
        entry_pc,
        TraceSizing::Single,
    )?;
    adapter.convert(rows, second_words)?;
    let mut execution = adapter.finish()?;
    fused::events(
        bytecode,
        0,
        &execution.facts,
        rows,
        second_words,
        &mut execution.straddles,
    )?;
    Ok(execution)
}

pub(crate) struct SlowAdapter<'a> {
    pub(super) adapter: Adapter<'a>,
    pub(super) source_rows: usize,
    history: History,
    unaligned: u64,
}

impl<'a> SlowAdapter<'a> {
    pub(crate) fn new(
        bytecode: &'a Bytecode,
        image: &'a [(u64, u64)],
        memory_layout: MemoryLayout,
        entry_pc: u64,
        sizing: TraceSizing,
    ) -> Result<Self, AdapterError> {
        let mut adapter = Adapter::new(bytecode, image, memory_layout, entry_pc)?;
        adapter.sizing = sizing;
        Ok(Self {
            adapter,
            source_rows: 0,
            history: History::default(),
            unaligned: 0,
        })
    }

    pub(super) fn convert(
        &mut self,
        rows: &[SourceTraceRow],
        second_words: &[SecondWord],
    ) -> Result<(), AdapterError> {
        if self.adapter.error.is_none() {
            let _ = self.fact_capacity(rows.len())?;
        }
        self.convert_with_calls(rows, second_words, None::<&[NoCalls]>)
    }

    /// `convert`, where `calls` are the recorded memory calls in source order.
    /// A call row must pass its call's `check_row` and is lowered without
    /// straddle or alignment accounting. A call row outside every window is
    /// an error.
    pub(super) fn convert_with_calls<C: CallRows>(
        &mut self,
        rows: &[SourceTraceRow],
        second_words: &[SecondWord],
        calls: Option<&[C]>,
    ) -> Result<(), AdapterError> {
        let start = self.source_rows;
        self.source_rows = start
            .checked_add(rows.len())
            .ok_or(AdapterError::TraceTooLarge { rows: usize::MAX })?;
        if self.adapter.error.is_some() {
            return Ok(());
        }
        if let Err(error) = validate_second_words(start..self.source_rows, second_words) {
            self.adapter.error = Some((start, error));
            self.adapter.facts = Vec::new();
            return Ok(());
        }
        if rows.is_empty() {
            return Ok(());
        }
        let pass = &self.adapter.pass;
        let (unpadded, count) = self.fact_capacity(rows.len())?;
        let retained = self.adapter.facts.len() + rows.len();
        if self.adapter.facts.capacity() < retained {
            self.adapter
                .facts
                .try_reserve_exact(count - self.adapter.facts.len())
                .map_err(|_| AdapterError::Allocation { facts: count })?;
        }
        let mut reduction = SlowReduction::default();
        self.adapter.facts.par_extend(FactPass {
            pass,
            rows,
            source_start: start,
            initial_history: self.history,
            calls,
            second_words,
            reduction: &mut reduction,
        });
        self.adapter.rows = unpadded;
        self.adapter.max_index = self.adapter.max_index.max(reduction.base.max_index);
        if let Some(error) = reduction.base.error {
            self.adapter.error = Some(error);
            self.adapter.facts = Vec::new();
            return Ok(());
        }
        self.unaligned += reduction.unaligned as u64;
        for fact in self.adapter.facts.iter().rev().take(2).rev() {
            let mut fact = *fact;
            self.history.push(
                &pass.bytecode.rows()[fact.bytecode_index as usize],
                &mut fact,
            );
        }
        Ok(())
    }

    /// The absolute output end and the capacity of the fact buffer, which a
    /// streaming caller empties after delivery.
    pub(super) fn fact_capacity(&self, added: usize) -> Result<(usize, usize), AdapterError> {
        let rows = self
            .adapter
            .rows
            .checked_add(added)
            .ok_or(AdapterError::TraceTooLarge { rows: usize::MAX })?;
        let _ = self.adapter.sizing.padded_len(rows)?;
        let count = self
            .adapter
            .sizing
            .padded_len(self.adapter.facts.len() + added)?;
        Ok((rows, count))
    }

    pub(super) fn finish(self) -> Result<Execution, AdapterError> {
        if let Some((_, error)) = self.adapter.error {
            return Err(error);
        }
        let mut execution = self.adapter.into_execution()?;
        execution.unaligned_accesses = self.unaligned;
        Ok(execution)
    }
}

pub(super) fn validate_second_words(
    rows: Range<usize>,
    words: &[SecondWord],
) -> Result<(), AdapterError> {
    if words
        .iter()
        .any(|word| word.row < rows.start as u64 || word.row >= rows.end as u64)
        || words.windows(2).any(|pair| pair[0].row >= pair[1].row)
    {
        return Err(AdapterError::SecondWordOrder);
    }
    Ok(())
}

// The fused adapter carries delayed facts for router consumers.
#[derive(Clone, Copy, Default)]
struct History {
    address: u64,
    fall_through: [u64; 2],
}

impl History {
    fn push(&mut self, row: &BytecodeRow, fact: &mut CycleFacts) {
        let address = if row.variant.and_then(Variant::access).is_some() {
            fact.rs2_value.wrapping_add(row.imm)
        } else {
            0
        };
        self.advance(fact, address, row.fall_through_pc);
    }

    #[inline]
    fn advance(&mut self, fact: &mut CycleFacts, address: u64, fall_through_pc: u64) {
        fact.prev_address = self.address;
        fact.prev_ft2 = self.fall_through[0];
        self.address = address;
        self.fall_through = [self.fall_through[1], fall_through_pc];
    }
}

#[derive(Default)]
struct SlowReduction {
    base: Reduction,
    unaligned: usize,
}

impl SlowReduction {
    fn combine(self, other: Self) -> Self {
        Self {
            base: self.base.combine(other.base),
            unaligned: self.unaligned + other.unaligned,
        }
    }
}

/// A recorded memory call's source rows and the check of each one.
pub(super) trait CallRows: Sync {
    fn window(&self) -> Range<usize>;

    /// Checks the call's row at `cycle` of `rows`, which start at `source_start`.
    fn check_row(
        &self,
        bytecode: &Bytecode,
        rows: &[SourceTraceRow],
        source_start: usize,
        cycle: usize,
    ) -> Result<(), AdapterError>;
}

/// The call type of a conversion that has no recorded calls.
pub(super) enum NoCalls {}

impl CallRows for NoCalls {
    fn window(&self) -> Range<usize> {
        match *self {}
    }

    fn check_row(
        &self,
        _: &Bytecode,
        _: &[SourceTraceRow],
        _: usize,
        _: usize,
    ) -> Result<(), AdapterError> {
        match *self {}
    }
}

struct FactPass<'a, 'b, K> {
    pass: &'a Pass<'a>,
    rows: &'a [SourceTraceRow],
    source_start: usize,
    initial_history: History,
    calls: Option<&'a [K]>,
    reduction: &'b mut SlowReduction,
    second_words: &'a [SecondWord],
}

impl<K: CallRows> FactPass<'_, '_, K> {
    fn history(&self, start: usize) -> History {
        if start == self.source_start {
            return self.initial_history;
        }
        let mut history = self.initial_history;
        for cycle in start.saturating_sub(2).max(self.source_start)..start {
            if let Ok(mut fact) = self.pass.fact(cycle, &self.rows[cycle - self.source_start]) {
                history.push(
                    &self.pass.bytecode.rows()[fact.bytecode_index as usize],
                    &mut fact,
                );
            }
        }
        history
    }

    fn drive<C: Consumer<CycleFacts>>(
        &self,
        start: usize,
        rows: &[SourceTraceRow],
        consumer: C,
    ) -> (C::Result, SlowReduction) {
        if consumer.full() {
            return (consumer.into_folder().complete(), SlowReduction::default());
        }
        let chunks = rows.len().div_ceil(CHUNK_ROWS);
        if chunks > 1 {
            let middle = (chunks / 2) * CHUNK_ROWS;
            let (left, right) = rows.split_at(middle);
            let (left_consumer, right_consumer, reducer) = consumer.split_at(middle);
            let ((left, left_reduction), (right, right_reduction)) = rayon::join(
                || self.drive(start, left, left_consumer),
                || self.drive(start + middle, right, right_consumer),
            );
            return (
                reducer.reduce(left, right),
                left_reduction.combine(right_reduction),
            );
        }
        let mut history = self.history(start);
        let calls = self.calls.unwrap_or_default();
        let mut next_call = calls.partition_point(|call| call.window().end <= start);
        let second_words = self.second_words;
        let mut next_second = second_words.partition_point(|word| word.row < start as u64);
        let mut folder = consumer.into_folder();
        let mut reduction = SlowReduction::default();
        for (offset, source) in rows.iter().enumerate() {
            if folder.full() {
                break;
            }
            let cycle = start + offset;
            if calls
                .get(next_call)
                .is_some_and(|call| call.window().end <= cycle)
            {
                next_call += 1;
            }
            let call = calls
                .get(next_call)
                .filter(|call| call.window().start <= cycle);
            while second_words
                .get(next_second)
                .is_some_and(|word| word.row < cycle as u64)
            {
                next_second += 1;
            }
            let straddle = second_words
                .get(next_second)
                .is_some_and(|word| word.row == cycle as u64);
            let result = (|| {
                let (mut origin, normalized) = self.pass.fact_with_row(cycle, source)?;
                if normalized.access.is_none() && !normalized.call && call.is_none() {
                    if straddle {
                        return Err(AdapterError::SecondWord { cycle });
                    }
                    reduction.base.max_index = reduction.base.max_index.max(origin.ram_word_index);
                    history.advance(&mut origin, 0, normalized.fall_through_pc);
                    return Ok(origin);
                }
                let row = &self.pass.bytecode.rows()[origin.bytecode_index as usize];
                if let Some(call) = call {
                    call.check_row(self.pass.bytecode, self.rows, self.source_start, cycle)?;
                    reduction.base.max_index = reduction.base.max_index.max(origin.ram_word_index);
                    history.push(row, &mut origin);
                    return Ok(origin);
                }
                if self.calls.is_some() && is_call_row(row) {
                    return Err(super::call_row_error(row, cycle));
                }
                if row.variant.and_then(Variant::access).is_some_and(|access| {
                    !origin
                        .rs2_value
                        .wrapping_add(row.imm)
                        .is_multiple_of(u64::from(access.width))
                }) {
                    reduction.unaligned += 1;
                }
                self.fuse(cycle, row, origin, straddle, &mut history, &mut reduction)
            })();
            let fact = result.unwrap_or_else(|error| {
                if reduction.base.error.is_none() {
                    reduction.base.error = Some((cycle, error));
                }
                CycleFacts::default()
            });
            folder = folder.consume(fact);
        }
        (folder.complete(), reduction)
    }
}

impl<K: CallRows> ParallelIterator for FactPass<'_, '_, K> {
    type Item = CycleFacts;

    fn drive_unindexed<C: UnindexedConsumer<Self::Item>>(self, consumer: C) -> C::Result {
        let (result, reduction) = self.drive(self.source_start, self.rows, consumer);
        *self.reduction = reduction;
        result
    }

    fn opt_len(&self) -> Option<usize> {
        Some(self.rows.len())
    }
}
