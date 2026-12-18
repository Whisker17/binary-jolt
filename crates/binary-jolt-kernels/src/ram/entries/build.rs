use super::plan::{Cursors, Plan};
use super::{Columns, CycleEq, Entries};
use crate::memory::ports::RamPortEntry;
use crate::memory::MemoryTrace;
use crate::par::CycleChunks;
use crate::ram::ports::{port_reads, port_rows, port_writes};
use crate::ram::{RamError, RamOptions, RANGES, ZERO};
use jolt_field::F128;
use rayon::prelude::*;
use std::ops::Range;

/// An entry of the walk, or a change to the open run of zero-address cycles.
enum Event {
    PortRead {
        address: usize,
        weight: F128,
    },
    /// `run` starts a run of native zero-address cycles without writes.
    Native {
        address: usize,
        cycle: usize,
        store: bool,
        run: bool,
    },
    /// A later cycle of the open run, merged into its entry.
    Merge {
        cycle: usize,
    },
    PortWrite {
        address: usize,
        increment: F128,
    },
    /// The open run's entry is complete.
    Close,
}

/// The cycles of every range, in whole chunks; both construction passes walk
/// them in the same order, so the scatter fills exactly what the count reserved.
struct Walk<'a> {
    memory: &'a MemoryTrace,
    ports: &'a [RamPortEntry],
    chunk_len: usize,
    range_len: usize,
    ranges: usize,
}
impl Walk<'_> {
    fn cycles(&self, range: usize) -> Range<usize> {
        range * self.range_len..((range + 1) * self.range_len).min(self.memory.cycles())
    }

    /// A run of zero-address reads ends only at a write: the word at address
    /// zero cannot change before then, and a chunk boundary also closes it.
    /// Chunks with no occupied port rows take the zero-port loop directly.
    #[inline(always)]
    fn visit<const PORTS: bool>(&self, range: usize, mut event: impl FnMut(Event)) {
        let cycles = self.cycles(range);
        let mut remaining = if PORTS {
            &self.ports[self.ports.partition_point(|row| row.cycle < cycles.start)..]
        } else {
            &[]
        };
        let mut next_port = if PORTS {
            remaining.first().map_or(usize::MAX, |row| row.cycle)
        } else {
            usize::MAX
        };
        for chunk in cycles.step_by(self.chunk_len) {
            let chunk_end = chunk + self.chunk_len;
            let mut open = false;
            if !PORTS || next_port >= chunk_end {
                for cycle in chunk..chunk_end {
                    let address = self.memory.index(cycle);
                    let store = self.memory.register_store.store(cycle);
                    if address == 0 && !store {
                        if open {
                            event(Event::Merge { cycle });
                        } else {
                            open = true;
                            event(Event::Native {
                                address: 0,
                                cycle,
                                store: false,
                                run: true,
                            });
                        }
                    } else {
                        if store && open {
                            event(Event::Close);
                            open = false;
                        }
                        event(Event::Native {
                            address,
                            cycle,
                            store,
                            run: false,
                        });
                    }
                }
            } else {
                for cycle in chunk..chunk_end {
                    let address = self.memory.index(cycle);
                    let store = self.memory.register_store.store(cycle);
                    let ports = if cycle == next_port {
                        let rows = port_rows(&mut remaining, cycle);
                        next_port = remaining.first().map_or(usize::MAX, |row| row.cycle);
                        rows
                    } else {
                        &[]
                    };
                    let writes =
                        store || (!ports.is_empty() && ports.iter().any(|row| row.write.is_some()));
                    if writes && open {
                        event(Event::Close);
                        open = false;
                    }
                    if !ports.is_empty() {
                        for (address, weight) in port_reads(ports) {
                            event(Event::PortRead { address, weight });
                        }
                    }
                    let run = !writes && address == 0;
                    if run && open {
                        event(Event::Merge { cycle });
                        continue;
                    }
                    open |= run;
                    event(Event::Native {
                        address,
                        cycle,
                        store,
                        run,
                    });
                    if !ports.is_empty() {
                        for (address, increment) in port_writes(ports) {
                            event(Event::PortWrite { address, increment });
                        }
                    }
                }
            }
            if open {
                event(Event::Close);
            }
        }
    }
}

/// The first address bit above each phase, in phase order.
/// When `phase_bits == 12` and a later phase has 13 bits remaining, absorb the
/// trailing bit into that final phase so 25-bit RAM runs in two phases (`12 + 13`).
fn phase_shifts(bits: usize, phase_bits: usize) -> Vec<usize> {
    let mut shifts = vec![phase_bits.min(bits)];
    while let Some(&shift) = shifts.last().filter(|&&shift| shift < bits) {
        let rem = bits - shift;
        let width = if phase_bits == 12 && rem == 13 {
            13
        } else {
            phase_bits.min(rem)
        };
        shifts.push(shift + width);
    }
    shifts
}

impl Entries {
    #[inline(never)]
    pub(in crate::ram) fn new<const PORTS: bool>(
        memory: &MemoryTrace,
        inc: &[F128],
        eq: &CycleEq,
        options: RamOptions,
        protect: bool,
        ports: &[RamPortEntry],
    ) -> Result<Self, RamError> {
        let walk = Walk::new(memory, ports, &eq.geometry);
        let bits = memory.address_bits();
        let shifts = phase_shifts(bits, options.phase_bits);
        let first = walk.count::<PORTS>(shifts[0])?;
        let [entries, stores] = first.totals();
        if entries.saturating_sub(1) > u32::MAX as usize {
            return Err(RamError::EntryCount { entries });
        }
        let later = shifts.len() - 1;
        let mut columns = Columns::new(entries, stores, later);
        let mut sinks = columns.sinks(&first, later);
        let cursors: Vec<Vec<Cursors>> = sinks
            .par_chunks_mut(first.groups.len())
            .enumerate()
            .map(|(range, sinks)| {
                let mut later: Vec<_> = shifts[1..]
                    .iter()
                    .map(|&shift| Cursors {
                        shift,
                        counts: vec![[0, 0]; 1 << (bits - shift)],
                    })
                    .collect();
                let low = eq.low();
                let high = eq.high();
                let low_mask = low.len() - 1;
                let low_bits = eq.low_bits();
                let chunk_is_block = walk.chunk_len == low.len();
                let single_final_group = later.len() == 1 && later[0].counts.len() == 1;
                let mut run_cursor = 0usize;
                let mut run_hi = 0usize;
                let mut run_lo = ZERO;
                let mut run_acc = ZERO;
                if single_final_group {
                    let mut next_entry = 0_u32;
                    let mut next_store = 0_u32;
                    let mut high_val = ZERO;
                    let mut last_hi = usize::MAX;
                    walk.visit::<PORTS>(range, |event| match event {
                        Event::PortRead { address, weight } => {
                            sinks[first.slot(address >> first.shift)].push_single_final(
                                address,
                                weight,
                                None,
                                &mut next_entry,
                                &mut next_store,
                            );
                        }
                        Event::Native {
                            address,
                            cycle,
                            store,
                            run: starts,
                        } => {
                            let increment = store.then(|| inc[cycle]);
                            let sink = &mut sinks[first.slot(address >> first.shift)];
                            let hi = cycle >> low_bits;
                            if hi != last_hi {
                                last_hi = hi;
                                high_val = high[hi];
                            }
                            let weight = if starts {
                                run_cursor = sink.cursor;
                                run_hi = hi;
                                run_lo = low[cycle & low_mask];
                                run_acc = ZERO;
                                ZERO
                            } else {
                                low[cycle & low_mask] * high_val
                            };
                            sink.push_single_final(
                                address,
                                weight,
                                increment,
                                &mut next_entry,
                                &mut next_store,
                            );
                        }
                        Event::Merge { cycle } => {
                            if chunk_is_block {
                                run_lo += low[cycle & low_mask];
                            } else {
                                let hi = cycle >> low_bits;
                                if hi == run_hi {
                                    run_lo += low[cycle & low_mask];
                                } else {
                                    run_acc += run_lo * high[run_hi];
                                    run_hi = hi;
                                    run_lo = low[cycle & low_mask];
                                }
                            }
                        }
                        Event::PortWrite { address, increment } => {
                            sinks[first.slot(address >> first.shift)].push_single_final(
                                address,
                                ZERO,
                                Some(increment),
                                &mut next_entry,
                                &mut next_store,
                            );
                        }
                        Event::Close => {
                            sinks[first.slot(0)].weights[run_cursor] = if chunk_is_block {
                                run_lo * high_val
                            } else {
                                run_acc + run_lo * high[run_hi]
                            };
                        }
                    });
                    later[0].counts[0] = [next_entry, next_store];
                } else {
                    walk.visit::<PORTS>(range, |event| match event {
                        Event::PortRead { address, weight } => {
                            sinks[first.slot(address >> first.shift)]
                                .push(address, weight, None, &mut later);
                        }
                        Event::Native {
                            address,
                            cycle,
                            store,
                            run: starts,
                        } => {
                            let increment = store.then(|| inc[cycle]);
                            let sink = &mut sinks[first.slot(address >> first.shift)];
                            let weight = if starts {
                                run_cursor = sink.cursor;
                                run_hi = cycle >> low_bits;
                                run_lo = low[cycle & low_mask];
                                run_acc = ZERO;
                                ZERO
                            } else {
                                low[cycle & low_mask] * high[cycle >> low_bits]
                            };
                            sink.push(address, weight, increment, &mut later);
                        }
                        Event::Merge { cycle } => {
                            if chunk_is_block {
                                run_lo += low[cycle & low_mask];
                            } else {
                                let hi = cycle >> low_bits;
                                if hi == run_hi {
                                    run_lo += low[cycle & low_mask];
                                } else {
                                    run_acc += run_lo * high[run_hi];
                                    run_hi = hi;
                                    run_lo = low[cycle & low_mask];
                                }
                            }
                        }
                        Event::PortWrite { address, increment } => {
                            sinks[first.slot(address >> first.shift)].push(
                                address,
                                ZERO,
                                Some(increment),
                                &mut later,
                            );
                        }
                        Event::Close => {
                            sinks[first.slot(0)].weights[run_cursor] = if chunk_is_block {
                                run_lo * high[run_hi]
                            } else {
                                run_acc + run_lo * high[run_hi]
                            };
                        }
                    });
                }
                later
            })
            .collect();
        drop(sinks);
        let mut plans = Vec::with_capacity(shifts.len());
        plans.push(first);
        for (phase, &shift) in shifts[1..].iter().enumerate() {
            let counts: Vec<_> = cursors
                .iter()
                .flat_map(|later| later[phase].counts.iter().copied())
                .collect();
            plans.push(Plan::new(shift, walk.ranges, &counts));
        }
        let mut entries = Self {
            weights: columns.weights,
            addresses: columns.addresses,
            stores: columns.stores,
            increments: columns.increments,
            routes: columns.routes,
            store_routes: columns.store_routes,
            plans,
            protection: Vec::new(),
            spare: None,
        };
        if protect {
            entries.protection = entries.protected_words();
        }
        Ok(entries)
    }

    /// `Σ eq(r_cycle, j)·Inc[j]` over the stores to each word, in address
    /// order without zeros, from the entries of phase 0: a store's weight is
    /// `eq(r_cycle, j)` and a port write's is zero. Each group sums its words
    /// in a window and lists them in address order from the window's marks,
    /// so no pass sorts; a group with more than a worker's share of the
    /// stores sums each range in parallel and adds the windows.
    fn protected_words(&self) -> Vec<(u32, F128)> {
        let plan = &self.plans[0];
        let width = 1 << plan.shift;
        let busy = self.increments.len() / rayon::current_num_threads();
        let group_sums = |slot: usize, ranges: Range<usize>, sums: &mut WordSums| {
            for range in ranges {
                let (entries, stores) = plan.interval(slot, range);
                if stores.is_empty() {
                    continue;
                }
                let mut store = stores.start;
                for index in entries {
                    if self.stores[index] != 0 {
                        let weight = self.weights[index];
                        let inc = self.increments[store];
                        if weight != ZERO && inc != ZERO {
                            let word = self.addresses[index] as usize & (width - 1);
                            sums.add(word, weight * inc);
                        }
                        store += 1;
                    }
                }
            }
        };
        let parts: Vec<Vec<(u32, F128)>> = (plan.groups.par_iter().enumerate())
            .fold(
                || (Vec::new(), WordSums::new(width)),
                |(mut rows, mut sums), (slot, group)| {
                    if group.stores.is_empty() {
                        return (rows, sums);
                    }
                    let base = (group.number << plan.shift) as u32;
                    if group.stores.len() > busy {
                        let ranges = (0..plan.ranges()).into_par_iter();
                        let summed = ranges
                            .fold(
                                || WordSums::new(width),
                                |mut sums, range| {
                                    group_sums(slot, range..range + 1, &mut sums);
                                    sums
                                },
                            )
                            .reduce_with(WordSums::add_all);
                        if let Some(mut summed) = summed {
                            summed.drain(base, &mut rows);
                        }
                    } else {
                        group_sums(slot, 0..plan.ranges(), &mut sums);
                        sums.drain(base, &mut rows);
                    }
                    (rows, sums)
                },
            )
            .map(|(rows, _)| rows)
            .collect();
        parts.concat()
    }
}

/// One group's sums by word, with a mark per word summed since the last drain.
struct WordSums {
    sums: Vec<F128>,
    marks: Vec<u64>,
}
impl WordSums {
    fn new(width: usize) -> Self {
        Self {
            sums: vec![ZERO; width],
            marks: vec![0; width.div_ceil(64)],
        }
    }

    #[inline]
    fn add(&mut self, word: usize, value: F128) {
        self.sums[word] += value;
        self.marks[word / 64] |= 1 << (word % 64);
    }

    fn add_all(mut self, other: Self) -> Self {
        for (sum, other) in self.sums.iter_mut().zip(other.sums) {
            *sum += other;
        }
        for (mark, other) in self.marks.iter_mut().zip(other.marks) {
            *mark |= other;
        }
        self
    }

    /// Appends the non-zero sums of the marked words in word order, as rows
    /// at `base`, and clears them.
    fn drain(&mut self, base: u32, rows: &mut Vec<(u32, F128)>) {
        for (index, mark) in self.marks.iter_mut().enumerate() {
            while *mark != 0 {
                let word = index * 64 + mark.trailing_zeros() as usize;
                *mark &= *mark - 1;
                let sum = std::mem::replace(&mut self.sums[word], ZERO);
                if sum != ZERO {
                    rows.push((base | word as u32, sum));
                }
            }
        }
    }
}

impl<'a> Walk<'a> {
    fn new(memory: &'a MemoryTrace, ports: &'a [RamPortEntry], geometry: &CycleChunks) -> Self {
        let chunk_len = geometry.chunk_len();
        let chunks = memory.cycles() / chunk_len;
        let range_len = chunk_len * chunks.div_ceil(chunks.min(RANGES));
        Self {
            memory,
            ports,
            chunk_len,
            range_len,
            ranges: memory.cycles().div_ceil(range_len),
        }
    }

    /// The first phase's plan from the entries and stores of each group in
    /// each range.
    fn count<const PORTS: bool>(&self, shift: usize) -> Result<Plan, RamError> {
        let numbers = 1 << (self.memory.address_bits() - shift);
        let mut counts = vec![[0_u32; 2]; self.ranges * numbers];
        counts
            .par_chunks_mut(numbers)
            .enumerate()
            .try_for_each(|(range, counts)| {
                let mut total = 0_usize;
                let mut record = |address: usize, store: bool| {
                    let count = &mut counts[address >> shift];
                    count[0] = count[0].wrapping_add(1);
                    count[1] = count[1].wrapping_add(u32::from(store));
                    total += 1;
                };
                self.visit::<PORTS>(range, |event| match event {
                    Event::PortRead { address, .. } => record(address, false),
                    Event::Native { address, store, .. } => record(address, store),
                    Event::PortWrite { address, .. } => record(address, true),
                    Event::Merge { .. } | Event::Close => {}
                });
                // No count wrapped if the whole range fits in a u32. A range
                // holds at most one entry per cycle and its port rows, so only
                // an input far past any admitted trace is refused here.
                if total > u32::MAX as usize {
                    return Err(RamError::EntryCount { entries: total });
                }
                Ok(())
            })?;
        Ok(Plan::new(shift, self.ranges, &counts))
    }
}
