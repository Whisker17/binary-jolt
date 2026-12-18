use super::{Address, CorrelationMatrix, CORRELATION_CELLS, SCANNED_BITS, SCANNED_CELLS, ZERO};
use crate::memory::pair::PackedMessage;
use crate::par::piece_len;
use binary_jolt_arith::Configuration;
use jolt_field::{Accumulator, F128Accumulator, F128};
use rayon::prelude::*;

const REGISTERS: usize = Configuration::ALL_ON.register_count();
const _: () = assert!(REGISTERS == CORRELATION_CELLS * SCANNED_CELLS);

const PACKED_SLOTS: [usize; 8] = [0, 1, 2, 4, 5, 6, 7, 8];

#[inline(always)]
fn accumulate_packed(
    sums: &mut [F128Accumulator; 9],
    register: usize,
    value: F128,
    suffix: &[F128; REGISTERS],
) {
    let corner = register & 3;
    sums[corner].fmadd(suffix[register], value);
    sums[4 + (corner >> 1)].fmadd(suffix[register ^ 1], value);
    sums[6 + (corner & 1)].fmadd(suffix[register ^ 2], value);
    sums[8].fmadd(suffix[register ^ 3], value);
}

#[inline(always)]
fn accumulate_packed_boundary(
    sums: &mut [F128Accumulator; 9],
    register: usize,
    weight: F128,
    state: &[F128; 64],
) {
    let corner = register & 3;
    let v0 = state[register];
    if v0 != ZERO {
        sums[corner].fmadd(weight, v0);
    }
    let v1 = state[register ^ 1];
    if v1 != ZERO {
        sums[4 + (corner >> 1)].fmadd(weight, v1);
    }
    let v2 = state[register ^ 2];
    if v2 != ZERO {
        sums[6 + (corner & 1)].fmadd(weight, v2);
    }
    let v3 = state[register ^ 3];
    if v3 != ZERO {
        sums[8].fmadd(weight, v3);
    }
}

impl Address {
    // Each chunk spans complete low equality tables, each summing to one.
    fn chunk_weight(&self, chunk: usize) -> F128 {
        let blocks = self.chunks.chunk_len() / self.low.len();
        self.high[chunk * blocks..(chunk + 1) * blocks]
            .iter()
            .copied()
            .sum()
    }

    /// Two-round address scan over unbound registers using reverse-suffix
    /// accumulation: each cycle adds three pre-scaled selector weights with no
    /// multiplications, and only nonzero writes execute `F128` multiply-adds.
    #[inline(never)]
    pub(super) fn scan_reverse<const ROLES: usize>(&self) -> PackedMessage {
        let low_weights: Vec<[F128; ROLES]> = self
            .low
            .iter()
            .map(|&low| {
                std::array::from_fn(|operand| {
                    let coeff = if operand < 3 {
                        self.roles.coefficients[operand]
                    } else {
                        self.roles
                            .pair
                            .as_ref()
                            .map_or(ZERO, |pair| pair.coefficients[operand - 3])
                    };
                    low * coeff
                })
            })
            .collect();
        let chunks = self.checkpoints.len();
        let jobs = chunks.div_ceil(piece_len(chunks));
        let mut partials = vec![[F128Accumulator::default(); 8]; jobs];
        partials.par_iter_mut().enumerate().for_each(|(job, sums)| {
            for chunk in job * chunks / jobs..(job + 1) * chunks / jobs {
                self.accumulate_scan::<ROLES>(&low_weights, chunk, sums);
            }
        });
        let mut totals = [F128Accumulator::default(); 8];
        for partial in &partials {
            for (total, &sum) in totals.iter_mut().zip(partial) {
                total.merge(sum);
            }
        }
        PackedMessage(totals.map(Accumulator::reduce))
    }

    #[inline(never)]
    fn accumulate_scan<const ROLES: usize>(
        &self,
        low_weights: &[[F128; ROLES]],
        chunk: usize,
        totals: &mut [F128Accumulator; 8],
    ) {
        let low_len = self.low.len();
        let chunk_len = self.chunks.chunk_len();
        let start = chunk * chunk_len;
        let single_block = chunk_len == low_len;
        if let Some(registers) = self.constant[chunk] {
            let outer = self.chunk_weight(chunk);
            let mut inner = [F128Accumulator::default(); 9];
            for (rd, weight) in registers.into_iter().zip(self.roles.coefficients) {
                accumulate_packed_boundary(&mut inner, rd, weight, &self.checkpoints[chunk]);
            }
            for (total, slot) in totals.iter_mut().zip(PACKED_SLOTS) {
                total.fmadd(outer, inner[slot].reduce());
            }
            return;
        }
        let mut owned_state = if single_block {
            [ZERO; 64]
        } else {
            *self.checkpoints.get(chunk + 1).unwrap_or(&self.final_state)
        };
        let mut increments = if ROLES == 6 {
            self.roles.pair.as_ref().map_or(&[][..], |pair| {
                let end = pair
                    .increments
                    .partition_point(|&(cycle, _)| cycle < start + chunk_len);
                &pair.increments[..end]
            })
        } else {
            &[]
        };
        let block_start = start / low_len;
        let block_end = (start + chunk_len) / low_len;
        for block in (block_start..block_end).rev() {
            let mut suffix = [ZERO; REGISTERS];
            let mut inner = [F128Accumulator::default(); 9];
            let base = block * low_len;
            let rows = self.memory.register_store.register_rows(base, low_len);
            let deltas = &self.inc[base..base + low_len];
            for (offset, (((registers, store), &delta), weights)) in
                rows.zip(deltas).zip(low_weights).enumerate().rev()
            {
                let cycle = base + offset;
                let high = if ROLES == 6 {
                    match increments.split_last() {
                        Some((&(index, delta), remaining)) if index == cycle => {
                            increments = remaining;
                            Some(delta)
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                // Suffixes exclude this cycle: register values are read before its write.
                if !store && delta != ZERO {
                    let rd = registers[2];
                    if !single_block {
                        owned_state[rd] += delta;
                    }
                    accumulate_packed(&mut inner, rd, delta, &suffix);
                }
                if let Some(delta) = high {
                    if delta != ZERO {
                        let rd = registers[2] ^ 1;
                        if !single_block {
                            owned_state[rd] += delta;
                        }
                        accumulate_packed(&mut inner, rd, delta, &suffix);
                    }
                }
                suffix[registers[0]] += weights[0];
                suffix[registers[1]] += weights[1];
                suffix[registers[2]] += weights[2];
                if ROLES == 6 && high.is_some() {
                    suffix[registers[0] ^ 1] += weights[3];
                    suffix[registers[1] ^ 1] += weights[4];
                    suffix[registers[2] ^ 1] += weights[5];
                }
            }
            let state = if single_block {
                &self.checkpoints[chunk]
            } else {
                &owned_state
            };
            for (register, &weight) in suffix.iter().enumerate() {
                if weight != ZERO {
                    accumulate_packed_boundary(&mut inner, register, weight, state);
                }
            }
            let outer = self.high[block];
            for (total, slot) in totals.iter_mut().zip(PACKED_SLOTS) {
                total.fmadd(outer, inner[slot].reduce());
            }
        }
    }

    // Per low-equality block: M = total_selector ⊗ initial_value
    // + sum_writes(strictly_later_selector_suffix ⊗ increment).
    // Transposing `inner[register][row]` keeps the 8 row accumulators
    // contiguous and defers `self.weights[register & 3]` out of the inner loop.
    #[inline(never)]
    pub(super) fn gather_correlation_fast<const ROLES: usize>(&self) -> CorrelationMatrix {
        let low_selectors: Vec<[[F128; SCANNED_CELLS]; ROLES]> = self
            .low
            .iter()
            .map(|&low| {
                std::array::from_fn(|operand| {
                    let table = if operand < 3 {
                        &self.selectors[operand]
                    } else {
                        &self.reflected[operand - 3]
                    };
                    std::array::from_fn(|prefix| low * table[prefix])
                })
            })
            .collect();
        let chunks = self.checkpoints.len();
        let jobs = chunks.div_ceil(piece_len(chunks));
        let mut partials =
            vec![[[F128Accumulator::default(); CORRELATION_CELLS]; CORRELATION_CELLS]; jobs];
        partials.par_iter_mut().enumerate().for_each(|(job, sums)| {
            for chunk in job * chunks / jobs..(job + 1) * chunks / jobs {
                self.accumulate_correlation_fast::<ROLES>(&low_selectors, chunk, sums);
            }
        });
        let mut sums = [[F128Accumulator::default(); CORRELATION_CELLS]; CORRELATION_CELLS];
        for partial in &partials {
            for (sum, row) in sums.iter_mut().zip(partial) {
                for (sum, &cell) in sum.iter_mut().zip(row) {
                    sum.merge(cell);
                }
            }
        }
        CorrelationMatrix {
            cells: sums.map(|row| row.map(Accumulator::reduce)),
            len: CORRELATION_CELLS,
        }
    }

    #[inline(never)]
    fn accumulate_correlation_fast<const ROLES: usize>(
        &self,
        low_selectors: &[[[F128; SCANNED_CELLS]; ROLES]],
        chunk: usize,
        totals: &mut [[F128Accumulator; CORRELATION_CELLS]; CORRELATION_CELLS],
    ) {
        let low_len = self.low.len();
        let chunk_len = self.chunks.chunk_len();
        let start = chunk * chunk_len;
        let single_block = chunk_len == low_len;
        if let Some(registers) = self.constant[chunk] {
            let outer = self.chunk_weight(chunk);
            for (rd, table) in registers.into_iter().zip(&self.selectors) {
                let weight = outer * table[rd & (SCANNED_CELLS - 1)];
                for (cell, &value) in totals[rd >> SCANNED_BITS]
                    .iter_mut()
                    .zip(&self.checkpoints[chunk])
                {
                    cell.fmadd(weight, value);
                }
            }
            return;
        }
        let endpoint = if single_block {
            &self.checkpoints[chunk]
        } else {
            self.checkpoints.get(chunk + 1).unwrap_or(&self.final_state)
        };
        let mut state: [F128; CORRELATION_CELLS] = std::array::from_fn(|cell| endpoint[cell]);
        let mut increments = if ROLES == 6 {
            self.roles.pair.as_ref().map_or(&[][..], |pair| {
                let end = pair
                    .increments
                    .partition_point(|&(cycle, _)| cycle < start + chunk_len);
                &pair.increments[..end]
            })
        } else {
            &[]
        };
        let block_start = start / low_len;
        let block_end = (start + chunk_len) / low_len;
        let mut inner = [[F128Accumulator::default(); CORRELATION_CELLS]; REGISTERS];
        let mut block_delta = [ZERO; REGISTERS];
        for block in (block_start..block_end).rev() {
            let mut suffix = [ZERO; CORRELATION_CELLS];
            let mut touched = 0_u32;
            let base = block * low_len;
            let rows = self.memory.register_store.register_rows(base, low_len);
            let deltas = &self.inc[base..base + low_len];
            for (offset, (((registers, store), &delta), sel)) in
                rows.zip(deltas).zip(low_selectors).enumerate().rev()
            {
                let cycle = base + offset;
                let high = if ROLES == 6 {
                    match increments.split_last() {
                        Some((&(index, delta), remaining)) if index == cycle => {
                            increments = remaining;
                            Some(delta)
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                let mut write = |rd: usize, value: F128| {
                    if value != ZERO {
                        touched |= 1_u32 << rd;
                        if !single_block {
                            block_delta[rd] += value;
                        }
                        for (acc, &weight) in inner[rd].iter_mut().zip(&suffix) {
                            acc.fmadd(weight, value);
                        }
                    }
                };
                if !store {
                    write(registers[2], delta);
                }
                if let Some(value) = high {
                    write(registers[2] ^ 1, value);
                }
                let [r0, r1, r2] = registers;
                suffix[r0 >> SCANNED_BITS] += sel[0][r0 & (SCANNED_CELLS - 1)];
                suffix[r1 >> SCANNED_BITS] += sel[1][r1 & (SCANNED_CELLS - 1)];
                suffix[r2 >> SCANNED_BITS] += sel[2][r2 & (SCANNED_CELLS - 1)];
                if ROLES == 6 && high.is_some() {
                    let [p0, p1, p2] = [r0 ^ 1, r1 ^ 1, r2 ^ 1];
                    suffix[p0 >> SCANNED_BITS] += sel[3][p0 & (SCANNED_CELLS - 1)];
                    suffix[p1 >> SCANNED_BITS] += sel[4][p1 & (SCANNED_CELLS - 1)];
                    suffix[p2 >> SCANNED_BITS] += sel[5][p2 & (SCANNED_CELLS - 1)];
                }
            }
            let outer = self.high[block];
            let scaled_weights: [F128; SCANNED_CELLS] =
                std::array::from_fn(|prefix| outer * self.weights[prefix]);
            let mut mask = touched;
            while mask != 0 {
                let rd = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                if !single_block {
                    let delta = block_delta[rd];
                    block_delta[rd] = ZERO;
                    if delta != ZERO {
                        state[rd >> SCANNED_BITS] += self.weights[rd & (SCANNED_CELLS - 1)] * delta;
                    }
                }
                let col_idx = rd >> SCANNED_BITS;
                let scale = scaled_weights[rd & (SCANNED_CELLS - 1)];
                let col = &mut inner[rd];
                for (total_row, acc) in totals.iter_mut().zip(col.iter_mut()) {
                    total_row[col_idx].fmadd(scale, acc.reduce());
                    *acc = F128Accumulator::default();
                }
            }
            for (total_row, &selector) in totals.iter_mut().zip(&suffix) {
                if selector != ZERO {
                    let scaled = outer * selector;
                    for (total, &value) in total_row.iter_mut().zip(&state) {
                        total.fmadd(scaled, value);
                    }
                }
            }
        }
    }
}
