//! The fake driver: device memory is one host arena at fake addresses, and each
//! launch runs its kernel's contract there by direct definition and is logged.

use std::cell::RefCell;
use std::ffi::c_void;

use super::super::launch::*;
use super::*;
use crate::device::ffi::{Handle, Status, ERROR_NO_DEVICE, SUCCESS};
use crate::device::schedule::outer::message;

const BASE: usize = 1 << 20;

#[derive(Default)]
pub(super) struct Driver {
    arena: RefCell<Vec<F128>>,
    pub(super) fail_at: Option<usize>,
    pub(super) log: RefCell<Vec<&'static str>>,
}

fn bind(low: F128, high: F128, r: F128) -> F128 {
    low + r * (low + high)
}

impl Driver {
    pub(super) fn alloc(&self, values: &[F128]) -> Region {
        let mut arena = self.arena.borrow_mut();
        let address = BASE + arena.len() * size_of::<F128>();
        arena.extend_from_slice(values);
        Region {
            address,
            fields: values.len().max(1),
            read_only: false,
        }
    }

    pub(super) fn get(&self, at: *const c_void, index: usize) -> F128 {
        self.arena.borrow()[(at.addr() - BASE) / size_of::<F128>() + index]
    }

    pub(super) fn slice(&self, region: Region) -> Vec<F128> {
        let start = (region.address - BASE) / size_of::<F128>();
        self.arena.borrow()[start..start + region.fields].to_vec()
    }

    pub(super) fn set(&self, at: *const c_void, index: usize, value: F128) {
        self.arena.borrow_mut()[(at.addr() - BASE) / size_of::<F128>() + index] = value;
    }

    fn word(&self, at: *const c_void, cycle: usize) -> ([usize; 3], bool) {
        let (regs, store, _) = self.paired_word(at, cycle);
        (regs, store)
    }

    fn paired_word(&self, at: *const c_void, cycle: usize) -> ([usize; 3], bool, bool) {
        let word = (self.get(at, cycle / 4).to_raw() >> (32 * (cycle % 4))) as usize;
        (
            [0, 1, 2].map(|op| (word >> (6 * op)) & 63),
            word >> 18 & 1 == 1,
            word >> 19 & 1 == 1,
        )
    }

    fn load_inc_hi(
        &self,
        directory: *const c_void,
        inc_hi: *const c_void,
        inc_map: *const c_void,
        cycle: usize,
        live_gf: u32,
    ) -> F128 {
        let tile = self.get(directory, cycle >> 5).to_raw();
        let mask = tile as u32;
        let lane = (cycle & 31) as u32;
        if ((mask >> lane) & 1) == 0 {
            return F128::default();
        }
        let base = (tile >> 64) as u32;
        let rank = u64::from(base) + u64::from((mask & ((1u32 << lane) - 1)).count_ones());
        if rank >= u64::from(live_gf) {
            return F128::default();
        }
        let rank = rank as usize;
        let pair_word = self.get(inc_hi, rank / 2).to_raw();
        let word = (pair_word >> (64 * (rank % 2))) as u64;
        let mut acc = F128::default();
        if word != 0 {
            for byte in 0..8 {
                let value = ((word >> (8 * byte)) & 255) as usize;
                acc += self.get(inc_map, 256 * byte + value);
            }
        }
        acc
    }

    fn scalars(&self, at: &[*const c_void], len: usize) -> Vec<F128> {
        at[..len].iter().map(|&p| self.get(p, 0)).collect()
    }

    fn split(&self, eq: *const c_void, [lo, lo_bits, hi]: [usize; 3], i: usize) -> F128 {
        self.get(eq, lo + (i & ((1 << lo_bits) - 1))) * self.get(eq, hi + (i >> lo_bits))
    }

    /// Writes `total` as block 0's partials and zeros for the other blocks.
    fn partials(&self, at: *mut c_void, total: &[F128], blocks: usize) {
        for block in 0..blocks {
            for (k, &value) in total.iter().enumerate() {
                let value = if block == 0 { value } else { F128::default() };
                self.set(at, total.len() * block + k, value);
            }
        }
    }

    fn reduce(&self, at: *const c_void, n: usize, blocks: u64) -> Vec<F128> {
        (0..n)
            .map(|k| (0..blocks as usize).map(|b| self.get(at, n * b + k)).sum())
            .collect()
    }

    /// Replays chunk `chunk` from its checkpoint, calling `visit(cycle, state)` with
    /// the registers before each cycle's write.
    fn replay(&self, a: &DecodeLike, chunk: usize, visit: &mut dyn FnMut(usize, &[F128])) {
        let registers = 1 << a.bits;
        let mut state: Vec<_> = (0..registers)
            .map(|k| self.get(a.checkpoints, chunk * registers + k))
            .collect();
        for cycle in chunk * a.chunk_len..(chunk + 1) * a.chunk_len {
            visit(cycle, &state);
            let ([_, _, rd], store) = self.word(a.operands, cycle);
            if !store {
                state[rd] += self.get(a.inc, cycle);
            }
        }
    }

    fn launch_one(&self, launch: Launch<'_>) -> &'static str {
        match launch {
            Launch::Deltas(a) => {
                let registers = 1usize << a.bits;
                for k in 0..registers {
                    let initial = self.get(a.initial, k);
                    self.set(a.checkpoints, k, initial);
                }
                let like = DecodeLike::from_deltas(a);
                for chunk in 0..a.chunks as usize {
                    let mut delta = vec![F128::default(); registers];
                    for cycle in chunk * like.chunk_len..(chunk + 1) * like.chunk_len {
                        let ([_, _, rd], store) = self.word(a.operands, cycle);
                        if !store {
                            delta[rd] += self.get(a.inc, cycle);
                        }
                    }
                    for (k, d) in delta.into_iter().enumerate() {
                        self.set(a.checkpoints, (chunk + 1) * registers + k, d);
                    }
                }
                "deltas"
            }
            Launch::Prefix(a) => {
                let registers = 1usize << a.bits;
                for row in 1..=a.chunks as usize {
                    for k in 0..registers {
                        let sum = self.get(a.checkpoints, (row - 1) * registers + k)
                            + self.get(a.checkpoints, row * registers + k);
                        self.set(a.checkpoints, row * registers + k, sum);
                    }
                }
                "prefix"
            }
            Launch::Scan(a) => {
                if a.mode == 2 {
                    return "scan";
                }
                let (bit, like) = (a.bit as usize, DecodeLike::from_scan(a));
                let weights = equality(&self.scalars(&a.bound, bit));
                let c: Vec<_> = (0..3).map(|op| self.get(a.coefficients, op)).collect();
                let window = [0, a.lo_bits as usize, a.hi_offset as usize];
                let rows = 1usize << (a.bits as usize - bit);
                let blocks = (a.chunks as usize).div_ceil(WARPS);
                if a.mode == 1 {
                    let mut sums = [F128::default(); 9];
                    for chunk in 0..a.chunks as usize {
                        self.replay(&like, chunk, &mut |cycle, state| {
                            let e = self.split(a.eq, window, cycle);
                            let (regs, _) = self.word(a.operands, cycle);
                            let val = |row: usize| -> F128 {
                                weights
                                    .iter()
                                    .enumerate()
                                    .map(|(m, &w)| w * state[m + (row << bit)])
                                    .sum()
                            };
                            for col in 0..rows {
                                let v = val(col);
                                let own = col & 3;
                                for d in 0..4 {
                                    let row = col ^ d;
                                    let sel: F128 = (0..3)
                                        .filter(|&op| regs[op] >> bit == row)
                                        .map(|op| e * c[op] * weights[regs[op] & ((1 << bit) - 1)])
                                        .sum();
                                    let term = sel * v;
                                    let slot = match d {
                                        0 => own,
                                        1 => 4 + (own >> 1),
                                        2 => 6 + (own & 1),
                                        _ => 8,
                                    };
                                    sums[slot] += term;
                                }
                            }
                        });
                    }
                    self.partials(a.partials, &sums, blocks);
                    return "scan";
                }
                let mut sums = [F128::default(); 3];
                for chunk in 0..a.chunks as usize {
                    self.replay(&like, chunk, &mut |cycle, state| {
                        let e = self.split(a.eq, window, cycle);
                        let (regs, _) = self.word(a.operands, cycle);
                        let val = |row: usize| -> F128 {
                            let k = |m: usize| m + (row << bit);
                            weights
                                .iter()
                                .enumerate()
                                .map(|(m, &w)| w * state[k(m)])
                                .sum()
                        };
                        for row in 0..rows {
                            let sel: F128 = (0..3)
                                .filter(|&op| regs[op] >> bit == row)
                                .map(|op| e * c[op] * weights[regs[op] & ((1 << bit) - 1)])
                                .sum();
                            let same = sel * val(row);
                            if row % 2 == 0 {
                                sums[0] += same;
                            }
                            sums[1] += sel * val(row ^ 1);
                            sums[2] += same;
                        }
                    });
                }
                self.partials(a.partials, &sums, blocks);
                "scan"
            }
            Launch::AddressMessage(a) => {
                let v = self.reduce(a.partials, 3, a.blocks);
                let c = self.get(a.coefficient, 0);
                for (k, value) in [v[0], v[2] + v[1], v[1]].into_iter().enumerate() {
                    self.set(a.out, k, c * value);
                }
                "address message"
            }
            Launch::PackedAddressMessage(a) => {
                let (even, cross, diag) = match a.mode {
                    0 => {
                        let v = self.reduce(a.partials, 3, a.blocks);
                        (v[0], v[1], v[2])
                    }
                    1 => {
                        let m = self.reduce(a.partials, 9, a.blocks);
                        for (k, &value) in m.iter().enumerate() {
                            self.set(a.state, k, value);
                        }
                        (m[0] + m[2], m[4] + m[5], m[0] + m[1] + m[2] + m[3])
                    }
                    _ => {
                        let m: [F128; 9] = std::array::from_fn(|k| self.get(a.state, k));
                        let r = self.get(a.previous, 0);
                        let sq = r * r;
                        let even = m[0] + r * m[4] + sq * (m[0] + m[1] + m[4]);
                        let odd = m[2] + r * m[5] + sq * (m[2] + m[3] + m[5]);
                        let cross = m[6] + r * m[8] + sq * (m[6] + m[7] + m[8]);
                        (even, cross, even + odd)
                    }
                };
                let c = self.get(a.coefficient, 0);
                for (k, value) in [even, diag + cross, cross].into_iter().enumerate() {
                    self.set(a.out, k, c * value);
                }
                "address message"
            }
            Launch::Decode(a) => {
                self.decode(a);
                "decode"
            }
            Launch::Round(a) => {
                let r = self.get(a.challenge, 0);
                let window = [a.lo_offset, u64::from(a.lo_bits), a.hi_offset].map(|v| v as usize);
                let mut sums = [F128::default(); 3];
                for i in 0..a.pairs as usize {
                    let [zero, high] = [0, 2].map(|h| {
                        [0, 1].map(|k| {
                            let level = bind(
                                self.get(a.from[k], 4 * i + h),
                                self.get(a.from[k], 4 * i + h + 1),
                                r,
                            );
                            self.set(a.to[k], 2 * i + h / 2, level);
                            level
                        })
                    });
                    moments(&mut sums, self.split(a.eq, window, i), zero, high);
                }
                self.partials(a.partials, &sums, a.blocks as usize);
                "round"
            }
            Launch::CycleMessage(a) => {
                let one = F128::one();
                let mut s = one;
                if a.reset == 0 {
                    let tau = self.get(a.tau, a.coordinate as usize - 1);
                    s = self.get(a.scalar, 0) * (one + tau + self.get(a.bound, 0));
                }
                self.set(a.scalar, 0, s);
                let v = self.reduce(a.partials, 3, a.blocks);
                let tau = self.get(a.tau, a.coordinate as usize);
                let coefficient = self.get(a.coefficient, 0);
                let reply = [v[0], v[1], v[2]];
                for (k, c) in message(reply, s, tau, coefficient).into_iter().enumerate() {
                    self.set(a.out, k, c);
                }
                "cycle message"
            }
            Launch::Point(a) => {
                let (lo, hi) = (a.lo_bits as usize, a.hi_bits as usize);
                let point = self.scalars(&a.bound, lo + hi);
                let table = [equality(&point[..lo]), equality(&point[lo..])].concat();
                for (x, value) in table.into_iter().enumerate() {
                    self.set(a.out, x, value);
                }
                "point"
            }
            Launch::Claims(a) => {
                let weights = equality(&self.scalars(&a.address, a.bits as usize));
                let window = [0, a.lo_bits as usize, a.hi_offset as usize];
                let mut sums = [F128::default(); 3];
                for j in 0..a.cycles as usize {
                    let w = self.split(a.eq, window, j);
                    let (regs, _) = self.word(a.operands, j);
                    for op in 0..3 {
                        sums[op] += w * weights[regs[op]];
                    }
                }
                self.partials(a.partials, &sums, a.blocks as usize);
                "claims"
            }
            Launch::Finish(a) => {
                let mut claims = self.reduce(a.partials, 3, a.blocks);
                let r = self.get(a.challenge, 0);
                claims.push(bind(self.get(a.value, 0), self.get(a.value, 1), r));
                for (k, &claim) in claims.iter().enumerate() {
                    self.set(a.packet.0, k, claim);
                    if k < a.len as usize {
                        self.set(a.out, k, claim);
                    }
                }
                "finish"
            }
            Launch::Copy(a) => {
                for k in 0..a.len as usize {
                    self.set(a.out, k, self.get(a.packet.0, a.first as usize + k));
                }
                "copy"
            }
            Launch::ValueDecode(a) => {
                self.value_decode(a);
                "value decode"
            }
            Launch::ValueRound(a) => {
                let r = self.get(a.challenge, 0);
                let mut sums = [F128::default(); 8];
                for i in 0..a.pairs as usize {
                    let [low, high] = [0, 2].map(|h| {
                        [0, 1, 2].map(|k| {
                            let level = bind(
                                self.get(a.from[k], 4 * i + h),
                                self.get(a.from[k], 4 * i + h + 1),
                                r,
                            );
                            self.set(a.to[k], 2 * i + h / 2, level);
                            level
                        })
                    });
                    let window = [a.lo_offset, u64::from(a.lo_bits), a.hi_offset];
                    self.value_pair(a.constants, a.lt, window, i, low, high, &mut sums);
                }
                self.partials(a.partials, &sums, a.blocks as usize);
                "value round"
            }
            Launch::ValueMessage(a) => {
                let v = self.reduce(a.partials, 8, a.blocks);
                let one = F128::one();
                let mut less = F128::default();
                if a.reset == 0 {
                    let (y, r) = (
                        self.get(a.point, a.coordinate as usize - 1),
                        self.get(a.bound, 0),
                    );
                    less = (one + r) * y + (one + r + y) * self.get(a.less, 0);
                }
                self.set(a.less, 0, less);
                let y = self.get(a.point, a.coordinate as usize);
                let (l1, c_val) = (y + less, self.get(a.constants, 0));
                let (c0, c1) = (c_val * (l1 + y * less), c_val * l1);
                let s = [
                    v[0] + c0 * v[4],
                    v[1] + c0 * v[5] + c1 * v[4],
                    v[2] + c0 * v[6] + c1 * v[5],
                    v[3] + c0 * v[7] + c1 * v[6],
                    c1 * v[7],
                ];
                let c = self.get(a.coefficient, 0);
                for (k, value) in [s[0], s[2], s[3], s[4], s[1]].into_iter().enumerate() {
                    self.set(a.out, k, c * value);
                }
                "value message"
            }
            Launch::ValueTerminal(a) => {
                let r = self.get(a.challenge, 0);
                for k in 0..a.len as usize {
                    let table = a.tables[a.first as usize + k];
                    self.set(a.out, k, bind(self.get(table, 0), self.get(table, 1), r));
                }
                "value terminal"
            }
            Launch::PairedDeltas(a) => {
                let registers = 1usize << a.bits;
                for k in 0..registers {
                    let initial = self.get(a.initial, k);
                    self.set(a.checkpoints, k, initial);
                }
                let chunk_len = a.chunk_len as usize;
                for chunk in 0..a.chunks as usize {
                    let mut delta = vec![F128::default(); registers];
                    for cycle in chunk * chunk_len..(chunk + 1) * chunk_len {
                        let ([_, _, rd], store, pair) = self.paired_word(a.operands, cycle);
                        if !store {
                            delta[rd] += self.get(a.inc, cycle);
                        }
                        if pair {
                            delta[rd ^ 1] += self.load_inc_hi(
                                a.directory,
                                a.inc_hi,
                                a.inc_map,
                                cycle,
                                a.live_gf,
                            );
                        }
                    }
                    for (k, d) in delta.into_iter().enumerate() {
                        self.set(a.checkpoints, (chunk + 1) * registers + k, d);
                    }
                }
                "paired deltas"
            }
            Launch::PairedScan(a) => {
                let bit = a.bit as usize;
                let weights = equality(&self.scalars(&a.bound, bit));
                let c: Vec<_> = (0..6).map(|op| self.get(a.coefficients, op)).collect();
                let window = [0, a.lo_bits as usize, a.hi_offset as usize];
                let rows = 1usize << (a.bits as usize - bit);
                let registers = 1usize << a.bits;
                let chunk_len = a.chunk_len as usize;
                let mut sums = [F128::default(); 3];
                for chunk in 0..a.chunks as usize {
                    let mut state: Vec<_> = (0..registers)
                        .map(|k| self.get(a.checkpoints, chunk * registers + k))
                        .collect();
                    for cycle in chunk * chunk_len..(chunk + 1) * chunk_len {
                        let e = self.split(a.eq, window, cycle);
                        let (regs, store, pair) = self.paired_word(a.operands, cycle);
                        let val = |row: usize| -> F128 {
                            weights
                                .iter()
                                .enumerate()
                                .map(|(m, &w)| w * state[m + (row << bit)])
                                .sum()
                        };
                        let mask = (1 << bit) - 1;
                        for row in 0..rows {
                            let mut sel: F128 = (0..3)
                                .filter(|&op| regs[op] >> bit == row)
                                .map(|op| e * c[op] * weights[regs[op] & mask])
                                .sum();
                            if pair {
                                sel += (0..3)
                                    .filter(|&op| (regs[op] ^ 1) >> bit == row)
                                    .map(|op| e * c[3 + op] * weights[(regs[op] ^ 1) & mask])
                                    .sum::<F128>();
                            }
                            let same = sel * val(row);
                            if row % 2 == 0 {
                                sums[0] += same;
                            }
                            sums[1] += sel * val(row ^ 1);
                            sums[2] += same;
                        }
                        if !store {
                            state[regs[2]] += self.get(a.inc, cycle);
                        }
                        if pair {
                            state[regs[2] ^ 1] += self.load_inc_hi(
                                a.directory,
                                a.inc_hi,
                                a.inc_map,
                                cycle,
                                a.live_gf,
                            );
                        }
                    }
                }
                self.partials(a.partials, &sums, (a.chunks as usize).div_ceil(WARPS));
                "paired scan"
            }
            Launch::PairedScanPacked(a) => {
                let bit = a.bit as usize;
                let weights = equality(&self.scalars(&a.bound, bit));
                let c: Vec<_> = (0..6).map(|op| self.get(a.coefficients, op)).collect();
                let window = [0, a.lo_bits as usize, a.hi_offset as usize];
                let rows = 1usize << (a.bits as usize - bit);
                let registers = 1usize << a.bits;
                let chunk_len = a.chunk_len as usize;
                let mask = (1 << bit) - 1;
                let mut sums = [F128::default(); 9];
                for chunk in 0..a.chunks as usize {
                    let mut state: Vec<_> = (0..registers)
                        .map(|k| self.get(a.checkpoints, chunk * registers + k))
                        .collect();
                    for cycle in chunk * chunk_len..(chunk + 1) * chunk_len {
                        let e = self.split(a.eq, window, cycle);
                        let (regs, store, pair) = self.paired_word(a.operands, cycle);
                        let val = |row: usize| -> F128 {
                            weights
                                .iter()
                                .enumerate()
                                .map(|(m, &w)| w * state[m + (row << bit)])
                                .sum()
                        };
                        for col in 0..rows {
                            let v = val(col);
                            let own = col & 3;
                            for d in 0..4 {
                                let row = col ^ d;
                                let mut sel: F128 = (0..3)
                                    .filter(|&op| regs[op] >> bit == row)
                                    .map(|op| e * c[op] * weights[regs[op] & mask])
                                    .sum();
                                if pair {
                                    sel += (0..3)
                                        .filter(|&op| (regs[op] ^ 1) >> bit == row)
                                        .map(|op| e * c[3 + op] * weights[(regs[op] ^ 1) & mask])
                                        .sum::<F128>();
                                }
                                let slot = match d {
                                    0 => own,
                                    1 => 4 + (own >> 1),
                                    2 => 6 + (own & 1),
                                    _ => 8,
                                };
                                sums[slot] += sel * v;
                            }
                        }
                        if !store {
                            state[regs[2]] += self.get(a.inc, cycle);
                        }
                        if pair {
                            state[regs[2] ^ 1] += self.load_inc_hi(
                                a.directory,
                                a.inc_hi,
                                a.inc_map,
                                cycle,
                                a.live_gf,
                            );
                        }
                    }
                }
                self.partials(a.partials, &sums, (a.chunks as usize).div_ceil(WARPS));
                "paired scan packed"
            }
            Launch::PairedDecode(a) => {
                self.paired_decode(a);
                "paired decode"
            }
            Launch::PairedRound(a) => {
                let r = self.get(a.challenge, 0);
                let window = [a.lo_offset, u64::from(a.lo_bits), a.hi_offset].map(|v| v as usize);
                let mut sums = [F128::default(); 4];
                for i in 0..a.pairs as usize {
                    let [zero, high] = [0, 2].map(|h| {
                        [0, 1, 2, 3].map(|k| {
                            let level = bind(
                                self.get(a.from[k], 4 * i + h),
                                self.get(a.from[k], 4 * i + h + 1),
                                r,
                            );
                            self.set(a.to[k], 2 * i + h / 2, level);
                            level
                        })
                    });
                    paired_moments(&mut sums, self.split(a.eq, window, i), zero, high);
                }
                self.partials(a.partials, &sums, a.blocks as usize);
                "paired round"
            }
            Launch::PairedCycleMessage(a) => {
                let one = F128::one();
                let mut s = one;
                if a.reset == 0 {
                    let tau = self.get(a.tau, a.coordinate as usize - 1);
                    s = self.get(a.scalar, 0) * (one + tau + self.get(a.bound, 0));
                }
                self.set(a.scalar, 0, s);
                let q = self.reduce(a.partials, 4, a.blocks);
                let l0 = s * (one + self.get(a.tau, a.coordinate as usize));
                let c = self.get(a.coefficient, 0);
                let p = [
                    l0 * q[0],
                    l0 * q[1] + s * q[0],
                    l0 * q[2] + s * q[1],
                    l0 * q[3] + s * q[2],
                    s * q[3],
                ];
                for (k, value) in [p[0], p[2], p[3], p[4], p[1]].into_iter().enumerate() {
                    self.set(a.out, k, c * value);
                }
                "paired cycle message"
            }
            Launch::PairedClaims(a) => {
                let weights = equality(&self.scalars(&a.address, a.bits as usize));
                let window = [0, a.lo_bits as usize, a.hi_offset as usize];
                let mut sums = [F128::default(); 7];
                for j in 0..a.cycles as usize {
                    let w = self.split(a.eq, window, j);
                    let (regs, _, pair) = self.paired_word(a.operands, j);
                    for op in 0..3 {
                        sums[op] += w * weights[regs[op]];
                        sums[4 + op] += w * weights[regs[op] ^ 1];
                    }
                    if pair {
                        sums[3] += w;
                    }
                }
                self.partials(a.partials, &sums, a.blocks as usize);
                "paired claims"
            }
            Launch::PairedFinish(a) => {
                let v = self.reduce(a.partials, 7, a.blocks);
                let r = self.get(a.challenge, 0);
                let val = bind(self.get(a.value, 0), self.get(a.value, 1), r);
                let claims = [v[0], v[1], v[2], val, v[3], v[4], v[5], v[6]];
                for (k, &claim) in claims.iter().enumerate() {
                    self.set(a.packet.0, k, claim);
                    if k < a.len as usize {
                        self.set(a.out, k, claim);
                    }
                }
                "paired finish"
            }
            Launch::PairedCopy(a) => {
                for k in 0..a.len as usize {
                    self.set(a.out, k, self.get(a.packet.0, a.first as usize + k));
                }
                "paired copy"
            }
            Launch::PairedValueDecode(a) => {
                self.paired_value_decode(a);
                "paired value decode"
            }
            Launch::PairedValueRound(a) => {
                let r = self.get(a.challenge, 0);
                let mut sums = [F128::default(); 8];
                for i in 0..a.pairs as usize {
                    let [low, high] = [0, 2].map(|h| {
                        [0, 1, 2, 3, 4].map(|k| {
                            let level = bind(
                                self.get(a.from[k], 4 * i + h),
                                self.get(a.from[k], 4 * i + h + 1),
                                r,
                            );
                            self.set(a.to[k], 2 * i + h / 2, level);
                            level
                        })
                    });
                    let window = [a.lo_offset, u64::from(a.lo_bits), a.hi_offset];
                    self.paired_value_pair(a.constants, a.lt, window, i, low, high, &mut sums);
                }
                self.partials(a.partials, &sums, a.blocks as usize);
                "paired value round"
            }
            Launch::PairedValueTerminal(a) => {
                let r = self.get(a.challenge, 0);
                if a.first == 0 {
                    for k in 0..5 {
                        let table = a.tables[k];
                        let val = bind(self.get(table, 0), self.get(table, 1), r);
                        self.set(a.packet, k, val);
                        if k < a.len as usize {
                            self.set(a.out, k, val);
                        }
                    }
                } else {
                    for k in 0..a.len as usize {
                        self.set(a.out, k, self.get(a.packet, a.first as usize + k));
                    }
                }
                "paired value terminal"
            }
        }
    }

    fn decode(&self, a: &DecodeArgs) {
        let like = DecodeLike::from_decode(a);
        let weights = equality(&self.scalars(&a.address, a.bits as usize));
        let c: Vec<_> = (0..3).map(|op| self.get(a.coefficients, op)).collect();
        let cycles = a.chunks as usize * like.chunk_len;
        let (mut s, mut v) = (vec![F128::default(); cycles], vec![F128::default(); cycles]);
        for chunk in 0..a.chunks as usize {
            self.replay(&like, chunk, &mut |cycle, state| {
                let (regs, _) = self.word(a.operands, cycle);
                s[cycle] = (0..3).map(|op| c[op] * weights[regs[op]]).sum();
                v[cycle] = weights.iter().zip(state).map(|(&w, &x)| w * x).sum();
            });
        }
        if a.cycle == 1 {
            let r = self.get(a.challenge, 0);
            for column in [&mut s, &mut v] {
                *column = column.chunks(2).map(|p| bind(p[0], p[1], r)).collect();
            }
        }
        let window = [a.lo_offset, u64::from(a.lo_bits), a.hi_offset].map(|x| x as usize);
        let mut sums = [F128::default(); 3];
        for i in 0..s.len() / 2 {
            let (zero, high) = ([s[2 * i], v[2 * i]], [s[2 * i + 1], v[2 * i + 1]]);
            moments(&mut sums, self.split(a.eq, window, i), zero, high);
            if !a.out[0].is_null() {
                for (k, column) in [&s, &v].into_iter().enumerate() {
                    self.set(a.out[k], 2 * i, column[2 * i]);
                    self.set(a.out[k], 2 * i + 1, column[2 * i + 1]);
                }
            }
        }
        self.partials(a.partials, &sums, (a.chunks as usize).div_ceil(WARPS));
    }

    fn value_decode(&self, a: &ValueDecodeArgs) {
        let registers = 1 << a.bits;
        let weights: Vec<_> = (0..registers)
            .map(|k| self.get(a.constants, 2 + k))
            .collect();
        let cycles = (a.pairs as usize) << (a.cycle + 1);
        let mut columns: [Vec<F128>; 3] = std::array::from_fn(|_| Vec::new());
        for j in 0..cycles {
            let ([_, _, rd], store) = self.word(a.operands, j);
            columns[0].push(weights[rd]);
            columns[1].push(F128::from_raw(u128::from(store)));
            columns[2].push(self.get(a.inc, j));
        }
        for &bound in &a.bound[..a.cycle as usize] {
            let r = self.get(bound, 0);
            for column in &mut columns {
                *column = column.chunks(2).map(|p| bind(p[0], p[1], r)).collect();
            }
        }
        let mut sums = [F128::default(); 8];
        for i in 0..a.pairs as usize {
            let low = [0, 1, 2].map(|k| columns[k][2 * i]);
            let high = [0, 1, 2].map(|k| columns[k][2 * i + 1]);
            for k in (0..3).filter(|_| !a.out[0].is_null()) {
                self.set(a.out[k], 2 * i, low[k]);
                self.set(a.out[k], 2 * i + 1, high[k]);
            }
            let window = [a.lo_offset, u64::from(a.lo_bits), a.hi_offset];
            self.value_pair(a.constants, a.lt, window, i, low, high, &mut sums);
        }
        self.partials(a.partials, &sums, a.blocks as usize);
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the kernel's `value_pair`"
    )]
    fn value_pair(
        &self,
        constants: *const c_void,
        lt: *const c_void,
        [lo, lo_bits, hi]: [u64; 3],
        i: usize,
        low: [F128; 3],
        high: [F128; 3],
        sums: &mut [F128; 8],
    ) {
        let (lo, hi) = (
            lo as usize + 2 * (i & ((1 << lo_bits) - 1)),
            hi as usize + 2 * (i >> lo_bits),
        );
        let a = self.get(lt, hi) + self.get(lt, hi + 1) * self.get(lt, lo);
        let b = self.get(lt, hi + 1) * self.get(lt, lo + 1);
        let wa = self.get(constants, 0) * a + self.get(constants, 1);
        let one = F128::one();
        let linear = [
            (low[0], high[0]),
            (one + low[1], one + high[1]),
            (low[2], high[2]),
        ];
        let mut product = vec![one];
        for (zero, at_one) in linear {
            product = times_linear(&product, zero, zero + at_one);
        }
        for (k, &p) in product.iter().enumerate() {
            sums[k] += wa * p;
            sums[4 + k] += b * p;
        }
    }

    fn paired_decode(&self, a: &PairedDecodeArgs) {
        let weights = equality(&self.scalars(&a.address, a.bits as usize));
        let c: Vec<_> = (0..6).map(|op| self.get(a.coefficients, op)).collect();
        let registers = 1usize << a.bits;
        let chunk_len = a.chunk_len as usize;
        let cycles = a.chunks as usize * chunk_len;
        let mut cols: [Vec<F128>; 4] = std::array::from_fn(|_| vec![F128::default(); cycles]);
        for chunk in 0..a.chunks as usize {
            let mut state: Vec<_> = (0..registers)
                .map(|k| self.get(a.checkpoints, chunk * registers + k))
                .collect();
            let start = chunk * chunk_len;
            for offset in 0..chunk_len {
                let cycle = start + offset;
                let (regs, store, pair) = self.paired_word(a.operands, cycle);
                cols[0][cycle] = (0..3).map(|op| c[op] * weights[regs[op]]).sum();
                cols[1][cycle] = weights.iter().zip(&state).map(|(&w, &x)| w * x).sum();
                cols[2][cycle] = F128::from_raw(u128::from(pair));
                cols[3][cycle] = (0..3).map(|op| c[3 + op] * weights[regs[op] ^ 1]).sum();
                if !store {
                    state[regs[2]] += self.get(a.inc, cycle);
                }
                if pair {
                    state[regs[2] ^ 1] +=
                        self.load_inc_hi(a.directory, a.inc_hi, a.inc_map, cycle, a.live_gf);
                }
            }
        }
        for &bound in &a.bound[..a.cycle as usize] {
            let r = self.get(bound, 0);
            for col in &mut cols {
                *col = col.chunks(2).map(|p| bind(p[0], p[1], r)).collect();
            }
        }
        let window = [a.lo_offset, u64::from(a.lo_bits), a.hi_offset].map(|x| x as usize);
        let mut sums = [F128::default(); 4];
        for i in 0..cols[0].len() / 2 {
            let zero = [0, 1, 2, 3].map(|k| cols[k][2 * i]);
            let high = [0, 1, 2, 3].map(|k| cols[k][2 * i + 1]);
            paired_moments(&mut sums, self.split(a.eq, window, i), zero, high);
            if !a.out[0].is_null() {
                for k in 0..4 {
                    self.set(a.out[k], 2 * i, zero[k]);
                    self.set(a.out[k], 2 * i + 1, high[k]);
                }
            }
        }
        self.partials(a.partials, &sums, (a.chunks as usize).div_ceil(WARPS));
    }

    fn paired_value_decode(&self, a: &PairedValueDecodeArgs) {
        let registers = 1usize << a.bits;
        let weights: Vec<_> = (0..registers)
            .map(|k| self.get(a.constants, 2 + k))
            .collect();
        let cycles = (a.pairs as usize) << (a.cycle + 1);
        let mut cols: [Vec<F128>; 5] = std::array::from_fn(|_| Vec::with_capacity(cycles));
        for j in 0..cycles {
            let ([_, _, rd], store, pair) = self.paired_word(a.operands, j);
            cols[0].push(weights[rd]);
            cols[1].push(F128::from_raw(u128::from(store)));
            cols[2].push(self.get(a.inc, j));
            cols[3].push(weights[rd ^ 1]);
            cols[4].push(if pair {
                self.load_inc_hi(a.directory, a.inc_hi, a.inc_map, j, a.live_gf)
            } else {
                F128::default()
            });
        }
        for &bound in &a.bound[..a.cycle as usize] {
            let r = self.get(bound, 0);
            for col in &mut cols {
                *col = col.chunks(2).map(|p| bind(p[0], p[1], r)).collect();
            }
        }
        let mut sums = [F128::default(); 8];
        for i in 0..a.pairs as usize {
            let low = [0, 1, 2, 3, 4].map(|k| cols[k][2 * i]);
            let high = [0, 1, 2, 3, 4].map(|k| cols[k][2 * i + 1]);
            for k in (0..5).filter(|_| !a.out[0].is_null()) {
                self.set(a.out[k], 2 * i, low[k]);
                self.set(a.out[k], 2 * i + 1, high[k]);
            }
            let window = [a.lo_offset, u64::from(a.lo_bits), a.hi_offset];
            self.paired_value_pair(a.constants, a.lt, window, i, low, high, &mut sums);
        }
        self.partials(a.partials, &sums, a.blocks as usize);
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the kernel's `paired_value_pair`"
    )]
    fn paired_value_pair(
        &self,
        constants: *const c_void,
        lt: *const c_void,
        [lo, lo_bits, hi]: [u64; 3],
        i: usize,
        low: [F128; 5],
        high: [F128; 5],
        sums: &mut [F128; 8],
    ) {
        let (lo, hi) = (
            lo as usize + 2 * (i & ((1 << lo_bits) - 1)),
            hi as usize + 2 * (i >> lo_bits),
        );
        let a = self.get(lt, hi) + self.get(lt, hi + 1) * self.get(lt, lo);
        let b = self.get(lt, hi + 1) * self.get(lt, lo + 1);
        let wa = self.get(constants, 0) * a + self.get(constants, 1);
        let one = F128::one();
        let mut native = vec![one];
        for (z, o) in [
            (low[0], high[0]),
            (one + low[1], one + high[1]),
            (low[2], high[2]),
        ] {
            native = times_linear(&native, z, z + o);
        }
        let mut reflected = vec![one];
        for (z, o) in [(low[3], high[3]), (low[4], high[4])] {
            reflected = times_linear(&reflected, z, z + o);
        }
        for k in 0..4 {
            let p = native[k] + reflected.get(k).copied().unwrap_or_default();
            sums[k] += wa * p;
            sums[4 + k] += b * p;
        }
    }
}

fn paired_moments(sums: &mut [F128; 4], w: F128, zero: [F128; 4], high: [F128; 4]) {
    let [lo0, v0, p0, h0] = zero;
    let [dlo, dv, dp, dh] = [0, 1, 2, 3].map(|k| zero[k] + high[k]);
    let s0 = lo0 + p0 * h0;
    let s1 = dlo + p0 * dh + dp * h0;
    let s2 = dp * dh;
    sums[0] += w * v0 * s0;
    sums[1] += w * (v0 * s1 + dv * s0);
    sums[2] += w * (v0 * s2 + dv * s1);
    sums[3] += w * dv * s2;
}

/// `poly * (zero + slope X)`, coefficients low first.
pub(super) fn times_linear(poly: &[F128], zero: F128, slope: F128) -> Vec<F128> {
    let mut out = vec![F128::default(); poly.len() + 1];
    for (k, &c) in poly.iter().enumerate() {
        out[k] += c * zero;
        out[k + 1] += c * slope;
    }
    out
}

fn moments(sums: &mut [F128; 3], w: F128, zero: [F128; 2], high: [F128; 2]) {
    sums[0] += w * zero[0] * zero[1];
    sums[1] += w * (zero[0] + high[0]) * (zero[1] + high[1]);
    sums[2] += w * high[0] * high[1];
}

/// The chunk geometry and tables a checkpoint replay reads.
struct DecodeLike {
    operands: *const c_void,
    inc: *const c_void,
    checkpoints: *const c_void,
    chunk_len: usize,
    bits: u32,
}

impl DecodeLike {
    fn from_deltas(a: &DeltasArgs) -> Self {
        Self {
            operands: a.operands,
            inc: a.inc,
            checkpoints: a.checkpoints,
            chunk_len: a.chunk_len as usize,
            bits: a.bits,
        }
    }

    fn from_scan(a: &ScanArgs) -> Self {
        Self {
            operands: a.operands,
            inc: a.inc,
            checkpoints: a.checkpoints,
            chunk_len: a.chunk_len as usize,
            bits: a.bits,
        }
    }

    fn from_decode(a: &DecodeArgs) -> Self {
        Self {
            operands: a.operands,
            inc: a.inc,
            checkpoints: a.checkpoints,
            chunk_len: a.chunk_len as usize,
            bits: a.bits,
        }
    }
}

impl Kernels for Driver {
    unsafe fn launch(&self, launch: Launch<'_>, _: Handle) -> Status {
        if self.fail_at == Some(self.log.borrow().len()) {
            self.log.borrow_mut().push("failed");
            return ERROR_NO_DEVICE;
        }
        let name = self.launch_one(launch);
        self.log.borrow_mut().push(name);
        SUCCESS
    }
}

// keep: (c) 8-product cubic, cycle-0 boolean-S cubic, and paired cycle/value identities match direct polynomial multiplication
#[test]
fn cubic_and_paired_algebraic_identities_match_direct_products() {
    let one = F128::one();
    let zero = F128::default();
    let sample = |seed: u64| field(seed);

    for t in 0..64u64 {
        let base = t * 17 + 1;
        let (r0, r1) = if t.is_multiple_of(7) {
            (sample(base), sample(base))
        } else {
            (sample(base), sample(base + 1))
        };
        let (s0, s1) = (sample(base + 2), sample(base + 3));
        let (u0, u1) = (sample(base + 4), sample(base + 5));
        let (rr0, rr1) = (sample(base + 6), sample(base + 7));
        let (uh0, uh1) = if t.is_multiple_of(3) {
            (zero, zero)
        } else {
            (sample(base + 8), sample(base + 9))
        };

        // 8-product cubic identity (`value_pair`).
        let mut expected = vec![one];
        for (z, o) in [(r0, r1), (one + s0, one + s1), (u0, u1)] {
            expected = times_linear(&expected, z, z + o);
        }
        let (st0, st1) = (one + s0, one + s1);
        let (flat, steep, at1) = (r0 * st0, (r0 + r1) * (s0 + s1), r1 * st1);
        let mixed = at1 + flat + steep;
        let u_s = u0 + u1;
        let p0 = flat * u0;
        let p3 = steep * u_s;
        let p1 = mixed * u0 + flat * u_s;
        let p2 = at1 * u1 + p0 + p3 + p1;
        assert_eq!([p0, p1, p2, p3], expected.as_slice());

        // Cycle-0 boolean-S cubic identity (`value_pair_cycle0`).
        for (w0, w1) in [(false, false), (false, true), (true, false), (true, true)] {
            let bs0 = F128::from_raw(u128::from(!w0));
            let bs1 = F128::from_raw(u128::from(!w1));
            let mut exp0 = vec![one];
            for (z, o) in [(r0, r1), (one + bs0, one + bs1), (u0, u1)] {
                exp0 = times_linear(&exp0, z, z + o);
            }
            let got = if !w0 && !w1 {
                [zero; 4]
            } else {
                let q0 = r0 * u0;
                let (q1, q2) = if r0 == r1 {
                    (r0 * u_s, zero)
                } else {
                    let q2 = (r0 + r1) * u_s;
                    (r1 * u1 + q0 + q2, q2)
                };
                if w0 && w1 {
                    [q0, q1, q2, zero]
                } else if w0 {
                    [q0, q0 + q1, q1 + q2, q2]
                } else {
                    [zero, q0, q1, q2]
                }
            };
            assert_eq!(got, exp0.as_slice());
        }

        // Paired value 8+3 identity (`paired_value_pair`).
        let mut refl = vec![one];
        for (z, o) in [(rr0, rr1), (uh0, uh1)] {
            refl = times_linear(&refl, z, z + o);
        }
        let exp_paired: [F128; 4] =
            std::array::from_fn(|k| expected[k] + refl.get(k).copied().unwrap_or(zero));
        let (mut pp0, mut pp1, mut pp2, pp3) = (p0, p1, p2, p3);
        if uh0 != zero || uh1 != zero {
            let q0 = rr0 * uh0;
            let q2 = (rr0 + rr1) * (uh0 + uh1);
            let q1 = rr1 * uh1 + q0 + q2;
            pp0 += q0;
            pp1 += q1;
            pp2 += q2;
        }
        assert_eq!([pp0, pp1, pp2, pp3], exp_paired);

        // Paired cycle 8-product + zero-pair 3-product identity (`paired_cycle_pair`).
        let zero_col = [r0, u0, if t.is_multiple_of(3) { zero } else { s0 }, rr0];
        let high_col = [r1, u1, if t.is_multiple_of(3) { zero } else { s1 }, rr1];
        let mut exp_cyc = [zero; 4];
        paired_moments(&mut exp_cyc, one, zero_col, high_col);
        let got_cyc = if zero_col[2] == zero && high_col[2] == zero {
            let c0 = u0 * r0;
            let c2 = (u0 + u1) * (r0 + r1);
            [c0, u1 * r1 + c0 + c2, c2, zero]
        } else {
            let (p0c, dp) = (zero_col[2], zero_col[2] + high_col[2]);
            let (h0c, dh) = (zero_col[3], zero_col[3] + high_col[3]);
            let q0 = p0c * h0c;
            let s2 = dp * dh;
            let ph1 = high_col[2] * high_col[3];
            let cs0 = r0 + q0;
            let cs1 = (r0 + r1) + (ph1 + q0 + s2);
            let s_at1 = r1 + ph1;
            let c0 = u0 * cs0;
            let c3 = (u0 + u1) * s2;
            let c1 = u0 * cs1 + (u0 + u1) * cs0;
            let c2 = u1 * s_at1 + c0 + c3 + c1;
            [c0, c1, c2, c3]
        };
        assert_eq!(got_cyc, exp_cyc);
    }
}
