//! The host model of `cuda/device/router_cycles.cu` for the fake-driver tests:
//! device memory is one host arena at fake addresses, and each launch runs its
//! kernel's arithmetic there, in the kernel's order, and is logged. Block
//! partials follow the kernels' grid-stride assignment, so the finish reads
//! the same lanes it reads on the device. Nothing here can wait.

use std::cell::RefCell;

use jolt_field::{Field, F128};
use jolt_poly::{EqPolynomial, PointRef};

use super::state::{
    ACTIVE, ADDITIVE, CLAIM, FACTOR_CACHE, INVERSE, MESSAGE, PARTIALS, SCALAR, SCALE,
};
use super::{
    ConfigureArgs, EndpointArgs, FinishArgs, Handle, ImageArgs, Kernels, Launch, Raw, Region,
    RoundArgs, Status, TerminalArgs, COLUMNS, ENDPOINT_WORDS, FACTORS, FACTOR_CACHE_LEN, MAX_WORDS,
    REPLY, SCANNED_FIELDS, SHAPES, SUCCESS, THREADS,
};

use super::image::ENDPOINT_FIELDS;

const BASE: usize = 1 << 24;
const ZERO: F128 = F128::from_raw(0);
const ONE: F128 = F128::from_raw(1);
const ALPHA: F128 = F128::from_raw(2);
/// `kRoundSum` in the finish kernel: the status kind that the schedule receipt
/// decodes as `Failure::RoundSum`.
pub(super) const ROUND_SUM: u64 = 2;

/// The fake driver's arena and launch log.
#[derive(Default)]
pub(super) struct Driver {
    arena: RefCell<Vec<u8>>,
    pub(super) log: RefCell<Vec<&'static str>>,
    pub(super) rounds: RefCell<Vec<RoundArgs>>,
}

fn bind(lo: F128, hi: F128, r: F128) -> F128 {
    lo + r * (lo + hi)
}

// `rc_bank_index` in router_cycles.cu.
fn bank_index(entry: u64, stride: u64) -> u64 {
    let tile = stride.min(128);
    if tile < 4 {
        return entry;
    }
    let mask = tile - 1;
    (entry & !mask) + (entry & 3) * (tile / 4) + (entry & mask) / 4
}

impl Driver {
    /// Copies `bytes` to a fresh 16-byte aligned address.
    fn place(&self, bytes: &[u8]) -> usize {
        let mut arena = self.arena.borrow_mut();
        let start = arena.len().next_multiple_of(16);
        arena.resize(start, 0);
        arena.extend_from_slice(bytes);
        arena.push(0);
        BASE + start
    }

    pub(super) fn fields(&self, values: &[F128]) -> Region {
        let bytes: Vec<u8> = (values.iter())
            .flat_map(|v| v.to_raw().to_le_bytes())
            .collect();
        Region {
            address: self.place(&bytes),
            fields: values.len(),
            read_only: false,
        }
    }

    pub(super) fn zeros(&self, fields: usize) -> Region {
        self.fields(&vec![ZERO; fields])
    }

    pub(super) fn u64s(&self, values: &[u64]) -> Raw {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        Raw {
            address: self.place(&bytes),
            len: values.len(),
        }
    }

    pub(super) fn u32s(&self, values: &[u32]) -> Raw {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        Raw {
            address: self.place(&bytes),
            len: values.len(),
        }
    }

    fn bytes<const N: usize>(&self, address: u64, offset: u64) -> [u8; N] {
        let arena = self.arena.borrow();
        let at = address as usize - BASE + offset as usize;
        let mut out = [0; N];
        out.copy_from_slice(&arena[at..at + N]);
        out
    }

    pub(super) fn get(&self, address: u64, index: u64) -> F128 {
        F128::from_raw(u128::from_le_bytes(self.bytes(address, 16 * index)))
    }

    pub(super) fn set(&self, address: u64, index: u64, value: F128) {
        let mut arena = self.arena.borrow_mut();
        let at = address as usize - BASE + 16 * index as usize;
        arena[at..at + 16].copy_from_slice(&value.to_raw().to_le_bytes());
    }

    fn word(&self, address: u64, index: u64) -> u64 {
        u64::from_le_bytes(self.bytes(address, 8 * index))
    }

    fn half(&self, address: u64, index: u64) -> u32 {
        u32::from_le_bytes(self.bytes(address, 4 * index))
    }

    fn row_endpoints(layout: &ImageArgs, row: u64) -> u64 {
        layout.endpoints + 1 + ENDPOINT_FIELDS as u64 * row
    }

    fn lift(&self, image: u64, layout: &ImageArgs, word: u64) -> F128 {
        (0..8)
            .map(|b| self.get(image, layout.bytes + b * 256 + ((word >> (8 * b)) & 255)))
            .sum()
    }

    /// `rc_digit`: encoded digit `slot` of `cycle`.
    fn digit(&self, a: &RoundArgs, cycle: u64, slot: u32, row_digits: u64) -> u32 {
        if a.layout.endpoints != 0 {
            let rule = a.layout.selectors[slot as usize];
            let payload = u64::from(rule & 0x00ff_ffff);
            let bit = |column: u64| {
                let word = ((column / 256) * a.cycles + cycle) * 4 + column % 256 / 64;
                ((self.word(a.rows, word) >> (column % 64)) & 1) as u32
            };
            return match rule >> 24 {
                0 => u32::from(((row_digits >> (8 * payload)) & 255) as u8),
                1 => {
                    let column = payload & 0xffff;
                    let width = payload >> 16;
                    (1..(1 << width)).fold(0, |digit, encoded| {
                        digit ^ (bit(column + encoded - 1) * encoded as u32)
                    }) + 1
                }
                2 => bit(payload),
                _ => 0,
            };
        }
        let at = cycle * u64::from(a.layout.digits) + u64::from(slot);
        ((self.word(a.digits, at >> 2) >> (16 * (at & 3))) & 0xffff) as u32
    }

    /// `rc_cycle`: one cycle's lifted sources, scaled factors and scaled flag.
    fn cycle(&self, a: &RoundArgs, cycle: u64) -> [F128; COLUMNS] {
        let layout = &a.layout;
        let image = a.image;
        let mut v = [ZERO; COLUMNS];
        let row = u64::from(self.half(a.index, cycle));
        let resident = layout.endpoints != 0 && row < layout.row_count;
        let row_base = Self::row_endpoints(layout, row);
        let row_digits = if resident {
            self.get(image, row_base + 4).to_raw() as u64
        } else {
            0
        };
        for (s, value) in v.iter_mut().enumerate().take(SHAPES) {
            if row < layout.row_count {
                *value = self.get(image, layout.rows + row * SHAPES as u64 + s as u64);
            }
        }
        for w in 0..u64::from(layout.words) {
            let terms = layout.word_terms[w as usize];
            if terms == 0 {
                continue;
            }
            let word = self.word(a.words[w as usize], cycle);
            let lifted = self.lift(image, layout, word);
            for (s, value) in v.iter_mut().enumerate().take(SHAPES) {
                match (terms >> (2 * s)) & 3 {
                    1 => *value += lifted,
                    2 => {
                        let at = layout.coefficients + s as u64 * u64::from(layout.words) + w;
                        *value += self.get(image, at) * lifted;
                    }
                    _ => {}
                }
            }
        }
        for k in 0..layout.digits as usize {
            let len = u64::from(layout.digit_lens[k]);
            let e = u64::from(self.digit(a, cycle, k as u32, row_digits));
            if len == 0 || e >= len {
                continue;
            }
            for (s, value) in v.iter_mut().enumerate().take(SHAPES) {
                if layout.digit_shapes[k] & (1 << s) != 0 {
                    *value += self.get(image, layout.digit_tables[k] + s as u64 * len + e);
                }
            }
        }
        if layout.count_weights != 0 && (a.history_fault == 0 || self.half(a.history_fault, 0) == 0)
        {
            let variant = layout.sources[0] as usize;
            for f in 0..2 {
                if a.crossings[f] != 0
                    && (self.word(a.crossings[f], cycle >> 6) >> (cycle & 63)) & 1 != 0
                {
                    v[variant] += self.get(image, layout.count_weights + f as u64);
                }
            }
        }
        for f in 0..FACTORS {
            let e = self.digit(a, cycle, layout.factor_digit[f], row_digits);
            let len = layout.factor_lens[f] as usize;
            if (e as usize) < len {
                v[SHAPES + f] = if len <= FACTOR_CACHE_LEN {
                    self.get(
                        a.state,
                        (FACTOR_CACHE + f * FACTOR_CACHE_LEN) as u64 + u64::from(e),
                    )
                } else {
                    self.get(image, layout.factor_tables[f] + u64::from(e))
                        * self.get(a.state, (SCALE + f) as u64)
                };
            }
        }
        if layout.additive != 0 {
            let exit = if layout.endpoints != 0 {
                resident && self.get(image, row_base + 4).to_raw() >> 64 & 1 != 0
            } else {
                (self.word(a.flags, cycle >> 6) >> (cycle & 63)) & 1 == 1
            };
            if exit {
                v[COLUMNS - 1] = self.get(a.state, ADDITIVE as u64);
            }
        }
        v
    }

    fn weight(&self, a: &RoundArgs, pair: u64, first: u64) -> F128 {
        if pair == a.prefix_pairs {
            let coordinates: Vec<_> = (0..u64::from(a.pairs.ilog2()))
                .map(|bit| self.get(a.r_cycle, first + bit))
                .collect();
            EqPolynomial::suffix_sum(&PointRef::low_to_high(&coordinates), pair as usize)
        } else {
            let lo_mask = (1_u64 << a.lo_bits) - 1;
            self.get(a.eq, a.lo_offset + (pair & lo_mask))
                * self.get(a.eq, a.hi_offset + (pair >> a.lo_bits))
        }
    }

    fn fused(&self, a: &RoundArgs, active: u32, need_q1: bool) {
        let blocks = a.blocks as usize;
        let order = [0, 4, 2, 3, 1];
        if a.bound == 0 {
            let mut grids = vec![[[ZERO; REPLY]; REPLY]; blocks];
            for p in 0..a.pairs.min(a.prefix_pairs + 1) {
                let quad: [_; 4] = std::array::from_fn(|i| self.cycle(a, 4 * p + i as u64));
                let weight = self.weight(a, p, 2);
                let grid = &mut grids[(p / (THREADS / 4)) as usize % blocks];
                for x in 0..REPLY {
                    let half = |i: usize| {
                        std::array::from_fn(|j| {
                            if x == 4 {
                                quad[i][j] + quad[i + 1][j]
                            } else {
                                at(&quad[i], &quad[i + 1], j, x)
                            }
                        })
                    };
                    let roles = if x == 4 { active & 6 } else { active };
                    let values = nodes(&half(0), &half(2), &a.layout, roles, true);
                    for (slot, y) in order.into_iter().enumerate() {
                        let row = &mut grid[y];
                        row[x] += weight * values[slot];
                    }
                }
            }
            for (i, value) in grids.iter().flatten().flatten().enumerate() {
                self.set(a.read, i as u64, *value);
            }
        }
        let draw = if a.bound == 0 {
            self.get(a.r_cycle, 1)
        } else {
            self.get(a.draws[0], 0)
        };
        for b in 0..blocks {
            let get = |x: usize, y: usize| self.get(a.read, ((b * REPLY + y) * REPLY + x) as u64);
            for (slot, t) in order.into_iter().enumerate() {
                let value = if slot == 4 && !need_q1 {
                    ZERO
                } else if a.bound == 0 {
                    bind(get(t, 0), get(t, 1), draw)
                } else {
                    let delta = [draw, draw + ONE, draw + ALPHA, draw + ALPHA + ONE];
                    let finite = (0..4)
                        .map(|i| {
                            let basis = (0..4)
                                .filter(|&j| j != i)
                                .map(|j| delta[j])
                                .product::<F128>();
                            get(i, t) * basis
                        })
                        .sum::<F128>();
                    finite * F128::from_raw(0x7fff_ffff_ffff_ffff_ffff_ffff_ffff_ffc1)
                        + get(4, t) * delta.into_iter().product::<F128>()
                };
                self.set(a.state, (PARTIALS + b * REPLY + slot) as u64, value);
            }
        }
    }

    fn round(&self, a: &RoundArgs) {
        let bound = if a.decoded != 0 { a.bound } else { 1 };
        let weights: Vec<F128> = (0..1_u32 << bound)
            .map(|i| {
                (0..bound)
                    .map(|j| {
                        let r = self.get(a.draws[j as usize], 0);
                        if (i >> j) & 1 == 1 {
                            r
                        } else {
                            r + ONE
                        }
                    })
                    .product()
            })
            .collect();
        let active = self.get(a.state, ACTIVE as u64).to_raw() as u32;
        let need_q1 = self.get(a.r_cycle, 0) == ZERO
            || self.get(a.state, SCALAR as u64) == ZERO
            || (bound != 0
                && ONE + self.get(a.r_cycle - 16, 0) + self.get(a.draws[bound as usize - 1], 0)
                    == ZERO);
        if a.decoded != 0 && bound < 2 && a.cycles >= 8 {
            self.fused(a, active, need_q1);
            return;
        }
        let columns = COLUMNS - usize::from(a.layout.additive == 0);
        let mut sums = vec![[ZERO; REPLY]; a.blocks as usize];
        for p in 0..a.pairs.min(a.prefix_pairs + 1) {
            let mut halves = [[ZERO; COLUMNS]; 2];
            for (h, half) in halves.iter_mut().enumerate() {
                let entry = 2 * p + h as u64;
                if a.decoded != 0 && bound <= 2 {
                    let first = entry << bound;
                    let low = self.cycle(a, first);
                    *half = match bound {
                        0 => low,
                        1 => {
                            let high = self.cycle(a, first + 1);
                            let r = self.get(a.draws[0], 0);
                            std::array::from_fn(|j| bind(low[j], high[j], r))
                        }
                        _ => {
                            let b = self.cycle(a, first + 1);
                            let c = self.cycle(a, first + 2);
                            let d = self.cycle(a, first + 3);
                            let r = self.get(a.draws[0], 0);
                            let s = self.get(a.draws[1], 0);
                            std::array::from_fn(|j| {
                                bind(bind(low[j], b[j], r), bind(c[j], d[j], r), s)
                            })
                        }
                    };
                } else if a.decoded != 0 {
                    let span = 1_u64 << a.bound;
                    for i in 0..span {
                        let v = self.cycle(a, entry * span + i);
                        for (acc, value) in half.iter_mut().zip(v) {
                            *acc += if a.bound == 0 {
                                value
                            } else {
                                weights[i as usize] * value
                            };
                        }
                    }
                } else {
                    let r = self.get(a.draws[0], 0);
                    for (j, acc) in half.iter_mut().enumerate().take(columns) {
                        let at = j as u64 * a.read_stride;
                        *acc = bind(
                            self.get(
                                a.read,
                                at + bank_index((2 * entry).min(a.read_last), a.read_stride),
                            ),
                            self.get(
                                a.read,
                                at + bank_index((2 * entry + 1).min(a.read_last), a.read_stride),
                            ),
                            r,
                        );
                    }
                }
                if a.write != 0 {
                    for (j, &value) in half.iter().enumerate().take(columns) {
                        self.set(
                            a.write,
                            j as u64 * a.write_stride + bank_index(entry, a.write_stride),
                            value,
                        );
                    }
                }
            }
            let nodes = nodes(&halves[0], &halves[1], &a.layout, active, need_q1);
            let weight = self.weight(a, p, 1);
            let per_block = if a.decoded != 0 && bound == 2 {
                THREADS / 4
            } else {
                THREADS
            };
            let block = &mut sums[(p / per_block % u64::from(a.blocks)) as usize];
            for (sum, node) in block.iter_mut().zip(nodes) {
                *sum += weight * node;
            }
        }
        for (b, block) in sums.iter().enumerate() {
            for (k, &sum) in block.iter().enumerate() {
                let at = PARTIALS + b * REPLY + k;
                self.set(a.state, at as u64, sum);
            }
        }
    }

    /// `rc_configure_kernel`.
    fn configure(&self, a: &ConfigureArgs) {
        let s = |field: usize, value: F128| self.set(a.state, field as u64, value);
        let coefficient: [F128; SHAPES] =
            std::array::from_fn(|r| self.get(a.coefficients[a.sources[r] as usize], 0));
        let active = (0..SHAPES)
            .filter(|&r| coefficient[r] != ZERO)
            .fold(0_u128, |bits, r| bits | 1 << r);
        let scaled = |role: u32| -> (F128, F128) {
            coefficient
                .get(role as usize)
                .and_then(|&c| Some((c, c.inverse()?)))
                .unwrap_or((ONE, ONE))
        };
        for f in 0..FACTORS {
            let (scale, inverse) = scaled(a.kind[f]);
            s(SCALE + f, scale);
            s(INVERSE + f, inverse);
            let len = a.factor_lens[f] as usize;
            if len <= FACTOR_CACHE_LEN {
                for e in 0..len {
                    let value = self.get(a.image, a.factor_tables[f] + e as u64);
                    s(FACTOR_CACHE + f * FACTOR_CACHE_LEN + e, value * scale);
                }
            }
        }
        let (scale, inverse) = scaled(a.additive_role);
        s(ADDITIVE, scale);
        s(ADDITIVE + 1, inverse);
        s(ACTIVE, F128::from_raw(active));
        s(SCALAR, ONE);
        let claim = (0..SHAPES)
            .map(|k| self.get(a.coefficients[k], 0) * self.get(a.claims, k as u64))
            .sum();
        s(CLAIM, claim);
        for k in 0..6 {
            s(MESSAGE + k, ZERO);
        }
    }

    fn evaluate(&self, address: u64, at: usize, len: usize, x: F128) -> F128 {
        (0..len).rev().fold(ZERO, |value, k| {
            value * x + self.get(address, (at + k) as u64)
        })
    }

    /// `rc_finish_kernel`.
    fn finish(&self, a: &FinishArgs) {
        let get = |field: usize| self.get(a.state, field as u64);
        let set = |field: usize, value: F128| self.set(a.state, field as u64, value);
        let reply: [F128; REPLY] = std::array::from_fn(|k| {
            (0..a.blocks as usize)
                .map(|b| get(PARTIALS + b * REPLY + k))
                .sum()
        });
        let (mut claim, mut scalar) = (get(CLAIM), get(SCALAR));
        if a.round != 0 {
            let r = self.get(a.bind, 0);
            claim = self.evaluate(a.state, MESSAGE, 6, r);
            scalar *= ONE + self.get(a.r_cycle, u64::from(a.round) - 1) + r;
        }
        let l1 = scalar * self.get(a.r_cycle, u64::from(a.round));
        let l0 = scalar + l1;
        let [q0, leading, qa, qb, reply_q1] = [0, 1, 2, 3, 4].map(|k| reply[k]);
        let q1 = if let Some(inverse) = l1.inverse() {
            (claim + l0 * q0) * inverse
        } else {
            let clear = self.get(a.status, 0).to_raw() as u64 == 0;
            if l0 * q0 + claim != ZERO && clear {
                let status = u128::from(ROUND_SUM) << 64 | u128::from(a.op + 1);
                self.set(a.status, 0, F128::from_raw(status));
            }
            reply_q1
        };
        let raw = |[lo, hi]: [u64; 2]| F128::from_raw(u128::from(hi) << 64 | u128::from(lo));
        let (inv_a, inv_a1, a4) = (raw(a.inv_a), raw(a.inv_a1), raw(a.a4));
        let p0 = q0;
        let p1 = q1 + leading;
        let pa = qa + leading * a4;
        let pb = qb + leading * (a4 + ONE);
        let f01 = p1 + p0;
        let f12 = (pa + p1) * inv_a1;
        let f23 = pb + pa;
        let f012 = (f12 + f01) * inv_a;
        let f123 = (f23 + f12) * inv_a;
        let f0123 = (f123 + f012) * inv_a1;
        let q = [
            p0,
            f01 + f012 + ALPHA * f0123,
            f012 + (ALPHA + ONE) * f0123,
            f0123,
            leading,
        ];
        let slope = l0 + l1;
        let mut m = [ZERO; 6];
        for (k, &c) in q.iter().enumerate() {
            m[k] += c * l0;
            m[k + 1] += c * slope;
        }
        for (k, &c) in m.iter().enumerate() {
            set(MESSAGE + k, c);
        }
        set(CLAIM, claim);
        set(SCALAR, scalar);
        self.set(a.out, 0, m[0]);
        for (k, &c) in m.iter().enumerate().skip(2) {
            self.set(a.out, k as u64 - 1, c);
        }
        self.set(a.out, 5, m[1]);
    }

    fn endpoint(&self, a: &EndpointArgs) {
        let mut sums = [ZERO; SCANNED_FIELDS];
        let coordinates: Vec<_> = a.draws[..a.log_t as usize]
            .iter()
            .map(|&draw| self.get(draw, 0))
            .collect();
        let point = PointRef::low_to_high(&coordinates);
        let weights = super::equality(&coordinates);
        let history_ok = a.history_fault == 0 || self.half(a.history_fault, 0) == 0;
        let rows = a.layout.row_count;
        let use_hist = a.hist != 0
            && rows > 0
            && rows <= a.hist_cap
            && a.prefix >= 256
            && a.prefix >= 4 * rows;
        if use_hist {
            for k in 0..rows {
                self.set(a.hist, k, ZERO);
            }
        }
        for cycle in 0..a.cycles.min(a.prefix + 1) {
            let weight = if cycle == a.prefix {
                EqPolynomial::suffix_sum(&point, cycle as usize)
            } else {
                weights[cycle as usize]
            };
            for (word, sum) in sums.iter_mut().enumerate().take(a.words_len as usize) {
                *sum += weight * self.lift(a.image, &a.layout, self.word(a.words[word], cycle));
            }
            let row = u64::from(self.half(a.index, cycle));
            if row < rows {
                if use_hist {
                    let prev = self.get(a.hist, row);
                    self.set(a.hist, row, prev + weight);
                } else {
                    let base = Self::row_endpoints(&a.layout, row);
                    for (w, sum) in sums[MAX_WORDS..ENDPOINT_WORDS].iter_mut().enumerate() {
                        *sum += weight * self.get(a.image, base + w as u64);
                    }
                    if self.get(a.image, base + 4).to_raw() >> 64 & 2 != 0 {
                        sums[ENDPOINT_WORDS] += weight;
                    }
                }
            }
            if history_ok {
                for f in 0..2 {
                    if a.crossings[f] != 0
                        && (self.word(a.crossings[f], cycle >> 6) >> (cycle & 63)) & 1 != 0
                    {
                        sums[ENDPOINT_WORDS + 1 + f] += weight;
                    }
                }
            }
        }
        if use_hist {
            for k in 0..rows {
                let h = self.get(a.hist, k);
                if h == ZERO {
                    continue;
                }
                let base = Self::row_endpoints(&a.layout, k);
                for (w, sum) in sums[MAX_WORDS..ENDPOINT_WORDS].iter_mut().enumerate() {
                    *sum += h * self.get(a.image, base + w as u64);
                }
                if self.get(a.image, base + 4).to_raw() >> 64 & 2 != 0 {
                    sums[ENDPOINT_WORDS] += h;
                }
            }
        }
        for (word, &value) in sums.iter().enumerate() {
            self.set(a.scratch, word as u64, value);
        }
        let low_bits = (a.log_t / 2) as usize;
        let eq_lo = super::equality(&coordinates[..low_bits]);
        let eq_hi = super::equality(&coordinates[low_bits..]);
        for (i, &value) in eq_lo.iter().chain(&eq_hi).enumerate() {
            self.set(a.scratch, (SCANNED_FIELDS + i) as u64, value);
        }
    }

    /// `rc_terminal_kernel`.
    fn terminal(&self, a: &TerminalArgs) {
        let r = self.get(a.bind, 0);
        for lane in 0..a.len {
            let mut column = (a.first + lane) as usize;
            if a.endpoint != 0 {
                let code = a.codes[lane as usize];
                if code == u32::MAX {
                    continue;
                }
                let code = code as usize;
                if code < SCANNED_FIELDS {
                    self.set(a.out, u64::from(lane), self.get(a.endpoint, code as u64));
                    continue;
                }
                if code == SCANNED_FIELDS {
                    let variant = u64::from(a.layout.sources[0]);
                    let words = u64::from(a.layout.words);
                    let at = variant * a.stride;
                    let mut value = bind(
                        self.get(a.bank, at),
                        self.get(a.bank, at + bank_index(1, a.stride)),
                        r,
                    ) + self.get(a.image, a.layout.endpoints);
                    for w in (0..words).filter(|&w| w != u64::from(a.layout.inc_word)) {
                        value += self.get(a.image, a.layout.coefficients + variant * words + w)
                            * self.get(a.endpoint, w);
                    }
                    let coefficients = Self::row_endpoints(&a.layout, a.layout.row_count);
                    for w in 0..(ENDPOINT_WORDS - MAX_WORDS) as u64 {
                        value += self.get(a.image, coefficients + w)
                            * self.get(a.endpoint, MAX_WORDS as u64 + w);
                    }
                    if a.layout.count_weights != 0 {
                        for f in 0..2_u64 {
                            value += self.get(a.image, a.layout.count_weights + f)
                                * self.get(a.endpoint, ENDPOINT_WORDS as u64 + 1 + f);
                        }
                    }
                    self.set(a.out, u64::from(lane), value);
                    continue;
                }
                column = code - SCANNED_FIELDS - 1 + SHAPES;
            }
            if column >= COLUMNS {
                continue;
            }
            let at = column as u64 * a.stride;
            let mut value = bind(
                self.get(a.bank, at),
                self.get(a.bank, at + bank_index(1, a.stride)),
                r,
            );
            if (SHAPES..SHAPES + FACTORS).contains(&column) {
                value *= self.get(a.state, (INVERSE + column - SHAPES) as u64);
            } else if column == COLUMNS - 1 {
                value *= self.get(a.state, ADDITIVE as u64 + 1);
            }
            self.set(a.out, u64::from(lane), value);
        }
    }
}

/// `rc_at`: a column at node `t` of `{0, 1, α, α + 1}` from its pair.
fn at(lo: &[F128; COLUMNS], hi: &[F128; COLUMNS], column: usize, t: usize) -> F128 {
    let (l, h) = (lo[column], hi[column]);
    let d = l + h;
    match t {
        0 => l,
        1 => h,
        2 => l + ALPHA * d,
        _ => l + ALPHA * d + d,
    }
}

/// `rc_nodes`: one pair's `[q(0), leading, q(α), q(α + 1), q(1)]`.
fn nodes(
    lo: &[F128; COLUMNS],
    hi: &[F128; COLUMNS],
    layout: &ImageArgs,
    active: u32,
    need_q1: bool,
) -> [F128; REPLY] {
    let src = layout.sources.map(|s| s as usize);
    let fac = layout.columns.map(|c| SHAPES + c as usize);
    let on = |role: u32| active & (1 << role) != 0;
    let mut out = [ZERO; REPLY];
    for (slot, t) in [(0, 0), (2, 2), (3, 3), (4, 1)] {
        if slot == 4 && !need_q1 {
            continue;
        }
        let v = |column: usize| at(lo, hi, column, t);
        let mut total = ZERO;
        if on(0) {
            total += v(src[0]) * v(fac[0]);
        }
        if on(1) || on(2) {
            let pair = v(fac[1]) * v(fac[2]);
            let mut trio = ZERO;
            if on(1) {
                trio = v(src[1]) * v(fac[3]);
            }
            if on(2) {
                trio += v(src[2]) * v(fac[4]);
            }
            total += pair * trio;
        }
        if on(3) {
            total += v(src[3]) * v(fac[1]) * v(fac[5]);
        }
        if on(4) {
            let mut selector = v(fac[6]) * v(fac[7]);
            if layout.additive != 0 {
                selector += v(COLUMNS - 1);
            }
            total += v(src[4]) * selector;
        }
        out[slot] = total;
    }
    if on(1) || on(2) {
        let slope = |column: usize| lo[column] + hi[column];
        let pair = slope(fac[1]) * slope(fac[2]);
        let mut trio = ZERO;
        if on(1) {
            trio = slope(src[1]) * slope(fac[3]);
        }
        if on(2) {
            trio += slope(src[2]) * slope(fac[4]);
        }
        out[1] = pair * trio;
    }
    out
}

impl Kernels for Driver {
    unsafe fn launch(&self, launch: Launch<'_>, _: Handle) -> Status {
        let name = match launch {
            Launch::Configure(args) => {
                self.configure(args);
                "configure"
            }
            Launch::Round(args) => {
                self.rounds.borrow_mut().push(*args);
                self.round(args);
                "round"
            }
            Launch::Finish(args) => {
                self.finish(args);
                "finish"
            }
            Launch::Endpoint(args) => {
                self.endpoint(args);
                "endpoint"
            }
            Launch::Terminal(args) => {
                self.terminal(args);
                "terminal"
            }
        };
        self.log.borrow_mut().push(name);
        SUCCESS
    }
}
