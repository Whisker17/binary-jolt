//! The CPU host model of `cuda/device/ram.cu`: device memory is one host arena
//! at fake addresses, and each launch runs its kernel's arithmetic there and is
//! logged. It cannot wait, so a step that would need a host wait cannot run on it.
//!
//! Field sums are exact, so the model sums each launch in one block; the
//! device's block partials reduce to the same fields. The model still checks
//! the device's preconditions: a point-table lookup past the table traps, and a
//! reduction that starts with a nonzero counter elects the wrong last block.
//! Either fails the launch with [`LAUNCH_FAILURE`].

use std::cell::{Cell, RefCell};
use std::ffi::{c_int, c_void};

use jolt_field::{One, F128};

use super::cycle::STORE;
use super::{
    ChunkArgs, Kernels, Launch, Mode, PairArgs, PointArgs, SourceArgs, TerminalArgs, ValueArgs,
    WordsArgs, CHUNK, COUNTER, CYCLE,
};
use crate::device::ffi::SUCCESS;
use crate::device::schedule::outer::message;

/// The first fake address of a [`HostArena`].
pub const BASE: usize = 1 << 20;

/// The status a trapped kernel leaves, `cudaErrorLaunchFailure`. The device
/// reports it when the run next synchronizes; the model returns it at once.
pub const LAUNCH_FAILURE: c_int = 719;

const ZERO: F128 = F128::from_raw(0);

/// Fake device memory and the log of the launches run on it.
#[derive(Default)]
pub struct HostArena {
    cells: RefCell<Vec<F128>>,
    log: RefCell<Vec<&'static str>>,
    /// Whether the running launch broke a device precondition.
    fault: Cell<bool>,
}

/// `low + r (low + high)`.
fn bind(low: F128, high: F128, r: F128) -> F128 {
    low + r * (low + high)
}

/// `eq(r, bit)` for one coordinate.
fn eq_bit(r: F128, bit: bool) -> F128 {
    if bit {
        r
    } else {
        F128::one() + r
    }
}

/// The scratch's state fields: scalar, `α`, `β`, protection weight, base.
fn state_index(index: usize) -> usize {
    COUNTER + 1 + index
}

impl HostArena {
    /// Allocates `values` and returns their fake address.
    pub fn alloc(&self, values: &[F128]) -> usize {
        let mut cells = self.cells.borrow_mut();
        let address = BASE + cells.len() * size_of::<F128>();
        cells.extend_from_slice(values);
        address
    }

    /// Field `index` at fake address `at`.
    pub fn get(&self, at: *const c_void, index: usize) -> F128 {
        let cells = self.cells.borrow();
        let at = (at.addr() - BASE) / size_of::<F128>() + index;
        cells.get(at).copied().unwrap_or(ZERO)
    }

    /// Writes field `index` at fake address `at`.
    pub fn set(&self, at: *const c_void, index: usize, value: F128) {
        let at = (at.addr() - BASE) / size_of::<F128>() + index;
        if let Some(cell) = self.cells.borrow_mut().get_mut(at) {
            *cell = value;
        }
    }

    /// The launches run so far, in order, leaving the log empty.
    pub fn take_log(&self) -> Vec<&'static str> {
        self.log.take()
    }

    /// Entry `index` of the `u64` words packed two per field at `at`.
    fn word(&self, at: *const c_void, index: usize) -> u64 {
        (self.get(at, index / 2).to_raw() >> (64 * (index % 2))) as u64
    }

    fn lift(&self, weights: *const c_void, word: u64) -> F128 {
        (0..64)
            .filter(|bit| word >> bit & 1 == 1)
            .map(|bit| self.get(weights, bit))
            .sum()
    }

    /// `eq(point, address)` from a point table over `bits` coordinates, `lo`
    /// of them low. A wider address faults, as the device traps on it.
    fn weight(&self, table: *const c_void, lo: u32, bits: u32, address: u64) -> F128 {
        if address >> bits != 0 {
            self.fault.set(true);
            return ZERO;
        }
        let low = address & ((1 << lo) - 1);
        self.get(table, low as usize) * self.get(table, (1 << lo) + (address >> lo) as usize)
    }

    /// A grid reduction over `scratch`: the device elects its last block with
    /// the counter's low word, which must start at zero.
    fn reduce(&self, scratch: *const c_void) {
        if self.get(scratch, COUNTER).to_raw() as u32 != 0 {
            self.fault.set(true);
        }
    }

    fn state(&self, scratch: *const c_void, index: usize) -> F128 {
        self.get(scratch, state_index(index))
    }

    fn set_state(&self, scratch: *const c_void, index: usize, value: F128) {
        self.set(scratch, state_index(index), value);
    }

    /// `(addr, store, ra Inc)` of cycle `j`.
    fn cycle(&self, source: &SourceArgs, j: usize) -> (F128, bool, F128) {
        let word = self.word(source.words, j);
        let store = word & STORE != 0;
        let ra = self.weight(
            source.weights,
            source.point_lo,
            source.point_bits,
            word & !STORE,
        );
        (ra, store, self.get(source.extra, j))
    }

    /// Every source entry `[P, Q]`: `[M, D]` of the output check or `[ra, Val]`
    /// of the cycle rounds.
    fn entries(&self, source: &SourceArgs, scratch: *const c_void) -> Vec<[F128; 2]> {
        let entries = source.entries as usize;
        if source.kind != CYCLE {
            return (0..entries as u64)
                .map(|k| {
                    let inside = (source.start..source.end).contains(&k);
                    let io = if inside {
                        self.word(source.extra, (k - source.start) as usize)
                    } else {
                        0
                    };
                    let word = self.word(source.words, k as usize) ^ io;
                    [
                        F128::from_raw(u128::from(inside)),
                        self.lift(source.weights, word),
                    ]
                })
                .collect();
        }
        let pw = self.state(scratch, 3);
        let mut value = ZERO;
        (0..entries)
            .map(|j| {
                if j % CHUNK == 0 {
                    value = self.get(source.chunks, j / CHUNK);
                }
                let (ra, store, inc) = self.cycle(source, j);
                let mut entry = value;
                if store {
                    entry += pw * inc;
                    value += ra * inc;
                }
                [ra, entry]
            })
            .collect()
    }

    fn pair(&self, args: &PairArgs) {
        self.reduce(args.scratch);
        let r = self.challenge(args.challenge);
        let source = if args.mode == Mode::Fused as u32 {
            Vec::new()
        } else {
            self.entries(&args.source, args.scratch)
        };
        let level = |column: usize, k: usize| -> F128 {
            match args.mode {
                m if m == Mode::Decode as u32 => source[k][column],
                m if m == Mode::DecodeBind as u32 => {
                    bind(source[2 * k][column], source[2 * k + 1][column], r)
                }
                _ => bind(
                    self.get(args.a[column], 2 * k),
                    self.get(args.a[column], 2 * k + 1),
                    r,
                ),
            }
        };
        let to = if args.mode == Mode::Fused as u32 {
            args.b
        } else {
            args.a
        };
        let write = args.mode == Mode::Fused as u32 || args.write != 0;
        let mut sums = [ZERO; 3];
        for i in 0..args.pairs as usize {
            let zero = [level(0, 2 * i), level(1, 2 * i)];
            let one = [level(0, 2 * i + 1), level(1, 2 * i + 1)];
            if write {
                for column in 0..2 {
                    self.set(to[column], 2 * i, zero[column]);
                    self.set(to[column], 2 * i + 1, one[column]);
                }
            }
            let low = i & ((1 << args.lo_bits) - 1);
            let weight = self.get(args.eq, args.lo_offset as usize + low)
                * self.get(args.eq, args.hi_offset as usize + (i >> args.lo_bits));
            sums[0] += weight * zero[0] * zero[1];
            sums[1] += weight * (zero[0] + one[0]) * (zero[1] + one[1]);
            sums[2] += weight * one[0] * one[1];
        }
        let round = args.round as usize;
        let scalar = if round == 0 {
            F128::one()
        } else {
            self.state(args.scratch, 0) * (F128::one() + self.get(args.point, round - 1) + r)
        };
        self.set_state(args.scratch, 0, scalar);
        let tau = self.get(args.point, round);
        let coefficient = self.get(args.coefficient, 0);
        for (k, c) in message(sums, scalar, tau, coefficient)
            .into_iter()
            .enumerate()
        {
            self.set(args.out, k, c);
        }
    }

    fn challenge(&self, at: *const c_void) -> F128 {
        if at.is_null() {
            ZERO
        } else {
            self.get(at, 0)
        }
    }

    fn terminal(&self, args: &TerminalArgs) {
        let r = self.get(args.challenge, 0);
        let lanes = args.lanes as usize;
        for (lane, &table) in args.tables.iter().enumerate().take(lanes) {
            let mut value = bind(self.get(table, 0), self.get(table, 1), r);
            if lane + 1 == lanes && !args.extra.is_null() {
                value += self.get(args.extra, 0);
            }
            self.set(args.out, lane, value);
        }
    }

    fn point(&self, args: &PointArgs) {
        let draws: Vec<_> = (args.draws.iter().take(args.bits as usize))
            .map(|&draw| self.get(draw, 0))
            .collect();
        let (low, high) = draws.split_at(args.lo_bits as usize);
        let mut at = 0;
        for half in [low, high] {
            for x in 0..1usize << half.len() {
                let value = (half.iter().enumerate())
                    .map(|(k, &r)| eq_bit(r, x >> k & 1 == 1))
                    .product();
                self.set(args.table, at, value);
                at += 1;
            }
        }
        if args.pw.is_null() {
            return;
        }
        let less = |end: u64| -> F128 {
            if end >> draws.len() != 0 {
                return F128::one();
            }
            draws.iter().enumerate().fold(ZERO, |lt, (k, &a)| {
                if end >> k & 1 == 1 {
                    F128::one() + a + a * lt
                } else {
                    (F128::one() + a) * lt
                }
            })
        };
        let mask: F128 = (0..args.range_count as usize)
            .map(|k| {
                let range = self.get(args.ranges, k).to_raw();
                less((range >> 64) as u64) + less(range as u64)
            })
            .sum();
        self.set(args.pw, 0, self.get(args.gamma, 0) * mask);
    }

    fn words(&self, args: &WordsArgs) {
        self.reduce(args.scratch);
        let sum = (0..args.count as usize)
            .map(|i| {
                let (address, word) = if args.dense != 0 {
                    (args.start + i as u64, self.word(args.words, i))
                } else {
                    let pair = self.get(args.words, i).to_raw();
                    (pair as u64, (pair >> 64) as u64)
                };
                let weight = self.weight(args.table, args.point_lo, args.point_bits, address);
                weight * self.lift(args.weights, word)
            })
            .sum();
        self.set(args.dest, 0, sum);
    }

    fn chunks(&self, args: &ChunkArgs) {
        let source = &args.source;
        if args.scan == 0 {
            for chunk in 0..args.chunks as usize {
                let cycles = chunk * CHUNK..((chunk + 1) * CHUNK).min(source.entries as usize);
                let sum = cycles
                    .map(|j| match self.cycle(source, j) {
                        (ra, true, inc) => ra * inc,
                        _ => ZERO,
                    })
                    .sum();
                self.set(source.chunks, chunk, sum);
            }
            return;
        }
        let mut running = self.state(args.scratch, 4);
        for chunk in 0..args.chunks as usize {
            let total = self.get(source.chunks, chunk);
            self.set(source.chunks, chunk, running);
            running += total;
        }
    }

    fn value(&self, args: &ValueArgs) {
        self.reduce(args.scratch);
        let one = F128::one();
        let round = args.round as usize;
        let (mut alpha, mut beta) = (ZERO, one);
        let r = self.challenge(args.challenge);
        if round > 0 {
            let previous = self.get(args.point, round - 1);
            alpha = (one + r) * previous + (one + r + previous) * self.state(args.scratch, 1);
            beta = self.state(args.scratch, 2) * (one + previous + r);
        }
        let r0 = self.challenge(args.challenge0);
        let shared = !args.shared_su[0].is_null();
        let decode = |j: usize| -> [F128; 3] {
            let word = self.word(args.trace, j);
            let store = word & STORE != 0;
            let ra = self.weight(args.weights, args.point_lo, args.point_bits, word & !STORE);
            [ra, F128::from_raw(u128::from(store)), self.get(args.inc, j)]
        };
        let level = |column: usize, k: usize| -> F128 {
            if shared
                && column > 0
                && (args.mode == Mode::DecodeBind2 as u32 || args.mode == Mode::Fused as u32)
            {
                return self.get(args.shared_su[column - 1], k);
            }
            match args.mode {
                m if m == Mode::Decode as u32 => decode(k)[column],
                m if m == Mode::DecodeBind as u32 => {
                    bind(decode(2 * k)[column], decode(2 * k + 1)[column], r)
                }
                m if m == Mode::DecodeBind2 as u32 => {
                    let lo = bind(decode(4 * k)[column], decode(4 * k + 1)[column], r0);
                    let hi = bind(decode(4 * k + 2)[column], decode(4 * k + 3)[column], r0);
                    bind(lo, hi, r)
                }
                _ => bind(
                    self.get(args.a[column], 2 * k),
                    self.get(args.a[column], 2 * k + 1),
                    r,
                ),
            }
        };
        let to = if args.mode == Mode::Fused as u32 || args.mode == Mode::DecodeBind2 as u32 {
            args.b
        } else {
            args.a
        };
        let write = args.mode == Mode::Fused as u32
            || args.mode == Mode::DecodeBind2 as u32
            || args.write != 0;
        let [c_val, c_final, c_weight] = [0, 1, 2].map(|k| self.get(args.params, k));
        let r_m = self.get(args.point, round);
        let (la, lb) = (args.la as usize, args.lb as usize);
        let (ea, eb) = (args.ea as usize, args.eb as usize);
        let mut sums = [ZERO; 5];
        for i in 0..args.pairs as usize {
            let zero: [F128; 3] = std::array::from_fn(|c| level(c, 2 * i));
            let one_: [F128; 3] = std::array::from_fn(|c| level(c, 2 * i + 1));
            if write {
                let cols = if shared { 1 } else { 3 };
                for column in 0..cols {
                    self.set(to[column], 2 * i, zero[column]);
                    self.set(to[column], 2 * i + 1, one_[column]);
                }
            }
            let (low, high) = (i & ((1 << la) - 1), i >> la);
            let e_b = self.get(args.suffix, eb + high);
            let e = self.get(args.suffix, ea + low) * e_b;
            let lz = self.get(args.suffix, eb + (1 << lb) + high)
                + e_b * self.get(args.suffix, ea + (1 << la) + low);
            let lt = [lz + e * r_m, lz];
            let eq = [(one + r_m) * e, r_m * e];
            let l = [0, 1].map(|x| c_val * (lt[x] + alpha * eq[x]) + c_final);
            let q = [0, 1].map(|x| c_weight * beta * eq[x]);
            let [ra0, s0, u0] = zero;
            let [ra1, s1, u1] = one_;
            let su = quadratic([s0, s1], [u0, u1]);
            let mut b = quadratic([l[0], l[1]], [ra0, ra1]);
            b[0] += q[0];
            b[1] += q[0] + q[1];
            for (sum, c) in sums.iter_mut().zip(product(su, b)) {
                *sum += c;
            }
        }
        self.set_state(args.scratch, 1, alpha);
        self.set_state(args.scratch, 2, beta);
        let coefficient = self.get(args.coefficient, 0);
        let [c0, c1, c2, c3, c4] = sums.map(|c| c * coefficient);
        for (k, c) in [c0, c2, c3, c4, c1].into_iter().enumerate() {
            self.set(args.out, k, c);
        }
    }
}

/// The monomial coefficients of `x(X) y(X)` for linear `x`, `y` given at 0 and 1.
fn quadratic([x0, x1]: [F128; 2], [y0, y1]: [F128; 2]) -> [F128; 3] {
    let (m0, m2) = (x0 * y0, (x0 + x1) * (y0 + y1));
    [m0, x1 * y1 + m0 + m2, m2]
}

/// The monomial coefficients of the product of two quadratics.
fn product(x: [F128; 3], y: [F128; 3]) -> [F128; 5] {
    let (p0, p1, p2) = (x[0] * y[0], x[1] * y[1], x[2] * y[2]);
    [
        p0,
        (x[0] + x[1]) * (y[0] + y[1]) + p0 + p1,
        (x[0] + x[2]) * (y[0] + y[2]) + p0 + p2 + p1,
        (x[1] + x[2]) * (y[1] + y[2]) + p1 + p2,
        p2,
    ]
}

impl Kernels for HostArena {
    unsafe fn launch(&self, launch: &Launch, _: *mut c_void) -> c_int {
        match launch {
            Launch::Reset(args) => self.set(args.counter, 0, ZERO),
            Launch::Pair(args) => self.pair(args),
            Launch::Terminal(args) => self.terminal(args),
            Launch::Point(args) => self.point(args),
            Launch::Words(args) => self.words(args),
            Launch::Chunks(args) => self.chunks(args),
            Launch::Value(args) => self.value(args),
        }
        self.log.borrow_mut().push(launch.symbol());
        if self.fault.take() {
            LAUNCH_FAILURE
        } else {
            SUCCESS
        }
    }
}
