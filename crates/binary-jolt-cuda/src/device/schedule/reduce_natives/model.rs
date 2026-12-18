//! The host model of `cuda/device/reduce_natives.cu`: each launch runs its
//! kernel's arithmetic over a [`Memory`] at the launch's addresses, in pair
//! order rather than in parallel. A fake driver checks the arguments the core
//! builds against [`super::NativesHost`] through this model.

use std::cell::RefCell;
use std::ffi::c_void;

use jolt_field::{One, F128};

use super::{
    Kernels, Launch, NativesArgs, CHUNK_TABLE, COEFFICIENTS, DECODED, LEADING_FACTORS,
    MIRROR_CHUNKS, NIBBLES, NIBBLE_TABLE, SCALED_FIELDS, SCRATCH_COLUMNS, SCRATCH_COUNTER,
    SCRATCH_POINT, SCRATCH_SCALED,
};
use crate::device::ffi::{Handle, Status, SUCCESS};
use binary_jolt_arith::SHEET_COLUMNS;

const SCALED_FOLDS: usize = MIRROR_CHUNKS;
const SCALED_RAM: usize = SCALED_FOLDS + 5;
const SCALED_NIBBLES: usize = SCALED_RAM + 2;

/// Device memory as the model sees it: fields at device addresses.
pub trait Memory {
    /// Field `index` of the table at `at`.
    fn read(&self, at: *const c_void, index: usize) -> F128;
    /// Writes field `index` of the table at `at`.
    fn write(&self, at: *const c_void, index: usize, value: F128);
}

/// Runs each launch on `memory` and logs it.
pub struct Emulator<'a, M> {
    memory: &'a M,
    log: RefCell<Vec<Launch>>,
}

impl<'a, M: Memory> Emulator<'a, M> {
    pub fn new(memory: &'a M) -> Self {
        Self {
            memory,
            log: RefCell::default(),
        }
    }

    /// The launches so far, in order.
    pub fn launches(&self) -> Vec<Launch> {
        self.log.borrow().clone()
    }

    fn read(&self, at: *const c_void, index: usize) -> F128 {
        self.memory.read(at, index)
    }

    fn draw(&self, at: *const c_void) -> F128 {
        self.read(at, 0)
    }

    /// Word `k` of row `t`.
    fn word(&self, args: &NativesArgs, t: usize, k: usize) -> u64 {
        let pair = self.read(args.rows, 2 * t + k / 2).to_raw();
        (pair >> (64 * (k % 2))) as u64
    }

    fn row(&self, args: &NativesArgs, t: usize) -> [u64; 4] {
        [0, 1, 2, 3].map(|k| self.word(args, t, k))
    }

    fn eq_at(&self, args: &NativesArgs, which: usize, t: usize) -> F128 {
        let table = args.offsets.eq[which] as usize;
        let lo_len = 1usize << args.lo_bits;
        self.read(args.consts, table + (t & (lo_len - 1)))
            * self.read(args.consts, table + lo_len + (t >> args.lo_bits))
    }

    fn scaled(&self, args: &NativesArgs, index: usize) -> F128 {
        self.read(args.scratch, SCRATCH_SCALED + index)
    }

    /// Factor `f` at cycle `t`, as `row_factor`.
    fn row_factor(&self, args: &NativesArgs, f: usize, t: usize, c: usize) -> F128 {
        let row = self.row(args, t);
        let nibbles = |leg: usize| {
            (0..NIBBLES)
                .map(|k| {
                    let nibble = (row[k >> 4] >> ((k & 15) * 4)) as usize & 15;
                    self.scaled(args, SCALED_NIBBLES + leg * NIBBLE_TABLE + 16 * k + nibble)
                })
                .sum()
        };
        let h = |k: usize| self.scaled(args, SCALED_FOLDS + k);
        match f {
            0 => self.eq_at(args, 0, t),
            1 => nibbles(0),
            2 => self.eq_at(args, 2, t),
            3 => nibbles(1),
            4 => {
                let last = match t.checked_sub(1) {
                    None => h(3),
                    Some(previous) => h(4) * self.eq_at(args, 0, previous),
                };
                h(0) * self.eq_at(args, 0, t)
                    + h(1) * self.eq_at(args, 1, t)
                    + h(2) * self.eq_at(args, 2, t)
                    + last
            }
            5 => {
                self.scaled(args, SCALED_RAM) * self.eq_at(args, 1, t)
                    + self.scaled(args, SCALED_RAM + 1) * self.eq_at(args, 2, t)
            }
            _ => {
                let table = args.offsets.chunks as usize + (f - LEADING_FACTORS) * CHUNK_TABLE;
                let mut set = stored(args, c, &row);
                let mut value = self.read(args.consts, table);
                while set != 0 {
                    value += self.read(args.consts, table + set.trailing_zeros() as usize + 1);
                    set &= set - 1;
                }
                value
            }
        }
    }

    /// Factor `f` of pair `i` at `X = 0, 1`, as `pair_value`.
    fn pair_value(
        &self,
        args: &NativesArgs,
        f: usize,
        c: usize,
        i: usize,
        weights: &[F128],
        r: F128,
    ) -> [F128; 2] {
        let values = if args.decoded != 0 {
            let span = 1usize << args.round;
            [0, 1].map(|side| {
                (0..span)
                    .map(|b| {
                        let t = (i << (args.round + 1)) + side * span + b;
                        let x = self.row_factor(args, f, t, c);
                        if args.round == 0 {
                            x
                        } else {
                            weights[b] * x
                        }
                    })
                    .sum()
            })
        } else {
            let at = |k: usize| self.read(args.src, f * args.src_stride as usize + 4 * i + k);
            let bind = |x: F128, y: F128| x + r * (x + y);
            [bind(at(0), at(1)), bind(at(2), at(3))]
        };
        if args.write != 0 {
            for (k, value) in values.iter().enumerate() {
                let index = f * args.dst_stride as usize + 2 * i + k;
                self.memory.write(args.dst, index, *value);
            }
        }
        values
    }

    fn setup(&self, args: &NativesArgs) {
        let [bytecode, ram, bits, mirror] = args.betas.map(|at| self.draw(at));
        for i in 0..SCALED_FIELDS {
            let constant = |offset: u32, k: usize| self.read(args.consts, offset as usize + k);
            let value = if i < SCALED_FOLDS {
                if i < args.certified.count_ones() as usize {
                    mirror * constant(args.offsets.mu, i)
                } else {
                    F128::default()
                }
            } else if i < SCALED_RAM {
                bytecode * constant(args.offsets.folds, i - SCALED_FOLDS)
            } else if i < SCALED_NIBBLES {
                ram * constant(args.offsets.ram, i - SCALED_RAM)
            } else {
                let k = i - SCALED_NIBBLES;
                bits * constant(args.offsets.nibbles[k / NIBBLE_TABLE], k % NIBBLE_TABLE)
            };
            self.memory.write(args.scratch, SCRATCH_SCALED + i, value);
        }
        self.memory
            .write(args.scratch, SCRATCH_COUNTER, F128::default());
    }

    fn round(&self, args: &NativesArgs) {
        let mut weights = [F128::from_raw(1); 1 << (DECODED - 1)];
        let mut r = F128::default();
        if args.decoded != 0 && args.round > 0 {
            for (b, weight) in weights.iter_mut().enumerate() {
                *weight = args.draws[..args.round as usize]
                    .iter()
                    .enumerate()
                    .map(|(k, &draw)| eq_factor(self.draw(draw), (b >> k) & 1))
                    .product();
            }
        } else if args.decoded == 0 {
            r = self.draw(args.draws[args.round as usize - 1]);
        }
        let (bytecode, products) = (args.bytecode as usize, (args.bytecode + args.ram) as usize);
        let mut acc = [F128::default(); COEFFICIENTS];
        for i in 0..args.pairs as usize {
            let pair = |f: usize| self.pair_value(args, f, 0, i, &weights, r);
            let [e5, a5] = [pair(2), pair(3)];
            let [e3, a3] = [pair(0), pair(1)];
            for [e, x] in [[e5, a5], [e3, a3]] {
                add_product(&mut acc, &[e[0], e[0] + e[1]], &[x[0], x[0] + x[1]]);
            }
            let mut certified = 0;
            let mut mirror = [F128::default(); 3];
            for side in 0..3 {
                let mut factors = Vec::new();
                if side < 2 {
                    let [w0, w1] = pair(4 + side);
                    factors.push([w0, w0 + w1]);
                }
                let range = [
                    0..bytecode,
                    bytecode..products,
                    products..args.chunks as usize,
                ];
                for c in range[side].clone() {
                    let [c0, c1] = self.pair_value(args, LEADING_FACTORS + c, c, i, &weights, r);
                    let dc = c0 + c1;
                    if side < 2 {
                        factors.push([c0, dc]);
                    }
                    if args.certified & (1 << c) == 0 {
                        continue;
                    }
                    let [f0, f1] = self.pair_value(
                        args,
                        LEADING_FACTORS + args.chunks as usize + certified,
                        c,
                        i,
                        &weights,
                        r,
                    );
                    let mu = self.scaled(args, certified);
                    certified += 1;
                    add_product(&mut mirror, &[mu * c0, mu * dc], &[f0, f0 + f1]);
                }
                if side < 2 {
                    if args.degree == 9 && args.decoded != 0 {
                        add_product(&mut acc, &address_product(&factors[1..]), &factors[0]);
                    } else {
                        for (sum, coefficient) in acc.iter_mut().zip(address_product(&factors)) {
                            *sum += coefficient;
                        }
                    }
                }
            }
            add_product(&mut acc, &[e3[0], e3[0] + e3[1]], &mirror);
        }
        let degree = args.degree as usize;
        self.memory.write(args.out, 0, acc[0]);
        for (k, coefficient) in acc.iter().enumerate().take(degree + 1).skip(2) {
            self.memory.write(args.out, k - 1, *coefficient);
        }
        self.memory.write(args.out, degree, acc[1]);
    }

    fn point(&self, args: &NativesArgs) {
        let (lo_bits, hi_bits) = (args.lo_bits as usize, (args.log_t - args.lo_bits) as usize);
        let draws: Vec<F128> = (args.draws.iter().take(args.log_t as usize))
            .map(|&at| self.draw(at))
            .collect();
        let (low, high) = draws.split_at(lo_bits);
        let table = |point: &[F128], x: usize| {
            (point.iter().enumerate())
                .map(|(k, &r)| eq_factor(r, (x >> k) & 1))
                .fold(F128::one(), |acc, factor| acc * factor)
        };
        for x in 0..1usize << lo_bits {
            self.memory
                .write(args.scratch, SCRATCH_POINT + x, table(low, x));
        }
        for x in 0..1usize << hi_bits {
            let at = SCRATCH_POINT + (1 << lo_bits) + x;
            self.memory.write(args.scratch, at, table(high, x));
        }
        for y in 0..SHEET_COLUMNS {
            self.memory
                .write(args.scratch, SCRATCH_COLUMNS + y, F128::default());
        }
    }

    fn columns(&self, args: &NativesArgs) {
        let lo_len = 1usize << args.lo_bits;
        let mut sums = [F128::default(); SHEET_COLUMNS];
        for t in 0..1usize << args.log_t {
            let lo = self.read(args.scratch, SCRATCH_POINT + (t & (lo_len - 1)));
            let hi = self.read(args.scratch, SCRATCH_POINT + lo_len + (t >> args.lo_bits));
            let (row, e) = (self.row(args, t), lo * hi);
            for (y, sum) in sums.iter_mut().enumerate() {
                if (row[y / 64] >> (y % 64)) & 1 != 0 {
                    *sum += e;
                }
            }
        }
        for (y, sum) in sums.iter().enumerate() {
            let column = self.read(args.scratch, SCRATCH_COLUMNS + y);
            self.memory
                .write(args.scratch, SCRATCH_COLUMNS + y, column + *sum);
        }
    }

    fn copy(&self, args: &NativesArgs) {
        for k in 0..args.len as usize {
            let value = self.read(args.scratch, SCRATCH_COLUMNS + args.first as usize + k);
            self.memory.write(args.out, k, value);
        }
    }
}

impl<M: Memory> Kernels for Emulator<'_, M> {
    unsafe fn launch(&self, launch: Launch, args: &NativesArgs, _: Handle) -> Status {
        self.log.borrow_mut().push(launch);
        match launch {
            Launch::Setup => self.setup(args),
            Launch::Decode | Launch::Equality => (),
            Launch::Round => self.round(args),
            Launch::Point => self.point(args),
            Launch::Columns => self.columns(args),
            Launch::Copy => self.copy(args),
        }
        SUCCESS
    }
}

fn eq_factor(coordinate: F128, bit: usize) -> F128 {
    if bit != 0 {
        coordinate
    } else {
        F128::one() + coordinate
    }
}

/// Stored indicator `k` of chunk `c` at bit `k - 1`, as `Chunk::stored`.
fn stored(args: &NativesArgs, c: usize, row: &[u64; 4]) -> u64 {
    let start = usize::from(args.starts[c]);
    let indicators = (1usize << args.widths[c]) - 1;
    let (offset, word) = (start % 64, start / 64);
    let low = row[word] >> offset;
    let high = if offset + indicators > 64 {
        row[word + 1] << (64 - offset)
    } else {
        0
    };
    (low | high) & ((1u64 << indicators) - 1)
}

/// Two-half convolution, independent of the device's balanced chunk products.
fn address_product(factors: &[[F128; 2]]) -> Vec<F128> {
    let one = F128::one();
    let zero = F128::default();
    let half_a = factors.len() / 2;
    let mut a = vec![one];
    let mut b = vec![one];
    let mut scale = one;
    for &[c0, delta] in factors {
        if scale == zero {
            break;
        }
        if delta != zero {
            let target = if a.len() - 1 < half_a { &mut a } else { &mut b };
            let mut next = vec![zero; target.len() + 1];
            add_product(&mut next, target, &[c0, delta]);
            *target = next;
        } else if c0 == zero {
            scale = zero;
        } else if c0 != one {
            scale = if scale != one { scale * c0 } else { c0 };
        }
    }
    let mut product = vec![zero; factors.len() + 1];
    if scale == zero {
        return product;
    }
    if scale != one {
        let target = if b.len() < a.len() { &mut b } else { &mut a };
        for coeff in target {
            *coeff *= scale;
        }
    }
    for (j, slot) in product.iter_mut().enumerate().take(a.len() + b.len() - 1) {
        let i_lo = j.saturating_sub(b.len() - 1);
        let i_hi = j.min(a.len() - 1);
        let mut sum = zero;
        for i in i_lo..=i_hi {
            sum += a[i] * b[j - i];
        }
        *slot = sum;
    }
    product
}

/// `acc += a b` at the product's coefficients.
fn add_product(acc: &mut [F128], a: &[F128], b: &[F128]) {
    for (i, &x) in a.iter().enumerate() {
        for (j, &y) in b.iter().enumerate() {
            acc[i + j] += x * y;
        }
    }
}

// keep: (c) every address width preserves all coefficients, including the omitted linear term
#[test]
fn address_product_matches_schoolbook() {
    let zero = F128::default();
    let one = F128::one();
    let check = |factors: &[[F128; 2]]| {
        let expected = factors.iter().fold(vec![one], |p, factor| {
            let mut out = vec![zero; p.len() + 1];
            add_product(&mut out, &p, factor);
            out
        });
        assert_eq!(address_product(factors), expected);
        let mut weighted = vec![zero; factors.len() + 1];
        add_product(&mut weighted, &address_product(&factors[1..]), &factors[0]);
        assert_eq!(weighted, expected);
    };
    for n in 2..COEFFICIENTS {
        let mut factors: Vec<_> = (0..n)
            .map(|i| [2 * i, 2 * i + 1].map(|k| F128::from_raw(u128::MAX / (k as u128 + 2))))
            .collect();
        check(&factors);
        for i in (1..n).rev() {
            factors[i][1] = zero;
            check(&factors);
            factors[i] = [one, zero];
            check(&factors);
        }
        factors[0] = [one, zero];
        check(&factors);
        factors[0] = [zero, zero];
        check(&factors);
    }
}
