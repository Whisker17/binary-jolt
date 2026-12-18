//! The host model of `cuda/device/reduce_family.cu`: each launch's arithmetic
//! over the four tables, job by job. Field addition is XOR, so the device's
//! block and atomic reductions give these values in any order.

use jolt_field::{One, Zero, F128};

use super::program::{
    Kernel, Kind, CENTER, CENTER_STEP, CONTRACT_ADD, EQ_LO_BITS, INIT, IN_CONSTS, JOB_WORDS, ODD,
    ONE, ROW_WORDS, SCALE, SCALE_STEP, SIBLING, STATE_FIELDS,
};

/// The tables a launch reads and writes, as host slices.
pub struct Tables<'a> {
    /// Committed rows, [`ROW_WORDS`] words per row.
    pub rows: &'a [u64],
    /// Job records, [`JOB_WORDS`] words per job.
    pub jobs: &'a [u64],
    pub consts: &'a [F128],
    pub work: &'a mut [F128],
}

/// One launch: its kernel, jobs `first..end`, the first field of the high
/// equality table, the previous round's draw and the batching coefficient.
#[derive(Clone, Copy)]
pub struct Launch {
    pub kernel: Kernel,
    pub first: usize,
    pub end: usize,
    pub eq_hi: usize,
    pub challenge: F128,
    pub coefficient: F128,
}

fn bind(low: F128, high: F128, r: F128) -> F128 {
    low + r * (low + high)
}

/// `[a·b, a·db + da·b, da·db]`: the product of two linear polynomials.
fn quadratic([a, da]: [F128; 2], [b, db]: [F128; 2]) -> [F128; 3] {
    [a * b, a * db + da * b, da * db]
}

/// `⟨coefficients, bits⟩` over the set bits of one word.
fn contract(coefficients: &[F128], word: u64) -> F128 {
    let mut sum = F128::zero();
    let mut active = word;
    while active != 0 {
        sum += coefficients[active.trailing_zeros() as usize];
        active &= active - 1;
    }
    sum
}

/// One job record, copied out of the job table.
struct Job {
    head: u64,
    count: usize,
    op: [usize; JOB_WORDS - 3],
}

impl Tables<'_> {
    fn job(&self, index: usize) -> Job {
        let record = &self.jobs[index * JOB_WORDS..(index + 1) * JOB_WORDS];
        Job {
            head: record[0],
            count: record[1] as usize,
            op: std::array::from_fn(|k| record[3 + k] as usize),
        }
    }

    /// The table at `at`: the constants when `consts`, the work table otherwise.
    fn slice(&self, consts: bool, at: usize) -> &[F128] {
        if consts {
            &self.consts[at..]
        } else {
            &self.work[at..]
        }
    }

    fn word(&self, row: usize, word: usize) -> u64 {
        self.rows.get(row * ROW_WORDS + word).copied().unwrap_or(0)
    }

    /// `eq(r_{<j}, z)` from the low and high prefix tables.
    fn eq(&self, eq_hi: usize, z: usize) -> F128 {
        let mask = (1 << EQ_LO_BITS) - 1;
        self.work[z & mask] * self.work[eq_hi + (z >> EQ_LO_BITS)]
    }

    /// `eq(point, y)` from a split window `(lo, lo_bits, hi)` in the work table.
    fn window(&self, op: &[usize], y: usize) -> F128 {
        let (lo, lo_bits, hi) = (op[5], op[6], op[7]);
        self.work[lo + (y & ((1 << lo_bits) - 1))] * self.work[hi + (y >> lo_bits)]
    }

    fn add(&mut self, at: usize, value: F128) {
        self.work[at] += value;
    }
}

/// Runs `launch` over `tables` and returns the finish launch's message
/// `coefficient · [c0, c2, c1]`.
pub fn run(launch: Launch, tables: &mut Tables<'_>) -> Option<[F128; 3]> {
    let mut sums = [F128::zero(); 3];
    for index in launch.first..launch.end {
        let Job { head, count, op } = tables.job(index);
        let in_consts = head & IN_CONSTS != 0;
        let r = launch.challenge;
        let eq_hi = launch.eq_hi;
        match Kind::from_word(head)? {
            Kind::Fill => {
                let value = if head & ONE != 0 {
                    F128::one()
                } else {
                    F128::zero()
                };
                tables.work[op[0]..op[0] + count].fill(value);
            }
            Kind::EqExtend => {
                for i in 0..count {
                    let value = tables.work[op[0] + i];
                    tables.work[op[0] + count + i] = value * r;
                    tables.work[op[0] + i] = value * (F128::one() + r);
                }
            }
            Kind::EqWindow => {
                for i in 0..count {
                    let coordinate = |bit| {
                        let point = tables.consts[op[1] + bit];
                        if (i >> bit) & 1 == 0 {
                            F128::one() + point
                        } else {
                            point
                        }
                    };
                    tables.work[op[0] + i] = (0..op[2]).map(coordinate).product();
                }
            }
            Kind::Fold => {
                let width = op[2];
                for item in 0..count {
                    let (i, k) = (item / width, item % width);
                    let source = tables.slice(in_consts, op[0]);
                    let (low, high) = (source[2 * i * width + k], source[(2 * i + 1) * width + k]);
                    tables.work[op[1] + item] = bind(low, high, r);
                }
            }
            Kind::BankState => bank_state(tables, head, &op, r),
            Kind::Slots => {
                let (row, word, j, s) = (op[0], op[1], op[2], op[3]);
                let mut c = [F128::zero(); 3];
                for x in 0..count {
                    let z = x & ((1 << j) - 1);
                    let t = x >> j & 1;
                    let slot = x >> (j + 1) & ((1 << (s - j - 1)) - 1);
                    let weight = tables.eq(eq_hi, z) * tables.window(&op, x >> s);
                    let bits = tables.word(row + x, word);
                    let phi = tables.slice(in_consts, op[4]);
                    let v0 = contract(&phi[2 * slot * 64..], bits);
                    let v1 = contract(&phi[(2 * slot + 1) * 64..], bits);
                    if t == 0 {
                        c[0] += weight * v0;
                        c[1] += weight * v1;
                    } else {
                        c[1] += weight * v0;
                    }
                    c[2] += weight * (v0 + v1);
                }
                for (k, value) in c.into_iter().enumerate() {
                    tables.add(op[8] + k, value);
                }
            }
            Kind::Contract => {
                let (row, word, s) = (op[0], op[1], op[2]);
                let group = 1 << s;
                for (y, x) in (0..count).step_by(group).enumerate() {
                    let value: F128 = (0..group)
                        .map(|z| {
                            let bits = tables.word(row + x + z, word);
                            tables.eq(eq_hi, z) * contract(tables.slice(in_consts, op[4]), bits)
                        })
                        .sum();
                    let out = &mut tables.work[op[8] + y];
                    if head & CONTRACT_ADD != 0 {
                        *out += value;
                    } else {
                        *out = value;
                    }
                }
            }
            Kind::Sibling => {
                let (row, word) = (op[0], op[1]);
                let mut sum = F128::zero();
                for x in 0..count {
                    let bits = tables.word(row + x, word);
                    sum += tables.eq(eq_hi, x) * contract(tables.slice(in_consts, op[4]), bits);
                }
                tables.add(op[8], sum);
            }
            Kind::Basis => {
                let (row, word, cut) = (op[0], op[1], op[2]);
                for x in 0..count {
                    let block = x >> cut;
                    let weight = tables.eq(eq_hi, x & ((1 << cut) - 1));
                    let mut active = tables.word(row + x, word);
                    while active != 0 {
                        let k = active.trailing_zeros() as usize;
                        tables.add(op[8] + 64 * block + k, weight);
                        active &= active - 1;
                    }
                }
            }
            Kind::Pairs => {
                let mut s = [F128::zero(); 2];
                for y in 0..count {
                    let weight = tables.window(&op, y);
                    s[0] += weight * tables.work[op[0] + 2 * y];
                    s[1] += weight * tables.work[op[0] + 2 * y + 1];
                }
                tables.add(op[8], s[0]);
                tables.add(op[8] + 1, s[1]);
            }
            Kind::Dot => {
                let basis = &tables.work[op[0] + 64 * op[1]..];
                let phi = tables.slice(in_consts, op[4]);
                let sum = (0..count).map(|k| phi[k] * basis[k]).sum();
                tables.add(op[8], sum);
            }
            Kind::FinishSlots => {
                for (k, sum) in sums.iter_mut().enumerate() {
                    *sum += tables.work[op[8] + k];
                }
            }
            Kind::FinishPairs => {
                let scale = tables.work[op[0]];
                let p = tables.consts[op[3]];
                let (s0, s1) = (tables.work[op[8]], tables.work[op[8] + 1]);
                let terms = quadratic([scale * (F128::one() + p), scale], [s0, s0 + s1]);
                for (sum, term) in sums.iter_mut().zip(terms) {
                    *sum += term;
                }
            }
            Kind::FinishCollapsed => {
                let scale = tables.work[op[0]];
                let (center, sibling) = (tables.work[op[1]], tables.work[op[2]]);
                let odd = head & ODD != 0;
                let [low, high] = if odd {
                    [sibling, center]
                } else {
                    [center, sibling]
                };
                let a = if odd { F128::zero() } else { scale };
                let terms = quadratic([a, scale], [low, low + high]);
                for (sum, term) in sums.iter_mut().zip(terms) {
                    *sum += term;
                }
            }
        }
    }
    matches!(launch.kernel, Kernel::Finish).then(|| {
        let [c0, c1, c2] = sums;
        [c0, c2, c1].map(|c| c * launch.coefficient)
    })
}

/// Advances one bank's scale and collapsed centre by the previous draw and
/// clears its partial sums.
fn bank_state(tables: &mut Tables<'_>, head: u64, op: &[usize], r: F128) {
    let state = op[0];
    if head & INIT != 0 {
        tables.work[state..state + STATE_FIELDS].fill(F128::zero());
        tables.work[state + SCALE] = F128::one();
        return;
    }
    if head & SCALE_STEP != 0 {
        let p = tables.consts[op[3]];
        tables.work[state + SCALE] *= F128::one() + p + r;
    }
    if head & CENTER_STEP != 0 {
        let (center, sibling) = (tables.work[op[1]], tables.work[state + SIBLING]);
        let [low, high] = if head & ODD != 0 {
            [sibling, center]
        } else {
            [center, sibling]
        };
        tables.work[state + CENTER] = bind(low, high, r);
    }
    tables.work[state + SIBLING..state + STATE_FIELDS].fill(F128::zero());
}

/// Expands the packed device inputs in the same field order as the dense CPU program.
pub(crate) fn prepare(image: &[F128], banks: usize, dense: &mut [F128]) {
    let pair = |i: usize| {
        (
            image[i].to_raw() as usize,
            (image[i].to_raw() >> 64) as usize,
        )
    };
    for bank in 0..banks {
        let (at, s) = pair(4 * bank);
        let (point, n) = pair(4 * bank + 1);
        let (fixed, coords) = pair(4 * bank + 2);
        let (terms, count) = pair(4 * bank + 3);
        let pf = at + (64 << s);
        dense[pf..pf + n].copy_from_slice(&image[point..point + n]);
        for i in n..coords {
            dense[pf + i] = F128::from_raw(((fixed >> (i - n)) & 1) as u128);
        }
        dense[at..pf].fill(F128::zero());
        for i in 0..count {
            let (read, mask) = pair(terms + 2 * i);
            let (base, width) = pair(terms + 2 * i + 1);
            let free = width + s..width + s + n;
            for (item, out) in dense[at..pf].iter_mut().enumerate() {
                let bit = item % 64;
                if mask >> bit & 1 == 0 {
                    continue;
                }
                let x = base.wrapping_add(bit).wrapping_add((item >> 6) << width);
                let mut weight = image[read];
                let mut cursor = read + 2;
                let mut shift = 0;
                for _ in 0..pair(read + 1).0 {
                    let (kind, bits) = pair(cursor);
                    cursor += 1;
                    if kind == 0 {
                        weight *= image[cursor + ((x >> shift) & ((1 << bits) - 1))];
                        cursor += 1 << bits;
                    } else {
                        let constant = if kind == 2 {
                            cursor += 1;
                            image[cursor - 1]
                        } else {
                            F128::zero()
                        };
                        let eq = (0..bits)
                            .filter(|b| !free.contains(&(shift + b)))
                            .map(|b| {
                                let p = image[cursor + b];
                                if x >> (shift + b) & 1 == 0 {
                                    p + F128::one()
                                } else {
                                    p
                                }
                            })
                            .product::<F128>();
                        weight *= eq + constant;
                        cursor += bits;
                    }
                    shift += bits;
                }
                *out += weight;
            }
        }
    }
}
