use super::ZERO;
use binary_jolt_arith::BitLinearMap;
use jolt_field::F128;
use std::ops::Deref;

type ByteTables = [[F128; 256]; 8];

pub(crate) struct ScaledTable<T = Box<ByteTables>> {
    tables: T,
    hi32_ones: F128,
}

impl ScaledTable {
    pub(in crate::router) fn from_lift(lift: &BitLinearMap<F128>) -> ScaledTable<&ByteTables> {
        ScaledTable::new(lift.tables())
    }

    fn owned(lift: &BitLinearMap<F128>) -> Self {
        Self::new(Box::new(*lift.tables()))
    }

    fn scaled(lift: &BitLinearMap<F128>, factor: F128) -> Self {
        let base = lift.tables();
        let weights: [F128; 64] =
            std::array::from_fn(|bit| factor * base[bit / 8][1_usize << (bit & 7)]);
        Self::owned(&BitLinearMap::new(&weights))
    }
}

impl<T: Deref<Target = ByteTables>> ScaledTable<T> {
    fn new(tables: T) -> Self {
        let hi32_ones = tables[4][255] + tables[5][255] + tables[6][255] + tables[7][255];
        Self { tables, hi32_ones }
    }

    #[inline(always)]
    pub(in crate::router) fn eval(&self, word: u64) -> F128 {
        if word == 0 {
            return ZERO;
        }
        if word <= 0xFF {
            return self.tables[0][word as usize];
        }
        let lo = word as u32;
        let hi = (word >> 32) as u32;
        let mut sum = (self.tables[0][(lo & 0xFF) as usize]
            + self.tables[1][((lo >> 8) & 0xFF) as usize])
            + (self.tables[2][((lo >> 16) & 0xFF) as usize] + self.tables[3][(lo >> 24) as usize]);
        if hi != 0 {
            if hi == u32::MAX {
                sum += self.hi32_ones;
            } else {
                sum += (self.tables[4][(hi & 0xFF) as usize]
                    + self.tables[5][((hi >> 8) & 0xFF) as usize])
                    + (self.tables[6][((hi >> 16) & 0xFF) as usize]
                        + self.tables[7][(hi >> 24) as usize]);
            }
        }
        sum
    }
}

/// Pre-scaled byte-table linear maps for 0, 1, or 2 bound cycle variables,
/// eliminating per-cycle `F128` multiplications during XOR-delta lifting.
pub(crate) struct BoundLifts {
    base: ScaledTable,
    r0: Option<ScaledTable>,
    r1: Option<ScaledTable>,
    r01: Option<ScaledTable>,
}

impl BoundLifts {
    pub(crate) fn new(lift: &BitLinearMap<F128>, bound: &[F128]) -> Self {
        let base = ScaledTable::owned(lift);
        let r0 = bound.first().map(|&c| ScaledTable::scaled(lift, c));
        let (r1, r01) = if bound.len() >= 2 {
            (
                Some(ScaledTable::scaled(lift, bound[1])),
                Some(ScaledTable::scaled(lift, bound[0] * bound[1])),
            )
        } else {
            (None, None)
        };
        Self { base, r0, r1, r01 }
    }

    #[inline(always)]
    pub(super) fn eval(&self, word: u64) -> F128 {
        self.base.eval(word)
    }

    #[inline(always)]
    pub(super) fn bind_word_2(&self, w0: u64, w1: u64) -> F128 {
        let d = w0 ^ w1;
        if d == 0 {
            self.base.eval(w0)
        } else if let Some(r0) = &self.r0 {
            if w0 == 0 {
                r0.eval(w1)
            } else {
                self.base.eval(w0) + r0.eval(d)
            }
        } else {
            ZERO
        }
    }

    #[inline(always)]
    pub(super) fn bind_word_4(&self, w0: u64, w1: u64, w2: u64, w3: u64) -> F128 {
        let x1 = w0 ^ w1;
        let x2 = w0 ^ w2;
        let x3 = x1 ^ w2 ^ w3;
        if (x1 | x2 | x3) == 0 {
            return self.base.eval(w0);
        }
        let mut sum = self.base.eval(w0);
        if x1 != 0 {
            if let Some(r0) = &self.r0 {
                sum += r0.eval(x1);
            }
        }
        if x2 != 0 {
            if let Some(r1) = &self.r1 {
                sum += r1.eval(x2);
            }
        }
        if x3 != 0 {
            if let Some(r01) = &self.r01 {
                sum += r01.eval(x3);
            }
        }
        sum
    }
}
